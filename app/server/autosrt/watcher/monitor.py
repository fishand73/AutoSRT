"""Watchdog filesystem monitor with NAS polling fallback and periodic scanner."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer
from watchdog.observers.polling import PollingObserver

from ..config import AppConfig, ConfigManager
from .scanner import DirectoryScanner, is_video_file
from .stability import FileStabilityDebouncer


logger = logging.getLogger("autosrt.watcher")


class _VideoEventHandler(FileSystemEventHandler):
    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        get_cfg: Callable[[], AppConfig],
        debouncer: FileStabilityDebouncer,
    ) -> None:
        super().__init__()
        self._loop = loop
        self._get_cfg = get_cfg
        self._debouncer = debouncer

    def _handle_path(self, raw_path: str) -> None:
        if not raw_path:
            return
        p = Path(raw_path)
        cfg = self._get_cfg()
        if not cfg.watcher.enabled:
            return
        if is_video_file(p, cfg.watcher):
            if not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self._schedule_submit, p)

    def _schedule_submit(self, path: Path) -> None:
        self._loop.create_task(self._debouncer.submit(path))

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._handle_path(str(event.src_path))

    def on_moved(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._handle_path(str(getattr(event, "dest_path", "")))

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._handle_path(str(event.src_path))


class WatchdogService:
    """Real-time watchdog observer + periodic scan loop for fnOS media directories."""

    def __init__(
        self,
        config_manager: ConfigManager,
        scanner: DirectoryScanner,
        enqueue_fn,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.config_manager = config_manager
        self.scanner = scanner
        self.enqueue_fn = enqueue_fn
        self._on_event = on_event

        self._loop: asyncio.AbstractEventLoop | None = None
        self._observer: Any = None
        self._observer_mode: str = "stopped"
        self._watched_dirs: list[str] = []
        self._debouncer: FileStabilityDebouncer | None = None
        self._periodic_task: asyncio.Task[None] | None = None
        self._scan_lock = asyncio.Lock()
        self._last_scan_at: str = ""
        self._last_scan_summary: dict[str, Any] = {}
        self._running = False

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._running = True
        self._debouncer = FileStabilityDebouncer(
            on_stable=self._on_file_stable,
            get_stability_seconds=lambda: self.config_manager.get().watcher.stability_seconds,
        )
        await self._debouncer.start()
        self.reload()
        self._periodic_task = asyncio.create_task(self._periodic_scan_loop(), name="autosrt-periodic-scan")

    async def stop(self) -> None:
        self._running = False
        if self._periodic_task:
            self._periodic_task.cancel()
            try:
                await self._periodic_task
            except asyncio.CancelledError:
                pass
            self._periodic_task = None
        self._stop_observer()
        if self._debouncer:
            await self._debouncer.stop()

    def _stop_observer(self) -> None:
        if self._observer is not None:
            try:
                self._observer.stop()
                self._observer.join(timeout=5.0)
            except Exception:
                pass
            self._observer = None
        self._watched_dirs = []
        self._observer_mode = "stopped"

    def reload(self) -> None:
        """Rebuild watchdog watches after settings change."""
        self._stop_observer()
        cfg = self.config_manager.get()
        if not self._running or not cfg.watcher.enabled:
            self._emit_status()
            return

        valid_dirs = [d for d in cfg.watcher.watch_dirs if Path(d).exists() and Path(d).is_dir()]
        if not valid_dirs or self._loop is None or self._debouncer is None:
            self._observer_mode = "idle_no_dirs"
            self._emit_status()
            return

        handler = _VideoEventHandler(self._loop, self.config_manager.get, self._debouncer)
        try:
            obs = Observer()
            for d in valid_dirs:
                obs.schedule(handler, d, recursive=True)
            obs.start()
            self._observer = obs
            self._watched_dirs = valid_dirs
            self._observer_mode = "inotify"
            logger.info("Watchdog started in native mode for %d directories.", len(valid_dirs))
        except Exception as exc:
            logger.warning("Native watchdog observer failed (%s), falling back to polling.", exc)
            if cfg.watcher.use_polling_fallback:
                try:
                    obs = PollingObserver(timeout=5.0)
                    for d in valid_dirs:
                        obs.schedule(handler, d, recursive=True)
                    obs.start()
                    self._observer = obs
                    self._watched_dirs = valid_dirs
                    self._observer_mode = "polling"
                except Exception as pexc:
                    logger.error("PollingObserver failed too: %s", pexc)
                    self._observer_mode = "error"
            else:
                self._observer_mode = "error"

        self._emit_status()

    async def _on_file_stable(self, path: Path) -> None:
        logger.info("Detected stable new video: %s", path)
        await self.enqueue_fn(str(path), priority=1, force_overwrite=False)

    async def trigger_scan(
        self,
        *,
        directories: list[str] | None = None,
        force_recheck: bool = False,
    ) -> dict[str, Any]:
        async with self._scan_lock:
            cfg = self.config_manager.get()
            summary = await self.scanner.scan_directories(
                cfg,
                self.enqueue_fn,
                directories=directories,
                force_recheck=force_recheck,
            )
            self._last_scan_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            self._last_scan_summary = summary
            self._emit_status()
            return summary

    async def _periodic_scan_loop(self) -> None:
        # Slight initial delay so server starts immediately without blocking NAS boot
        await asyncio.sleep(8.0)
        while self._running:
            cfg = self.config_manager.get()
            if cfg.watcher.enabled and cfg.watcher.watch_dirs:
                try:
                    await self.trigger_scan()
                except Exception as exc:
                    logger.warning("Periodic scan error: %s", exc)
            interval_min = max(1, int(cfg.watcher.scan_interval_minutes or 15))
            if cfg.watcher.scan_interval_minutes == 0:
                await asyncio.sleep(60.0)
                continue
            try:
                await asyncio.sleep(interval_min * 60)
            except asyncio.CancelledError:
                break

    def get_status(self) -> dict[str, Any]:
        cfg = self.config_manager.get()
        return {
            "enabled": cfg.watcher.enabled,
            "mode": self._observer_mode,
            "watched_dirs": list(self._watched_dirs),
            "configured_dirs": list(cfg.watcher.watch_dirs),
            "debouncing_files": self._debouncer.pending_count if self._debouncer else 0,
            "scanning": self._scan_lock.locked(),
            "last_scan_at": self._last_scan_at,
            "last_scan_summary": self._last_scan_summary,
        }

    def _emit_status(self) -> None:
        if self._on_event:
            try:
                self._on_event("watcher_status", self.get_status())
            except Exception:
                pass
