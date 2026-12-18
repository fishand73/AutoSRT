"""File write stability debouncer to prevent processing partially copied/downloaded NAS media."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable


TEMP_SUFFIXES = (".part", ".tmp", ".!qb", ".downloading", ".crdownload", ".aria2", ".filepart")


@dataclass
class _TrackedFile:
    path: Path
    size: int
    mtime: float
    stable_since: float


class FileStabilityDebouncer:
    """Delays enqueueing a file until its size & mtime stop changing for stability_seconds."""

    def __init__(
        self,
        on_stable: Callable[[Path], Awaitable[None]],
        get_stability_seconds: Callable[[], int],
    ) -> None:
        self._on_stable = on_stable
        self._get_stability_seconds = get_stability_seconds
        self._tracked: dict[str, _TrackedFile] = {}
        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    async def start(self) -> None:
        if self._task and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._loop(), name="autosrt-stability")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def submit(self, path: Path) -> None:
        lower = path.name.lower()
        if any(lower.endswith(s) for s in TEMP_SUFFIXES):
            return
        now = time.monotonic()
        try:
            st = path.stat()
            size = st.st_size
            mtime = st.st_mtime
        except OSError:
            return

        key = str(path)
        async with self._lock:
            self._tracked[key] = _TrackedFile(path=path, size=size, mtime=mtime, stable_since=now)

    @property
    def pending_count(self) -> int:
        return len(self._tracked)

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.sleep(2.0)
                await self._tick()
            except asyncio.CancelledError:
                break
            except Exception:
                pass

    async def _tick(self) -> None:
        now = time.monotonic()
        threshold = max(1, int(self._get_stability_seconds()))
        ready: list[Path] = []
        to_remove: list[str] = []

        async with self._lock:
            for key, item in list(self._tracked.items()):
                if not item.path.exists():
                    to_remove.append(key)
                    continue
                try:
                    st = item.path.stat()
                except OSError:
                    to_remove.append(key)
                    continue

                if st.st_size != item.size or st.st_mtime != item.mtime or st.st_size == 0:
                    item.size = st.st_size
                    item.mtime = st.st_mtime
                    item.stable_since = now
                elif now - item.stable_since >= threshold:
                    ready.append(item.path)
                    to_remove.append(key)

            for key in to_remove:
                self._tracked.pop(key, None)

        for path in ready:
            try:
                await self._on_stable(path)
            except Exception:
                pass
