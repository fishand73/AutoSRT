"""Background NAS media scanner and directory subtitle health inspector."""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path
from typing import Any

from ..config import AppConfig, WatcherConfig
from ..db import Database
from ..media.probe import find_external_chinese_subtitles, probe_video


def _is_excluded_name(path: Path, exclude_patterns: list[str]) -> bool:
    parts_lower = [p.lower() for p in path.parts]
    file_lower = path.name.lower()
    stem_tokens = [t for t in re.split(r"[\W_]+", path.stem.lower()) if t]

    for pat in exclude_patterns:
        token = pat.strip().lower()
        if not token:
            continue
        # Temp extension pattern like .part / .tmp / .!qB
        if token.startswith("."):
            if file_lower.endswith(token) or any(p == token for p in parts_lower):
                return True
        # Special NAS system folders like @eaDir / #recycle / __MACOSX
        elif token.startswith(("@", "#", "__")):
            if any(p == token for p in parts_lower):
                return True
        # Whole-word filename/folder token like sample / trailer (won't match 'sample_movies' or 'Trailer Park Boys')
        else:
            if token in stem_tokens or any(p == token for p in parts_lower[:-1]):
                return True
    return False


def is_video_file(path: Path, cfg: WatcherConfig) -> bool:
    if not path.name or path.name.startswith("."):
        return False
    ext = path.suffix.lower()
    allowed = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in cfg.video_extensions}
    if ext not in allowed:
        return False
    if _is_excluded_name(path, cfg.exclude_patterns):
        return False
    return True


def walk_video_files(directories: list[str], cfg: WatcherConfig) -> list[Path]:
    """Synchronously walk watched directories and collect matching video files."""
    found: list[Path] = []
    seen: set[str] = set()
    dir_excludes = {p.strip().lower() for p in cfg.exclude_patterns if p.strip()}

    for root_dir in directories:
        base = Path(root_dir)
        if not base.exists() or not base.is_dir():
            continue
        for cur_root, dirs, files in os.walk(base):
            # Prune excluded subdirectories in-place by exact directory name match
            dirs[:] = [
                d
                for d in sorted(dirs)
                if not d.startswith(".") and d.lower() not in dir_excludes
            ]
            for fn in sorted(files):
                candidate = Path(cur_root) / fn
                if is_video_file(candidate, cfg):
                    key = str(candidate)
                    if key not in seen:
                        seen.add(key)
                        found.append(candidate)
    return found


class DirectoryScanner:
    """Scans watched folders for videos needing subtitles and inspects individual folders for UI."""

    def __init__(self, db: Database) -> None:
        self.db = db

    async def scan_directories(
        self,
        cfg: AppConfig,
        enqueue_fn,
        *,
        directories: list[str] | None = None,
        force_recheck: bool = False,
    ) -> dict[str, Any]:
        target_dirs = directories if directories is not None else list(cfg.watcher.watch_dirs)
        videos = await asyncio.to_thread(walk_video_files, target_dirs, cfg.watcher)

        enqueued = 0
        skipped_fast = 0
        already_active = 0

        for vpath in videos:
            vstr = str(vpath)
            if self.db.has_active_task(vstr):
                already_active += 1
                continue

            try:
                st = vpath.stat()
            except OSError:
                continue

            # Fast-path external subtitle check before touching ffprobe or queue
            if cfg.probe.skip_if_external_zh and not force_recheck:
                ext_zh = find_external_chinese_subtitles(vpath, cfg.probe.external_zh_suffixes)
                if ext_zh:
                    self.db.upsert_scan_cache(
                        vstr, st.st_size, st.st_mtime, "skipped_external", f"已有外挂中字: {Path(ext_zh[0]).name}"
                    )
                    skipped_fast += 1
                    continue

            if not force_recheck:
                cached = self.db.get_scan_cache(vstr)
                if (
                    cached
                    and cached["file_size"] == st.st_size
                    and abs(float(cached["file_mtime"]) - st.st_mtime) < 1.0
                    and cached["status"] in ("skipped_embedded", "skipped_external", "completed")
                ):
                    skipped_fast += 1
                    continue

            task = await enqueue_fn(vstr, priority=0, force_overwrite=force_recheck)
            if task:
                enqueued += 1

        return {
            "scanned_dirs": target_dirs,
            "total_videos": len(videos),
            "enqueued": enqueued,
            "skipped_fast": skipped_fast,
            "already_active": already_active,
        }

    async def inspect_folder(
        self,
        directory: str,
        cfg: AppConfig,
        *,
        run_ffprobe: bool = False,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Inspect a directory for the WebUI Library Health view."""
        videos = await asyncio.to_thread(walk_video_files, [directory], cfg.watcher)
        items: list[dict[str, Any]] = []

        for vpath in videos[:limit]:
            vstr = str(vpath)
            ext_zh = find_external_chinese_subtitles(vpath, cfg.probe.external_zh_suffixes)
            orig_srt = vpath.with_suffix(".orig.srt")
            cached = self.db.get_scan_cache(vstr)
            has_embedded_zh = bool(cached and cached.get("status") == "skipped_embedded")
            duration_sec = 0.0

            if run_ffprobe and not ext_zh:
                probe = await probe_video(vpath, cfg.probe, include_nfo=False)
                has_embedded_zh = probe.has_embedded_zh
                duration_sec = probe.duration_sec

            try:
                size = vpath.stat().st_size
            except OSError:
                size = 0

            status = "needs_subtitle"
            if ext_zh:
                status = "has_external_zh"
            elif has_embedded_zh:
                status = "has_embedded_zh"
            elif self.db.has_active_task(vstr):
                status = "queued"

            items.append(
                {
                    "video_path": vstr,
                    "file_name": vpath.name,
                    "relative_dir": str(vpath.parent),
                    "file_size": size,
                    "duration_sec": duration_sec,
                    "status": status,
                    "external_zh_files": [Path(p).name for p in ext_zh],
                    "has_orig_srt": orig_srt.exists(),
                    "cache_reason": cached.get("reason", "") if cached else "",
                }
            )
        return items
