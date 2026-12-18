"""System status, N100 hardware telemetry, NAS filesystem browser, and SSE event stream."""

from __future__ import annotations

import asyncio
import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

import psutil
from fastapi import APIRouter, Query, Request
from fastapi.responses import StreamingResponse

from ..asr.model_manager import check_engine_packages
from ..config import find_binary
from ..version import APP_NAME, __version__
from ..watcher.scanner import is_video_file
from .state import AppServices


router = APIRouter(prefix="/api/system", tags=["system"])


def _get_services(request: Request) -> AppServices:
    return request.app.state.services


def _read_cpu_temp_c() -> float | None:
    try:
        temps = psutil.sensors_temperatures()
        if temps:
            for key in ("coretemp", "k10temp", "acpitz", "x86_pkg_temp"):
                entries = temps.get(key)
                if entries:
                    return round(float(entries[0].current), 1)
            first_list = next(iter(temps.values()))
            if first_list:
                return round(float(first_list[0].current), 1)
    except Exception:
        pass
    # Direct sysfs fallback on Linux/fnOS
    for p in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")) if Path("/sys/class/thermal").exists() else []:
        try:
            val = int(p.read_text().strip())
            if val > 1000:
                return round(val / 1000.0, 1)
        except Exception:
            continue
    return None


def _read_cpu_model() -> str:
    if Path("/proc/cpuinfo").exists():
        try:
            for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


@router.get("/status")
async def get_system_status(request: Request) -> dict[str, Any]:
    svc = _get_services(request)
    cfg = svc.config_manager.get()

    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(str(svc.paths.data_dir))
    cpu_pct = psutil.cpu_percent(interval=None)
    per_cpu = psutil.cpu_percent(interval=None, percpu=True)

    ffmpeg_bin = find_binary("ffmpeg", cfg.probe.ffmpeg_path)
    ffprobe_bin = find_binary("ffprobe", cfg.probe.ffprobe_path)
    ffmpeg_ok = bool(shutil.which(ffmpeg_bin) or Path(ffmpeg_bin).exists())
    ffprobe_ok = bool(shutil.which(ffprobe_bin) or Path(ffprobe_bin).exists())

    pkgs = check_engine_packages()
    active_engine = cfg.asr.engine
    if active_engine == "sensevoice":
        model_ready = svc.model_manager.is_installed(cfg.asr.sensevoice_model) and svc.model_manager.is_installed("silero-vad")
    else:
        model_ready = svc.model_manager.is_installed(f"whisper-{cfg.asr.whisper_model}")

    return {
        "app": {
            "name": APP_NAME,
            "version": __version__,
            "is_fnos": svc.paths.is_fnos,
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "data_dir": str(svc.paths.data_dir),
            "models_dir": str(svc.paths.models_dir),
            "fnos_accessible_paths": svc.paths.fnos_accessible_paths,
            "fnos_share_paths": svc.paths.fnos_share_paths,
        },
        "hardware": {
            "cpu_model": _read_cpu_model(),
            "cpu_cores": psutil.cpu_count(logical=False) or psutil.cpu_count() or 1,
            "cpu_threads": psutil.cpu_count(logical=True) or 1,
            "cpu_percent": round(float(cpu_pct), 1),
            "cpu_per_core": [round(float(x), 1) for x in per_cpu],
            "cpu_temp_c": _read_cpu_temp_c(),
            "mem_total_bytes": vm.total,
            "mem_used_bytes": vm.used,
            "mem_percent": round(float(vm.percent), 1),
            "disk_total_bytes": disk.total,
            "disk_free_bytes": disk.free,
            "disk_percent": round((disk.used / disk.total) * 100.0, 1) if disk.total else 0.0,
        },
        "dependencies": {
            "ffmpeg": {"ok": ffmpeg_ok, "path": ffmpeg_bin},
            "ffprobe": {"ok": ffprobe_ok, "path": ffprobe_bin},
            "packages": pkgs,
            "active_engine": active_engine,
            "active_engine_ready": bool(pkgs.get(active_engine) and model_ready),
            "active_model_ready": model_ready,
        },
        "worker": svc.worker.get_status(),
        "watcher": svc.watcher.get_status(),
        "stats": svc.db.get_stats(),
    }


@router.get("/fs")
async def browse_filesystem(
    request: Request,
    path: str = Query(default="", description="Directory to list; empty returns NAS root shortcuts."),
) -> dict[str, Any]:
    svc = _get_services(request)
    cfg = svc.config_manager.get()

    accessible_paths = svc.paths.fnos_accessible_paths
    share_paths = svc.paths.fnos_share_paths

    shortcuts: list[dict[str, Any]] = []
    seen_shortcuts: set[str] = set()

    def _add_shortcut(label: str, p: str, kind: str) -> None:
        norm = p.rstrip("/") or "/"
        if norm not in seen_shortcuts:
            seen_shortcuts.add(norm)
            shortcuts.append({"label": label, "path": p, "kind": kind})

    for p in accessible_paths:
        pp = Path(p)
        _add_shortcut(f"⭐ 飞牛已授权: {pp.name or p}", p, "fnos_authorized")
    for p in share_paths:
        pp = Path(p)
        _add_shortcut(f"应用共享: {pp.name or p}", p, "fnos_share")

    if os.name == "posix":
        for vol_idx in range(1, 10):
            vp = Path(f"/vol{vol_idx}")
            if vp.exists() and vp.is_dir():
                _add_shortcut(f"存储空间 {vol_idx} (/vol{vol_idx})", str(vp), "volume")
                # Surface readable fnOS personal user home dirs (/vol1/1000, /vol1/1001...)
                try:
                    for sub in sorted(vp.iterdir()):
                        if sub.is_dir() and sub.name.isdigit() and os.access(sub, os.R_OK):
                            _add_shortcut(f"个人文件 ({sub})", str(sub), "personal")
                except OSError:
                    pass
        if not shortcuts:
            _add_shortcut("根目录 (/)", "/", "root")
    else:
        for drv in "CDEFGH":
            dp = Path(f"{drv}:\\")
            if dp.exists():
                _add_shortcut(f"本地磁盘 ({drv}:)", str(dp), "volume")

    if not path:
        default_root = (
            accessible_paths[0]
            if accessible_paths
            else (shortcuts[0]["path"] if shortcuts else str(Path.home()))
        )
        target = Path(default_root)
    else:
        target = Path(path)

    # Synthesize virtual child entries along ancestors of authorized paths (e.g. /vol1 -> 1000 -> Movies
    # when fnOS granted ACL directly to /vol1/1000/Movies without list permission on /vol1/1000).
    virtual_children: dict[str, dict[str, Any]] = {}
    target_norm = str(target).rstrip("/\\") or "/"
    for ap in accessible_paths:
        ap_path = Path(ap)
        try:
            rel = ap_path.relative_to(target)
        except ValueError:
            continue
        if rel.parts:
            first = rel.parts[0]
            child_path = target / first
            key = str(child_path)
            is_final = len(rel.parts) == 1
            virtual_children[key] = {
                "name": first,
                "path": key,
                "readable": os.access(child_path, os.R_OK) or True,
                "writable": os.access(child_path, os.W_OK) if is_final else False,
                "authorized": is_final,
                "virtual_ancestor": not is_final,
            }

    if not target.exists() and not virtual_children:
        return {
            "current_path": str(target),
            "parent_path": str(target.parent) if target.parent != target else "",
            "exists": False,
            "readable": False,
            "writable": False,
            "shortcuts": shortcuts,
            "accessible_paths": accessible_paths,
            "dirs": [],
            "videos": [],
            "error": "目录不存在或无权限访问",
        }

    dirs_map: dict[str, dict[str, Any]] = dict(virtual_children)
    videos: list[dict[str, Any]] = []
    error_msg = ""

    if target.exists() and target.is_dir():
        try:
            for entry in sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
                if entry.name.startswith(".") or entry.name in ("@eaDir", "#recycle"):
                    continue
                try:
                    if entry.is_dir():
                        key = str(entry)
                        if key not in dirs_map:
                            dirs_map[key] = {
                                "name": entry.name,
                                "path": key,
                                "readable": os.access(entry, os.R_OK),
                                "writable": os.access(entry, os.W_OK),
                                "authorized": any(
                                    key.rstrip("/") == ap.rstrip("/") for ap in accessible_paths
                                ),
                            }
                    elif entry.is_file() and is_video_file(entry, cfg.watcher):
                        videos.append(
                            {
                                "name": entry.name,
                                "path": str(entry),
                                "size": entry.stat().st_size,
                            }
                        )
                except OSError:
                    continue
        except PermissionError:
            if not virtual_children:
                error_msg = (
                    "无权直接列出该父目录。如果已授权其子目录，请点击上方「⭐ 飞牛已授权」快捷入口，"
                    "或在飞牛「应用中心 -> AutoSRT -> 应用设置」授予权限后重启一次 AutoSRT。"
                )
        except OSError as exc:
            if not virtual_children:
                error_msg = str(exc)

    dirs = sorted(dirs_map.values(), key=lambda d: (not d.get("authorized", False), d["name"].lower()))

    return {
        "current_path": str(target),
        "parent_path": str(target.parent) if target.parent != target else "",
        "exists": target.exists() or bool(virtual_children),
        "readable": os.access(target, os.R_OK) or bool(virtual_children),
        "writable": os.access(target, os.W_OK),
        "shortcuts": shortcuts,
        "accessible_paths": accessible_paths,
        "dirs": dirs[:200],
        "videos": videos[:200],
        "error": error_msg,
    }


@router.get("/events")
async def sse_events(request: Request) -> StreamingResponse:
    """Server-Sent Events stream pushing real-time task progress, logs, and status updates."""
    svc = _get_services(request)

    async def _generator():
        yield f"event: hello\ndata: {json.dumps({'ok': True, 'worker': svc.worker.get_status(), 'watcher': svc.watcher.get_status()}, ensure_ascii=False)}\n\n"
        queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(maxsize=256)
        svc.broadcaster._subscribers.add(queue)
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event_type, payload = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            svc.broadcaster._subscribers.discard(queue)

    return StreamingResponse(
        _generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
