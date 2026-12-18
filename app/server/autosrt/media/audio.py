"""Async ffmpeg 16kHz mono audio extractor tuned for Intel N100 NAS."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Callable

from ..config import ProbeConfig, find_binary


class AudioExtractionError(RuntimeError):
    """Raised when ffmpeg fails to extract audio from a video."""


async def extract_audio_16k_mono(
    video_path: str | Path,
    output_wav: str | Path,
    probe_cfg: ProbeConfig,
    *,
    audio_ordinal: int = 0,
    nice_level: int = 10,
    cancel_check: Callable[[], bool] | None = None,
) -> Path:
    """Extract 16kHz mono PCM s16le WAV suitable for SenseVoiceSmall and faster-whisper."""
    src = Path(video_path)
    dst = Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = find_binary("ffmpeg", probe_cfg.ffmpeg_path)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-map",
        f"0:a:{audio_ordinal}",
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-threads",
        "2",
        str(dst),
    ]

    preexec = None
    if os.name == "posix" and nice_level > 0:
        level = min(max(int(nice_level), 0), 19)

        def _set_nice() -> None:
            try:
                os.nice(level)
            except OSError:
                pass

        preexec = _set_nice

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            preexec_fn=preexec,
        )
    except FileNotFoundError as exc:
        raise AudioExtractionError(f"未找到 ffmpeg 可执行文件 ({ffmpeg_bin})") from exc

    stderr_chunks: list[bytes] = []

    async def _read_stderr() -> None:
        assert proc.stderr is not None
        while True:
            chunk = await proc.stderr.read(4096)
            if not chunk:
                break
            stderr_chunks.append(chunk)

    stderr_task = asyncio.create_task(_read_stderr())
    try:
        while True:
            if cancel_check and cancel_check():
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    proc.kill()
                if dst.exists():
                    try:
                        dst.unlink()
                    except OSError:
                        pass
                raise asyncio.CancelledError("任务已取消，已终止 ffmpeg 音频抽取")

            try:
                await asyncio.wait_for(proc.wait(), timeout=0.5)
                break
            except asyncio.TimeoutError:
                continue
    finally:
        await stderr_task

    if proc.returncode != 0:
        err_msg = b"".join(stderr_chunks).decode("utf-8", errors="ignore").strip()
        if dst.exists():
            try:
                dst.unlink()
            except OSError:
                pass
        raise AudioExtractionError(f"ffmpeg 抽音失败 (exit={proc.returncode}): {err_msg or '未知错误'}")

    if not dst.exists() or dst.stat().st_size < 44:
        raise AudioExtractionError("ffmpeg 执行完成但生成的音频文件为空")

    return dst
