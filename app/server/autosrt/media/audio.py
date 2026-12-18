"""Async ffmpeg 16kHz mono audio extractor tuned for Intel N100 NAS."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Callable

from ..config import ProbeConfig, find_binary


class AudioExtractionError(RuntimeError):
    """Raised when ffmpeg fails to extract audio from a video."""


# Dynamic vocal loudness filter: cuts sub-80Hz rumble & >7.6kHz hiss, lifts quiet whispers up to +20dB without clipping
VOCAL_ENHANCE_FILTER = "highpass=f=80,lowpass=f=7600,dynaudnorm=f=150:g=15:p=0.9:m=10:s=5"


async def extract_audio_16k_mono(
    video_path: str | Path,
    output_wav: str | Path,
    probe_cfg: ProbeConfig,
    *,
    audio_ordinal: int = 0,
    nice_level: int = 10,
    audio_enhance: bool = True,
    cancel_check: Callable[[], bool] | None = None,
) -> Path:
    """Extract 16kHz mono PCM s16le WAV suitable for SenseVoiceSmall and faster-whisper."""
    src = Path(video_path)
    dst = Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = find_binary("ffmpeg", probe_cfg.ffmpeg_path)

    def _build_cmd(with_filter: bool) -> list[str]:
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
        ]
        if with_filter:
            cmd.extend(["-af", VOCAL_ENHANCE_FILTER])
        cmd.extend(
            [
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
        )
        return cmd

    preexec = None
    if os.name == "posix" and nice_level > 0:
        level = min(max(int(nice_level), 0), 19)

        def _set_nice() -> None:
            try:
                os.nice(level)
            except OSError:
                pass

        preexec = _set_nice

    async def _run_once(with_filter: bool) -> tuple[int, str]:
        cmd = _build_cmd(with_filter)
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

        err_msg = b"".join(stderr_chunks).decode("utf-8", errors="ignore").strip()
        return int(proc.returncode or 0), err_msg

    rc, err_msg = await _run_once(audio_enhance)
    # Graceful fallback if a stripped custom ffmpeg lacks dynaudnorm/highpass filters
    if rc != 0 and audio_enhance and any(k in err_msg.lower() for k in ("no such filter", "dynaudnorm", "highpass")):
        rc, err_msg = await _run_once(False)

    if rc != 0:
        if dst.exists():
            try:
                dst.unlink()
            except OSError:
                pass
        raise AudioExtractionError(f"ffmpeg 抽音失败 (exit={rc}): {err_msg or '未知错误'}")

    if not dst.exists() or dst.stat().st_size < 44:
        raise AudioExtractionError("ffmpeg 执行完成但生成的音频文件为空")

    return dst
