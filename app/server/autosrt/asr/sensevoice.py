"""SenseVoiceSmall ASR engine powered by sherpa-onnx INT8 + streaming Silero-VAD."""

from __future__ import annotations

import asyncio
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from ..config import AppConfig
from ..media.srt import SubtitleCue, clean_sensevoice_text, refine_cues
from .base import AsrEngineError, AsrResult, BaseAsrEngine, CancelCheck, ProgressCallback
from .model_manager import MODEL_CATALOG


class SenseVoiceEngine(BaseAsrEngine):
    """Streaming Silero-VAD + SenseVoiceSmall offline recognizer tuned for Intel N100."""

    name = "sensevoice"

    def __init__(self, cfg: AppConfig, models_dir: Path) -> None:
        try:
            import sherpa_onnx  # type: ignore
        except ImportError as exc:
            raise AsrEngineError(
                "未安装 sherpa-onnx 依赖，请在「模型中心」点击一键安装或执行 pip install sherpa-onnx"
            ) from exc

        self._sherpa = sherpa_onnx
        self._cfg = cfg
        self._models_dir = Path(models_dir)
        self._model_id = cfg.asr.sensevoice_model

        sv_spec = MODEL_CATALOG[self._model_id]
        vad_spec = MODEL_CATALOG["silero-vad"]
        sv_dir = self._models_dir / sv_spec.subdir
        vad_path = self._models_dir / vad_spec.subdir / "silero_vad.onnx"

        model_file = sv_dir / sv_spec.required_files[0]
        tokens_file = sv_dir / "tokens.txt"

        if not model_file.exists() or not tokens_file.exists():
            raise AsrEngineError(
                f"缺少 SenseVoiceSmall 模型文件 ({model_file})，请先在「模型中心」下载 {sv_spec.name}"
            )
        if not vad_path.exists():
            raise AsrEngineError(
                f"缺少 Silero VAD 模型文件 ({vad_path})，请先在「模型中心」下载 Silero VAD"
            )

        lang_arg = "" if cfg.asr.language in ("", "auto") else cfg.asr.language
        self._vad_path = vad_path
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_file),
            tokens=str(tokens_file),
            num_threads=cfg.asr.cpu_threads,
            use_itn=cfg.asr.sensevoice_use_itn,
            language=lang_arg,
            debug=False,
        )

    def _create_vad(self):
        vad_cfg = self._sherpa.VadModelConfig()
        vad_cfg.sample_rate = 16000
        vad_cfg.num_threads = 1
        vad_cfg.silero_vad.model = str(self._vad_path)
        vad_cfg.silero_vad.threshold = float(self._cfg.asr.vad_threshold)
        vad_cfg.silero_vad.min_silence_duration = float(self._cfg.asr.vad_min_silence_ms) / 1000.0
        vad_cfg.silero_vad.min_speech_duration = float(self._cfg.asr.vad_min_speech_ms) / 1000.0
        vad_cfg.silero_vad.window_size = 512
        if hasattr(vad_cfg.silero_vad, "max_speech_duration"):
            vad_cfg.silero_vad.max_speech_duration = float(self._cfg.asr.vad_max_speech_s)
        return self._sherpa.VoiceActivityDetector(config=vad_cfg, buffer_size_in_seconds=60)

    def transcribe(
        self,
        wav_path: Path,
        *,
        progress_cb: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> AsrResult:
        if not wav_path.exists():
            raise AsrEngineError(f"待识别音频文件不存在: {wav_path}")

        vad = self._create_vad()
        raw_cues: list[SubtitleCue] = []
        lang_votes: Counter[str] = Counter()
        window_size = 512

        def _is_vad_empty() -> bool:
            if hasattr(vad, "empty"):
                return bool(vad.empty())
            return bool(vad.is_empty())

        def _drain_vad_segments(sample_rate: int) -> None:
            while not _is_vad_empty():
                seg = vad.front
                start_sec = float(seg.start) / float(sample_rate)
                samples = np.asarray(seg.samples, dtype=np.float32)
                duration = len(samples) / float(sample_rate)
                vad.pop()

                if duration < 0.12 or samples.size == 0:
                    continue

                stream = self._recognizer.create_stream()
                stream.accept_waveform(sample_rate, samples)
                if hasattr(self._recognizer, "decode_stream"):
                    self._recognizer.decode_stream(stream)
                else:
                    self._recognizer.decode(stream)
                raw_text = getattr(stream.result, "text", "") or ""
                clean_text, lang = clean_sensevoice_text(raw_text)
                if not lang:
                    raw_lang = getattr(stream.result, "lang", "") or ""
                    if raw_lang:
                        _, parsed_lang = clean_sensevoice_text(raw_lang)
                        lang = parsed_lang or raw_lang.strip().lower()
                if lang and lang != "nospeech":
                    lang_votes[lang] += max(1, len(clean_text))
                if clean_text:
                    raw_cues.append(
                        SubtitleCue(
                            index=len(raw_cues) + 1,
                            start=start_sec,
                            end=start_sec + duration,
                            text=clean_text,
                        )
                    )

        with sf.SoundFile(str(wav_path), mode="r") as audio_file:
            sample_rate = audio_file.samplerate
            if sample_rate != 16000:
                raise AsrEngineError(f"SenseVoiceSmall 需要 16000Hz 音频，但输入为 {sample_rate}Hz")

            total_frames = max(1, len(audio_file))
            duration_sec = total_frames / float(sample_rate)
            processed_frames = 0
            last_reported_pct = -1.0
            remainder = np.empty(0, dtype=np.float32)

            # Use an exact multiple of window_size (512 * 64 = 32768) so we NEVER pad zeros mid-stream
            # (mid-stream zero padding would cause cumulative timestamp drift on long movies).
            block_frames = window_size * 64
            for block in audio_file.blocks(blocksize=block_frames, dtype="float32", always_2d=False):
                if cancel_check and cancel_check():
                    raise asyncio.CancelledError("任务已取消，已停止 SenseVoiceSmall 识别")

                if block.ndim > 1:
                    block = block.mean(axis=1)
                block = np.ascontiguousarray(block, dtype=np.float32)

                if remainder.size > 0:
                    buf = np.concatenate((remainder, block))
                else:
                    buf = block

                n = len(buf)
                usable = (n // window_size) * window_size
                for offset in range(0, usable, window_size):
                    vad.accept_waveform(buf[offset : offset + window_size])
                remainder = buf[usable:].copy() if usable < n else np.empty(0, dtype=np.float32)

                _drain_vad_segments(sample_rate)

                processed_frames += len(block)
                pct = min(99.0, (processed_frames / total_frames) * 100.0)
                if progress_cb and (pct - last_reported_pct >= 2.0 or pct >= 99.0):
                    last_reported_pct = pct
                    progress_cb(
                        pct,
                        f"SenseVoiceSmall 识别中 ({pct:.0f}% · 已识别 {len(raw_cues)} 句)",
                    )

            # Pad trailing samples at most ONCE at true end-of-file
            if remainder.size > 0:
                padded = np.zeros(window_size, dtype=np.float32)
                padded[: remainder.size] = remainder
                vad.accept_waveform(padded)

            vad.flush()
            _drain_vad_segments(sample_rate)

        cues = refine_cues(raw_cues, max_chars=max(50, self._cfg.output.max_line_chars * 2), max_duration=9.5)
        detected_lang = lang_votes.most_common(1)[0][0] if lang_votes else (self._cfg.asr.language or "auto")
        if progress_cb:
            progress_cb(100.0, f"SenseVoiceSmall 识别完成，共 {len(cues)} 条原文字幕")

        return AsrResult(
            cues=cues,
            detected_language=detected_lang,
            duration_sec=duration_sec,
            engine_name="sensevoice",
            model_name=self._model_id,
        )

    def unload(self) -> None:
        self._recognizer = None
