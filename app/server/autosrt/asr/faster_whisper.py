"""faster-whisper ASR engine (CTranslate2 INT8 + Silero-VAD) tuned for Intel N100."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from ..config import AppConfig
from ..media.srt import SubtitleCue, has_meaningful_speech, normalize_asr_language_code, refine_cues
from .base import AsrEngineError, AsrResult, BaseAsrEngine, CancelCheck, ProgressCallback
from .model_manager import ModelManager


class FasterWhisperEngine(BaseAsrEngine):
    """CTranslate2 INT8 Whisper engine for high-accuracy English/European subtitle transcription."""

    name = "faster_whisper"

    def __init__(self, cfg: AppConfig, models_dir: Path) -> None:
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError as exc:
            raise AsrEngineError(
                "未安装 faster-whisper 依赖，请在「模型中心」点击一键安装或执行 pip install faster-whisper"
            ) from exc

        self._cfg = cfg
        self._model_name = cfg.asr.whisper_model

        if cfg.network.use_cn_mirror and cfg.network.hf_endpoint:
            os.environ["HF_ENDPOINT"] = cfg.network.hf_endpoint

        mm = ModelManager(models_dir)
        local_dir = mm.resolve_whisper_model_path(self._model_name)
        model_ref = str(local_dir) if local_dir else self._model_name
        download_root = str(models_dir / "whisper_cache")
        Path(download_root).mkdir(parents=True, exist_ok=True)

        self._model = WhisperModel(
            model_ref,
            device="cpu",
            compute_type=cfg.asr.whisper_compute_type,
            cpu_threads=cfg.asr.cpu_threads,
            num_workers=1,
            download_root=download_root,
        )

    def transcribe(
        self,
        wav_path: Path,
        *,
        language_hint: str = "",
        progress_cb: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> AsrResult:
        if not wav_path.exists():
            raise AsrEngineError(f"待识别音频文件不存在: {wav_path}")

        explicit_lang = normalize_asr_language_code(self._cfg.asr.language)
        hint_lang = normalize_asr_language_code(language_hint)
        lang = explicit_lang or hint_lang or None
        vad_params = {
            "threshold": float(self._cfg.asr.vad_threshold),
            "min_silence_duration_ms": int(self._cfg.asr.vad_min_silence_ms),
            "min_speech_duration_ms": int(self._cfg.asr.vad_min_speech_ms),
            "max_speech_duration_s": float(self._cfg.asr.vad_max_speech_s),
            "speech_pad_ms": 250,
        }

        segments, info = self._model.transcribe(
            str(wav_path),
            language=lang,
            beam_size=self._cfg.asr.whisper_beam_size,
            vad_filter=self._cfg.asr.whisper_vad_filter,
            vad_parameters=vad_params,
            condition_on_previous_text=False,
        )

        total_dur = max(1.0, float(getattr(info, "duration", 0.0) or 1.0))
        detected_lang = str(getattr(info, "language", "") or lang or "auto")
        raw_cues: list[SubtitleCue] = []
        last_pct = -1.0

        for seg in segments:
            if cancel_check and cancel_check():
                raise asyncio.CancelledError("任务已取消，已停止 faster-whisper 识别")

            text = (seg.text or "").strip()
            if text and has_meaningful_speech(text):
                raw_cues.append(
                    SubtitleCue(
                        index=len(raw_cues) + 1,
                        start=float(seg.start),
                        end=float(seg.end),
                        text=text,
                    )
                )

            pct = min(99.0, (float(seg.end) / total_dur) * 100.0)
            if progress_cb and (pct - last_pct >= 2.0):
                last_pct = pct
                progress_cb(
                    pct,
                    f"faster-whisper ({self._model_name}) 识别中 ({pct:.0f}% · 已识别 {len(raw_cues)} 句)",
                )

        cues = refine_cues(
            raw_cues,
            max_chars=max(42, min(60, self._cfg.output.max_line_chars + 6)),
            max_duration=6.5,
            dominant_lang=detected_lang,
        )
        if progress_cb:
            progress_cb(100.0, f"faster-whisper 识别完成，共 {len(cues)} 条原文字幕")

        return AsrResult(
            cues=cues,
            detected_language=detected_lang,
            duration_sec=total_dur,
            engine_name="faster_whisper",
            model_name=f"whisper-{self._model_name}",
        )

    def unload(self) -> None:
        self._model = None
