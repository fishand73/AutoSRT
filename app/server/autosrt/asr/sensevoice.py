"""SenseVoiceSmall ASR engine powered by sherpa-onnx INT8 + two-phase padded Silero-VAD + auto language lock."""

from __future__ import annotations

import asyncio
import gc
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from ..config import AppConfig
from ..media.srt import (
    SubtitleCue,
    clean_sensevoice_text,
    normalize_asr_language_code,
    refine_cues,
)
from .base import AsrEngineError, AsrResult, BaseAsrEngine, CancelCheck, ProgressCallback
from .model_manager import MODEL_CATALOG


SENSEVOICE_SUPPORTED_LANGS = {"zh", "en", "ja", "ko", "yue"}
SPEECH_PAD_SECONDS = 0.20


def expand_padded_spans(
    spans: list[tuple[int, int]],
    *,
    total_frames: int,
    pad_samples: int,
) -> list[tuple[int, int]]:
    """Expand VAD (start, end) sample spans by ±pad_samples without overlapping adjacent spans."""
    if not spans:
        return []
    expanded: list[tuple[int, int]] = []
    n = len(spans)
    for idx, (s, e) in enumerate(spans):
        prev_e = spans[idx - 1][1] if idx > 0 else 0
        next_s = spans[idx + 1][0] if idx + 1 < n else total_frames
        # Allow up to half the gap between neighboring spans so we never steal neighbor speech
        left_room = (s - prev_e) // 2 if idx > 0 else s
        right_room = (next_s - e) // 2 if idx + 1 < n else (total_frames - e)
        left_pad = min(pad_samples, max(0, left_room))
        right_pad = min(pad_samples, max(0, right_room))
        ns = max(0, s - left_pad)
        ne = min(total_frames, e + right_pad)
        if ne > ns:
            expanded.append((ns, ne))
    return expanded


class SenseVoiceEngine(BaseAsrEngine):
    """Streaming Silero-VAD with real ±200ms audio padding + SenseVoiceSmall with automatic language lock."""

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

        self._model_file = model_file
        self._tokens_file = tokens_file
        self._vad_path = vad_path
        self._recognizer = None
        self._recognizer_lang: str | None = None

    def _ensure_recognizer(self, language_code: str):
        """Lazily load or switch OfflineRecognizer to a locked language while holding at most 1 model in RAM."""
        norm = language_code if language_code in SENSEVOICE_SUPPORTED_LANGS else ""
        if self._recognizer is not None and self._recognizer_lang == norm:
            return self._recognizer

        if self._recognizer is not None:
            self._recognizer = None
            self._recognizer_lang = None
            gc.collect()

        self._recognizer = self._sherpa.OfflineRecognizer.from_sense_voice(
            model=str(self._model_file),
            tokens=str(self._tokens_file),
            num_threads=self._cfg.asr.cpu_threads,
            use_itn=self._cfg.asr.sensevoice_use_itn,
            language=norm,
            debug=False,
        )
        self._recognizer_lang = norm
        return self._recognizer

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

    def _decode_samples(self, recognizer, sample_rate: int, samples: np.ndarray) -> tuple[str, str]:
        stream = recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        if hasattr(recognizer, "decode_stream"):
            recognizer.decode_stream(stream)
        else:
            recognizer.decode(stream)
        raw_text = getattr(stream.result, "text", "") or ""
        clean_text, lang = clean_sensevoice_text(raw_text)
        if not lang:
            raw_lang = getattr(stream.result, "lang", "") or ""
            if raw_lang:
                _, parsed_lang = clean_sensevoice_text(raw_lang)
                lang = parsed_lang or raw_lang.strip().lower()
        return clean_text, lang

    def _collect_vad_spans(
        self,
        wav_path: Path,
        *,
        progress_cb: ProgressCallback | None,
        cancel_check: CancelCheck | None,
    ) -> tuple[list[tuple[int, int]], int, int]:
        """Pass A: Stream WAV through Silero-VAD (zero mid-stream padding) to get exact speech sample spans."""
        vad = self._create_vad()
        window_size = 512
        raw_spans: list[tuple[int, int]] = []

        def _is_vad_empty() -> bool:
            if hasattr(vad, "empty"):
                return bool(vad.empty())
            return bool(vad.is_empty())

        def _drain() -> None:
            while not _is_vad_empty():
                seg = vad.front
                start_idx = int(seg.start)
                seg_len = len(seg.samples)
                vad.pop()
                if seg_len >= int(0.15 * 16000):
                    raw_spans.append((start_idx, start_idx + seg_len))

        with sf.SoundFile(str(wav_path), mode="r") as audio_file:
            sample_rate = audio_file.samplerate
            if sample_rate != 16000:
                raise AsrEngineError(f"SenseVoiceSmall 需要 16000Hz 音频，但输入为 {sample_rate}Hz")

            total_frames = max(1, len(audio_file))
            processed_frames = 0
            last_pct = -1.0
            remainder = np.empty(0, dtype=np.float32)

            # Exact multiple of window_size (512 * 64 = 32768) prevents cumulative timestamp drift
            block_frames = window_size * 64
            for block in audio_file.blocks(blocksize=block_frames, dtype="float32", always_2d=False):
                if cancel_check and cancel_check():
                    raise asyncio.CancelledError("任务已取消，已停止 SenseVoiceSmall 语音检测")

                if block.ndim > 1:
                    block = block.mean(axis=1)
                block = np.ascontiguousarray(block, dtype=np.float32)

                buf = np.concatenate((remainder, block)) if remainder.size > 0 else block
                n = len(buf)
                usable = (n // window_size) * window_size
                for offset in range(0, usable, window_size):
                    vad.accept_waveform(buf[offset : offset + window_size])
                remainder = buf[usable:].copy() if usable < n else np.empty(0, dtype=np.float32)

                _drain()
                processed_frames += len(block)
                pct = min(12.0, (processed_frames / total_frames) * 12.0)
                if progress_cb and pct - last_pct >= 2.0:
                    last_pct = pct
                    progress_cb(pct, f"Silero-VAD 语音分段中 ({int((processed_frames / total_frames) * 100)}% · {len(raw_spans)} 段)")

            if remainder.size > 0:
                padded = np.zeros(window_size, dtype=np.float32)
                padded[: remainder.size] = remainder
                vad.accept_waveform(padded)

            vad.flush()
            _drain()

        return raw_spans, sample_rate, total_frames

    def _detect_dominant_language(
        self,
        audio_file: sf.SoundFile,
        spans: list[tuple[int, int]],
        sample_rate: int,
        *,
        cancel_check: CancelCheck | None,
    ) -> str:
        """Probe up to 24 evenly distributed clear speech spans to lock the full video's primary language."""
        clear_spans = [sp for sp in spans if (sp[1] - sp[0]) >= int(0.8 * sample_rate)]
        candidates = clear_spans if len(clear_spans) >= 6 else spans
        if not candidates:
            return ""

        max_probes = min(24, len(candidates))
        if len(candidates) <= max_probes:
            picked = candidates
        else:
            step = len(candidates) / float(max_probes)
            picked = [candidates[int(i * step)] for i in range(max_probes)]

        auto_rec = self._ensure_recognizer("")
        votes: Counter[str] = Counter()
        count_hits: Counter[str] = Counter()

        for s, e in picked:
            if cancel_check and cancel_check():
                raise asyncio.CancelledError("任务已取消")
            audio_file.seek(s)
            samples = audio_file.read(e - s, dtype="float32", always_2d=False)
            if samples.ndim > 1:
                samples = samples.mean(axis=1)
            samples = np.ascontiguousarray(samples, dtype=np.float32)
            text, lang = self._decode_samples(auto_rec, sample_rate, samples)
            if text and lang in SENSEVOICE_SUPPORTED_LANGS:
                votes[lang] += max(1, len(text))
                count_hits[lang] += 1

        if not votes:
            return ""
        top_lang, top_weight = votes.most_common(1)[0]
        total_weight = sum(votes.values())
        if count_hits[top_lang] >= 3 and (top_weight / max(1, total_weight)) >= 0.55:
            return top_lang
        return ""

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

        raw_spans, sample_rate, total_frames = self._collect_vad_spans(
            wav_path,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )
        duration_sec = total_frames / float(sample_rate)

        pad_samples = int(SPEECH_PAD_SECONDS * sample_rate)
        padded_spans = expand_padded_spans(raw_spans, total_frames=total_frames, pad_samples=pad_samples)
        if not padded_spans:
            return AsrResult(
                cues=[],
                detected_language=normalize_asr_language_code(self._cfg.asr.language) or "auto",
                duration_sec=duration_sec,
                engine_name="sensevoice",
                model_name=self._model_id,
            )

        # Determine locked language: explicit setting > ffprobe track hint > auto-probed dominant language
        explicit_lang = normalize_asr_language_code(self._cfg.asr.language)
        hint_lang = normalize_asr_language_code(language_hint)
        locked_lang = ""
        if explicit_lang in SENSEVOICE_SUPPORTED_LANGS:
            locked_lang = explicit_lang
        elif not explicit_lang and hint_lang in SENSEVOICE_SUPPORTED_LANGS:
            locked_lang = hint_lang

        raw_cues: list[SubtitleCue] = []
        lang_votes: Counter[str] = Counter()

        with sf.SoundFile(str(wav_path), mode="r") as audio_file:
            if not locked_lang:
                if progress_cb:
                    progress_cb(13.0, "正在抽样探测全片主语种以锁定识别语言...")
                locked_lang = self._detect_dominant_language(
                    audio_file,
                    padded_spans,
                    sample_rate,
                    cancel_check=cancel_check,
                )

            recognizer = self._ensure_recognizer(locked_lang)
            lang_label = locked_lang or "auto"
            total_segs = len(padded_spans)
            last_pct = 12.0

            for idx, (s, e) in enumerate(padded_spans, start=1):
                if cancel_check and cancel_check():
                    raise asyncio.CancelledError("任务已取消，已停止 SenseVoiceSmall 识别")

                audio_file.seek(s)
                samples = audio_file.read(e - s, dtype="float32", always_2d=False)
                if samples.ndim > 1:
                    samples = samples.mean(axis=1)
                samples = np.ascontiguousarray(samples, dtype=np.float32)
                if samples.size == 0:
                    continue

                clean_text, lang = self._decode_samples(recognizer, sample_rate, samples)
                eff_lang = locked_lang or lang
                if eff_lang and eff_lang != "nospeech":
                    lang_votes[eff_lang] += max(1, len(clean_text))
                if clean_text:
                    raw_cues.append(
                        SubtitleCue(
                            index=len(raw_cues) + 1,
                            start=float(s) / float(sample_rate),
                            end=float(e) / float(sample_rate),
                            text=clean_text,
                        )
                    )

                pct = min(99.0, 14.0 + (idx / total_segs) * 85.0)
                if progress_cb and (pct - last_pct >= 2.0 or idx == total_segs):
                    last_pct = pct
                    progress_cb(
                        pct,
                        f"SenseVoiceSmall [{lang_label}] 识别中 ({idx}/{total_segs} 段 · 有效 {len(raw_cues)} 句)",
                    )

        detected_lang = (
            locked_lang
            or (lang_votes.most_common(1)[0][0] if lang_votes else "")
            or normalize_asr_language_code(self._cfg.asr.language)
            or "auto"
        )
        cues = refine_cues(
            raw_cues,
            max_chars=max(42, min(60, self._cfg.output.max_line_chars + 6)),
            max_duration=6.5,
            dominant_lang=detected_lang,
        )
        if progress_cb:
            progress_cb(100.0, f"SenseVoiceSmall [{detected_lang}] 识别完成，共 {len(cues)} 条有效原文字幕")

        return AsrResult(
            cues=cues,
            detected_language=detected_lang,
            duration_sec=duration_sec,
            engine_name="sensevoice",
            model_name=self._model_id,
        )

    def unload(self) -> None:
        self._recognizer = None
        self._recognizer_lang = None
