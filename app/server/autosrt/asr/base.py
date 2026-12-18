"""Base ASR interface and lazy-loading/auto-unloading engine manager for low-RAM NAS."""

from __future__ import annotations

import gc
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..config import AppConfig
from ..media.srt import SubtitleCue


class AsrEngineError(RuntimeError):
    """Raised when ASR model loading or inference fails."""


@dataclass
class AsrResult:
    cues: list[SubtitleCue]
    detected_language: str
    duration_sec: float
    engine_name: str
    model_name: str


ProgressCallback = Callable[[float, str], None]
CancelCheck = Callable[[], bool]


class BaseAsrEngine(ABC):
    name: str = "base"

    @abstractmethod
    def transcribe(
        self,
        wav_path: Path,
        *,
        language_hint: str = "",
        progress_cb: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> AsrResult:
        """Transcribe a 16kHz mono WAV file into timestamped SubtitleCues."""

    @abstractmethod
    def unload(self) -> None:
        """Release loaded weights from RAM."""


class AsrEngineManager:
    """Caches one active ASR model in RAM and unloads it after idle timeout (N100 friendly)."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir)
        self._lock = threading.RLock()
        self._engine: BaseAsrEngine | None = None
        self._fingerprint: str = ""
        self._last_used: float = 0.0

    def _compute_fingerprint(self, cfg: AppConfig) -> str:
        asr = cfg.asr
        if asr.engine == "sensevoice":
            return f"sensevoice|{asr.sensevoice_model}|{asr.cpu_threads}|{asr.language}|{asr.sensevoice_use_itn}"
        return f"faster_whisper|{asr.whisper_model}|{asr.whisper_compute_type}|{asr.cpu_threads}"

    def get_engine(self, cfg: AppConfig) -> BaseAsrEngine:
        with self._lock:
            fp = self._compute_fingerprint(cfg)
            if self._engine is not None and self._fingerprint == fp:
                self._last_used = time.monotonic()
                return self._engine

            self.unload()

            if cfg.asr.engine == "sensevoice":
                from .sensevoice import SenseVoiceEngine

                self._engine = SenseVoiceEngine(cfg=cfg, models_dir=self.models_dir)
            elif cfg.asr.engine == "faster_whisper":
                from .faster_whisper import FasterWhisperEngine

                self._engine = FasterWhisperEngine(cfg=cfg, models_dir=self.models_dir)
            else:
                raise AsrEngineError(f"不支持的 ASR 引擎类型: {cfg.asr.engine}")

            self._fingerprint = fp
            self._last_used = time.monotonic()
            return self._engine

    def mark_used(self) -> None:
        with self._lock:
            self._last_used = time.monotonic()

    def unload_if_idle(self, idle_timeout_s: int) -> bool:
        if idle_timeout_s <= 0:
            return False
        with self._lock:
            if self._engine is None:
                return False
            if time.monotonic() - self._last_used >= idle_timeout_s:
                self.unload()
                return True
            return False

    def unload(self) -> None:
        with self._lock:
            if self._engine is not None:
                try:
                    self._engine.unload()
                except Exception:
                    pass
                self._engine = None
                self._fingerprint = ""
                gc.collect()
