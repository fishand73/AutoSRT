"""Configuration models and persistent fnOS-aware settings manager."""

from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field


DEFAULT_VIDEO_EXTENSIONS = [
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".wmv",
    ".flv",
    ".webm",
    ".m4v",
    ".ts",
    ".m2ts",
    ".rmvb",
]

DEFAULT_ZH_SUFFIXES = [
    ".zh.srt",
    ".zh.ass",
    ".zh-cn.srt",
    ".zh-cn.ass",
    ".zh-hans.srt",
    ".zh-hans.ass",
    ".zh-hant.srt",
    ".zh-hant.ass",
    ".zh-tw.srt",
    ".zh-tw.ass",
    ".zh-hk.srt",
    ".zh-hk.ass",
    ".zh-en.srt",
    ".zh-en.ass",
    ".chs.srt",
    ".chs.ass",
    ".cht.srt",
    ".cht.ass",
    ".sc.srt",
    ".sc.ass",
    ".tc.srt",
    ".tc.ass",
    ".chi.srt",
    ".chi.ass",
    ".zho.srt",
    ".zho.ass",
    ".中文.srt",
    ".中文.ass",
    ".简中.srt",
    ".简中.ass",
    ".双语.srt",
    ".双语.ass",
]

DEFAULT_EXCLUDE_PATTERNS = [
    "@eaDir",
    "#recycle",
    ".Trash",
    ".DS_Store",
    "__MACOSX",
    ".tmp",
    ".part",
    ".!qB",
    "sample",
    "trailer",
]


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = Field(default=18680, ge=1024, le=65535)


class WatcherConfig(BaseModel):
    enabled: bool = True
    watch_dirs: list[str] = Field(default_factory=list)
    video_extensions: list[str] = Field(default_factory=lambda: list(DEFAULT_VIDEO_EXTENSIONS))
    exclude_patterns: list[str] = Field(default_factory=lambda: list(DEFAULT_EXCLUDE_PATTERNS))
    scan_interval_minutes: int = Field(default=15, ge=0, le=1440)
    stability_seconds: int = Field(default=10, ge=1, le=300)
    use_polling_fallback: bool = True
    auto_add_fnos_accessible_paths: bool = True


class ProbeConfig(BaseModel):
    skip_if_external_zh: bool = True
    skip_if_embedded_zh: bool = True
    external_zh_suffixes: list[str] = Field(default_factory=lambda: list(DEFAULT_ZH_SUFFIXES))
    ffmpeg_path: str = ""
    ffprobe_path: str = ""
    prefer_audio_languages: list[str] = Field(
        default_factory=lambda: ["eng", "jpn", "kor", "zho", "chi", "yue", "fra", "deu", "spa"]
    )
    skip_commentary_tracks: bool = True


class AsrConfig(BaseModel):
    engine: Literal["sensevoice", "faster_whisper"] = "sensevoice"
    cpu_threads: int = Field(default=4, ge=1, le=32)
    language: str = "auto"

    # SenseVoiceSmall (sherpa-onnx + Silero-VAD) settings
    sensevoice_model: Literal["sensevoice-int8", "sensevoice-fp32"] = "sensevoice-int8"
    sensevoice_use_itn: bool = True
    vad_threshold: float = Field(default=0.45, ge=0.1, le=0.95)
    vad_min_silence_ms: int = Field(default=350, ge=100, le=3000)
    vad_min_speech_ms: int = Field(default=250, ge=50, le=2000)
    vad_max_speech_s: float = Field(default=8.0, ge=2.0, le=25.0)

    # faster-whisper (CTranslate2 + Silero-VAD) settings
    whisper_model: Literal["tiny", "base", "small", "medium", "large-v3-turbo"] = "small"
    whisper_compute_type: Literal["int8", "int8_float32", "float32"] = "int8"
    whisper_beam_size: int = Field(default=5, ge=1, le=10)
    whisper_vad_filter: bool = True

    # N100 RAM conservation
    unload_model_after_idle_s: int = Field(default=300, ge=0, le=86400)


class LlmConfig(BaseModel):
    enabled: bool = True
    provider: Literal["gemini", "openai_compatible"] = "gemini"
    api_key: str = ""
    base_url: str = ""
    glossary_model: str = "gemini-4-hydrogen"
    translate_model: str = "gemini-4-hydrogen"
    target_language: str = "简体中文"
    style_preset: Literal["film_natural", "anime", "documentary", "literal"] = "film_natural"
    custom_prompt: str = ""
    chunk_size: int = Field(default=60, ge=20, le=120)
    context_lines: int = Field(default=5, ge=0, le=15)
    max_concurrency: int = Field(default=4, ge=1, le=16)
    temperature: float = Field(default=0.25, ge=0.0, le=1.5)
    request_timeout_s: int = Field(default=120, ge=15, le=600)
    max_retries: int = Field(default=3, ge=0, le=8)
    disable_thinking: bool = True
    skip_translation_if_source_is_zh: bool = True


class OutputConfig(BaseModel):
    format_mode: Literal["zh", "bilingual_zh_top", "bilingual_orig_top", "both"] = "zh"
    zh_suffix: str = ".zh.srt"
    bilingual_suffix: str = ".zh-en.srt"
    keep_orig_srt: bool = True
    save_glossary_sidecar: bool = False
    clean_audio_temp: bool = True
    use_nfo_metadata: bool = True
    max_line_chars: int = Field(default=42, ge=16, le=120)
    wrap_line_chars: int = Field(default=22, ge=0, le=80)


class ScheduleConfig(BaseModel):
    idle_only_enabled: bool = False
    quiet_hours_start: str = "01:00"
    quiet_hours_end: str = "07:00"
    nice_level: int = Field(default=10, ge=0, le=19)
    max_cpu_percent_pause: int = Field(default=0, ge=0, le=99)


class NetworkConfig(BaseModel):
    use_cn_mirror: bool = True
    hf_endpoint: str = "https://hf-mirror.com"
    github_proxy: str = "https://gh-proxy.com/"
    http_proxy: str = ""


class AppConfig(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    watcher: WatcherConfig = Field(default_factory=WatcherConfig)
    probe: ProbeConfig = Field(default_factory=ProbeConfig)
    asr: AsrConfig = Field(default_factory=AsrConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    network: NetworkConfig = Field(default_factory=NetworkConfig)


class RuntimePaths:
    """Resolves fnOS TRIM_* directories or local dev directories cleanly."""

    def __init__(self) -> None:
        base_server = Path(__file__).resolve().parent.parent
        self.app_dest = Path(os.environ.get("AUTOSRT_APP_DEST", str(base_server.parent)))
        self.data_dir = Path(
            os.environ.get("AUTOSRT_DATA_DIR")
            or os.environ.get("TRIM_PKGVAR")
            or str(base_server / "data")
        )
        self.config_dir = Path(
            os.environ.get("AUTOSRT_CONFIG_DIR")
            or os.environ.get("TRIM_PKGETC")
            or str(self.data_dir / "etc")
        )
        self.tmp_dir = Path(
            os.environ.get("AUTOSRT_TMP_DIR")
            or os.environ.get("TRIM_PKGTMP")
            or str(self.data_dir / "tmp")
        )
        self.models_dir = self.data_dir / "models"
        self.logs_dir = self.data_dir / "logs"
        self.db_path = self.data_dir / "autosrt.db"
        self.config_path = self.config_dir / "config.json"
        self.fnos_paths_file = self.config_dir / "fnos_paths.json"
        self.venv_dir = Path(os.environ.get("AUTOSRT_VENV_DIR", str(self.data_dir / "venv")))
        self.is_fnos = os.environ.get("AUTOSRT_FNOS_ENV") == "1" or bool(os.environ.get("TRIM_APPDEST"))

        for d in (self.data_dir, self.config_dir, self.tmp_dir, self.models_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)

    def _read_fnos_paths_snapshot(self) -> dict[str, Any]:
        if self.fnos_paths_file.exists():
            try:
                return json.loads(self.fnos_paths_file.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    @property
    def fnos_accessible_paths(self) -> list[str]:
        found: list[str] = []

        def _add(p: str) -> None:
            norm = p.strip().rstrip("/") or ("/" if p.strip() == "/" else "")
            if norm and norm not in found:
                found.append(norm)

        # 1. Live snapshot updated by cmd/config_callback & cmd/main (no restart required)
        snap = self._read_fnos_paths_snapshot()
        for p in snap.get("accessible_paths") or []:
            if isinstance(p, str):
                _add(p)

        # Also inspect any other TRIM_* path env vars recorded in snapshot or process env
        # pointing to user storage volumes (excluding internal @app* dirs)
        internal_markers = ("/@appcenter/", "/@appdata/", "/@appconf/", "/@apptemp/", "/@apphome/")
        trim_sources: dict[str, str] = {}
        if isinstance(snap.get("trim_env"), dict):
            for k, v in snap["trim_env"].items():
                if isinstance(v, str):
                    trim_sources[k] = v
        for k, v in os.environ.items():
            if k.startswith(("TRIM_", "AUTOSRT_")):
                trim_sources[k] = v

        for k, v in trim_sources.items():
            if "SHARE" in k.upper() or "APP_DEST" in k.upper() or "APPDEST" in k.upper():
                continue
            for part in v.split(":"):
                cand = part.strip()
                if cand.startswith("/vol") and not any(m in cand for m in internal_markers):
                    _add(cand)

        # 2. Explicit process environment variables
        raw = os.environ.get("AUTOSRT_ACCESSIBLE_PATHS") or os.environ.get("TRIM_DATA_ACCESSIBLE_PATHS") or ""
        for p in raw.split(":"):
            _add(p)

        # 3. Inspect fnOS /var/apps/autosrt/shares or share symlinks if present
        for link_root in (Path("/var/apps/autosrt/shares"), Path("/var/apps/autosrt/share")):
            if link_root.exists() and link_root.is_dir():
                try:
                    for entry in sorted(link_root.iterdir()):
                        if entry.is_symlink() or entry.is_dir():
                            try:
                                resolved = str(entry.resolve())
                                if os.access(resolved, os.R_OK):
                                    _add(resolved)
                            except OSError:
                                pass
                except OSError:
                    pass

        return found

    @property
    def fnos_share_paths(self) -> list[str]:
        found: list[str] = []
        snap = self._read_fnos_paths_snapshot()
        for p in snap.get("share_paths") or []:
            if isinstance(p, str) and p.strip() and p.strip() not in found:
                found.append(p.strip())
        raw = os.environ.get("AUTOSRT_SHARE_PATHS") or os.environ.get("TRIM_DATA_SHARE_PATHS") or ""
        for p in raw.split(":"):
            s = p.strip()
            if s and s not in found:
                found.append(s)
        return found


def find_binary(name: str, configured: str = "") -> str:
    """Find ffmpeg/ffprobe across user config, fnOS /usr/trim/bin, and system PATH."""
    if configured and Path(configured).exists():
        return configured
    candidates = [
        shutil.which(name),
        f"/usr/trim/bin/{name}",
        f"/usr/local/bin/{name}",
        f"/usr/bin/{name}",
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            return str(cand)
    return name


def mask_secret(secret: str) -> str:
    if not secret:
        return ""
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}{'*' * (len(secret) - 8)}{secret[-4:]}"


class ConfigManager:
    """Thread-safe configuration loader/saver with change listeners."""

    def __init__(self, paths: RuntimePaths | None = None) -> None:
        self.paths = paths or RuntimePaths()
        self._lock = threading.RLock()
        self._listeners: list[Callable[[AppConfig], None]] = []
        self._config: AppConfig = self._load()

    def _load(self) -> AppConfig:
        data: dict[str, Any] = {}
        if self.paths.config_path.exists():
            try:
                data = json.loads(self.paths.config_path.read_text(encoding="utf-8"))
            except Exception:
                data = {}

        cfg = AppConfig.model_validate(data)

        # Auto-bootstrap watch_dirs from fnOS authorized folders on first run
        if cfg.watcher.auto_add_fnos_accessible_paths and not cfg.watcher.watch_dirs:
            accessible = self.paths.fnos_accessible_paths
            if accessible:
                cfg.watcher.watch_dirs = list(accessible)

        # Save materialized config if it did not exist yet
        if not self.paths.config_path.exists():
            self._write_file(cfg)
        return cfg

    def _write_file(self, cfg: AppConfig) -> None:
        self.paths.config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.paths.config_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(cfg.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, self.paths.config_path)

    def get(self) -> AppConfig:
        with self._lock:
            return self._config.model_copy(deep=True)

    def get_public_dict(self) -> dict[str, Any]:
        """Return config dict with masked API key plus an indicator flag."""
        cfg = self.get()
        data = cfg.model_dump(mode="json")
        raw_key = cfg.llm.api_key
        data["llm"]["has_api_key"] = bool(raw_key)
        data["llm"]["api_key_masked"] = mask_secret(raw_key)
        data["llm"]["api_key"] = ""
        return data

    def update(self, patch: dict[str, Any]) -> AppConfig:
        """Deep-merge partial settings patch, preserving API key if omitted/blank unless explicitly cleared."""
        with self._lock:
            current = self._config.model_dump(mode="json")
            clear_key = False
            if isinstance(patch.get("llm"), dict):
                llm_patch = dict(patch["llm"])
                clear_key = bool(llm_patch.pop("clear_api_key", False))
                llm_patch.pop("has_api_key", None)
                llm_patch.pop("api_key_masked", None)
                if not clear_key and llm_patch.get("api_key") in ("", None):
                    llm_patch.pop("api_key", None)
                patch = {**patch, "llm": llm_patch}

            merged = _deep_merge(current, patch)
            if clear_key:
                merged["llm"]["api_key"] = ""

            new_cfg = AppConfig.model_validate(merged)
            self._write_file(new_cfg)
            self._config = new_cfg
            listeners = list(self._listeners)

        for cb in listeners:
            try:
                cb(new_cfg.model_copy(deep=True))
            except Exception:
                pass
        return new_cfg.model_copy(deep=True)

    def on_change(self, callback: Callable[[AppConfig], None]) -> None:
        with self._lock:
            self._listeners.append(callback)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result
