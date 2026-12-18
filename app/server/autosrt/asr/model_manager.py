"""ASR model catalog, mirror-aware downloader, disk inspection, and dependency checks."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import shutil
import sys
import tarfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from ..config import AppConfig


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    engine: str
    description: str
    size_mb: int
    recommended_n100: bool
    kind: str  # "single_file" | "tar_bz2" | "hf_whisper"
    subdir: str
    required_files: tuple[str, ...]
    official_url: str = ""
    hf_repo_id: str = ""


MODEL_CATALOG: dict[str, ModelSpec] = {
    "silero-vad": ModelSpec(
        id="silero-vad",
        name="Silero VAD v5 (ONNX)",
        engine="sensevoice",
        description="语音活动检测模型，SenseVoiceSmall 精准切片与时间戳必备（约 2.3MB）",
        size_mb=3,
        recommended_n100=True,
        kind="single_file",
        subdir="vad",
        required_files=("silero_vad.onnx",),
        official_url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
    ),
    "sensevoice-int8": ModelSpec(
        id="sensevoice-int8",
        name="SenseVoiceSmall INT8 多语种",
        engine="sensevoice",
        description="Intel N100 首选！中/英/日/韩/粤语支持，非自回归 INT8 量化，N100 可达 10x~17x 实时速率，仅占约 1GB 内存。",
        size_mb=160,
        recommended_n100=True,
        kind="tar_bz2",
        subdir="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17",
        required_files=("model.int8.onnx", "tokens.txt"),
        official_url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2",
    ),
    "sensevoice-fp32": ModelSpec(
        id="sensevoice-fp32",
        name="SenseVoiceSmall FP32 全精度",
        engine="sensevoice",
        description="全精度 ONNX 权重，体积较大，适合内存 >= 16GB 且追求极致原生精度的设备。",
        size_mb=890,
        recommended_n100=False,
        kind="tar_bz2",
        subdir="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        required_files=("model.onnx", "tokens.txt"),
        official_url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2",
    ),
    "speaker-campplus": ModelSpec(
        id="speaker-campplus",
        name="3D-Speaker CAM++ 声纹分离 (ONNX)",
        engine="diarization",
        description="轻量声纹特征提取模型（仅 ~27MB，中/英/日/韩通用），自动区分不同说话人 (S1/S2/S3…) 并注入两段式 AI 翻译，大幅提升多人对白人称与语气准确度。",
        size_mb=27,
        recommended_n100=True,
        kind="single_file",
        subdir="speaker",
        required_files=("3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",),
        official_url="https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
    ),
    "whisper-tiny": ModelSpec(
        id="whisper-tiny",
        name="faster-whisper Tiny (INT8)",
        engine="faster_whisper",
        description="超轻量 Whisper 模型，适合快速测试或极低负载后台识别。",
        size_mb=75,
        recommended_n100=False,
        kind="hf_whisper",
        subdir="whisper/tiny",
        required_files=("model.bin",),
        hf_repo_id="Systran/faster-whisper-tiny",
    ),
    "whisper-base": ModelSpec(
        id="whisper-base",
        name="faster-whisper Base (INT8)",
        engine="faster_whisper",
        description="轻量均衡版 Whisper，在 N100 上速度较快。",
        size_mb=145,
        recommended_n100=False,
        kind="hf_whisper",
        subdir="whisper/base",
        required_files=("model.bin",),
        hf_repo_id="Systran/faster-whisper-base",
    ),
    "whisper-small": ModelSpec(
        id="whisper-small",
        name="faster-whisper Small (INT8)",
        engine="faster_whisper",
        description="Intel N100 欧美剧推荐！INT8 量化约 1.5x~3x 实时，英语长难句与小语种断句表现优秀。",
        size_mb=480,
        recommended_n100=True,
        kind="hf_whisper",
        subdir="whisper/small",
        required_files=("model.bin",),
        hf_repo_id="Systran/faster-whisper-small",
    ),
    "whisper-medium": ModelSpec(
        id="whisper-medium",
        name="faster-whisper Medium (INT8)",
        engine="faster_whisper",
        description="高精度版本，N100 纯 CPU 推理较慢（约 0.5x~1x 实时），适合夜间离线队列挂机。",
        size_mb=1500,
        recommended_n100=False,
        kind="hf_whisper",
        subdir="whisper/medium",
        required_files=("model.bin",),
        hf_repo_id="Systran/faster-whisper-medium",
    ),
    "whisper-large-v3-turbo": ModelSpec(
        id="whisper-large-v3-turbo",
        name="faster-whisper Large-v3-Turbo (INT8)",
        engine="faster_whisper",
        description="新一代蒸馏大模型，精度极高，建议内存 >= 16GB 并启用夜间空闲时段运行。",
        size_mb=1600,
        recommended_n100=False,
        kind="hf_whisper",
        subdir="whisper/large-v3-turbo",
        required_files=("model.bin",),
        hf_repo_id="mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    ),
}


def check_engine_packages() -> dict[str, bool]:
    has_sherpa = importlib.util.find_spec("sherpa_onnx") is not None
    return {
        "sensevoice": has_sherpa,
        "diarization": has_sherpa,
        "faster_whisper": importlib.util.find_spec("faster_whisper") is not None,
        "google_genai": importlib.util.find_spec("google.genai") is not None,
    }


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += (Path(root) / fn).stat().st_size
            except OSError:
                pass
    return total


class ModelManager:
    """Manages local ASR model discovery, mirror-accelerated downloads, and cleanup."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._downloads: dict[str, dict[str, Any]] = {}
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._pkg_installs: dict[str, dict[str, Any]] = {}

    def get_model_dir(self, model_id: str) -> Path:
        spec = MODEL_CATALOG[model_id]
        return self.models_dir / spec.subdir

    def is_installed(self, model_id: str) -> bool:
        spec = MODEL_CATALOG.get(model_id)
        if not spec:
            return False
        base = self.get_model_dir(model_id)
        if not base.exists():
            return False
        for rel in spec.required_files:
            if not (base / rel).exists():
                # Also allow HuggingFace cache snapshot directory structure
                if spec.kind == "hf_whisper":
                    found = list(base.rglob(rel))
                    if found:
                        continue
                return False
        return True

    def resolve_whisper_model_path(self, whisper_size: str) -> Path | None:
        model_id = f"whisper-{whisper_size}"
        if model_id not in MODEL_CATALOG:
            return None
        base = self.get_model_dir(model_id)
        if (base / "model.bin").exists():
            return base
        found = list(base.rglob("model.bin"))
        return found[0].parent if found else None

    def list_models(self) -> list[dict[str, Any]]:
        pkgs = check_engine_packages()
        items: list[dict[str, Any]] = []
        with self._lock:
            dl_copy = {k: dict(v) for k, v in self._downloads.items()}
        for spec in MODEL_CATALOG.values():
            target = self.get_model_dir(spec.id)
            installed = self.is_installed(spec.id)
            disk_bytes = _dir_size_bytes(target) if installed else 0
            items.append(
                {
                    "id": spec.id,
                    "name": spec.name,
                    "engine": spec.engine,
                    "engine_package_installed": pkgs.get(spec.engine, False),
                    "description": spec.description,
                    "size_mb": spec.size_mb,
                    "recommended_n100": spec.recommended_n100,
                    "installed": installed,
                    "disk_bytes": disk_bytes,
                    "local_path": str(target),
                    "download": dl_copy.get(spec.id),
                }
            )
        return items

    def get_download_state(self, model_id: str) -> dict[str, Any] | None:
        with self._lock:
            st = self._downloads.get(model_id)
            return dict(st) if st else None

    def start_download(self, model_id: str, cfg: AppConfig) -> dict[str, Any]:
        if model_id not in MODEL_CATALOG:
            raise KeyError(f"未知模型 ID: {model_id}")
        with self._lock:
            existing = self._tasks.get(model_id)
            if existing and not existing.done():
                return dict(self._downloads[model_id])
            state = {
                "model_id": model_id,
                "status": "downloading",
                "progress": 0.0,
                "downloaded_bytes": 0,
                "total_bytes": 0,
                "message": "准备下载模型...",
                "error": "",
            }
            self._downloads[model_id] = state
            self._tasks[model_id] = asyncio.create_task(self._download_worker(model_id, cfg))
            return dict(state)

    def _set_dl(self, model_id: str, **fields: Any) -> None:
        with self._lock:
            if model_id in self._downloads:
                self._downloads[model_id].update(fields)

    async def _download_worker(self, model_id: str, cfg: AppConfig) -> None:
        spec = MODEL_CATALOG[model_id]
        try:
            if spec.kind == "single_file":
                await self._download_github_asset(spec, cfg, extract_tar=False)
            elif spec.kind == "tar_bz2":
                await self._download_github_asset(spec, cfg, extract_tar=True)
            elif spec.kind == "hf_whisper":
                await self._download_hf_whisper(spec, cfg)
            self._set_dl(model_id, status="completed", progress=100.0, message="模型已就绪")
        except asyncio.CancelledError:
            self._set_dl(model_id, status="cancelled", message="已取消下载")
        except Exception as exc:
            self._set_dl(model_id, status="failed", error=str(exc), message=f"下载失败: {exc}")

    def _build_candidate_urls(self, official_url: str, cfg: AppConfig) -> list[str]:
        urls: list[str] = []
        if cfg.network.use_cn_mirror and cfg.network.github_proxy:
            proxy = cfg.network.github_proxy.rstrip("/") + "/"
            urls.append(f"{proxy}{official_url}")
        urls.append(official_url)
        return urls

    async def _download_github_asset(self, spec: ModelSpec, cfg: AppConfig, *, extract_tar: bool) -> None:
        target_dir = self.get_model_dir(spec.id)
        target_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = self.models_dir / f".{spec.id}.download.tmp"
        urls = self._build_candidate_urls(spec.official_url, cfg)
        proxy = cfg.network.http_proxy.strip() or None
        last_error: Exception | None = None

        for idx, url in enumerate(urls):
            try:
                source_label = "镜像源" if (idx == 0 and len(urls) > 1) else "官方源"
                self._set_dl(spec.id, message=f"正在从{source_label}下载 {spec.name}...")
                async with httpx.AsyncClient(
                    follow_redirects=True,
                    timeout=httpx.Timeout(connect=20.0, read=120.0, write=30.0, pool=30.0),
                    proxy=proxy,
                ) as client:
                    async with client.stream("GET", url) as resp:
                        resp.raise_for_status()
                        total = int(resp.headers.get("content-length") or 0)
                        downloaded = 0
                        with tmp_file.open("wb") as fp:
                            async for chunk in resp.aiter_bytes(chunk_size=1024 * 256):
                                fp.write(chunk)
                                downloaded += len(chunk)
                                pct = (downloaded / total * (85.0 if extract_tar else 98.0)) if total > 0 else 0.0
                                self._set_dl(
                                    spec.id,
                                    downloaded_bytes=downloaded,
                                    total_bytes=total,
                                    progress=round(pct, 1),
                                )
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                if tmp_file.exists():
                    tmp_file.unlink(missing_ok=True)

        if last_error is not None:
            raise RuntimeError(f"所有下载源均失败: {last_error}") from last_error

        if not extract_tar:
            dest_file = target_dir / spec.required_files[0]
            os.replace(tmp_file, dest_file)
            return

        self._set_dl(spec.id, progress=88.0, message="正在解压模型归档（请稍候）...")
        await asyncio.to_thread(self._safe_extract_tar_bz2, tmp_file, self.models_dir)
        tmp_file.unlink(missing_ok=True)

        if not self.is_installed(spec.id):
            raise RuntimeError("解压完成但未找到预期的模型权重文件")

    @staticmethod
    def _safe_extract_tar_bz2(archive_path: Path, dest_root: Path) -> None:
        dest_resolved = dest_root.resolve()
        with tarfile.open(archive_path, "r:bz2") as tf:
            for member in tf.getmembers():
                target_path = (dest_root / member.name).resolve()
                if not str(target_path).startswith(str(dest_resolved)):
                    raise RuntimeError(f"检测到非法归档路径: {member.name}")
            tf.extractall(path=dest_root)

    async def _download_hf_whisper(self, spec: ModelSpec, cfg: AppConfig) -> None:
        """Download faster-whisper CTranslate2 repo files directly via httpx (no heavy extra deps)."""
        target_dir = self.get_model_dir(spec.id)
        target_dir.mkdir(parents=True, exist_ok=True)
        endpoints = []
        if cfg.network.use_cn_mirror and cfg.network.hf_endpoint:
            endpoints.append(cfg.network.hf_endpoint.rstrip("/"))
        endpoints.append("https://huggingface.co")

        # Core CTranslate2 Whisper files
        required = ["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"]
        optional = ["preprocessor_config.json", "vocabulary.json"]
        proxy = cfg.network.http_proxy.strip() or None

        last_error: Exception | None = None
        for idx, base in enumerate(endpoints):
            source_label = "HF 国内镜像" if (idx == 0 and len(endpoints) > 1) else "HuggingFace 官方"
            self._set_dl(spec.id, message=f"正在从{source_label}拉取 {spec.name}...")
            try:
                async with httpx.AsyncClient(
                    follow_redirects=True,
                    timeout=httpx.Timeout(connect=20.0, read=180.0, write=30.0, pool=30.0),
                    proxy=proxy,
                ) as client:
                    for fname in required + optional:
                        url = f"{base}/{spec.hf_repo_id}/resolve/main/{fname}"
                        dest = target_dir / fname
                        tmp = target_dir / f".{fname}.tmp"
                        async with client.stream("GET", url) as resp:
                            if resp.status_code == 404 and fname in optional:
                                continue
                            if resp.status_code == 404 and fname == "vocabulary.txt":
                                # newer v3-turbo repos use vocabulary.json instead of vocabulary.txt
                                continue
                            resp.raise_for_status()
                            total = int(resp.headers.get("content-length") or 0)
                            downloaded = 0
                            with tmp.open("wb") as fp:
                                async for chunk in resp.aiter_bytes(chunk_size=1024 * 256):
                                    fp.write(chunk)
                                    downloaded += len(chunk)
                                    if fname == "model.bin" and total > 0:
                                        self._set_dl(
                                            spec.id,
                                            downloaded_bytes=downloaded,
                                            total_bytes=total,
                                            progress=round(downloaded / total * 95.0, 1),
                                        )
                        os.replace(tmp, dest)
                last_error = None
                break
            except Exception as exc:
                last_error = exc

        if last_error is not None:
            raise RuntimeError(f"下载 Whisper 模型失败: {last_error}") from last_error

    def delete_model(self, model_id: str) -> bool:
        if model_id not in MODEL_CATALOG:
            return False
        target = self.get_model_dir(model_id)
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
            with self._lock:
                self._downloads.pop(model_id, None)
            return True
        return False

    def start_package_install(self, engine: str, cfg: AppConfig) -> dict[str, Any]:
        """Install sherpa-onnx or faster-whisper into the active Python environment via pip."""
        pkg_map = {
            "sensevoice": "sherpa-onnx>=1.10.30",
            "faster_whisper": "faster-whisper>=1.1.0",
        }
        if engine not in pkg_map:
            raise KeyError(f"未知引擎: {engine}")

        with self._lock:
            cur = self._pkg_installs.get(engine)
            if cur and cur.get("status") == "installing":
                return dict(cur)
            state = {
                "engine": engine,
                "package": pkg_map[engine],
                "status": "installing",
                "message": f"正在安装 {pkg_map[engine]}...",
                "error": "",
            }
            self._pkg_installs[engine] = state
            asyncio.create_task(self._run_pip_install(engine, pkg_map[engine], cfg))
            return dict(state)

    def get_package_install_states(self) -> dict[str, Any]:
        with self._lock:
            return {k: dict(v) for k, v in self._pkg_installs.items()}

    async def _run_pip_install(self, engine: str, package_spec: str, cfg: AppConfig) -> None:
        cmd = [sys.executable, "-m", "pip", "install", package_spec]
        if cfg.network.use_cn_mirror:
            cmd.extend(["-i", "https://pypi.tuna.tsinghua.edu.cn/simple", "--trusted-host", "pypi.tuna.tsinghua.edu.cn"])
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=600.0)
            text = out.decode("utf-8", errors="ignore")
            with self._lock:
                if proc.returncode == 0:
                    self._pkg_installs[engine].update(status="completed", message="依赖安装成功，可立即切换使用")
                else:
                    self._pkg_installs[engine].update(
                        status="failed",
                        error=text[-800:],
                        message=f"安装失败 (exit={proc.returncode})",
                    )
        except Exception as exc:
            with self._lock:
                self._pkg_installs[engine].update(status="failed", error=str(exc), message=f"安装异常: {exc}")
