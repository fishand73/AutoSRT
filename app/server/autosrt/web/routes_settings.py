"""Settings, LLM connectivity test, Library inspection, and ASR Model Center APIs."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

from ..asr.model_manager import MODEL_CATALOG, check_engine_packages
from ..config import LlmConfig
from ..translator import LlmClient
from .state import AppServices


router = APIRouter(prefix="/api", tags=["settings-models-libraries"])


def _get_services(request: Request) -> AppServices:
    return request.app.state.services


class LlmTestRequest(BaseModel):
    provider_id: str | None = None
    provider: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    translate_model: str | None = None
    request_timeout_s: int | None = None
    disable_thinking: bool | None = None


class LlmModelsRequest(BaseModel):
    provider_id: str | None = None
    provider: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    request_timeout_s: int | None = None


def _resolve_ephemeral_llm_config(
    cfg: Any,
    *,
    provider_id: str | None = None,
    provider: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    translate_model: str | None = None,
    request_timeout_s: int | None = None,
    disable_thinking: bool | None = None,
) -> tuple[LlmConfig, str]:
    cfg.llm.ensure_providers_normalized()
    profile = cfg.llm.get_provider(provider_id) if provider_id else cfg.llm.get_active_provider()
    base_llm = profile.to_llm_config(cfg.llm) if profile is not None else cfg.llm
    merged_llm = base_llm.model_dump(mode="json")
    profile_name = profile.name if profile is not None else ""

    if provider:
        merged_llm["provider"] = provider
    if api_key:
        merged_llm["api_key"] = api_key
    elif provider_id and profile is None:
        # Unsaved brand-new provider without an existing saved key
        merged_llm["api_key"] = ""
    if base_url is not None:
        merged_llm["base_url"] = base_url
    if translate_model:
        merged_llm["translate_model"] = translate_model
    if request_timeout_s:
        merged_llm["request_timeout_s"] = request_timeout_s
    if disable_thinking is not None:
        merged_llm["disable_thinking"] = disable_thinking

    return LlmConfig.model_validate(merged_llm), profile_name


@router.get("/settings")
async def get_settings(request: Request) -> dict[str, Any]:
    svc = _get_services(request)
    return {
        "config": svc.config_manager.get_public_dict(),
        "fnos_accessible_paths": svc.paths.fnos_accessible_paths,
        "fnos_share_paths": svc.paths.fnos_share_paths,
    }


@router.put("/settings")
async def update_settings(request: Request, patch: dict[str, Any]) -> dict[str, Any]:
    svc = _get_services(request)
    try:
        svc.config_manager.update(patch)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"配置校验失败: {exc}") from exc
    return {
        "config": svc.config_manager.get_public_dict(),
        "watcher": svc.watcher.get_status(),
        "worker": svc.worker.get_status(),
    }


@router.post("/settings/test-llm")
async def test_llm_connection(request: Request, body: LlmTestRequest) -> dict[str, Any]:
    svc = _get_services(request)
    cfg = svc.config_manager.get()
    test_cfg, profile_name = _resolve_ephemeral_llm_config(
        cfg,
        provider_id=body.provider_id,
        provider=body.provider,
        api_key=body.api_key,
        base_url=body.base_url,
        translate_model=body.translate_model,
        request_timeout_s=body.request_timeout_s,
        disable_thinking=body.disable_thinking,
    )
    client = LlmClient(test_cfg, cfg.network)
    try:
        res = await client.test_connection()
        if profile_name:
            res["provider_name"] = profile_name
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/settings/list-models")
async def list_llm_provider_models(request: Request, body: LlmModelsRequest) -> dict[str, Any]:
    svc = _get_services(request)
    cfg = svc.config_manager.get()
    test_cfg, profile_name = _resolve_ephemeral_llm_config(
        cfg,
        provider_id=body.provider_id,
        provider=body.provider,
        api_key=body.api_key,
        base_url=body.base_url,
        request_timeout_s=body.request_timeout_s,
    )
    client = LlmClient(test_cfg, cfg.network)
    try:
        models = await client.list_models()
        return {
            "models": models,
            "count": len(models),
            "provider": test_cfg.provider,
            "provider_name": profile_name,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/libraries/inspect")
async def inspect_library_folder(
    request: Request,
    directory: str = Query(..., min_length=1),
    run_ffprobe: bool = Query(default=False),
    limit: int = Query(default=200, ge=1, le=500),
) -> dict[str, Any]:
    svc = _get_services(request)
    cfg = svc.config_manager.get()
    items = await svc.scanner.inspect_folder(directory, cfg, run_ffprobe=run_ffprobe, limit=limit)
    summary = {
        "total": len(items),
        "needs_subtitle": sum(1 for x in items if x["status"] == "needs_subtitle"),
        "has_external_zh": sum(1 for x in items if x["status"] == "has_external_zh"),
        "has_embedded_zh": sum(1 for x in items if x["status"] == "has_embedded_zh"),
        "queued": sum(1 for x in items if x["status"] == "queued"),
    }
    return {"directory": directory, "summary": summary, "items": items}


@router.post("/libraries/clear-cache")
async def clear_scan_cache(request: Request) -> dict[str, Any]:
    svc = _get_services(request)
    cleared = svc.db.clear_scan_cache()
    return {"cleared": cleared}


@router.get("/models")
async def list_models(request: Request) -> dict[str, Any]:
    svc = _get_services(request)
    cfg = svc.config_manager.get()
    return {
        "active_engine": cfg.asr.engine,
        "active_sensevoice_model": cfg.asr.sensevoice_model,
        "active_whisper_model": cfg.asr.whisper_model,
        "packages": check_engine_packages(),
        "package_installs": svc.model_manager.get_package_install_states(),
        "models_dir": str(svc.paths.models_dir),
        "models": svc.model_manager.list_models(),
    }


@router.post("/models/{model_id}/download")
async def download_model(request: Request, model_id: str) -> dict[str, Any]:
    svc = _get_services(request)
    if model_id not in MODEL_CATALOG:
        raise HTTPException(status_code=404, detail="未知的模型 ID")
    cfg = svc.config_manager.get()
    state = svc.model_manager.start_download(model_id, cfg)
    return {"download": state}


@router.delete("/models/{model_id}")
async def delete_model(request: Request, model_id: str) -> dict[str, Any]:
    svc = _get_services(request)
    if model_id not in MODEL_CATALOG:
        raise HTTPException(status_code=404, detail="未知的模型 ID")
    svc.asr_manager.unload()
    removed = svc.model_manager.delete_model(model_id)
    return {"deleted": removed}


@router.post("/models/packages/{engine}/install")
async def install_engine_package(request: Request, engine: str) -> dict[str, Any]:
    svc = _get_services(request)
    if engine not in ("sensevoice", "faster_whisper"):
        raise HTTPException(status_code=400, detail="不支持的引擎类型")
    cfg = svc.config_manager.get()
    state = svc.model_manager.start_package_install(engine, cfg)
    return {"install": state}
