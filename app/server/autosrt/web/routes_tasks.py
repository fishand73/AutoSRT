"""Task queue, logs, glossary editor, subtitle preview/editor, and scan endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ..media.srt import SubtitleCue, parse_srt, render_bilingual_srt, render_srt, write_srt_atomic
from ..translator.schemas import GlossaryResult
from .state import AppServices


router = APIRouter(prefix="/api/tasks", tags=["tasks"])


def _get_services(request: Request) -> AppServices:
    return request.app.state.services


class EnqueueRequest(BaseModel):
    paths: list[str] = Field(min_length=1)
    force_overwrite: bool = False
    priority: int = 5


class ScanRequest(BaseModel):
    directories: list[str] | None = None
    force_recheck: bool = False


class RetryRequest(BaseModel):
    retranslate_only: bool = False
    force_overwrite: bool = True
    glossary: dict[str, Any] | None = None


class ClearTasksRequest(BaseModel):
    statuses: list[str] = Field(default_factory=lambda: ["completed", "skipped", "failed", "cancelled"])


class SubtitleEditItem(BaseModel):
    index: int
    start: float
    end: float
    text: str
    translated: str = ""
    speaker: str = ""


class SubtitleSaveRequest(BaseModel):
    cues: list[SubtitleEditItem]


class GlossarySaveRequest(BaseModel):
    glossary: GlossaryResult
    retranslate_now: bool = False


@router.get("")
async def list_tasks(
    request: Request,
    status: str = Query(default="all"),
    search: str = Query(default=""),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    svc = _get_services(request)
    items, total = svc.db.list_tasks(status=status, search=search.strip() or None, limit=limit, offset=offset)
    return {
        "items": items,
        "total": total,
        "stats": svc.db.get_stats(),
        "worker": svc.worker.get_status(),
    }


@router.post("")
async def enqueue_tasks(request: Request, body: EnqueueRequest) -> dict[str, Any]:
    svc = _get_services(request)
    created: list[dict[str, Any]] = []
    skipped_active: list[str] = []
    missing: list[str] = []

    for raw in body.paths:
        p = Path(raw)
        if not p.exists():
            missing.append(raw)
            continue
        if p.is_dir():
            summary = await svc.watcher.trigger_scan(directories=[str(p)], force_recheck=body.force_overwrite)
            created.append({"directory_scan": str(p), "summary": summary})
            continue
        task = await svc.worker.enqueue(
            str(p),
            priority=body.priority,
            force_overwrite=body.force_overwrite,
        )
        if task:
            created.append(task)
        else:
            skipped_active.append(raw)

    return {
        "created": created,
        "skipped_active": skipped_active,
        "missing": missing,
    }


@router.post("/scan")
async def trigger_scan(request: Request, body: ScanRequest) -> dict[str, Any]:
    svc = _get_services(request)
    return await svc.watcher.trigger_scan(
        directories=body.directories,
        force_recheck=body.force_recheck,
    )


@router.post("/worker/pause")
async def pause_worker(request: Request) -> dict[str, Any]:
    svc = _get_services(request)
    svc.worker.pause()
    return svc.worker.get_status()


@router.post("/worker/resume")
async def resume_worker(request: Request) -> dict[str, Any]:
    svc = _get_services(request)
    svc.worker.resume()
    return svc.worker.get_status()


@router.post("/clear")
async def clear_tasks(request: Request, body: ClearTasksRequest) -> dict[str, Any]:
    svc = _get_services(request)
    allowed = {"completed", "skipped", "failed", "cancelled"}
    safe_statuses = [s for s in body.statuses if s in allowed]
    deleted = svc.db.clear_tasks(safe_statuses)
    return {"deleted": deleted}


@router.get("/{task_id}")
async def get_task_detail(request: Request, task_id: str) -> dict[str, Any]:
    svc = _get_services(request)
    task = svc.db.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    logs = svc.db.get_logs(task_id, limit=400)
    return {"task": task, "logs": logs}


@router.post("/{task_id}/cancel")
async def cancel_task(request: Request, task_id: str) -> dict[str, Any]:
    svc = _get_services(request)
    updated = svc.worker.cancel_task(task_id)
    if not updated:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"task": updated}


@router.post("/{task_id}/retry")
async def retry_task(request: Request, task_id: str, body: RetryRequest) -> dict[str, Any]:
    svc = _get_services(request)
    updated = svc.worker.retry_task(
        task_id,
        retranslate_only=body.retranslate_only,
        force_overwrite=body.force_overwrite,
        override_glossary=body.glossary,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"task": updated}


@router.delete("/{task_id}")
async def delete_task(request: Request, task_id: str) -> dict[str, Any]:
    svc = _get_services(request)
    status = svc.worker.get_status()
    if task_id in (status.get("active_task_ids") or []) or status.get("current_task_id") == task_id:
        svc.worker.cancel_task(task_id)
    ok = svc.db.delete_task(task_id)
    if not ok:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"deleted": True}


@router.put("/{task_id}/glossary")
async def update_task_glossary(request: Request, task_id: str, body: GlossarySaveRequest) -> dict[str, Any]:
    svc = _get_services(request)
    task = svc.db.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")

    glossary_dict = body.glossary.model_dump(mode="json")
    updated = svc.db.update_task(task_id, glossary_json=glossary_dict)
    if body.retranslate_now:
        updated = svc.worker.retry_task(
            task_id,
            retranslate_only=True,
            force_overwrite=True,
            override_glossary=glossary_dict,
        )
    return {"task": updated}


@router.get("/{task_id}/subtitles")
async def get_task_subtitles(request: Request, task_id: str) -> dict[str, Any]:
    svc = _get_services(request)
    task = svc.db.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")

    orig_path = Path(task["orig_srt_path"]) if task.get("orig_srt_path") else Path(task["video_path"]).with_suffix(".orig.srt")
    orig_cues = parse_srt(orig_path.read_text(encoding="utf-8", errors="ignore")) if orig_path.exists() else []

    trans_cues: list[SubtitleCue] = []
    trans_path_str = ""
    for out_p in task.get("output_srt_paths") or []:
        p = Path(out_p)
        if p.exists() and not p.name.endswith(".orig.srt"):
            trans_path_str = str(p)
            trans_cues = parse_srt(p.read_text(encoding="utf-8", errors="ignore"), parse_speaker_tag=False)
            break

    merged: list[dict[str, Any]] = []
    if trans_cues:
        # Match translated cues back to original cues by timestamp so dropped noise cues never misalign!
        orig_by_ts: dict[tuple[float, float], SubtitleCue] = {
            (round(oc.start, 2), round(oc.end, 2)): oc for oc in orig_cues
        }
        same_len = len(orig_cues) == len(trans_cues)
        for i, tc in enumerate(trans_cues):
            oc = orig_by_ts.get((round(tc.start, 2), round(tc.end, 2)))
            if oc is None and same_len:
                oc = orig_cues[i]
            orig_text = oc.text if oc is not None else ""
            raw_t = tc.text
            t_text = raw_t
            if orig_text:
                lines = raw_t.split("\n")
                if len(lines) >= 2:
                    if lines[-1].strip() == orig_text.strip():
                        t_text = "\n".join(lines[:-1]).strip()
                    elif lines[0].strip() == orig_text.strip():
                        t_text = "\n".join(lines[1:]).strip()
            merged.append(
                {
                    "index": tc.index,
                    "start": tc.start,
                    "end": tc.end,
                    "text": orig_text or t_text,
                    "translated": t_text,
                    "speaker": oc.speaker if oc is not None else "",
                }
            )
    elif orig_cues:
        for oc in orig_cues:
            merged.append(
                {
                    "index": oc.index,
                    "start": oc.start,
                    "end": oc.end,
                    "text": oc.text,
                    "translated": "",
                    "speaker": oc.speaker,
                }
            )

    return {
        "task_id": task_id,
        "orig_path": str(orig_path) if orig_path.exists() else "",
        "output_path": trans_path_str,
        "cues": merged,
    }


@router.put("/{task_id}/subtitles")
async def save_task_subtitles(request: Request, task_id: str, body: SubtitleSaveRequest) -> dict[str, Any]:
    svc = _get_services(request)
    task = svc.db.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")

    cfg = svc.config_manager.get()
    video_path = Path(task["video_path"])
    stem_base = video_path.parent / video_path.stem

    cues = [
        SubtitleCue(
            index=i,
            start=c.start,
            end=c.end,
            text=c.text,
            translated=c.translated or c.text,
            speaker=c.speaker,
        )
        for i, c in enumerate(body.cues, start=1)
    ]

    written: list[str] = []
    mode = cfg.output.format_mode
    if mode in ("zh", "both"):
        zh_path = Path(f"{stem_base}{cfg.output.zh_suffix}")
        write_srt_atomic(zh_path, render_srt(cues, use_translated=True))
        written.append(str(zh_path))
    if mode in ("bilingual_zh_top", "bilingual_orig_top", "both"):
        bi_path = Path(f"{stem_base}{cfg.output.bilingual_suffix}")
        write_srt_atomic(bi_path, render_bilingual_srt(cues, zh_on_top=(mode != "bilingual_orig_top")))
        written.append(str(bi_path))

    if task.get("orig_srt_path") and Path(task["orig_srt_path"]).exists():
        write_srt_atomic(
            Path(task["orig_srt_path"]),
            render_srt(cues, use_translated=False, include_speaker=True),
        )

    svc.db.update_task(task_id, output_srt_paths=written, segment_count=len(cues))
    svc.db.add_log(task_id, f"用户手动编辑并保存了 {len(cues)} 条字幕", level="INFO", stage="editor")
    return {"saved": True, "paths": written, "count": len(cues)}


@router.get("/{task_id}/download")
async def download_subtitle(
    request: Request,
    task_id: str,
    kind: str = Query(default="output", pattern="^(output|orig)$"),
) -> FileResponse:
    svc = _get_services(request)
    task = svc.db.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")

    target: Path | None = None
    if kind == "orig":
        cand = Path(task["orig_srt_path"]) if task.get("orig_srt_path") else Path(task["video_path"]).with_suffix(".orig.srt")
        if cand.exists():
            target = cand
    else:
        for out_p in task.get("output_srt_paths") or []:
            cand = Path(out_p)
            if cand.exists():
                target = cand
                break

    if not target or not target.exists():
        raise HTTPException(status_code=404, detail="字幕文件不存在")

    return FileResponse(path=str(target), filename=target.name, media_type="application/x-subrip")
