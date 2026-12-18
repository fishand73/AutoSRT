"""Async offline subtitle pipeline worker manager tuned for Intel N100 NAS."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator

from ..asr import AsrEngineManager
from ..config import AppConfig, ConfigManager
from ..db import Database, utc_now_iso
from ..media import (
    SubtitleCue,
    extract_audio_16k_mono,
    normalize_asr_language_code,
    parse_srt,
    probe_video,
    read_sibling_nfo,
    refine_cues,
    render_bilingual_srt,
    render_srt,
    write_srt_atomic,
)
from ..translator import GlossaryResult, TwoPassTranslator


logger = logging.getLogger("autosrt.worker")


class EventBroadcaster:
    """In-memory pub/sub for SSE real-time updates to fnOS WebUI clients."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[tuple[str, dict[str, Any]]]] = set()

    def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        dead: list[asyncio.Queue[tuple[str, dict[str, Any]]]] = []
        for q in list(self._subscribers):
            try:
                q.put_nowait((event_type, payload))
            except asyncio.QueueFull:
                dead.append(q)
        for q in dead:
            self._subscribers.discard(q)

    async def subscribe(self) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        q: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(maxsize=256)
        self._subscribers.add(q)
        try:
            while True:
                item = await q.get()
                yield item
        finally:
            self._subscribers.discard(q)


def is_within_quiet_hours(start_hhmm: str, end_hhmm: str, now: datetime | None = None) -> bool:
    """Return True if local time falls within [start_hhmm, end_hhmm] (supports midnight wrap)."""
    dt = now or datetime.now()
    try:
        sh, sm = [int(x) for x in start_hhmm.split(":")]
        eh, em = [int(x) for x in end_hhmm.split(":")]
    except Exception:
        return True
    cur = dt.hour * 60 + dt.minute
    start_m = sh * 60 + sm
    end_m = eh * 60 + em
    if start_m <= end_m:
        return start_m <= cur <= end_m
    return cur >= start_m or cur <= end_m


class TaskWorkerManager:
    """Serial ASR + concurrent Pass-2 LLM background task pipeline manager."""

    def __init__(
        self,
        config_manager: ConfigManager,
        db: Database,
        asr_manager: AsrEngineManager,
        broadcaster: EventBroadcaster,
    ) -> None:
        self.config_manager = config_manager
        self.db = db
        self.asr_manager = asr_manager
        self.broadcaster = broadcaster

        self._running = False
        self._paused = False
        self._worker_task: asyncio.Task[None] | None = None
        self._wake_event = asyncio.Event()
        self._current_task_id: str | None = None
        self._cancelled_ids: set[str] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        recovered = self.db.recover_interrupted_tasks()
        if recovered:
            logger.info("Recovered %d interrupted tasks back to pending queue.", recovered)
        self._running = True
        self._worker_task = asyncio.create_task(self._worker_loop(), name="autosrt-worker")
        self._wake_event.set()

    async def stop(self) -> None:
        self._running = False
        if self._current_task_id:
            self._cancelled_ids.add(self._current_task_id)
        self._wake_event.set()
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None
        self.asr_manager.unload()

    def pause(self) -> None:
        self._paused = True
        self.broadcaster.publish("worker_status", self.get_status())

    def resume(self) -> None:
        self._paused = False
        self._wake_event.set()
        self.broadcaster.publish("worker_status", self.get_status())

    def get_status(self) -> dict[str, Any]:
        cfg = self.config_manager.get()
        in_window = (
            is_within_quiet_hours(cfg.schedule.quiet_hours_start, cfg.schedule.quiet_hours_end)
            if cfg.schedule.idle_only_enabled
            else True
        )
        return {
            "running": self._running,
            "paused": self._paused,
            "current_task_id": self._current_task_id,
            "idle_only_enabled": cfg.schedule.idle_only_enabled,
            "in_schedule_window": in_window,
            "quiet_hours": f"{cfg.schedule.quiet_hours_start}-{cfg.schedule.quiet_hours_end}",
        }

    async def enqueue(
        self,
        video_path: str,
        *,
        priority: int = 0,
        retranslate_only: bool = False,
        force_overwrite: bool = False,
        glossary_json: str = "",
    ) -> dict[str, Any] | None:
        if not retranslate_only and self.db.has_active_task(video_path):
            return None
        cfg = self.config_manager.get()
        task = self.db.create_task(
            video_path,
            priority=priority,
            retranslate_only=retranslate_only,
            force_overwrite=force_overwrite,
            glossary_json=glossary_json,
            asr_engine=cfg.asr.engine,
        )
        self._log(task["id"], "INFO", "queue", f"任务已入队：{Path(video_path).name}")
        self.broadcaster.publish("task_update", task)
        self._wake_event.set()
        return task

    def cancel_task(self, task_id: str) -> dict[str, Any] | None:
        task = self.db.get_task(task_id)
        if not task:
            return None
        self._cancelled_ids.add(task_id)
        if task["status"] == "pending":
            updated = self.db.update_task(
                task_id,
                status="cancelled",
                stage_label="已被用户取消",
                finished_at=utc_now_iso(),
            )
            self._log(task_id, "WARN", "queue", "任务在排队阶段被用户取消")
            if updated:
                self.broadcaster.publish("task_update", updated)
            return updated
        self._log(task_id, "WARN", "pipeline", "收到取消指令，正在安全中止当前阶段...")
        return task

    def retry_task(
        self,
        task_id: str,
        *,
        retranslate_only: bool = False,
        force_overwrite: bool = True,
        override_glossary: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        task = self.db.get_task(task_id)
        if not task:
            return None
        self._cancelled_ids.discard(task_id)
        fields: dict[str, Any] = {
            "status": "pending",
            "stage_label": "等待仅重译（复用原文字幕）" if retranslate_only else "等待重新执行",
            "progress": 0.0,
            "error_message": "",
            "skip_reason": "",
            "retranslate_only": 1 if retranslate_only else 0,
            "force_overwrite": 1 if force_overwrite else 0,
            "priority": max(5, int(task.get("priority", 0)) + 1),
            "finished_at": "",
        }
        if override_glossary is not None:
            fields["glossary_json"] = override_glossary
        elif not retranslate_only:
            fields["glossary_json"] = ""
        updated = self.db.update_task(task_id, **fields)
        self._log(
            task_id,
            "INFO",
            "queue",
            "用户触发仅重译（保留原文字幕与术语表）" if retranslate_only else "用户触发任务重试",
        )
        if updated:
            self.broadcaster.publish("task_update", updated)
        self._wake_event.set()
        return updated

    def _is_cancelled(self, task_id: str) -> bool:
        return task_id in self._cancelled_ids or not self._running

    def _log(self, task_id: str, level: str, stage: str, message: str) -> None:
        if not self.db.get_task(task_id):
            return
        entry = self.db.add_log(task_id, message, level=level, stage=stage)
        self.broadcaster.publish("task_log", entry)

    def _update(self, task_id: str, **fields: Any) -> dict[str, Any] | None:
        updated = self.db.update_task(task_id, **fields)
        if updated:
            self.broadcaster.publish("task_update", updated)
        return updated

    def _threadsafe_update(self, task_id: str, **fields: Any) -> None:
        if self._loop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(functools.partial(self._update, task_id, **fields))

    async def _worker_loop(self) -> None:
        while self._running:
            try:
                cfg = self.config_manager.get()
                if self._paused:
                    self.asr_manager.unload_if_idle(cfg.asr.unload_model_after_idle_s)
                    await self._wait_wake(5.0)
                    continue

                task = self.db.get_next_pending_task()
                if task is None:
                    self.asr_manager.unload_if_idle(cfg.asr.unload_model_after_idle_s)
                    await self._wait_wake(5.0)
                    continue

                # Respect N100 quiet-hours scheduling for background auto-queued tasks (priority < 5)
                if (
                    cfg.schedule.idle_only_enabled
                    and int(task.get("priority", 0)) < 5
                    and not is_within_quiet_hours(
                        cfg.schedule.quiet_hours_start, cfg.schedule.quiet_hours_end
                    )
                ):
                    self.asr_manager.unload_if_idle(cfg.asr.unload_model_after_idle_s)
                    await self._wait_wake(30.0)
                    continue

                self._current_task_id = task["id"]
                self.broadcaster.publish("worker_status", self.get_status())
                try:
                    await self._process_task(task)
                finally:
                    self._current_task_id = None
                    self._cancelled_ids.discard(task["id"])
                    self.broadcaster.publish("worker_status", self.get_status())
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.exception("Worker loop unexpected error: %s", exc)
                await asyncio.sleep(3.0)

    async def _wait_wake(self, timeout_s: float) -> None:
        self._wake_event.clear()
        try:
            await asyncio.wait_for(self._wake_event.wait(), timeout=timeout_s)
        except asyncio.TimeoutError:
            pass

    async def _process_task(self, task: dict[str, Any]) -> None:
        task_id = task["id"]
        video_path = Path(task["video_path"])
        cfg = self.config_manager.get()
        t_start = time.perf_counter()

        self._update(
            task_id,
            status="probing",
            stage_label="正在检查视频与字幕轨道...",
            progress=2.0,
            started_at=utc_now_iso(),
            error_message="",
            skip_reason="",
        )

        wav_path = self.config_manager.paths.tmp_dir / f"{task_id}_16k.wav"

        try:
            if not video_path.exists():
                raise FileNotFoundError(f"视频文件不存在或无访问权限：{video_path}")

            # ---- Stage 1: ffprobe & sibling Chinese subtitle detection ----
            self._log(task_id, "INFO", "probing", f"开始检查视频文件：{video_path}")
            probe = await probe_video(
                video_path, cfg.probe, include_nfo=cfg.output.use_nfo_metadata
            )
            if probe.probe_error:
                raise RuntimeError(probe.probe_error)

            force_overwrite = bool(task.get("force_overwrite"))
            retranslate_only = bool(task.get("retranslate_only"))

            if not force_overwrite and not retranslate_only:
                should_skip, reason = probe.should_skip(cfg.probe)
                if should_skip:
                    self._log(task_id, "INFO", "probing", f"跳过处理：{reason}")
                    st = video_path.stat()
                    cache_status = "skipped_external" if probe.has_external_zh else "skipped_embedded"
                    self.db.upsert_scan_cache(str(video_path), st.st_size, st.st_mtime, cache_status, reason)
                    self._update(
                        task_id,
                        status="skipped",
                        stage_label=reason,
                        progress=100.0,
                        skip_reason=reason,
                        duration_sec=probe.duration_sec,
                        elapsed_sec=round(time.perf_counter() - t_start, 2),
                        finished_at=utc_now_iso(),
                    )
                    return

            if not probe.audio_tracks and not retranslate_only:
                raise RuntimeError("视频中未检测到可用音轨")

            selected_audio = probe.selected_audio
            audio_ord = selected_audio.audio_ordinal if selected_audio else 0
            self._update(
                task_id,
                duration_sec=probe.duration_sec,
                audio_track_index=audio_ord,
                progress=8.0,
            )
            if selected_audio:
                self._log(
                    task_id,
                    "INFO",
                    "probing",
                    f"探针通过：时长 {probe.duration_sec:.1f}s，选用音轨 #{selected_audio.stream_index} ({selected_audio.codec_name}, lang={selected_audio.language or 'und'})",
                )

            orig_srt_path = video_path.with_suffix(".orig.srt")
            detected_lang = task.get("detected_language") or ""
            cues: list[SubtitleCue] = []

            if retranslate_only and orig_srt_path.exists():
                self._log(task_id, "INFO", "transcribing", f"仅重译模式：加载已有原文字幕 {orig_srt_path.name}")
                loaded_cues = parse_srt(orig_srt_path.read_text(encoding="utf-8", errors="ignore"))
                if not loaded_cues:
                    raise RuntimeError(f"原文字幕文件为空或无法解析：{orig_srt_path}")
                dom_lang = normalize_asr_language_code(detected_lang) or normalize_asr_language_code(
                    selected_audio.language if selected_audio else ""
                )
                cues = refine_cues(
                    loaded_cues,
                    max_chars=max(42, min(60, cfg.output.max_line_chars + 6)),
                    max_duration=6.5,
                    dominant_lang=dom_lang,
                )
                if len(cues) < len(loaded_cues):
                    self._log(
                        task_id,
                        "INFO",
                        "transcribing",
                        f"已预清洗旧原文字幕：{len(loaded_cues)} 条 → {len(cues)} 条（剔除纯标点/杂音）",
                    )
                if not cues:
                    raise RuntimeError(f"原文字幕清洗后无有效对白：{orig_srt_path}")
                self._update(
                    task_id,
                    orig_srt_path=str(orig_srt_path),
                    segment_count=len(cues),
                    progress=62.0,
                )
            else:
                # ---- Stage 2: Extract 16kHz Mono Audio ----
                if self._is_cancelled(task_id):
                    raise asyncio.CancelledError("任务已取消")

                self._update(
                    task_id,
                    status="extracting",
                    stage_label="ffmpeg 正在抽取 16kHz 单声道音频...",
                    progress=10.0,
                )
                self._log(task_id, "INFO", "extracting", f"ffmpeg 抽音 -> {wav_path.name} (16kHz mono)")
                await extract_audio_16k_mono(
                    video_path,
                    wav_path,
                    cfg.probe,
                    audio_ordinal=audio_ord,
                    nice_level=cfg.schedule.nice_level,
                    cancel_check=lambda: self._is_cancelled(task_id),
                )
                self._update(task_id, progress=18.0)

                # ---- Stage 3: Local ASR (SenseVoiceSmall / faster-whisper) ----
                if self._is_cancelled(task_id):
                    raise asyncio.CancelledError("任务已取消")

                self._update(
                    task_id,
                    status="transcribing",
                    stage_label=f"正在加载 {cfg.asr.engine} 本地 ASR 模型...",
                    progress=20.0,
                    asr_engine=cfg.asr.engine,
                )
                self._log(
                    task_id,
                    "INFO",
                    "transcribing",
                    f"启动本地 ASR 引擎：{cfg.asr.engine} (threads={cfg.asr.cpu_threads})",
                )

                def _asr_progress(pct: float, label: str) -> None:
                    overall = 20.0 + (pct / 100.0) * 42.0
                    self._threadsafe_update(task_id, progress=round(overall, 1), stage_label=label)

                audio_lang_hint = normalize_asr_language_code(selected_audio.language if selected_audio else "")

                def _run_asr():
                    engine = self.asr_manager.get_engine(cfg)
                    res = engine.transcribe(
                        wav_path,
                        language_hint=audio_lang_hint,
                        progress_cb=_asr_progress,
                        cancel_check=lambda: self._is_cancelled(task_id),
                    )
                    self.asr_manager.mark_used()
                    return res

                asr_result = await asyncio.to_thread(_run_asr)
                cues = asr_result.cues
                detected_lang = asr_result.detected_language

                if cfg.output.clean_audio_temp and wav_path.exists():
                    wav_path.unlink(missing_ok=True)

                if not cues:
                    raise RuntimeError("ASR 未识别到有效人声对白（可能为纯音乐或静音片段）")

                write_srt_atomic(orig_srt_path, render_srt(cues, use_translated=False))
                self._log(
                    task_id,
                    "INFO",
                    "transcribing",
                    f"ASR 识别完成（源语言={detected_lang}，共 {len(cues)} 句），已落盘 {orig_srt_path.name}",
                )
                self._update(
                    task_id,
                    orig_srt_path=str(orig_srt_path),
                    detected_language=detected_lang,
                    segment_count=len(cues),
                    progress=62.0,
                )

            # ---- Stage 4 & 5: Two-Pass LLM Translation ----
            source_is_zh = detected_lang.lower() in ("zh", "zho", "chi", "yue", "cmn")
            should_translate = (
                cfg.llm.enabled
                and cfg.llm.has_any_ready_provider()
                and not (source_is_zh and cfg.llm.skip_translation_if_source_is_zh and not retranslate_only)
            )

            output_paths: list[str] = []
            glossary_obj: GlossaryResult | None = None

            if should_translate:
                existing_glossary: GlossaryResult | None = None
                if task.get("glossary"):
                    try:
                        existing_glossary = GlossaryResult.model_validate(task["glossary"])
                    except Exception:
                        existing_glossary = None

                nfo = probe.nfo or (read_sibling_nfo(video_path) if cfg.output.use_nfo_metadata else None)
                translator = TwoPassTranslator(cfg)

                def _trans_progress(stage: str, pct: float, label: str) -> None:
                    if stage == "glossary":
                        overall = 62.0 + (pct / 100.0) * 10.0
                    else:
                        overall = 72.0 + (pct / 100.0) * 23.0
                    self._update(
                        task_id,
                        status=stage,
                        stage_label=label,
                        progress=round(overall, 1),
                    )

                def _trans_log(level: str, stage: str, msg: str) -> None:
                    self._log(task_id, level, stage, msg)

                active_prof = cfg.llm.get_active_provider()
                self._update(
                    task_id,
                    status="glossary",
                    stage_label="正在执行第一遍全局剧情与专有名词建表...",
                    progress=63.0,
                    llm_provider=active_prof.name if active_prof else cfg.llm.provider,
                    llm_model=active_prof.translate_model if active_prof else cfg.llm.translate_model,
                )

                def _on_glossary_ready(g: GlossaryResult) -> None:
                    # Persist Pass 1 glossary immediately so retries after any Pass 2 error reuse it
                    self._update(task_id, glossary_json=g.model_dump(mode="json"))

                outcome = await translator.translate(
                    cues,
                    video_name=video_path.name,
                    detected_language=detected_lang,
                    nfo=nfo,
                    existing_glossary=existing_glossary,
                    glossary_cb=_on_glossary_ready,
                    progress_cb=_trans_progress,
                    log_cb=_trans_log,
                    cancel_check=lambda: self._is_cancelled(task_id),
                )
                cues = outcome.cues
                glossary_obj = outcome.glossary
                for w in outcome.warnings:
                    self._log(task_id, "WARN", "translating", w)

                self._update(
                    task_id,
                    glossary_json=glossary_obj.model_dump(mode="json"),
                    llm_provider=outcome.provider_used or cfg.llm.provider,
                    llm_model=outcome.model_used,
                    prompt_tokens=outcome.prompt_tokens,
                    completion_tokens=outcome.completion_tokens,
                    progress=95.0,
                )
            else:
                reason_note = (
                    "原视频已为中文语音，按设置跳过翻译直接输出中文字幕"
                    if source_is_zh and cfg.llm.skip_translation_if_source_is_zh
                    else "未启用 AI 翻译或未配置 API Key，仅保留原文字幕"
                )
                self._log(task_id, "INFO", "translating", reason_note)
                for c in cues:
                    c.translated = c.text

            # ---- Stage 6: Atomic Write Output Subtitles ----
            self._update(task_id, status="writing", stage_label="正在原子落盘字幕文件...", progress=96.0)
            stem_base = video_path.parent / video_path.stem

            if should_translate or source_is_zh:
                mode = cfg.output.format_mode
                if mode in ("zh", "both") or source_is_zh:
                    zh_path = Path(f"{stem_base}{cfg.output.zh_suffix}")
                    write_srt_atomic(zh_path, render_srt(cues, use_translated=True))
                    output_paths.append(str(zh_path))
                if mode in ("bilingual_zh_top", "bilingual_orig_top", "both") and not source_is_zh:
                    bi_path = Path(f"{stem_base}{cfg.output.bilingual_suffix}")
                    write_srt_atomic(
                        bi_path,
                        render_bilingual_srt(cues, zh_on_top=(mode != "bilingual_orig_top")),
                    )
                    output_paths.append(str(bi_path))
            else:
                output_paths.append(str(orig_srt_path))

            if cfg.output.save_glossary_sidecar and glossary_obj is not None:
                gloss_path = Path(f"{stem_base}.glossary.json")
                write_srt_atomic(
                    gloss_path,
                    json.dumps(glossary_obj.model_dump(mode="json"), ensure_ascii=False, indent=2),
                )

            if not cfg.output.keep_orig_srt and str(orig_srt_path) not in output_paths:
                orig_srt_path.unlink(missing_ok=True)
                orig_srt_str = ""
            else:
                orig_srt_str = str(orig_srt_path)

            elapsed = round(time.perf_counter() - t_start, 2)
            st = video_path.stat()
            self.db.upsert_scan_cache(
                str(video_path),
                st.st_size,
                st.st_mtime,
                "completed",
                f"已生成 {', '.join(Path(p).name for p in output_paths)}",
            )

            self._log(
                task_id,
                "INFO",
                "writing",
                f"全部完成（耗时 {elapsed:.1f}s），输出字幕：{', '.join(Path(p).name for p in output_paths)}",
            )
            self._update(
                task_id,
                status="completed",
                stage_label=f"已完成 · {', '.join(Path(p).name for p in output_paths)}",
                progress=100.0,
                orig_srt_path=orig_srt_str,
                output_srt_paths=output_paths,
                elapsed_sec=elapsed,
                finished_at=utc_now_iso(),
            )
        except asyncio.CancelledError:
            self._log(task_id, "WARN", "pipeline", "任务已安全取消")
            self._update(
                task_id,
                status="cancelled",
                stage_label="已取消",
                elapsed_sec=round(time.perf_counter() - t_start, 2),
                finished_at=utc_now_iso(),
            )
        except Exception as exc:
            logger.exception("Task %s failed: %s", task_id, exc)
            self._log(task_id, "ERROR", "pipeline", f"任务执行失败：{exc}")
            self._update(
                task_id,
                status="failed",
                stage_label="执行失败",
                error_message=str(exc),
                elapsed_sec=round(time.perf_counter() - t_start, 2),
                finished_at=utc_now_iso(),
            )
        finally:
            if wav_path.exists():
                wav_path.unlink(missing_ok=True)
