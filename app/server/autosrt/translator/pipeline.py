"""Two-pass offline LLM subtitle translation orchestrator."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Callable

from ..config import AppConfig
from ..media.probe import NfoMetadata
from ..media.srt import SubtitleCue, polish_translated_cues
from .llm_client import LlmClient, normalize_gemini_model
from .prompts import build_pass1_prompts, build_pass2_prompts
from .schemas import ChunkTranslationResult, GlossaryResult


ProgressHook = Callable[[str, float, str], None]
LogHook = Callable[[str, str, str], None]
CancelCheck = Callable[[], bool]


@dataclass
class TranslationOutcome:
    cues: list[SubtitleCue]
    glossary: GlossaryResult
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model_used: str = ""
    warnings: list[str] = field(default_factory=list)


class TwoPassTranslator:
    """
    Two-pass LLM subtitle translator:
      Pass 1: Global synopsis + character/proper-noun glossary extraction across the whole film.
      Pass 2: Concurrent chunk translation (50-80 lines/chunk) with glossary + prev 5-line context
              and strict cue-index JSON alignment + missing-line self-healing repair.
    """

    def __init__(self, cfg: AppConfig, client: LlmClient | None = None) -> None:
        self.cfg = cfg
        self.client = client or LlmClient(cfg.llm, cfg.network)

    def _resolve_model(self, model_name: str) -> str:
        if self.cfg.llm.provider == "gemini":
            return normalize_gemini_model(model_name)
        return model_name.strip() or "deepseek-flash"

    async def translate(
        self,
        cues: list[SubtitleCue],
        *,
        video_name: str,
        detected_language: str = "auto",
        nfo: NfoMetadata | None = None,
        existing_glossary: GlossaryResult | None = None,
        glossary_cb: Callable[[GlossaryResult], None] | None = None,
        progress_cb: ProgressHook | None = None,
        log_cb: LogHook | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> TranslationOutcome:
        if not cues:
            return TranslationOutcome(cues=[], glossary=existing_glossary or GlossaryResult())

        total_prompt_tokens = 0
        total_completion_tokens = 0
        warnings: list[str] = []

        glossary_model = self._resolve_model(self.cfg.llm.glossary_model)
        translate_model = self._resolve_model(self.cfg.llm.translate_model)

        # ---- Pass 1: Global Synopsis + Glossary Table ----
        if existing_glossary is not None:
            glossary = existing_glossary
            if log_cb:
                log_cb("INFO", "glossary", f"复用已有全局术语表（{len(glossary.glossary)} 项专词）")
            if progress_cb:
                progress_cb("glossary", 100.0, "已加载现有全局术语对照表")
        else:
            if cancel_check and cancel_check():
                raise asyncio.CancelledError("任务在全局建表前取消")
            if progress_cb:
                progress_cb("glossary", 10.0, f"第一遍全局建表：正在调用 {glossary_model} 分析全片剧情与人名...")
            if log_cb:
                log_cb(
                    "INFO",
                    "glossary",
                    f"Pass 1 开始：压缩 {len(cues)} 条原文字幕，调用 {self.cfg.llm.provider}/{glossary_model} 提取剧情梗概与名词对照表",
                )

            sys_p1, usr_p1 = build_pass1_prompts(
                video_name=video_name,
                detected_language=detected_language,
                target_language=self.cfg.llm.target_language,
                style_preset=self.cfg.llm.style_preset,
                cues=cues,
                nfo=nfo if self.cfg.output.use_nfo_metadata else None,
                custom_prompt=self.cfg.llm.custom_prompt,
            )
            glossary, resp1 = await self.client.complete_json(
                model=glossary_model,
                system_prompt=sys_p1,
                user_prompt=usr_p1,
                schema_model=GlossaryResult,
                temperature=min(0.25, self.cfg.llm.temperature),
                log_cb=log_cb,
                log_stage="glossary",
            )
            total_prompt_tokens += resp1.prompt_tokens
            total_completion_tokens += resp1.completion_tokens
            if glossary_cb:
                try:
                    glossary_cb(glossary)
                except Exception:
                    pass
            if log_cb:
                log_cb(
                    "INFO",
                    "glossary",
                    f"Pass 1 完成（{resp1.latency_ms}ms）：提取 {len(glossary.glossary)} 个角色/专有名词，消耗 {resp1.prompt_tokens}+{resp1.completion_tokens} tokens",
                )
            if progress_cb:
                progress_cb(
                    "glossary",
                    100.0,
                    f"全局建表完成：{len(glossary.glossary)} 项角色/专有名词对照",
                )

        # ---- Pass 2: Concurrent Chunked Translation with Glossary + Context ----
        chunk_size = max(20, min(120, int(self.cfg.llm.chunk_size)))
        context_lines = max(0, min(15, int(self.cfg.llm.context_lines)))
        max_concurrency = max(1, min(16, int(self.cfg.llm.max_concurrency)))

        chunks: list[tuple[int, list[SubtitleCue], list[SubtitleCue]]] = []
        for start_idx in range(0, len(cues), chunk_size):
            end_idx = min(len(cues), start_idx + chunk_size)
            ctx_start = max(0, start_idx - context_lines)
            ctx = cues[ctx_start:start_idx]
            target = cues[start_idx:end_idx]
            chunks.append((len(chunks) + 1, ctx, target))

        total_chunks = len(chunks)
        if log_cb:
            log_cb(
                "INFO",
                "translating",
                f"Pass 2 开始：共切分为 {total_chunks} 块（每块 {chunk_size} 句，前 {context_lines} 句上下文，并发度 {max_concurrency}）",
            )

        sem = asyncio.Semaphore(max_concurrency)
        completed_chunks = 0
        translated_map: dict[int, str] = {}
        token_lock = asyncio.Lock()

        async def _translate_chunk(
            chunk_no: int,
            ctx_cues: list[SubtitleCue],
            target_cues: list[SubtitleCue],
        ) -> None:
            nonlocal completed_chunks, total_prompt_tokens, total_completion_tokens

            async with sem:
                if cancel_check and cancel_check():
                    raise asyncio.CancelledError("任务已取消")

                sys_p2, usr_p2 = build_pass2_prompts(
                    glossary=glossary,
                    context_cues=ctx_cues,
                    target_cues=target_cues,
                    target_language=self.cfg.llm.target_language,
                    style_preset=self.cfg.llm.style_preset,
                    custom_prompt=self.cfg.llm.custom_prompt,
                )
                result, resp = await self.client.complete_json(
                    model=translate_model,
                    system_prompt=sys_p2,
                    user_prompt=usr_p2,
                    schema_model=ChunkTranslationResult,
                    temperature=self.cfg.llm.temperature,
                    log_cb=log_cb,
                    log_stage="translating",
                )

                expected_ids = {c.index for c in target_cues}
                chunk_map: dict[int, str] = {}
                for item in result.translations:
                    if item.id in expected_ids:
                        # Preserve intentional empty string "" when LLM discards ASR noise
                        chunk_map[item.id] = item.text.strip()

                p_tok = resp.prompt_tokens
                c_tok = resp.completion_tokens

                # Self-healing repair pass ONLY for genuinely omitted subtitle indices
                missing_cues = [c for c in target_cues if c.index not in chunk_map]
                if missing_cues:
                    if log_cb:
                        log_cb(
                            "WARN",
                            "translating",
                            f"第 {chunk_no}/{total_chunks} 块缺失 {len(missing_cues)} 条序号，自动发起精准补译...",
                        )
                    sys_rep, usr_rep = build_pass2_prompts(
                        glossary=glossary,
                        context_cues=ctx_cues,
                        target_cues=missing_cues,
                        target_language=self.cfg.llm.target_language,
                        style_preset=self.cfg.llm.style_preset,
                        custom_prompt=self.cfg.llm.custom_prompt,
                    )
                    try:
                        rep_res, rep_resp = await self.client.complete_json(
                            model=translate_model,
                            system_prompt=sys_rep,
                            user_prompt=usr_rep,
                            schema_model=ChunkTranslationResult,
                            temperature=0.1,
                            log_cb=log_cb,
                            log_stage="translating",
                        )
                        p_tok += rep_resp.prompt_tokens
                        c_tok += rep_resp.completion_tokens
                        missing_ids = {c.index for c in missing_cues}
                        for item in rep_res.translations:
                            if item.id in missing_ids:
                                chunk_map[item.id] = item.text.strip()
                    except Exception as exc:
                        warnings.append(f"第 {chunk_no} 块补译失败，保留部分原文: {exc}")

                still_missing = [c.index for c in target_cues if c.index not in chunk_map]
                if still_missing:
                    warnings.append(f"第 {chunk_no} 块仍有 {len(still_missing)} 条未译（ID: {still_missing[:5]}），已回退保留原文")

                non_empty_hits = sum(1 for v in chunk_map.values() if v)
                dropped_noise = sum(1 for v in chunk_map.values() if v == "")

                async with token_lock:
                    translated_map.update(chunk_map)
                    total_prompt_tokens += p_tok
                    total_completion_tokens += c_tok
                    completed_chunks += 1
                    pct = (completed_chunks / total_chunks) * 100.0
                    if progress_cb:
                        progress_cb(
                            "translating",
                            pct,
                            f"第二遍带表翻译：已完成 {completed_chunks}/{total_chunks} 块 ({pct:.0f}%)",
                        )
                    if log_cb:
                        drop_note = f"，剔除杂音 {dropped_noise} 句" if dropped_noise else ""
                        log_cb(
                            "INFO",
                            "translating",
                            f"分块 {chunk_no}/{total_chunks} 完成（{non_empty_hits}/{len(target_cues)} 句有效{drop_note}，{resp.latency_ms}ms）",
                        )

        tasks = [
            asyncio.create_task(_translate_chunk(chunk_no, ctx, tgt))
            for chunk_no, ctx, tgt in chunks
        ]
        try:
            await asyncio.gather(*tasks)
        except Exception:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        raw_out_cues: list[SubtitleCue] = []
        for cue in cues:
            if cue.index in translated_map:
                trans_text = translated_map[cue.index]
            else:
                trans_text = cue.text
            raw_out_cues.append(
                SubtitleCue(
                    index=cue.index,
                    start=cue.start,
                    end=cue.end,
                    text=cue.text,
                    translated=trans_text,
                )
            )

        out_cues = polish_translated_cues(
            raw_out_cues,
            target_language=self.cfg.llm.target_language,
            max_line_len=int(self.cfg.output.wrap_line_chars),
            drop_empty=True,
        )
        if log_cb and len(out_cues) < len(raw_out_cues):
            log_cb(
                "INFO",
                "translating",
                f"终态字幕清洗完成：{len(raw_out_cues)} 条 → {len(out_cues)} 条有效字幕（已自动剔除纯标点/杂音并规范折行）",
            )

        return TranslationOutcome(
            cues=out_cues,
            glossary=glossary,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            model_used=translate_model,
            warnings=warnings,
        )
