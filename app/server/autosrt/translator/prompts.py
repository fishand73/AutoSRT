"""Prompt engineering for Pass 1 (Global Glossary) and Pass 2 (Contextual Chunk Translation)."""

from __future__ import annotations

import json
from typing import Sequence

from ..media.probe import NfoMetadata
from ..media.srt import SubtitleCue
from .schemas import GlossaryResult


STYLE_GUIDES: dict[str, str] = {
    "film_natural": "影视字幕自然口语风格：简洁凝练、符合中文母语日常口语表达，杜绝翻译腔，兼顾人物情绪与潜台词；单行尽量精炼便于观看。",
    "anime": "二次元/日漫字幕风格：保留恰当的角色语气、敬语/称谓神韵与热血/吐槽节奏，专有招式名与梗贴合常见中文二次元习惯。",
    "documentary": "纪录片/科普风格：术语精准严谨、书面与口语自然过渡，专有名词、历史地名与学科概念遵循标准中文译法。",
    "literal": "高保真直译风格：忠实保留原句含义与信息密度，不随意增删，适合外语学习或双语对照场景。",
}


def compress_script_for_glossary(cues: Sequence[SubtitleCue], max_chars: int = 75000) -> str:
    """Compress full .orig.srt cues (stripping timestamps) for Pass 1 global context analysis."""
    lines = [f"[{c.index}] {c.text.strip()}" for c in cues if c.text.strip()]
    joined = "\n".join(lines)
    if len(joined) <= max_chars:
        return joined

    # For very long movies/recordings, preserve intro + evenly sampled middle + ending
    n = len(lines)
    head_count = min(180, n // 4)
    tail_count = min(120, n // 5)
    middle = lines[head_count : max(head_count, n - tail_count)]

    budget = max_chars - sum(len(x) + 1 for x in lines[:head_count]) - sum(len(x) + 1 for x in lines[n - tail_count :])
    picked_middle: list[str] = []
    if middle and budget > 1000:
        avg_len = max(12, sum(len(x) + 1 for x in middle) // len(middle))
        target_mid = max(20, min(len(middle), budget // avg_len))
        step = max(1.0, len(middle) / float(target_mid))
        idx = 0.0
        while int(idx) < len(middle):
            picked_middle.append(middle[int(idx)])
            idx += step

    parts = lines[:head_count]
    if picked_middle:
        parts.append("... [中间对白按时间均匀采样] ...")
        parts.extend(picked_middle)
    if tail_count > 0:
        parts.append("... [结尾部分对白] ...")
        parts.extend(lines[n - tail_count :])
    return "\n".join(parts)[:max_chars]


def build_pass1_prompts(
    *,
    video_name: str,
    detected_language: str,
    target_language: str,
    style_preset: str,
    cues: Sequence[SubtitleCue],
    nfo: NfoMetadata | None = None,
    custom_prompt: str = "",
) -> tuple[str, str]:
    """Construct System + User prompt for Pass 1: global plot synopsis + character/proper-noun glossary."""
    style_desc = STYLE_GUIDES.get(style_preset, STYLE_GUIDES["film_natural"])
    system_prompt = (
        "你是资深影视字幕组总监兼术语统筹专家。你将通读整部视频的原文字幕脚本（无时间轴压缩版），"
        "在正式分块翻译前完成全局分析，输出一份高质量的“剧情梗概 + 角色名/专有名词对照表”。\n"
        "核心要求：\n"
        "1. 仔细识别全片出现的人名、绰号、地名、组织名、作品名、科技/魔法/行业专有名词，给出全片唯一的标准目标语译名。\n"
        "2. 注意修正 ASR 语音识别可能造成的同音误拼人名（在 notes 中可简注）。\n"
        "3. 如果视频附带了 NFO 官方简介/演职员信息，优先对齐官方通用译名。\n"
        "4. 必须只输出合法 JSON，严格符合给定字段：\n"
        '   {"title_guess": "", "genre": "", "synopsis": "", "tone_guide": "", '
        '"glossary": [{"source": "", "target": "", "category": "character|location|organization|title|term", "notes": ""}]}\n'
        f"目标语言：{target_language}\n"
        f"翻译风格参考：{style_desc}"
    )
    if custom_prompt.strip():
        system_prompt += f"\n用户附加要求：{custom_prompt.strip()}"

    compressed_script = compress_script_for_glossary(cues)
    meta_lines = [
        f"视频文件名：{video_name}",
        f"ASR 识别源语言：{detected_language or 'auto'}",
        f"总字幕句数：{len(cues)}",
    ]
    if nfo:
        nfo_ctx = nfo.to_prompt_context()
        if nfo_ctx:
            meta_lines.append("本地刮削 NFO 参考信息：\n" + nfo_ctx)

    user_prompt = (
        "\n".join(meta_lines)
        + "\n\n以下为整部视频压缩后的原文字幕全文，请提取全局剧情梗概、译风指导以及完整角色名/专有名词对照表（输出严格 JSON）：\n\n"
        + compressed_script
    )
    return system_prompt, user_prompt


def format_glossary_block(glossary: GlossaryResult) -> str:
    """Format Pass 1 glossary into a compact, unambiguous reference section for Pass 2 prompts."""
    sections: list[str] = []
    if glossary.title_guess:
        sections.append(f"作品判断：{glossary.title_guess}（{glossary.genre or '影视'}）")
    if glossary.synopsis:
        sections.append(f"剧情梗概：{glossary.synopsis}")
    if glossary.tone_guide:
        sections.append(f"语气与译法指导：{glossary.tone_guide}")

    if glossary.glossary:
        lines = []
        for item in glossary.glossary:
            note = f"（{item.notes}）" if item.notes else ""
            lines.append(f"- {item.source} => {item.target} [{item.category}]{note}")
        sections.append("角色名与专有名词对照表（必须严格遵守，全片统一）：\n" + "\n".join(lines))
    else:
        sections.append("角色名与专有名词对照表：（无特殊专有名词，请保持前后称谓一致）")
    return "\n\n".join(sections)


def build_pass2_prompts(
    *,
    glossary: GlossaryResult,
    context_cues: Sequence[SubtitleCue],
    target_cues: Sequence[SubtitleCue],
    target_language: str,
    style_preset: str,
    custom_prompt: str = "",
) -> tuple[str, str]:
    """Construct System + User prompt for Pass 2: chunked JSON translation with glossary + 5-line context."""
    style_desc = STYLE_GUIDES.get(style_preset, STYLE_GUIDES["film_natural"])
    system_prompt = (
        f"你是顶级影视字幕翻译专家，请将提供的原文字幕分块精准翻译为{target_language}。\n"
        "必须严格遵守以下规则：\n"
        "1. 严格遵循全局「角色名与专有名词对照表」，绝不擅自更换人名、地名或专有名词译法。\n"
        "2. 结合剧情梗概和「前文历史上下文」保证指代、人称、情绪和口语自然衔接，但**绝对不要**把“前文历史上下文”输出到 translations 数组中。\n"
        "3. 输出必须严格按照输入待译列表的每一条 id 一一对应，不合并、不拆分、不遗漏、不改动 id。\n"
        "4. 若个别短句存在轻微 ASR 识别错词（例如同音字），可根据剧情上下文自然纠偏润色；若遇到纯拟声词/无意义语气词也请给出合理字幕文本，不可返回空字符串。\n"
        "5. 严禁输出 Markdown 解释或额外文字，只输出严格 JSON：\n"
        '   {"translations": [{"id": 1, "text": "译文"}, ...]}\n'
        f"风格准则：{style_desc}"
    )
    if custom_prompt.strip():
        system_prompt += f"\n用户附加要求：{custom_prompt.strip()}"

    glossary_block = format_glossary_block(glossary)
    context_lines = [
        f"[{c.index}] {c.text.strip()}" for c in context_cues if c.text.strip()
    ]
    context_block = (
        "\n".join(context_lines)
        if context_lines
        else "（本分块为片头第一块，无前文上下文）"
    )

    items_payload = [{"id": c.index, "text": c.text.strip()} for c in target_cues]
    user_prompt = (
        f"=== 全局背景与名词对照表 ===\n{glossary_block}\n\n"
        f"=== 前 {len(context_lines)} 句历史上下文（仅供衔接参考，请勿输出） ===\n{context_block}\n\n"
        f"=== 待翻译字幕列表（共 {len(items_payload)} 条，请严格按 id 返回 JSON） ===\n"
        + json.dumps(items_payload, ensure_ascii=False, indent=None)
    )
    return system_prompt, user_prompt
