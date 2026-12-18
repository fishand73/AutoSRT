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
    """Compress full .orig.srt cues (stripping timestamps, keeping [S1] speaker tags if present) for Pass 1."""
    lines = [
        f"[{c.index}][{c.speaker}] {c.text.strip()}" if c.speaker else f"[{c.index}] {c.text.strip()}"
        for c in cues
        if c.text.strip()
    ]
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
    has_speakers = any(c.speaker for c in cues)
    speaker_rule = (
        '5. 【声纹说话人分析】原文字幕中带有 [S1]、[S2] 等声纹说话人编号。请结合对话内容推断各主要说话人的身份/称呼/性别语气，'
        '并按 {"source": "S1", "target": "角色名或身份称呼", "category": "character", "notes": "性别与说话风格"} 写入 glossary 对照表，便于后续翻译精准把握人称与语气。\n'
        if has_speakers
        else ""
    )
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
        + speaker_rule
        + f"目标语言：{target_language}\n"
        + f"翻译风格参考：{style_desc}"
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


def extract_speaker_name_map(glossary: GlossaryResult | None) -> dict[str, str]:
    """Extract S1/S2/... -> character name mappings produced by Pass 1 glossary."""
    if glossary is None or not glossary.glossary:
        return {}
    mapping: dict[str, str] = {}
    for item in glossary.glossary:
        src = (item.source or "").strip().strip("[]").upper()
        tgt = (item.target or "").strip()
        if src.startswith("S") and src[1:].isdigit() and tgt and tgt.upper() != src:
            mapping[src] = tgt
    return mapping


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
    has_speakers = any(c.speaker for c in target_cues) or any(c.speaker for c in context_cues)
    speaker_rule = (
        "6. 【多说话人语气衔接】输入项包含 speaker 字段（如 S1、S2）表示不同说话人的声纹编号。请结合全局对照表与前文说话人切换，准确把握人物性别语气、你/我/他指代与问答衔接；严禁把 [S1] 或 S1 等编号输出到译文 text 字段中。\n"
        if has_speakers
        else ""
    )
    system_prompt = (
        f"你是资深影视字幕翻译与校对专家，请将提供的原文字幕分块精准翻译为{target_language}。\n"
        "注意：输入文本来自本地语音识别（ASR），可能存在同音错别字、断词空格、句首轻微吞字、背景音幻觉或偶发中/英/韩串台乱码。\n"
        "必须严格遵守以下规则：\n"
        "1. 【术语统一】严格遵循全局「角色名与专有名词对照表」，绝不擅自更换人名、地名或专有名词译法。\n"
        "2. 【ASR 纠错优先】结合剧情梗概与「前文历史上下文」先还原说话人真实语义，再意译为自然、地道、简练的口语字幕，切勿被明显同音误听字面带偏；绝对不要把“前文历史上下文”输出到 translations 数组中。\n"
        "3. 【主动丢弃杂音】如果某条原文仅为孤立标点、无对话意义的纯环境/喘息杂音，或明显是 ASR 串台误识别的无关乱码，直接将该条译文设为空字符串 \"\"（系统会自动剔除并重排编号）。\n"
        "4. 【字幕标点规范】中文字幕句末不要加句号“。”，仅在需要表达语气时保留“？”、“！”或“……”；避免书面腔与冗余废字。\n"
        "5. 【严格对齐输出】输出必须包含输入待译列表中的每一条 id（含设为空字符串的条目），不合并、不拆分、不遗漏、不改动 id；严禁输出 Markdown 解释或额外文字，只输出严格 JSON：\n"
        '   {"translations": [{"id": 1, "text": "译文"}, ...]}\n'
        + speaker_rule
        + f"风格准则：{style_desc}"
    )
    if custom_prompt.strip():
        system_prompt += f"\n用户附加要求：{custom_prompt.strip()}"

    glossary_block = format_glossary_block(glossary)
    context_lines = [
        f"[{c.index}][{c.speaker}] {c.text.strip()}" if c.speaker else f"[{c.index}] {c.text.strip()}"
        for c in context_cues
        if c.text.strip()
    ]
    context_block = (
        "\n".join(context_lines)
        if context_lines
        else "（本分块为片头第一块，无前文上下文）"
    )

    items_payload = [
        (
            {"id": c.index, "speaker": c.speaker, "text": c.text.strip()}
            if c.speaker
            else {"id": c.index, "text": c.text.strip()}
        )
        for c in target_cues
    ]
    user_prompt = (
        f"=== 全局背景与名词对照表 ===\n{glossary_block}\n\n"
        f"=== 前 {len(context_lines)} 句历史上下文（仅供衔接参考，请勿输出） ===\n{context_block}\n\n"
        f"=== 待翻译字幕列表（共 {len(items_payload)} 条，请严格按 id 返回 JSON） ===\n"
        + json.dumps(items_payload, ensure_ascii=False, indent=None)
    )
    return system_prompt, user_prompt
