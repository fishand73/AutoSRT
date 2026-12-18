"""SRT parsing, SenseVoice tag cleanup, smart cue splitting, and atomic writing."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path


SRT_TIME_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)
SENSEVOICE_TAG_RE = re.compile(r"<\|([^|>]+)\|>")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?\.…；;])\s+|(?<=[。！？!?；;])")
LANG_TAG_SET = {"zh", "en", "ja", "ko", "yue", "nospeech"}


@dataclass
class SubtitleCue:
    index: int
    start: float
    end: float
    text: str
    translated: str = ""


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds into standard SRT timestamp HH:MM:SS,mmm."""
    total_ms = max(0, int(round(seconds * 1000)))
    ms = total_ms % 1000
    total_sec = total_ms // 1000
    sec = total_sec % 60
    total_min = total_sec // 60
    minute = total_min % 60
    hour = total_min // 60
    return f"{hour:02d}:{minute:02d}:{sec:02d},{ms:03d}"


def _parse_ts(h: str, m: str, s: str, ms: str) -> float:
    ms_val = int(ms.ljust(3, "0")[:3])
    return int(h) * 3600 + int(m) * 60 + int(s) + ms_val / 1000.0


def clean_sensevoice_text(raw_text: str) -> tuple[str, str]:
    """Strip SenseVoice inline tags like <|en|><|NEUTRAL|><|Speech|><|withitn|> and return (clean_text, lang)."""
    detected_lang = ""
    tags = SENSEVOICE_TAG_RE.findall(raw_text or "")
    for tag in tags:
        lower = tag.strip().lower()
        if lower in LANG_TAG_SET and not detected_lang:
            detected_lang = lower
    cleaned = SENSEVOICE_TAG_RE.sub("", raw_text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, detected_lang


def refine_cues(
    cues: list[SubtitleCue],
    *,
    max_chars: int = 85,
    max_duration: float = 9.0,
) -> list[SubtitleCue]:
    """Split excessively long ASR cues proportionally by text length for comfortable TV viewing."""
    refined: list[SubtitleCue] = []
    for cue in cues:
        text = re.sub(r"\s+", " ", (cue.text or "").strip())
        if not text:
            continue
        start = max(0.0, float(cue.start))
        end = max(start + 0.15, float(cue.end))
        duration = end - start

        if len(text) <= max_chars and duration <= max_duration:
            refined.append(SubtitleCue(index=0, start=start, end=end, text=text, translated=cue.translated))
            continue

        parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(text) if p.strip()]
        if len(parts) <= 1:
            # Soft split near midpoint on whitespace or CJK character boundary
            parts = _split_by_length(text, max_chars)

        # Merge tiny consecutive fragments so we don't produce 0.2s flashes
        merged: list[str] = []
        for part in parts:
            if merged and len(merged[-1]) + len(part) + 1 <= max_chars:
                sep = "" if _is_cjk_join(merged[-1], part) else " "
                merged[-1] = f"{merged[-1]}{sep}{part}"
            else:
                merged.append(part)

        total_len = sum(max(1, len(p)) for p in merged)
        cursor = start
        for idx, part in enumerate(merged):
            share = duration * (max(1, len(part)) / total_len)
            seg_end = end if idx == len(merged) - 1 else min(end, cursor + max(0.35, share))
            refined.append(SubtitleCue(index=0, start=cursor, end=max(cursor + 0.15, seg_end), text=part))
            cursor = seg_end

    # Ensure strictly monotonic timestamps and 1-based contiguous indices
    for i, cue in enumerate(refined, start=1):
        cue.index = i
        if i > 1 and cue.start < refined[i - 2].end:
            cue.start = refined[i - 2].end
            if cue.end <= cue.start:
                cue.end = cue.start + 0.2
    return refined


def _is_cjk_join(left: str, right: str) -> bool:
    if not left or not right:
        return False
    return ord(left[-1]) > 0x2E80 or ord(right[0]) > 0x2E80


def _split_by_length(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    words = text.split(" ")
    if len(words) > 2:
        chunks: list[str] = []
        cur = ""
        for w in words:
            if cur and len(cur) + 1 + len(w) > max_chars:
                chunks.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}".strip()
        if cur:
            chunks.append(cur)
        return chunks
    return [text[i : i + max_chars].strip() for i in range(0, len(text), max_chars) if text[i : i + max_chars].strip()]


def parse_srt(content: str) -> list[SubtitleCue]:
    """Parse SRT text cleanly, handling UTF-8 BOM, CRLF, and multi-line cues."""
    text = (content or "").lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n{2,}", text.strip())
    cues: list[SubtitleCue] = []

    for block in blocks:
        lines = [line.rstrip() for line in block.split("\n") if line.strip() != ""]
        if not lines:
            continue

        time_line_idx = -1
        match = None
        for idx, line in enumerate(lines[:3]):
            m = SRT_TIME_RE.search(line)
            if m:
                time_line_idx = idx
                match = m
                break
        if match is None:
            continue

        start = _parse_ts(*match.groups()[:4])
        end = _parse_ts(*match.groups()[4:])
        body = "\n".join(lines[time_line_idx + 1 :]).strip()
        if not body:
            continue

        cues.append(SubtitleCue(index=len(cues) + 1, start=start, end=end, text=body))

    return cues


def render_srt(cues: list[SubtitleCue], *, use_translated: bool = False) -> str:
    """Serialize cues into UTF-8 SRT content."""
    out: list[str] = []
    for i, cue in enumerate(cues, start=1):
        body = (cue.translated if use_translated and cue.translated else cue.text).strip()
        if not body:
            body = cue.text.strip()
        out.append(
            f"{i}\n"
            f"{format_srt_timestamp(cue.start)} --> {format_srt_timestamp(cue.end)}\n"
            f"{body}\n"
        )
    return "\n".join(out)


def render_bilingual_srt(cues: list[SubtitleCue], *, zh_on_top: bool = True) -> str:
    """Serialize cues into bilingual SRT (translated + original)."""
    out: list[str] = []
    for i, cue in enumerate(cues, start=1):
        orig = cue.text.strip()
        trans = cue.translated.strip()
        if trans and orig and trans != orig:
            body = f"{trans}\n{orig}" if zh_on_top else f"{orig}\n{trans}"
        else:
            body = trans or orig
        out.append(
            f"{i}\n"
            f"{format_srt_timestamp(cue.start)} --> {format_srt_timestamp(cue.end)}\n"
            f"{body}\n"
        )
    return "\n".join(out)


def write_srt_atomic(path: Path, content: str) -> Path:
    """Atomically write UTF-8 SRT file so media scrapers never see partial output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.autosrt.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)
    return path
