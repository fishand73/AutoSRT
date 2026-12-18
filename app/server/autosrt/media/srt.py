"""SRT parsing, SenseVoice cleanup, noise filtering, auto-wrapping, cue splitting, and atomic writing."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


SRT_TIME_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)
SENSEVOICE_TAG_RE = re.compile(r"<\|([^|>]+)\|>")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?\.…；;])\s+|(?<=[。！？!?；;])")
LANG_TAG_SET = {"zh", "en", "ja", "ko", "yue", "nospeech"}
NON_SPEECH_EVENT_TAGS = {"bgm", "applause", "laughter", "cry", "sneeze", "cough", "breath"}

# At least one meaningful alphanumeric / CJK / Kana / Hangul character
MEANINGFUL_CHAR_RE = re.compile(r"[0-9A-Za-z\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\u00c0-\u024f]")
# Collapse spurious BPE whitespace between CJK / Kana / Hangul characters while keeping Latin word spacing
CJK_INNER_SPACE_RE = re.compile(
    r"(?<=[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af])\s+(?=[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af])"
)
LEADING_JUNK_PUNCT_RE = re.compile(r"^[，。、,.;:·\s]+")
TRAILING_PERIOD_RE = re.compile(r"(?<!\.)[。\.]+$")
ELLIPSIS_GUARD_RE = re.compile(r"(\.{2,}|…+)$")
WRAP_BREAK_RE = re.compile(r"[，。？！、；：…\s]")
SPEAKER_PREFIX_RE = re.compile(r"^\[(S\d+)\]\s*")

# Isolated English/ASCII hallucination words emitted by multilingual ASR on non-English speech
CROSS_LANG_ENGLISH_NOISE = {
    "yeah",
    "yea",
    "yes",
    "oh",
    "ok",
    "okay",
    "no",
    "it",
    "and",
    "how",
    "mh",
    "mm",
    "mmm",
    "hmm",
    "hm",
    "uh",
    "um",
    "ah",
    "ha",
    "hey",
    "hi",
    "bye",
    "wow",
    "thank",
    "thanks",
    "the",
}

ISO639_TO_ASR_LANG: dict[str, str] = {
    "ja": "ja",
    "jpn": "ja",
    "japanese": "ja",
    "en": "en",
    "eng": "en",
    "english": "en",
    "zh": "zh",
    "zho": "zh",
    "chi": "zh",
    "cmn": "zh",
    "chinese": "zh",
    "yue": "yue",
    "cantonese": "yue",
    "ko": "ko",
    "kor": "ko",
    "korean": "ko",
    "fr": "fr",
    "fra": "fr",
    "fre": "fr",
    "de": "de",
    "deu": "de",
    "ger": "de",
    "es": "es",
    "spa": "es",
    "ru": "ru",
    "rus": "ru",
}


@dataclass
class SubtitleCue:
    index: int
    start: float
    end: float
    text: str
    translated: str = ""
    speaker: str = ""


def normalize_asr_language_code(lang: str | None) -> str:
    """Normalize ffprobe/ISO-639 language codes (e.g. jpn -> ja, eng -> en) for ASR engines."""
    raw = (lang or "").strip().lower()
    if not raw or raw in ("auto", "und", "unknown", "mul"):
        return ""
    if raw in ISO639_TO_ASR_LANG:
        return ISO639_TO_ASR_LANG[raw]
    base = raw.split("-")[0].split("_")[0]
    return ISO639_TO_ASR_LANG.get(base, "")


def has_meaningful_speech(text: str) -> bool:
    """Return True if text contains at least one real letter, digit, CJK, Kana, or Hangul char."""
    return bool(MEANINGFUL_CHAR_RE.search(text or ""))


def is_cross_lang_noise(text: str, dominant_lang: str) -> bool:
    """Detect stray English/ASCII single-word ASR hallucinations inside non-English (ja/zh/ko/yue) tracks."""
    cleaned = (text or "").strip()
    if not cleaned:
        return True
    if not has_meaningful_speech(cleaned):
        return True

    dom = (dominant_lang or "").strip().lower()
    if dom not in ("ja", "zh", "ko", "yue"):
        return False

    # Pure ASCII/Latin-only text inside a CJK/Japanese/Korean track
    if re.fullmatch(r"[A-Za-z0-9\s.,?!'\"\-…]+", cleaned):
        words = [w.lower() for w in re.findall(r"[A-Za-z]+", cleaned)]
        if not words:
            return True
        if len(words) == 1 and (len(words[0]) <= 2 or words[0] in CROSS_LANG_ENGLISH_NOISE):
            return True
        if len(words) <= 2 and all(w in CROSS_LANG_ENGLISH_NOISE or len(w) <= 2 for w in words):
            return True
    return False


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
    """
    Strip SenseVoice inline tags (<|ja|><|NEUTRAL|><|Speech|><|withitn|>),
    drop <|nospeech|>/pure non-speech audio events and punctuation-only junk,
    and remove spurious spaces between CJK/Kana characters.
    """
    detected_lang = ""
    tags = [t.strip().lower() for t in SENSEVOICE_TAG_RE.findall(raw_text or "")]
    has_speech_tag = "speech" in tags
    has_non_speech_event = any(t in NON_SPEECH_EVENT_TAGS for t in tags)

    for tag in tags:
        if tag in LANG_TAG_SET and not detected_lang:
            detected_lang = tag

    if detected_lang == "nospeech":
        return "", "nospeech"
    if has_non_speech_event and not has_speech_tag:
        # Pure BGM / applause / laughter event without any meaningful words
        stripped_preview = SENSEVOICE_TAG_RE.sub("", raw_text or "").strip()
        if not has_meaningful_speech(stripped_preview):
            return "", "nospeech"

    cleaned = SENSEVOICE_TAG_RE.sub("", raw_text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = CJK_INNER_SPACE_RE.sub("", cleaned)
    cleaned = LEADING_JUNK_PUNCT_RE.sub("", cleaned).strip()

    if not has_meaningful_speech(cleaned):
        return "", detected_lang or "nospeech"

    return cleaned, detected_lang


def clean_and_wrap_translated_text(
    text: str,
    *,
    max_line_len: int = 22,
    strip_trailing_period: bool = True,
    target_is_cjk: bool = True,
) -> str:
    """
    Clean translated subtitle text and wrap overly long single lines into balanced 2-line captions:
      - Strips stray leading punctuation (e.g. '，我不大' -> '我不大')
      - Strips trailing periods ('。' / '.') while keeping '？', '！', '……'
      - Drops punctuation-only cues and stray untranslated 1-2 letter / English noise words in CJK output
      - Wraps lines exceeding max_line_len near the midpoint on punctuation boundaries
    """
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return ""

    # Strip any accidental speaker tag echoed by LLM (e.g. "[S1] 你好")
    cleaned = SPEAKER_PREFIX_RE.sub("", cleaned).strip()
    if not cleaned:
        return ""

    if target_is_cjk:
        cleaned = CJK_INNER_SPACE_RE.sub("", cleaned)

    cleaned = LEADING_JUNK_PUNCT_RE.sub("", cleaned).strip()

    if strip_trailing_period and not ELLIPSIS_GUARD_RE.search(cleaned):
        cleaned = TRAILING_PERIOD_RE.sub("", cleaned).strip()

    if not has_meaningful_speech(cleaned):
        return ""

    if target_is_cjk:
        # Drop residual untranslated 1-2 Latin letters or single English noise words in CJK subtitles
        alnum_only = re.sub(r"[^\w\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", "", cleaned)
        if not alnum_only:
            return ""
        if re.fullmatch(r"[A-Za-z]{1,2}", alnum_only) or alnum_only.lower() in CROSS_LANG_ENGLISH_NOISE:
            return ""

    if max_line_len > 0 and len(cleaned) > max_line_len:
        mid = len(cleaned) // 2
        best_pos = -1
        min_dist = len(cleaned)
        min_edge = max(3, min(5, max_line_len // 4))
        for m in WRAP_BREAK_RE.finditer(cleaned):
            pos = m.end()
            if min_edge <= pos <= len(cleaned) - min_edge:
                dist = abs(pos - mid)
                if dist < min_dist:
                    min_dist = dist
                    best_pos = pos
        if best_pos != -1:
            line1 = cleaned[:best_pos].rstrip("，、, ")
            line2 = cleaned[best_pos:].lstrip("，、, ")
            if line1 and line2:
                cleaned = f"{line1}\n{line2}"
        elif target_is_cjk:
            cleaned = f"{cleaned[:mid]}\n{cleaned[mid:]}"
        else:
            # For Latin languages, split on nearest space if available
            sp_left = cleaned.rfind(" ", min_edge, mid + 1)
            sp_right = cleaned.find(" ", mid, len(cleaned) - min_edge)
            split_at = sp_left if sp_left != -1 else sp_right
            if split_at != -1:
                cleaned = f"{cleaned[:split_at].strip()}\n{cleaned[split_at:].strip()}"

    return cleaned


def is_cjk_language(target_language: str) -> bool:
    low = (target_language or "").lower()
    return any(tok in low for tok in ("中文", "汉语", "简", "繁", "zh", "cn", "日", "ja", "韩", "ko", "粤"))


def polish_translated_cues(
    cues: Sequence[SubtitleCue],
    *,
    target_language: str = "简体中文",
    max_line_len: int = 22,
    drop_empty: bool = True,
) -> list[SubtitleCue]:
    """
    Post-process translated cues: clean punctuation/noise, wrap long lines,
    drop empty/discarded cues, and renumber indices contiguously (1..N).
    """
    cjk = is_cjk_language(target_language)
    wrap_len = max_line_len if cjk else max(38, max_line_len * 2)
    out: list[SubtitleCue] = []
    for cue in cues:
        raw_trans = (cue.translated or "").strip()
        if not raw_trans:
            if drop_empty:
                continue
            cleaned = ""
        else:
            cleaned = clean_and_wrap_translated_text(
                raw_trans,
                max_line_len=wrap_len,
                strip_trailing_period=cjk,
                target_is_cjk=cjk,
            )
            if not cleaned and drop_empty:
                continue
        out.append(
            SubtitleCue(
                index=len(out) + 1,
                start=cue.start,
                end=cue.end,
                text=cue.text,
                translated=cleaned,
                speaker=cue.speaker,
            )
        )
    return out


def apply_speaker_display(
    cues: Sequence[SubtitleCue],
    *,
    mode: str = "none",
    speaker_names: dict[str, str] | None = None,
) -> list[SubtitleCue]:
    """
    Format translated subtitles with optional speaker markers without mutating original cues:
      - 'none': keep subtitle text clean (speaker tags still improved LLM translation)
      - 'dash': prefix '- ' when speaker changes within 2.5s of the previous line (film/Netflix style)
      - 'label': prefix '[角色名] ' (resolved from Pass 1 glossary) or '[S1] '
    """
    norm_mode = (mode or "none").strip().lower()
    names = speaker_names or {}
    out: list[SubtitleCue] = []
    prev_cue: SubtitleCue | None = None

    for cue in cues:
        trans = (cue.translated or "").strip()
        if trans and cue.speaker:
            if norm_mode == "dash":
                if (
                    prev_cue is not None
                    and prev_cue.speaker
                    and cue.speaker != prev_cue.speaker
                    and (cue.start - prev_cue.end) <= 2.5
                    and not trans.startswith(("- ", "—", "－"))
                ):
                    trans = f"- {trans}"
            elif norm_mode == "label":
                label = (names.get(cue.speaker) or "").strip() or cue.speaker
                prefix = f"[{label}]"
                if not trans.startswith(prefix):
                    trans = f"{prefix} {trans}"

        out.append(
            SubtitleCue(
                index=cue.index,
                start=cue.start,
                end=cue.end,
                text=cue.text,
                translated=trans if cue.translated else cue.translated,
                speaker=cue.speaker,
            )
        )
        if trans:
            prev_cue = cue
    return out


def refine_cues(
    cues: list[SubtitleCue],
    *,
    max_chars: int = 46,
    max_duration: float = 6.5,
    dominant_lang: str = "",
) -> list[SubtitleCue]:
    """
    Clean and refine ASR cues for comfortable TV/mobile viewing:
      - Drop punctuation-only and cross-language hallucination noise
      - Cap overly long display times for 1-2 character filler utterances (e.g. 8s single 'あ。' -> 1.8s)
      - Split excessively long ASR cues proportionally by text length
    """
    refined: list[SubtitleCue] = []
    for cue in cues:
        text = re.sub(r"\s+", " ", (cue.text or "").strip())
        if dominant_lang in ("ja", "zh", "ko", "yue"):
            text = CJK_INNER_SPACE_RE.sub("", text)
        text = LEADING_JUNK_PUNCT_RE.sub("", text).strip()
        if not text or not has_meaningful_speech(text):
            continue
        if dominant_lang and is_cross_lang_noise(text, dominant_lang):
            continue

        start = max(0.0, float(cue.start))
        end = max(start + 0.15, float(cue.end))
        duration = end - start

        # Prevent 1-2 char interjections/sighs from staying on screen for 5-8 seconds
        meaningful_count = len(MEANINGFUL_CHAR_RE.findall(text))
        if meaningful_count <= 2 and duration > 2.2:
            end = start + 1.8
            duration = 1.8

        if len(text) <= max_chars and duration <= max_duration:
            refined.append(
                SubtitleCue(
                    index=0,
                    start=start,
                    end=end,
                    text=text,
                    translated=cue.translated,
                    speaker=cue.speaker,
                )
            )
            continue

        parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(text) if p.strip()]
        if len(parts) <= 1:
            parts = _split_by_length(text, max_chars)

        # Merge tiny consecutive fragments so we don't produce 0.2s flashes
        merged: list[str] = []
        for part in parts:
            if merged and len(merged[-1]) + len(part) + 1 <= max_chars:
                sep = "" if _is_cjk_join(merged[-1], part) else " "
                merged[-1] = f"{merged[-1]}{sep}{part}"
            else:
                merged.append(part)

        # If merged still collapsed to 1 segment but duration > max_duration and text is long enough, soft-split
        if len(merged) == 1 and duration > max_duration and len(merged[0]) >= 16:
            merged = _split_by_length(merged[0], max(14, len(merged[0]) // 2 + 2))

        total_len = sum(max(1, len(p)) for p in merged)
        cursor = start
        for idx, part in enumerate(merged):
            share = duration * (max(1, len(part)) / total_len)
            seg_end = end if idx == len(merged) - 1 else min(end, cursor + max(0.4, share))
            refined.append(
                SubtitleCue(
                    index=0,
                    start=cursor,
                    end=max(cursor + 0.15, seg_end),
                    text=part,
                    speaker=cue.speaker,
                )
            )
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


def parse_srt(content: str, *, parse_speaker_tag: bool = True) -> list[SubtitleCue]:
    """Parse SRT text cleanly, handling UTF-8 BOM, CRLF, multi-line cues, and optional [S1] speaker tags."""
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

        speaker = ""
        if parse_speaker_tag:
            sp_match = SPEAKER_PREFIX_RE.match(body)
            if sp_match:
                speaker = sp_match.group(1)
                body = body[sp_match.end() :].strip()
                if not body:
                    continue

        cues.append(SubtitleCue(index=len(cues) + 1, start=start, end=end, text=body, speaker=speaker))

    return cues


def render_srt(
    cues: list[SubtitleCue],
    *,
    use_translated: bool = False,
    include_speaker: bool = False,
) -> str:
    """Serialize cues into UTF-8 SRT content (optionally persisting [S1] speaker tags on original SRT)."""
    out: list[str] = []
    idx = 0
    for cue in cues:
        if use_translated:
            body = (cue.translated or "").strip()
            if not body:
                continue
        else:
            body = (cue.text or "").strip()
            if not body:
                continue
            if include_speaker and cue.speaker:
                body = f"[{cue.speaker}] {body}"
        idx += 1
        out.append(
            f"{idx}\n"
            f"{format_srt_timestamp(cue.start)} --> {format_srt_timestamp(cue.end)}\n"
            f"{body}\n"
        )
    return "\n".join(out)


def render_bilingual_srt(cues: list[SubtitleCue], *, zh_on_top: bool = True) -> str:
    """Serialize cues into bilingual SRT (translated + original)."""
    out: list[str] = []
    idx = 0
    for cue in cues:
        orig = (cue.text or "").strip()
        trans = (cue.translated or "").strip()
        if not trans and not orig:
            continue
        if trans and orig and trans != orig:
            body = f"{trans}\n{orig}" if zh_on_top else f"{orig}\n{trans}"
        else:
            body = trans or orig
        idx += 1
        out.append(
            f"{idx}\n"
            f"{format_srt_timestamp(cue.start)} --> {format_srt_timestamp(cue.end)}\n"
            f"{body}\n"
        )
    return "\n".join(out)


def write_srt_atomic(path: Path, content: str, *, with_bom: bool | None = None) -> Path:
    """
    Atomically write subtitle file so media scrapers never see partial output.
    Subtitle files (.srt/.ass/.ssa/.vtt) default to UTF-8 with BOM (EF BB BF) + CRLF
    so fnOS / TV / Windows / Kodi / PotPlayer / VLC players always auto-detect UTF-8 without mojibake.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    is_sub = path.suffix.lower() in (".srt", ".ass", ".ssa", ".vtt")
    use_bom = is_sub if with_bom is None else with_bom
    out_text = content
    if is_sub:
        out_text = out_text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")
    encoding = "utf-8-sig" if use_bom else "utf-8"
    tmp = path.with_name(f".{path.name}.autosrt.tmp")
    tmp.write_bytes(out_text.encode(encoding))
    os.replace(tmp, path)
    return path
