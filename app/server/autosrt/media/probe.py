"""Media probing via ffprobe, sibling subtitle checks, and NFO metadata reader."""

from __future__ import annotations

import asyncio
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import ProbeConfig, find_binary


CHINESE_LANG_CODES = {
    "zh",
    "zho",
    "chi",
    "chs",
    "cht",
    "cmn",
    "zh-cn",
    "zh_cn",
    "zh-tw",
    "zh_tw",
    "zh-hk",
    "zh_hk",
    "zh-sg",
    "zh-hans",
    "zh_hans",
    "zh-hant",
    "zh_hant",
    "yue",
    "chinese",
}

CHINESE_TITLE_RE = re.compile(
    r"(中文|简体|繁体|简中|繁中|中英|双语|国语|粤语|普通话|chinese|mandarin|cantonese|simplified|traditional|\bchs\b|\bcht\b|\bzh[-_]?(cn|tw|hk|hans|hant)?\b|\bsc\b|\btc\b)",
    re.IGNORECASE,
)

EXTERNAL_ZH_TOKEN_RE = re.compile(
    r"(^|[.\-_& ])(zh|zh[-_]?(cn|tw|hk|hans|hant|en)|chs|cht|chi|zho|sc|tc|中文|简中|繁中|简体|繁体|中英|双语)([.\-_& ]|$)",
    re.IGNORECASE,
)

COMMENTARY_RE = re.compile(r"(commentary|director|cast|audio description|descriptive|评论|解说)", re.IGNORECASE)


@dataclass
class SubtitleTrackInfo:
    stream_index: int
    codec_name: str
    language: str
    title: str
    is_chinese: bool


@dataclass
class AudioTrackInfo:
    stream_index: int
    audio_ordinal: int
    codec_name: str
    language: str
    title: str
    channels: int
    is_default: bool
    is_commentary: bool


@dataclass
class NfoMetadata:
    title: str = ""
    original_title: str = ""
    show_title: str = ""
    year: str = ""
    plot: str = ""
    actors: list[str] = field(default_factory=list)

    def to_prompt_context(self) -> str:
        parts: list[str] = []
        if self.show_title:
            parts.append(f"剧集名：{self.show_title}")
        if self.title:
            parts.append(f"标题：{self.title}")
        if self.original_title and self.original_title != self.title:
            parts.append(f"原名：{self.original_title}")
        if self.year:
            parts.append(f"年份：{self.year}")
        if self.actors:
            parts.append(f"演职员参考：{', '.join(self.actors[:15])}")
        if self.plot:
            parts.append(f"官方简介：{self.plot[:600]}")
        return "\n".join(parts)


@dataclass
class MediaProbeResult:
    video_path: str
    duration_sec: float = 0.0
    file_size: int = 0
    external_zh_subtitles: list[str] = field(default_factory=list)
    subtitle_tracks: list[SubtitleTrackInfo] = field(default_factory=list)
    audio_tracks: list[AudioTrackInfo] = field(default_factory=list)
    selected_audio: AudioTrackInfo | None = None
    nfo: NfoMetadata | None = None
    probe_error: str = ""

    @property
    def has_external_zh(self) -> bool:
        return bool(self.external_zh_subtitles)

    @property
    def has_embedded_zh(self) -> bool:
        return any(t.is_chinese for t in self.subtitle_tracks)

    def should_skip(self, cfg: ProbeConfig) -> tuple[bool, str]:
        if cfg.skip_if_external_zh and self.has_external_zh:
            names = ", ".join(Path(p).name for p in self.external_zh_subtitles[:3])
            return True, f"同目录已存在中文字幕：{names}"
        if cfg.skip_if_embedded_zh and self.has_embedded_zh:
            zh_tracks = [t for t in self.subtitle_tracks if t.is_chinese]
            desc = ", ".join(
                f"#{t.stream_index}({t.language or t.title or t.codec_name})" for t in zh_tracks[:3]
            )
            return True, f"视频已内封中文字幕：{desc}"
        return False, ""


def is_chinese_subtitle_meta(language: str, title: str) -> bool:
    lang = (language or "").strip().lower()
    if lang in CHINESE_LANG_CODES or lang.startswith("zh-") or lang.startswith("zh_"):
        return True
    if title and CHINESE_TITLE_RE.search(title):
        return True
    return False


SUBTITLE_KNOWN_QUALIFIER_TOKENS = {
    "zh", "zho", "chi", "chs", "cht", "cmn", "cn", "tw", "hk", "sg",
    "hans", "hant", "sc", "tc", "en", "eng", "jp", "jpn", "ja", "ko", "kor",
    "yue", "zh-cn", "zh_cn", "zh-tw", "zh_tw", "zh-hk", "zh_hk", "zh-hans",
    "zh_hans", "zh-hant", "zh_hant", "zh-en", "zh_en", "default", "forced",
    "sdh", "hi", "cc", "ass", "srt", "中文", "简中", "繁中", "简体", "繁体",
    "中英", "双语", "国语", "粤语", "简英", "繁英", "简日", "繁日",
}


def find_external_chinese_subtitles(video_path: Path, configured_suffixes: list[str] | None = None) -> list[str]:
    """Find sibling external Chinese .srt/.ass/.ssa subtitle files strictly matching the video stem."""
    parent = video_path.parent
    if not parent.exists():
        return []

    stem_lower = video_path.stem.lower()
    norm_suffixes = {s.lower() for s in (configured_suffixes or []) if s}
    matches: list[str] = []

    try:
        entries = list(parent.iterdir())
    except OSError:
        return []

    for entry in entries:
        if not entry.is_file():
            continue
        name_lower = entry.name.lower()
        if not name_lower.startswith(stem_lower):
            continue
        remainder = name_lower[len(stem_lower) :]
        # Must immediately start with '.' after stem to prevent Ep1.mkv matching Ep10.zh.srt!
        if not remainder or not remainder.startswith("."):
            continue
        if remainder.endswith(".orig.srt"):
            continue
        ext = entry.suffix.lower()
        if ext not in (".srt", ".ass", ".ssa", ".vtt", ".sup"):
            continue
        if remainder in norm_suffixes:
            matches.append(str(entry))
            continue
        # Match variants like .chs&eng.ass, .zh-CN.default.srt, .sc.forced.ass
        # Reject extra episode/title words like Movie.2.zh.srt or Show.S01E01.Special.zh.srt
        tag_part = remainder[: -len(ext)].lstrip(".")
        if not tag_part or not EXTERNAL_ZH_TOKEN_RE.search(tag_part):
            continue
        raw_tokens = [t for t in re.split(r"[.&_\s]+", tag_part) if t]
        if raw_tokens and all(t in SUBTITLE_KNOWN_QUALIFIER_TOKENS for t in raw_tokens):
            matches.append(str(entry))

    return sorted(matches)


def read_sibling_nfo(video_path: Path) -> NfoMetadata | None:
    """Read Emby/Jellyfin/Kodi/fnOS-Media compatible .nfo metadata if present."""
    candidates = [
        video_path.with_suffix(".nfo"),
        video_path.parent / "movie.nfo",
        video_path.parent / "tvshow.nfo",
        video_path.parent.parent / "tvshow.nfo",
    ]
    meta = NfoMetadata()
    found_any = False

    for cand in candidates:
        if not cand.exists() or not cand.is_file():
            continue
        try:
            raw = cand.read_text(encoding="utf-8", errors="ignore")
            root = ET.fromstring(raw)
        except Exception:
            continue

        found_any = True
        tag = root.tag.lower()
        title = (root.findtext("title") or "").strip()
        orig_title = (root.findtext("originaltitle") or "").strip()
        show_title = (root.findtext("showtitle") or "").strip()
        year = (root.findtext("year") or "").strip()
        plot = (root.findtext("plot") or root.findtext("outline") or "").strip()

        if tag == "tvshow":
            if not meta.show_title and title:
                meta.show_title = title
            if not meta.original_title and orig_title:
                meta.original_title = orig_title
        else:
            if not meta.title and title:
                meta.title = title
            if not meta.original_title and orig_title:
                meta.original_title = orig_title
            if not meta.show_title and show_title:
                meta.show_title = show_title

        if not meta.year and year:
            meta.year = year
        if not meta.plot and plot:
            meta.plot = plot

        for actor in root.findall("actor"):
            name = (actor.findtext("name") or "").strip()
            role = (actor.findtext("role") or "").strip()
            label = f"{name}({role})" if name and role else (name or role)
            if label and label not in meta.actors:
                meta.actors.append(label)

    return meta if found_any else None


def parse_ffprobe_payload(payload: dict[str, Any], cfg: ProbeConfig) -> tuple[float, list[SubtitleTrackInfo], list[AudioTrackInfo], AudioTrackInfo | None]:
    """Parse ffprobe JSON output into duration, subtitle tracks, and preferred audio track."""
    fmt = payload.get("format") or {}
    try:
        duration_sec = float(fmt.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration_sec = 0.0

    sub_tracks: list[SubtitleTrackInfo] = []
    audio_tracks: list[AudioTrackInfo] = []
    audio_ord = 0

    for stream in payload.get("streams") or []:
        ctype = (stream.get("codec_type") or "").lower()
        tags = {str(k).lower(): str(v) for k, v in (stream.get("tags") or {}).items()}
        disp = stream.get("disposition") or {}
        lang = tags.get("language", "").strip()
        title = tags.get("title", tags.get("handler_name", "")).strip()
        s_idx = int(stream.get("index", 0))
        codec = str(stream.get("codec_name") or "")

        if ctype == "subtitle":
            sub_tracks.append(
                SubtitleTrackInfo(
                    stream_index=s_idx,
                    codec_name=codec,
                    language=lang,
                    title=title,
                    is_chinese=is_chinese_subtitle_meta(lang, title),
                )
            )
        elif ctype == "audio":
            is_comment = bool(disp.get("comment") or disp.get("visual_impaired")) or bool(
                COMMENTARY_RE.search(title)
            )
            audio_tracks.append(
                AudioTrackInfo(
                    stream_index=s_idx,
                    audio_ordinal=audio_ord,
                    codec_name=codec,
                    language=lang,
                    title=title,
                    channels=int(stream.get("channels") or 0),
                    is_default=bool(disp.get("default")),
                    is_commentary=is_comment,
                )
            )
            audio_ord += 1

    selected_audio = select_best_audio_track(audio_tracks, cfg)
    return duration_sec, sub_tracks, audio_tracks, selected_audio


def select_best_audio_track(audio_tracks: list[AudioTrackInfo], cfg: ProbeConfig) -> AudioTrackInfo | None:
    if not audio_tracks:
        return None
    candidates = [t for t in audio_tracks if not (cfg.skip_commentary_tracks and t.is_commentary)]
    if not candidates:
        candidates = list(audio_tracks)

    # Prefer default non-commentary track first if present
    defaults = [t for t in candidates if t.is_default]
    if defaults:
        return defaults[0]

    pref_map = {lang.lower(): idx for idx, lang in enumerate(cfg.prefer_audio_languages)}
    candidates.sort(key=lambda t: (pref_map.get(t.language.lower(), 999), t.audio_ordinal))
    return candidates[0]


async def probe_video(
    video_path: str | Path,
    cfg: ProbeConfig,
    *,
    include_nfo: bool = True,
) -> MediaProbeResult:
    """Check sibling external Chinese subtitles and run ffprobe on the video."""
    p = Path(video_path)
    result = MediaProbeResult(video_path=str(p))

    try:
        result.file_size = p.stat().st_size
    except OSError:
        result.file_size = 0

    result.external_zh_subtitles = find_external_chinese_subtitles(p, cfg.external_zh_suffixes)
    if include_nfo:
        result.nfo = read_sibling_nfo(p)

    ffprobe_bin = find_binary("ffprobe", cfg.ffprobe_path)
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(p),
    ]

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=45.0)
        if proc.returncode != 0:
            err = stderr.decode("utf-8", errors="ignore").strip()
            result.probe_error = f"ffprobe 退出码 {proc.returncode}: {err or '无法读取媒体信息'}"
            return result

        payload = json.loads(stdout.decode("utf-8", errors="ignore") or "{}")
        duration, subs, audios, best_audio = parse_ffprobe_payload(payload, cfg)
        result.duration_sec = duration
        result.subtitle_tracks = subs
        result.audio_tracks = audios
        result.selected_audio = best_audio
    except FileNotFoundError:
        result.probe_error = f"未找到 ffprobe 可执行文件 ({ffprobe_bin})，请在系统设置中配置路径"
    except asyncio.TimeoutError:
        result.probe_error = "ffprobe 检查超时（45s），请确认存储磁盘响应正常"
    except Exception as exc:
        result.probe_error = f"ffprobe 解析失败: {exc}"

    return result
