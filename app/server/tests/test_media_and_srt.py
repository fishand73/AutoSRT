"""Unit tests for SRT handling, SenseVoice cleanup, sibling subtitle checks, and ffprobe parsing."""

from pathlib import Path

import numpy as np

from autosrt.asr.diarizer import cluster_speaker_embeddings, diarize_cues
from autosrt.asr.sensevoice import expand_padded_spans
from autosrt.config import ProbeConfig
from autosrt.media.probe import (
    find_external_chinese_subtitles,
    parse_ffprobe_payload,
    read_sibling_nfo,
)
from autosrt.media.srt import (
    SubtitleCue,
    apply_speaker_display,
    clean_and_wrap_translated_text,
    clean_sensevoice_text,
    format_srt_timestamp,
    is_cross_lang_noise,
    normalize_asr_language_code,
    parse_srt,
    polish_translated_cues,
    refine_cues,
    render_bilingual_srt,
    render_srt,
    write_srt_atomic,
)


def test_clean_sensevoice_tags_and_lang():
    text, lang = clean_sensevoice_text("<|en|><|NEUTRAL|><|Speech|><|withitn|>  Hello,   world! ")
    assert text == "Hello, world!"
    assert lang == "en"

    zh_text, zh_lang = clean_sensevoice_text("<|zh|><|HAPPY|><|Speech|>今天天气真不错。")
    assert zh_text == "今天天气真不错。"
    assert zh_lang == "zh"

    # Drop <|nospeech|>, BGM-only, and pure punctuation junk, but KEEP real short words over BGM
    assert clean_sensevoice_text("<|nospeech|><|EMO_UNKNOWN|><|BGM|>.")[0] == ""
    assert clean_sensevoice_text("<|ja|><|NEUTRAL|>。")[0] == ""
    assert clean_sensevoice_text("<|ja|><|NEUTRAL|>...")[0] == ""
    assert clean_sensevoice_text("<|ja|><|NEUTRAL|><|BGM|>いや")[0] == "いや"

    # Strip spurious BPE spaces between Japanese/CJK characters
    ja_text, ja_lang = clean_sensevoice_text("<|ja|><|NEUTRAL|><|Speech|>今どこ あんたバイト じゃ ない？")
    assert ja_text == "今どこあんたバイトじゃない？"
    assert ja_lang == "ja"


def test_noise_filter_wrapping_and_padding():
    assert normalize_asr_language_code("jpn") == "ja"
    assert normalize_asr_language_code("eng") == "en"
    assert normalize_asr_language_code("und") == ""

    # Cross-language English noise dropped in Japanese tracks, preserved in English tracks
    assert is_cross_lang_noise("Yeah.", "ja") is True
    assert is_cross_lang_noise("Thank.", "ja") is True
    assert is_cross_lang_noise("Yeah.", "en") is False
    assert is_cross_lang_noise("No.", "en") is False

    # Translated cleaning: leading junk, trailing period, noise drop, balanced wrapping
    assert clean_and_wrap_translated_text("，我不大。") == "我不大"
    assert clean_and_wrap_translated_text("你明白吗？") == "你明白吗？"
    assert clean_and_wrap_translated_text("……") == ""
    assert clean_and_wrap_translated_text("Yeah.") == ""
    wrapped = clean_and_wrap_translated_text(
        "你现在在哪？不是去打工了吗，我说过要好好联系的。", max_line_len=16
    )
    assert "\n" in wrapped
    assert not wrapped.endswith("。")

    # Cap 8-second single-character sigh to <= 1.8s and filter pure punctuation
    cues = [
        SubtitleCue(index=1, start=10.0, end=18.0, text="あ。"),
        SubtitleCue(index=2, start=19.0, end=21.0, text="."),
        SubtitleCue(index=3, start=22.0, end=23.0, text="Yeah."),
        SubtitleCue(index=4, start=24.0, end=26.5, text="ちゃん と 連絡 して。"),
    ]
    refined = refine_cues(cues, dominant_lang="ja")
    assert len(refined) == 2
    assert refined[0].end - refined[0].start <= 1.81
    assert refined[1].text == "ちゃんと連絡して。"

    # Real ±200ms padding without overlapping neighbors
    spans = [(1000, 5000), (5200, 9000)]
    padded = expand_padded_spans(spans, total_frames=12000, pad_samples=3200)
    assert padded[0] == (0, 5100)
    assert padded[1] == (5100, 12000)

    # Polish translated cues drops empty cues and renumbers cleanly
    polished = polish_translated_cues(
        [
            SubtitleCue(index=1, start=1.0, end=2.0, text=".", translated=""),
            SubtitleCue(index=2, start=3.0, end=4.0, text="はい", translated="好的。"),
        ],
        target_language="简体中文",
        max_line_len=22,
    )
    assert len(polished) == 1
    assert polished[0].index == 1
    assert polished[0].translated == "好的"


def test_srt_roundtrip_and_bilingual():
    cues = [
        SubtitleCue(index=1, start=1.25, end=3.5, text="We have to go now.", translated="我们现在必须走。"),
        SubtitleCue(index=2, start=4.0, end=6.789, text="Wait for me!", translated="等等我！"),
    ]
    assert format_srt_timestamp(3661.045) == "01:01:01,045"

    orig_srt = render_srt(cues, use_translated=False)
    parsed = parse_srt("\ufeff" + orig_srt)
    assert len(parsed) == 2
    assert parsed[0].text == "We have to go now."
    assert abs(parsed[1].end - 6.789) < 0.002

    bi = render_bilingual_srt(cues, zh_on_top=True)
    assert "我们现在必须走。\nWe have to go now." in bi


def test_write_srt_atomic_includes_utf8_bom_and_crlf(tmp_path: Path):
    srt_path = tmp_path / "demo.zh.srt"
    write_srt_atomic(srt_path, "1\n00:00:01,000 --> 00:00:02,000\n你好世界\n")
    raw = srt_path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" in raw
    reparsed = parse_srt(srt_path.read_text(encoding="utf-8-sig"))
    assert len(reparsed) == 1 and reparsed[0].text == "你好世界"

    json_path = tmp_path / "demo.glossary.json"
    write_srt_atomic(json_path, '{"ok": true}\n')
    assert not json_path.read_bytes().startswith(b"\xef\xbb\xbf")


def test_refine_cues_splits_overlong_segment():
    long_text = "First sentence is quite long here. Second sentence continues the dialogue clearly. Third sentence wraps it up."
    cues = [SubtitleCue(index=1, start=0.0, end=12.0, text=long_text)]
    refined = refine_cues(cues, max_chars=50, max_duration=6.0)
    assert len(refined) >= 2
    assert refined[0].start == 0.0
    assert refined[-1].end >= 11.9
    for i in range(1, len(refined)):
        assert refined[i].start >= refined[i - 1].end


def test_find_external_chinese_subtitles(tmp_path: Path):
    video = tmp_path / "Dune.Part.Two.2024.mkv"
    video.write_bytes(b"fake")
    (tmp_path / "Dune.Part.Two.2024.orig.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nHi\n", encoding="utf-8")
    (tmp_path / "Dune.Part.Two.2024.en.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nHi\n", encoding="utf-8")

    cfg = ProbeConfig()
    assert find_external_chinese_subtitles(video, cfg.external_zh_suffixes) == []

    zh_ass = tmp_path / "Dune.Part.Two.2024.chs&eng.ass"
    zh_ass.write_text("[Script Info]", encoding="utf-8")
    found = find_external_chinese_subtitles(video, cfg.external_zh_suffixes)
    assert str(zh_ass) in found

    # Ensure Ep1.mkv is NOT falsely skipped when Ep10.zh.srt exists
    ep1 = tmp_path / "Ep1.mkv"
    ep1.write_bytes(b"fake")
    (tmp_path / "Ep10.zh.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\n你好\n", encoding="utf-8")
    (tmp_path / "Ep1.Special.zh.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\n你好\n", encoding="utf-8")
    assert find_external_chinese_subtitles(ep1, cfg.external_zh_suffixes) == []


def test_parse_ffprobe_embedded_zh_and_audio_selection():
    payload = {
        "format": {"duration": "5400.5"},
        "streams": [
            {"index": 0, "codec_type": "video", "codec_name": "hevc"},
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": "aac",
                "channels": 2,
                "tags": {"language": "eng", "title": "Director Commentary"},
                "disposition": {"default": 0, "comment": 1},
            },
            {
                "index": 2,
                "codec_type": "audio",
                "codec_name": "eac3",
                "channels": 6,
                "tags": {"language": "eng", "title": "English 5.1"},
                "disposition": {"default": 1, "comment": 0},
            },
            {
                "index": 3,
                "codec_type": "subtitle",
                "codec_name": "subrip",
                "tags": {"language": "chi", "title": "简体中文"},
            },
        ],
    }
    dur, subs, audios, best = parse_ffprobe_payload(payload, ProbeConfig())
    assert dur == 5400.5
    assert len(subs) == 1 and subs[0].is_chinese is True
    assert len(audios) == 2
    assert best is not None and best.stream_index == 2 and best.audio_ordinal == 1


def test_read_sibling_nfo(tmp_path: Path):
    video = tmp_path / "Episode01.mkv"
    video.write_bytes(b"fake")
    (tmp_path / "Episode01.nfo").write_text(
        """<episodedetails>
            <title>Pilot</title>
            <showtitle>Severance</showtitle>
            <plot>Mark leads a team of office workers.</plot>
            <actor><name>Adam Scott</name><role>Mark Scout</role></actor>
        </episodedetails>""",
        encoding="utf-8",
    )
    nfo = read_sibling_nfo(video)
    assert nfo is not None
    ctx = nfo.to_prompt_context()
    assert "Severance" in ctx
    assert "Mark Scout" in ctx


def test_speaker_diarization_clustering_and_srt_roundtrip(tmp_path: Path):
    # 3 well-separated synthetic speaker embeddings with different total speaking durations
    rng = np.random.default_rng(42)
    base_a = np.zeros(16, dtype=np.float32)
    base_a[0] = 1.0
    base_b = np.zeros(16, dtype=np.float32)
    base_b[5] = 1.0
    base_c = np.zeros(16, dtype=np.float32)
    base_c[10] = 1.0

    # Speaker B speaks longest (6*2.0 = 12s), A is second (4*2.0 = 8s), C is third (3*1.2 = 3.6s)
    embs = []
    durs = []
    expected_group = []
    for _ in range(4):
        embs.append(base_a + rng.normal(0, 0.04, size=16).astype(np.float32))
        durs.append(2.0)
        expected_group.append("A")
    for _ in range(6):
        embs.append(base_b + rng.normal(0, 0.04, size=16).astype(np.float32))
        durs.append(2.0)
        expected_group.append("B")
    for _ in range(3):
        embs.append(base_c + rng.normal(0, 0.04, size=16).astype(np.float32))
        durs.append(1.2)
        expected_group.append("C")

    labels = cluster_speaker_embeddings(np.vstack(embs), durs, threshold=0.52, max_speakers=6)
    assert len(set(labels)) == 3
    # Longest speaker B -> 0 (S1), second A -> 1 (S2), third C -> 2 (S3)
    assert set(labels[4:10]) == {0}
    assert set(labels[0:4]) == {1}
    assert set(labels[10:13]) == {2}

    # max_speakers=2 caps output to <= 2 clusters
    capped = cluster_speaker_embeddings(np.vstack(embs), durs, threshold=0.52, max_speakers=2)
    assert len(set(capped)) <= 2

    # Missing model skips gracefully instead of raising
    cues_skip = [SubtitleCue(index=1, start=0.0, end=2.0, text="Hello")]
    res = diarize_cues(tmp_path / "missing.wav", cues_skip, tmp_path)
    assert res.skipped_reason != ""

    # .orig.srt [S1]/[S2] round-trip & accidental LLM [S1] echo stripping
    cues = [
        SubtitleCue(index=1, start=1.0, end=3.0, text="Where are you?", translated="[S1] 你在哪里？", speaker="S1"),
        SubtitleCue(index=2, start=3.5, end=5.0, text="Right here.", translated="就在这里。", speaker="S2"),
        SubtitleCue(index=3, start=10.0, end=12.0, text="Okay.", translated="好的。", speaker="S1"),
    ]
    orig_with_spk = render_srt(cues, use_translated=False, include_speaker=True)
    assert "[S1] Where are you?" in orig_with_spk
    assert "[S2] Right here." in orig_with_spk
    reparsed = parse_srt(orig_with_spk)
    assert [c.speaker for c in reparsed] == ["S1", "S2", "S1"]
    assert reparsed[0].text == "Where are you?"

    # refine_cues preserves speaker tags
    refined = refine_cues(reparsed, dominant_lang="en")
    assert [c.speaker for c in refined] == ["S1", "S2", "S1"]

    # clean_and_wrap strips accidental [S1] echoed by LLM
    polished = polish_translated_cues(cues, target_language="简体中文", max_line_len=22)
    assert polished[0].translated == "你在哪里？"
    assert [c.speaker for c in polished] == ["S1", "S2", "S1"]

    # apply_speaker_display modes: none / dash / label
    disp_none = apply_speaker_display(polished, mode="none")
    assert disp_none[1].translated == "就在这里"

    disp_dash = apply_speaker_display(polished, mode="dash")
    assert disp_dash[0].translated == "你在哪里？"
    assert disp_dash[1].translated == "- 就在这里"  # gap 0.5s <= 2.5s -> dash
    assert disp_dash[2].translated == "好的"  # gap 5.0s > 2.5s -> no dash

    disp_label = apply_speaker_display(polished, mode="label", speaker_names={"S1": "女主"})
    assert disp_label[0].translated == "[女主] 你在哪里？"
    assert disp_label[1].translated == "[S2] 就在这里"
