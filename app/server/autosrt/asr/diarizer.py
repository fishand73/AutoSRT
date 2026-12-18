"""Lightweight ONNX Speaker Diarization using sherpa-onnx CAM++ embeddings + pure-NumPy clustering."""

from __future__ import annotations

import asyncio
import gc
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from ..media.srt import SubtitleCue
from .base import CancelCheck, ProgressCallback
from .model_manager import MODEL_CATALOG


MIN_EMBED_SECONDS = 0.45
ANCHOR_MIN_SECONDS = 0.75
MAX_WINDOW_SECONDS = 6.0
MAX_ANCHORS = 320
SHORT_NEIGHBOR_GAP_SECONDS = 2.5


@dataclass
class DiarizationResult:
    speaker_count: int = 0
    speaker_counts: dict[str, int] = field(default_factory=dict)
    assigned_cues: int = 0
    total_cues: int = 0
    skipped_reason: str = ""


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-8, norms, 1.0)
    return matrix / safe_norms


def cluster_speaker_embeddings(
    embeddings: np.ndarray,
    durations: list[float],
    *,
    threshold: float = 0.52,
    max_speakers: int = 6,
) -> list[int]:
    """
    Pure-NumPy agglomerative average-linkage (UPGMA) cosine clustering for speaker embeddings.
    Returns 0-based speaker cluster IDs sorted by total speaking duration descending (0 = lead speaker).
    """
    n = int(embeddings.shape[0]) if embeddings.ndim == 2 else 0
    if n == 0:
        return []
    if n == 1:
        return [0]

    normed = _l2_normalize_rows(embeddings.astype(np.float32, copy=False))
    max_k = max(2, int(max_speakers))
    thr = float(min(0.85, max(0.25, threshold)))

    # Select clean longer anchors for stable centroid estimation
    anchor_indices = [i for i, d in enumerate(durations) if d >= ANCHOR_MIN_SECONDS]
    if len(anchor_indices) < min(6, n):
        anchor_indices = list(range(n))
    if len(anchor_indices) > MAX_ANCHORS:
        anchor_indices.sort(key=lambda i: durations[i], reverse=True)
        anchor_indices = sorted(anchor_indices[:MAX_ANCHORS])

    m = len(anchor_indices)
    anchor_embs = normed[anchor_indices]
    sim_mat = np.matmul(anchor_embs, anchor_embs.T).astype(np.float64)
    np.fill_diagonal(sim_mat, -2.0)

    # UPGMA agglomerative clustering on anchors
    clusters: dict[int, list[int]] = {i: [i] for i in range(m)}
    sizes: dict[int, int] = {i: 1 for i in range(m)}
    active = list(range(m))

    while len(active) > 1:
        sub = sim_mat[np.ix_(active, active)]
        flat_idx = int(np.argmax(sub))
        r_pos, c_pos = divmod(flat_idx, len(active))
        best_sim = float(sub[r_pos, c_pos])
        if best_sim < thr and len(active) <= max_k:
            break
        if r_pos == c_pos:
            break

        ci = active[r_pos]
        cj = active[c_pos]
        if ci > cj:
            ci, cj = cj, ci

        si = sizes[ci]
        sj = sizes[cj]
        new_size = si + sj

        # Exact UPGMA average-linkage similarity update
        for ck in active:
            if ck == ci or ck == cj:
                continue
            avg_sim = (si * sim_mat[ci, ck] + sj * sim_mat[cj, ck]) / float(new_size)
            sim_mat[ci, ck] = avg_sim
            sim_mat[ck, ci] = avg_sim
        sim_mat[ci, ci] = -2.0

        clusters[ci].extend(clusters[cj])
        sizes[ci] = new_size
        del clusters[cj]
        del sizes[cj]
        active.remove(cj)

    # Prune tiny outlier clusters when we have > 2 clusters
    min_cluster_size = max(2, int(m * 0.015))
    if len(clusters) > 2:
        centroid_map: dict[int, np.ndarray] = {}
        for cid, members in clusters.items():
            vec = anchor_embs[members].mean(axis=0)
            vnorm = float(np.linalg.norm(vec))
            centroid_map[cid] = vec / vnorm if vnorm > 1e-8 else vec

        major_ids = [cid for cid, mems in clusters.items() if len(mems) >= min_cluster_size]
        if major_ids:
            merge_floor = max(0.30, thr - 0.14)
            for cid in list(clusters.keys()):
                if cid in major_ids or len(clusters) <= 2:
                    continue
                best_target = max(major_ids, key=lambda mid: float(np.dot(centroid_map[cid], centroid_map[mid])))
                best_dot = float(np.dot(centroid_map[cid], centroid_map[best_target]))
                if best_dot >= merge_floor:
                    clusters[best_target].extend(clusters[cid])
                    del clusters[cid]

    # Build final unit centroids from clusters and assign ALL embeddings
    centroids: list[np.ndarray] = []
    for members in clusters.values():
        cvec = anchor_embs[members].mean(axis=0)
        cnorm = float(np.linalg.norm(cvec))
        centroids.append((cvec / cnorm) if cnorm > 1e-8 else cvec)
    centroid_mat = np.vstack(centroids).astype(np.float32)

    all_sims = np.matmul(normed, centroid_mat.T)
    raw_labels = np.argmax(all_sims, axis=1).tolist()

    # Re-index cluster labels by total speech duration descending (0 = S1 lead speaker)
    dur_by_cluster: dict[int, float] = {}
    for idx, lbl in enumerate(raw_labels):
        dur_by_cluster[lbl] = dur_by_cluster.get(lbl, 0.0) + max(0.1, float(durations[idx]))

    ranked = sorted(dur_by_cluster.keys(), key=lambda k: dur_by_cluster[k], reverse=True)
    remap = {old: new_idx for new_idx, old in enumerate(ranked)}
    return [remap[lbl] for lbl in raw_labels]


def diarize_cues(
    wav_path: Path,
    cues: list[SubtitleCue],
    models_dir: Path,
    *,
    cpu_threads: int = 4,
    threshold: float = 0.52,
    max_speakers: int = 6,
    progress_cb: ProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
) -> DiarizationResult:
    """
    Assign speaker labels (S1, S2, ...) in-place on SubtitleCue.speaker using
    sherpa-onnx 3D-Speaker CAM++ ONNX embeddings + pure-NumPy clustering.
    """
    total = len(cues)
    if total == 0:
        return DiarizationResult(total_cues=0, skipped_reason="无有效对白")

    spec = MODEL_CATALOG["speaker-campplus"]
    model_path = Path(models_dir) / spec.subdir / spec.required_files[0]
    if not model_path.exists():
        return DiarizationResult(
            total_cues=total,
            skipped_reason="未下载 3D-Speaker CAM++ 声纹模型（请前往「引擎与模型」一键下载，约 27MB）",
        )

    try:
        import sherpa_onnx  # type: ignore
    except ImportError:
        return DiarizationResult(
            total_cues=total,
            skipped_reason="未安装 sherpa-onnx 依赖，跳过说话人分离",
        )

    if not wav_path.exists():
        return DiarizationResult(total_cues=total, skipped_reason="音频文件不存在，跳过说话人分离")

    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(model_path),
        num_threads=max(1, min(4, int(cpu_threads))),
        debug=False,
        provider="cpu",
    )
    if hasattr(cfg, "validate") and not cfg.validate():
        return DiarizationResult(total_cues=total, skipped_reason="声纹模型配置校验失败")

    try:
        extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
    except Exception as exc:
        return DiarizationResult(
            total_cues=total,
            skipped_reason=f"加载 3D-Speaker 声纹模型失败（可尝试重新下载）：{exc}",
        )
    valid_cue_indices: list[int] = []
    valid_durations: list[float] = []
    valid_embeddings: list[np.ndarray] = []

    try:
        with sf.SoundFile(str(wav_path), mode="r") as audio_file:
            sample_rate = audio_file.samplerate
            total_frames = len(audio_file)
            last_pct = -1.0

            for idx, cue in enumerate(cues):
                if cancel_check and cancel_check():
                    raise asyncio.CancelledError("任务在说话人声纹分离阶段被取消")

                dur = max(0.0, float(cue.end) - float(cue.start))
                if dur >= MIN_EMBED_SECONDS:
                    # Take up to MAX_WINDOW_SECONDS centered on the cue for fast, stable embeddings
                    win_dur = min(dur, MAX_WINDOW_SECONDS)
                    center = (cue.start + cue.end) / 2.0
                    s_sec = max(0.0, center - win_dur / 2.0)
                    start_frame = min(total_frames, max(0, int(round(s_sec * sample_rate))))
                    num_frames = min(total_frames - start_frame, max(0, int(round(win_dur * sample_rate))))
                    if num_frames > 0:
                        audio_file.seek(start_frame)
                        samples = audio_file.read(num_frames, dtype="float32", always_2d=False)
                        if samples.ndim > 1:
                            samples = samples.mean(axis=1)
                        samples = np.ascontiguousarray(samples, dtype=np.float32)

                        stream = extractor.create_stream()
                        stream.accept_waveform(sample_rate, samples)
                        stream.input_finished()
                        if extractor.is_ready(stream):
                            emb = np.asarray(extractor.compute(stream), dtype=np.float32)
                            if emb.size > 0 and float(np.linalg.norm(emb)) > 1e-8:
                                valid_cue_indices.append(idx)
                                valid_durations.append(dur)
                                valid_embeddings.append(emb)

                pct = ((idx + 1) / float(total)) * 90.0
                if progress_cb and (pct - last_pct >= 5.0 or idx + 1 == total):
                    last_pct = pct
                    progress_cb(pct, f"声纹说话人分析中 ({idx + 1}/{total} 句)")
    finally:
        # Immediately release ONNX speaker model RAM on N100
        extractor = None
        gc.collect()

    if not valid_embeddings:
        return DiarizationResult(total_cues=total, skipped_reason="有效语音片段过短，未能提取声纹")

    if progress_cb:
        progress_cb(94.0, f"正在对 {len(valid_embeddings)} 条声纹执行说话人聚类...")

    emb_matrix = np.vstack(valid_embeddings)
    labels = cluster_speaker_embeddings(
        emb_matrix,
        valid_durations,
        threshold=threshold,
        max_speakers=max_speakers,
    )

    for cue_idx, lbl in zip(valid_cue_indices, labels):
        cues[cue_idx].speaker = f"S{lbl + 1}"

    # Assign very short utterances (< 0.45s) to the closest labeled neighbor within 2.5s
    labeled_positions = [i for i, c in enumerate(cues) if c.speaker]
    if labeled_positions:
        for i, cue in enumerate(cues):
            if cue.speaker:
                continue
            best_speaker = ""
            best_gap = SHORT_NEIGHBOR_GAP_SECONDS + 1.0
            # Look backward & forward for nearest labeled cue
            for j in range(i - 1, -1, -1):
                if cues[j].speaker:
                    gap = max(0.0, cue.start - cues[j].end)
                    if gap < best_gap:
                        best_gap = gap
                        best_speaker = cues[j].speaker
                    break
            for j in range(i + 1, total):
                if cues[j].speaker:
                    gap = max(0.0, cues[j].start - cue.end)
                    if gap < best_gap:
                        best_gap = gap
                        best_speaker = cues[j].speaker
                    break
            if best_speaker and best_gap <= SHORT_NEIGHBOR_GAP_SECONDS:
                cue.speaker = best_speaker

    counts = Counter(c.speaker for c in cues if c.speaker)
    ordered_counts = dict(sorted(counts.items(), key=lambda kv: int(kv[0][1:]) if kv[0][1:].isdigit() else 999))
    if progress_cb:
        progress_cb(100.0, f"说话人分离完成：共识别 {len(ordered_counts)} 位说话人")

    return DiarizationResult(
        speaker_count=len(ordered_counts),
        speaker_counts=ordered_counts,
        assigned_cues=sum(ordered_counts.values()),
        total_cues=total,
    )
