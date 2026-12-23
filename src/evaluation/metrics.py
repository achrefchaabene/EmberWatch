"""Shared sequence-level detection metrics and strictly causal temporal rules (M2 / M3)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sequence_confusion_metrics(detected: np.ndarray, false_alarm: np.ndarray) -> dict[str, float | int]:
    """Compute sequence-level confusion counts and accuracy, precision, recall, F1.

    Each FIgLib sequence contributes one pre-ignition negative episode (`false_alarm`)
    and one post-ignition positive episode (`detected`), matching the SmokeyNet protocol.
    """
    det = np.asarray(detected, dtype=bool)
    fa = np.asarray(false_alarm, dtype=bool)
    if len(det) != len(fa):
        raise ValueError(f"Mismatched lengths: detected={len(det)}, false_alarm={len(fa)}")
    n_seq = len(det)
    tp = int(det.sum())
    fn = int((~det).sum())
    fp = int(fa.sum())
    tn = int((~fa).sum())
    total = tp + fn + fp + tn
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fa_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "sequences": n_seq,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "seq_false_alarm": round(fa_rate, 4),
    }


def causal_persistence(scores: np.ndarray, threshold: float, k: int, n: int) -> np.ndarray:
    """Strictly causal k-of-n persistence mask over a time-ordered 1D score array."""
    hits = (np.asarray(scores, dtype=np.float64) >= threshold).astype(np.int32)
    if len(hits) == 0:
        return np.zeros(0, dtype=bool)
    return np.convolve(hits, np.ones(n, dtype=np.int32))[: len(hits)] >= k


def causal_hysteresis(
    scores: np.ndarray,
    offsets_s: np.ndarray | None,
    thr_on: float,
    k: int,
    n: int,
    thr_off: float,
    off_minutes: float,
) -> np.ndarray:
    """Strictly causal k-of-n entry with hysteresis exit after `off_minutes` below `thr_off`."""
    arr = np.asarray(scores, dtype=np.float64)
    offs = np.asarray(offsets_s, dtype=np.float64) if offsets_s is not None else None
    hits = arr >= thr_on
    active_mask = np.zeros(len(arr), dtype=bool)
    active = False
    quiet_min = 0.0
    recent: list[bool] = []

    for i, s in enumerate(arr):
        if offs is not None and i > 0:
            step_min = max(0.0, float(offs[i] - offs[i - 1]) / 60.0)
        else:
            step_min = 1.0
        recent.append(bool(hits[i]))
        if len(recent) > n:
            recent.pop(0)

        if not active:
            if sum(recent) >= k:
                active = True
                quiet_min = 0.0
        else:
            quiet_min = quiet_min + step_min if s < thr_off else 0.0
            if quiet_min >= off_minutes:
                active = False
                quiet_min = 0.0
                recent.clear()
        active_mask[i] = active
    return active_mask


def evaluate_sequence_scores(
    df: pd.DataFrame,
    score_col: str,
    thr_on: float,
    k: int,
    n: int,
    thr_off: float | None = None,
    off_minutes: float | None = None,
) -> dict[str, float | int | None]:
    """Evaluate a causal rule across FIgLib sequences, returning accuracy/P/R/F1, TTD, and FA/cam-day."""
    ordered = df.assign(_row=np.arange(len(df))).sort_values(["sequence", "offset", "_row"]).reset_index(drop=True)
    fa_flags: list[bool] = []
    det_flags: list[bool] = []
    ttds: list[float] = []
    pre_minutes_total = 0.0
    fa_episodes_total = 0
    fa_alarm_minutes_total = 0.0
    coverages: list[float] = []
    reactivations: list[int] = []

    use_hyst = thr_off is not None and off_minutes is not None
    for _, grp in ordered.groupby("sequence", sort=False):
        scores = grp[score_col].to_numpy(dtype=np.float64)
        offsets = grp["offset"].to_numpy(dtype=np.float64)
        smoke = grp["smoke"].to_numpy(dtype=bool)
        if use_hyst:
            assert thr_off is not None and off_minutes is not None
            entry = causal_persistence(scores, thr_on, k, n)
            active = causal_hysteresis(scores, offsets, thr_on, k, n, thr_off, off_minutes)
        else:
            entry = causal_persistence(scores, thr_on, k, n)
            active = entry

        pre_active = active[~smoke]
        post_entry = entry[smoke]
        post_active = active[smoke]
        fa_flags.append(bool(pre_active.any()))

        # Detection requires an entry trigger after ignition (hysteresis cannot extend a pre-ignition FA).
        detected = bool(post_entry.any())
        det_flags.append(detected)
        if detected:
            first_idx = int(np.argmax(post_entry))
            ttds.append(float(offsets[smoke][first_idx]) / 60.0)
            after_first = post_active[first_idx:]
            coverages.append(float(after_first.mean()))
            edges = int(np.sum((~after_first[:-1]) & after_first[1:])) if len(after_first) > 1 else 0
            reactivations.append(edges)

        # Pre-ignition false-alarm episodes and duration scaled to camera-days (1440 min).
        n_pre = int((~smoke).sum())
        pre_minutes_total += float(n_pre)
        if n_pre > 0:
            fa_alarm_minutes_total += float(pre_active.sum())
            fa_edges = int(pre_active[0]) + (
                int(np.sum((~pre_active[:-1]) & pre_active[1:])) if n_pre > 1 else 0
            )
            fa_episodes_total += fa_edges

    base = sequence_confusion_metrics(np.asarray(det_flags), np.asarray(fa_flags))
    cam_days = pre_minutes_total / 1440.0 if pre_minutes_total > 0 else 0.0
    return {
        **base,
        "detected": base["recall"],
        "median_ttd_min": round(float(np.median(ttds)), 2) if ttds else None,
        "mean_ttd_min": round(float(np.mean(ttds)), 2) if ttds else None,
        "fa_episodes_per_cam_day": round(fa_episodes_total / cam_days, 2) if cam_days > 0 else 0.0,
        "fa_alarm_min_per_cam_day": round(fa_alarm_minutes_total / cam_days, 1) if cam_days > 0 else 0.0,
        "coverage_after_detect": round(float(np.mean(coverages)), 3) if coverages else None,
        "mean_reactivations": round(float(np.mean(reactivations)), 2) if reactivations else None,
        "seq_with_flicker": round(float(np.mean([r > 0 for r in reactivations])), 3) if reactivations else None,
    }
