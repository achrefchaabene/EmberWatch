"""Offline evaluation of per-camera vs same-location (spatial IoU) persistence rules on FIgLib boxes.

Usage:
    python scripts/samepos_rule.py val path/to/figlib_boxes_full_frame.jsonl
    python scripts/samepos_rule.py pool path/to/figlib_boxes_pool.jsonl --out-dir docs/results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import sequence_confusion_metrics


def load_boxes_df(path: Path) -> pd.DataFrame:
    """Load a `figlib_boxes_*.jsonl` file into a time-ordered DataFrame."""
    with Path(path).open(encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    return pd.DataFrame(records).sort_values(["sequence", "offset"]).reset_index(drop=True)


def box_iou(a: list[float], b: list[float]) -> float:
    """Compute intersection-over-union for two `[x1, y1, x2, y2, ...]` boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0.0 else 0.0


def sequence_alerts(
    group: pd.DataFrame,
    thr: float,
    k: int,
    n: int,
    spatial: bool,
    iou_min: float,
) -> np.ndarray:
    """Strictly causal k-of-n alerts for one sequence, optionally requiring spatial IoU overlap."""
    filtered = [[box for box in boxes if box[4] >= thr] for boxes in group["boxes"]]
    out: list[bool] = []
    for t in range(len(filtered)):
        window = filtered[max(0, t - n + 1) : t + 1]
        if not spatial:
            out.append(sum(1 for frame_boxes in window if frame_boxes) >= k)
            continue
        matched = False
        for candidate in filtered[t]:
            hits = 1 + sum(
                1 for prev_boxes in window[:-1] if any(box_iou(candidate, prev) >= iou_min for prev in prev_boxes)
            )
            if hits >= k:
                matched = True
                break
        out.append(matched)
    return np.asarray(out, dtype=bool)


def evaluate_rule(
    df: pd.DataFrame,
    thr: float,
    k: int,
    n: int,
    spatial: bool,
    iou_min: float = 0.1,
) -> dict[str, float | int | str | bool | None]:
    """Compute sequence-level accuracy, precision, recall, F1, FA rate, and TTD for one setting."""
    fa_flags: list[bool] = []
    det_flags: list[bool] = []
    ttds: list[float] = []
    for _, grp in df.groupby("sequence", sort=False):
        al = sequence_alerts(grp, thr, k, n, spatial, iou_min)
        smoke = grp["smoke"].to_numpy(dtype=bool)
        fa_flags.append(bool(al[~smoke].any()))
        detected = bool(al[smoke].any())
        det_flags.append(detected)
        if detected:
            ttds.append(float(grp["offset"].to_numpy()[smoke][int(np.argmax(al[smoke]))]) / 60.0)

    metrics = sequence_confusion_metrics(np.asarray(det_flags), np.asarray(fa_flags))
    return {
        "thr": thr,
        "rule": f"{k}/{n}",
        "spatial": spatial,
        "iou": iou_min if spatial else None,
        "seq_fa": round(float(metrics["seq_false_alarm"]), 3),
        "fa_n": int(metrics["fp"]),
        "detected": round(float(metrics["recall"]), 3),
        "accuracy": round(float(metrics["accuracy"]), 3),
        "precision": round(float(metrics["precision"]), 3),
        "median_ttd": round(float(np.median(ttds)), 1) if ttds else None,
        "mean_ttd": round(float(np.mean(ttds)), 1) if ttds else None,
        "f1": round(float(metrics["f1"]), 3),
    }


def run_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate the pre-registered persistence grid across thresholds, (k, n), and spatial IoU."""
    rows: list[dict] = []
    for thr in (0.20, 0.25, 0.30, 0.34, 0.38):
        for k, n in ((2, 3), (3, 5), (2, 2), (3, 3)):
            rows.append(evaluate_rule(df, thr, k, n, spatial=False))
            for iou_min in (0.1, 0.3):
                rows.append(evaluate_rule(df, thr, k, n, spatial=True, iou_min=iou_min))
    return pd.DataFrame(rows)


def main() -> None:
    """CLI entry point for running the per-camera vs same-location persistence grid."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="Split tag used in output CSV filename (e.g. val, pool)")
    parser.add_argument("path", type=Path, help="Path to figlib_boxes_*.jsonl")
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    df = load_boxes_df(args.path)
    result = run_grid(df)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / f"samepos_{args.name}_grid.csv"
    result.to_csv(out_csv, index=False)
    print(args.name, df["sequence"].nunique(), "seq")
    print(result.to_string())


if __name__ == "__main__":
    main()
