"""Offline temporal rules on saved FIgLib detections (no GPU): which alarms survive context.

Input: `figlib_boxes_<mode>.jsonl` written by `figlib_eval` (every box of every frame).
Each rule turns the boxes of a sequence into one alarm decision per frame, then the
same frame / sequence metrics as `figlib_eval.summarize` are computed.

Rules (all causal: a frame only uses itself and the frames BEFORE it, as on a live tower):
- single:      alarm if a box >= threshold (the M2 v1 behaviour, reference);
- persistence: alarm if >= k of the last n frames had a box >= threshold;
- score_rise:  alarm if best score >= threshold AND it rose by >= delta over the median
               of the previous `history` frames (smoke appears, a fixed decoy does not);
- static:      boxes that overlap (IoU >= iou) a box seen in >= m of the previous n frames
               are ignored (a rock or haze bank stays in place for minutes; a new plume
               is not suppressed during its first frames, so its first alarm still fires).

Settings are tuned on the 2022-2023 validation split only; the test is measured once.

Usage:
    python -m src.detection.figlib_rules --boxes artifacts/m2_figlib_val/figlib_boxes_sahi.jsonl \
        --out artifacts/m2_figlib_val/m2_figlib_rules_sahi.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from src.detection.figlib_eval import read_boxes, summarize


def iou(a: list[float], b: list[float]) -> float:
    """Intersection over union of two [x1, y1, x2, y2] boxes."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def by_sequence(records: list[dict]) -> dict[str, list[dict]]:
    """Frames grouped by sequence, in time order (offset)."""
    seqs: dict[str, list[dict]] = {}
    for r in records:
        seqs.setdefault(r["sequence"], []).append(r)
    return {s: sorted(frames, key=lambda r: r["offset"]) for s, frames in seqs.items()}


def best(boxes: list[list[float]]) -> float:
    return max((b[4] for b in boxes), default=0.0)


def rule_single(frames: list[dict], threshold: float) -> list[bool]:
    return [best(f["boxes"]) >= threshold for f in frames]


def rule_persistence(frames: list[dict], threshold: float, k: int, n: int) -> list[bool]:
    hits = rule_single(frames, threshold)
    return [sum(hits[max(0, i - n + 1): i + 1]) >= k for i in range(len(hits))]


def rule_score_rise(frames: list[dict], threshold: float, delta: float, history: int = 10) -> list[bool]:
    scores = [best(f["boxes"]) for f in frames]
    alarms = []
    for i, s in enumerate(scores):
        past = scores[max(0, i - history): i]
        base = statistics.median(past) if past else 0.0  # first frame: compared with "nothing seen"
        alarms.append(s >= threshold and s - base >= delta)
    return alarms


def static_filtered(frames: list[dict], m: int, n: int, iou_min: float = 0.3,
                    floor: float = 0.0) -> list[list[list[float]]]:
    """Boxes of each frame minus those already present in >= m of the previous n frames."""
    kept = []
    for i, f in enumerate(frames):
        past = [[b for b in p["boxes"] if b[4] >= floor] for p in frames[max(0, i - n): i]]
        out = []
        for box in f["boxes"]:
            seen = sum(any(iou(box, q) >= iou_min for q in p) for p in past)
            if seen < m:
                out.append(box)
        kept.append(out)
    return kept


def rule_static(frames: list[dict], threshold: float, m: int, n: int, iou_min: float = 0.3) -> list[bool]:
    return [best(boxes) >= threshold for boxes in static_filtered(frames, m, n, iou_min)]


def evaluate(records: list[dict], rule, **params) -> dict:
    """Apply one rule to every sequence and compute the usual metrics (alarm = score 1, else 0)."""
    rows = []
    for frames in by_sequence(records).values():
        for f, alarm in zip(frames, rule(frames, **params)):
            rows.append({"sequence": f["sequence"], "offset": f["offset"], "smoke": f["smoke"],
                         "max_conf": 1.0 if alarm else 0.0})
    m = summarize(rows, 0.5)
    m.pop("threshold")
    return {"rule": rule.__name__.removeprefix("rule_"), **params, **m}


def grid(records: list[dict], thresholds=(0.25, 0.38, 0.5)) -> list[dict]:
    """Small, explicit grid: few settings, so the validation split is not over-fitted."""
    out = []
    for t in thresholds:
        out.append(evaluate(records, rule_single, threshold=t))
        for k, n in ((2, 3), (3, 5)):
            out.append(evaluate(records, rule_persistence, threshold=t, k=k, n=n))
        for d in (0.2, 0.3):
            out.append(evaluate(records, rule_score_rise, threshold=t, delta=d))
        for m, n in ((5, 10), (8, 10)):
            out.append(evaluate(records, rule_static, threshold=t, m=m, n=n))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--boxes", type=Path, required=True, help="figlib_boxes_<mode>.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="JSON file with one line per rule setting")
    args = parser.parse_args()
    results = grid(read_boxes(args.boxes))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"boxes": str(args.boxes), "results": results}, indent=2), encoding="utf-8")
    keys = ("rule", "threshold", "k", "n", "delta", "m", "sequences_detected", "median_ttd_min",
            "sequences_with_false_alarm", "recall", "false_positive_rate")
    print(" | ".join(keys))
    for r in results:
        print(" | ".join(str(r.get(k, "")) for k in keys))


if __name__ == "__main__":
    main()
