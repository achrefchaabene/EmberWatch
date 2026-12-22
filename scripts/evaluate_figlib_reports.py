"""Reproducible D4 evaluation reports from saved FIgLib frame score CSVs (no GPU required).

Regenerates from saved validation and test CSVs:
  - hysteresis:  selects (thr_off, off_minutes) on validation, evaluates once on test -> hyst_results.json
  - fusion:      selects M2 / M3 fusion operating points on validation, evaluates once on test -> fusion_results.json
  - compare:     compares M2 v1 vs M2 v2 checkpoints selected on validation -> test_compare.json
  - cameras:     computes seen vs unseen (camera-held-out) sequence accuracy/P/R/F1 on test

All selection happens strictly on the validation CSV; test is measured once per chosen setting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.detection.figlib_eval import camera_of
from src.evaluation.metrics import (
    causal_persistence,
    evaluate_sequence_scores,
    sequence_confusion_metrics,
)


def _load_scores(path: Path, score_col: str) -> pd.DataFrame:
    """Read a frame score CSV and normalize required columns."""
    df = pd.read_csv(path)
    if score_col not in df.columns:
        raise ValueError(f"Column '{score_col}' not found in {path} (columns: {list(df.columns)})")
    out = df.copy()
    out["offset"] = out["offset"].astype(int)
    if out["smoke"].dtype == object:
        out["smoke"] = out["smoke"].astype(str).str.lower() == "true"
    else:
        out["smoke"] = out["smoke"].astype(bool)
    out[score_col] = out[score_col].astype(float)
    return out


def run_hysteresis(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    score_col: str = "max_conf",
    thr_on: float = 0.38,
    k: int = 2,
    n: int = 3,
    thr_offs: tuple[float, ...] = (0.10, 0.20, 0.30, 0.38),
    off_minutes_grid: tuple[float, ...] = (3.0, 5.0, 10.0, 15.0),
) -> dict:
    """Select hysteresis exit parameters on validation and measure once on test."""
    val_base = evaluate_sequence_scores(val_df, score_col, thr_on, k, n)
    grid_rows: list[dict] = []
    for t_off in thr_offs:
        for mins in off_minutes_grid:
            m = evaluate_sequence_scores(val_df, score_col, thr_on, k, n, thr_off=t_off, off_minutes=mins)
            grid_rows.append({"t_off": t_off, "m": mins, **m})

    # Pre-registered rule: zero reactivations on validation, shortest memory (m), then highest exit threshold.
    zero_flicker = [r for r in grid_rows if (r["mean_reactivations"] or 0.0) == 0.0]
    pool = zero_flicker or grid_rows
    pick = min(pool, key=lambda r: (r["mean_reactivations"] or 99.0, r["m"], -r["t_off"]))

    test_base = evaluate_sequence_scores(test_df, score_col, thr_on, k, n)
    test_pick = evaluate_sequence_scores(
        test_df, score_col, thr_on, k, n, thr_off=float(pick["t_off"]), off_minutes=float(pick["m"])
    )
    return {
        "val_base": val_base,
        "pick": {"t_on": thr_on, "rule": f"{k}/{n}", "t_off": pick["t_off"], "m": int(pick["m"])},
        "val_pick": pick,
        "test_base": test_base,
        "test_pick": test_pick,
        "val_grid": grid_rows,
    }


def _alerts_from_score(df: pd.DataFrame, score: np.ndarray, thr: float, k: int, n: int) -> np.ndarray:
    out = np.zeros(len(df), dtype=bool)
    for _, grp in df.assign(_s=score).groupby("sequence", sort=False):
        out[grp.index.to_numpy()] = causal_persistence(grp["_s"].to_numpy(), thr, k, n)
    return out


def _metrics_from_alerts(df: pd.DataFrame, alerts: np.ndarray) -> dict[str, float | int | None]:
    fa, det, ttds = [], [], []
    for _, grp in df.assign(_a=alerts).groupby("sequence", sort=False):
        al = grp["_a"].to_numpy(dtype=bool)
        sm = grp["smoke"].to_numpy(dtype=bool)
        fa.append(bool(al[~sm].any()))
        hit = bool(al[sm].any())
        det.append(hit)
        if hit:
            ttds.append(float(grp["offset"].to_numpy()[sm][int(np.argmax(al[sm]))]) / 60.0)
    m = sequence_confusion_metrics(np.asarray(det), np.asarray(fa))
    return {
        **m,
        "detected": m["recall"],
        "median_ttd_min": round(float(np.median(ttds)), 2) if ttds else None,
        "mean_ttd_min": round(float(np.mean(ttds)), 2) if ttds else None,
    }


def run_fusion(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    m2_col: str = "m2",
    m3_col: str = "m3",
    fa_caps: tuple[float, ...] = (0.0, 0.05),
) -> dict:
    """Evaluate M2-only, M2 AND M3, and weighted M2+M3 fusion chosen on validation."""
    val_ord = val_df.assign(_r=np.arange(len(val_df))).sort_values(["sequence", "offset", "_r"]).reset_index(drop=True)
    test_ord = (
        test_df.assign(_r=np.arange(len(test_df))).sort_values(["sequence", "offset", "_r"]).reset_index(drop=True)
    )
    m2v, m3v = val_ord[m2_col].to_numpy(), val_ord[m3_col].to_numpy()
    m2t, m3t = test_ord[m2_col].to_numpy(), test_ord[m3_col].to_numpy()

    out: dict[str, dict] = {}
    rules = ((1, 1), (2, 3), (3, 5))
    thrs = tuple(np.round(np.arange(0.20, 0.71, 0.02), 2))

    for cap in fa_caps:
        # 1. M2 only
        cand_m2 = [
            ({"t2": float(t2), "t3": None, "w": None, "rule": f"{k}/{n}"},
             _metrics_from_alerts(val_ord, _alerts_from_score(val_ord, m2v, float(t2), k, n)))
            for t2 in thrs for k, n in rules
        ]
        ok = [c for c in cand_m2 if c[1]["seq_false_alarm"] <= cap + 1e-9] or cand_m2
        s_best, v_best = max(ok, key=lambda c: (c[1]["f1"], -(c[1]["median_ttd_min"] or 99.0)))
        k, n = map(int, s_best["rule"].split("/"))
        out[f"m2_fa<={cap}"] = {
            "setting": s_best,
            "val": v_best,
            "test": _metrics_from_alerts(test_ord, _alerts_from_score(test_ord, m2t, s_best["t2"], k, n)),
        }

        # 2. M2 AND M3
        cand_and = [
            ({"t2": float(t2), "t3": float(t3), "w": None, "rule": f"{k}/{n}"},
             _metrics_from_alerts(
                 val_ord,
                 _alerts_from_score(val_ord, m2v, float(t2), k, n) & (m3v >= float(t3)),
             ))
            for t2 in thrs for t3 in (0.30, 0.50, 0.70) for k, n in rules
        ]
        ok = [c for c in cand_and if c[1]["seq_false_alarm"] <= cap + 1e-9] or cand_and
        s_best, v_best = max(ok, key=lambda c: (c[1]["f1"], -(c[1]["median_ttd_min"] or 99.0)))
        k, n = map(int, s_best["rule"].split("/"))
        out[f"and_fa<={cap}"] = {
            "setting": s_best,
            "val": v_best,
            "test": _metrics_from_alerts(
                test_ord,
                _alerts_from_score(test_ord, m2t, s_best["t2"], k, n) & (m3t >= s_best["t3"]),
            ),
        }

        # 3. Weighted average w * M2 + (1 - w) * M3
        cand_avg = [
            ({"t2": float(t2), "t3": None, "w": float(w), "rule": f"{k}/{n}"},
             _metrics_from_alerts(
                 val_ord,
                 _alerts_from_score(val_ord, float(w) * m2v + (1.0 - float(w)) * m3v, float(t2), k, n),
             ))
            for w in (0.5, 0.7, 0.85) for t2 in thrs for k, n in rules
        ]
        ok = [c for c in cand_avg if c[1]["seq_false_alarm"] <= cap + 1e-9] or cand_avg
        s_best, v_best = max(ok, key=lambda c: (c[1]["f1"], -(c[1]["median_ttd_min"] or 99.0)))
        k, n = map(int, s_best["rule"].split("/"))
        w = s_best["w"]
        out[f"avg_fa<={cap}"] = {
            "setting": s_best,
            "val": v_best,
            "test": _metrics_from_alerts(
                test_ord, _alerts_from_score(test_ord, w * m2t + (1.0 - w) * m3t, s_best["t2"], k, n)
            ),
        }

    out["ref_optionA_test"] = evaluate_sequence_scores(test_ord, m2_col, 0.38, 2, 3)
    return out


def run_compare(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    v1_col: str = "v1",
    v2_col: str = "v2",
) -> dict:
    """Compare M2 v1 (option A) against M2 v2 operating points selected on validation."""
    thrs = tuple(np.round(np.arange(0.18, 0.501, 0.02), 2))
    rules = ((1, 1), (2, 3), (3, 5))
    cand = [
        (float(t), k, n, evaluate_sequence_scores(val_df, v2_col, float(t), k, n))
        for t in thrs for k, n in rules
    ]
    zero_fa = [c for c in cand if c[3]["seq_false_alarm"] == 0.0]
    best_t, best_k, best_n, val_best = max(
        zero_fa or cand, key=lambda c: (c[3]["f1"], -(c[3]["median_ttd_min"] or 99.0))
    )
    return {
        "v1_optionA_test": evaluate_sequence_scores(test_df, v1_col, 0.38, 2, 3),
        "v2_val_selected": {"thr": best_t, "rule": f"{best_k}/{best_n}", "val": val_best},
        f"v2_fine_pick_test({best_t},{best_k}/{best_n})": evaluate_sequence_scores(
            test_df, v2_col, best_t, best_k, best_n
        ),
        "v2_at_v1_setting_test(0.38,2/3)": evaluate_sequence_scores(test_df, v2_col, 0.38, 2, 3),
    }


def run_camera_holdout(
    ref_df: pd.DataFrame,
    test_df: pd.DataFrame,
    score_col: str = "max_conf",
    thr_on: float = 0.38,
    k: int = 2,
    n: int = 3,
    thr_off: float = 0.30,
    off_minutes: float = 10.0,
) -> dict:
    """Break down test sequence metrics between cameras seen in `ref_df` vs unseen cameras."""
    seen_cameras = {camera_of(seq) for seq in ref_df["sequence"].unique()}
    test_cams = test_df["sequence"].map(camera_of)
    seen_mask = test_cams.isin(seen_cameras)

    seen_df = test_df[seen_mask].reset_index(drop=True)
    unseen_df = test_df[~seen_mask].reset_index(drop=True)
    overall = evaluate_sequence_scores(test_df, score_col, thr_on, k, n, thr_off=thr_off, off_minutes=off_minutes)
    seen_m = (
        evaluate_sequence_scores(seen_df, score_col, thr_on, k, n, thr_off=thr_off, off_minutes=off_minutes)
        if len(seen_df) else None
    )
    unseen_m = (
        evaluate_sequence_scores(unseen_df, score_col, thr_on, k, n, thr_off=thr_off, off_minutes=off_minutes)
        if len(unseen_df) else None
    )
    drop_pts = (
        round((float(seen_m["f1"]) - float(unseen_m["f1"])) * 100.0, 2)
        if seen_m is not None and unseen_m is not None else None
    )
    return {
        "rule": {"thr_on": thr_on, "k": k, "n": n, "thr_off": thr_off, "off_minutes": off_minutes},
        "overall": overall,
        "seen_cameras": seen_m,
        "unseen_cameras": unseen_m,
        "f1_drop_pts_seen_minus_unseen": drop_pts,
    }


def main() -> None:
    """CLI entry point for regenerating D4 evaluation reports."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_hyst = sub.add_parser("hysteresis", help="Select hysteresis on val and evaluate once on test")
    p_hyst.add_argument("--val", type=Path, required=True)
    p_hyst.add_argument("--test", type=Path, required=True)
    p_hyst.add_argument("--score-col", default="max_conf")
    p_hyst.add_argument("--thr-on", type=float, default=0.38)
    p_hyst.add_argument("--k", type=int, default=2)
    p_hyst.add_argument("--n", type=int, default=3)
    p_hyst.add_argument("--out", type=Path, default=Path("docs/results/hyst_results.json"))

    p_fus = sub.add_parser("fusion", help="Evaluate M2/M3 fusion rules selected on val")
    p_fus.add_argument("--val", type=Path, required=True)
    p_fus.add_argument("--test", type=Path, required=True)
    p_fus.add_argument("--m2-col", default="m2")
    p_fus.add_argument("--m3-col", default="m3")
    p_fus.add_argument("--out", type=Path, default=Path("docs/results/fusion_results.json"))

    p_cmp = sub.add_parser("compare", help="Compare M2 v1 vs M2 v2 on val/test score CSVs")
    p_cmp.add_argument("--val", type=Path, required=True)
    p_cmp.add_argument("--test", type=Path, required=True)
    p_cmp.add_argument("--v1-col", default="v1")
    p_cmp.add_argument("--v2-col", default="v2")
    p_cmp.add_argument("--out", type=Path, default=Path("docs/results/test_compare.json"))

    p_cam = sub.add_parser("cameras", help="Seen vs unseen (camera-held-out) test F1 breakdown")
    p_cam.add_argument("--ref", type=Path, required=True, help="Validation or training pool CSV defining seen cameras")
    p_cam.add_argument("--test", type=Path, required=True)
    p_cam.add_argument("--score-col", default="max_conf")
    p_cam.add_argument("--out", type=Path, default=Path("docs/results/m2_camera_holdout.json"))

    args = parser.parse_args()
    if args.cmd == "hysteresis":
        res = run_hysteresis(
            _load_scores(args.val, args.score_col),
            _load_scores(args.test, args.score_col),
            score_col=args.score_col,
            thr_on=args.thr_on,
            k=args.k,
            n=args.n,
        )
    elif args.cmd == "fusion":
        val_df = _load_scores(args.val, args.m2_col)
        val_df[args.m3_col] = val_df[args.m3_col].astype(float)
        test_df = _load_scores(args.test, args.m2_col)
        test_df[args.m3_col] = test_df[args.m3_col].astype(float)
        res = run_fusion(val_df, test_df, m2_col=args.m2_col, m3_col=args.m3_col)
    elif args.cmd == "compare":
        val_df = _load_scores(args.val, args.v1_col)
        val_df[args.v2_col] = val_df[args.v2_col].astype(float)
        test_df = _load_scores(args.test, args.v1_col)
        test_df[args.v2_col] = test_df[args.v2_col].astype(float)
        res = run_compare(val_df, test_df, v1_col=args.v1_col, v2_col=args.v2_col)
    else:
        res = run_camera_holdout(
            _load_scores(args.ref, args.score_col),
            _load_scores(args.test, args.score_col),
            score_col=args.score_col,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
