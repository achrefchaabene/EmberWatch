"""Unit tests for shared sequence metrics (src/evaluation/metrics.py) and D4 report scripts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.evaluate_figlib_reports import (
    run_camera_holdout,
    run_compare,
    run_fusion,
    run_hysteresis,
)
from scripts.samepos_rule import evaluate_rule
from src.evaluation.metrics import (
    causal_hysteresis,
    causal_persistence,
    evaluate_sequence_scores,
    sequence_confusion_metrics,
)


def _synthetic_scores() -> pd.DataFrame:
    """Two sequences: seen camera (hp-n-mobo-c) detected with a dip, unseen camera (sm-w-mobo-c) clean."""
    rows = []
    # Seq 1 (hp-n-mobo-c): quiet before ignition; hits after ignition with a 3-min dip to 0.32
    s1_scores = [0.05, 0.10, 0.05, 0.10, 0.50, 0.60, 0.32, 0.32, 0.32, 0.65, 0.70]
    s1_offsets = [-240, -180, -120, -60, 0, 60, 120, 180, 240, 300, 360]
    for off, sc in zip(s1_offsets, s1_scores, strict=True):
        rows.append({"sequence": "20240701_FireA_hp-n-mobo-c", "offset": off, "smoke": off >= 0, "max_conf": sc})
    # Seq 2 (sm-w-mobo-c): false alarm before ignition, missed after ignition
    s2_scores = [0.50, 0.55, 0.10, 0.05, 0.10, 0.15]
    s2_offsets = [-180, -120, -60, 0, 60, 120]
    for off, sc in zip(s2_offsets, s2_scores, strict=True):
        rows.append({"sequence": "20240702_FireB_sm-w-mobo-c", "offset": off, "smoke": off >= 0, "max_conf": sc})
    return pd.DataFrame(rows)


def test_sequence_confusion_metrics_matches_retained_test_counts():
    # Retained FIgLib test: 152 sequences, 114 detected, 10 false-alarm sequences
    det = np.array([True] * 114 + [False] * 38)
    fa = np.array([True] * 10 + [False] * 142)
    m = sequence_confusion_metrics(det, fa)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (114, 38, 10, 142)
    assert m["accuracy"] == 0.8421
    assert m["precision"] == 0.9194
    assert m["recall"] == 0.75
    assert m["f1"] == 0.8261
    assert m["seq_false_alarm"] == 0.0658


def test_causal_persistence_and_hysteresis_hold_through_dip():
    scores = np.array([0.1, 0.5, 0.5, 0.32, 0.32, 0.32, 0.6])
    offsets = np.arange(len(scores)) * 60
    pers = causal_persistence(scores, threshold=0.38, k=2, n=3)
    hyst = causal_hysteresis(scores, offsets, thr_on=0.38, k=2, n=3, thr_off=0.30, off_minutes=10.0)
    assert pers.tolist() == [False, False, True, True, False, False, False]
    assert hyst.tolist() == [False, False, True, True, True, True, True]


def test_evaluate_sequence_scores_and_report_generators():
    df = _synthetic_scores()
    m = evaluate_sequence_scores(df, "max_conf", thr_on=0.38, k=2, n=3, thr_off=0.30, off_minutes=10.0)
    assert {"accuracy", "precision", "recall", "f1", "fa_episodes_per_cam_day"} <= set(m)
    assert m["recall"] == 0.5 and m["seq_false_alarm"] == 0.5 and m["accuracy"] == 0.5
    assert m["mean_reactivations"] == 0.0

    hyst = run_hysteresis(df, df)
    assert hyst["pick"]["t_on"] == 0.38 and "accuracy" in hyst["test_pick"] and "precision" in hyst["test_pick"]

    df_fus = df.rename(columns={"max_conf": "m2"}).assign(m3=lambda d: d["m2"] * 0.9)
    fus = run_fusion(df_fus, df_fus)
    assert "ref_optionA_test" in fus and "accuracy" in fus["ref_optionA_test"]

    df_cmp = df.rename(columns={"max_conf": "v1"}).assign(v2=lambda d: d["v1"] * 0.95)
    cmp_res = run_compare(df_cmp, df_cmp)
    assert "v1_optionA_test" in cmp_res and "precision" in cmp_res["v1_optionA_test"]

    ref = df[df["sequence"].str.contains("hp-n-mobo-c")].reset_index(drop=True)
    cam = run_camera_holdout(ref, df)
    assert cam["seen_cameras"]["sequences"] == 1 and cam["unseen_cameras"]["sequences"] == 1
    assert cam["seen_cameras"]["f1"] == 1.0 and cam["unseen_cameras"]["f1"] == 0.0


def test_samepos_rule_distinguishes_same_vs_moving_box():
    records = pd.DataFrame(
        [
            {"sequence": "s1", "offset": -60, "smoke": False, "boxes": []},
            {"sequence": "s1", "offset": 0, "smoke": True, "boxes": [[10, 10, 50, 50, 0.8]]},
            {"sequence": "s1", "offset": 60, "smoke": True, "boxes": [[200, 200, 240, 240, 0.8]]},
        ]
    )
    cam_rule = evaluate_rule(records, thr=0.38, k=2, n=3, spatial=False)
    pos_rule = evaluate_rule(records, thr=0.38, k=2, n=3, spatial=True, iou_min=0.1)
    assert cam_rule["detected"] == 1.0 and cam_rule["accuracy"] == 1.0
    assert pos_rule["detected"] == 0.0
