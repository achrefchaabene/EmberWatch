"""Offline temporal rules on saved FIgLib boxes: each rule on a tiny hand-made sequence."""

from src.detection.figlib_rules import (evaluate, iou, rule_persistence, rule_score_rise, rule_single,
                                        rule_static, static_filtered)

ROCK = [100, 100, 150, 150]   # a fixed decoy, always at the same place
PLUME = [400, 50, 460, 120]   # the real smoke, appears at offset 0


def frame(offset, *boxes):
    return {"sequence": "S", "offset": offset, "smoke": offset >= 0, "boxes": [list(b) for b in boxes]}


def _sequence():
    """6 pre-ignition frames with the rock at 0.6, then 3 smoke frames with rock + plume at 0.7."""
    pre = [frame(-60 * (6 - i), ROCK + [0.6]) for i in range(6)]
    post = [frame(60 * i, ROCK + [0.6], PLUME + [0.7]) for i in range(3)]
    return pre + post


def test_iou():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert round(iou([0, 0, 10, 10], [5, 0, 15, 10]), 3) == 0.333


def test_single_rule_alarms_on_the_rock_before_ignition():
    assert rule_single(_sequence(), 0.5) == [True] * 9


def test_persistence_does_not_help_against_a_persistent_decoy():
    assert rule_persistence(_sequence(), 0.5, k=3, n=5)[:6] == [False, False, True, True, True, True]


def test_score_rise_ignores_a_stable_decoy_and_fires_when_smoke_appears():
    alarms = rule_score_rise(_sequence(), 0.5, delta=0.05, history=4)
    assert alarms[0]                      # first frame: nothing seen before, cannot know
    assert not any(alarms[1:6])           # the rock keeps the same score: no rise
    assert alarms[6]                      # plume: best score 0.6 -> 0.7


def test_static_filter_drops_the_rock_but_keeps_the_new_plume():
    kept = static_filtered(_sequence(), m=3, n=5)
    assert kept[0] and kept[2]            # not yet seen in 3 previous frames
    assert kept[3] == []                  # rock seen in frames 0-2: ignored from now on
    assert kept[6] == [PLUME + [0.7]]     # plume is new: kept, so the alarm fires at ignition
    alarms = rule_static(_sequence(), 0.5, m=3, n=5)
    assert alarms[3:6] == [False] * 3 and alarms[6]


def test_evaluate_reports_sequence_metrics():
    single = evaluate(_sequence(), rule_single, threshold=0.5)
    static = evaluate(_sequence(), rule_static, threshold=0.5, m=3, n=5)
    assert single["rule"] == "single" and single["sequences_with_false_alarm"] == 1.0
    assert static["rule"] == "static" and static["m"] == 3
    assert static["sequences_detected"] == 1.0 and static["median_ttd_min"] == 0.0
    assert static["fp"] == 3              # frames -360..-240 s, before the rock counts as "static"
