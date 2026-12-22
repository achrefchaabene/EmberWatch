"""Retained alert rule: 2 of 3 frames >= 0.38 to enter, 10 min below 0.30 to exit."""

from src.detection.alert_rule import AlertRule


def _run(scores, times=None):
    rule = AlertRule()
    times = times or [None] * len(scores)
    return [rule.update("CAM", s, t) for s, t in zip(scores, times)]


def test_single_hit_never_alerts():
    # One isolated frame above the threshold is the false-alarm case the rule removes.
    out = _run([0.9, 0.1, 0.1, 0.9, 0.1])
    assert not any(d.new_alert for d in out)


def test_two_of_three_enters_once():
    out = _run([0.1, 0.4, 0.2, 0.5, 0.6, 0.7])
    assert [d.new_alert for d in out] == [False, False, False, True, False, False]
    assert out[-1].active


def test_hysteresis_keeps_alert_through_a_dip():
    # Scores dip under 0.38 but stay >= 0.30: the alert must not flicker off and on.
    out = _run([0.5, 0.5] + [0.32] * 15 + [0.5, 0.5])
    assert sum(d.new_alert for d in out) == 1
    assert all(d.active for d in out[1:])


def test_exit_after_ten_quiet_minutes_then_new_episode():
    out = _run([0.5, 0.5] + [0.1] * 10 + [0.5, 0.5])
    ended = [i for i, d in enumerate(out) if d.ended]
    assert ended == [11]  # 10 frames at 1 min each below 0.30
    assert [i for i, d in enumerate(out) if d.new_alert] == [1, 13]


def test_quiet_time_uses_timestamps():
    # Frames 5 min apart: two quiet frames are enough to reach 10 min.
    times = ["2024-07-01T10:00:00Z", "2024-07-01T10:05:00Z", "2024-07-01T10:10:00Z", "2024-07-01T10:15:00Z"]
    out = _run([0.5, 0.5, 0.1, 0.1], times)
    assert [d.ended for d in out] == [False, False, False, True]


def test_cameras_are_independent():
    rule = AlertRule()
    rule.update("A", 0.9)
    d = rule.update("B", 0.9)
    assert not d.new_alert  # one hit on A and one on B is not 2 of 3 on one camera
    assert rule.update("A", 0.9).new_alert


def test_multi_hour_gap_expires_stale_hit_and_flags_degraded_mode():
    # Regression: a single hit hours ago must NOT combine with one new hit into a 2/3 alert.
    times = [
        "2024-07-01T10:00:00Z",
        "2024-07-01T13:00:00Z",  # 3-hour gap -> stale hit cleared, degraded reason emitted
        "2024-07-01T13:01:00Z",  # second consecutive fresh hit -> triggers alert
    ]
    out = _run([0.85, 0.85, 0.85], times)
    assert not out[0].new_alert and not out[0].frame_gap
    assert not out[1].new_alert and not out[1].active
    assert out[1].frame_gap and out[1].degraded_reasons == ["frame_gap"]
    assert out[2].new_alert and out[2].active and not out[2].frame_gap


def test_gap_just_above_max_gap_minutes_resets_window():
    times = [
        "2024-07-01T10:00:00Z",
        "2024-07-01T10:06:00Z",  # 6 min > 5 min default max_gap_minutes
    ]
    out = _run([0.9, 0.9], times)
    assert not out[1].new_alert
    assert out[1].frame_gap and "frame_gap" in out[1].degraded_reasons
