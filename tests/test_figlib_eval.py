"""FIgLib frame-level evaluation: labels from file names and metrics (no weights, no GPU)."""

from types import SimpleNamespace

import pytest

from src.detection.figlib_eval import frame_offset, list_frames, read_rows, score_frames, summarize, write_rows


def test_offset_is_read_from_the_file_name():
    assert frame_offset("1725827454_-02341.jpg") == -2341
    assert frame_offset("1725829795_+00000.jpg") == 0
    assert frame_offset("1725832193_+02398.JPG") == 2398
    assert frame_offset("1725829795-BridgeFire-wilson-e-mobo-c.mp4") is None


def test_frames_are_listed_with_their_label(tmp_path):
    seq = tmp_path / "20240908_BridgeFire_wilson-e-mobo-c"
    seq.mkdir()
    for name in ("1_-00060.jpg", "2_+00000.jpg", "3_+00060.jpg", "video.mp4", "no_offset.jpg"):
        (seq / name).write_bytes(b"x")
    frames = list_frames(tmp_path)
    assert [(f["offset"], f["smoke"]) for f in frames] == [(-60, False), (0, True), (60, True)]
    assert {f["sequence"] for f in frames} == {seq.name}


def test_empty_folder_fails_explicitly(tmp_path):
    with pytest.raises(ValueError, match="No labelled FIgLib frame"):
        list_frames(tmp_path)


def _rows():
    """Two sequences. A: false alarm at -120 s, smoke found at +60 s. B: smoke never found."""
    return [
        {"sequence": "A", "offset": -120, "smoke": False, "max_conf": 0.40},
        {"sequence": "A", "offset": -60, "smoke": False, "max_conf": 0.00},
        {"sequence": "A", "offset": 0, "smoke": True, "max_conf": 0.10},
        {"sequence": "A", "offset": 60, "smoke": True, "max_conf": 0.90},
        {"sequence": "B", "offset": -60, "smoke": False, "max_conf": 0.00},
        {"sequence": "B", "offset": 0, "smoke": True, "max_conf": 0.20},
    ]


def test_frame_and_sequence_metrics_at_a_threshold():
    m = summarize(_rows(), 0.30)
    assert (m["frames"], m["smoke_frames"], m["no_smoke_frames"]) == (6, 3, 3)
    assert m["precision"] == 0.5  # 1 true (A +60) and 1 false (A -120) detection
    assert m["recall"] == 0.3333  # 1 of 3 smoke frames
    assert m["false_positive_rate"] == 0.3333  # 1 of 3 pre-ignition frames
    assert m["sequences_detected"] == 0.5 and m["median_ttd_min"] == 1.0  # A at +60 s, B never
    assert m["sequences_with_false_alarm"] == 0.5


def test_lower_threshold_finds_earlier_smoke():
    m = summarize(_rows(), 0.10)
    assert m["sequences_detected"] == 1.0 and m["median_ttd_min"] == 0.0


def test_scores_keep_the_best_box_and_round_trip_through_csv(tmp_path):
    frames = [{"sequence": "A", "path": tmp_path / "1_-00060.jpg", "offset": -60, "smoke": False},
              {"sequence": "A", "path": tmp_path / "2_+00000.jpg", "offset": 0, "smoke": True}]
    boxes = {"1_-00060.jpg": [], "2_+00000.jpg": [SimpleNamespace(confidence=0.3), SimpleNamespace(confidence=0.8)]}
    rows = score_frames(frames, lambda p: boxes[p.name], log_every=0)
    assert [(r["max_conf"], r["n_boxes"]) for r in rows] == [(0.0, 0), (0.8, 2)]
    write_rows(rows, tmp_path / "out" / "frames.csv")
    assert read_rows(tmp_path / "out" / "frames.csv") == rows
