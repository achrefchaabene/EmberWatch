"""FIgLib frame-level evaluation: labels from file names and metrics (no weights, no GPU)."""

from types import SimpleNamespace

import pytest

from src.detection.figlib_eval import (
    camera_of,
    frame_offset,
    list_frames,
    mode_name,
    per_camera,
    per_sequence,
    read_boxes,
    read_rows,
    score_frames,
    sequences_from_manifest,
    summarize,
    write_boxes,
    write_rows,
)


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
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 2, 2)  # confusion matrix, sums to 6 frames


def test_lower_threshold_finds_earlier_smoke():
    m = summarize(_rows(), 0.10)
    assert m["sequences_detected"] == 1.0 and m["median_ttd_min"] == 0.0


def test_scores_keep_the_best_box_and_round_trip_through_csv(tmp_path):
    frames = [{"sequence": "A", "path": tmp_path / "1_-00060.jpg", "offset": -60, "smoke": False},
              {"sequence": "A", "path": tmp_path / "2_+00000.jpg", "offset": 0, "smoke": True}]
    boxes = {"1_-00060.jpg": [],
             "2_+00000.jpg": [SimpleNamespace(box=[10.4, 20.6, 50.0, 80.2], confidence=0.3),
                              SimpleNamespace(box=[100.0, 5.0, 140.0, 30.0], confidence=0.81234)]}
    rows, records = score_frames(frames, lambda p: boxes[p.name], log_every=0)
    assert [(r["max_conf"], r["n_boxes"]) for r in rows] == [(0.0, 0), (0.81234, 2)]
    write_rows(rows, tmp_path / "out" / "frames.csv")
    assert read_rows(tmp_path / "out" / "frames.csv") == rows
    # every box is kept in frame pixels: this is what tells WHERE the false alarms are
    assert records[1]["boxes"] == [[10, 21, 50, 80, 0.3], [100, 5, 140, 30, 0.812]]
    write_boxes(records, tmp_path / "out" / "boxes.jsonl")
    assert read_boxes(tmp_path / "out" / "boxes.jsonl") == records


@pytest.mark.parametrize("sequence, camera", [
    ("20240625_OtayFire_om-s-mobo-c", "om-s-mobo-c"),
    ("20240130.091751-FIRE-wilson-e-mobo-c", "wilson-e-mobo-c"),  # hyphen naming, "FIRE" is not the camera
    ("20251102_ScissorsFire_mp-n-mobo-m", "mp-n-mobo-m"),          # monochrome (night) camera
    ("GilmanFire_tdllns-mobo-c", "tdllns-mobo-c"),                 # camera without a direction
    ("20190610-FIRE-sdsc-e-mobo-c.123456", "sdsc-e-mobo-c"),       # ".HHMMSS" suffix
    ("no_camera_here", "here"),
    ("weird", "unknown"),
])
def test_camera_is_read_from_the_sequence_name(sequence, camera):
    assert camera_of(sequence) == camera


def test_frames_can_be_restricted_to_a_sequence_list(tmp_path):
    for seq in ("val_a", "test_b"):
        (tmp_path / seq).mkdir()
        (tmp_path / seq / "1_-00060.jpg").write_bytes(b"x")
    assert {f["sequence"] for f in list_frames(tmp_path, {"val_a"})} == {"val_a"}
    with pytest.raises(ValueError, match="not found"):
        list_frames(tmp_path, {"val_a", "missing_seq"})  # a typo in the list must not shrink the set silently


def test_per_sequence_and_per_camera_false_alarms():
    rows = [{**r, "sequence": f"2024_{r['sequence']}Fire_{'hp' if r['sequence'] == 'A' else 'sm'}-n-mobo-c"}
            for r in _rows()]
    seqs = per_sequence(rows, 0.30)
    a, b = seqs
    assert (a["camera"], a["frames_before"], a["flagged_before"], a["flagged_before_share"]) == ("hp-n-mobo-c", 2, 1, 0.5)
    assert (a["detected"], a["ttd_min"]) == (True, 1.0)
    assert (b["detected"], b["ttd_min"], b["flagged_before"]) == (False, None, 0)
    cams = per_camera(seqs)
    assert [c["camera"] for c in cams] == ["hp-n-mobo-c", "sm-n-mobo-c"]  # worst camera first
    assert cams[0]["false_positive_rate"] == 0.5 and cams[1]["false_positive_rate"] == 0.0


def test_mode_name_keeps_v1_file_names_and_marks_new_settings():
    assert mode_name(True) == "full_frame"
    assert mode_name(False) == "sahi"  # v1 default: same file names as before
    assert mode_name(False, 1024, 0.1, True) == "sahi_t1024_o10"
    assert mode_name(False, 640, 0.2, False) == "sahi_t640_o20_noglobal"


def test_sequences_from_manifest_reads_role_b_temporal_split(tmp_path):
    manifest = tmp_path / "temporal_split_sequences.csv"
    manifest.write_text(
        "sequence_id,split\n"
        "20190601_FireA_hp-n-mobo-c,train\n"
        "20220701_FireB_om-w-mobo-c,val\n"
        "20240801_FireC_rm-s-mobo-c,test\n",
        encoding="utf-8",
    )
    assert sequences_from_manifest(manifest, "val") == {"20220701_FireB_om-w-mobo-c"}
    assert sequences_from_manifest(manifest, "test") == {"20240801_FireC_rm-s-mobo-c"}
    with pytest.raises(ValueError, match="must contain"):
        bad = tmp_path / "bad.csv"
        bad.write_text("foo,bar\n1,2\n", encoding="utf-8")
        sequences_from_manifest(bad, "test")
