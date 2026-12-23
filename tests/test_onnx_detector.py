"""Unit tests for ONNX detector preprocessing, unscaling, NMS, decoding, and export helpers."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.detection import detector
from src.detection.detector import (
    SmokeDetector,
    decode_yolo_onnx,
    letterbox_image,
    nms_xyxy,
    unscale_boxes,
)
from src.detection.export_onnx import select_calibration_frames


def test_letterbox_preserves_aspect_and_normalizes():
    # Tower panorama 3072x2048 -> scale = 640 / 3072, new size 640x427, vertical padding
    frame = np.full((2048, 3072, 3), 255, dtype=np.uint8)
    tensor, scale, (pad_left, pad_top) = letterbox_image(frame, imgsz=640)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert np.isclose(scale, 640.0 / 3072.0)
    assert pad_left == 0 and pad_top > 0
    # Top padding border should hold the fill value (114 / 255), center should be 1.0
    assert np.isclose(tensor[0, 0, 0, 0], 114.0 / 255.0, atol=1e-4)
    assert np.isclose(tensor[0, 0, 320, 320], 1.0, atol=1e-4)


def test_unscale_boxes_maps_letterbox_back_to_original_pixels():
    orig_h, orig_w = 2048, 3072
    _, scale, pad = letterbox_image(np.zeros((orig_h, orig_w, 3), dtype=np.uint8), imgsz=640)
    # Place a known original box [300, 400, 900, 1000] into letterbox space, then unscale back
    orig_box = np.array([[300.0, 400.0, 900.0, 1000.0]], dtype=np.float32)
    lb_box = orig_box.copy()
    lb_box[:, [0, 2]] = lb_box[:, [0, 2]] * scale + pad[0]
    lb_box[:, [1, 3]] = lb_box[:, [1, 3]] * scale + pad[1]

    recovered = unscale_boxes(lb_box, scale=scale, pad=pad, orig_hw=(orig_h, orig_w))
    np.testing.assert_allclose(recovered, orig_box, atol=1e-2)

    # Out-of-bounds coordinates clip cleanly to [0, orig_w] x [0, orig_h]
    clamped = unscale_boxes(np.array([[-50.0, -50.0, 900.0, 900.0]], dtype=np.float32), scale, pad, (orig_h, orig_w))
    assert clamped[0, 0] == 0.0 and clamped[0, 1] == 0.0
    assert clamped[0, 2] == float(orig_w) and clamped[0, 3] == float(orig_h)


def test_nms_suppresses_overlapping_and_keeps_distinct_boxes():
    boxes = np.array(
        [
            [10.0, 10.0, 110.0, 110.0],  # highest score
            [15.0, 15.0, 115.0, 115.0],  # high IoU with box 0 -> suppressed
            [300.0, 300.0, 400.0, 400.0],  # disjoint -> kept
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    assert nms_xyxy(boxes, scores, iou_threshold=0.45) == [0, 2]


def test_decode_yolo_onnx_filters_unscales_and_applies_nms():
    orig_hw = (1000, 1000)  # square -> scale = 0.64, pad = (0, 0)
    scale, pad = 0.64, (0, 0)
    # Shape (1, 5, 4): [cx, cy, w, h, conf] in 640x640 letterbox coords
    raw = np.array(
        [
            [
                [320.0, 322.0, 100.0, 500.0],  # cx
                [320.0, 322.0, 100.0, 500.0],  # cy
                [64.0, 64.0, 40.0, 64.0],      # w
                [64.0, 64.0, 40.0, 64.0],      # h
                [0.85, 0.70, 0.02, 0.55],      # conf (box 1 overlaps box 0, box 2 below conf)
            ]
        ],
        dtype=np.float32,
    )
    dets = decode_yolo_onnx(raw, conf=0.10, iou_threshold=0.45, scale=scale, pad=pad, orig_hw=orig_hw)
    assert len(dets) == 2
    assert dets[0].confidence == pytest.approx(0.85, abs=1e-4)
    # [320 +/- 32] / 0.64 = [450.0, 550.0]
    assert dets[0].box == [450.0, 450.0, 550.0, 550.0]
    assert dets[1].confidence == pytest.approx(0.55, abs=1e-4)


def test_smoke_detector_routes_onnx_extension_to_onnx_backend(monkeypatch, tmp_path):
    called = {}

    class _FakeOnnx:
        model_version = "onnx-smoke@m2_fp32"

        def __init__(self, weights, conf, iou_threshold, imgsz, device):
            called["weights"] = weights
            called["device"] = device

        def predict(self, image):
            return []

    monkeypatch.setattr(detector, "OnnxSmokeDetector", _FakeOnnx)
    onnx_file = tmp_path / "m2_fp32.onnx"
    onnx_file.write_bytes(b"fake")
    sd = SmokeDetector(onnx_file, device="cpu")
    assert sd.model_version == "onnx-smoke@m2_fp32"
    assert called["weights"] == onnx_file
    assert sd.predict(np.zeros((640, 640, 3), dtype=np.uint8)) == []


def test_select_calibration_frames_caps_per_sequence_and_is_deterministic(tmp_path):
    for seq in ("seq_a", "seq_b", "seq_c"):
        d = tmp_path / seq
        d.mkdir()
        for i in range(4):
            Image.new("RGB", (16, 16), (100, 100, 100)).save(d / f"frame_{i}.jpg")
    # 3 sequences * max 2 per sequence = 6 max, capped at 5
    first = select_calibration_frames(tmp_path, max_frames=5, max_per_sequence=2, seed=42)
    second = select_calibration_frames(tmp_path, max_frames=5, max_per_sequence=2, seed=42)
    assert len(first) == 5 and first == second
