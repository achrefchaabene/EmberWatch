"""M2 frame-level smoke detector: ONNX Runtime (edge default) and YOLO/SAHI fallback.

Retained setting since the FIgLib validation (2022-2023): full frame (no SAHI tiling),
exported to ONNX FP32 for lightweight CPU inference via onnxruntime. PyTorch / Ultralytics
(.pt) and SAHI overlapping tiles (use_tiling=True) remain available for experiments.
All returned boxes follow the data contract: [x1, y1, x2, y2] in original frame pixels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.detection.contract import Detection

SMOKE_NAME = "smoke"


def is_smoke(category_name: str, n_classes: int) -> bool:
    """Keep a prediction if it is smoke.

    A single-class model (trained with single_cls=True) only predicts smoke, but
    Ultralytics renames its only class to "item", so the name cannot be trusted there.
    A multi-class model (e.g. smoke + fire) is filtered by name.
    """
    return n_classes == 1 or category_name.lower() == SMOKE_NAME


def letterbox_image(
    image: np.ndarray,
    imgsz: int = 640,
    fill_value: int = 114,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize an RGB frame with aspect-preserving padding to (1, 3, imgsz, imgsz) float32.

    Returns (tensor_nchw, scale, (pad_left, pad_top)) so predicted boxes can be mapped
    back to original frame pixel coordinates.
    """
    from PIL import Image

    h, w = image.shape[:2]
    scale = min(imgsz / h, imgsz / w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    pad_left = int(round((imgsz - new_w) / 2.0 - 0.1))
    pad_top = int(round((imgsz - new_h) / 2.0 - 0.1))

    resized = np.asarray(Image.fromarray(image).resize((new_w, new_h), Image.BILINEAR), dtype=np.uint8)
    canvas = np.full((imgsz, imgsz, 3), fill_value, dtype=np.uint8)
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1))[None].astype(np.float32) / 255.0
    return tensor, scale, (pad_left, pad_top)


def unscale_boxes(
    boxes_xyxy: np.ndarray,
    scale: float,
    pad: tuple[int, int],
    orig_hw: tuple[int, int],
) -> np.ndarray:
    """Map letterboxed [x1, y1, x2, y2] boxes back into clipped original-frame pixels."""
    if len(boxes_xyxy) == 0:
        return np.empty((0, 4), dtype=np.float32)
    pad_left, pad_top = pad
    orig_h, orig_w = orig_hw
    out = boxes_xyxy.astype(np.float32, copy=True)
    out[:, [0, 2]] = np.clip((out[:, [0, 2]] - pad_left) / scale, 0.0, float(orig_w))
    out[:, [1, 3]] = np.clip((out[:, [1, 3]] - pad_top) / scale, 0.0, float(orig_h))
    return out


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> list[int]:
    """Greedy non-maximum suppression on [x1, y1, x2, y2] boxes; returns kept indices."""
    if len(boxes) == 0:
        return []
    order = np.argsort(scores)[::-1]
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    keep: list[int] = []
    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[idx, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[idx, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[idx, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[idx, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[idx] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]
    return keep


def decode_yolo_onnx(
    raw_output: np.ndarray,
    conf: float,
    iou_threshold: float,
    scale: float,
    pad: tuple[int, int],
    orig_hw: tuple[int, int],
    smoke_class_index: int = 0,
    channels_first: bool = True,
) -> list[Detection]:
    """Decode raw YOLOv8 ONNX output (1, 4+nc, N) into original-frame Detection records."""
    preds = np.asarray(raw_output, dtype=np.float32)
    if preds.ndim == 3:
        preds = preds[0]
    if preds.ndim != 2:
        raise ValueError(f"Expected 2D or 3D YOLO ONNX output, got shape {raw_output.shape}")
    # Ultralytics YOLOv8 ONNX exports (4 + nc, N) -> transpose to (N, 4 + nc).
    if channels_first:
        preds = preds.T
    if preds.shape[1] < 5:
        raise ValueError(f"Unexpected YOLO ONNX channel count: {preds.shape}")

    class_scores = preds[:, 4:]
    if class_scores.shape[1] == 1:
        scores = class_scores[:, 0]
    else:
        best_cls = class_scores.argmax(axis=1)
        scores = np.where(best_cls == smoke_class_index, class_scores[:, smoke_class_index], 0.0)

    mask = scores >= conf
    if not np.any(mask):
        return []

    kept_preds = preds[mask]
    kept_scores = np.clip(scores[mask], 0.0, 1.0)
    cx, cy, bw, bh = kept_preds[:, 0], kept_preds[:, 1], kept_preds[:, 2], kept_preds[:, 3]
    xyxy = np.stack([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0], axis=1)
    xyxy = unscale_boxes(xyxy, scale=scale, pad=pad, orig_hw=orig_hw)

    valid = (xyxy[:, 2] > xyxy[:, 0]) & (xyxy[:, 3] > xyxy[:, 1])
    xyxy, kept_scores = xyxy[valid], kept_scores[valid]
    if len(xyxy) == 0:
        return []

    keep = nms_xyxy(xyxy, kept_scores, iou_threshold=iou_threshold)
    detections = [
        Detection(box=[float(v) for v in xyxy[i]], confidence=float(kept_scores[i]))
        for i in keep
    ]
    return sorted(detections, key=lambda d: d.confidence, reverse=True)


class OnnxSmokeDetector:
    """Lightweight CPU/GPU ONNX Runtime smoke detector (no PyTorch or SAHI required)."""

    def __init__(
        self,
        weights: str | Path,
        conf: float = 0.05,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: str = "cpu",
        smoke_class_index: int = 0,
    ) -> None:
        import onnxruntime as ort

        self.weights = Path(weights)
        self.conf = conf
        self.iou_threshold = iou_threshold
        self.smoke_class_index = smoke_class_index
        self.model_version = f"onnx-smoke@{self.weights.stem}"

        providers = ["CPUExecutionProvider"]
        if str(device).startswith("cuda") or str(device).isdigit():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._session = ort.InferenceSession(str(self.weights), providers=providers)
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        shape = inp.shape
        self.imgsz = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else imgsz

    def predict(self, image: np.ndarray) -> list[Detection]:
        """Detect smoke on one RGB frame (H x W x 3, uint8). Boxes are in original frame pixels."""
        orig_h, orig_w = image.shape[:2]
        tensor, scale, pad = letterbox_image(image, imgsz=self.imgsz)
        outputs = self._session.run(None, {self._input_name: tensor})
        return decode_yolo_onnx(
            outputs[0],
            conf=self.conf,
            iou_threshold=self.iou_threshold,
            scale=scale,
            pad=pad,
            orig_hw=(orig_h, orig_w),
            smoke_class_index=self.smoke_class_index,
        )


class SmokeDetector:
    """Load ONNX (.onnx) or YOLO (.pt) weights once, then detect smoke on frames."""

    def __init__(
        self,
        weights: str | Path,
        conf: float = 0.05,
        slice_size: int = 640,
        overlap: float = 0.2,
        use_tiling: bool = False,
        device: str = "cpu",
        global_pass: bool = True,
        iou_threshold: float = 0.45,
    ) -> None:
        self.weights = Path(weights)
        self.conf = conf
        self.slice_size = slice_size
        self.overlap = overlap
        self.use_tiling = use_tiling
        self.global_pass = global_pass  # extra full-frame pass on top of the tiles (large plumes)
        self.iou_threshold = iou_threshold
        self._onnx: OnnxSmokeDetector | None = None
        self._model = None

        if self.weights.suffix.lower() == ".onnx":
            self._onnx = OnnxSmokeDetector(
                self.weights,
                conf=conf,
                iou_threshold=iou_threshold,
                imgsz=slice_size,
                device=device,
            )
            self.model_version = self._onnx.model_version
            self.n_classes = 1
            return

        # Imported here so modules that only need the contract or ONNX do not load torch.
        from sahi import AutoDetectionModel

        self.model_version = f"yolo-smoke@{self.weights.stem}"
        self._model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model_path=str(self.weights),
            confidence_threshold=conf,
            device=device,
        )
        # {class id: name} read from the weights; 1 entry for our smoke-only model
        self.n_classes = len(getattr(self._model, "category_mapping", None) or {}) or 1

    def _predict_onnx_tiled(self, image: np.ndarray) -> list[Detection]:
        """Run OnnxSmokeDetector on overlapping tiles + optional global pass and merge via NMS."""
        assert self._onnx is not None
        h, w = image.shape[:2]
        step = max(1, int(self.slice_size * (1.0 - self.overlap)))
        xs = list(range(0, max(1, w - self.slice_size + 1), step))
        ys = list(range(0, max(1, h - self.slice_size + 1), step))
        if xs[-1] + self.slice_size < w:
            xs.append(max(0, w - self.slice_size))
        if ys[-1] + self.slice_size < h:
            ys.append(max(0, h - self.slice_size))

        raw_boxes: list[list[float]] = []
        raw_scores: list[float] = []
        if self.global_pass:
            for d in self._onnx.predict(image):
                raw_boxes.append(d.box)
                raw_scores.append(d.confidence)
        for y0 in ys:
            for x0 in xs:
                tile = image[y0 : min(h, y0 + self.slice_size), x0 : min(w, x0 + self.slice_size)]
                for d in self._onnx.predict(tile):
                    raw_boxes.append([d.box[0] + x0, d.box[1] + y0, d.box[2] + x0, d.box[3] + y0])
                    raw_scores.append(d.confidence)
        if not raw_boxes:
            return []
        boxes_arr = np.asarray(raw_boxes, dtype=np.float32)
        scores_arr = np.asarray(raw_scores, dtype=np.float32)
        keep = nms_xyxy(boxes_arr, scores_arr, iou_threshold=self.iou_threshold)
        dets = [Detection(box=[float(v) for v in boxes_arr[i]], confidence=float(scores_arr[i])) for i in keep]
        return sorted(dets, key=lambda d: d.confidence, reverse=True)

    def predict(self, image: np.ndarray) -> list[Detection]:
        """Detect smoke on one RGB frame (H x W x 3, uint8). Boxes are in frame pixels."""
        h, w = image.shape[:2]
        if self._onnx is not None:
            if self.use_tiling and max(h, w) > self.slice_size:
                return self._predict_onnx_tiled(image)
            return self._onnx.predict(image)

        from sahi.predict import get_prediction, get_sliced_prediction

        if self.use_tiling and max(h, w) > self.slice_size:
            result = get_sliced_prediction(
                image,
                self._model,
                slice_height=self.slice_size,
                slice_width=self.slice_size,
                overlap_height_ratio=self.overlap,
                overlap_width_ratio=self.overlap,
                perform_standard_pred=self.global_pass,  # also run on the full frame for large plumes
                postprocess_type="NMS",
                postprocess_match_metric="IOS",  # merges a plume split across two tiles
                postprocess_match_threshold=0.5,
                verbose=0,
            )
        else:
            result = get_prediction(image, self._model)  # small frame: no need to tile

        detections = []
        for pred in result.object_prediction_list:
            if not is_smoke(pred.category.name, self.n_classes):
                continue
            x1, y1, x2, y2 = pred.bbox.to_xyxy()
            if x2 <= x1 or y2 <= y1:
                continue  # degenerate box after merging
            detections.append(Detection(box=[x1, y1, x2, y2], confidence=float(pred.score.value)))
        return sorted(detections, key=lambda d: d.confidence, reverse=True)
