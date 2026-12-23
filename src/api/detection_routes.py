"""M2 detection endpoints (owner: Mouhib).

POST /api/v1/detect   -> run the smoke detector on one uploaded frame
GET  /api/v1/alerts   -> latest alerts created by /detect (in memory until M7 adds PostGIS)

The detector is loaded once, lazily, from EMBERWATCH_DETECTOR_WEIGHTS
(default: artifacts/m2_smoke_best.pt). Weights are not versioned in git.
"""

from __future__ import annotations

import hashlib
import io
import os
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from src.api.review_store import get_review_store
from src.detection.alert_rule import AlertRule
from src.detection.contract import Alert, Detection, build_alert

if TYPE_CHECKING:
    from src.detection.detector import SmokeDetector

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = PROJECT_ROOT / "artifacts" / "m2_smoke_best.pt"
MAX_ALERTS = 200  # in-memory history size
DARK_MEAN_LUMA = 60.0  # consistent with src/detection/eda.py (DARK_MEAN)

router = APIRouter(prefix="/api/v1", tags=["detection"])
_alerts: deque[Alert] = deque(maxlen=MAX_ALERTS)
_rule = AlertRule()  # retained rule: 2 of 3 frames >= 0.38 to enter, 10 min < 0.30 to exit
_last_frames: dict[str, deque] = {}  # last frame names per camera (alert evidence)


@lru_cache(maxsize=1)
def get_detector() -> SmokeDetector:
    """Load the detector once per process (overridden in tests)."""
    weights = Path(os.environ.get("EMBERWATCH_DETECTOR_WEIGHTS", DEFAULT_WEIGHTS))
    if not weights.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Detector weights not found at {weights}. Train M2 or set EMBERWATCH_DETECTOR_WEIGHTS.",
        )
    from src.detection.detector import SmokeDetector

    # Retained setting (FIgLib validation 2022-2023): full frame, no SAHI tiling.
    # conf is only a recording floor; the alert threshold (0.38) lives in AlertRule.
    return SmokeDetector(
        weights,
        conf=float(os.environ.get("EMBERWATCH_DETECTOR_CONF", 0.05)),
        use_tiling=os.environ.get("EMBERWATCH_TILING", "0") == "1",
        device=os.environ.get("EMBERWATCH_DEVICE", "cpu"),
    )


def _decode_image(raw: bytes) -> tuple[np.ndarray, list[str]]:
    """Decode uploaded bytes to an RGB array and inspect quality/orientation anomalies."""
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(raw)) as im:
            reasons: list[str] = []
            orientation = im.getexif().get(274, 1)
            if orientation != 1:
                im = ImageOps.exif_transpose(im)
                reasons.append("exif_rotated")
            frame = np.asarray(im.convert("RGB"))
    # Broad on purpose: once Ultralytics is imported it patches Image.open, and an
    # unreadable file can raise ModuleNotFoundError (pi_heif) instead of PIL's
    # UnidentifiedImageError. Any decode failure is a client error, not a 500.
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="File is not a readable image.") from exc

    h, w = frame.shape[:2]
    if h > w:
        reasons.append("unexpected_aspect")
    mean_luma = float((0.299 * frame[..., 0] + 0.587 * frame[..., 1] + 0.114 * frame[..., 2]).mean())
    if mean_luma < DARK_MEAN_LUMA:
        reasons.append("night_or_dark_frame")
    return frame, reasons


@router.post("/detect")
async def detect(
    image: UploadFile = File(..., description="One camera frame (jpg/png)"),
    camera_id: str = Form("CAM-UNKNOWN"),
    timestamp: str | None = Form(None, description="Frame time, UTC ISO-8601"),
    detector: SmokeDetector = Depends(get_detector),
    review_store=Depends(get_review_store),
) -> dict:
    """Detect smoke on one frame and apply the retained alert rule for this camera.

    Frames of one camera must be sent in time order (one per minute for HPWREN).
    An alert is created only on the rising edge of the rule (2 of the last 3 frames
    with a score >= 0.38), once per episode; the episode ends after 10 min below 0.30.
    The alert is always PENDING_CONFIRMATION (human confirmation, principle P1).
    """
    # Reject invalid provided timestamps before mutating temporal state.
    if timestamp is not None:
        try:
            timestamp = Alert._check_utc_iso8601(timestamp)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    raw = await image.read(10 * 1024 * 1024 + 1)
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(413, 'Image limitée à 10 MiB pour la recette locale.')
    frame, frame_reasons = _decode_image(raw)
    h, w = frame.shape[:2]
    detections: list[Detection] = detector.predict(frame)
    score = detections[0].confidence if detections else 0.0  # predict() sorts by confidence
    decision = _rule.update(camera_id, score, timestamp)
    degraded_reasons = list(dict.fromkeys([*frame_reasons, *decision.degraded_reasons]))
    degraded_mode = bool(degraded_reasons)

    names = _last_frames.setdefault(camera_id, deque(maxlen=3))
    if image.filename:
        names.append(image.filename)

    alert = None
    if decision.new_alert:
        try:
            alert = build_alert(
                detections,
                camera_id=camera_id,
                image_w=w,
                image_h=h,
                model_version=detector.model_version,
                temporal_model_version=_rule.model_version,
                frame_name=image.filename,
                timestamp=timestamp,
                degraded_mode=degraded_mode,
                degraded_reasons=degraded_reasons,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if alert:
            alert.evidence_frames = list(names)
            # Archive source evidence separately from later human decisions.
            # PNG review rendering preserves the decoded original pixel frame.
            from PIL import Image
            preview = io.BytesIO()
            Image.fromarray(frame).save(preview, format='PNG')
            box = alert.box
            review_store.add(alert.model_dump(), preview.getvalue(), 'image/png', 'detector_upload',
                dict(image_size=[w, h], coordinate_frame='original_image_pixels',
                     smoke_base_px=[(box[0]+box[2])/2, box[3]-.01*(box[3]-box[1])],
                     smoke_base_method='unverified bottom-box heuristic, not ground contact',
                     original_upload_sha256=hashlib.sha256(raw).hexdigest(),
                     limitations='Base heuristique non validée ; calibration uniquement pour caméra compatible.',
                     field_validated=False))
            _alerts.append(alert)
    return {
        "camera_id": camera_id,
        "image_size": [w, h],
        "model": detector.model_version,
        "degraded_mode": degraded_mode,
        "degraded_reasons": degraded_reasons,
        "detections": [d.model_dump() for d in detections],
        "rule": decision.as_dict(),
        "alert": alert.model_dump() if alert else None,
    }


@router.get("/alerts")
def list_alerts(limit: int = 20) -> list[dict]:
    """Newest alerts first."""
    return [a.model_dump() for a in list(_alerts)[::-1][: max(1, min(limit, MAX_ALERTS))]]
