"""Retained M2 alert rule: persistence k-of-n + hysteresis, one state per camera.

Chosen on the FIgLib validation split (2022-2023) and measured once on the test split
(2024-2026), see docs/M2_BILAN.md (sections 13.9 and 13.12):

- enter: at least K of the last N frames have a best smoke score >= THR_ON (2 of 3, 0.38);
- stay:  the alert stays active while smoke is still seen;
- exit:  after OFF_MINUTES consecutive minutes with every frame below THR_OFF (10 min, 0.30).

The rule is strictly online: the decision for a frame only uses this frame and the
frames before it. One alert is created per episode (rising edge), not per frame, so an
operator is not flooded by the same plume (CDC: hysteresis requirement).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

THR_ON = 0.38
K = 2
N = 3
THR_OFF = 0.30
OFF_MINUTES = 10.0
MAX_GAP_MINUTES = 5.0
FRAME_MINUTES = 1.0  # FIgLib / HPWREN cadence, used when a frame has no timestamp
RULE_VERSION = "persistence_2of3_hysteresis_10m"


def parse_time(timestamp: str | None) -> datetime | None:
    """UTC ISO-8601 (trailing Z accepted) -> datetime, or None if missing or unreadable."""
    if not timestamp:
        return None
    try:
        return datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return None


@dataclass
class CameraState:
    """Memory of one camera: last N scores, alert flag, time spent below THR_OFF."""

    recent: deque = field(default_factory=lambda: deque(maxlen=N))
    active: bool = False
    quiet_minutes: float = 0.0
    last_time: datetime | None = None


@dataclass
class RuleDecision:
    """What the rule decided for one frame."""

    score: float
    hit: bool  # score >= THR_ON
    active: bool  # alert state after this frame
    new_alert: bool  # rising edge: create an alert now
    ended: bool  # falling edge: the episode just closed
    frame_gap: bool = False
    degraded_reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        """Serialize the per-frame rule decision for API responses."""
        return {
            "score": round(self.score, 4),
            "hit": self.hit,
            "active": self.active,
            "new_alert": self.new_alert,
            "ended": self.ended,
            "frame_gap": self.frame_gap,
            "degraded_reasons": list(self.degraded_reasons),
            "rule": {
                "version": RULE_VERSION,
                "thr_on": THR_ON,
                "k": K,
                "n": N,
                "thr_off": THR_OFF,
                "off_minutes": OFF_MINUTES,
                "max_gap_minutes": MAX_GAP_MINUTES,
            },
        }


class AlertRule:
    """Keeps one CameraState per camera_id and applies the retained rule frame by frame."""

    model_version: str = RULE_VERSION

    def __init__(self, max_gap_minutes: float = MAX_GAP_MINUTES) -> None:
        self.max_gap_minutes = max_gap_minutes
        self.cameras: dict[str, CameraState] = {}

    def reset(self) -> None:
        """Clear all per-camera state."""
        self.cameras.clear()

    def update(self, camera_id: str, score: float, timestamp: str | None = None) -> RuleDecision:
        """Feed the best smoke score of one frame (0 if no box). Frames must arrive in time order."""
        st = self.cameras.setdefault(camera_id, CameraState())
        now = parse_time(timestamp)
        frame_gap = False
        degraded_reasons: list[str] = []

        # Minutes since the previous frame of this camera (1 min if times are unknown).
        if now is not None and st.last_time is not None:
            step = max(0.0, (now - st.last_time).total_seconds() / 60.0)
            if step > self.max_gap_minutes:
                frame_gap = True
                degraded_reasons.append("frame_gap")
                # Expire stale hits so an old detection cannot combine with a single fresh hit.
                st.recent.clear()
        else:
            step = FRAME_MINUTES
        if now is not None:
            st.last_time = now

        hit = score >= THR_ON
        st.recent.append(hit)
        trigger = sum(st.recent) >= K
        new_alert = ended = False

        if not st.active:
            if trigger:
                st.active, st.quiet_minutes, new_alert = True, 0.0, True
        else:
            # Exit only after OFF_MINUTES of frames all below THR_OFF.
            st.quiet_minutes = st.quiet_minutes + step if score < THR_OFF else 0.0
            if st.quiet_minutes >= OFF_MINUTES:
                st.active, st.quiet_minutes, ended = False, 0.0, True
                st.recent.clear()  # a new episode needs K fresh hits
        return RuleDecision(
            score=score,
            hit=hit,
            active=st.active,
            new_alert=new_alert,
            ended=ended,
            frame_gap=frame_gap,
            degraded_reasons=degraded_reasons,
        )
