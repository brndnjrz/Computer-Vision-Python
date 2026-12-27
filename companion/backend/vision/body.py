"""Reads your upper body: shrugs and crossed arms.

Input is MediaPipe Pose Landmarker output (33 points, each with a visibility score) on the
mirrored camera frame. At a desk the camera usually sees the head, shoulders and maybe the
arms, so only cues that work from that view are read here. Leaning in and back come from face
size instead (see face.py), which is steadier at this distance.

Left and right labels from the model are not trusted on a mirrored frame. Sides are worked out
from where the points are on screen, relative to the middle of the shoulders.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field

from protocol import BodyState, CueName

NOSE = 0
SHOULDERS = (11, 12)
WRISTS = (15, 16)  # same order as SHOULDERS: wrist 15 belongs with shoulder 11
MIN_LANDMARKS = 17
MIN_VISIBILITY = 0.5

# Learning your normal posture.
CALIBRATION_S = 2.0
CALIBRATION_MIN_SAMPLES = 10
DRIFT_TAU_S = 30.0

# Shrug: shoulders rise toward the head, so the gap between nose and shoulders shrinks.
SHRUG_RATIO = 0.8  # gap against normal
SHRUG_REARM_RATIO = 0.9
SHRUG_HOLD_S = 0.15
# Looking down also shrinks that gap. Ignore shrugs while your head is pitched this far.
SHRUG_MAX_HEAD_PITCH = 10.0

# Crossed arms: each wrist past the middle of the body, toward the other shoulder, at chest height.
CROSS_MARGIN = 0.05  # fraction of shoulder width
CROSS_MAX_DROP = 2.0  # wrists no lower than this many shoulder widths below the shoulders
CROSS_HOLD_S = 1.0
UNCROSS_HOLD_S = 0.5

PoseLandmark = tuple[float, float, float, float]  # x, y, z, visibility
Cue = tuple[CueName, float]


@dataclass(frozen=True)
class RawPose:
    landmarks: list[PoseLandmark]


def _visible(landmarks: list[PoseLandmark], *indexes: int) -> bool:
    return all(landmarks[i][3] >= MIN_VISIBILITY for i in indexes)


@dataclass
class _Calibration:
    started_at: float
    samples: list[float] = field(default_factory=list)


def _ease(current: float, target: float, dt: float, tau: float) -> float:
    if dt <= 0:
        return current
    return current + (target - current) * (1 - math.exp(-dt / tau))


class BodyTracker:
    """Stateful per-frame body reader. Call update() for every pose result."""

    def __init__(self) -> None:
        self.neck_ratio: float | None = None  # normal nose-to-shoulder gap / shoulder width
        self._calibration: _Calibration | None = None
        self._last_at: float | None = None
        self._shrug_since: float | None = None
        self._shrugging = False
        self._cross_since: float | None = None
        self._uncross_since: float | None = None
        self._crossed = False

    def start_calibration(self, now: float) -> None:
        self._calibration = _Calibration(started_at=now)

    def update(
        self, raw: RawPose | None, now: float, aspect: float = 0.75, head_pitch: float = 0.0
    ) -> tuple[BodyState, list[Cue]]:
        dt = 0.0 if self._last_at is None else now - self._last_at
        self._last_at = now
        if raw is None or len(raw.landmarks) < MIN_LANDMARKS or not _visible(raw.landmarks, *SHOULDERS):
            self._shrug_since = None
            self._shrugging = False
            self._cross_since = None
            return BodyState(visible=False), []

        lm = raw.landmarks
        a, b = lm[SHOULDERS[0]], lm[SHOULDERS[1]]
        ax, ay, bx, by = a[0], a[1] * aspect, b[0], b[1] * aspect
        width = math.hypot(bx - ax, by - ay)
        if width < 1e-6:
            return BodyState(visible=False), []
        mid_x, mid_y = (ax + bx) / 2, (ay + by) / 2

        cues: list[Cue] = []
        if _visible(lm, NOSE):
            neck = (mid_y - lm[NOSE][1] * aspect) / width
            cues.extend(self._update_shrug(neck, now, dt, head_pitch))
        else:
            self._shrug_since = None
            self._shrugging = False

        crossed_now = False
        if _visible(lm, *WRISTS):
            crossed_now = True
            for shoulder, wrist in zip(SHOULDERS, WRISTS):
                side = 1.0 if lm[shoulder][0] > mid_x else -1.0
                wx, wy = lm[wrist][0], lm[wrist][1] * aspect
                past_middle = (wx - mid_x) * side < -CROSS_MARGIN * width
                chest_height = mid_y < wy < mid_y + CROSS_MAX_DROP * width
                crossed_now = crossed_now and past_middle and chest_height
        cues.extend(self._update_crossed(crossed_now, now))

        return BodyState(visible=True, shrugging=self._shrugging, arms_crossed=self._crossed), cues

    def _update_shrug(self, neck: float, now: float, dt: float, head_pitch: float) -> list[Cue]:
        if self.neck_ratio is None and self._calibration is None:
            self._calibration = _Calibration(started_at=now)
        calibration = self._calibration
        if calibration is not None:
            if abs(head_pitch) < SHRUG_MAX_HEAD_PITCH:
                calibration.samples.append(neck)
            if now - calibration.started_at >= CALIBRATION_S and len(calibration.samples) >= CALIBRATION_MIN_SAMPLES:
                self.neck_ratio = statistics.median(calibration.samples)
                self._calibration = None
        if self.neck_ratio is None or self.neck_ratio <= 0:
            return []

        ratio = neck / self.neck_ratio
        if abs(head_pitch) >= SHRUG_MAX_HEAD_PITCH:
            self._shrug_since = None
            return []
        if ratio >= SHRUG_REARM_RATIO:
            self._shrugging = False
            self._shrug_since = None
            if self._calibration is None:
                self.neck_ratio = _ease(self.neck_ratio, neck, dt, DRIFT_TAU_S)
            return []
        if ratio > SHRUG_RATIO or self._shrugging:
            self._shrug_since = None
            return []
        if self._shrug_since is None:
            self._shrug_since = now
        if now - self._shrug_since >= SHRUG_HOLD_S:
            self._shrugging = True
            return [("shrug", round(ratio, 2))]
        return []

    def _update_crossed(self, crossed_now: bool, now: float) -> list[Cue]:
        if crossed_now:
            self._uncross_since = None
            if self._crossed:
                return []
            if self._cross_since is None:
                self._cross_since = now
            if now - self._cross_since >= CROSS_HOLD_S:
                self._crossed = True
                return [("arms_crossed", 0.0)]
            return []

        self._cross_since = None
        if self._crossed:
            if self._uncross_since is None:
                self._uncross_since = now
            if now - self._uncross_since >= UNCROSS_HOLD_S:
                self._crossed = False
                self._uncross_since = None
        return []
