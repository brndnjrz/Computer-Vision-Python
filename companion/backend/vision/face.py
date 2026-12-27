"""Reads your face: where you are looking, smiles, raised eyebrows, head tilts, nods and shakes.

Input is MediaPipe Face Landmarker output (478 points and 52 expression scores) on the mirrored
camera frame. Everything here is plain Python so it can be tested without a camera.

Head angles come from the geometry of points the jaw does not move (eye corners and nose tip),
so talking does not look like nodding. Every person and camera placement is different, so the
first couple of seconds after you sit down are used to learn your neutral face and normal
distance. Cues are measured against that, and the neutral keeps adjusting slowly while you are calm.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass, field

from protocol import CueName, FaceState, Point2D
from vision.landmarks import Landmark
from vision.swings import count_swings

# Face mesh indexes: outer eye corners and the nose tip.
EYE_CORNERS = (33, 263)
NOSE_TIP = 1
MIN_LANDMARKS = 264

# Rough face proportions, in eye widths (outer corner to outer corner): the nose tip sits 0.5 below
# the eye line and 0.39 in front of it. Seen from the side that is a point at distance PITCH_RADIUS
# from the eye line, so its drop below the eye line is PITCH_RADIUS * cos(pitch + PITCH_PHASE).
NOSE_DEPTH_RATIO = 0.78  # nose depth / half eye width
NOSE_DROP_RATIO = 0.5
NOSE_FORWARD_RATIO = 0.39
PITCH_RADIUS = math.hypot(NOSE_DROP_RATIO, NOSE_FORWARD_RATIO)
DEFAULT_PITCH_RATIO = NOSE_DROP_RATIO

# Learning your neutral face.
CALIBRATION_S = 2.0
CALIBRATION_MIN_SAMPLES = 15
CALIBRATION_MAX_YAW = 25.0
CALIBRATION_MAX_ROLL = 15.0
DRIFT_TAU_S = 30.0  # the neutral keeps adjusting this slowly while you are calm
RESTING_QUANTILE = 0.2  # resting smile and brows: the low end of what was seen while learning

# Smoothing (seconds). Short for angles so nods stay sharp, longer for expression scores.
ANGLE_TAU_S = 0.05
EXPRESSION_TAU_S = 0.08

# Looking at her: within these angles of your neutral.
FACING_MAX_YAW = 20.0
FACING_MAX_PITCH = 18.0
LOOK_AWAY_S = 1.0
LOOK_BACK_S = 0.4

# Expression cues: (fire above, re-arm below, held for seconds).
SMILE_CUE = (0.35, 0.2, 0.4)
BROWS_CUE = (0.3, 0.15, 0.3)
TILT_CUE = (12.0, 6.0, 0.5)  # degrees
LEAN_IN_CUE = (1.25, 1.12, 0.8)  # face size against normal
LEAN_BACK_CUE = (1.25, 1.11, 0.8)  # normal against face size (1 / 0.8)

# Nods and shakes: quick back-and-forth head movement.
MOTION_WINDOW_S = 1.2
NOD_MIN_SWING = 4.0  # degrees
NOD_SWINGS = 2  # down and back up
SHAKE_MIN_SWING = 6.0
SHAKE_SWINGS = 3  # one way, the other, and back
DOMINANCE = 1.3  # a nod must move up-down more than side to side, and the reverse for a shake
MOTION_COOLDOWN_S = 1.2

# Expression scores passed through for mirror mode.
MIRROR_EXPRESSIONS = (
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawOpen",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthPucker",
    "browInnerUp",
    "browDownLeft",
    "browDownRight",
)

Cue = tuple[CueName, float]


@dataclass(frozen=True)
class RawFace:
    """One face as reported by MediaPipe, before any smoothing."""

    landmarks: list[Landmark]
    blendshapes: dict[str, float]


@dataclass(frozen=True)
class FaceGeometry:
    """Head pose and size measured from one frame. Angles in degrees, positions normalized."""

    yaw: float  # + turned toward screen-right
    roll: float  # + tilted toward screen-right
    pitch_ratio: float  # nose drop below the eye line; smaller when looking up
    size: float  # eye distance, corrected for turning, as a fraction of frame width
    center: tuple[float, float]  # midpoint between the eyes


def face_geometry(landmarks: list[Landmark], aspect: float) -> FaceGeometry | None:
    """Head pose from eye corners and nose tip. `aspect` is frame height / width."""
    if len(landmarks) < MIN_LANDMARKS:
        return None
    a, b = landmarks[EYE_CORNERS[0]], landmarks[EYE_CORNERS[1]]
    left, right = (a, b) if a[0] <= b[0] else (b, a)  # screen-left eye corner first
    lx, ly = left[0], left[1] * aspect
    rx, ry = right[0], right[1] * aspect
    dx, dy = rx - lx, ry - ly
    eye_dist = math.hypot(dx, dy)
    if eye_dist < 1e-6:
        return None

    mx, my = (lx + rx) / 2, (ly + ry) / 2
    nose = landmarks[NOSE_TIP]
    ox, oy = nose[0] - mx, nose[1] * aspect - my
    ux, uy = dx / eye_dist, dy / eye_dist  # along the eye line
    along = ox * ux + oy * uy
    down = ox * -uy + oy * ux  # perpendicular to the eye line, toward the chin

    yaw = math.atan((along / (eye_dist / 2)) / NOSE_DEPTH_RATIO)
    width = eye_dist / max(math.cos(yaw), 0.3)
    return FaceGeometry(
        yaw=math.degrees(yaw),
        roll=math.degrees(math.atan2(dy, dx)),
        pitch_ratio=down / width,
        size=width,
        center=(mx, my / aspect),
    )


def pitch_degrees(ratio: float, neutral_ratio: float) -> float:
    """Looking up (+) or down (-) against the neutral, in degrees."""

    def angle(r: float) -> float:
        return math.acos(max(-1.0, min(1.0, r / PITCH_RADIUS)))

    return math.degrees(angle(ratio) - angle(neutral_ratio))


def _smile(blendshapes: dict[str, float]) -> float:
    return (blendshapes.get("mouthSmileLeft", 0.0) + blendshapes.get("mouthSmileRight", 0.0)) / 2


def _brows(blendshapes: dict[str, float]) -> float:
    outer = (blendshapes.get("browOuterUpLeft", 0.0) + blendshapes.get("browOuterUpRight", 0.0)) / 2
    return (blendshapes.get("browInnerUp", 0.0) + outer) / 2


class HeldCue:
    """Fires once when a value stays above `on` for `hold_s`, then waits until it drops below `off`."""

    def __init__(self, on: float, off: float, hold_s: float) -> None:
        self.on, self.off, self.hold_s = on, off, hold_s
        self._since: float | None = None
        self._armed = True
        self.active = False

    def update(self, value: float, now: float) -> bool:
        if value < self.off:
            self._armed = True
            self._since = None
            self.active = False
            return False
        if value < self.on:
            self._since = None
            return False
        if self._since is None:
            self._since = now
        if self._armed and now - self._since >= self.hold_s:
            self._armed = False
            self.active = True
            return True
        return False

    def reset(self) -> None:
        self._since = None
        self._armed = True
        self.active = False


@dataclass
class Neutral:
    """Your neutral face and normal distance."""

    yaw: float = 0.0
    roll: float = 0.0
    pitch_ratio: float = DEFAULT_PITCH_RATIO
    smile: float = 0.0
    brows: float = 0.0
    size: float | None = None


@dataclass
class _Smoothed:
    yaw: float
    roll: float
    pitch_ratio: float
    size: float
    cx: float
    cy: float
    smile: float
    brows: float


def _low_end(values: tuple[float, ...]) -> float:
    ordered = sorted(values)
    return ordered[int(len(ordered) * RESTING_QUANTILE)]


def _ease(current: float, target: float, dt: float, tau: float) -> float:
    if dt <= 0:
        return current
    return current + (target - current) * (1 - math.exp(-dt / tau))


@dataclass
class _Calibration:
    started_at: float
    samples: list[tuple[float, float, float, float, float, float]] = field(default_factory=list)


class FaceTracker:
    """Stateful per-frame face reader. Call update() once per camera frame."""

    def __init__(self) -> None:
        self.neutral = Neutral()
        self.calibrated = False
        self._calibration: _Calibration | None = None
        self._smooth: _Smoothed | None = None
        self._last_at: float | None = None
        self._expressions: dict[str, float] = {}

        self._facing = True
        self._away_since: float | None = None
        self._back_since: float | None = None
        self._looked_away = False

        self._motion: deque[tuple[float, float, float]] = deque()
        self._last_motion_cue = float("-inf")

        self._smile = HeldCue(*SMILE_CUE)
        self._brows = HeldCue(*BROWS_CUE)
        self._tilt = HeldCue(*TILT_CUE)
        self._lean_in = HeldCue(*LEAN_IN_CUE)
        self._lean_back = HeldCue(*LEAN_BACK_CUE)

    @property
    def pitch(self) -> float:
        """Your current up/down head angle against neutral (0 when no face)."""
        if self._smooth is None:
            return 0.0
        return pitch_degrees(self._smooth.pitch_ratio, self.neutral.pitch_ratio)

    def start_calibration(self, now: float) -> None:
        """Learn the neutral face again, e.g. when someone sits down. The old one is kept meanwhile."""
        self._calibration = _Calibration(started_at=now)
        self.calibrated = self.calibrated and self.neutral.size is not None
        for cue in (self._smile, self._brows, self._tilt, self._lean_in, self._lean_back):
            cue.reset()
        self._motion.clear()
        self._facing = True
        self._away_since = self._back_since = None
        self._looked_away = False

    def update(
        self, raw: RawFace | None, now: float, aspect: float = 0.75, body_visible: bool = False
    ) -> tuple[FaceState, list[Cue]]:
        """Feed one frame. `body_visible` lets a lost face count as looking away rather than leaving."""
        dt = 0.0 if self._last_at is None else now - self._last_at
        self._last_at = now
        geometry = face_geometry(raw.landmarks, aspect) if raw is not None else None
        if raw is None or geometry is None:
            return self._update_missing(now, body_visible)

        self._smooth_in(geometry, raw.blendshapes, dt)
        s = self._smooth
        assert s is not None
        self._calibrate(now, s, dt)

        n = self.neutral
        yaw = s.yaw - n.yaw
        roll = s.roll - n.roll
        pitch = pitch_degrees(s.pitch_ratio, n.pitch_ratio)
        smile = max(0.0, min(1.0, s.smile - n.smile))
        brows = max(0.0, min(1.0, s.brows - n.brows))
        distance = s.size / n.size if n.size else 1.0
        facing = abs(yaw) < FACING_MAX_YAW and abs(pitch) < FACING_MAX_PITCH

        cues: list[Cue] = []
        if self.calibrated:
            cues.extend(self._update_facing(facing, now))
            cues.extend(self._update_motion(now, yaw, pitch))
            if self._smile.update(smile, now):
                cues.append(("smile", round(smile, 2)))
            if self._brows.update(brows, now):
                cues.append(("brows_raised", round(brows, 2)))
            if self._tilt.update(abs(roll), now):
                cues.append(("head_tilt", 1.0 if roll > 0 else -1.0))
            if self._lean_in.update(distance, now):
                cues.append(("lean_in", round(distance, 2)))
            if self._lean_back.update(1 / distance if distance > 0 else 1.0, now):
                cues.append(("lean_back", round(distance, 2)))

        state = FaceState(
            detected=True,
            facing=facing,
            calibrated=self.calibrated,
            yaw=round(yaw, 1),
            pitch=round(pitch, 1),
            roll=round(roll, 1),
            smile=round(smile, 2),
            brows=round(brows, 2),
            distance=round(distance, 2),
            position=Point2D(x=round(s.cx, 4), y=round(s.cy, 4)),
            expressions=self._expressions,
        )
        return state, cues

    def _update_missing(self, now: float, body_visible: bool) -> tuple[FaceState, list[Cue]]:
        self._smooth = None
        self._motion.clear()
        cues: list[Cue] = []
        if self.calibrated and body_visible:
            # Still sitting there with the face out of view: turned away.
            cues.extend(self._update_facing(False, now))
        else:
            self._back_since = None
        return FaceState(detected=False, calibrated=self.calibrated), cues

    def _smooth_in(self, g: FaceGeometry, blendshapes: dict[str, float], dt: float) -> None:
        smile, brows = _smile(blendshapes), _brows(blendshapes)
        if self._smooth is None:
            self._smooth = _Smoothed(g.yaw, g.roll, g.pitch_ratio, g.size, *g.center, smile, brows)
        else:
            s = self._smooth
            s.yaw = _ease(s.yaw, g.yaw, dt, ANGLE_TAU_S)
            s.roll = _ease(s.roll, g.roll, dt, ANGLE_TAU_S)
            s.pitch_ratio = _ease(s.pitch_ratio, g.pitch_ratio, dt, ANGLE_TAU_S)
            s.size = _ease(s.size, g.size, dt, EXPRESSION_TAU_S)
            s.cx = _ease(s.cx, g.center[0], dt, EXPRESSION_TAU_S)
            s.cy = _ease(s.cy, g.center[1], dt, EXPRESSION_TAU_S)
            s.smile = _ease(s.smile, smile, dt, EXPRESSION_TAU_S)
            s.brows = _ease(s.brows, brows, dt, EXPRESSION_TAU_S)
        self._expressions = {name: round(blendshapes.get(name, 0.0), 2) for name in MIRROR_EXPRESSIONS}

    def _calibrate(self, now: float, s: _Smoothed, dt: float) -> None:
        if self._calibration is None and not self.calibrated:
            self._calibration = _Calibration(started_at=now)

        calibration = self._calibration
        if calibration is not None:
            if abs(s.yaw) < CALIBRATION_MAX_YAW and abs(s.roll) < CALIBRATION_MAX_ROLL:
                calibration.samples.append((s.yaw, s.roll, s.pitch_ratio, s.smile, s.brows, s.size))
            done = now - calibration.started_at >= CALIBRATION_S
            if done and len(calibration.samples) >= CALIBRATION_MIN_SAMPLES:
                columns = list(zip(*calibration.samples))
                yaw, roll, pitch_ratio, _, _, size = (statistics.median(c) for c in columns)
                # Your resting face is the low end: a smile while she is learning is not your neutral.
                smile, brows = (_low_end(c) for c in columns[3:5])
                self.neutral = Neutral(yaw, roll, pitch_ratio, smile, brows, size)
                self.calibrated = True
                self._calibration = None
            return

        # Calm and looking at her: let the neutral follow slowly (posture, lighting, camera moved).
        n = self.neutral
        yaw, roll = s.yaw - n.yaw, s.roll - n.roll
        pitch = pitch_degrees(s.pitch_ratio, n.pitch_ratio)
        calm = (
            abs(yaw) < 8
            and abs(pitch) < 8
            and abs(roll) < 6
            and s.smile - n.smile < 0.15
            and s.brows - n.brows < 0.15
        )
        if calm and dt > 0:
            n.yaw = _ease(n.yaw, s.yaw, dt, DRIFT_TAU_S)
            n.roll = _ease(n.roll, s.roll, dt, DRIFT_TAU_S)
            n.pitch_ratio = _ease(n.pitch_ratio, s.pitch_ratio, dt, DRIFT_TAU_S)
            n.smile = _ease(n.smile, s.smile, dt, DRIFT_TAU_S)
            n.brows = _ease(n.brows, s.brows, dt, DRIFT_TAU_S)
            if n.size is not None and 0.9 < s.size / n.size < 1.1:
                n.size = _ease(n.size, s.size, dt, DRIFT_TAU_S)

    def _update_facing(self, facing: bool, now: float) -> list[Cue]:
        if facing:
            self._away_since = None
            if not self._looked_away:
                return []
            if self._back_since is None:
                self._back_since = now
            if now - self._back_since >= LOOK_BACK_S:
                self._looked_away = False
                self._back_since = None
                return [("looked_back", 0.0)]
            return []

        self._back_since = None
        if self._looked_away:
            return []
        if self._away_since is None:
            self._away_since = now
        if now - self._away_since >= LOOK_AWAY_S:
            self._looked_away = True
            return [("looked_away", 0.0)]
        return []

    def _update_motion(self, now: float, yaw: float, pitch: float) -> list[Cue]:
        self._motion.append((now, yaw, pitch))
        while self._motion and self._motion[0][0] < now - MOTION_WINDOW_S:
            self._motion.popleft()
        if now - self._last_motion_cue < MOTION_COOLDOWN_S or len(self._motion) < 4:
            return []

        yaws = [y for _, y, _ in self._motion]
        pitches = [p for _, _, p in self._motion]
        yaw_range = max(yaws) - min(yaws)
        pitch_range = max(pitches) - min(pitches)

        name: CueName | None = None
        if count_swings(pitches, NOD_MIN_SWING) >= NOD_SWINGS and pitch_range > DOMINANCE * yaw_range:
            name = "nod"
        elif count_swings(yaws, SHAKE_MIN_SWING) >= SHAKE_SWINGS and yaw_range > DOMINANCE * pitch_range:
            name = "shake"
        if name is None:
            return []
        self._last_motion_cue = now
        self._motion.clear()
        return [(name, 0.0)]
