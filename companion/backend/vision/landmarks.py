"""Plain-Python helpers for MediaPipe's 21 hand landmarks.

Landmark indexes (same numbering as the original HandTracking scripts):
    0 wrist
    1-4   thumb   (CMC, MCP, IP, tip)
    5-8   index   (MCP, PIP, DIP, tip)
    9-12  middle
    13-16 ring
    17-20 pinky
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from protocol import PointingDirection

Landmark = tuple[float, float, float]

WRIST = 0
THUMB_IP, THUMB_TIP = 3, 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
PINKY_MCP = 17
# (PIP joint, tip) for index, middle, ring, pinky
FINGER_JOINTS: tuple[tuple[int, int], ...] = ((6, 8), (10, 12), (14, 16), (18, 20))
PALM_POINTS: tuple[int, ...] = (5, 9, 13, 17)

# A finger counts as "up" when its tip is this much farther from the wrist than its middle joint.
FINGER_EXTENDED_RATIO = 1.15

# Pointing: the index finger (knuckle to tip) must be at least this long, as a fraction of the palm.
POINT_MIN_LENGTH = 0.5
# Pointing at the camera: the finger looks shorter than this on screen, and its tip is at least
# this much nearer the camera than the knuckle.
POINT_FORWARD_MAX_LENGTH = 0.5
POINT_FORWARD_MIN_DEPTH = 0.3


@dataclass(frozen=True)
class RawHand:
    """One hand as reported by MediaPipe, before any smoothing or event logic."""

    handedness: str
    gesture: str | None
    gesture_score: float
    landmarks: list[Landmark]


def _distance(a: Landmark, b: Landmark) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def count_fingers(landmarks: list[Landmark]) -> int:
    """Count raised fingers using distances, so it works whatever way the hand is rotated.

    A straight finger's tip sits much farther from the wrist than its middle joint.
    A curled finger's tip folds back toward the wrist. The thumb is compared against the
    pinky knuckle instead, because a folded thumb crosses the palm toward it.
    """
    if len(landmarks) < 21:
        return 0

    count = sum(fingers_extended(landmarks))
    pinky_base = landmarks[PINKY_MCP]
    if _distance(landmarks[THUMB_TIP], pinky_base) > _distance(landmarks[THUMB_IP], pinky_base):
        count += 1
    return count


def fingers_extended(landmarks: list[Landmark]) -> tuple[bool, bool, bool, bool]:
    """Which of index, middle, ring and pinky are straight (see count_fingers)."""
    if len(landmarks) < 21:
        return (False, False, False, False)
    wrist = landmarks[WRIST]
    index, middle, ring, pinky = (
        _distance(landmarks[tip], wrist) > _distance(landmarks[pip], wrist) * FINGER_EXTENDED_RATIO
        for pip, tip in FINGER_JOINTS
    )
    return index, middle, ring, pinky


def pointing_direction(landmarks: list[Landmark]) -> PointingDirection | None:
    """Which way the index finger points, when it is the only finger out.

    Up, down, left and right are screen directions in the mirrored preview. "forward" is
    pointing at the camera: the finger looks short on screen but its tip is much nearer the
    camera than its knuckle (MediaPipe's z gets smaller toward the camera).
    """
    if len(landmarks) < 21:
        return None
    index, middle, ring, pinky = fingers_extended(landmarks)
    if middle or ring or pinky:
        return None

    knuckle, tip = landmarks[INDEX_MCP], landmarks[INDEX_TIP]
    dx, dy = tip[0] - knuckle[0], tip[1] - knuckle[1]
    length = math.hypot(dx, dy)
    palm = _distance(landmarks[WRIST], landmarks[MIDDLE_MCP])
    if palm < 1e-6:
        return None

    if length < POINT_FORWARD_MAX_LENGTH * palm and tip[2] - knuckle[2] < -POINT_FORWARD_MIN_DEPTH * palm:
        return "forward"
    if not index or length < POINT_MIN_LENGTH * palm:
        return None
    if abs(dx) > abs(dy):
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"


def palm_center(landmarks: list[Landmark]) -> tuple[float, float]:
    """Average of the four knuckles. Steadier than the wrist and moves with the whole hand."""
    if len(landmarks) < 21:
        return 0.5, 0.5
    xs = [landmarks[i][0] for i in PALM_POINTS]
    ys = [landmarks[i][1] for i in PALM_POINTS]
    return sum(xs) / len(xs), sum(ys) / len(ys)
