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

Landmark = tuple[float, float, float]

WRIST = 0
THUMB_IP, THUMB_TIP = 3, 4
INDEX_MCP = 5
PINKY_MCP = 17
# (PIP joint, tip) for index, middle, ring, pinky
FINGER_JOINTS: tuple[tuple[int, int], ...] = ((6, 8), (10, 12), (14, 16), (18, 20))
PALM_POINTS: tuple[int, ...] = (5, 9, 13, 17)

# A finger counts as "up" when its tip is this much farther from the wrist than its middle joint.
FINGER_EXTENDED_RATIO = 1.15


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

    wrist = landmarks[WRIST]
    count = 0
    for pip, tip in FINGER_JOINTS:
        if _distance(landmarks[tip], wrist) > _distance(landmarks[pip], wrist) * FINGER_EXTENDED_RATIO:
            count += 1

    pinky_base = landmarks[PINKY_MCP]
    if _distance(landmarks[THUMB_TIP], pinky_base) > _distance(landmarks[THUMB_IP], pinky_base):
        count += 1
    return count


def palm_center(landmarks: list[Landmark]) -> tuple[float, float]:
    """Average of the four knuckles. Steadier than the wrist and moves with the whole hand."""
    if len(landmarks) < 21:
        return 0.5, 0.5
    xs = [landmarks[i][0] for i in PALM_POINTS]
    ys = [landmarks[i][1] for i in PALM_POINTS]
    return sum(xs) / len(xs), sum(ys) / len(ys)
