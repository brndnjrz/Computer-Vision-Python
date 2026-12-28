"""Objects in view (Phase 6): what is there, what you are holding, and what you are pointing at.

Input is MediaPipe Object Detector output (EfficientDet-Lite0, the 80 everyday COCO labels such as
cup, bottle, cell phone, book, laptop, scissors) on the mirrored camera frame. The detector runs a
few times a second. Its guesses flicker, so they are matched to tracks from run to run: an object
appears once it has been seen twice, and goes after a few misses. Each track keeps an id, so "that
cup" stays the same cup.

Positions are normalized (0..1) on the mirrored frame, so the left of the frame is your left.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import count

from protocol import Box, Handedness, ObjectState
from vision.landmarks import INDEX_MCP, INDEX_TIP, Landmark, palm_center

# Tracking from run to run.
MATCH_IOU = 0.3
SHOW_AFTER_HITS = 2
DROP_AFTER_MISSES = 3
BOX_SMOOTHING = 0.5  # share of the new box taken each run
MAX_OBJECTS = 8

# A hand holds an object when its palm or fingertips are inside the object's box (a little enlarged).
HOLD_MARGIN = 0.25  # fraction of the box size
FINGERTIPS = (4, 8, 12, 16, 20)
MIN_TIPS_INSIDE = 2
# Pointing picks the object closest to the line along your index finger, within this angle.
POINT_MAX_ANGLE_DEG = 22.0
# where(): the left and right thirds of the frame, roughly.
LEFT_EDGE = 0.36
RIGHT_EDGE = 0.64


@dataclass(frozen=True)
class RawObject:
    label: str
    score: float
    box: tuple[float, float, float, float]  # x, y, width, height, normalized


@dataclass(frozen=True)
class RawHandPose:
    """What objects need from a hand: which one, and its 21 landmarks."""

    handedness: Handedness
    landmarks: list[Landmark]
    pointing: bool


@dataclass
class _Track:
    id: int
    label: str
    score: float
    box: tuple[float, float, float, float]
    hits: int = 1
    misses: int = 0


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    w = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    h = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = w * h
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _blend(old: tuple[float, ...], new: tuple[float, ...], share: float) -> tuple[float, float, float, float]:
    x, y, w, h = (o + (n - o) * share for o, n in zip(old, new))
    return x, y, w, h


class ObjectTracker:
    """Call update() with each detector run, and objects() on every frame (hands move faster)."""

    def __init__(self) -> None:
        self._tracks: list[_Track] = []
        self._ids = count(1)

    def update(self, detections: list[RawObject]) -> None:
        unmatched = list(self._tracks)
        for det in sorted(detections, key=lambda d: -d.score):
            best: _Track | None = None
            best_iou = MATCH_IOU
            for track in unmatched:
                overlap = iou(track.box, det.box)
                if track.label == det.label and overlap >= best_iou:
                    best, best_iou = track, overlap
            if best is None:
                self._tracks.append(_Track(next(self._ids), det.label, det.score, det.box))
                continue
            unmatched.remove(best)
            best.box = _blend(best.box, det.box, BOX_SMOOTHING)
            best.score = best.score + (det.score - best.score) * BOX_SMOOTHING
            best.hits += 1
            best.misses = 0
        for track in unmatched:
            track.misses += 1
        # A track goes after a few misses in a row; a one-off guess goes at its first miss.
        self._tracks = [
            t for t in self._tracks if t.misses < DROP_AFTER_MISSES and not (t.hits < SHOW_AFTER_HITS and t.misses)
        ]

    def clear(self) -> None:
        self._tracks.clear()

    def objects(self, hands: list[RawHandPose] | None = None) -> list[ObjectState]:
        """The objects in view now, with which hand holds each and which one you point at."""
        visible = [t for t in self._tracks if t.hits >= SHOW_AFTER_HITS]
        visible = sorted(visible, key=lambda t: -t.score)[:MAX_OBJECTS]
        hands = hands or []
        held: dict[int, Handedness] = {}
        for hand in hands:
            for track in visible:
                if track.id not in held and _holds(hand.landmarks, track.box):
                    held[track.id] = hand.handedness
        pointed = _pointed_at(hands, [t for t in visible if t.id not in held])
        return [
            ObjectState(
                id=t.id,
                label=t.label,
                score=round(t.score, 2),
                box=Box(x=round(t.box[0], 4), y=round(t.box[1], 4), w=round(t.box[2], 4), h=round(t.box[3], 4)),
                held_by=held.get(t.id),
                pointed=t.id == pointed,
            )
            for t in visible
        ]


def _inside(point: tuple[float, float], box: tuple[float, float, float, float], margin: float) -> bool:
    x, y, w, h = box
    mx, my = w * margin, h * margin
    return x - mx <= point[0] <= x + w + mx and y - my <= point[1] <= y + h + my


def _holds(landmarks: list[Landmark], box: tuple[float, float, float, float]) -> bool:
    if len(landmarks) < 21:
        return False
    if _inside(palm_center(landmarks), box, HOLD_MARGIN):
        return True
    tips = sum(_inside((landmarks[i][0], landmarks[i][1]), box, HOLD_MARGIN) for i in FINGERTIPS)
    return tips >= MIN_TIPS_INSIDE


def _pointed_at(hands: list[RawHandPose], tracks: list[_Track]) -> int | None:
    """The object nearest the line your index finger points along (in the picture), if any."""
    best: tuple[float, int] | None = None
    for hand in hands:
        if not hand.pointing or len(hand.landmarks) < 21:
            continue
        knuckle, tip = hand.landmarks[INDEX_MCP], hand.landmarks[INDEX_TIP]
        dx, dy = tip[0] - knuckle[0], tip[1] - knuckle[1]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue
        dx, dy = dx / length, dy / length
        for track in tracks:
            cx, cy = track.box[0] + track.box[2] / 2, track.box[1] + track.box[3] / 2
            vx, vy = cx - tip[0], cy - tip[1]
            along = vx * dx + vy * dy
            if along <= 0:
                continue  # behind the finger
            angle = math.degrees(math.atan2(abs(vx * dy - vy * dx), along))
            if angle <= POINT_MAX_ANGLE_DEG and (best is None or angle < best[0]):
                best = (angle, track.id)
    return best[1] if best else None


def where(box: Box) -> str:
    """Rough position from the user's side (the mirrored frame): their left, their right, or the middle."""
    cx = box.x + box.w / 2
    if cx < LEFT_EDGE:
        return "on their left"
    if cx > RIGHT_EDGE:
        return "on their right"
    return "in front of them"
