"""Draws hand landmarks on a frame for the browser's camera preview."""

from __future__ import annotations

import cv2
import numpy as np

from protocol import BodyState, FaceState, HandState, ObjectState
from vision.body import MIN_VISIBILITY, RawPose
from vision.face import RawFace
from vision.landmarks import RawHand

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

LINE_COLOR = (192, 192, 192)  # BGR
DOT_COLOR = (255, 120, 60)
TEXT_COLOR = (255, 255, 255)
FACE_COLOR = (180, 230, 120)
FACE_AWAY_COLOR = (90, 140, 255)
BODY_COLOR = (230, 200, 120)
OBJECT_COLOR = (200, 170, 90)
OBJECT_HELD_COLOR = (120, 220, 255)
OBJECT_FOCUS_COLOR = (80, 200, 255)

# A light outline: jaw, eyes, brows, nose and lips from the 478-point face mesh.
FACE_OUTLINE = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
    377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)
FACE_POINTS = (33, 133, 362, 263, 1, 61, 291, 13, 14, 70, 105, 334, 300)
BODY_CONNECTIONS: tuple[tuple[int, int], ...] = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16))


def draw_hands(frame: np.ndarray, raw_hands: list[RawHand], states: list[HandState], fps: float) -> None:
    """Draw in place: skeleton lines, joint dots, and a label with the gesture and finger count."""
    h, w = frame.shape[:2]
    for raw, state in zip(raw_hands, states):
        points = [(int(x * w), int(y * h)) for x, y, _ in raw.landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, points[a], points[b], LINE_COLOR, 2)
        for p in points:
            cv2.circle(frame, p, 4, DOT_COLOR, cv2.FILLED)

        label = f"{state.handedness}: {state.gesture or '-'} ({state.fingers_up})"
        wx, wy = points[0]
        cv2.putText(frame, label, (wx - 40, wy + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2)

    cv2.putText(frame, f"{fps:.0f} fps", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2)


def draw_face(frame: np.ndarray, raw: RawFace | None, state: FaceState | None) -> None:
    """Face outline, a few key points, and what she reads from it."""
    if raw is None or state is None or len(raw.landmarks) < 468:
        return
    h, w = frame.shape[:2]
    color = FACE_COLOR if state.facing else FACE_AWAY_COLOR
    outline = np.array([(int(raw.landmarks[i][0] * w), int(raw.landmarks[i][1] * h)) for i in FACE_OUTLINE])
    cv2.polylines(frame, [outline], isClosed=True, color=color, thickness=1)
    for i in FACE_POINTS:
        x, y, _ = raw.landmarks[i]
        cv2.circle(frame, (int(x * w), int(y * h)), 2, color, cv2.FILLED)

    if state.calibrated:
        label = f"smile {state.smile:.1f}  brows {state.brows:.1f}  tilt {state.roll:+.0f}"
    else:
        label = "learning your face..."
    top = min(int(raw.landmarks[i][1] * h) for i in FACE_OUTLINE)
    left = min(int(raw.landmarks[i][0] * w) for i in FACE_OUTLINE)
    cv2.putText(frame, label, (left, max(top - 10, 50)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)


def draw_body(frame: np.ndarray, raw: RawPose | None, state: BodyState | None) -> None:
    """Shoulders and arms, when the camera can see them."""
    if raw is None or state is None or not state.visible:
        return
    h, w = frame.shape[:2]
    lm = raw.landmarks
    for a, b in BODY_CONNECTIONS:
        if lm[a][3] >= MIN_VISIBILITY and lm[b][3] >= MIN_VISIBILITY:
            pa = (int(lm[a][0] * w), int(lm[a][1] * h))
            pb = (int(lm[b][0] * w), int(lm[b][1] * h))
            cv2.line(frame, pa, pb, BODY_COLOR, 2)
    flags = [name for name, on in (("shrug", state.shrugging), ("arms crossed", state.arms_crossed)) if on]
    if flags:
        cv2.putText(frame, ", ".join(flags), (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BODY_COLOR, 2)


def draw_objects(frame: np.ndarray, objects: list[ObjectState], focus_id: int | None = None) -> None:
    """Boxes with labels. What you hold or point at is brighter; what she is talking about is thick."""
    h, w = frame.shape[:2]
    for obj in objects:
        x1, y1 = int(obj.box.x * w), int(obj.box.y * h)
        x2, y2 = int((obj.box.x + obj.box.w) * w), int((obj.box.y + obj.box.h) * h)
        focused = obj.id == focus_id
        active = obj.held_by is not None or obj.pointed
        color = OBJECT_FOCUS_COLOR if focused else OBJECT_HELD_COLOR if active else OBJECT_COLOR
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4 if focused else 2)
        label = obj.label
        if obj.held_by is not None:
            label += " (held)"
        elif obj.pointed:
            label += " (pointed)"
        cv2.putText(frame, label, (x1 + 4, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
