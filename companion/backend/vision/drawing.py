"""Draws hand landmarks on a frame for the browser's camera preview."""

from __future__ import annotations

import cv2
import numpy as np

from protocol import HandState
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
