from __future__ import annotations

import math

from tests.conftest import make_hand
from vision.landmarks import count_fingers, palm_center, pointing_direction


def test_open_hand_counts_five(open_hand) -> None:
    assert count_fingers(open_hand) == 5


def test_fist_counts_zero(fist) -> None:
    assert count_fingers(fist) == 0


def test_peace_sign_counts_two() -> None:
    assert count_fingers(make_hand((True, True, False, False), thumb_up=False)) == 2


def test_count_works_when_hand_is_upside_down(open_hand) -> None:
    flipped = [(x, 1.0 - y, z) for x, y, z in open_hand]
    assert count_fingers(flipped) == 5


def test_incomplete_landmarks_count_zero() -> None:
    assert count_fingers([(0.5, 0.5, 0.0)] * 5) == 0


def test_palm_center_is_average_of_knuckles(open_hand) -> None:
    x, y = palm_center(open_hand)
    assert abs(x - 0.5) < 1e-9
    assert abs(y - 0.6) < 1e-9


def _pointing_hand(angle: float):
    """Only the index finger out. angle 0 points up; the whole hand turns clockwise on screen."""
    hand = make_hand((True, False, False, False), thumb_up=False)
    wx, wy, _ = hand[0]
    a = math.radians(angle)
    turned = []
    for x, y, z in hand:
        dx, dy = x - wx, y - wy
        turned.append((wx + dx * math.cos(a) - dy * math.sin(a), wy + dx * math.sin(a) + dy * math.cos(a), z))
    return turned


def test_pointing_directions() -> None:
    assert pointing_direction(_pointing_hand(0)) == "up"
    assert pointing_direction(_pointing_hand(90)) == "right"
    assert pointing_direction(_pointing_hand(-80)) == "left"
    assert pointing_direction(_pointing_hand(180)) == "down"


def test_pointing_at_the_camera() -> None:
    hand = make_hand((False, False, False, False), thumb_up=False)
    kx, ky, _ = hand[5]
    hand[8] = (kx + 0.01, ky - 0.03, -0.12)  # short on screen, tip much nearer the camera
    assert pointing_direction(hand) == "forward"


def test_no_pointing_with_other_fingers_out() -> None:
    assert pointing_direction(make_hand((True, True, True, True), thumb_up=True)) is None
    assert pointing_direction(make_hand((False, False, False, False), thumb_up=False)) is None
