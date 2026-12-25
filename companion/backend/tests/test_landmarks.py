from __future__ import annotations

from tests.conftest import make_hand
from vision.landmarks import count_fingers, palm_center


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
