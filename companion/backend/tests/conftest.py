"""Shared test helpers: synthetic hand landmarks, so tests never need a camera."""

from __future__ import annotations

import pytest

from vision.landmarks import Landmark

# x offset of each finger's knuckle from the palm center, index..pinky
FINGER_X = (-0.06, -0.02, 0.02, 0.06)


def make_hand(up: tuple[bool, bool, bool, bool], thumb_up: bool, cx: float = 0.5, cy: float = 0.6) -> list[Landmark]:
    """Build 21 landmarks for an upright hand. `up` says which of index..pinky are raised."""
    points: list[Landmark] = [(0.0, 0.0, 0.0)] * 21
    wrist_y = cy + 0.15
    points[0] = (cx, wrist_y, 0.0)

    # Thumb: CMC, MCP, IP, tip. Extended points out to the left, folded crosses toward the pinky.
    points[1] = (cx - 0.05, cy + 0.12, 0.0)
    points[2] = (cx - 0.08, cy + 0.08, 0.0)
    points[3] = (cx - 0.10, cy + 0.04, 0.0)
    points[4] = (cx - 0.13, cy + 0.00, 0.0) if thumb_up else (cx + 0.02, cy + 0.04, 0.0)

    for finger, raised in enumerate(up):
        base = 5 + finger * 4
        fx = cx + FINGER_X[finger]
        points[base] = (fx, cy, 0.0)  # MCP knuckle
        points[base + 1] = (fx, cy - 0.05, 0.0)  # PIP
        if raised:
            points[base + 2] = (fx, cy - 0.09, 0.0)
            points[base + 3] = (fx, cy - 0.12, 0.0)
        else:
            # Curled: the tip folds back down toward the palm, closer to the wrist than the PIP.
            points[base + 2] = (fx, cy - 0.03, 0.0)
            points[base + 3] = (fx, cy + 0.01, 0.0)
    return points


@pytest.fixture
def open_hand() -> list[Landmark]:
    return make_hand((True, True, True, True), thumb_up=True)


@pytest.fixture
def fist() -> list[Landmark]:
    return make_hand((False, False, False, False), thumb_up=False)


@pytest.fixture(autouse=True)
def no_memory_on_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never touch her real notebook. Memory tests pass their own store to create_app."""
    import main

    monkeypatch.setattr(main, "sqlite_memory", lambda settings: None)
    monkeypatch.setattr(main, "local_profile", lambda settings: None)
