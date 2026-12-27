from __future__ import annotations

from tests.perception_helpers import ASPECT, make_pose
from vision.body import BodyTracker

FPS = 30


def run(tracker: BodyTracker, frames, start: float = 0.0, head_pitch: float = 0.0):
    names, state, t = [], None, start
    for pose in frames:
        state, cues = tracker.update(pose, t, ASPECT, head_pitch=head_pitch)
        names.extend(name for name, _ in cues)
        t += 1 / FPS
    return state, names, t


def calibrated() -> tuple[BodyTracker, float]:
    tracker = BodyTracker()
    _, names, t = run(tracker, [make_pose()] * int(2.3 * FPS))
    assert tracker.neck_ratio is not None
    assert names == []
    return tracker, t


def test_hidden_shoulders_mean_no_body() -> None:
    state, names, _ = run(BodyTracker(), [make_pose(visibility=0.2)] * FPS)
    assert not state.visible
    assert names == []


def test_shrug_fires_once() -> None:
    tracker, t = calibrated()
    # Shoulders rise 0.1 toward the nose: the gap shrinks from 0.3 to 0.2 of the frame height.
    state, names, t = run(tracker, [make_pose(shoulder_y=0.65)] * FPS, t)
    assert names == ["shrug"]
    assert state.shrugging
    state, names, t = run(tracker, [make_pose()] * FPS, t)
    assert not state.shrugging
    _, names, _ = run(tracker, [make_pose(shoulder_y=0.65)] * FPS, t)
    assert names == ["shrug"]


def test_looking_down_is_not_a_shrug() -> None:
    tracker, t = calibrated()
    # The nose drops toward the shoulders, which looks like a shrug, but the head is pitched down.
    _, names, _ = run(tracker, [make_pose(nose_y=0.55)] * FPS, t, head_pitch=-20)
    assert names == []


def test_crossed_arms() -> None:
    tracker, t = calibrated()
    # Wrist 15 belongs with the screen-left shoulder; crossed, it sits right of the middle.
    crossed = make_pose(wrists=(0.58, 0.42))
    state, names, t = run(tracker, [crossed] * int(0.5 * FPS), t)
    assert names == []
    state, names, t = run(tracker, [crossed] * FPS, t)
    assert names == ["arms_crossed"]
    assert state.arms_crossed
    state, names, _ = run(tracker, [make_pose(wrists=(0.35, 0.65))] * FPS, t)
    assert not state.arms_crossed
    assert names == []


def test_hands_down_at_the_sides_are_not_crossed() -> None:
    tracker, t = calibrated()
    state, names, _ = run(tracker, [make_pose(wrists=(0.3, 0.7))] * (2 * FPS), t)
    assert names == []
    assert not state.arms_crossed
