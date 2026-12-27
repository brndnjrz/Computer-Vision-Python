from __future__ import annotations

import math

import pytest

from tests.perception_helpers import ASPECT, make_face
from vision.face import CALIBRATION_S, FaceTracker, face_geometry, pitch_degrees

FPS = 30


def run(tracker: FaceTracker, frames, start: float = 0.0, body_visible: bool = False):
    """Feed (face or None) frames at 30 fps. Returns the last state, every cue name and the end time."""
    names = []
    state = None
    t = start
    for face in frames:
        state, cues = tracker.update(face, t, ASPECT, body_visible=body_visible)
        names.extend(name for name, _ in cues)
        t += 1 / FPS
    return state, names, t


def still(seconds: float, **pose):
    return [make_face(**pose)] * int(seconds * FPS)


def calibrated(**pose) -> tuple[FaceTracker, float]:
    tracker = FaceTracker()
    _, names, t = run(tracker, still(CALIBRATION_S + 0.2, **pose))
    assert tracker.calibrated
    assert names == []
    return tracker, t


@pytest.mark.parametrize("yaw, pitch, roll", [(0, 0, 0), (25, 0, 0), (-30, 0, 0), (0, 0, 15), (0, 0, -10), (0, 12, 0), (0, -15, 0)])
def test_geometry_recovers_head_pose(yaw: float, pitch: float, roll: float) -> None:
    g = face_geometry(make_face(yaw=yaw, pitch=pitch, roll=roll).landmarks, ASPECT)
    assert g is not None
    assert g.yaw == pytest.approx(yaw, abs=1.0)
    assert g.roll == pytest.approx(roll, abs=1.0)
    assert pitch_degrees(g.pitch_ratio, 0.5) == pytest.approx(pitch, abs=2.5)


def test_geometry_needs_full_mesh() -> None:
    assert face_geometry([(0.5, 0.5, 0.0)] * 10, ASPECT) is None


def test_turning_keeps_face_size_steady() -> None:
    front = face_geometry(make_face().landmarks, ASPECT)
    turned = face_geometry(make_face(yaw=30).landmarks, ASPECT)
    assert front is not None and turned is not None
    assert turned.size == pytest.approx(front.size, rel=0.02)


def test_calibration_learns_an_off_center_neutral() -> None:
    # Camera off to one side: looking at the screen reads as 15 degrees of yaw. That is "facing".
    tracker, t = calibrated(yaw=15, pitch=-8)
    state, names, _ = run(tracker, still(1.0, yaw=15, pitch=-8), t)
    assert state.facing
    assert abs(state.yaw) < 1 and abs(state.pitch) < 1
    assert names == []


def test_no_cues_before_calibration() -> None:
    tracker = FaceTracker()
    _, names, _ = run(tracker, still(1.0, smile=0.9))
    assert names == []
    assert not tracker.calibrated


def test_smile_fires_once_and_rearms() -> None:
    tracker, t = calibrated()
    _, names, t = run(tracker, still(0.2, smile=0.8), t)
    assert names == []  # not held long enough yet
    _, names, t = run(tracker, still(1.5, smile=0.8), t)
    assert names == ["smile"]
    _, names, t = run(tracker, still(0.5), t)
    _, names, t = run(tracker, still(1.0, smile=0.8), t)
    assert names == ["smile"]


def test_smile_is_measured_against_your_neutral() -> None:
    # Someone whose resting face already scores 0.3 smiling: 0.5 is not a big smile for them.
    tracker, t = calibrated(smile=0.3)
    state, names, _ = run(tracker, still(1.0, smile=0.5), t)
    assert names == []
    assert state.smile == pytest.approx(0.2, abs=0.02)


def test_raised_brows() -> None:
    tracker, t = calibrated()
    _, names, _ = run(tracker, still(1.0, brows=0.7), t)
    assert names == ["brows_raised"]


def test_head_tilt_reports_direction() -> None:
    tracker, t = calibrated()
    _, cues = None, []
    for i in range(FPS):
        _, new = tracker.update(make_face(roll=18), t + i / FPS, ASPECT)
        cues.extend(new)
    assert cues == [("head_tilt", 1.0)]


def test_looking_away_and_back() -> None:
    tracker, t = calibrated()
    state, names, t = run(tracker, still(0.6, yaw=40), t)
    assert not state.facing
    assert names == []  # a glance is not looking away
    _, names, t = run(tracker, still(1.0, yaw=40), t)
    assert names == ["looked_away"]
    _, names, t = run(tracker, still(1.0, yaw=40), t)
    assert names == []
    _, names, _ = run(tracker, still(1.0), t)
    assert names == ["looked_back"]


def test_face_lost_counts_as_looking_away_only_if_body_is_there() -> None:
    tracker, t = calibrated()
    _, names, _ = run(tracker, [None] * (2 * FPS), t, body_visible=False)
    assert names == []

    tracker, t = calibrated()
    _, names, t = run(tracker, [None] * (2 * FPS), t, body_visible=True)
    assert names == ["looked_away"]
    _, names, _ = run(tracker, still(1.0), t)
    assert names == ["looked_back"]


def _oscillate(seconds: float, axis: str, amplitude: float, hz: float, start: float):
    frames = []
    for i in range(int(seconds * FPS)):
        angle = amplitude * math.sin(2 * math.pi * hz * i / FPS)
        frames.append(make_face(**{axis: angle}))
    return frames


def test_nod() -> None:
    tracker, t = calibrated()
    _, names, _ = run(tracker, _oscillate(1.0, "pitch", 8, 2.0, t), t)
    assert names == ["nod"]


def test_head_shake() -> None:
    tracker, t = calibrated()
    _, names, _ = run(tracker, _oscillate(1.0, "yaw", 12, 2.0, t), t)
    assert names == ["shake"]


def test_talking_without_moving_the_head_is_not_a_nod() -> None:
    tracker, t = calibrated()
    frames = []
    for i in range(3 * FPS):
        jaw = 0.5 + 0.5 * math.sin(2 * math.pi * 4 * i / FPS)
        frames.append(make_face(extra={"jawOpen": jaw}))
    _, names, _ = run(tracker, frames, t)
    assert names == []


def test_looking_down_slowly_is_not_a_nod() -> None:
    tracker, t = calibrated()
    frames = [make_face(pitch=-12 * min(1.0, i / FPS)) for i in range(2 * FPS)]
    _, names, _ = run(tracker, frames, t)
    assert "nod" not in names


def test_leaning_in_and_back() -> None:
    tracker, t = calibrated()
    state, names, t = run(tracker, still(1.2, scale=0.0135), t)
    assert names == ["lean_in"]
    assert state.distance == pytest.approx(1.35, abs=0.02)
    _, names, t = run(tracker, still(1.0), t)
    _, names, _ = run(tracker, still(1.2, scale=0.0075), t)
    assert names == ["lean_back"]


def test_mirror_expressions_are_passed_through() -> None:
    tracker, t = calibrated()
    state, _, _ = run(tracker, [make_face(extra={"eyeBlinkLeft": 0.9, "jawOpen": 0.4})], t)
    assert state.expressions["eyeBlinkLeft"] == 0.9
    assert state.expressions["jawOpen"] == 0.4
    assert state.expressions["mouthPucker"] == 0.0


def test_neutral_follows_slowly_while_calm() -> None:
    tracker, t = calibrated(yaw=0)
    # You settle into sitting a little turned. After a minute that is the new normal.
    state, _, _ = run(tracker, still(60, yaw=6), t)
    assert abs(state.yaw) < 1.5


def test_smiling_while_she_learns_does_not_become_your_neutral() -> None:
    tracker = FaceTracker()
    frames = still(1.2, smile=0.9) + still(1.2)
    _, _, t = run(tracker, frames)
    assert tracker.calibrated
    assert tracker.neutral.smile < 0.1
    _, names, _ = run(tracker, still(1.0, smile=0.9), t)
    assert names == ["smile"]
