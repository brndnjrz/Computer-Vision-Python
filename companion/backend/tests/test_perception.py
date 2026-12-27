from __future__ import annotations

from tests.perception_helpers import ASPECT, make_face, make_pose
from vision.perception import PerceptionTracker

FPS = 30


def run(tracker: PerceptionTracker, frames, start: float = 0.0, face_on: bool = True, body_on: bool = True):
    """frames: (face or None, pose or None) pairs."""
    names, result, t = [], None, start
    for face, pose in frames:
        result = tracker.update(t, face, pose, face_on, body_on, ASPECT)
        names.extend(c.name for c in result.cues)
        t += 1 / FPS
    return result, names, t


def seconds(s: float, face=None, pose=None):
    return [(face, pose)] * int(s * FPS)


def test_nothing_runs_when_both_are_off() -> None:
    result, names, _ = run(PerceptionTracker(), seconds(1, make_face(), make_pose()), face_on=False, body_on=False)
    assert result.face is None and result.body is None
    assert names == []


def test_arrive_calibrate_smile_and_leave() -> None:
    tracker = PerceptionTracker()
    result, names, t = run(tracker, seconds(0.3, make_face(), make_pose()))
    assert names == [] and not result.present
    result, names, t = run(tracker, seconds(0.5, make_face(), make_pose()), t)
    assert names == ["arrived"] and result.present

    # Calibrating for two seconds after arriving: a smile right away is not reacted to yet.
    _, names, t = run(tracker, seconds(1.0, make_face(smile=0.9), make_pose()), t)
    assert names == []
    _, names, t = run(tracker, seconds(2.5, make_face(), make_pose()), t)
    _, names, t = run(tracker, seconds(1.0, make_face(smile=0.9), make_pose()), t)
    assert names == ["smile"]

    result, names, t = run(tracker, seconds(1.0), t)
    assert names == [] and result.present  # a moment out of view is not leaving
    result, names, _ = run(tracker, seconds(2.0), t)
    assert names == ["left"] and not result.present


def test_body_keeps_you_present_while_you_turn_away() -> None:
    tracker = PerceptionTracker()
    _, _, t = run(tracker, seconds(3.5, make_face(), make_pose()))
    result, names, t = run(tracker, seconds(4.0, None, make_pose()), t)
    assert names == ["looked_away"]
    assert result.present
    assert result.face is not None and not result.face.detected
    _, names, _ = run(tracker, seconds(1.0, make_face(), make_pose()), t)
    assert names == ["looked_back"]


def test_face_only_still_tracks_presence() -> None:
    tracker = PerceptionTracker()
    result, names, _ = run(tracker, seconds(1.0, make_face(), None), body_on=False)
    assert names == ["arrived"]
    assert result.body is None
    assert result.face is not None and result.face.detected


def test_cue_ids_increase() -> None:
    tracker = PerceptionTracker()
    ids = []
    t = 0.0
    for face in [make_face()] * FPS + [None] * (3 * FPS) + [make_face()] * FPS:
        ids.extend(c.id for c in tracker.update(t, face, None, True, False, ASPECT).cues)
        t += 1 / FPS
    assert ids == [1, 2, 3]
