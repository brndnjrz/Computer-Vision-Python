from __future__ import annotations

from protocol import (
    BodyState,
    CueEvent,
    FaceState,
    GestureEvent,
    HandState,
    PerceptionStatus,
    Point2D,
    VisionStatus,
    VisionUpdate,
)
from scene import SceneState, describe

READY = PerceptionStatus(face="ready", body="ready")


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def face(**overrides) -> FaceState:
    values = dict(detected=True, facing=True, calibrated=True)
    values.update(overrides)
    return FaceState(**values)


def frame(present: bool = True, **overrides) -> VisionUpdate:
    values = dict(
        status=VisionStatus(state="running"),
        present=present,
        face=face() if present else FaceState(detected=False),
        body=BodyState(visible=present),
        perception=READY,
    )
    values.update(overrides)
    return VisionUpdate(**values)


def test_no_camera_means_no_description() -> None:
    scene = SceneState(Clock())
    assert scene.snapshot().camera is False
    assert describe(scene.snapshot()) is None
    scene.observe(VisionUpdate(status=VisionStatus(state="camera_unavailable")))
    assert describe(scene.snapshot()) is None


def test_someone_sitting_there_smiling() -> None:
    clock = Clock()
    scene = SceneState(clock)
    scene.observe(frame())
    clock.now += 185
    scene.observe(frame(face=face(smile=0.6, distance=1.3)))
    snap = scene.snapshot()
    assert snap.present and snap.facing
    assert snap.present_for_s == 185
    assert describe(snap) == (
        "The user is in front of you (for about 3 minutes). They are looking at you, smiling and leaning in close."
    )


def test_nobody_there() -> None:
    clock = Clock()
    scene = SceneState(clock)
    scene.observe(frame())
    scene.observe(frame(present=False))
    clock.now += 45
    snap = scene.snapshot()
    assert snap.present is False and snap.away_for_s == 45
    assert describe(snap) == "Nobody is in front of the camera right now (for about 40 seconds)."


def test_looking_away_for_a_while() -> None:
    clock = Clock()
    scene = SceneState(clock)
    scene.observe(frame())
    scene.observe(frame(face=face(facing=False)))
    clock.now += 30
    scene.observe(frame(face=FaceState(detected=False)))
    snap = scene.snapshot()
    assert snap.facing is False and snap.looking_away_for_s == 30
    assert "looking away (for about 30 seconds)" in describe(snap)


def test_recent_events_with_confidence_oldest_first_in_words() -> None:
    clock = Clock()
    scene = SceneState(clock)
    hand = HandState(handedness="Right", gesture="peace", gesture_score=0.93, fingers_up=2, palm=Point2D(x=0.5, y=0.5))
    scene.observe(frame(hands=[hand], events=[GestureEvent(id=1, name="wave", handedness="Right")]))
    clock.now += 20
    scene.observe(frame(cues=[CueEvent(id=1, name="smile", value=0.7), CueEvent(id=2, name="nod")]))
    clock.now += 3
    snap = scene.snapshot()
    assert [(e.name, e.confidence) for e in snap.events] == [("nod", 1.0), ("smile", 0.7), ("wave", 0.93)]
    text = describe(snap)
    assert "Recently they waved at you (20 seconds ago), smiled (a few seconds ago) and nodded" in text
    # Told once: after a message 10 s ago, only what happened since then is new.
    assert "waved" not in describe(snap, events_within_s=10)
    assert "smiled" in describe(snap, events_within_s=10)


def test_hands_and_pointing_are_described() -> None:
    scene = SceneState(Clock())
    hands = [
        HandState(handedness="Left", gesture="thumbs_up", gesture_score=0.9, fingers_up=1, palm=Point2D(x=0.3, y=0.5)),
        HandState(handedness="Right", fingers_up=1, palm=Point2D(x=0.6, y=0.5), pointing="forward"),
    ]
    scene.observe(frame(hands=hands))
    assert "You see their left hand showing a thumbs up and right hand pointing at you." in describe(scene.snapshot())


def test_old_events_are_forgotten() -> None:
    clock = Clock()
    scene = SceneState(clock)
    scene.observe(frame(cues=[CueEvent(id=1, name="shrug")]))
    clock.now += 90
    assert "shrugged" not in describe(scene.snapshot())  # past the last minute
    assert scene.snapshot().events  # but still kept for a while
    clock.now += 60
    assert scene.snapshot().events == []


def test_hands_only_without_face_or_body_tracking() -> None:
    scene = SceneState(Clock())
    scene.observe(VisionUpdate(status=VisionStatus(state="running")))
    snap = scene.snapshot()
    assert snap.present is None
    assert describe(snap) is None  # nothing worth telling the model
    scene.observe(VisionUpdate(status=VisionStatus(state="running"), events=[GestureEvent(id=1, name="peace", handedness="Left")]))
    assert describe(scene.snapshot()) == "Recently they made a peace sign (a few seconds ago)."


def test_activity() -> None:
    scene = SceneState(Clock())
    scene.set_activity("thinking")
    assert scene.snapshot().activity == "thinking"
