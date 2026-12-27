"""Objects in view: steady tracks from flickery detections, held and pointed objects, and wording."""

from __future__ import annotations

from protocol import Box, ObjectState
from scene import describe, object_phrase
from tests.conftest import make_hand
from vision.objects import ObjectTracker, RawHandPose, RawObject, iou, where

CUP = (0.40, 0.40, 0.20, 0.20)


def cup(box: tuple[float, float, float, float] = CUP, score: float = 0.8) -> RawObject:
    return RawObject(label="cup", score=score, box=box)


def test_iou() -> None:
    assert abs(iou(CUP, CUP) - 1.0) < 1e-9
    assert iou(CUP, (0.0, 0.0, 0.1, 0.1)) == 0.0
    assert 0.3 < iou(CUP, (0.45, 0.40, 0.20, 0.20)) < 0.7


def test_an_object_shows_after_two_sightings_and_keeps_its_id() -> None:
    tracker = ObjectTracker()
    tracker.update([cup()])
    assert tracker.objects() == []
    tracker.update([cup((0.42, 0.40, 0.20, 0.20))])
    [first] = tracker.objects()
    tracker.update([cup((0.44, 0.41, 0.20, 0.20))])
    [again] = tracker.objects()
    assert first.id == again.id
    assert first.label == "cup"
    assert again.box.x > first.box.x  # the box follows, smoothed


def test_a_one_off_guess_never_shows() -> None:
    tracker = ObjectTracker()
    tracker.update([RawObject("scissors", 0.5, (0.1, 0.1, 0.1, 0.1))])
    tracker.update([])
    tracker.update([])
    assert tracker.objects() == []


def test_an_object_survives_short_dropouts_then_goes() -> None:
    tracker = ObjectTracker()
    tracker.update([cup()])
    tracker.update([cup()])
    tracker.update([])
    tracker.update([])
    assert len(tracker.objects()) == 1
    tracker.update([])
    assert tracker.objects() == []


def test_different_labels_are_different_objects() -> None:
    tracker = ObjectTracker()
    for _ in range(2):
        tracker.update([cup(), RawObject("bottle", 0.7, CUP)])
    assert sorted(o.label for o in tracker.objects()) == ["bottle", "cup"]


def test_clear_forgets_everything() -> None:
    tracker = ObjectTracker()
    tracker.update([cup()])
    tracker.update([cup()])
    tracker.clear()
    assert tracker.objects() == []


def seen(*objects: RawObject) -> ObjectTracker:
    tracker = ObjectTracker()
    tracker.update(list(objects))
    tracker.update(list(objects))
    return tracker


def test_a_hand_over_the_object_holds_it() -> None:
    hand = RawHandPose("Right", make_hand((False, False, False, False), False, cx=0.5, cy=0.5), pointing=False)
    [obj] = seen(cup()).objects([hand])
    assert obj.held_by == "Right"
    assert not obj.pointed


def test_a_hand_elsewhere_holds_nothing() -> None:
    hand = RawHandPose("Left", make_hand((False, False, False, False), False, cx=0.1, cy=0.8), pointing=False)
    [obj] = seen(cup()).objects([hand])
    assert obj.held_by is None


def pointing_up(cx: float, cy: float) -> RawHandPose:
    return RawHandPose("Right", make_hand((True, False, False, False), False, cx=cx, cy=cy), pointing=True)


def test_pointing_picks_the_object_along_the_finger() -> None:
    # The index finger is at cx - 0.06 and points up the picture.
    left = RawObject("book", 0.8, (0.10, 0.05, 0.12, 0.15))
    right = RawObject("cell phone", 0.8, (0.70, 0.05, 0.12, 0.15))
    objects = {o.label: o for o in seen(left, right).objects([pointing_up(cx=0.22, cy=0.7)])}
    assert objects["book"].pointed
    assert not objects["cell phone"].pointed


def test_nothing_is_pointed_at_behind_the_finger_or_without_pointing() -> None:
    below = RawObject("book", 0.8, (0.10, 0.85, 0.12, 0.12))
    [obj] = seen(below).objects([pointing_up(cx=0.22, cy=0.5)])
    assert not obj.pointed
    above = RawObject("book", 0.8, (0.10, 0.05, 0.12, 0.15))
    relaxed = RawHandPose("Right", make_hand((True, False, False, False), False, cx=0.22, cy=0.7), pointing=False)
    [obj] = seen(above).objects([relaxed])
    assert not obj.pointed


def test_where_uses_their_left_and_right() -> None:
    assert where(Box(x=0.0, y=0.2, w=0.2, h=0.2)) == "on their left"
    assert where(Box(x=0.8, y=0.2, w=0.2, h=0.2)) == "on their right"
    assert where(Box(x=0.4, y=0.2, w=0.2, h=0.2)) == "in front of them"


def state(label: str, x: float, **kwargs: object) -> ObjectState:
    return ObjectState(id=1, label=label, score=0.8, box=Box(x=x, y=0.3, w=0.2, h=0.2), **kwargs)


def test_object_phrases() -> None:
    assert object_phrase(state("cup", 0.4, held_by="Left")) == "a cup in their left hand"
    assert object_phrase(state("apple", 0.0, pointed=True)) == "an apple they are pointing at (on their left)"
    assert object_phrase(state("laptop", 0.4)) == "a laptop (in front of them)"


def test_describe_mentions_held_objects_first() -> None:
    from scene import Scene

    scene = Scene(
        camera=True,
        objects=[state("laptop", 0.4), state("cup", 0.7, held_by="Right")],
    )
    text = describe(scene)
    assert text is not None
    assert "a cup in their right hand, a laptop (in front of them)" in text.replace(" and ", ", ")


def test_describe_skips_objects_when_nobody_is_there() -> None:
    from scene import Scene

    scene = Scene(camera=True, present=False, away_for_s=30, objects=[state("laptop", 0.4)])
    text = describe(scene) or ""
    assert "laptop" not in text
