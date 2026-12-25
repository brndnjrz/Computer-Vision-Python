from __future__ import annotations

import math

from tests.conftest import make_hand
from vision.landmarks import RawHand
from vision.tracker import GestureTracker

FPS = 30


def raw(gesture: str | None, landmarks, handedness: str = "Right", score: float = 0.9) -> RawHand:
    return RawHand(handedness=handedness, gesture=gesture, gesture_score=score, landmarks=landmarks)


def test_held_thumbs_up_produces_one_event(open_hand) -> None:
    tracker = GestureTracker()
    events = []
    for i in range(30):
        states, new = tracker.update([raw("Thumb_Up", open_hand)], i / FPS)
        events.extend(new)
    assert [e.name for e in events] == ["thumbs_up"]
    assert states[0].gesture == "thumbs_up"
    assert states[0].fingers_up == 5
    assert states[0].handedness == "Right"


def test_waving_open_palm_is_a_wave_not_a_high_five() -> None:
    tracker = GestureTracker()
    names = []
    for i in range(int(2 * FPS)):
        t = i / FPS
        offset = 0.08 * math.sin(2 * math.pi * 2 * t)
        hand = make_hand((True, True, True, True), thumb_up=True, cx=0.5 + offset)
        _, new = tracker.update([raw("Open_Palm", hand)], t)
        names.extend(e.name for e in new)
    assert names == ["wave"]


def test_still_open_palm_is_a_high_five(open_hand) -> None:
    tracker = GestureTracker()
    names = []
    for i in range(FPS):
        _, new = tracker.update([raw("Open_Palm", open_hand)], i / FPS)
        names.extend(e.name for e in new)
    assert names == ["open_palm"]


def test_unknown_gesture_label_is_ignored(open_hand) -> None:
    tracker = GestureTracker()
    for i in range(FPS):
        states, events = tracker.update([raw("None", open_hand)], i / FPS)
        assert events == []
    assert states[0].gesture is None


def test_event_ids_increase(open_hand, fist) -> None:
    tracker = GestureTracker()
    events = []
    t = 0.0
    for gesture, hand in [("Thumb_Up", open_hand)] * 15 + [("Closed_Fist", fist)] * 15:
        _, new = tracker.update([raw(gesture, hand)], t)
        events.extend(new)
        t += 1 / FPS
    assert [e.name for e in events] == ["thumbs_up", "fist"]
    assert events[0].id < events[1].id


def test_two_hands_tracked_separately(open_hand, fist) -> None:
    tracker = GestureTracker()
    names = set()
    for i in range(FPS):
        _, new = tracker.update([raw("Thumb_Up", open_hand, "Left"), raw("Closed_Fist", fist, "Right")], i / FPS)
        names.update((e.name, e.handedness) for e in new)
    assert names == {("thumbs_up", "Left"), ("fist", "Right")}


def test_swap_handedness_flips_labels(open_hand) -> None:
    tracker = GestureTracker(swap_handedness=True)
    states, _ = tracker.update([raw("Thumb_Up", open_hand, "Left")], 0.0)
    assert states[0].handedness == "Right"


def test_holding_palm_still_right_after_wave_is_not_a_high_five() -> None:
    tracker = GestureTracker()
    names: list[str] = []
    t = 0.0
    # Wave only until the wave registers, then freeze the hand (what people naturally do).
    while "wave" not in names:
        offset = 0.08 * math.sin(2 * math.pi * 2 * t)
        _, new = tracker.update([raw("Open_Palm", make_hand((True,) * 4, thumb_up=True, cx=0.5 + offset))], t)
        names.extend(e.name for e in new)
        t += 1 / FPS
    wave_at = t
    while t < wave_at + 1.4:
        _, new = tracker.update([raw("Open_Palm", make_hand((True,) * 4, thumb_up=True))], t)
        names.extend(e.name for e in new)
        t += 1 / FPS
    assert names == ["wave"]
