"""Combines per-hand gesture smoothing and wave detection into HandStates and GestureEvents."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count

from protocol import GestureEvent, GestureName, HandState, Handedness, Point2D
from vision.landmarks import RawHand, count_fingers, palm_center, pointing_direction
from vision.stabilizer import GestureStabilizer
from vision.wave import WaveDetector

# MediaPipe's built-in gesture labels -> our event names. "None" and unknown labels map to None.
MEDIAPIPE_GESTURES: dict[str, GestureName] = {
    "Thumb_Up": "thumbs_up",
    "Thumb_Down": "thumbs_down",
    "Victory": "peace",
    "Closed_Fist": "fist",
    "Pointing_Up": "point_up",
    "ILoveYou": "love",
    "Open_Palm": "open_palm",
}

# An open palm only counts as a "high five" if held this long without moving much.
OPEN_PALM_HOLD_S = 0.6
STILL_WINDOW_S = 0.6
STILL_MAX_RANGE = 0.04
# Forget a hand's history if it has been out of view this long.
HAND_TIMEOUT_S = 0.5
# Right after a wave people usually hold their hand up for a moment. Don't count that as a high five.
OPEN_PALM_AFTER_WAVE_S = 1.5


def _new_stabilizer() -> GestureStabilizer:
    return GestureStabilizer(
        hold_overrides={"open_palm": OPEN_PALM_HOLD_S},
        requires_still=frozenset({"open_palm"}),
    )


@dataclass
class _HandHistory:
    stabilizer: GestureStabilizer = field(default_factory=_new_stabilizer)
    wave: WaveDetector = field(default_factory=WaveDetector)
    last_seen: float = 0.0
    last_wave_at: float = float("-inf")


class GestureTracker:
    """Stateful per-frame processor. Call update() once per camera frame."""

    def __init__(self, swap_handedness: bool = False) -> None:
        self._swap_handedness = swap_handedness
        self._hands: dict[str, _HandHistory] = {}
        self._event_ids = count(1)

    def update(self, raw_hands: list[RawHand], now: float) -> tuple[list[HandState], list[GestureEvent]]:
        states: list[HandState] = []
        events: list[GestureEvent] = []

        for raw in raw_hands:
            handedness = self._normalize_handedness(raw.handedness)
            history = self._hands.setdefault(handedness, _HandHistory())
            history.last_seen = now

            gesture = MEDIAPIPE_GESTURES.get(raw.gesture or "")
            px, py = palm_center(raw.landmarks)

            # Motion blur during a wave often makes MediaPipe report no gesture, so allow that too.
            wave_eligible = gesture in (None, "open_palm")
            waved = history.wave.update(px, now, eligible=wave_eligible)
            still = history.wave.motion_range(now, STILL_WINDOW_S) < STILL_MAX_RANGE

            if waved:
                events.append(self._event("wave", handedness))
                history.stabilizer.reset()
                history.last_wave_at = now
            else:
                fired = history.stabilizer.update(gesture, raw.gesture_score, now, still=still)
                just_waved = now - history.last_wave_at < OPEN_PALM_AFTER_WAVE_S
                if fired is not None and not (fired == "open_palm" and just_waved):
                    events.append(self._event(fired, handedness))

            states.append(
                HandState(
                    handedness=handedness,
                    gesture=gesture,
                    gesture_score=round(raw.gesture_score, 3),
                    fingers_up=count_fingers(raw.landmarks),
                    palm=Point2D(x=round(px, 4), y=round(py, 4)),
                    pointing=pointing_direction(raw.landmarks),
                )
            )

        self._forget_missing_hands(now)
        return states, events

    def _event(self, name: GestureName, handedness: Handedness) -> GestureEvent:
        return GestureEvent(id=next(self._event_ids), name=name, handedness=handedness)

    def _forget_missing_hands(self, now: float) -> None:
        for key in [k for k, h in self._hands.items() if now - h.last_seen > HAND_TIMEOUT_S]:
            del self._hands[key]

    def _normalize_handedness(self, label: str) -> Handedness:
        is_left = label.lower().startswith("l")
        if self._swap_handedness:
            is_left = not is_left
        return "Left" if is_left else "Right"
