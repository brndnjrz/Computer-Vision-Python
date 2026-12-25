"""Turns flickery per-frame gesture guesses into one clean event per gesture.

MediaPipe re-guesses the gesture on every frame, and the guess can flicker for a frame or two.
A gesture only becomes an event after it has been held steadily for a short time, and it
only fires once until the hand changes to something else.
"""

from __future__ import annotations

DEFAULT_HOLD_S = 0.3
DEFAULT_MIN_SCORE = 0.6


class GestureStabilizer:
    def __init__(
        self,
        hold_s: float = DEFAULT_HOLD_S,
        min_score: float = DEFAULT_MIN_SCORE,
        hold_overrides: dict[str, float] | None = None,
        requires_still: frozenset[str] = frozenset(),
    ) -> None:
        self.hold_s = hold_s
        self.min_score = min_score
        self.hold_overrides = hold_overrides or {}
        self.requires_still = requires_still
        self._candidate: str | None = None
        self._since = 0.0
        self._fired = False

    def reset(self) -> None:
        self._candidate = None
        self._fired = False

    def update(self, gesture: str | None, score: float, now: float, still: bool = True) -> str | None:
        """Feed one frame's guess. Returns the gesture name on the frame it becomes an event."""
        label = gesture if gesture is not None and score >= self.min_score else None

        if label != self._candidate:
            self._candidate = label
            self._since = now
            self._fired = False
            return None

        if label is None or self._fired:
            return None

        # Gestures like an open palm must be held still, so a wave doesn't also count as one.
        if label in self.requires_still and not still:
            self._since = now
            return None

        if now - self._since >= self.hold_overrides.get(label, self.hold_s):
            self._fired = True
            return label
        return None
