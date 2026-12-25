"""Detects a side-to-side wave from the palm's horizontal position over time.

MediaPipe has no built-in "wave" gesture, so we watch the palm move and count how many
times it changes direction. Small jitters are ignored: a movement only counts once it
travels at least `min_swing` (a fraction of the frame width).
"""

from __future__ import annotations

from collections import deque


class WaveDetector:
    def __init__(
        self,
        window_s: float = 1.5,
        min_swing: float = 0.035,
        min_reversals: int = 3,
        cooldown_s: float = 2.0,
    ) -> None:
        self.window_s = window_s
        self.min_swing = min_swing
        self.min_reversals = min_reversals
        self.cooldown_s = cooldown_s
        self._samples: deque[tuple[float, float]] = deque()
        self._last_fired = float("-inf")

    def reset(self) -> None:
        self._samples.clear()

    def update(self, x: float, now: float, eligible: bool) -> bool:
        """Feed one palm position. Returns True on the frame a wave is recognized.

        `eligible` should be False when the hand is clearly making another gesture
        (a fist moving sideways is not a wave).
        """
        if not eligible:
            self._samples.clear()
            return False

        self._samples.append((now, x))
        self._drop_older_than(now - self.window_s)

        if now - self._last_fired < self.cooldown_s:
            return False
        if self._count_reversals() >= self.min_reversals:
            self._last_fired = now
            self._samples.clear()
            return True
        return False

    def motion_range(self, now: float, window_s: float) -> float:
        """How far the palm moved left-right in the last `window_s` seconds."""
        recent = [x for t, x in self._samples if t >= now - window_s]
        if len(recent) < 2:
            return 0.0
        return max(recent) - min(recent)

    def _drop_older_than(self, cutoff: float) -> None:
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    def _count_reversals(self) -> int:
        if len(self._samples) < 3:
            return 0
        xs = [x for _, x in self._samples]
        reversals = 0
        direction = 0  # +1 moving right, -1 moving left, 0 not decided yet
        extreme = xs[0]
        for x in xs[1:]:
            if direction == 0:
                if abs(x - extreme) >= self.min_swing:
                    direction = 1 if x > extreme else -1
                    extreme = x
            elif direction > 0:
                if x > extreme:
                    extreme = x
                elif extreme - x >= self.min_swing:
                    reversals += 1
                    direction = -1
                    extreme = x
            else:
                if x < extreme:
                    extreme = x
                elif x - extreme >= self.min_swing:
                    reversals += 1
                    direction = 1
                    extreme = x
        return reversals
