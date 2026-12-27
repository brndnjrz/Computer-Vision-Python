"""Counts back-and-forth movements in a series of values: waves, nods and head shakes.

A swing is one movement in one direction that travels at least `min_swing`. Smaller jitters
are ignored. Moving right, then left, then right again is three swings (two direction changes).
"""

from __future__ import annotations

from collections.abc import Sequence


def count_swings(values: Sequence[float], min_swing: float) -> int:
    if len(values) < 2:
        return 0
    swings = 0
    direction = 0  # +1 rising, -1 falling, 0 not decided yet
    extreme = values[0]
    for v in values[1:]:
        if direction == 0:
            if abs(v - extreme) >= min_swing:
                direction = 1 if v > extreme else -1
                extreme = v
                swings = 1
        elif direction > 0:
            if v > extreme:
                extreme = v
            elif extreme - v >= min_swing:
                swings += 1
                direction = -1
                extreme = v
        else:
            if v < extreme:
                extreme = v
            elif v - extreme >= min_swing:
                swings += 1
                direction = 1
                extreme = v
    return swings
