from __future__ import annotations

import math

from vision.stabilizer import GestureStabilizer
from vision.wave import WaveDetector

FPS = 30


def feed_wave(detector: WaveDetector, seconds: float, amplitude: float, hz: float, start: float = 0.0) -> list[float]:
    """Simulate a palm swinging left-right. Returns the timestamps where a wave fired."""
    fired = []
    for i in range(int(seconds * FPS)):
        t = start + i / FPS
        x = 0.5 + amplitude * math.sin(2 * math.pi * hz * t)
        if detector.update(x, t, eligible=True):
            fired.append(t)
    return fired


def test_wave_detected_for_clear_side_to_side_motion() -> None:
    fired = feed_wave(WaveDetector(), seconds=2.0, amplitude=0.08, hz=2.0)
    assert len(fired) == 1
    assert fired[0] < 1.5


def test_small_jitter_is_not_a_wave() -> None:
    assert feed_wave(WaveDetector(), seconds=3.0, amplitude=0.01, hz=3.0) == []


def test_wave_respects_cooldown() -> None:
    detector = WaveDetector(cooldown_s=2.0)
    fired = feed_wave(detector, seconds=4.0, amplitude=0.08, hz=2.0)
    assert len(fired) == 2
    assert fired[1] - fired[0] >= 2.0


def test_ineligible_frames_reset_wave_progress() -> None:
    detector = WaveDetector()
    for i in range(20):
        t = i / FPS
        detector.update(0.5 + 0.08 * math.sin(2 * math.pi * 2 * t), t, eligible=(i % 5 != 0))
    assert detector.motion_range(20 / FPS, 1.0) < 0.2


def test_stabilizer_fires_once_after_hold() -> None:
    stab = GestureStabilizer(hold_s=0.3)
    results = [stab.update("thumbs_up", 0.9, i / FPS) for i in range(30)]
    fired = [r for r in results if r is not None]
    assert fired == ["thumbs_up"]
    assert results.index("thumbs_up") >= int(0.3 * FPS)


def test_stabilizer_ignores_low_confidence() -> None:
    stab = GestureStabilizer(min_score=0.6)
    assert all(stab.update("peace", 0.4, i / FPS) is None for i in range(30))


def test_stabilizer_flicker_restarts_hold() -> None:
    stab = GestureStabilizer(hold_s=0.3)
    for i in range(30):
        gesture = "fist" if i % 4 else None  # drops out every 4th frame
        assert stab.update(gesture, 0.9, i / FPS) is None


def test_stabilizer_can_fire_again_after_release() -> None:
    stab = GestureStabilizer(hold_s=0.1)
    t = 0.0
    fired = []
    for gesture in ["fist"] * 10 + [None] * 5 + ["fist"] * 10:
        result = stab.update(gesture, 0.9, t)
        if result:
            fired.append(result)
        t += 1 / FPS
    assert fired == ["fist", "fist"]


def test_requires_still_blocks_moving_gesture() -> None:
    stab = GestureStabilizer(hold_s=0.2, requires_still=frozenset({"open_palm"}))
    assert all(stab.update("open_palm", 0.9, i / FPS, still=False) is None for i in range(30))
    fired = [stab.update("open_palm", 0.9, 1 + i / FPS, still=True) for i in range(30)]
    assert fired.count("open_palm") == 1
