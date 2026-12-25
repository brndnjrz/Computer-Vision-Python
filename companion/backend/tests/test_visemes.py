"""Lip-sync: learning mouth shapes from a voice and tracking them through a sentence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from voice.visemes import CALIBRATION_WORDS, FPS, VISEMES, VisemeProfile, calibrate, load_or_calibrate

RATE = 24000
# A stand-in "voice": each mouth shape is a different pair of tones, like vowels' different resonances.
TONES = {"aa": (900, 1300), "ih": (350, 2800), "ou": (330, 900), "ee": (600, 2300), "oh": (550, 1000)}
WORD_SHAPE = {word: name for name, words in CALIBRATION_WORDS.items() for word in words}


def vowel(name: str, seconds: float = 0.4, loudness: float = 0.15) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    f1, f2 = TONES[name]
    wave = np.sin(2 * np.pi * f1 * t) + 0.6 * np.sin(2 * np.pi * f2 * t) + 0.3 * np.sin(2 * np.pi * 220 * t)
    return (wave / np.sqrt(np.mean(wave**2)) * loudness).astype(np.float32)


def speak(word: str) -> tuple[np.ndarray, int]:
    return vowel(WORD_SHAPE[word]), RATE


@pytest.fixture(scope="module")
def profile() -> VisemeProfile:
    return calibrate(speak)


@pytest.mark.parametrize("name", VISEMES)
def test_each_vowel_gets_its_own_mouth_shape(profile: VisemeProfile, name: str) -> None:
    track = np.array(profile.track(vowel(name), RATE))
    middle = track[len(track) // 4 : -len(track) // 4]
    assert VISEMES[int(middle.sum(axis=0).argmax())] == name


def test_a_track_has_50_rows_a_second_with_five_weights(profile: VisemeProfile) -> None:
    track = profile.track(vowel("aa", seconds=1.0), RATE)
    assert len(track) == FPS
    assert all(len(row) == 5 and all(0 <= v <= 100 for v in row) for row in track)


def test_silence_and_pauses_close_her_mouth(profile: VisemeProfile) -> None:
    gap = np.zeros(int(0.3 * RATE), dtype=np.float32)
    track = np.array(profile.track(np.concatenate([vowel("aa"), gap, vowel("oh")]), RATE))
    pause = track[int(0.5 * FPS) : int(0.6 * FPS)]
    assert pause.sum() == 0
    assert track[: int(0.3 * FPS)].sum() > 0


def test_louder_opens_wider(profile: VisemeProfile) -> None:
    soft = np.array(profile.track(vowel("aa", loudness=0.04), RATE)).sum(axis=1).max()
    loud = np.array(profile.track(vowel("aa", loudness=0.12), RATE)).sum(axis=1).max()
    assert loud > soft * 1.5


def test_a_learned_profile_is_saved_and_reused(tmp_path: Path) -> None:
    path = tmp_path / "visemes-test.json"
    calls: list[str] = []

    def counting(word: str) -> tuple[np.ndarray, int]:
        calls.append(word)
        return speak(word)

    first = load_or_calibrate(path, counting)
    assert path.exists() and calls
    calls.clear()
    second = load_or_calibrate(path, counting)
    assert calls == []  # no calibration the second time
    for name in VISEMES:
        assert np.allclose(first.centres[name], second.centres[name], atol=1e-3)


def test_an_old_or_broken_profile_is_learned_again(tmp_path: Path) -> None:
    path = tmp_path / "visemes-test.json"
    path.write_text(json.dumps({"version": 0, "centres": {}}))
    profile = load_or_calibrate(path, speak)
    assert set(profile.centres) == set(VISEMES)
    assert json.loads(path.read_text())["version"] == 1
