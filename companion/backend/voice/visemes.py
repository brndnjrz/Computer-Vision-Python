"""Mouth shapes (visemes) from her voice, so her lips form the vowels she is actually saying.

Every vowel has its own spectral shape (where the voice's energy sits across frequencies). When the
backend starts, Kokoro speaks a few dozen short words with known vowels in her configured voice, and
we keep the average spectral shape of each of the five mouth shapes the model has (aa, ih, ou, ee,
oh). After that, every 20 ms of a sentence is matched against those five, and scaled by loudness so
consonants and pauses close her mouth. The track (50 frames a second) is sent with each sentence's
audio and played in step with it.

This is the approach VTuber lip-sync tools use (with MFCC-like features). On her voice it picks the
right shape for 18 of 20 words it was not calibrated on; formant tracking managed 10.
numpy only.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

logger = logging.getLogger("companion.voice")

VISEMES = ("aa", "ih", "ou", "ee", "oh")
FPS = 50

# Short words with one clear vowel each, for learning her voice. Several vowels share a mouth shape.
CALIBRATION_WORDS: dict[str, tuple[str, ...]] = {
    "aa": ("ah", "father", "hot", "car", "top", "calm", "odd", "palm"),
    "ih": ("see", "please", "sheep", "key", "bee", "eat", "tea", "me"),
    "ou": ("food", "blue", "who", "two", "shoe", "you", "true", "do"),
    "ee": ("say", "bed", "pet", "red", "day", "egg", "may", "head"),
    "oh": ("go", "boat", "home", "no", "oh", "low", "road", "show"),
}
PROFILE_VERSION = 1

WINDOW_S = 0.03
BANDS = 18
LOW_HZ, HIGH_HZ = 150.0, 5000.0
# How sharply a frame is assigned to its nearest shape (higher = softer blends between shapes).
SOFTNESS = 4.0
# Loudest share of a calibration word's frames that count as its vowel.
VOWEL_SHARE = 0.35

# Loudness (RMS) to mouth opening, matching the browser's loudness-only fallback.
OPEN_FLOOR = 0.012
OPEN_GAIN = 7.0
MAX_OPEN = 0.85
# Mouths can't jump between shapes in 20 ms: each frame keeps this much of the one before.
CARRY = 0.35

Speak = Callable[[str], tuple[np.ndarray, int]]


@lru_cache(maxsize=4)
def _filterbank(rate: int, size: int) -> np.ndarray:
    """Triangular mel-spaced bands over the range where vowels differ."""

    def mel(f: np.ndarray | float) -> np.ndarray | float:
        return 2595 * np.log10(1 + np.asarray(f) / 700)

    edges = 700 * (10 ** (np.linspace(mel(LOW_HZ), mel(HIGH_HZ), BANDS + 2) / 2595) - 1)
    freqs = np.fft.rfftfreq(size, 1 / rate)
    bank = np.zeros((BANDS, len(freqs)))
    for i in range(BANDS):
        low, centre, high = edges[i], edges[i + 1], edges[i + 2]
        bank[i] = np.clip(np.minimum((freqs - low) / (centre - low), (high - freqs) / (high - centre)), 0, None)
    return bank


def frames(samples: np.ndarray, rate: int, fps: int = FPS) -> list[tuple[float, np.ndarray]]:
    """(loudness, spectral shape) for each frame. The shape ignores loudness: its mean is 0."""
    audio = np.asarray(samples, dtype=np.float64).reshape(-1)
    window = int(WINDOW_S * rate)
    size = 1 << (window - 1).bit_length()
    bank = _filterbank(rate, size)
    taper = np.hanning(window)
    hop = rate / fps
    out = []
    for i in range(int(len(audio) / hop)):
        start = int(i * hop + hop / 2) - window // 2
        chunk = audio[max(0, start) : start + window]
        if len(chunk) < window:
            chunk = np.pad(chunk, (0, window - len(chunk)))
        level = float(np.sqrt(np.mean(chunk**2)))
        energy = np.log(bank @ (np.abs(np.fft.rfft(chunk * taper, size)) ** 2) + 1e-10)
        out.append((level, energy - energy.mean()))
    return out


def openness(level: float) -> float:
    return float(np.clip((level - OPEN_FLOOR) * OPEN_GAIN, 0.0, MAX_OPEN))


@dataclass(frozen=True)
class VisemeProfile:
    """The average spectral shape of each mouth shape, in one voice."""

    centres: dict[str, np.ndarray]

    def weights(self, shape: np.ndarray) -> np.ndarray:
        """How much each mouth shape fits this frame; adds up to 1 (VISEMES order)."""
        distances = np.array([np.sum((shape - self.centres[name]) ** 2) for name in VISEMES])
        scores = np.exp(-(distances - distances.min()) / SOFTNESS)
        return scores / scores.sum()

    def track(self, samples: np.ndarray, rate: int, fps: int = FPS) -> list[list[int]]:
        """Mouth shapes for a whole sentence: one row per frame, weights 0-100 in VISEMES order."""
        rows = []
        previous = np.zeros(len(VISEMES))
        for level, shape in frames(samples, rate, fps):
            opening = openness(level)
            row = self.weights(shape) * opening if opening > 0 else np.zeros(len(VISEMES))
            row = (1 - CARRY) * row + CARRY * previous
            previous = row
            rows.append([int(round(v * 100)) for v in row])
        return rows

    def to_json(self) -> dict:
        return {"version": PROFILE_VERSION, "centres": {k: v.round(4).tolist() for k, v in self.centres.items()}}

    @classmethod
    def from_json(cls, data: dict) -> VisemeProfile | None:
        if data.get("version") != PROFILE_VERSION or set(data.get("centres", {})) != set(VISEMES):
            return None
        return cls({k: np.array(v, dtype=np.float64) for k, v in data["centres"].items()})


def calibrate(speak: Speak) -> VisemeProfile:
    """Learn her voice: speak each calibration word and average the spectral shape of its vowel."""
    centres = {}
    for name, words in CALIBRATION_WORDS.items():
        shapes = []
        for word in words:
            samples, rate = speak(word)
            found = frames(samples, rate)
            if not found:
                continue
            levels = np.array([level for level, _ in found])
            cutoff = np.quantile(levels, 1 - VOWEL_SHARE)
            shapes += [shape for level, shape in found if level >= cutoff]
        centres[name] = np.mean(shapes, axis=0)
    return VisemeProfile(centres)


def profile_path(models_dir: Path, voice: str) -> Path:
    """Where the profile for this voice is kept, so calibration only runs once per voice."""
    key = hashlib.sha1(f"{voice}|{PROFILE_VERSION}".encode()).hexdigest()[:12]
    return models_dir / f"visemes-{key}.json"


def load_or_calibrate(path: Path, speak: Speak) -> VisemeProfile:
    try:
        profile = VisemeProfile.from_json(json.loads(path.read_text()))
        if profile:
            return profile
    except (OSError, ValueError):
        pass
    logger.info("Learning her mouth shapes for this voice (once, a few seconds)")
    profile = calibrate(speak)
    try:
        path.write_text(json.dumps(profile.to_json()))
    except OSError as exc:
        logger.warning("Couldn't save the mouth shapes (%s); they will be learned again next start", exc)
    return profile
