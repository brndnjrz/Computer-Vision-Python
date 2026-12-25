"""Text-to-speech behind one small interface, with a Kokoro implementation that runs on your Mac.

Kokoro (https://github.com/thewh1teagle/kokoro-onnx) is an open-weight speech model, about 300 MB,
that runs faster than real time on Apple Silicon. Its model files are downloaded once by
scripts/download_voice.py. Nothing leaves the machine.

Another engine only needs a class with `check()` and `synthesize()`.
"""

from __future__ import annotations

import asyncio
import dataclasses
import io
import logging
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel

from voice.visemes import VisemeProfile, load_or_calibrate, profile_path

logger = logging.getLogger("companion.voice")

VoiceState = Literal["ready", "not_installed", "model_missing", "disabled", "error"]


class VoiceStatus(BaseModel):
    state: VoiceState
    voice: str
    detail: str | None = None


class VoiceError(Exception):
    """Speech could not be made. The message is written for the person using the app."""


@dataclass(frozen=True)
class Speech:
    """One spoken sentence as a WAV file (16-bit mono)."""

    wav: bytes
    sample_rate: int
    duration: float
    # Her mouth shapes while saying it: one row per 1/50 s, weights 0-100 for aa, ih, ou, ee, oh.
    visemes: list[list[int]] | None = None


class SpeechEngine(Protocol):
    """What the chat needs from a voice. Tests swap in a fake."""

    def check(self) -> VoiceStatus: ...

    async def synthesize(self, text: str) -> Speech: ...


def to_wav(samples: np.ndarray, sample_rate: int) -> Speech:
    """Float samples in -1..1 to a 16-bit mono WAV, the format every browser can decode."""
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    pcm = (np.clip(mono, -1.0, 1.0) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(pcm.tobytes())
    return Speech(wav=buffer.getvalue(), sample_rate=sample_rate, duration=len(pcm) / sample_rate)


def parse_voice_mix(spec: str) -> dict[str, float]:
    """Read a voice setting: one name ("af_bella") or a mix ("af_nicole:50,af_bella:50").

    Weights are relative and need not add up to 100; a name without a weight counts as 1.
    The result's weights add up to 1.
    """
    mix: dict[str, float] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        name, _, weight_text = part.partition(":")
        name = name.strip()
        try:
            weight = float(weight_text) if weight_text.strip() else 1.0
        except ValueError:
            raise VoiceError(f"The voice mix {spec!r} has a weight that isn't a number: {part!r}.") from None
        if not name or weight <= 0:
            raise VoiceError(f"The voice mix {spec!r} has an empty name or a weight of zero or less: {part!r}.")
        mix[name] = mix.get(name, 0.0) + weight
    if not mix:
        raise VoiceError("No voice is set. Set TTS_VOICE to a voice such as af_heart.")
    total = sum(mix.values())
    return {name: weight / total for name, weight in mix.items()}


class DisabledVoice:
    """Used when TTS_ENABLED=false. She still chats, just without sound."""

    def __init__(self, voice: str) -> None:
        self.voice = voice

    def check(self) -> VoiceStatus:
        return VoiceStatus(state="disabled", voice=self.voice, detail="Voice is turned off (TTS_ENABLED=false).")

    async def synthesize(self, text: str) -> Speech:
        raise VoiceError("Voice is turned off.")


class KokoroEngine:
    def __init__(self, model_path: Path, voices_path: Path, voice: str, speed: float = 1.0, lang: str = "en-us") -> None:
        self.model_path = model_path
        self.voices_path = voices_path
        self.voice = voice
        self.speed = speed
        self.lang = lang
        self._kokoro: Any = None
        self._style: Any = None  # a voice name, or a blended style for a mix
        self._visemes: VisemeProfile | None = None  # her mouth shapes, learned at warm-up
        # Kokoro's text-to-phoneme step isn't safe to run twice at once (sentences and calibration).
        self._model_lock = threading.Lock()
        self._load_error: str | None = None
        try:
            self._mix = parse_voice_mix(voice)
        except VoiceError as exc:
            self._mix = {}
            self._load_error = str(exc)
        # The model is not safe to run twice at once; sentences are spoken in order anyway.
        self._lock = asyncio.Lock()

    def check(self) -> VoiceStatus:
        try:
            import kokoro_onnx  # noqa: F401
        except ImportError:
            return VoiceStatus(
                state="not_installed",
                voice=self.voice,
                detail="The voice engine isn't installed. In companion/backend run `uv sync` (it installs kokoro-onnx).",
            )
        missing = [p.name for p in (self.model_path, self.voices_path) if not p.exists()]
        if missing:
            return VoiceStatus(
                state="model_missing",
                voice=self.voice,
                detail="Voice files are missing. In companion/backend run `uv run python scripts/download_voice.py`.",
            )
        if self._load_error:
            return VoiceStatus(state="error", voice=self.voice, detail=self._load_error)
        return VoiceStatus(state="ready", voice=self.voice)

    def _load(self) -> Any:
        if self._kokoro is None:
            from kokoro_onnx import Kokoro

            logger.info("Loading Kokoro voice model from %s", self.model_path)
            try:
                kokoro = Kokoro(str(self.model_path), str(self.voices_path))
            except Exception as exc:
                self._load_error = f"The voice model failed to load: {exc}"
                raise VoiceError(self._load_error) from exc
            self._style = self._resolve_voice(kokoro)
            self._kokoro = kokoro
        return self._kokoro

    def _resolve_voice(self, kokoro: Any) -> Any:
        """Check the voice names exist, and blend a mix into one style (a weighted average)."""
        known = set(kokoro.get_voices())
        unknown = [name for name in self._mix if name not in known]
        if unknown:
            self._load_error = (
                f"Kokoro has no voice called {', '.join(unknown)}. "
                f"Some it has: {', '.join(sorted(v for v in known if v.startswith(('af_', 'bf_'))))}."
            )
            raise VoiceError(self._load_error)
        if len(self._mix) == 1:
            return next(iter(self._mix))
        return sum(kokoro.get_voice_style(name) * weight for name, weight in self._mix.items())

    def _samples(self, text: str) -> tuple[np.ndarray, int]:
        kokoro = self._load()
        try:
            with self._model_lock:
                samples, sample_rate = kokoro.create(text, voice=self._style, speed=self.speed, lang=self.lang)
        except Exception as exc:
            raise VoiceError(f"Couldn't speak that sentence: {exc}") from exc
        return samples, int(sample_rate)

    def _speak(self, text: str) -> Speech:
        samples, sample_rate = self._samples(text)
        speech = to_wav(samples, sample_rate)
        if self._visemes is None:
            return speech  # still learning her mouth shapes: the browser opens her mouth by loudness
        try:
            return dataclasses.replace(speech, visemes=self._visemes.track(samples, sample_rate))
        except Exception as exc:  # lip-sync is a nicety; never lose the sentence over it
            logger.warning("Couldn't work out mouth shapes: %s", exc)
            return speech

    async def synthesize(self, text: str) -> Speech:
        status = self.check()
        if status.state != "ready":
            raise VoiceError(status.detail or "Voice isn't ready.")
        async with self._lock:
            # Speech synthesis is heavy CPU work; run it off the event loop so chat text keeps flowing.
            return await asyncio.to_thread(self._speak, text)

    async def warm_up(self) -> None:
        """Load the model and speak one word, so her first real sentence starts without a delay."""
        if self.check().state != "ready":
            return
        try:
            await self.synthesize("Hi.")
            logger.info("Voice ready (%s)", self.voice)
        except VoiceError as exc:
            logger.warning("Voice warm-up failed: %s", exc)
            return
        await self.learn_mouth_shapes()

    async def learn_mouth_shapes(self) -> None:
        """Learn which mouth shape goes with each vowel in this voice (saved, so only the first start waits)."""
        path = profile_path(self.voices_path.parent, f"{self.voice}|{self.speed}")
        try:
            self._visemes = await asyncio.to_thread(load_or_calibrate, path, self._samples)
            logger.info("Lip-sync ready")
        except Exception as exc:
            logger.warning("Couldn't learn her mouth shapes, so her mouth follows loudness only: %s", exc)
