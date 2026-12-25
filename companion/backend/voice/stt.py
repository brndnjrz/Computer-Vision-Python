"""Speech-to-text behind one small interface, with a faster-whisper implementation that runs on your Mac.

faster-whisper (https://github.com/SYSTRAN/faster-whisper) runs OpenAI's open-weight Whisper models
with CTranslate2 on the CPU. The model is downloaded once by scripts/download_hearing.py. Nothing
leaves the machine.

Another engine only needs a class with `check()` and `transcribe()`.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel

logger = logging.getLogger("companion.hearing")

HearingState = Literal["ready", "not_installed", "model_missing", "disabled", "error"]

SAMPLE_RATE = 16000  # what Whisper expects

WhisperDevice = Literal["auto", "mps", "cpu"]
# How each device runs best. On an M2, MPS float16 is about 3x faster than CPU int8 with the same text.
_COMPUTE = {"mps": "float16", "cpu": "int8"}


class HearingStatus(BaseModel):
    state: HearingState
    model: str
    detail: str | None = None


class HearingError(Exception):
    """A recording could not be turned into text. The message is written for the person using the app."""


class Transcriber(Protocol):
    """What the chat needs from speech recognition. Tests swap in a fake."""

    def check(self) -> HearingStatus: ...

    async def transcribe(self, audio: bytes) -> str: ...


class DisabledHearing:
    """Used when STT_ENABLED=false. Typing still works."""

    def __init__(self, model: str) -> None:
        self.model = model

    def check(self) -> HearingStatus:
        return HearingStatus(state="disabled", model=self.model, detail="Push-to-talk is turned off (STT_ENABLED=false).")

    async def transcribe(self, audio: bytes) -> str:
        raise HearingError("Push-to-talk is turned off.")


class WhisperEngine:
    """Transcribes short recordings (webm/opus, mp4/aac, wav, ...) with a local Whisper model."""

    def __init__(self, model_dir: Path, model_name: str, language: str = "en", device: WhisperDevice = "auto") -> None:
        self.model_dir = model_dir
        self.model_name = model_name
        self.language = language
        self.device = device
        self._model: Any = None
        self._load_error: str | None = None
        # One transcription at a time; CTranslate2 already uses every core for each one.
        self._lock = asyncio.Lock()

    def check(self) -> HearingStatus:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return HearingStatus(
                state="not_installed",
                model=self.model_name,
                detail="Speech recognition isn't installed. In companion/backend run `uv sync` (it installs faster-whisper).",
            )
        if not (self.model_dir / "model.bin").exists():
            return HearingStatus(
                state="model_missing",
                model=self.model_name,
                detail="The speech recognition model is missing. In companion/backend run "
                "`uv run python scripts/download_hearing.py`.",
            )
        if self._load_error:
            return HearingStatus(state="error", model=self.model_name, detail=self._load_error)
        return HearingStatus(state="ready", model=self.model_name)

    def _load(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            # "auto" tries Apple's GPU (MPS) first. CTranslate2 calls that backend experimental, so if it
            # won't load (another Mac, an older build), the CPU takes over.
            devices = ["mps", "cpu"] if self.device == "auto" else [self.device]
            failure: Exception | None = None
            for device in devices:
                logger.info("Loading Whisper model from %s on %s", self.model_dir, device)
                try:
                    self._model = WhisperModel(str(self.model_dir), device=device, compute_type=_COMPUTE[device])
                    break
                except Exception as exc:
                    logger.warning("Whisper couldn't load on %s: %s", device, exc)
                    failure = exc
            if self._model is None:
                self._load_error = f"The speech recognition model failed to load: {failure}"
                raise HearingError(self._load_error) from failure
        return self._model

    def _transcribe(self, audio: bytes) -> str:
        from voice.audio import decode_recording  # PyAV comes with faster-whisper, so import it late too

        model = self._load()
        try:
            samples = decode_recording(audio, SAMPLE_RATE)
        except Exception as exc:
            raise HearingError(f"Couldn't read the recording: {exc}") from exc
        try:
            # The voice filter skips silence, which also stops Whisper inventing words ("Thank you.")
            # for a recording with no speech in it.
            segments, _info = model.transcribe(
                samples, language=self.language, vad_filter=True, condition_on_previous_text=False
            )
            return " ".join(segment.text.strip() for segment in segments).strip()
        except Exception as exc:
            raise HearingError(f"Couldn't understand the recording: {exc}") from exc

    async def transcribe(self, audio: bytes) -> str:
        status = self.check()
        if status.state != "ready":
            raise HearingError(status.detail or "Speech recognition isn't ready.")
        async with self._lock:
            # Heavy CPU work; run it off the event loop so the rest of the app stays responsive.
            return await asyncio.to_thread(self._transcribe, audio)

    async def warm_up(self) -> None:
        """Load the model in the background, so the first recording doesn't wait for it."""
        if self.check().state != "ready":
            return
        try:
            await asyncio.to_thread(self._load)
            logger.info("Speech recognition ready (%s)", self.model_name)
        except HearingError as exc:
            logger.warning("Speech recognition warm-up failed: %s", exc)
