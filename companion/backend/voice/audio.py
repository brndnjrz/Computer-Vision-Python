"""Decodes a push-to-talk recording (webm/opus, mp4/aac, ogg, wav, ...) into what Whisper expects.

This is our own small decoder on PyAV (bundled FFmpeg, no system install). faster-whisper ships one
too, but it passes PyAV an option (`metadata_errors`) that newer PyAV releases removed, so it breaks
whenever PyAV moves ahead of faster-whisper.
"""

from __future__ import annotations

import io

import av
import numpy as np

SAMPLE_RATE = 16000  # Whisper listens at 16 kHz, mono


def decode_recording(data: bytes, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Float32 mono samples in -1..1 at `sample_rate`. Raises ValueError if it isn't readable audio."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
    chunks: list[np.ndarray] = []
    try:
        with av.open(io.BytesIO(data), mode="r") as container:
            if not container.streams.audio:
                raise ValueError("the recording has no audio in it")
            for frame in _valid_frames(container.decode(audio=0)):
                frame.pts = None  # browser recordings can have uneven timestamps; order is what matters
                for converted in resampler.resample(frame):
                    chunks.append(converted.to_ndarray().reshape(-1))
            for converted in resampler.resample(None):  # flush what the resampler still holds
                chunks.append(converted.to_ndarray().reshape(-1))
    except av.error.FFmpegError as exc:
        raise ValueError(str(exc)) from exc
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def _valid_frames(frames):  # noqa: ANN001, ANN202 - PyAV's frame iterator is untyped
    """Skips damaged frames (a recording cut off mid-frame ends in one) instead of failing the whole thing."""
    iterator = iter(frames)
    while True:
        try:
            yield next(iterator)
        except StopIteration:
            return
        except av.error.InvalidDataError:
            continue
