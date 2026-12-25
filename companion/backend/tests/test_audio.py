"""The recording decoder, on real audio files made with PyAV (the formats browsers record in)."""

from __future__ import annotations

import io

import av
import numpy as np
import pytest

from voice.audio import decode_recording


def tone(seconds: float = 1.0, rate: int = 48000) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def encode(samples: np.ndarray, fmt: str, codec: str, rate: int = 48000) -> bytes:
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format=fmt) as out:
        stream = out.add_stream(codec, rate=rate, layout="mono")
        resampler = av.AudioResampler(format=stream.codec_context.format.name, layout="mono", rate=rate)
        frame = av.AudioFrame.from_ndarray((samples * 32767).astype(np.int16).reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = rate
        for converted in resampler.resample(frame) + resampler.resample(None):
            for packet in stream.encode(converted):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return buffer.getvalue()


@pytest.mark.parametrize(("fmt", "codec"), [("webm", "libopus"), ("mp4", "aac"), ("wav", "pcm_s16le")])
def test_browser_recordings_decode_to_16_khz_mono(fmt: str, codec: str) -> None:
    samples = decode_recording(encode(tone(1.0), fmt, codec))
    assert samples.dtype == np.float32
    assert len(samples) / 16000 == pytest.approx(1.0, abs=0.08)  # codecs pad the ends a little
    assert 0.25 < np.abs(samples).max() <= 1.0


def test_something_that_is_not_audio_is_a_value_error() -> None:
    with pytest.raises(ValueError):
        decode_recording(b"definitely not a recording")
