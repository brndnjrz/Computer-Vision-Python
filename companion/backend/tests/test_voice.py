"""Voice tests: WAV conversion, the Kokoro adapter (against a stand-in module) and spoken replies on /ws/chat."""

from __future__ import annotations

import base64
import io
import json
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from voice.tts import KokoroEngine, Speech, VoiceError, VoiceStatus, parse_voice_mix, to_wav


class FakeVoice:
    """Speaks instantly: one second of silence per sentence, or fails on a chosen word."""

    def __init__(self, state: str = "ready", fail_on: str | None = None) -> None:
        self.state = state
        self.fail_on = fail_on
        self.spoken: list[str] = []

    def check(self) -> VoiceStatus:
        return VoiceStatus(state=self.state, voice="fake")  # type: ignore[arg-type]

    async def synthesize(self, text: str) -> Speech:
        if self.fail_on and self.fail_on in text:
            raise VoiceError("The voice engine crashed.")
        self.spoken.append(text)
        return to_wav(np.zeros(24000, dtype=np.float32), 24000)


# --- WAV ----------------------------------------------------------------------------------------


def test_to_wav_makes_a_16_bit_mono_file_of_the_right_length() -> None:
    speech = to_wav(np.array([0.0, 0.5, -1.0, 2.0] * 6000, dtype=np.float32), 24000)
    assert speech.duration == pytest.approx(1.0)
    with wave.open(io.BytesIO(speech.wav)) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) == (1, 2, 24000, 24000)
        frames = np.frombuffer(wav.readframes(4), dtype="<i2")
    assert list(frames) == [0, 16383, -32767, 32767]  # out-of-range samples are clipped, not wrapped


# --- Kokoro adapter -----------------------------------------------------------------------------


class StandInKokoro:
    calls: list[dict] = []
    # Each voice's style is a constant array, so a blend's numbers are easy to check.
    styles = {"af_heart": 1.0, "af_bella": 2.0, "af_nicole": 4.0}

    def __init__(self, model: str, voices: str) -> None:
        self.paths = (model, voices)

    def get_voices(self) -> list[str]:
        return list(self.styles)

    def get_voice_style(self, name: str) -> np.ndarray:
        return np.full((2, 3), self.styles[name], dtype=np.float32)

    def create(self, text: str, voice: str | np.ndarray, speed: float, lang: str) -> tuple[np.ndarray, int]:
        StandInKokoro.calls.append({"text": text, "voice": voice, "speed": speed, "lang": lang})
        return np.zeros(12000, dtype=np.float32), 24000


@pytest.fixture
def kokoro_module(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("kokoro_onnx")
    module.Kokoro = StandInKokoro  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kokoro_onnx", module)
    StandInKokoro.calls = []


def model_files(tmp_path: Path) -> tuple[Path, Path]:
    model, voices = tmp_path / "kokoro.onnx", tmp_path / "voices.bin"
    model.write_bytes(b"x")
    voices.write_bytes(b"x")
    return model, voices


def test_kokoro_reports_when_it_is_not_installed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "kokoro_onnx", None)  # makes the import fail
    status = KokoroEngine(*model_files(tmp_path), voice="af_heart").check()
    assert status.state == "not_installed"
    assert "uv sync" in (status.detail or "")


def test_kokoro_reports_missing_model_files(kokoro_module: None, tmp_path: Path) -> None:
    status = KokoroEngine(tmp_path / "nope.onnx", tmp_path / "nope.bin", voice="af_heart").check()
    assert status.state == "model_missing"
    assert "download_voice.py" in (status.detail or "")


async def test_kokoro_speaks_with_the_chosen_voice(kokoro_module: None, tmp_path: Path) -> None:
    engine = KokoroEngine(*model_files(tmp_path), voice="af_bella", speed=1.1)
    assert engine.check().state == "ready"
    speech = await engine.synthesize("Hello there.")
    assert speech.duration == pytest.approx(0.5)
    assert StandInKokoro.calls == [{"text": "Hello there.", "voice": "af_bella", "speed": 1.1, "lang": "en-us"}]


def test_voice_mix_reads_names_and_relative_weights() -> None:
    assert parse_voice_mix("af_bella") == {"af_bella": 1.0}
    assert parse_voice_mix("af_nicole:50, af_bella:50") == {"af_nicole": 0.5, "af_bella": 0.5}
    assert parse_voice_mix("af_nicole:3,af_sky:1") == {"af_nicole": 0.75, "af_sky": 0.25}
    assert parse_voice_mix("af_nicole,af_sky") == {"af_nicole": 0.5, "af_sky": 0.5}


@pytest.mark.parametrize("spec", ["", "af_nicole:lots", "af_nicole:0", ":50"])
def test_a_broken_voice_mix_is_a_voice_error(spec: str) -> None:
    with pytest.raises(VoiceError):
        parse_voice_mix(spec)


async def test_kokoro_blends_a_voice_mix(kokoro_module: None, tmp_path: Path) -> None:
    engine = KokoroEngine(*model_files(tmp_path), voice="af_nicole:50,af_bella:50")
    await engine.synthesize("Hi.")
    style = StandInKokoro.calls[0]["voice"]
    assert isinstance(style, np.ndarray)
    assert np.allclose(style, 3.0)  # halfway between nicole (4) and bella (2)


async def test_kokoro_names_an_unknown_voice(kokoro_module: None, tmp_path: Path) -> None:
    engine = KokoroEngine(*model_files(tmp_path), voice="af_nicole:50,af_nobody:50")
    with pytest.raises(VoiceError, match="af_nobody"):
        await engine.synthesize("Hi.")
    assert engine.check().state == "error"  # the panel shows why she's text-only


def test_kokoro_reports_a_broken_mix_before_loading(kokoro_module: None, tmp_path: Path) -> None:
    status = KokoroEngine(*model_files(tmp_path), voice="af_nicole:lots").check()
    assert status.state == "error"
    assert "af_nicole:lots" in (status.detail or "")


async def test_kokoro_not_ready_is_a_voice_error(tmp_path: Path) -> None:
    with pytest.raises(VoiceError):
        await KokoroEngine(tmp_path / "nope.onnx", tmp_path / "nope.bin", voice="af_heart").synthesize("Hi.")


# --- Spoken replies on /ws/chat ----------------------------------------------------------------


def collect_reply(ws, text: str, speak: bool = True) -> list[dict]:  # noqa: ANN001
    ws.send_text(json.dumps({"type": "user_message", "text": text, "speak": speak}))
    messages = []
    while True:
        message = ws.receive_json()
        messages.append(message)
        if message["type"] in ("done", "error"):
            return messages


def test_each_sentence_gets_audio_in_order_and_done_comes_last() -> None:
    from tests.test_chat import FakeBrain, chat_client

    voice = FakeVoice()
    with chat_client(FakeBrain(chunks=["[Excited] Hi! [Curious] How are you?"]), voice) as client:
        with client.websocket_connect("/ws/chat") as ws:
            assert ws.receive_json()["voice"]["state"] == "ready"
            messages = collect_reply(ws, "hello")
    types_ = [m["type"] for m in messages]
    assert types_[0] == "thinking" and types_[-1] == "done"
    audio = [m for m in messages if m["type"] == "audio"]
    assert [a["index"] for a in audio] == [0, 1]
    for a in audio:
        assert a["duration"] == pytest.approx(1.0)
        assert base64.b64decode(a["wav_base64"])[:4] == b"RIFF"
    # Each sentence's text arrives before its audio.
    assert types_.index("sentence") < types_.index("audio")
    assert voice.spoken == ["Hi!", "How are you?"]


def test_mouth_shapes_travel_with_the_audio() -> None:
    from tests.test_chat import FakeBrain, chat_client

    class ShapedVoice(FakeVoice):
        async def synthesize(self, text: str) -> Speech:
            speech = await super().synthesize(text)
            return Speech(speech.wav, speech.sample_rate, speech.duration, visemes=[[80, 0, 0, 0, 0], [0, 0, 60, 0, 0]])

    with chat_client(FakeBrain(chunks=["[Excited] Hi!"]), ShapedVoice()) as client:
        with client.websocket_connect("/ws/chat") as ws:
            ws.receive_json()
            audio = [m for m in collect_reply(ws, "hello") if m["type"] == "audio"]
    assert audio[0]["visemes"] == [[80, 0, 0, 0, 0], [0, 0, 60, 0, 0]]
    assert audio[0]["viseme_fps"] == 50


def test_a_voice_failure_keeps_the_text_coming() -> None:
    from tests.test_chat import FakeBrain, chat_client

    voice = FakeVoice(fail_on="Hi")
    with chat_client(FakeBrain(chunks=["[Excited] Hi! [Curious] How are you?"]), voice) as client:
        with client.websocket_connect("/ws/chat") as ws:
            ws.receive_json()
            messages = collect_reply(ws, "hello")
    types_ = [m["type"] for m in messages]
    assert types_.count("sentence") == 2
    assert types_.count("voice_error") == 1
    assert "audio" not in types_  # after a failure she stays quiet for the rest of the reply
    assert types_[-1] == "done"


def test_voice_switch_off_means_no_audio() -> None:
    from tests.test_chat import FakeBrain, chat_client

    voice = FakeVoice()
    with chat_client(FakeBrain(chunks=["[Amused] Sure."]), voice) as client:
        with client.websocket_connect("/ws/chat") as ws:
            ws.receive_json()
            messages = collect_reply(ws, "hello", speak=False)
    assert [m["type"] for m in messages] == ["thinking", "sentence", "done"]
    assert voice.spoken == []
