"""Push-to-talk tests: the Whisper adapter (against a stand-in module) and voice messages on /ws/chat."""

from __future__ import annotations

import base64
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from voice.stt import HearingError, HearingStatus, WhisperEngine


class FakeHearing:
    """Hears whatever it is told to, or fails."""

    def __init__(self, state: str = "ready", heard: str = "hello there", error: str | None = None) -> None:
        self.state = state
        self.heard = heard
        self.error = error
        self.recordings: list[bytes] = []

    def check(self) -> HearingStatus:
        return HearingStatus(state=self.state, model="fake")  # type: ignore[arg-type]

    async def transcribe(self, audio: bytes) -> str:
        self.recordings.append(audio)
        if self.error:
            raise HearingError(self.error)
        return self.heard


# --- Whisper adapter ----------------------------------------------------------------------------


@dataclass
class Segment:
    text: str


class StandInWhisper:
    calls: list[dict] = []
    segments = [" Hi Nova,", " how are you?"]
    broken_devices: set[str] = set()

    def __init__(self, path: str, device: str, compute_type: str) -> None:
        if device in StandInWhisper.broken_devices:
            raise RuntimeError(f"no {device} here")
        StandInWhisper.calls.append({"load": path, "device": device, "compute_type": compute_type})

    def transcribe(self, audio: np.ndarray, **options: object) -> tuple[object, object]:
        StandInWhisper.calls.append({"samples": len(audio), **options})
        return (Segment(text) for text in StandInWhisper.segments), object()


def stand_in_decode(data: bytes, sample_rate: int) -> np.ndarray:
    if data == b"not audio":
        raise ValueError("Invalid data found when processing input")
    return np.zeros(sample_rate, dtype=np.float32)


@pytest.fixture
def whisper_module(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("faster_whisper")
    module.WhisperModel = StandInWhisper  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    monkeypatch.setattr("voice.audio.decode_recording", stand_in_decode)
    StandInWhisper.calls = []
    StandInWhisper.segments = [" Hi Nova,", " how are you?"]
    StandInWhisper.broken_devices = set()


def model_dir(tmp_path: Path) -> Path:
    (tmp_path / "model.bin").write_bytes(b"x")
    return tmp_path


def test_whisper_reports_when_it_is_not_installed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "faster_whisper", None)  # makes the import fail
    status = WhisperEngine(model_dir(tmp_path), "small.en").check()
    assert status.state == "not_installed"
    assert "uv sync" in (status.detail or "")


def test_whisper_reports_a_missing_model(whisper_module: None, tmp_path: Path) -> None:
    status = WhisperEngine(tmp_path / "nothing-here", "small.en").check()
    assert status.state == "model_missing"
    assert "download_hearing.py" in (status.detail or "")


async def test_whisper_joins_segments_into_one_message(whisper_module: None, tmp_path: Path) -> None:
    engine = WhisperEngine(model_dir(tmp_path), "small.en")
    assert engine.check().state == "ready"
    assert await engine.transcribe(b"webm bytes") == "Hi Nova, how are you?"
    load, run = StandInWhisper.calls
    assert load == {"load": str(tmp_path), "device": "mps", "compute_type": "float16"}  # Apple GPU first
    assert run["samples"] == 16000 and run["language"] == "en" and run["vad_filter"] is True


async def test_whisper_falls_back_to_the_cpu(whisper_module: None, tmp_path: Path) -> None:
    StandInWhisper.broken_devices = {"mps"}
    engine = WhisperEngine(model_dir(tmp_path), "small.en")
    assert await engine.transcribe(b"webm bytes") == "Hi Nova, how are you?"
    assert StandInWhisper.calls[0] == {"load": str(tmp_path), "device": "cpu", "compute_type": "int8"}


async def test_whisper_reports_when_it_cannot_load_anywhere(whisper_module: None, tmp_path: Path) -> None:
    StandInWhisper.broken_devices = {"mps", "cpu"}
    engine = WhisperEngine(model_dir(tmp_path), "small.en")
    with pytest.raises(HearingError, match="failed to load"):
        await engine.transcribe(b"webm bytes")
    assert engine.check().state == "error"


async def test_whisper_hears_nothing_in_silence(whisper_module: None, tmp_path: Path) -> None:
    StandInWhisper.segments = []
    assert await WhisperEngine(model_dir(tmp_path), "small.en").transcribe(b"quiet") == ""


async def test_an_unreadable_recording_is_a_hearing_error(whisper_module: None, tmp_path: Path) -> None:
    with pytest.raises(HearingError, match="Couldn't read the recording"):
        await WhisperEngine(model_dir(tmp_path), "small.en").transcribe(b"not audio")


async def test_whisper_not_ready_is_a_hearing_error(tmp_path: Path) -> None:
    with pytest.raises(HearingError):
        await WhisperEngine(tmp_path / "nothing-here", "small.en").transcribe(b"x")


# --- Voice messages on /ws/chat -----------------------------------------------------------------


def send_recording(ws, audio: str = base64.b64encode(b"webm bytes").decode(), speak: bool = False) -> list[dict]:  # noqa: ANN001
    ws.send_text(json.dumps({"type": "voice_message", "audio_base64": audio, "mime": "audio/webm", "speak": speak}))
    messages = []
    while True:
        message = ws.receive_json()
        messages.append(message)
        if message["type"] in ("done", "error"):
            return messages


def test_a_recording_becomes_a_message_and_she_answers_it() -> None:
    from tests.test_chat import FakeBrain, chat_client

    brain = FakeBrain(chunks=["[Excited] Hi!"])
    hearing = FakeHearing(heard="  Hi Nova  ")
    with chat_client(brain, hearing=hearing) as client, client.websocket_connect("/ws/chat") as ws:
        assert ws.receive_json()["hearing"]["state"] == "ready"
        messages = send_recording(ws)
    assert hearing.recordings == [b"webm bytes"]
    assert messages[0] == {"type": "heard", "text": "Hi Nova"}
    assert [m["type"] for m in messages[1:]] == ["thinking", "sentence", "done"]
    assert brain.seen[-1][-1].content == "Hi Nova"  # what she heard is what the model was asked


def test_hearing_no_words_asks_you_to_try_again() -> None:
    from tests.test_chat import FakeBrain, chat_client

    brain = FakeBrain(chunks=["[Excited] Hi!"])
    with chat_client(brain, hearing=FakeHearing(heard="")) as client, client.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        messages = send_recording(ws)
    assert [m["type"] for m in messages] == ["error"]
    assert "didn't catch" in messages[0]["detail"]
    assert brain.seen == []


def test_a_hearing_failure_is_reported_with_fresh_status() -> None:
    from tests.test_chat import FakeBrain, chat_client

    hearing = FakeHearing(error="Couldn't read the recording: bad header")
    with chat_client(FakeBrain(chunks=["Hi."]), hearing=hearing) as client, client.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        messages = send_recording(ws)
        assert messages == [{"type": "error", "detail": "Couldn't read the recording: bad header"}]
        assert ws.receive_json()["type"] == "status"


def test_a_garbled_recording_is_refused() -> None:
    from tests.test_chat import FakeBrain, chat_client

    hearing = FakeHearing()
    with chat_client(FakeBrain(chunks=["Hi."]), hearing=hearing) as client, client.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        messages = send_recording(ws, audio="not base64 !!")
    assert messages[0]["type"] == "error" and "couldn't be read" in messages[0]["detail"]
    assert hearing.recordings == []


def test_a_recording_can_be_answered_out_loud() -> None:
    from tests.test_chat import FakeBrain, chat_client
    from tests.test_voice import FakeVoice

    with chat_client(FakeBrain(chunks=["[Excited] Hi!"]), FakeVoice(), FakeHearing()) as client:
        with client.websocket_connect("/ws/chat") as ws:
            ws.receive_json()
            messages = send_recording(ws, speak=True)
    assert [m["type"] for m in messages] == ["heard", "thinking", "sentence", "audio", "done"]
