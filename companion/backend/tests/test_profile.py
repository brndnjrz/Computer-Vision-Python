"""Your profile: who you are in your own words, always in her mind, and private."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from main import create_app
from memory.profile import MAX_PROFILE_CHARS, Profile
from settings import Settings
from tests.test_api import FakeVision
from tests.test_chat import FakeBrain, FakeHearing, FakeVoice

EXAMPLE = Path(__file__).resolve().parent.parent / "profile.example.md"


def test_no_file_no_profile(tmp_path: Path) -> None:
    assert Profile(tmp_path / "profile.md").text() is None


def test_headings_and_comments_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "profile.md"
    path.write_text("<!-- a note\nfor me -->\n# Who I am\nTheir name is Sam.\n\n\n\n# Work\nThey are a nurse.\n")
    assert Profile(path).text() == "Their name is Sam.\n\nThey are a nurse."


def test_edits_apply_without_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "profile.md"
    path.write_text("Their name is Sam.")
    profile = Profile(path)
    assert profile.text() == "Their name is Sam."
    path.write_text("Their name is Samantha.")
    os.utime(path, (1, 2))  # make sure the change is seen even within the same second
    assert profile.text() == "Their name is Samantha."
    path.unlink()
    assert profile.text() is None


def test_a_long_profile_is_cut(tmp_path: Path) -> None:
    path = tmp_path / "profile.md"
    path.write_text("word " * 2000)
    assert len(Profile(path).text() or "") <= MAX_PROFILE_CHARS


def test_the_example_reads_as_a_profile() -> None:
    text = Profile(EXAMPLE).text() or ""
    assert text.startswith("Their name is Alex.") and "#" not in text and "<!--" not in text


def client(brain: FakeBrain, profile_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(main, "local_profile", lambda settings: Profile(profile_path))
    app = create_app(
        Settings(companion_name="NOVA"),
        vision_factory=FakeVision,
        brain_factory=lambda _: brain,
        vision_brain_factory=lambda _: None,
        voice_factory=lambda _: FakeVoice(state="disabled"),
        hearing_factory=lambda _: FakeHearing(state="disabled"),
        memory_factory=lambda _: None,
    )
    return TestClient(app)


def test_she_knows_who_you_are_in_every_reply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "profile.md"
    path.write_text("# Me\nTheir name is Sam. They prefer candid feedback to praise.")
    brain = FakeBrain(chunks=["[Amused] Hi Sam."])
    with client(brain, path, monkeypatch) as app:
        assert app.get("/api/memories").json()["profile"] == "Their name is Sam. They prefer candid feedback to praise."
        with app.websocket_connect("/ws/chat") as ws:
            ws.receive_json()
            for text in ("hey", "how are you"):
                ws.send_text(json.dumps({"type": "user_message", "text": text}))
                while ws.receive_json()["type"] != "done":
                    pass
    for sent in brain.seen:
        assert "Who the user is" in sent[0].content
        assert "Their name is Sam. They prefer candid feedback to praise." in sent[0].content
        assert "Their name is Sam" not in sent[-1].content  # in her instructions, not your message


def test_without_a_profile_nothing_is_added(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    brain = FakeBrain(chunks=["[Amused] Hi."])
    with client(brain, tmp_path / "missing.md", monkeypatch) as app, app.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "user_message", "text": "hey"}))
        while ws.receive_json()["type"] != "done":
            pass
    assert "Who the user is" not in brain.seen[0][0].content
