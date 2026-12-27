"""Phase 5 on the chat side: what she sees goes to the model, thinking modes, tones, greetings."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from chat.session import ChatSession
from chat.thinking import sentence_tone, thinking_mode
from main import create_app
from protocol import FaceState, PerceptionStatus, VisionStatus, VisionUpdate
from settings import Settings
from tests.test_api import FakeVision
from tests.test_chat import FakeBrain, FakeHearing, FakeVoice


@pytest.mark.parametrize(
    "message, mode",
    [
        ("Do you remember what I told you about my sister?", "recalling"),
        ("What was my name again?", "recalling"),
        ("Why is the sky blue?", "analyzing"),
        ("Can you work out 17 * 23 for me?", "analyzing"),
        ("Should I take the job or stay?", "considering"),
        ("What do you think of jazz?", "considering"),
        ("hey, how's it going", None),
        ("I love pizza", None),
    ],
)
def test_thinking_mode(message: str, mode: str | None) -> None:
    assert thinking_mode(message) == mode


def test_a_long_message_is_something_to_work_through() -> None:
    assert thinking_mode(" ".join(["word"] * 35)) == "analyzing"


def test_sentence_tone() -> None:
    assert sentence_tone("I'm not sure, honestly.", 0, None) == "unsure"
    assert sentence_tone("Maybe it was Tuesday.", 2, "recalling") == "unsure"
    assert sentence_tone("It's 391.", 0, "analyzing") == "solved"
    assert sentence_tone("That's the whole trick.", 1, "analyzing") is None
    assert sentence_tone("I think that's wonderful.", 0, None) is None


async def collect(stream) -> list:  # noqa: ANN001
    return [m async for m in stream]


async def test_what_she_sees_goes_to_the_model_for_that_message_only() -> None:
    brain = FakeBrain(chunks=["[Amused] You look happy!"])
    session = ChatSession(brain, "NOVA")
    messages = await collect(session.reply("hi", scene="The user is in front of you. They are smiling."))
    sent = brain.seen[0]
    assert "everything the camera tells you" in sent[0].content  # the rule, in her instructions
    assert sent[-1].content == "hi\n\n[Camera note: The user is in front of you. They are smiling.]"
    assert messages[0].mode is None
    assert session.history[0].content == "hi"  # the history keeps your words alone
    await collect(session.reply("and now?"))
    assert "camera" not in brain.seen[1][0].content and brain.seen[1][-1].content == "and now?"


async def test_modes_and_tones_reach_the_browser() -> None:
    brain = FakeBrain(chunks=["[Confident] It's 391. [Curious] Maybe you knew that?"])
    messages = await collect(ChatSession(brain, "NOVA").reply("what is 17 * 23"))
    assert messages[0].type == "thinking" and messages[0].mode == "analyzing"
    assert [(m.text, m.tone) for m in messages[1:3]] == [("It's 391.", "solved"), ("Maybe you knew that?", "unsure")]


async def test_greeting_is_a_reply_to_a_note_and_is_remembered() -> None:
    brain = FakeBrain(chunks=["[Amused] Welcome back!"])
    session = ChatSession(brain, "NOVA")
    messages = await collect(session.greeting(12.4 * 60))
    assert messages[-1].text == "Welcome back!"
    note = brain.seen[0][-1].content
    assert "about 12 minutes" in note and note.startswith("(No message")
    assert [m.role for m in session.history] == ["user", "assistant"]


def client(brain: FakeBrain, **settings) -> TestClient:  # noqa: ANN003
    app = create_app(
        Settings(companion_name="NOVA", **settings),
        vision_factory=FakeVision,
        brain_factory=lambda _: brain,
        voice_factory=lambda _: FakeVoice(state="disabled"),
        hearing_factory=lambda _: FakeHearing(state="disabled"),
    )
    return TestClient(app)


def greet(ws, away_s: float) -> None:  # noqa: ANN001
    ws.send_text(json.dumps({"type": "greet", "away_s": away_s}))


def test_greeting_only_after_a_long_absence_and_rarely() -> None:
    brain = FakeBrain(chunks=["[Amused] Welcome back!"])
    with client(brain) as app, app.websocket_connect("/ws/chat") as ws:
        ws.receive_json()  # status
        greet(ws, 60)  # a minute away: too short, ignored quietly
        greet(ws, 900)
        assert ws.receive_json()["type"] == "thinking"
        while ws.receive_json()["type"] != "done":
            pass
        greet(ws, 900)  # again straight away: too soon, ignored
        ws.send_text(json.dumps({"type": "user_message", "text": "hi"}))
        assert ws.receive_json()["type"] == "thinking"
    assert len(brain.seen) == 2  # the greeting and the message, nothing else


def test_proactive_speech_can_be_switched_off() -> None:
    brain = FakeBrain(chunks=["[Amused] Hi."])
    with client(brain, proactive_speech=False) as app, app.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        greet(ws, 5000)
        ws.send_text(json.dumps({"type": "user_message", "text": "hi"}))
        assert ws.receive_json()["type"] == "thinking"
    assert len(brain.seen) == 1


def test_scene_endpoint_and_scene_in_chat() -> None:
    brain = FakeBrain(chunks=["[Amused] I see you!"])
    with client(brain) as app:
        vision = FakeVision.instances[-1]
        vision.publish(
            VisionUpdate(
                status=VisionStatus(state="running"),
                present=True,
                face=FaceState(detected=True, facing=True, calibrated=True, smile=0.7),
                perception=PerceptionStatus(face="ready"),
            )
        )
        body = app.get("/api/scene").json()
        assert body["scene"]["present"] is True
        assert "They are looking at you and smiling." in body["description"]

        with app.websocket_connect("/ws/chat") as ws:
            ws.receive_json()
            ws.send_text(json.dumps({"type": "user_message", "text": "can you see me?"}))
            while ws.receive_json()["type"] != "done":
                pass
    assert "They are looking at you and smiling." in brain.seen[0][-1].content
