"""Phase 6 on the chat side: a close look sends one camera frame, and her reply is about one object."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi.testclient import TestClient

from chat.brain import ChatMessage, OllamaBrain
from chat.looking import pick_focus, wants_look
from chat.session import ChatSession
from main import create_app
from protocol import Box, ObjectState, PerceptionStatus, VisionStatus, VisionUpdate
from settings import Settings
from tests.test_api import FakeVision
from tests.test_chat import FakeBrain, FakeHearing, FakeVoice


class SeeingBrain(FakeBrain):
    def __init__(self, chunks: list[str], sees: bool = True) -> None:
        super().__init__(chunks=chunks)
        self.sees = sees

    async def can_see(self) -> bool:
        return self.sees


@pytest.mark.parametrize(
    "text",
    ["What am I holding?", "what is this?", "Can you read this label?", "what does it say", "look at this",
     "What colour is my mug?", "how many fingers am I holding up", "take a look"],
)
def test_wants_look(text: str) -> None:
    assert wants_look(text)


@pytest.mark.parametrize(
    "text",
    ["how many planets are there", "what is it like to be you", "which one should I cook tonight",
     "I can see why", "what's that supposed to mean", "hello"],
)
def test_no_look_for_ordinary_talk(text: str) -> None:
    assert not wants_look(text)


def obj(id_: int, label: str, x: float, **kwargs: object) -> ObjectState:
    return ObjectState(id=id_, label=label, score=0.8, box=Box(x=x, y=0.3, w=0.2, h=0.2), **kwargs)


def test_pick_focus_order() -> None:
    cup, phone, book = obj(1, "cup", 0.1), obj(2, "cell phone", 0.7, held_by="Left"), obj(3, "book", 0.4, pointed=True)
    assert pick_focus([cup, phone, book], "what is this", looking=True) == book  # pointed first
    assert pick_focus([cup, phone], "what is this", looking=True) == phone  # then held
    assert pick_focus([cup, phone], "is my phone charged?", looking=False) == phone  # then named
    assert pick_focus([cup, phone, book], "I like jazz", looking=False) is None
    # Holding something while talking about something else is not about it.
    assert pick_focus([phone], "how was your day", looking=False) is None


def test_pick_focus_left_and_right_are_theirs() -> None:
    left, right = obj(1, "cup", 0.05), obj(2, "cup", 0.75)
    assert pick_focus([left, right], "which cup is on the left?", looking=False) == left
    assert pick_focus([left, right], "the one on the right", looking=True) == right


async def test_a_close_look_sends_the_frame_once_and_keeps_only_words() -> None:
    chat_brain = FakeBrain(chunks=["unused"])
    eyes = SeeingBrain(chunks=["[Confident] It says milk."])
    session = ChatSession(chat_brain, "NOVA")
    messages = [m async for m in session.reply("read this", scene="The user is in front of you.", image="abc", brain=eyes)]
    assert messages[0].mode == "looking"
    assert chat_brain.seen == []  # the model that can see answered
    sent = eyes.seen[0]
    assert sent[-1].images == ["abc"]
    assert "which hand or which side, go by the camera note" in sent[-1].content
    assert "close look" in sent[0].content and "everything the camera tells you" not in sent[0].content
    assert session.history[0] == ChatMessage(role="user", content="read this")


async def test_ollama_brain_sends_images_and_reads_capabilities() -> None:
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion", "vision"]})
        bodies.append(json.loads(request.content))
        return httpx.Response(200, text=json.dumps({"message": {"content": "ok"}, "done": True}) + "\n")

    brain = OllamaBrain("http://ollama", "qwen3.5:4b", transport=httpx.MockTransport(handler))
    assert await brain.can_see()
    _ = [p async for p in brain.stream_reply([ChatMessage(role="user", content="hi"), ChatMessage(role="user", content="look", images=["abc"])])]
    assert bodies[0]["messages"] == [{"role": "user", "content": "hi"}, {"role": "user", "content": "look", "images": ["abc"]}]


async def test_ollama_brain_without_vision() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"capabilities": ["completion"]})

    assert not await OllamaBrain("http://ollama", "llama3.2", transport=httpx.MockTransport(handler)).can_see()


def client(brain: FakeBrain, **settings) -> TestClient:  # noqa: ANN003
    app = create_app(
        Settings(companion_name="NOVA", **settings),
        vision_factory=FakeVision,
        brain_factory=lambda _: brain,
        vision_brain_factory=lambda _: None,
        voice_factory=lambda _: FakeVoice(state="disabled"),
        hearing_factory=lambda _: FakeHearing(state="disabled"),
    )
    return TestClient(app)


def run(ws, text: str, look: bool = False) -> list[dict]:  # noqa: ANN001
    ws.send_text(json.dumps({"type": "user_message", "text": text, "look": look}))
    received = []
    while (message := ws.receive_json())["type"] not in ("done", "error"):
        received.append(message)
    return received


def holding_a_cup() -> VisionUpdate:
    cup = ObjectState(id=7, label="cup", score=0.9, box=Box(x=0.6, y=0.4, w=0.2, h=0.2), held_by="Right")
    return VisionUpdate(status=VisionStatus(state="running"), objects=[cup], perception=PerceptionStatus(objects="ready"))


def test_asking_about_a_held_object_looks_at_it() -> None:
    brain = SeeingBrain(chunks=["[Curious] A mug of tea?"])
    with client(brain) as app:
        vision = FakeVision.instances[-1]
        vision.publish(holding_a_cup())
        with app.websocket_connect("/ws/chat") as ws:
            ws.receive_json()
            received = run(ws, "What am I holding?")
    assert received[0] == {"type": "focus", "object_id": 7, "label": "cup", "x": 0.7, "y": 0.5}
    assert received[1] == {"type": "thinking", "mode": "looking"}
    assert vision.focused == [7]
    sent = brain.seen[0][-1]
    assert sent.images and "a cup in their right hand" in sent.content


def test_the_camera_button_asks_for_a_look() -> None:
    brain = SeeingBrain(chunks=["[Curious] Nice."])
    with client(brain) as app, app.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        run(ws, "hey", look=True)
        run(ws, "hey")
    assert brain.seen[0][-1].images and brain.seen[1][-1].images is None


def test_without_a_seeing_model_she_says_she_cant_look() -> None:
    brain = SeeingBrain(chunks=["[Sad] I can't look closely."], sees=False)
    with client(brain) as app, app.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        received = run(ws, "read this")
    assert received[0]["mode"] != "looking"
    sent = brain.seen[0][-1]
    assert sent.images is None and "can't take a close look right now" in sent.content


def test_looks_can_be_switched_off() -> None:
    brain = SeeingBrain(chunks=["[Calm] Ok."])
    with client(brain, look_enabled=False) as app, app.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        run(ws, "what am I holding", look=True)
    assert brain.seen[0][-1].images is None


def test_a_vision_model_answers_looks_for_a_chat_model_that_cant(monkeypatch: pytest.MonkeyPatch) -> None:
    chat = SeeingBrain(chunks=["[Calm] Chat."], sees=False)
    eyes = SeeingBrain(chunks=["[Calm] I see a cup."])
    app = create_app(
        Settings(companion_name="NOVA"),
        vision_factory=FakeVision,
        brain_factory=lambda _: chat,
        vision_brain_factory=lambda _: eyes,
        voice_factory=lambda _: FakeVoice(state="disabled"),
        hearing_factory=lambda _: FakeHearing(state="disabled"),
    )
    with TestClient(app) as test_client, test_client.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        run(ws, "what is this?")
        run(ws, "thanks")
    assert len(eyes.seen) == 1 and eyes.seen[0][-1].images
    assert len(chat.seen) == 1 and chat.seen[0][-1].content == "thanks"
