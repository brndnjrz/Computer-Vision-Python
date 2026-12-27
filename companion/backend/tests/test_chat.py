"""Chat tests: the sentence and emotion-tag parser, the Ollama client and the /ws/chat socket.

No real model runs here. The Ollama client is tested against a fake HTTP transport, and the socket
against a fake brain.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable

import httpx
import pytest
from fastapi.testclient import TestClient

from chat.brain import BrainError, BrainStatus, ChatMessage, OllamaBrain
from chat.persona import EMOTIONS, normalize_emotion, system_prompt
from chat.sentences import Sentence, SentenceSplitter
from main import create_app
from settings import Settings
from tests.test_api import FakeVision
from tests.test_hearing import FakeHearing
from tests.test_voice import FakeVoice


def split(chunks: list[str]) -> list[Sentence]:
    splitter = SentenceSplitter()
    out: list[Sentence] = []
    for chunk in chunks:
        out += splitter.feed(chunk)
    return out + splitter.finish()


# --- Sentences and tags -----------------------------------------------------------------------


def test_splits_tagged_sentences_streamed_in_small_pieces() -> None:
    text = "[Amused] Ha, good one! [Curious] Where did you hear it?"
    chunks = [text[i : i + 3] for i in range(0, len(text), 3)]
    assert split(chunks) == [
        Sentence("Ha, good one!", "Amused"),
        Sentence("Where did you hear it?", "Curious"),
    ]


def test_hands_on_a_sentence_as_soon_as_it_is_complete() -> None:
    splitter = SentenceSplitter()
    assert splitter.feed("[Excited] Hello there!") == []  # could still be "!!" or a quote
    assert splitter.feed(" How") == [Sentence("Hello there!", "Excited")]


def test_first_sentence_can_be_handed_on_at_a_clause_to_start_her_voice_sooner() -> None:
    splitter = SentenceSplitter(first_clause_words=4)
    assert splitter.feed("[Amused] Oh, that sounds") == []  # "Oh," is too short to say on its own
    assert splitter.feed(" like a lovely walk, especially") == [
        Sentence("Oh, that sounds like a lovely walk,", "Amused")
    ]
    # Only the first: later clauses wait for the whole sentence.
    assert splitter.feed(" by the lake. Did you see any ducks, or") == [Sentence("especially by the lake.", "Amused")]
    assert splitter.finish() == [Sentence("Did you see any ducks, or", "Amused")]


def test_clause_split_leaves_numbers_whole_and_is_off_by_default() -> None:
    assert SentenceSplitter(first_clause_words=1).feed("It has 1,000 rooms and") == []
    assert split(["I went out, saw the lake, came home."]) == [Sentence("I went out, saw the lake, came home.", None)]


def test_another_name_does_not_get_novas_meaning() -> None:
    prompt = system_prompt("Luna")
    assert "You are Luna, a digital intelligence" in prompt
    assert "Omniscience" not in prompt


def test_untagged_sentence_keeps_the_previous_emotion() -> None:
    assert split(["[Concerned] Oh no. That sounds hard."]) == [
        Sentence("Oh no.", "Concerned"),
        Sentence("That sounds hard.", "Concerned"),
    ]


def test_no_tags_at_all_gives_no_emotion() -> None:
    assert split(["Hi! I'm here."]) == [Sentence("Hi!", None), Sentence("I'm here.", None)]


def test_drops_actions_markdown_emoji_and_unknown_tags() -> None:
    assert split(["[laughs] *smiles* **Sure** thing \U0001f60a [Happy] - Let's go!"]) == [
        Sentence("Sure thing", None),
        Sentence("Let's go!", "Amused"),
    ]


def test_a_new_tag_starts_a_new_sentence_even_without_punctuation() -> None:
    assert split(["[Amused] that's funny [Curious] tell me more"]) == [
        Sentence("that's funny", "Amused"),
        Sentence("tell me more", "Curious"),
    ]


def test_does_not_split_numbers() -> None:
    assert split(["[Focused] It costs 3.50 today."]) == [Sentence("It costs 3.50 today.", "Focused")]


def test_normalize_emotion_accepts_case_and_common_synonyms() -> None:
    assert normalize_emotion("amused") == "Amused"
    assert normalize_emotion(" Happy ") == "Amused"
    assert normalize_emotion("laughs") is None


def test_system_prompt_names_her_and_lists_every_emotion() -> None:
    prompt = system_prompt("NOVA")
    assert "You are NOVA (Neural Omniscience & Virtual Ascension)" in prompt
    assert "not an assistant" in prompt
    assert all(name in prompt for name in EMOTIONS)


# --- Ollama client ----------------------------------------------------------------------------


def ollama_transport(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


def ndjson(*chunks: dict) -> bytes:
    return b"".join(json.dumps(c).encode() + b"\n" for c in chunks)


async def test_ollama_streams_reply_text() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        assert body["model"] == "llama3.2" and body["stream"] is True
        assert body["think"] is False  # reasoning before answering is off for conversation
        return httpx.Response(
            200,
            content=ndjson(
                {"message": {"role": "assistant", "content": "[Amused] Hi"}, "done": False},
                {"message": {"role": "assistant", "content": " there!"}, "done": False},
                {"message": {"role": "assistant", "content": ""}, "done": True},
            ),
        )

    brain = OllamaBrain("http://ollama.test", "llama3.2", transport=ollama_transport(handler))
    pieces = [p async for p in brain.stream_reply([ChatMessage(role="user", content="hello")])]
    assert "".join(pieces) == "[Amused] Hi there!"


async def test_ollama_can_let_a_model_think_but_never_speaks_the_reasoning() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["think"] is True
        return httpx.Response(
            200,
            content=ndjson(
                {"message": {"role": "assistant", "content": "", "thinking": "The user said hello..."}, "done": False},
                {"message": {"role": "assistant", "content": "[Amused] Hello!"}, "done": False},
                {"message": {"role": "assistant", "content": ""}, "done": True},
            ),
        )

    brain = OllamaBrain("http://ollama.test", "qwen3.5:4b", think=True, transport=ollama_transport(handler))
    pieces = [p async for p in brain.stream_reply([ChatMessage(role="user", content="hello")])]
    assert "".join(pieces) == "[Amused] Hello!"


def test_thinking_is_off_unless_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings().ollama_think is False
    monkeypatch.setenv("OLLAMA_THINK", "true")
    assert Settings.from_env().ollama_think is True


async def test_ollama_not_running_is_a_friendly_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    brain = OllamaBrain("http://ollama.test", "llama3.2", transport=ollama_transport(handler))
    with pytest.raises(BrainError, match="ollama serve"):
        _ = [p async for p in brain.stream_reply([ChatMessage(role="user", content="hello")])]
    status = await brain.check()
    assert status.state == "unavailable"


async def test_ollama_reports_an_error_in_the_stream() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=ndjson({"error": "model runner crashed"}))

    brain = OllamaBrain("http://ollama.test", "llama3.2", transport=ollama_transport(handler))
    with pytest.raises(BrainError, match="model runner crashed"):
        _ = [p async for p in brain.stream_reply([ChatMessage(role="user", content="hello")])]


@pytest.mark.parametrize(
    ("wanted", "installed", "state"),
    [
        ("llama3.2", ["llama3.2:latest", "deepseek-r1:8b"], "ready"),
        ("llama3.2:3b", ["llama3.2:latest"], "model_missing"),
        ("llama3.2", ["deepseek-r1:8b"], "model_missing"),
    ],
)
async def test_ollama_check_finds_the_model(wanted: str, installed: list[str], state: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": n} for n in installed]})

    status = await OllamaBrain("http://ollama.test", wanted, transport=ollama_transport(handler)).check()
    assert status.state == state
    if state == "model_missing":
        assert f"ollama pull {wanted}" in (status.detail or "")


# --- /ws/chat ---------------------------------------------------------------------------------


class FakeBrain:
    """Replies with canned chunks, or raises if told to fail."""

    def __init__(self, chunks: list[str] | None = None, fail: str | None = None, state: str = "ready") -> None:
        self.chunks = chunks or []
        self.fail = fail
        self.state = state
        self.seen: list[list[ChatMessage]] = []

    async def check(self) -> BrainStatus:
        return BrainStatus(state=self.state, model="fake", detail=None if self.state == "ready" else "not ready")  # type: ignore[arg-type]

    async def stream_reply(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        self.seen.append(messages)
        if self.fail:
            raise BrainError(self.fail)
        for chunk in self.chunks:
            yield chunk


def chat_client(brain: FakeBrain, voice: FakeVoice | None = None, hearing: FakeHearing | None = None) -> TestClient:
    app = create_app(
        Settings(companion_name="NOVA"),
        vision_factory=FakeVision,
        brain_factory=lambda _: brain,
        voice_factory=lambda _: voice or FakeVoice(state="disabled"),
        hearing_factory=lambda _: hearing or FakeHearing(state="disabled"),
    )
    return TestClient(app)


def test_chat_streams_sentences_with_emotions() -> None:
    brain = FakeBrain(chunks=["[Excited] Hi", " there! [Curious] How", " are you?"])
    with chat_client(brain) as client, client.websocket_connect("/ws/chat") as ws:
        assert ws.receive_json() == {
            "type": "status",
            "status": {"state": "ready", "model": "fake", "detail": None},
            "companion": "NOVA",
            "voice": {"state": "disabled", "voice": "fake", "detail": None},
            "hearing": {"state": "disabled", "model": "fake", "detail": None},
        }
        ws.send_text(json.dumps({"type": "user_message", "text": "hello"}))
        assert ws.receive_json() == {"type": "thinking", "mode": None}
        assert ws.receive_json() == {"type": "sentence", "index": 0, "text": "Hi there!", "emotion": "Excited", "tone": None}
        assert ws.receive_json() == {"type": "sentence", "index": 1, "text": "How are you?", "emotion": "Curious", "tone": None}
        assert ws.receive_json() == {"type": "done", "text": "Hi there! How are you?"}

        # The second message sees the first exchange, with her own tags.
        ws.send_text(json.dumps({"type": "user_message", "text": "good"}))
        while ws.receive_json()["type"] != "done":
            pass
    history = brain.seen[1]
    assert history[0].role == "system" and "You are NOVA" in history[0].content
    assert [(m.role, m.content) for m in history[1:]] == [
        ("user", "hello"),
        ("assistant", "[Excited] Hi there! [Curious] How are you?"),
        ("user", "good"),
    ]


def test_chat_reports_model_failure_and_rechecks_status() -> None:
    brain = FakeBrain(fail="Ollama isn't running.", state="unavailable")
    with chat_client(brain) as client, client.websocket_connect("/ws/chat") as ws:
        assert ws.receive_json()["status"]["state"] == "unavailable"
        ws.send_text(json.dumps({"type": "user_message", "text": "hello"}))
        assert ws.receive_json() == {"type": "thinking", "mode": None}
        assert ws.receive_json() == {"type": "error", "detail": "Ollama isn't running."}
        assert ws.receive_json()["type"] == "status"
    assert brain.seen  # it did try


def test_chat_rejects_an_empty_message_and_keeps_going() -> None:
    brain = FakeBrain(chunks=["[Amused] Yes!"])
    with chat_client(brain) as client, client.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        for empty in ("", "   "):
            ws.send_text(json.dumps({"type": "user_message", "text": empty}))
            assert ws.receive_json()["type"] == "error"
        ws.send_text(json.dumps({"type": "user_message", "text": "still there?"}))
        assert ws.receive_json() == {"type": "thinking", "mode": None}
        assert ws.receive_json()["text"] == "Yes!"


def test_chat_rechecks_status_on_request() -> None:
    brain = FakeBrain(state="unavailable")
    with chat_client(brain) as client, client.websocket_connect("/ws/chat") as ws:
        assert ws.receive_json()["status"]["state"] == "unavailable"
        brain.state = "ready"  # e.g. the user opened the Ollama app
        ws.send_text(json.dumps({"type": "check_status"}))
        assert ws.receive_json()["status"]["state"] == "ready"


def test_chat_empty_reply_is_an_error_not_silence() -> None:
    brain = FakeBrain(chunks=["*nods*"])
    with chat_client(brain) as client, client.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "user_message", "text": "hi"}))
        assert ws.receive_json() == {"type": "thinking", "mode": None}
        assert ws.receive_json()["type"] == "error"
