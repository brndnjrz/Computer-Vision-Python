"""Hands-free conversation: interrupting her, ignoring noise and her own echo, and her memory notes."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator

from chat.brain import ChatMessage
from chat.session import HISTORY_MESSAGES, MEMORY_BATCH, ChatSession
from tests.test_chat import FakeBrain, chat_client
from tests.test_hearing import FakeHearing


async def run_reply(session: ChatSession, text: str) -> list:
    return [message async for message in session.reply(text)]


class ScriptedBrain(FakeBrain):
    """Replies with canned chunks, except memory requests, which get `notes`."""

    def __init__(self, chunks: list[str], notes: str = "The user is Sam and loves hiking.") -> None:
        super().__init__(chunks=chunks)
        self.notes = notes
        self.memory_requests: list[list[ChatMessage]] = []

    async def stream_reply(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        if "keep short notes" in messages[0].content:
            self.memory_requests.append(messages)
            yield self.notes
            return
        async for chunk in super().stream_reply(messages):
            yield chunk


# --- Interruptions (session) ---------------------------------------------------------------------


async def test_an_interrupted_reply_keeps_only_what_she_said() -> None:
    session = ChatSession(FakeBrain(chunks=["[Excited] One. [Curious] Two. Three."]), "Nova")
    await run_reply(session, "count")
    session.interrupted(spoken=1)
    assert [m.content for m in session.history] == ["count", "[Excited] One. -"]


async def test_interrupted_before_she_said_anything_keeps_your_message() -> None:
    session = ChatSession(FakeBrain(chunks=["[Excited] One."]), "Nova")
    await run_reply(session, "count")
    session.interrupted(spoken=0)
    assert [m.role for m in session.history] == ["user"]


async def test_interrupting_twice_changes_nothing_more() -> None:
    session = ChatSession(FakeBrain(chunks=["[Excited] One. Two."]), "Nova")
    await run_reply(session, "count")
    session.interrupted(spoken=1)
    session.interrupted(spoken=0)
    assert len(session.history) == 2


# --- Her own voice ----------------------------------------------------------------------------


async def test_recognises_her_own_words_coming_back() -> None:
    session = ChatSession(FakeBrain(chunks=["[Amused] Pasta sounds perfect for tonight, honestly."]), "Nova")
    await run_reply(session, "dinner?")
    assert session.sounds_like_her("pasta sounds perfect")
    assert not session.sounds_like_her("I'd rather have tacos tonight")
    assert not session.sounds_like_her("pasta")  # too short to tell


# --- Memory -----------------------------------------------------------------------------------


async def test_older_messages_fold_into_memory_notes() -> None:
    brain = ScriptedBrain(chunks=["[Amused] Nice."])
    session = ChatSession(brain, "Nova")
    turns = (HISTORY_MESSAGES + MEMORY_BATCH) // 2
    for i in range(turns):
        await run_reply(session, f"message {i}")
    assert session.needs_memory_update()
    assert await session.update_memory()
    assert session.memory == "The user is Sam and loves hiking."
    assert len(session.history) == HISTORY_MESSAGES
    assert session.history[0].content == f"message {turns - HISTORY_MESSAGES // 2}"
    # The notes request saw the folded messages as plain text, without emotion tags.
    transcript = brain.memory_requests[0][1].content
    assert "User: message 0" in transcript and "Nova: Nice." in transcript and "[Amused]" not in transcript
    # Her next reply sees the notes.
    await run_reply(session, "remember me?")
    assert "Sam and loves hiking" in brain.seen[-1][0].content


async def test_memory_waits_until_there_is_enough_to_fold() -> None:
    session = ChatSession(ScriptedBrain(chunks=["[Amused] Nice."]), "Nova")
    await run_reply(session, "hi")
    assert not session.needs_memory_update()
    assert not await session.update_memory()


async def test_a_failed_memory_update_keeps_everything() -> None:
    session = ChatSession(FakeBrain(chunks=["[Amused] Nice."]), "Nova")
    for i in range((HISTORY_MESSAGES + MEMORY_BATCH) // 2):
        await run_reply(session, f"message {i}")
    before = list(session.history)
    session.brain = FakeBrain(fail="Ollama is not running")
    assert not await session.update_memory()
    assert session.history == before and session.memory == ""


# --- On the socket ------------------------------------------------------------------------------


class SlowBrain(FakeBrain):
    """While `slow`, writes one sentence and then takes forever, until it is cancelled."""

    def __init__(self) -> None:
        super().__init__(chunks=[])
        self.slow = True
        self.cancelled = False

    async def stream_reply(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        if not self.slow:
            async for chunk in super().stream_reply(messages):
                yield chunk
            return
        self.seen.append(messages)
        yield "[Excited] Let me tell you a long story. "
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        yield "This part never arrives."


def receive_until(ws, kind: str) -> list[dict]:  # noqa: ANN001
    messages = []
    while True:
        messages.append(ws.receive_json())
        if messages[-1]["type"] == kind:
            return messages


def test_talking_over_her_stops_the_reply() -> None:
    brain = SlowBrain()
    with chat_client(brain) as client, client.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "user_message", "text": "tell me a story", "speak": False}))
        receive_until(ws, "sentence")
        ws.send_text(json.dumps({"type": "interrupt", "spoken": 1}))
        assert receive_until(ws, "interrupted")[-1] == {"type": "interrupted"}
        # She can be talked to again straight away.
        brain.slow = False
        brain.chunks = ["[Amused] Okay!"]
        ws.send_text(json.dumps({"type": "user_message", "text": "never mind", "speak": False}))
        assert receive_until(ws, "done")[-1]["text"] == "Okay!"
    assert brain.cancelled
    # The model saw that she was cut off after her first sentence.
    assert [m.content for m in brain.seen[-1][1:]] == [
        "tell me a story",
        "[Excited] Let me tell you a long story. -",
        "never mind",
    ]


def test_hands_free_noise_is_skipped_quietly() -> None:
    brain = FakeBrain(chunks=["[Excited] Hi!"])
    with chat_client(brain, hearing=FakeHearing(heard="")) as client, client.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        audio = base64.b64encode(b"wav bytes").decode()
        ws.send_text(json.dumps({"type": "voice_message", "audio_base64": audio, "mime": "audio/wav", "hands_free": True}))
        assert ws.receive_json() == {"type": "not_heard"}
    assert brain.seen == []


def test_hands_free_ignores_her_own_voice() -> None:
    brain = FakeBrain(chunks=["[Amused] Pasta sounds perfect for tonight."])
    hearing = FakeHearing(heard="Pasta sounds perfect for tonight.")
    with chat_client(brain, hearing=hearing) as client, client.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "user_message", "text": "dinner?", "speak": False}))
        receive_until(ws, "done")
        audio = base64.b64encode(b"wav bytes").decode()
        ws.send_text(json.dumps({"type": "voice_message", "audio_base64": audio, "mime": "audio/wav", "hands_free": True}))
        assert ws.receive_json() == {"type": "not_heard"}
    assert len(brain.seen) == 1


def test_memory_updates_in_the_background_between_replies() -> None:
    brain = ScriptedBrain(chunks=["[Amused] Nice."])
    with chat_client(brain) as client, client.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        for i in range((HISTORY_MESSAGES + MEMORY_BATCH) // 2 + 1):
            ws.send_text(json.dumps({"type": "user_message", "text": f"message {i}", "speak": False}))
            receive_until(ws, "done")
    assert brain.memory_requests, "her notes should have been updated"
    assert any("Sam and loves hiking" in seen[0].content for seen in brain.seen)


def test_a_negative_sentence_count_is_refused() -> None:
    with chat_client(FakeBrain(chunks=["Hi."])) as client, client.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "interrupt", "spoken": -1}))
        assert ws.receive_json()["type"] == "error"

