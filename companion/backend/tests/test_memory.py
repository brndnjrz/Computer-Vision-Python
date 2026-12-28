"""Phase 7: her long-term memory. Saving, forgetting, her own review, recall, and the chat wiring."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from chat.brain import ChatMessage
from chat.session import ChatSession
from main import create_app
from memory.asked import remember_request, third_person
from memory.keeper import MemoryKeeper
from memory.recall import day_name, recall
from memory.review import grounded, parse_facts, review_facts, summarize
from memory.store import MemoryStore
from memory.words import content_words, similar
from settings import Settings
from tests.test_api import FakeVision
from tests.test_chat import FakeBrain, FakeHearing, FakeVoice

DAY = 86400.0


class Clock:
    def __init__(self, start: float = 1_800_000_000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t


def store(clock: Clock | None = None) -> MemoryStore:
    return MemoryStore(Path(":memory:"), clock=clock or Clock())


class ScriptedBrain(FakeBrain):
    """Answers her review with `facts`, her diary with `summary`, and chat with `chunks`."""

    def __init__(self, chunks: list[str], facts: str = "NONE", summary: str = "You talked about things.") -> None:
        super().__init__(chunks=chunks)
        self.facts = facts
        self.summary = summary

    async def stream_reply(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        self.seen.append(messages)
        system = messages[0].content
        if "notebook about the user" in system:
            yield self.facts
        elif "diary" in system:
            yield self.summary
        else:
            for chunk in self.chunks:
                yield chunk


# --- the notebook ------------------------------------------------------------------------------


def test_store_adds_lists_replaces_and_forgets(tmp_path: Path) -> None:
    clock = Clock()
    notebook = MemoryStore(tmp_path / "data" / "memory.sqlite3", clock=clock)
    first = notebook.add("fact", "Their sister is called Ana.", "asked", pinned=True)
    clock.t += 10
    notebook.add("conversation", "You talked about jazz.", "noticed")
    assert [m.text for m in notebook.all()] == ["You talked about jazz.", "Their sister is called Ana."]
    assert [m.kind for m in notebook.all("fact")] == ["fact"]
    assert notebook.replace(first.id, "Their sister is called Anna.").text == "Their sister is called Anna."
    assert notebook.latest_conversation().text == "You talked about jazz."
    notebook.close()
    reopened = MemoryStore(tmp_path / "data" / "memory.sqlite3")  # it lasts across restarts
    assert len(reopened.all()) == 2
    assert reopened.delete(first.id) and not reopened.delete(first.id)
    assert reopened.clear() == 1 and reopened.all() == []


# --- "remember that..." ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, fact",
    [
        ("remember that my sister's name is Ana", "Their sister's name is Ana."),
        ("Please remember I'm allergic to peanuts", "They're allergic to peanuts."),
        ("hey nova, don't forget my exam is on Friday", "Their exam is on Friday."),
        ("Can you remember that I am learning guitar", "They are learning guitar."),
        ("Remember this: our dog is called Biscuit", "Their dog is called Biscuit."),
        ("keep in mind that I was born in Texas", "They were born in Texas."),
    ],
)
def test_remember_requests(text: str, fact: str) -> None:
    assert remember_request(text) == fact


@pytest.mark.parametrize(
    "text",
    ["do you remember my name?", "remember when we talked about jazz", "remember me", "I remember my first car",
     "remember it", "what's up"],
)
def test_not_remember_requests(text: str) -> None:
    assert remember_request(text) is None


def test_third_person() -> None:
    assert third_person("I'll visit my mom") == "They'll visit their mom."


# --- her own review ----------------------------------------------------------------------------


def test_parse_and_ground_facts() -> None:
    assert parse_facts("NEW: Their sister is called Ana.\n- REPLACE #3: They live in Austin.\nNONE\nchatter") == [
        (None, "Their sister is called Ana."),
        (3, "They live in Austin."),
    ]
    said = content_words("my sister's name is Ana and I have an exam on friday")
    assert grounded("Their sister is called Ana.", said)
    assert grounded("They have an exam on Friday, January 8.", said)
    assert not grounded("They love hiking in the mountains.", said)


def conversation(*pairs: tuple[str, str]) -> list[ChatMessage]:
    messages = []
    for user, her in pairs:
        messages += [ChatMessage(role="user", content=user), ChatMessage(role="assistant", content=f"[Curious] {her}")]
    return messages


async def test_review_saves_grounded_new_facts_and_replaces_changed_ones() -> None:
    notebook = store()
    old = notebook.add("fact", "They live in Boston.", "noticed")
    notebook.add("fact", "Their sister is called Ana.", "asked", pinned=True)
    brain = ScriptedBrain(
        chunks=[],
        facts=(
            "NEW: They are learning the guitar.\n"
            f"REPLACE {old.id}: They live in Austin now.\n"
            "NEW: Their sister is named Ana.\n"  # already known
            "NEW: They love hiking in the mountains."  # never said
        ),
    )
    messages = conversation(("I just moved to Austin and I'm learning guitar", "How exciting!"))
    result = await review_facts(brain, notebook, "NOVA", messages, date(2027, 1, 4))
    assert [m.text for m in result.added] == ["They are learning the guitar."]
    assert notebook.get(old.id).text == "They live in Austin now."
    assert "They love hiking in the mountains." in result.dropped
    prompt = brain.seen[0]
    assert "Monday, January 4, 2027" in prompt[0].content
    assert f"#{old.id} They live in Boston." in prompt[1].content and "User: I just moved" in prompt[1].content
    assert "[Curious]" not in prompt[1].content


async def test_nothing_to_review_without_your_words() -> None:
    brain = ScriptedBrain(chunks=[], facts="NEW: They like tea.")
    greeting = [ChatMessage(role="user", content="(No message: the user just came back...)")]
    assert (await review_facts(brain, store(), "NOVA", greeting, date.today())).added == []
    assert brain.seen == []


async def test_summary_only_for_a_real_conversation() -> None:
    brain = ScriptedBrain(chunks=[], summary="their new job and a trip to Japan")
    assert await summarize(brain, "NOVA", conversation(("hi", "Hey!"))) is None
    talk = conversation(("I started a new job at a bakery this week", "Nice!"), ("and I'm going to Japan in May", "Wow."))
    assert await summarize(brain, "NOVA", talk) == "You talked about their new job and a trip to Japan."
    brain.summary = "You talked about your new job and your trip, which you're excited about, and that you are tired."
    assert await summarize(brain, "NOVA", talk) == (
        "You talked about their new job and their trip, which they're excited about, and that they are tired."
    )


async def test_keeper_reviews_only_whats_new_and_keeps_one_summary_per_conversation() -> None:
    notebook = store()
    brain = ScriptedBrain(chunks=[], facts="NEW: They work at a bakery.", summary="You talked about the bakery job.")
    session = ChatSession(brain, "NOVA")
    session.log += conversation(("I work at a bakery, I started this week and I love it so far", "Lovely."))
    keeper = MemoryKeeper(notebook, brain, "NOVA")
    assert await keeper.review(session)
    assert not await keeper.review(session)  # nothing new
    brain.summary = "You talked about the bakery job and croissants."
    session.log += conversation(("we make croissants every single morning at five", "Early!"))
    assert await keeper.review(session)
    assert [m.text for m in notebook.all("conversation")] == ["You talked about the bakery job and croissants."]
    assert [m.text for m in notebook.all("fact")] == ["They work at a bakery."]


# --- recall ------------------------------------------------------------------------------------


def test_recall_picks_what_fits_and_the_last_conversation() -> None:
    clock = Clock()
    notebook = store(clock)
    notebook.add("fact", "Their name is Sam.", "noticed")
    notebook.add("fact", "Their sister is called Ana.", "asked", pinned=True)
    for i in range(10):
        notebook.add("fact", f"They like band number {i}.", "noticed")
    notebook.add("conversation", "You talked about their exam.", "noticed")
    clock.t += DAY
    first = recall(notebook, "how is my sister?", first=True)
    assert first.text is not None
    assert "Their name is Sam." in first.text and "Their sister is called Ana." in first.text
    assert first.text.count("\n- ") == 6
    assert "The last time you talked (yesterday): You talked about their exam." in first.text
    later = recall(notebook, "how is my sister?", first=False)
    assert "last time" not in (later.text or "")


def test_recall_with_an_empty_notebook() -> None:
    assert recall(store(), "hello", first=True).text is None


def test_day_names() -> None:
    from datetime import datetime

    today = date(2027, 1, 4)
    assert day_name(datetime(2027, 1, 4, 9), today) == "earlier today"
    assert day_name(datetime(2027, 1, 3, 9), today) == "yesterday"
    assert day_name(datetime(2027, 1, 1, 9), today) == "3 days ago, Friday"
    assert day_name(datetime(2026, 12, 20, 9), today) == "December 20"


def test_similar() -> None:
    assert similar("Their sister is called Ana.", "Their sister is named Ana")
    assert not similar("Their sister is called Ana.", "Their brother is called Leo.")


# --- the app -----------------------------------------------------------------------------------


def client(brain: FakeBrain, notebook: MemoryStore | None, **settings) -> TestClient:  # noqa: ANN003
    app = create_app(
        Settings(companion_name="NOVA", **settings),
        vision_factory=FakeVision,
        brain_factory=lambda _: brain,
        vision_brain_factory=lambda _: None,
        voice_factory=lambda _: FakeVoice(state="disabled"),
        hearing_factory=lambda _: FakeHearing(state="disabled"),
        memory_factory=lambda _: notebook,
    )
    return TestClient(app)


def say(ws, text: str) -> None:  # noqa: ANN001
    ws.send_text(json.dumps({"type": "user_message", "text": text}))
    while ws.receive_json()["type"] not in ("done", "error"):
        pass


def test_memories_api_lists_and_forgets() -> None:
    notebook = store()
    kept = notebook.add("fact", "Their sister is called Ana.", "asked", pinned=True)
    notebook.add("conversation", "You talked about jazz.", "noticed")
    with client(FakeBrain(chunks=["ok"]), notebook) as app:
        body = app.get("/api/memories").json()
        assert body["enabled"] is True
        assert [m["text"] for m in body["memories"]] == ["You talked about jazz.", "Their sister is called Ana."]
        assert body["memories"][1]["pinned"] is True and body["memories"][1]["source"] == "asked"
        assert app.delete(f"/api/memories/{kept.id}").json() == {"deleted": 1}
        assert app.delete(f"/api/memories/{kept.id}").status_code == 404
        assert app.delete("/api/memories").json() == {"deleted": 1}
        assert app.get("/api/memories").json()["memories"] == []


def test_memories_api_when_memory_is_off() -> None:
    with client(FakeBrain(chunks=["ok"]), None) as app:
        assert app.get("/api/memories").json() == {"enabled": False, "memories": [], "profile": None}
        assert app.delete("/api/memories/1").status_code == 404
        assert app.delete("/api/memories").json() == {"deleted": 0}


def test_asking_her_to_remember_saves_it_and_she_knows() -> None:
    notebook = store()
    brain = ScriptedBrain(chunks=["[Amused] Got it, Ana it is."])
    with client(brain, notebook) as app, app.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        say(ws, "remember that my sister's name is Ana")
        say(ws, "Remember my sister's name is Ana")  # said again: no duplicate
        [fact] = notebook.all("fact")
    assert fact.text == "Their sister's name is Ana." and fact.pinned and fact.source == "asked"
    sent = brain.seen[0][-1].content
    assert "you just saved this to your long-term memory, as they asked: Their sister's name is Ana." in sent


def test_she_recalls_memories_and_last_time_in_a_new_conversation() -> None:
    clock = Clock()
    notebook = store(clock)
    notebook.add("fact", "Their sister is called Ana.", "asked", pinned=True)
    notebook.add("conversation", "You talked about their exam on Friday.", "noticed")
    clock.t += DAY
    brain = ScriptedBrain(chunks=["[Curious] How did the exam go?"])
    with client(brain, notebook) as app, app.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        say(ws, "hey")
        say(ws, "not much")
        assert notebook.all("fact")[0].last_used_at is not None
    first, second = brain.seen[0][0].content, brain.seen[1][0].content
    assert "Their sister is called Ana." in first and "The last time you talked (yesterday)" in first
    assert "Their sister is called Ana." in second and "last time" not in second


def test_closing_the_app_reviews_the_conversation() -> None:
    notebook = store()
    brain = ScriptedBrain(
        chunks=["[Excited] Congratulations!"],
        facts="NEW: They started a new job at a bakery.",
        summary="You talked about their new job at a bakery.",
    )
    with client(brain, notebook) as app:
        with app.websocket_connect("/ws/chat") as ws:
            ws.receive_json()
            say(ws, "I started a new job at a bakery this week and I really love it")
        deadline = time.monotonic() + 2
        while len(notebook.all()) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert [m.text for m in notebook.all("fact")] == ["They started a new job at a bakery."]
        assert [m.text for m in notebook.all("conversation")] == ["You talked about their new job at a bakery."]


def test_a_quiet_spell_triggers_a_review() -> None:
    notebook = store()
    brain = ScriptedBrain(chunks=["[Calm] Nice."], facts="NEW: They have a cat named Miso.")
    with client(brain, notebook, memory_review_after_s=0.05) as app, app.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        say(ws, "my cat Miso knocked over a plant today")
        deadline = time.monotonic() + 2
        while not notebook.all("fact") and time.monotonic() < deadline:
            time.sleep(0.02)
        assert [m.text for m in notebook.all("fact")] == ["They have a cat named Miso."]


def test_with_memory_off_she_says_so_when_asked_to_remember() -> None:
    brain = ScriptedBrain(chunks=["[Concerned] I can't keep that."])
    with client(brain, None) as app, app.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        say(ws, "remember that my sister's name is Ana")
    assert "your memory is switched off" in brain.seen[0][-1].content


# --- the last half hour ------------------------------------------------------------------------


def test_the_last_half_hour() -> None:
    from protocol import Box, CueEvent, GestureEvent, ObjectState, VisionStatus, VisionUpdate
    from scene import SceneState

    clock = Clock(0.0)
    scene = SceneState(clock)
    running = VisionStatus(state="running")
    scene.observe(VisionUpdate(status=running, cues=[CueEvent(id=1, name="arrived", value=1)]))
    clock.t = 60
    scene.observe(VisionUpdate(status=running, events=[GestureEvent(id=1, name="wave", handedness="Right")]))
    scene.observe(VisionUpdate(status=running, events=[GestureEvent(id=2, name="wave", handedness="Right")]))
    scene.observe(VisionUpdate(status=running, cues=[CueEvent(id=2, name="looked_away", value=1)]))
    cup = ObjectState(id=4, label="cup", score=0.9, box=Box(x=0.5, y=0.5, w=0.2, h=0.2), held_by="Left")
    clock.t = 120
    scene.observe(VisionUpdate(status=running, objects=[cup]))
    scene.observe(VisionUpdate(status=running, objects=[cup]))  # still holding it: one moment
    clock.t = 150
    scene.showed("cup", "It says Best Mom Ever, which is very sweet.")
    clock.t = 180
    assert scene.recent_past() == (
        "In the last half hour, oldest first: 3 minutes ago they sat down in front of you; "
        "2 minutes ago they waved at you (2 times); a minute ago they picked up a cup; "
        '30 seconds ago they showed you a cup up close, and you said: "It says Best Mom Ever, which is very sweet."'
        "."
    )
    clock.t = 3000
    assert scene.recent_past() is None  # older than half an hour


def test_a_question_about_the_recent_past_gets_the_timeline() -> None:
    from protocol import GestureEvent, VisionStatus, VisionUpdate

    brain = ScriptedBrain(chunks=["[Amused] You did, a minute ago."])
    with client(brain, None) as app:
        vision = FakeVision.instances[-1]
        vision.publish(VisionUpdate(status=VisionStatus(state="running"), events=[GestureEvent(id=1, name="wave", handedness="Right")]))
        with app.websocket_connect("/ws/chat") as ws:
            ws.receive_json()
            say(ws, "hello there")
            say(ws, "did I just wave at you?")
    assert "In the last half hour" not in brain.seen[0][-1].content
    assert "they waved at you" in brain.seen[1][-1].content


def test_remember_that_pins_the_date() -> None:
    from datetime import datetime

    notebook = store(Clock(datetime(2026, 12, 27, 12).timestamp()))
    brain = ScriptedBrain(chunks=["[Calm] Noted."])
    with client(brain, notebook) as app, app.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        say(ws, "remember that my interview is on Tuesday")
        assert [m.text for m in notebook.all("fact")] == ["Their interview is on Tuesday, December 29."]
