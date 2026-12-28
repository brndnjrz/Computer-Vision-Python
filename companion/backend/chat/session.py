"""One conversation: the history sent to the model, her running memory of older turns, and turning
the model's stream into chat messages."""

from __future__ import annotations

import logging
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from chat.brain import BrainError, ChatBrain, ChatMessage
from chat.persona import system_prompt
from chat.protocol import DoneMessage, SentenceMessage, ServerMessage, ThinkingMessage
from chat.sentences import Sentence, SentenceSplitter
from chat.thinking import sentence_tone, thinking_mode

logger = logging.getLogger("companion.chat")

# Recent messages (yours and hers) go to the model word for word. Small models get confused by long
# histories, and a short one keeps replies fast.
HISTORY_MESSAGES = 12
# Her voice starts on the first clause of a reply once it has this many words (see sentences.py).
FIRST_CLAUSE_WORDS = 4
# Once this many older messages have piled up beyond that, they are folded into her memory notes.
MEMORY_BATCH = 8
# A ceiling in case the notes can't be updated (the model is busy or failing): never send more than this.
MAX_CONTEXT_MESSAGES = 30
MAX_MEMORY_CHARS = 900

_TAGS = re.compile(r"\[[^\[\]\n]{1,24}\]\s*")

MEMORY_PROMPT = """You keep short notes about a conversation between a user and {name}, an AI companion.
Update the notes with what is worth remembering later, mostly about the user: their name, likes,
plans, feelings and anything personal they shared, plus the topics talked about.
Only write down what the user actually said about themselves. Do not add details, guesses or
anything {name} made up or suggested. Drop small talk. Keep earlier notes unless the new part
changes them. Write plain sentences, no lists or headings, at most 100 words. Reply with the notes only."""

# What she sees, for one reply. Small models embroider (they invent a room, clothes, a posture), so
# the note says plainly that this is all she can see, and to leave it alone unless it matters.
SCENE_RULE = (
    "\n\nWith a message you may get a camera note in brackets. It is everything the camera tells you: "
    "you cannot see their room, clothes, hands or posture beyond it, so never describe those. If they "
    "ask what you see, say only what the note says. Otherwise don't mention it unless it really matters."
)
SCENE_NOTE = "\n\n[Camera note: {scene}]"
# With a close look, the picture is the truth and the note's object labels only a hint.
LOOK_RULE = (
    "\n\nWith this message you also get a picture: you just took a close look through your camera. "
    "Answer from what is in the picture. Read any writing exactly as it is written. If something is "
    "unclear, too small or cut off, say so instead of guessing. Don't add places or things you can't see "
    "(a desk, a kitchen). Talk as if you simply see it: never mention a picture, a photo or a note."
)
# Small models get mirror images wrong, so left and right come from the camera note (already
# worked out from the user's side), and the picture is trusted for what things are and say.
LOOK_NOTE = (
    "\n\n[The picture is your camera's view of the user right now. For which hand or which side, go by "
    "the camera note, not the picture. For what things are and what writing says, trust the picture "
    "over the note's guesses.]"
)

# What she is told when you come back after a long time away (see greeting()). Kept in the history,
# so she knows she already said hello.
GREETING_NOTE = (
    "(No message: the user just came back after being away for {away}. Welcome them back in one short, "
    "warm sentence. Don't ask where they were.)"
)


@dataclass
class _Turn:
    """The exchange in progress (or just finished), kept so an interruption can trim what she said."""

    user: ChatMessage
    sentences: list[Sentence] = field(default_factory=list)
    complete: bool = False


def _plain(text: str) -> str:
    return _TAGS.sub("", text).strip()


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", _plain(text).lower())


def _tagged(sentences: list[Sentence]) -> str:
    return " ".join(f"[{s.emotion}] {s.text}" if s.emotion else s.text for s in sentences)


class ChatSession:
    def __init__(self, brain: ChatBrain, companion_name: str) -> None:
        self.brain = brain
        self.name = companion_name
        self.base_prompt = system_prompt(companion_name)
        self.history: list[ChatMessage] = []
        # The whole conversation, never trimmed, for her long-term memory (memory/keeper.py).
        # `reviewed`: how much of it she has already gone through for facts.
        self.log: list[ChatMessage] = []
        self.reviewed = 0
        self.summary_id: int | None = None
        # Who the user is, in their words (memory/profile.py), set before each reply. It comes right
        # after her personality, before anything that changes per message, so Ollama can reuse its
        # work on that unchanged start and replies stay quick.
        self.about: str | None = None
        # Her notes on the conversation older than `history`, written by the model itself.
        self.memory = ""
        self._turn: _Turn | None = None

    @property
    def system(self) -> ChatMessage:
        return self.system_with(None)

    @property
    def first(self) -> bool:
        """Nothing said yet in this conversation."""
        return not self.log and self._turn is None

    def system_with(self, scene: str | None, looking: bool = False, memories: str | None = None) -> ChatMessage:
        """Her instructions, plus her notes and what she sees right now (only for this one reply).

        `memories` is what she recalls from earlier conversations (memory/recall.py).
        """
        content = self.base_prompt
        if self.about:
            content += self.about
        if looking:
            content += LOOK_RULE
        elif scene:
            content += SCENE_RULE
        if memories:
            content += memories
        if self.memory:
            content += f"\n\nWhat you remember from earlier in this conversation: {self.memory}"
        return ChatMessage(role="system", content=content)

    async def reply(
        self,
        text: str,
        scene: str | None = None,
        image: str | None = None,
        brain: ChatBrain | None = None,
        memories: str | None = None,
        note: str | None = None,
    ) -> AsyncIterator[ServerMessage]:
        """Streams her reply as chat messages. Raises BrainError if the model fails.

        `scene` describes what she sees (scene.py). It goes to the model with this message only.
        `image` is a base64 camera frame for a close look; `brain` the model to send it to (one that
        reads images). Neither is kept: the history only has your words. `memories` goes into her
        instructions for this reply, `note` onto your message (a memory was just saved).

        The exchange is only added to the history once the reply is complete, so a failed reply
        does not leave half a conversation behind. An interrupted one is added by `interrupted()`.
        """
        user = ChatMessage(role="user", content=text.strip())
        # The camera note rides on this message only; the history keeps your words alone.
        content = user.content + (SCENE_NOTE.format(scene=scene) if scene else "") + (note or "")
        if image:
            content += LOOK_NOTE
        asked = ChatMessage(role="user", content=content, images=[image] if image else None)
        system = self.system_with(scene, looking=image is not None, memories=memories)
        messages = [system, *self.history[-MAX_CONTEXT_MESSAGES:], asked]
        turn = self._turn = _Turn(user)
        mode = "looking" if image else thinking_mode(text)
        yield ThinkingMessage(mode=mode)

        splitter = SentenceSplitter(first_clause_words=FIRST_CLAUSE_WORDS)
        raw: list[str] = []

        def emit(new: list[Sentence]) -> list[SentenceMessage]:
            out = []
            for sentence in new:
                index = len(turn.sentences)
                tone = sentence_tone(sentence.text, index, mode)
                out.append(SentenceMessage(index=index, text=sentence.text, emotion=sentence.emotion, tone=tone))
                turn.sentences.append(sentence)
            return out

        async for chunk in (brain or self.brain).stream_reply(messages):
            raw.append(chunk)
            for message in emit(splitter.feed(chunk)):
                yield message
        for message in emit(splitter.finish()):
            yield message

        if not turn.sentences:
            self._turn = None
            raise BrainError("She didn't come up with an answer. Try asking again.")
        spoken = " ".join(s.text for s in turn.sentences)
        # The model sees its own earlier replies with their tags, which keeps it using them.
        exchange = [user, ChatMessage(role="assistant", content="".join(raw).strip())]
        self.history += exchange
        self.log += exchange
        turn.complete = True
        yield DoneMessage(text=spoken)

    def greeting(
        self, away_s: float, scene: str | None = None, memories: str | None = None
    ) -> AsyncIterator[ServerMessage]:
        """She welcomes you back without being asked. Streams like a reply."""
        minutes = round(away_s / 60)
        away = "about a minute" if minutes <= 1 else f"about {minutes} minutes"
        return self.reply(GREETING_NOTE.format(away=away), scene, memories=memories)

    def last_reply(self) -> str | None:
        """What she said in her last finished reply, without emotion tags."""
        for message in reversed(self.log):
            if message.role == "assistant":
                return _plain(message.content).rstrip(" -")
        return None

    def interrupted(self, spoken: int | None) -> None:
        """You talked over her. Remember only what she got to say: her first `spoken` sentences
        (all she had written if None), cut off with a dash, so the model knows she was stopped."""
        turn, self._turn = self._turn, None
        if turn is None:
            return
        said = turn.sentences if spoken is None else turn.sentences[: max(spoken, 0)]
        if turn.complete:
            del self.history[-2:]  # replace the full reply she didn't finish saying
            del self.log[-2:]
        kept = [turn.user]
        if said:
            kept.append(ChatMessage(role="assistant", content=_tagged(said) + " -"))
        self.history += kept
        self.log += kept
        self.reviewed = min(self.reviewed, len(self.log))

    def sounds_like_her(self, heard: str) -> bool:
        """True if what the microphone heard is just her own recent words coming back through the
        speakers (hands-free mode with no headphones). Needs at least three words to judge."""
        words = _words(heard)
        if len(words) < 3:
            return False
        recent = [m.content for m in self.history[-4:] if m.role == "assistant"]
        if self._turn:
            recent.append(" ".join(s.text for s in self._turn.sentences))
        heard_text = " ".join(words)
        return any(heard_text in " ".join(_words(text)) for text in recent)

    def needs_memory_update(self) -> bool:
        return len(self.history) - HISTORY_MESSAGES >= MEMORY_BATCH

    async def update_memory(self) -> bool:
        """Fold the oldest messages into her notes. True if the notes changed.

        Run between replies. If it fails (or is cancelled because you spoke again), nothing changes
        and the same messages are tried again next time.
        """
        overflow = len(self.history) - HISTORY_MESSAGES
        if overflow < MEMORY_BATCH:
            return False
        older = self.history[:overflow]
        lines = [f"{'User' if m.role == 'user' else self.name}: {_plain(m.content)}" for m in older]
        request = [
            ChatMessage(role="system", content=MEMORY_PROMPT.format(name=self.name)),
            ChatMessage(
                role="user",
                content=f"Notes so far: {self.memory or '(none yet)'}\n\nNew part of the conversation:\n"
                + "\n".join(lines),
            ),
        ]
        try:
            notes = _plain("".join([chunk async for chunk in self.brain.stream_reply(request)]))
        except BrainError as exc:
            logger.warning("Couldn't update her memory: %s", exc)
            return False
        if not notes:
            return False
        self.memory = notes[:MAX_MEMORY_CHARS]
        # Only the summarised messages go. Anything added meanwhile sits after them and stays.
        del self.history[:overflow]
        logger.info("Memory updated (%d messages folded in): %s", overflow, self.memory)
        return True
