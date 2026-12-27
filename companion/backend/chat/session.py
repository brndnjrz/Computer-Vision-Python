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
        # Her notes on the conversation older than `history`, written by the model itself.
        self.memory = ""
        self._turn: _Turn | None = None

    @property
    def system(self) -> ChatMessage:
        if not self.memory:
            return ChatMessage(role="system", content=self.base_prompt)
        return ChatMessage(
            role="system",
            content=f"{self.base_prompt}\n\nWhat you remember from earlier in this conversation: {self.memory}",
        )

    async def reply(self, text: str) -> AsyncIterator[ServerMessage]:
        """Streams her reply as chat messages. Raises BrainError if the model fails.

        The exchange is only added to the history once the reply is complete, so a failed reply
        does not leave half a conversation behind. An interrupted one is added by `interrupted()`.
        """
        user = ChatMessage(role="user", content=text.strip())
        messages = [self.system, *self.history[-MAX_CONTEXT_MESSAGES:], user]
        turn = self._turn = _Turn(user)
        yield ThinkingMessage()

        splitter = SentenceSplitter(first_clause_words=FIRST_CLAUSE_WORDS)
        raw: list[str] = []

        def emit(new: list[Sentence]) -> list[SentenceMessage]:
            out = []
            for sentence in new:
                out.append(SentenceMessage(index=len(turn.sentences), text=sentence.text, emotion=sentence.emotion))
                turn.sentences.append(sentence)
            return out

        async for chunk in self.brain.stream_reply(messages):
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
        self.history += [user, ChatMessage(role="assistant", content="".join(raw).strip())]
        turn.complete = True
        yield DoneMessage(text=spoken)

    def interrupted(self, spoken: int | None) -> None:
        """You talked over her. Remember only what she got to say: her first `spoken` sentences
        (all she had written if None), cut off with a dash, so the model knows she was stopped."""
        turn, self._turn = self._turn, None
        if turn is None:
            return
        said = turn.sentences if spoken is None else turn.sentences[: max(spoken, 0)]
        if turn.complete:
            del self.history[-2:]  # replace the full reply she didn't finish saying
        self.history.append(turn.user)
        if said:
            self.history.append(ChatMessage(role="assistant", content=_tagged(said) + " -"))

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
