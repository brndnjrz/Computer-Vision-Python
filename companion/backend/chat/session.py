"""One conversation: the history sent to the model, and turning its stream into chat messages."""

from __future__ import annotations

from collections.abc import AsyncIterator

from chat.brain import BrainError, ChatBrain, ChatMessage
from chat.persona import system_prompt
from chat.protocol import DoneMessage, SentenceMessage, ServerMessage, ThinkingMessage
from chat.sentences import Sentence, SentenceSplitter

# How many past messages (yours and hers) the model sees. Small models get confused by long
# histories, and a short one keeps replies fast. Longer memory is Phase 3d.
HISTORY_MESSAGES = 12


class ChatSession:
    def __init__(self, brain: ChatBrain, companion_name: str) -> None:
        self.brain = brain
        self.system = ChatMessage(role="system", content=system_prompt(companion_name))
        self.history: list[ChatMessage] = []

    async def reply(self, text: str) -> AsyncIterator[ServerMessage]:
        """Streams her reply as chat messages. Raises BrainError if the model fails.

        The exchange is only added to the history once the reply is complete, so a failed reply
        does not leave half a conversation behind.
        """
        user = ChatMessage(role="user", content=text.strip())
        messages = [self.system, *self.history[-HISTORY_MESSAGES:], user]
        yield ThinkingMessage()

        splitter = SentenceSplitter()
        sentences: list[Sentence] = []
        raw: list[str] = []

        def emit(new: list[Sentence]) -> list[SentenceMessage]:
            out = []
            for sentence in new:
                out.append(SentenceMessage(index=len(sentences), text=sentence.text, emotion=sentence.emotion))
                sentences.append(sentence)
            return out

        async for chunk in self.brain.stream_reply(messages):
            raw.append(chunk)
            for message in emit(splitter.feed(chunk)):
                yield message
        for message in emit(splitter.finish()):
            yield message

        if not sentences:
            raise BrainError("She didn't come up with an answer. Try asking again.")
        spoken = " ".join(s.text for s in sentences)
        # The model sees its own earlier replies with their tags, which keeps it using them.
        self.history += [user, ChatMessage(role="assistant", content="".join(raw).strip())]
        yield DoneMessage(text=spoken)
