"""Messages on the /ws/chat WebSocket. The frontend mirrors these in frontend/src/chat/types.ts."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from chat.brain import BrainStatus

MAX_MESSAGE_CHARS = 2000


# Browser -> backend


class UserMessage(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)  # "   " counts as empty

    type: Literal["user_message"] = "user_message"
    text: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class CheckStatus(BaseModel):
    """Ask again whether the model is ready, for example after starting Ollama."""

    type: Literal["check_status"] = "check_status"


ClientMessage = Annotated[UserMessage | CheckStatus, Field(discriminator="type")]
client_message = TypeAdapter(ClientMessage)


# Backend -> browser


class ChatStatusMessage(BaseModel):
    """Sent on connect and after a failed reply: can she talk right now?"""

    type: Literal["status"] = "status"
    status: BrainStatus
    companion: str


class ThinkingMessage(BaseModel):
    """The model has started on a reply. She shows the Thinking state until the first sentence."""

    type: Literal["thinking"] = "thinking"


class SentenceMessage(BaseModel):
    """One finished sentence of her reply, with the emotion to show while it is on screen."""

    type: Literal["sentence"] = "sentence"
    index: int
    text: str
    emotion: str | None = None


class DoneMessage(BaseModel):
    type: Literal["done"] = "done"
    text: str


class ErrorMessage(BaseModel):
    type: Literal["error"] = "error"
    detail: str


ServerMessage = ChatStatusMessage | ThinkingMessage | SentenceMessage | DoneMessage | ErrorMessage
