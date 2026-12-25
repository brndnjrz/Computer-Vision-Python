"""Messages on the /ws/chat WebSocket. The frontend mirrors these in frontend/src/chat/types.ts."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from chat.brain import BrainStatus
from voice.stt import HearingStatus
from voice.tts import VoiceStatus

MAX_MESSAGE_CHARS = 2000
# About 4 MB of base64: far more than the 30 s a push-to-talk recording is allowed to last.
MAX_RECORDING_BASE64 = 4_000_000


# Browser -> backend


class UserMessage(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)  # "   " counts as empty

    type: Literal["user_message"] = "user_message"
    text: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    # False keeps her quiet for this reply (the voice switch in the chat panel).
    speak: bool = True


class VoiceMessage(BaseModel):
    """You held push-to-talk: a short recording (webm/opus or mp4) to turn into a message."""

    type: Literal["voice_message"] = "voice_message"
    audio_base64: str = Field(min_length=1, max_length=MAX_RECORDING_BASE64)
    mime: str = Field(default="audio/webm", max_length=100)
    speak: bool = True


class CheckStatus(BaseModel):
    """Ask again whether the model is ready, for example after starting Ollama."""

    type: Literal["check_status"] = "check_status"


ClientMessage = Annotated[UserMessage | VoiceMessage | CheckStatus, Field(discriminator="type")]
client_message = TypeAdapter(ClientMessage)


# Backend -> browser


class ChatStatusMessage(BaseModel):
    """Sent on connect and after a failed reply: can she talk right now?"""

    type: Literal["status"] = "status"
    status: BrainStatus
    companion: str
    voice: VoiceStatus
    hearing: HearingStatus


class HeardMessage(BaseModel):
    """What she heard in your recording. It becomes your message, and her reply follows."""

    type: Literal["heard"] = "heard"
    text: str


class ThinkingMessage(BaseModel):
    """The model has started on a reply. She shows the Thinking state until the first sentence."""

    type: Literal["thinking"] = "thinking"


class SentenceMessage(BaseModel):
    """One finished sentence of her reply, with the emotion to show while it is on screen."""

    type: Literal["sentence"] = "sentence"
    index: int
    text: str
    emotion: str | None = None


class AudioMessage(BaseModel):
    """Her voice for sentence `index`, as a base64 WAV. Arrives shortly after the sentence's text."""

    type: Literal["audio"] = "audio"
    index: int
    duration: float
    wav_base64: str


class VoiceErrorMessage(BaseModel):
    """Her voice failed for this reply. The text keeps coming; the panel shows why she went quiet."""

    type: Literal["voice_error"] = "voice_error"
    detail: str


class DoneMessage(BaseModel):
    type: Literal["done"] = "done"
    text: str


class ErrorMessage(BaseModel):
    type: Literal["error"] = "error"
    detail: str


ServerMessage = (
    ChatStatusMessage
    | HeardMessage
    | ThinkingMessage
    | SentenceMessage
    | AudioMessage
    | VoiceErrorMessage
    | DoneMessage
    | ErrorMessage
)
