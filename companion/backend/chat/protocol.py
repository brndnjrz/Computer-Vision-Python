"""Messages on the /ws/chat WebSocket. The frontend mirrors these in frontend/src/chat/types.ts."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from chat.brain import BrainStatus
from chat.thinking import ThinkingMode, Tone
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
    # The camera button: send a camera frame with this message, so she can take a close look.
    look: bool = False


class VoiceMessage(BaseModel):
    """You held push-to-talk: a short recording (webm/opus or mp4) to turn into a message."""

    type: Literal["voice_message"] = "voice_message"
    audio_base64: str = Field(min_length=1, max_length=MAX_RECORDING_BASE64)
    mime: str = Field(default="audio/webm", max_length=100)
    speak: bool = True
    # Hands-free: she noticed you talking by herself. Hearing nothing is then not an error, just noise.
    hands_free: bool = False
    look: bool = False


class Interrupt(BaseModel):
    """You started talking over her. `spoken` is how many of her sentences had started playing."""

    type: Literal["interrupt"] = "interrupt"
    spoken: int | None = Field(default=None, ge=0)


class Greet(BaseModel):
    """You came back after a long time away. She may say hello without being asked (rarely)."""

    type: Literal["greet"] = "greet"
    away_s: float = Field(ge=0)
    speak: bool = True


class CheckStatus(BaseModel):
    """Ask again whether the model is ready, for example after starting Ollama."""

    type: Literal["check_status"] = "check_status"


ClientMessage = Annotated[UserMessage | VoiceMessage | Interrupt | Greet | CheckStatus, Field(discriminator="type")]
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


class NotHeardMessage(BaseModel):
    """Hands-free picked up sound but no words for her (a cough, music, her own voice). Ignore it."""

    type: Literal["not_heard"] = "not_heard"


class InterruptedMessage(BaseModel):
    """Her reply was stopped because you talked over her. Nothing more comes for it."""

    type: Literal["interrupted"] = "interrupted"


class ThinkingMessage(BaseModel):
    """The model has started on a reply. She shows the Thinking state until the first sentence."""

    type: Literal["thinking"] = "thinking"
    # What kind of thinking: remembering, working something out, or weighing an opinion (chat/thinking.py).
    mode: ThinkingMode | None = None


class FocusMessage(BaseModel):
    """The object her reply is about. She looks at it; the preview highlights it for a while.

    x and y are its center in the mirrored preview (0..1, left to right and top to bottom).
    """

    type: Literal["focus"] = "focus"
    object_id: int
    label: str
    x: float
    y: float


class SentenceMessage(BaseModel):
    """One finished sentence of her reply, with the emotion to show while it is on screen."""

    type: Literal["sentence"] = "sentence"
    index: int
    text: str
    emotion: str | None = None
    # She hedges ("unsure": head tilt, brow up) or has just worked something out ("solved": smile, nod).
    tone: Tone | None = None


class AudioMessage(BaseModel):
    """Her voice for sentence `index`, as a base64 WAV. Arrives shortly after the sentence's text."""

    type: Literal["audio"] = "audio"
    index: int
    duration: float
    wav_base64: str
    # Her mouth shapes in step with the audio (rows of aa, ih, ou, ee, oh at 0-100), if known yet.
    visemes: list[list[int]] | None = None
    viseme_fps: int = 50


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
    | NotHeardMessage
    | InterruptedMessage
    | ThinkingMessage
    | FocusMessage
    | SentenceMessage
    | AudioMessage
    | VoiceErrorMessage
    | DoneMessage
    | ErrorMessage
)
