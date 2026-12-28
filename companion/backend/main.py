"""FastAPI app: streams hand-tracking results to the browser, and chats through a local model.

Run from companion/backend:
    uv run uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Callable
from datetime import date
from contextlib import asynccontextmanager
from typing import Protocol

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from broadcaster import Broadcaster
from chat.brain import BrainError, ChatBrain, OllamaBrain, can_see
from chat.looking import pick_focus, wants_look
from chat.protocol import (
    AudioMessage,
    ChatStatusMessage,
    CheckStatus,
    DoneMessage,
    ErrorMessage,
    FocusMessage,
    Greet,
    HeardMessage,
    Interrupt,
    InterruptedMessage,
    MAX_MESSAGE_CHARS,
    NotHeardMessage,
    SentenceMessage,
    ServerMessage,
    UserMessage,
    VoiceErrorMessage,
    VoiceMessage,
    client_message,
)
from chat.session import ChatSession
from chat.thinking import thinking_mode
from memory.asked import remember_request
from memory.dates import pin_dates
from memory.keeper import MemoryKeeper
from memory.profile import PROFILE_RULE, Profile
from memory.recall import NOT_SAVED_NOTE, SAVED_NOTE, Recall, recall
from memory.store import ForgetResponse, MemoriesResponse, MemoryStore
from memory.words import similar
from voice.stt import DisabledHearing, HearingError, Transcriber, WhisperEngine
from voice.tts import DisabledVoice, KokoroEngine, SpeechEngine, VoiceError
from protocol import HealthResponse, ObjectState, VisionStatus, VisionUpdate
from scene import SceneResponse, SceneState, describe
from settings import Settings
from vision.service import VisionService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("companion")

VIDEO_POLL_INTERVAL_S = 1 / 30
MJPEG_BOUNDARY = "frame"
# How long the object her reply is about stays highlighted in the preview.
FOCUS_HIGHLIGHT_S = 8.0


class VisionSource(Protocol):
    """What the API needs from the vision pipeline. Tests swap in a fake."""

    @property
    def status(self) -> VisionStatus: ...

    def latest_jpeg(self) -> tuple[int, bytes | None]: ...

    def snapshot_jpeg(self) -> bytes | None: ...

    def focus(self, object_id: int | None, seconds: float) -> None: ...

    def start(self) -> None: ...

    def stop(self) -> None: ...


VisionFactory = Callable[[Settings, Callable[[VisionUpdate], None]], VisionSource]
BrainFactory = Callable[[Settings], ChatBrain]
VoiceFactory = Callable[[Settings], SpeechEngine]
HearingFactory = Callable[[Settings], Transcriber]

NOT_HEARD = "I didn't catch any words in that. Hold the button (or Space) while you talk, then let go."


def ollama_brain(settings: Settings) -> ChatBrain:
    return OllamaBrain(settings.ollama_url, settings.ollama_model, think=settings.ollama_think)


def ollama_vision_brain(settings: Settings) -> ChatBrain | None:
    """A second model just for close looks, when the chat model can't read images. None to use the chat model."""
    if not settings.ollama_vision_model or settings.ollama_vision_model == settings.ollama_model:
        return None
    return OllamaBrain(settings.ollama_url, settings.ollama_vision_model, think=settings.ollama_think)


def sqlite_memory(settings: Settings) -> MemoryStore | None:
    """Her notebook on disk, or None when memory is switched off."""
    return MemoryStore(settings.memory_path) if settings.memory_enabled else None


def local_profile(settings: Settings) -> Profile:
    """Your profile file (it may not exist; then she just doesn't have one)."""
    return Profile(settings.profile_path)


def kokoro_voice(settings: Settings) -> SpeechEngine:
    if not settings.tts_enabled:
        return DisabledVoice(settings.tts_voice)
    return KokoroEngine(settings.voice_model_path, settings.voices_path, settings.tts_voice, settings.tts_speed)


def whisper_hearing(settings: Settings) -> Transcriber:
    if not settings.stt_enabled:
        return DisabledHearing(settings.whisper_model)
    return WhisperEngine(settings.whisper_path(), settings.whisper_model, device=settings.whisper_device)


def create_app(
    settings: Settings | None = None,
    vision_factory: VisionFactory = VisionService,
    brain_factory: BrainFactory = ollama_brain,
    vision_brain_factory: Callable[[Settings], ChatBrain | None] = ollama_vision_brain,
    voice_factory: VoiceFactory = kokoro_voice,
    hearing_factory: HearingFactory = whisper_hearing,
    memory_factory: Callable[[Settings], MemoryStore | None] | None = None,
) -> FastAPI:
    app_settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        broadcaster = Broadcaster(asyncio.get_running_loop())
        scene = SceneState()
        broadcaster.observe(scene.observe)
        vision = vision_factory(app_settings, broadcaster.publish_threadsafe)
        app.state.broadcaster = broadcaster
        app.state.scene = scene
        app.state.last_greeting_at = float("-inf")
        app.state.vision = vision
        app.state.brain = brain_factory(app_settings)
        app.state.vision_brain = vision_brain_factory(app_settings)
        app.state.voice = voice_factory(app_settings)
        app.state.hearing = hearing_factory(app_settings)
        # Looked up when the app starts (not when it is defined), so tests can swap it.
        app.state.memory = (memory_factory or sqlite_memory)(app_settings)
        app.state.profile = local_profile(app_settings)
        # Memory reviews that outlive their chat connection (you closed the tab).
        app.state.background = set()
        # Load the speech models in the background, so startup stays quick and the first use doesn't wait.
        warm_ups = [getattr(engine, "warm_up", None) for engine in (app.state.voice, app.state.hearing)]
        warming = [asyncio.create_task(warm_up()) for warm_up in warm_ups if warm_up]
        vision.start()
        try:
            yield
        finally:
            vision.stop()
            for task in [*warming, *app.state.background]:
                task.cancel()
            if app.state.memory is not None:
                app.state.memory.close()

    app = FastAPI(title="Anime Companion - Vision Backend", lifespan=lifespan)

    @app.get("/api/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        try:
            return HealthResponse(status="ok", vision=request.app.state.vision.status)
        except Exception as exc:
            logger.error("Unexpected error in health: %s", exc, exc_info=True)
            raise HTTPException(status_code=500, detail="Internal server error") from exc

    @app.get("/api/scene", response_model=SceneResponse)
    async def scene_now(request: Request) -> SceneResponse:
        """What she sees right now, and how it is described to the chat model."""
        try:
            snapshot = request.app.state.scene.snapshot()
            return SceneResponse(scene=snapshot, description=describe(snapshot))
        except Exception as exc:
            logger.error("Unexpected error in scene_now: %s", exc, exc_info=True)
            raise HTTPException(status_code=500, detail="Internal server error") from exc

    @app.get("/api/memories", response_model=MemoriesResponse)
    async def list_memories(request: Request) -> MemoriesResponse:
        """Everything she remembers about you, newest first."""
        try:
            store: MemoryStore | None = request.app.state.memory
            profile: Profile | None = request.app.state.profile
            return MemoriesResponse(
                enabled=store is not None,
                memories=store.all() if store else [],
                profile=profile.text() if profile else None,
            )
        except Exception as exc:
            logger.error("Unexpected error in list_memories: %s", exc, exc_info=True)
            raise HTTPException(status_code=500, detail="Internal server error") from exc

    @app.delete("/api/memories/{memory_id}", response_model=ForgetResponse)
    async def forget_memory(memory_id: int, request: Request) -> ForgetResponse:
        """Make her forget one thing."""
        try:
            store: MemoryStore | None = request.app.state.memory
            if store is None or not store.delete(memory_id):
                raise HTTPException(status_code=404, detail="She doesn't have that memory.")
            return ForgetResponse(deleted=1)
        except HTTPException:
            raise
        except Exception as exc:
            logger.error("Unexpected error in forget_memory: %s", exc, exc_info=True)
            raise HTTPException(status_code=500, detail="Internal server error") from exc

    @app.delete("/api/memories", response_model=ForgetResponse)
    async def forget_everything(request: Request) -> ForgetResponse:
        """Make her forget everything she remembers about you."""
        try:
            store: MemoryStore | None = request.app.state.memory
            return ForgetResponse(deleted=store.clear() if store else 0)
        except Exception as exc:
            logger.error("Unexpected error in forget_everything: %s", exc, exc_info=True)
            raise HTTPException(status_code=500, detail="Internal server error") from exc

    @app.get("/api/video")
    async def video(request: Request) -> StreamingResponse:
        """Live camera preview with landmarks drawn on it, as an MJPEG stream for an <img> tag."""
        try:
            vision: VisionSource = request.app.state.vision
        except Exception as exc:
            logger.error("Unexpected error in video: %s", exc, exc_info=True)
            raise HTTPException(status_code=500, detail="Internal server error") from exc

        async def frames() -> AsyncIterator[bytes]:
            last_seq = -1
            while not await request.is_disconnected():
                seq, jpeg = vision.latest_jpeg()
                if jpeg is not None and seq != last_seq:
                    last_seq = seq
                    header = (
                        f"--{MJPEG_BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                        f"Content-Length: {len(jpeg)}\r\n\r\n"
                    ).encode()
                    yield header + jpeg + b"\r\n"
                await asyncio.sleep(VIDEO_POLL_INTERVAL_S)

        return StreamingResponse(frames(), media_type=f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY}")

    @app.websocket("/ws/vision")
    async def vision_socket(websocket: WebSocket) -> None:
        await websocket.accept()
        broadcaster: Broadcaster = websocket.app.state.broadcaster
        queue = broadcaster.subscribe()
        try:
            while True:
                update = await queue.get()
                await websocket.send_text(update.model_dump_json())
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.error("Unexpected error in vision_socket: %s", exc, exc_info=True)
        finally:
            broadcaster.unsubscribe(queue)

    @app.websocket("/ws/chat")
    async def chat_socket(websocket: WebSocket) -> None:
        """One conversation per connection. Send a user_message (text) or voice_message (a recording);
        her reply streams back."""
        await websocket.accept()
        brain: ChatBrain = websocket.app.state.brain
        voice: SpeechEngine = websocket.app.state.voice
        hearing: Transcriber = websocket.app.state.hearing
        scene: SceneState = websocket.app.state.scene
        vision: VisionSource = websocket.app.state.vision
        vision_brain: ChatBrain | None = websocket.app.state.vision_brain
        session = ChatSession(brain, app_settings.companion_name)
        store: MemoryStore | None = websocket.app.state.memory
        keeper = MemoryKeeper(store, brain, app_settings.companion_name) if store else None
        profile: Profile | None = websocket.app.state.profile
        described_at = float("-inf")  # when the camera note last went to the model

        def camera_note() -> str | None:
            """What she sees, with each event mentioned only in the first message after it."""
            nonlocal described_at
            now = time.monotonic()
            note = describe(scene.snapshot(), events_within_s=now - described_at)
            described_at = now
            return note
        # Text and audio are sent from two tasks; one message must go out whole before the next.
        send_lock = asyncio.Lock()

        async def send(message: ServerMessage) -> None:
            async with send_lock:
                await websocket.send_text(message.model_dump_json())

        async def send_status() -> None:
            await send(
                ChatStatusMessage(
                    status=await brain.check(),
                    companion=app_settings.companion_name,
                    voice=voice.check(),
                    hearing=hearing.check(),
                )
            )

        async def speak(sentences: asyncio.Queue[SentenceMessage | None]) -> None:
            """Turns sentences into audio in order, while the model keeps writing the next ones."""
            failed = False
            while (sentence := await sentences.get()) is not None:
                if failed:
                    continue
                try:
                    speech = await voice.synthesize(sentence.text)
                except VoiceError as exc:
                    logger.warning("Voice failed: %s", exc)
                    failed = True
                    await send(VoiceErrorMessage(detail=str(exc)))
                    continue
                await send(
                    AudioMessage(
                        index=sentence.index,
                        duration=speech.duration,
                        wav_base64=base64.b64encode(speech.wav).decode("ascii"),
                        visemes=speech.visemes,
                    )
                )

        async def respond(stream: AsyncIterator[ServerMessage], speak_reply: bool) -> None:
            """Her reply to one message: text sentence by sentence, with her voice alongside."""
            speaking = speak_reply and voice.check().state == "ready"
            scene.set_activity("thinking")
            sentences: asyncio.Queue[SentenceMessage | None] = asyncio.Queue()
            speaker = asyncio.create_task(speak(sentences)) if speaking else None
            done: DoneMessage | None = None
            failure: BrainError | None = None
            try:
                async for message in stream:
                    if isinstance(message, DoneMessage):
                        done = message  # held back until her voice has caught up
                        continue
                    if isinstance(message, SentenceMessage):
                        scene.set_activity("speaking")
                    await send(message)
                    if speaker and isinstance(message, SentenceMessage):
                        sentences.put_nowait(message)
            except BrainError as exc:
                logger.warning("Chat reply failed: %s", exc)
                failure = exc
            except asyncio.CancelledError:
                # Interrupted: stop her voice too, without waiting for the sentence it is on.
                if speaker:
                    speaker.cancel()
                scene.set_activity("idle")
                raise
            if speaker:
                sentences.put_nowait(None)
                await speaker
            scene.set_activity("idle")
            if failure:
                await send(ErrorMessage(detail=str(failure)))
                await send_status()
            elif done:
                await send(done)

        async def listen(recording: VoiceMessage) -> str | None:
            """Your words from a recording, or None (after saying why, unless it was just noise)."""

            async def nothing(detail: str) -> None:
                # Hands-free hears coughs, music and her own voice; those are skipped quietly.
                await send(NotHeardMessage() if recording.hands_free else ErrorMessage(detail=detail))

            try:
                audio = base64.b64decode(recording.audio_base64, validate=True)
            except (binascii.Error, ValueError):
                await send(ErrorMessage(detail="That recording couldn't be read. Try again."))
                return None
            try:
                text = (await hearing.transcribe(audio)).strip()
            except HearingError as exc:
                logger.warning("Transcription failed: %s", exc)
                await send(ErrorMessage(detail=str(exc)))
                await send_status()
                return None
            if not text:
                await nothing(NOT_HEARD)
                return None
            if recording.hands_free and session.sounds_like_her(text):
                logger.info("Ignored her own voice coming back through the microphone: %r", text)
                await nothing(NOT_HEARD)
                return None
            text = text[:MAX_MESSAGE_CHARS]
            await send(HeardMessage(text=text))
            return text

        async def take_look() -> tuple[str | None, ChatBrain | None, str | None]:
            """A camera frame and a model that can read it, or why not (said to her in the note)."""
            if vision.status.state != "running":
                return None, None, "the camera isn't on"
            eyes = vision_brain or brain
            if not await can_see(eyes):
                return None, None, "the language model can't read pictures (set OLLAMA_VISION_MODEL)"
            jpeg = await asyncio.to_thread(vision.snapshot_jpeg)
            if jpeg is None:
                return None, None, "there is no camera picture yet"
            return base64.b64encode(jpeg).decode("ascii"), eyes, None

        async def show_focus(obj: ObjectState) -> None:
            """She looks at the object the message is about, and the preview highlights it."""
            with contextlib.suppress(Exception):  # only a highlight; never worth failing the reply
                vision.focus(obj.id, FOCUS_HIGHLIGHT_S)
            await send(
                FocusMessage(
                    object_id=obj.id,
                    label=obj.label,
                    x=round(obj.box.x + obj.box.w / 2, 4),
                    y=round(obj.box.y + obj.box.h / 2, 4),
                )
            )

        def remember(text: str) -> str | None:
            """What she has in mind for this message: your profile (kept on the session, see
            ChatSession.about), and the memories that fit."""
            parts: list[str] = []
            about = profile.text() if profile else None
            session.about = PROFILE_RULE.format(profile=about) if about else None
            if store is not None:
                recalled: Recall = recall(store, text, first=session.first)
                store.touch(recalled.used)
                if recalled.text:
                    parts.append(recalled.text)
            return "".join(parts) or None

        def save_asked(fact: str) -> str:
            """You asked her to remember something: saved now, pinned. Says the same thing again updates it."""
            if store is None:
                return NOT_SAVED_NOTE
            fact = pin_dates(fact, date.fromtimestamp(store.now()))
            same = next((m for m in store.all("fact") if similar(fact, m.text)), None)
            if same is not None:
                store.replace(same.id, fact)
            else:
                store.add("fact", fact, "asked", pinned=True)
            return SAVED_NOTE.format(fact=fact)

        async def handle(incoming: UserMessage | VoiceMessage | Greet) -> None:
            try:
                seen = camera_note()
                if isinstance(incoming, Greet):
                    await respond(session.greeting(incoming.away_s, seen, remember("")), incoming.speak)
                    return
                if isinstance(incoming, VoiceMessage):
                    text = await listen(incoming)
                    if text is None:
                        return
                else:
                    text = incoming.text
                looking = app_settings.look_enabled and (incoming.look or wants_look(text))
                image, eyes = None, None
                if looking:
                    image, eyes, why_not = await take_look()
                    if why_not:
                        logger.info("No close look: %s", why_not)
                        unable = f"You can't take a close look right now: {why_not}."
                        seen = f"{seen} {unable}" if seen else unable
                focus = pick_focus(scene.snapshot().objects, text, looking)
                if focus is not None:
                    await show_focus(focus)
                if thinking_mode(text) == "recalling":
                    # A question about the recent past: what happened in the last half hour goes too.
                    past = scene.recent_past()
                    if past:
                        seen = f"{seen} {past}" if seen else past
                asked = remember_request(text)
                note = save_asked(asked) if asked else None
                stream = session.reply(text, seen, image=image, brain=eyes, memories=remember(text), note=note)
                replies = len(session.log)
                await respond(stream, incoming.speak)
                if image and len(session.log) > replies:
                    scene.showed(focus.label if focus else None, session.last_reply())
            except asyncio.CancelledError:
                raise
            except WebSocketDisconnect:
                pass
            except Exception as exc:
                logger.error("Unexpected error in a chat reply: %s", exc, exc_info=True)
                await send(ErrorMessage(detail="Something went wrong on the server. Check the backend log."))

        reply_task: asyncio.Task[None] | None = None
        memory_task: asyncio.Task[bool] | None = None
        review_task: asyncio.Task[bool] | None = None

        async def review_when_quiet() -> bool:
            await asyncio.sleep(app_settings.memory_review_after_s)
            return await keeper.review(session) if keeper else False

        async def cancel(task: asyncio.Task | None) -> bool:
            """Cancel a task and wait for it to wind down. True if it was still running."""
            if task is None or task.done():
                return False
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            return True

        async def interrupt(spoken: int | None) -> None:
            if await cancel(reply_task):
                session.interrupted(spoken)
                await send(InterruptedMessage())
            else:
                # Her reply was already written; you cut off the audio still playing.
                session.interrupted(spoken)

        def may_greet(away_s: float) -> bool:
            app_state = websocket.app.state
            now = time.monotonic()
            if not app_settings.proactive_speech or away_s < app_settings.greet_after_away_s:
                return False
            if now - app_state.last_greeting_at < app_settings.greet_min_gap_s:
                return False
            app_state.last_greeting_at = now
            return True

        def after_reply(task: asyncio.Task[None]) -> None:
            # Between replies, fold older messages into her memory notes (in the background), and once
            # things have been quiet for a while, review the conversation for her long-term memory.
            nonlocal memory_task, review_task
            if task.cancelled():
                return
            if keeper and (review_task is None or review_task.done()):
                review_task = asyncio.create_task(review_when_quiet())
            if not session.needs_memory_update():
                return
            if memory_task is None or memory_task.done():
                memory_task = asyncio.create_task(session.update_memory())

        try:
            await send_status()
            while True:
                raw = await websocket.receive_text()
                try:
                    incoming = client_message.validate_json(raw)
                except ValidationError:
                    await send(
                        ErrorMessage(
                            detail="That message couldn't be read. Messages must be 1-2000 characters, "
                            "and recordings under 30 seconds."
                        )
                    )
                    continue
                if isinstance(incoming, CheckStatus):
                    await send_status()
                    continue
                if isinstance(incoming, Interrupt):
                    await interrupt(incoming.spoken)
                    continue
                if isinstance(incoming, Greet):
                    # Never over a reply, and rarely at all: the rest is ignored quietly.
                    if (reply_task and not reply_task.done()) or not may_greet(incoming.away_s):
                        continue
                # A new message ends the reply before it, and her note-taking waits.
                if reply_task and not reply_task.done():
                    await interrupt(None)
                await cancel(memory_task)
                await cancel(review_task)
                reply_task = asyncio.create_task(handle(incoming))
                reply_task.add_done_callback(after_reply)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.error("Unexpected error in chat_socket: %s", exc, exc_info=True)
            try:
                await send(ErrorMessage(detail="Something went wrong on the server. Check the backend log."))
            except Exception:  # the socket may already be gone
                pass
        finally:
            for task in (reply_task, memory_task, review_task):
                if task and not task.done():
                    task.cancel()
            if keeper and len(session.log) > session.reviewed:
                # You closed the app: one last review, which may finish after this connection is gone.
                background: set[asyncio.Task[bool]] = websocket.app.state.background
                final = asyncio.create_task(keeper.review(session))
                background.add(final)
                final.add_done_callback(background.discard)

    return app


app = create_app()
