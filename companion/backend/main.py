"""FastAPI app: streams hand-tracking results to the browser.

Run from companion/backend:
    uv run uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Protocol

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

from broadcaster import Broadcaster
from protocol import HealthResponse, VisionStatus, VisionUpdate
from settings import Settings
from vision.service import VisionService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("companion")

VIDEO_POLL_INTERVAL_S = 1 / 30
MJPEG_BOUNDARY = "frame"


class VisionSource(Protocol):
    """What the API needs from the vision pipeline. Tests swap in a fake."""

    @property
    def status(self) -> VisionStatus: ...

    def latest_jpeg(self) -> tuple[int, bytes | None]: ...

    def start(self) -> None: ...

    def stop(self) -> None: ...


VisionFactory = Callable[[Settings, Callable[[VisionUpdate], None]], VisionSource]


def create_app(settings: Settings | None = None, vision_factory: VisionFactory = VisionService) -> FastAPI:
    app_settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        broadcaster = Broadcaster(asyncio.get_running_loop())
        vision = vision_factory(app_settings, broadcaster.publish_threadsafe)
        app.state.broadcaster = broadcaster
        app.state.vision = vision
        vision.start()
        try:
            yield
        finally:
            vision.stop()

    app = FastAPI(title="Anime Companion - Vision Backend", lifespan=lifespan)

    @app.get("/api/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        try:
            return HealthResponse(status="ok", vision=request.app.state.vision.status)
        except Exception as exc:
            logger.error("Unexpected error in health: %s", exc, exc_info=True)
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

    return app


app = create_app()
