"""Background thread that owns the camera and runs the vision pipeline.

OpenCV and MediaPipe are blocking and CPU-heavy, so they run on their own thread instead of
FastAPI's event loop. Each processed frame is handed to `publish` (see broadcaster.py),
which forwards it to every connected browser.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from protocol import GestureEvent, HandState, VisionState, VisionStatus, VisionUpdate
from settings import Settings

logger = logging.getLogger(__name__)

PublishFn = Callable[[VisionUpdate], None]

RETRY_DELAY_S = 2.0
MAX_FAILED_READS = 30
FPS_SMOOTHING = 0.1


class VisionService:
    def __init__(self, settings: Settings, publish: PublishFn) -> None:
        self._settings = settings
        self._publish = publish
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._status = VisionStatus(state="starting")
        self._jpeg_lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._jpeg_seq = 0

    @property
    def status(self) -> VisionStatus:
        return self._status

    def latest_jpeg(self) -> tuple[int, bytes | None]:
        """The most recent annotated camera frame and a counter that changes with each frame."""
        with self._jpeg_lock:
            return self._jpeg_seq, self._jpeg

    def start(self) -> None:
        if self._thread is not None:
            return
        self._publish(VisionUpdate(status=self._status))
        self._thread = threading.Thread(target=self._run, name="vision", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def _set_status(self, state: VisionState, detail: str | None = None) -> None:
        new_status = VisionStatus(state=state, detail=detail)
        if new_status == self._status:
            return
        self._status = new_status
        if state == "running":
            logger.info("Vision running")
        else:
            logger.warning("Vision status: %s (%s)", state, detail)
        self._publish(VisionUpdate(status=new_status))

    def _run(self) -> None:
        # Imported on the worker thread so the API can start (and be tested) without them.
        import cv2

        from vision.drawing import draw_hands
        from vision.recognizer import GestureRecognizerEngine
        from vision.tracker import GestureTracker

        settings = self._settings
        engine: GestureRecognizerEngine | None = None
        capture: Any = None
        tracker = GestureTracker(swap_handedness=settings.swap_handedness)
        failed_reads = 0
        fps = 0.0
        last_frame_at: float | None = None

        try:
            while not self._stop.is_set():
                if engine is None:
                    if not settings.model_path.exists():
                        self._set_status(
                            "model_missing",
                            f"Gesture model not found at {settings.model_path}. "
                            "Run: python scripts/download_model.py",
                        )
                        self._stop.wait(RETRY_DELAY_S)
                        continue
                    try:
                        engine = GestureRecognizerEngine(settings.model_path, settings.max_hands)
                    except Exception as exc:
                        logger.error("Could not load gesture model: %s", exc, exc_info=True)
                        self._set_status("error", f"Could not load gesture model: {exc}")
                        self._stop.wait(RETRY_DELAY_S * 2)
                        continue

                if capture is None:
                    capture = self._open_camera(cv2)
                    if capture is None:
                        self._set_status(
                            "camera_unavailable",
                            f"Could not open camera {settings.camera_index}. Check that no other app is "
                            "using it, that your terminal has camera permission, or try CAMERA_INDEX=1.",
                        )
                        self._stop.wait(RETRY_DELAY_S)
                        continue

                ok, frame = capture.read()
                if not ok or frame is None:
                    failed_reads += 1
                    if failed_reads >= MAX_FAILED_READS:
                        capture.release()
                        capture = None
                        failed_reads = 0
                        self._set_status("camera_unavailable", "Camera stopped sending frames. Reconnecting.")
                    self._stop.wait(0.05)
                    continue
                failed_reads = 0

                # Mirror the frame like a selfie view. MediaPipe's Left/Right labels assume this,
                # and it makes "move hand right" mean "right" on screen too.
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                now = time.monotonic()

                raw_hands = engine.recognize(rgb, now)
                hands, events = tracker.update(raw_hands, now)

                if last_frame_at is not None and now > last_frame_at:
                    instant = 1.0 / (now - last_frame_at)
                    fps = instant if fps == 0.0 else fps + (instant - fps) * FPS_SMOOTHING
                last_frame_at = now

                self._set_status("running")
                for event in events:
                    logger.info("Gesture event: %s (%s hand)", event.name, event.handedness)

                draw_hands(frame, raw_hands, hands, fps)
                self._store_jpeg(cv2, frame)
                self._publish_frame(fps, hands, events)
        except Exception as exc:
            logger.error("Vision thread crashed: %s", exc, exc_info=True)
            self._set_status("error", f"Vision thread crashed: {exc}")
        finally:
            if capture is not None:
                capture.release()
            if engine is not None:
                engine.close()

    def _open_camera(self, cv2: Any) -> Any:
        capture = cv2.VideoCapture(self._settings.camera_index)
        if not capture.isOpened():
            capture.release()
            return None
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._settings.frame_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._settings.frame_height)
        logger.info("Opened camera %d", self._settings.camera_index)
        return capture

    def _store_jpeg(self, cv2: Any, frame: Any) -> None:
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self._settings.jpeg_quality])
        if not ok:
            return
        with self._jpeg_lock:
            self._jpeg = encoded.tobytes()
            self._jpeg_seq += 1

    def _publish_frame(self, fps: float, hands: list[HandState], events: list[GestureEvent]) -> None:
        self._publish(VisionUpdate(status=self._status, fps=round(fps, 1), hands=hands, events=events))
