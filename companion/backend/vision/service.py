"""Background thread that owns the camera and runs the vision pipeline.

OpenCV and MediaPipe are blocking and CPU-heavy, so they run on their own thread instead of
FastAPI's event loop. Each processed frame is handed to `publish` (see broadcaster.py),
which forwards it to every connected browser.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from pathlib import Path

from protocol import (
    FeatureState,
    GestureEvent,
    HandState,
    ObjectState,
    PerceptionStatus,
    VisionState,
    VisionStatus,
    VisionUpdate,
)
from settings import Settings
from vision.perception import Perception

logger = logging.getLogger(__name__)

PublishFn = Callable[[VisionUpdate], None]

RETRY_DELAY_S = 2.0
MAX_FAILED_READS = 30
FPS_SMOOTHING = 0.1
# How often to look again for a face or body model that is missing or failed to load.
OPTIONAL_MODEL_RETRY_S = 5.0
# Quality of the still frame sent to the language model when she looks closely. Higher than the
# preview so small print stays readable.
SNAPSHOT_JPEG_QUALITY = 88


class OptionalModel:
    """A face, body or object model that may be switched off, not downloaded yet, or broken.

    Hand tracking keeps running whatever happens here. A missing model is looked for again every
    few seconds, so downloading it while the app runs turns the feature on without a restart.
    """

    def __init__(self, label: str, enabled: bool, path: Path, factory: Callable[[Path], Any]) -> None:
        self.label = label
        self.enabled = enabled
        self.path = path
        self._factory = factory
        self.engine: Any = None
        self.state: FeatureState = "off" if not enabled else "missing"
        self._next_check = 0.0

    def poll(self, now: float) -> Any:
        """The loaded engine, or None. Loads it when it becomes available."""
        if not self.enabled or self.engine is not None or now < self._next_check:
            return self.engine
        self._next_check = now + OPTIONAL_MODEL_RETRY_S
        if not self.path.exists():
            if self.state != "missing":
                logger.warning("%s model not found at %s", self.label, self.path)
            self.state = "missing"
            return None
        try:
            self.engine = self._factory(self.path)
        except Exception as exc:
            logger.error("Could not load %s model: %s", self.label, exc, exc_info=True)
            self.state = "error"
            return None
        logger.info("%s tracking ready", self.label)
        self.state = "ready"
        return self.engine

    def run(self, fn: Callable[[Any], Any]) -> Any:
        """Call fn(engine). A failure switches the model off until the next retry, instead of crashing."""
        if self.engine is None:
            return None
        try:
            return fn(self.engine)
        except Exception as exc:
            logger.error("%s tracking failed: %s", self.label, exc, exc_info=True)
            self.close()
            self.state = "error"
            return None

    def close(self) -> None:
        if self.engine is not None:
            with contextlib.suppress(Exception):
                self.engine.close()
            self.engine = None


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
        # The latest camera frame as the camera saw it: not mirrored, nothing drawn on it.
        self._clean_frame: Any = None
        self._focus_lock = threading.Lock()
        self._focus: tuple[int, float] | None = None  # object id, until (monotonic)

    @property
    def status(self) -> VisionStatus:
        return self._status

    def latest_jpeg(self) -> tuple[int, bytes | None]:
        """The most recent annotated camera frame and a counter that changes with each frame."""
        with self._jpeg_lock:
            return self._jpeg_seq, self._jpeg

    def snapshot_jpeg(self) -> bytes | None:
        """The latest clean camera frame as a JPEG, for the language model to look at.

        Not mirrored, so writing reads the right way round, and without the preview's drawings.
        """
        with self._jpeg_lock:
            frame = self._clean_frame
        if frame is None:
            return None
        import cv2

        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, SNAPSHOT_JPEG_QUALITY])
        return encoded.tobytes() if ok else None

    def focus(self, object_id: int | None, seconds: float) -> None:
        """Highlight one object in the preview for a while (the one her reply is about)."""
        with self._focus_lock:
            self._focus = None if object_id is None else (object_id, time.monotonic() + seconds)

    def _focus_id(self, now: float) -> int | None:
        with self._focus_lock:
            if self._focus is None or now > self._focus[1]:
                return None
            return self._focus[0]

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

        from vision.drawing import draw_body, draw_face, draw_hands, draw_objects
        from vision.landmarkers import FaceLandmarkerEngine, ObjectDetectorEngine, PoseLandmarkerEngine
        from vision.objects import ObjectTracker, RawHandPose
        from vision.perception import PerceptionTracker
        from vision.recognizer import GestureRecognizerEngine
        from vision.tracker import GestureTracker

        settings = self._settings
        engine: GestureRecognizerEngine | None = None
        capture: Any = None
        tracker = GestureTracker(swap_handedness=settings.swap_handedness)
        face_model = OptionalModel("Face", settings.face_enabled, settings.face_model_path, FaceLandmarkerEngine)
        body_model = OptionalModel("Body", settings.body_enabled, settings.pose_model_path, PoseLandmarkerEngine)
        object_model = OptionalModel(
            "Objects",
            settings.objects_enabled,
            settings.object_model_path,
            lambda path: ObjectDetectorEngine(path, min_score=settings.object_min_score),
        )
        perceiver = PerceptionTracker()
        objects = ObjectTracker()
        body_every = max(1, settings.body_every_n_frames)
        objects_every = max(1, settings.objects_every_n_frames)
        frame_index = 0
        last_pose = None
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
                with self._jpeg_lock:
                    self._clean_frame = frame

                # Mirror the frame like a selfie view. MediaPipe's Left/Right labels assume this,
                # and it makes "move hand right" mean "right" on screen too.
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                now = time.monotonic()

                raw_hands = engine.recognize(rgb, now)
                hands, events = tracker.update(raw_hands, now)

                face_on = face_model.poll(now) is not None
                body_on = body_model.poll(now) is not None
                raw_face = face_model.run(lambda e: e.detect(rgb, now)) if face_on else None
                if not body_on:
                    last_pose = None
                elif frame_index % body_every == 0:
                    last_pose = body_model.run(lambda e: e.detect(rgb, now))
                if object_model.poll(now) is None:
                    objects.clear()
                elif frame_index % objects_every == 0:
                    found = object_model.run(lambda e: e.detect(rgb, now))
                    if found is None:
                        objects.clear()
                    else:
                        objects.update(found)
                frame_index += 1
                hand_poses = [
                    RawHandPose(
                        handedness=state.handedness,
                        landmarks=raw.landmarks,
                        pointing=state.pointing not in (None, "forward"),
                    )
                    for raw, state in zip(raw_hands, hands)
                ]
                in_view = objects.objects(hand_poses)
                focus_id = self._focus_id(now)
                height, width = frame.shape[:2]
                perception = perceiver.update(
                    now,
                    raw_face,
                    last_pose,
                    face_on=face_model.engine is not None,
                    body_on=body_model.engine is not None,
                    aspect=height / width,
                )
                for cue in perception.cues:
                    logger.info("Noticed: %s", cue.name)

                if last_frame_at is not None and now > last_frame_at:
                    instant = 1.0 / (now - last_frame_at)
                    fps = instant if fps == 0.0 else fps + (instant - fps) * FPS_SMOOTHING
                last_frame_at = now

                self._set_status("running")
                for event in events:
                    logger.info("Gesture event: %s (%s hand)", event.name, event.handedness)

                draw_objects(frame, in_view, focus_id)
                draw_body(frame, last_pose, perception.body)
                draw_face(frame, raw_face, perception.face)
                draw_hands(frame, raw_hands, hands, fps)
                self._store_jpeg(cv2, frame)
                status = PerceptionStatus(face=face_model.state, body=body_model.state, objects=object_model.state)
                self._publish_frame(fps, hands, events, perception, status, in_view, focus_id)
        except Exception as exc:
            logger.error("Vision thread crashed: %s", exc, exc_info=True)
            self._set_status("error", f"Vision thread crashed: {exc}")
        finally:
            if capture is not None:
                capture.release()
            if engine is not None:
                engine.close()
            face_model.close()
            body_model.close()
            object_model.close()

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

    def _publish_frame(
        self,
        fps: float,
        hands: list[HandState],
        events: list[GestureEvent],
        perception: Perception,
        status: PerceptionStatus,
        objects: list[ObjectState],
        focus_id: int | None,
    ) -> None:
        self._publish(
            VisionUpdate(
                status=self._status,
                fps=round(fps, 1),
                hands=hands,
                events=events,
                face=perception.face,
                body=perception.body,
                cues=perception.cues,
                present=perception.present,
                perception=status,
                objects=objects,
                focus_id=focus_id,
            )
        )
