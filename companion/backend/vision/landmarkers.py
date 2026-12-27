"""Thin wrappers around MediaPipe's Face Landmarker and Pose Landmarker tasks.

Both run in VIDEO mode on the same mirrored RGB frames as the gesture recognizer, which lets
MediaPipe track between frames instead of searching the whole image every time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vision.body import RawPose
from vision.face import RawFace


class _VideoTask:
    """Shared plumbing: VIDEO mode needs strictly increasing millisecond timestamps."""

    def __init__(self) -> None:
        import mediapipe as mp

        self._mp = mp
        self._last_timestamp_ms = -1

    def _image_and_time(self, rgb_frame: np.ndarray, now: float) -> tuple[object, int]:
        timestamp_ms = max(int(now * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
        return image, timestamp_ms


class FaceLandmarkerEngine(_VideoTask):
    def __init__(self, model_path: Path) -> None:
        super().__init__()
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision as mp_vision

        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    def detect(self, rgb_frame: np.ndarray, now: float) -> RawFace | None:
        image, timestamp_ms = self._image_and_time(rgb_frame, now)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.face_landmarks:
            return None
        landmarks = [(lm.x, lm.y, lm.z) for lm in result.face_landmarks[0]]
        blendshapes: dict[str, float] = {}
        if result.face_blendshapes:
            blendshapes = {c.category_name: float(c.score) for c in result.face_blendshapes[0] if c.category_name}
        return RawFace(landmarks=landmarks, blendshapes=blendshapes)

    def close(self) -> None:
        self._landmarker.close()


class PoseLandmarkerEngine(_VideoTask):
    def __init__(self, model_path: Path) -> None:
        super().__init__()
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision as mp_vision

        options = mp_vision.PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)

    def detect(self, rgb_frame: np.ndarray, now: float) -> RawPose | None:
        image, timestamp_ms = self._image_and_time(rgb_frame, now)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.pose_landmarks:
            return None
        return RawPose(
            landmarks=[(lm.x, lm.y, lm.z, float(lm.visibility or 0.0)) for lm in result.pose_landmarks[0]]
        )

    def close(self) -> None:
        self._landmarker.close()
