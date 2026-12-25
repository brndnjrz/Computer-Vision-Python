"""Thin wrapper around MediaPipe's Gesture Recognizer task.

Uses the MediaPipe Tasks API rather than the older `mp.solutions.hands` used in
HandTracking/HandTrackingMin.py. The older API is legacy and is being phased out of
newer mediapipe releases. The Tasks recognizer also gives us hand landmarks and seven
built-in gestures in a single call.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vision.landmarks import RawHand


class GestureRecognizerEngine:
    def __init__(self, model_path: Path, max_hands: int = 2) -> None:
        # Imported here so the rest of the app (and the tests) can load without mediapipe.
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        options = mp_vision.GestureRecognizerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._recognizer = mp_vision.GestureRecognizer.create_from_options(options)
        self._last_timestamp_ms = -1

    def recognize(self, rgb_frame: np.ndarray, now: float) -> list[RawHand]:
        """Run recognition on one RGB frame. `now` is a monotonic time in seconds."""
        # VIDEO mode requires strictly increasing timestamps.
        timestamp_ms = max(int(now * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms

        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._recognizer.recognize_for_video(image, timestamp_ms)

        hands: list[RawHand] = []
        for i, landmarks in enumerate(result.hand_landmarks):
            handedness = result.handedness[i][0].category_name if i < len(result.handedness) else "Right"
            gesture_name: str | None = None
            gesture_score = 0.0
            if i < len(result.gestures) and result.gestures[i]:
                top = result.gestures[i][0]
                gesture_name = top.category_name
                gesture_score = float(top.score)
            hands.append(
                RawHand(
                    handedness=handedness,
                    gesture=gesture_name,
                    gesture_score=gesture_score,
                    landmarks=[(lm.x, lm.y, lm.z) for lm in landmarks],
                )
            )
        return hands

    def close(self) -> None:
        self._recognizer.close()
