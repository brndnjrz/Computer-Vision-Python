"""Runtime settings for the companion backend, read from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel

BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BACKEND_DIR / "models" / "gesture_recognizer.task"

# Public MediaPipe model hosted by Google. Downloaded once by scripts/download_model.py.
GESTURE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task"
)


class Settings(BaseModel):
    """Tunable settings. Every field can be overridden with an environment variable."""

    camera_index: int = 0
    model_path: Path = DEFAULT_MODEL_PATH
    frame_width: int = 640
    frame_height: int = 480
    max_hands: int = 2
    jpeg_quality: int = 70
    # MediaPipe reported hands the wrong way round on the mirrored webcam feed (right hand -> "Left"),
    # so labels are swapped by default. Set SWAP_HANDEDNESS=false if your camera reports them correctly.
    swap_handedness: bool = True

    # Chat (Phase 3): a local model served by Ollama. OLLAMA_MODEL=llama3.2:3b etc. picks another one.
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2"
    companion_name: str = "Nova"

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings, letting env vars such as CAMERA_INDEX=1 override the defaults."""
        overrides: dict[str, str] = {}
        for field in cls.model_fields:
            value = os.environ.get(field.upper())
            if value is not None:
                overrides[field] = value
        return cls.model_validate(overrides)
