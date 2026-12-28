"""Runtime settings for the companion backend, read from environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BACKEND_DIR / "models" / "gesture_recognizer.task"
DEFAULT_FACE_MODEL_PATH = BACKEND_DIR / "models" / "face_landmarker.task"
DEFAULT_POSE_MODEL_PATH = BACKEND_DIR / "models" / "pose_landmarker_lite.task"
DEFAULT_OBJECT_MODEL_PATH = BACKEND_DIR / "models" / "efficientdet_lite0.tflite"
DEFAULT_MEMORY_PATH = BACKEND_DIR / "data" / "memory.sqlite3"
DEFAULT_PROFILE_PATH = BACKEND_DIR / "data" / "profile.md"
DEFAULT_VOICE_MODEL_PATH = BACKEND_DIR / "models" / "kokoro-v1.0.onnx"
DEFAULT_VOICES_PATH = BACKEND_DIR / "models" / "voices-v1.0.bin"
WHISPER_MODELS_DIR = BACKEND_DIR / "models"

# Public MediaPipe model hosted by Google. Downloaded once by scripts/download_model.py.
GESTURE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task"
)
# Face and body (Phase 4), same host. About 4 MB and 6 MB.
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
# Objects (Phase 6): EfficientDet-Lite0, Apache 2.0, the 80 COCO labels. About 7 MB.
OBJECT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "object_detector/efficientdet_lite0/float16/latest/efficientdet_lite0.tflite"
)

# Kokoro text-to-speech model files (open weights, Apache 2.0), published with kokoro-onnx on GitHub.
# Downloaded once by scripts/download_voice.py: about 310 MB and 27 MB.
KOKORO_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
KOKORO_MODEL_URL = f"{KOKORO_RELEASE}/kokoro-v1.0.onnx"
KOKORO_VOICES_URL = f"{KOKORO_RELEASE}/voices-v1.0.bin"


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

    # Perception (Phase 4): your face (smile, head direction, nods) and upper body (shrug, crossed
    # arms). Each runs only when its model file is present. FACE_ENABLED=false or BODY_ENABLED=false
    # turns one off to save CPU.
    face_enabled: bool = True
    face_model_path: Path = DEFAULT_FACE_MODEL_PATH
    body_enabled: bool = True
    pose_model_path: Path = DEFAULT_POSE_MODEL_PATH
    # The body model runs on every Nth frame. Body cues are slow, so 2 halves its cost and loses nothing.
    body_every_n_frames: int = 2
    # Objects in view (Phase 6): what is there, what you hold, what you point at. OBJECTS_ENABLED=false
    # turns it off. It runs on every Nth frame (objects don't move much); OBJECT_MIN_SCORE drops weak guesses.
    objects_enabled: bool = True
    object_model_path: Path = DEFAULT_OBJECT_MODEL_PATH
    objects_every_n_frames: int = 5
    object_min_score: float = 0.4

    # Chat (Phase 3): a local model served by Ollama. Qwen 3.5 (4B) stays in character and sticks to what
    # the camera reports better than llama3.2, which answers about a second sooner. OLLAMA_MODEL=llama3.2
    # (or any other pulled model) picks another one.
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3.5:4b"
    # Questions about what the camera sees ("what am I holding?", "read this") send one camera frame
    # with your message. That needs a model that can read images; Qwen 3.5 can. With a chat model that
    # can't (llama3.2), OLLAMA_VISION_MODEL=qwen3.5:4b answers those questions instead.
    ollama_vision_model: str | None = None
    look_enabled: bool = True
    # Let models that can reason before answering (Qwen 3.5, DeepSeek R1) do so. Off: it adds seconds
    # to every reply. OLLAMA_THINK=true turns it on; models that can't think then report an error.
    ollama_think: bool = False
    companion_name: str = "NOVA"
    # Speaking without being asked (Phase 5) stays rare: she only welcomes you back after you were away
    # at least GREET_AFTER_AWAY_S, and at most once per GREET_MIN_GAP_S. PROACTIVE_SPEECH=false: never.
    proactive_speech: bool = True
    greet_after_away_s: float = 600.0
    greet_min_gap_s: float = 1800.0
    # Her long-term memory (Phase 7): facts about you and summaries of past conversations, in one
    # SQLite file. MEMORY_ENABLED=false: she forgets everything when the app closes, as before.
    # She reviews a conversation for things worth keeping once it has been quiet MEMORY_REVIEW_AFTER_S,
    # and when you close the app.
    memory_enabled: bool = True
    memory_path: Path = DEFAULT_MEMORY_PATH
    memory_review_after_s: float = 120.0
    # Who you are, in your own words (memory/profile.py). Used whenever the file exists.
    profile_path: Path = DEFAULT_PROFILE_PATH

    # Her voice (Phase 3b): Kokoro text-to-speech. TTS_VOICE is one built-in voice (af_heart,
    # af_bella, af_nicole, af_sky, bf_emma, ...) or a mix such as "af_nicole:70,af_sky:30".
    # TTS_SPEED 1.1 talks a little faster.
    tts_enabled: bool = True
    tts_voice: str = "af_nicole:50,af_bella:50"
    tts_speed: float = 1.0
    voice_model_path: Path = DEFAULT_VOICE_MODEL_PATH
    voices_path: Path = DEFAULT_VOICES_PATH

    # Your voice (Phase 3c): push-to-talk with faster-whisper. WHISPER_MODEL picks the model:
    # small.en (default, about 480 MB) is accurate for conversation; base.en (about 145 MB) is faster.
    stt_enabled: bool = True
    whisper_model: str = "small.en"
    whisper_model_dir: Path | None = None  # default: models/whisper-<model>
    # auto: Apple's GPU (MPS) if it loads, otherwise the CPU. mps or cpu forces one.
    whisper_device: Literal["auto", "mps", "cpu"] = "auto"

    def whisper_path(self) -> Path:
        """Where the Whisper model lives (scripts/download_hearing.py puts it there)."""
        return self.whisper_model_dir or WHISPER_MODELS_DIR / f"whisper-{self.whisper_model}"

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings, letting env vars such as CAMERA_INDEX=1 override the defaults."""
        overrides: dict[str, str] = {}
        for field in cls.model_fields:
            value = os.environ.get(field.upper())
            if value is not None:
                overrides[field] = value
        return cls.model_validate(overrides)
