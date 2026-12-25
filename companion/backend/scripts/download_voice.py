"""Downloads the Kokoro voice model files (about 340 MB in total) into backend/models/.

Run from companion/backend:
    uv run python scripts/download_voice.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.download_model import download  # noqa: E402
from settings import DEFAULT_VOICE_MODEL_PATH, DEFAULT_VOICES_PATH, KOKORO_MODEL_URL, KOKORO_VOICES_URL  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("download_voice")


if __name__ == "__main__":
    try:
        download(KOKORO_MODEL_URL, DEFAULT_VOICE_MODEL_PATH)
        download(KOKORO_VOICES_URL, DEFAULT_VOICES_PATH)
    except Exception as exc:
        logger.error("Download failed: %s", exc)
        sys.exit(1)
