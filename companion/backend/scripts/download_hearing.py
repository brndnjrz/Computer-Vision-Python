"""Downloads the Whisper speech recognition model into backend/models/whisper-<model>/.

The model comes from Hugging Face (Systran's faster-whisper conversions). small.en is about 480 MB.
Run from companion/backend:
    uv run python scripts/download_hearing.py
Pick another model with WHISPER_MODEL, for example WHISPER_MODEL=base.en.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from settings import Settings  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("download_hearing")


if __name__ == "__main__":
    settings = Settings.from_env()
    target = settings.whisper_path()
    try:
        from faster_whisper import download_model
    except ImportError:
        logger.error("faster-whisper isn't installed. Run `uv sync` first.")
        sys.exit(1)
    try:
        logger.info("Downloading Whisper %s into %s", settings.whisper_model, target)
        download_model(settings.whisper_model, output_dir=str(target))
        logger.info("Done.")
    except Exception as exc:
        logger.error("Download failed: %s", exc)
        sys.exit(1)
