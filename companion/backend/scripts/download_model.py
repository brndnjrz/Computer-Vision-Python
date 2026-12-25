"""Downloads MediaPipe's public gesture recognizer model (about 8 MB) into backend/models/.

Run from companion/backend:
    uv run python scripts/download_model.py
"""

from __future__ import annotations

import logging
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from settings import DEFAULT_MODEL_PATH, GESTURE_MODEL_URL  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("download_model")


def download(url: str = GESTURE_MODEL_URL, destination: Path = DEFAULT_MODEL_PATH) -> Path:
    if destination.exists():
        logger.info("Model already present at %s", destination)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".part")
    logger.info("Downloading %s", url)
    urllib.request.urlretrieve(url, partial)
    partial.rename(destination)
    logger.info("Saved %s (%.1f MB)", destination, destination.stat().st_size / 1_000_000)
    return destination


if __name__ == "__main__":
    try:
        download()
    except Exception as exc:
        logger.error("Download failed: %s", exc)
        sys.exit(1)
