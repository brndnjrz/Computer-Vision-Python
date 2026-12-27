"""Downloads MediaPipe's public vision models into backend/models/.

Gesture recognizer (about 8 MB), face landmarker (about 4 MB), pose landmarker lite (about 6 MB) and
the EfficientDet-Lite0 object detector (about 7 MB).
Models already present are skipped, so it is safe to run again.

Run from companion/backend:
    uv run python scripts/download_model.py
"""

from __future__ import annotations

import logging
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from settings import (  # noqa: E402
    DEFAULT_FACE_MODEL_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_OBJECT_MODEL_PATH,
    DEFAULT_POSE_MODEL_PATH,
    FACE_MODEL_URL,
    GESTURE_MODEL_URL,
    OBJECT_MODEL_URL,
    POSE_MODEL_URL,
)

MODELS: tuple[tuple[str, Path], ...] = (
    (GESTURE_MODEL_URL, DEFAULT_MODEL_PATH),
    (FACE_MODEL_URL, DEFAULT_FACE_MODEL_PATH),
    (POSE_MODEL_URL, DEFAULT_POSE_MODEL_PATH),
    (OBJECT_MODEL_URL, DEFAULT_OBJECT_MODEL_PATH),
)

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


def main() -> int:
    failed = 0
    for url, destination in MODELS:
        try:
            download(url, destination)
        except Exception as exc:
            logger.error("Download failed for %s: %s", destination.name, exc)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
