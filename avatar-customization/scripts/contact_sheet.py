"""Tile a folder of renders into one labelled review image.

Uses OpenCV from the companion backend's environment:
    ../companion/backend/.venv/bin/python scripts/contact_sheet.py renders/v1/eye_test renders/v1/eye_test_sheet.png [columns] [tile_px]
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger("contact_sheet")


def build_sheet(images: list[Path], columns: int, tile: int) -> np.ndarray:
    """Return one image with every input resized to ``tile`` height and labelled with its name."""
    tiles = []
    for path in images:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not read {path}")
        height, width = image.shape[:2]
        image = cv2.resize(image, (round(width * tile / height), tile), interpolation=cv2.INTER_AREA)
        cv2.rectangle(image, (0, tile - 26), (image.shape[1], tile), (0, 0, 0), -1)
        cv2.putText(image, path.stem[:32], (6, tile - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(image)
    cell_width = max(t.shape[1] for t in tiles)
    padded = [cv2.copyMakeBorder(t, 0, 0, 0, cell_width - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
    while len(padded) % columns:
        padded.append(np.zeros_like(padded[0]))
    rows = [np.hstack(padded[i : i + columns]) for i in range(0, len(padded), columns)]
    return np.vstack(rows)


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(argv) < 3:
        logger.error("Usage: contact_sheet.py <image_dir> <output.png> [columns] [tile_px]")
        return 2
    source, target = Path(argv[1]), Path(argv[2])
    columns = int(argv[3]) if len(argv) > 3 else 4
    tile = int(argv[4]) if len(argv) > 4 else 300
    images = sorted(p for p in source.glob("*.png") if p.resolve() != target.resolve())
    if not images:
        logger.error("No PNG files in %s", source)
        return 1
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), build_sheet(images, columns, tile))
    logger.info("Wrote %s from %d images", target, len(images))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
