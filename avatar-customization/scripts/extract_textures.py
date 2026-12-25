"""Extract the embedded images from a .vrm (glTF binary) file, byte for byte.

The PNGs are written exactly as stored in the file (no re-encoding), so they are
a lossless backup of the original textures.

Usage:
    python3 -I scripts/extract_textures.py originals/character.vrm textures/original
"""

from __future__ import annotations

import json
import logging
import struct
import sys
from pathlib import Path

logger = logging.getLogger("extract_textures")

BIN_CHUNK = 0x004E4942
EXTENSIONS = {"image/png": ".png", "image/jpeg": ".jpg"}


def extract(source: Path, target_dir: Path) -> list[Path]:
    """Write every embedded image in ``source`` to ``target_dir`` and return the paths."""
    data = source.read_bytes()
    json_length, _ = struct.unpack_from("<II", data, 12)
    doc = json.loads(data[20 : 20 + json_length])
    bin_offset = 20 + json_length
    bin_length, bin_type = struct.unpack_from("<II", data, bin_offset)
    if bin_type != BIN_CHUNK:
        raise ValueError("Second GLB chunk is not BIN")
    blob = data[bin_offset + 8 : bin_offset + 8 + bin_length]

    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for index, image in enumerate(doc.get("images", [])):
        view = doc["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        payload = blob[start : start + view["byteLength"]]
        name = image.get("name") or f"image_{index}"
        out = target_dir / f"{name}{EXTENSIONS.get(image.get('mimeType', ''), '.bin')}"
        out.write_bytes(payload)
        written.append(out)
        logger.info("Wrote %s (%d bytes)", out, len(payload))
    return written


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(argv) != 3:
        logger.error("Usage: extract_textures.py <input.vrm> <output_dir>")
        return 2
    extract(Path(argv[1]), Path(argv[2]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
