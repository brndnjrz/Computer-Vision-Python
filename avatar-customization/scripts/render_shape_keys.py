"""Render a face close-up for every facial shape key, one at a time, without saving.

Use it to check what each shape key really does (names can lie) and, later, to
preview new expressions at several strengths.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender -b models/character_baseline.blend \
        --python scripts/render_shape_keys.py -- renders/baseline/shape_keys [1.0 0.5 ...]
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))

from render_previews import View, prepare_scene, render_view, script_args  # noqa: E402

logger = logging.getLogger("render_shape_keys")

FACE_VIEW = View("face", (0.0, -1.0, 0.03), "face", (640, 640))


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = script_args()
    if not args:
        logger.error("Usage: blender -b <file.blend> --python render_shape_keys.py -- <output_dir> [strengths...]")
        return 2
    out_dir = Path(args[0]).resolve()
    strengths = [float(a) for a in args[1:]] or [1.0]
    out_dir.mkdir(parents=True, exist_ok=True)

    camera = prepare_scene()
    faces = [o for o in bpy.data.objects if o.type == "MESH" and o.data.shape_keys]
    keys = [(obj, key) for obj in faces for key in obj.data.shape_keys.key_blocks[1:]]
    for _, key in keys:
        key.value = 0.0

    render_view(camera, FACE_VIEW, out_dir / "00_neutral.png")
    for index, (_obj, key) in enumerate(keys, start=1):
        for strength in strengths:
            key.value = strength
            suffix = "" if len(strengths) == 1 else f"_{int(strength * 100):03d}"
            render_view(camera, FACE_VIEW, out_dir / f"{index:02d}_{safe_name(key.name)}{suffix}.png")
        key.value = 0.0
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
