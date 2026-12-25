"""Export a milestone .blend to VRM, then re-import the export to prove it loads.

The .blend is opened read-only in spirit: nothing is saved back to it.
Refuses to write into originals/.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender -b models/character_v1.blend \
        --python scripts/export_vrm.py -- models/character_v1.vrm
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import bpy

logger = logging.getLogger("export_vrm")


def script_args() -> list[str]:
    return sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []


def export(target: Path) -> None:
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    for obj in bpy.context.view_layer.objects:
        obj.select_set(False)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    result = bpy.ops.export_scene.vrm(filepath=str(target))
    if "FINISHED" not in result or not target.exists():
        raise RuntimeError(f"VRM export failed: {result}")
    logger.info("Exported %s (%d bytes)", target, target.stat().st_size)


def reimport_check(target: Path) -> None:
    bpy.ops.wm.read_homefile(use_empty=True)
    result = bpy.ops.import_scene.vrm(filepath=str(target))
    if "FINISHED" not in result:
        raise RuntimeError(f"Re-import failed: {result}")
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    vrm0 = arm.data.vrm_addon_extension.vrm0
    mapped = sum(1 for h in vrm0.humanoid.human_bones if h.node.bone_name)
    groups = {g.name: [(b.index, round(b.weight, 2)) for b in g.binds] for g in vrm0.blend_shape_master.blend_shape_groups}
    meshes = [o.name for o in bpy.data.objects if o.type == "MESH"]
    logger.info("Re-import OK: %d meshes %s, %d bones, %d humanoid mapped", len(meshes), meshes, len(arm.data.bones), mapped)
    logger.info("Re-import expressions: %s", groups)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = script_args()
    if len(args) != 1:
        logger.error("Usage: blender -b <in.blend> --python export_vrm.py -- <out.vrm>")
        return 2
    target = Path(args[0]).resolve()
    if "originals" in target.parts:
        logger.error("Refusing to write into originals/")
        return 1
    target.parent.mkdir(parents=True, exist_ok=True)
    export(target)
    reimport_check(target)
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
