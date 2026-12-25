"""Phase 0: fix the VRM settings that are wired wrong. No mesh, texture or material changes.

What it changes (see docs/model_inventory.md for why):
- Blink expression: `Blink Happy` -> `vrc.blink_left` (the shape that really closes both eyes).
- Joy expression: empty -> `Blink Happy` (smiling closed eyes).
- Humanoid: map leftEye/rightEye to LeftEye/RightEye and leftToes/rightToes to Left toe/Right toe.
- Look-at output range: 0 degrees -> a small natural range, so the eyes can move.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender -b models/character_baseline.blend \
        --python scripts/fix_vrm_settings.py -- models/character_v1.blend
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import bpy

logger = logging.getLogger("fix_vrm_settings")

FACE_MESH = "vrm-mesh"

# Expression name -> list of (shape key, weight). Replaces the group's shape binds.
EXPRESSION_BINDS: dict[str, list[tuple[str, float]]] = {
    "Blink": [("vrc.blink_left", 1.0)],
    "Joy": [("Blink Happy", 1.0)],
}

HUMANOID_FIXES = {
    "leftEye": "LeftEye",
    "rightEye": "RightEye",
    "leftToes": "Left toe",
    "rightToes": "Right toe",
}

# Look-at output angles in degrees. Each iris is weighted 50% to the eye bone and 50% to a
# helper bone that never moves, so the visible turn is about half the bone turn. These
# values give roughly 8-10 degrees of visible eye movement.
LOOK_AT_OUTPUT_DEGREES = {
    "look_at_horizontal_inner": 16.0,
    "look_at_horizontal_outer": 20.0,
    "look_at_vertical_down": 16.0,
    "look_at_vertical_up": 14.0,
}


def script_args() -> list[str]:
    return sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []


def armature() -> bpy.types.Object:
    return next(o for o in bpy.data.objects if o.type == "ARMATURE")


def fix_expressions(vrm0: bpy.types.PropertyGroup) -> None:
    face = bpy.data.objects[FACE_MESH]
    available = set(face.data.shape_keys.key_blocks.keys())
    groups = {g.name: g for g in vrm0.blend_shape_master.blend_shape_groups}
    for name, binds in EXPRESSION_BINDS.items():
        group = groups[name]
        before = [(b.index, round(b.weight, 2)) for b in group.binds]
        group.binds.clear()
        for shape, weight in binds:
            if shape not in available:
                raise ValueError(f"Shape key {shape!r} not found on {FACE_MESH}")
            bind = group.binds.add()
            bind.mesh.mesh_object_name = FACE_MESH
            bind.index = shape
            bind.weight = weight
        logger.info("Expression %s: %s -> %s", name, before, [(b.index, b.weight) for b in group.binds])


def fix_humanoid(arm: bpy.types.Object, vrm0: bpy.types.PropertyGroup) -> None:
    bones = arm.data.bones
    entries = {h.bone: h for h in vrm0.humanoid.human_bones}
    for human_bone, bone_name in HUMANOID_FIXES.items():
        if bone_name not in bones:
            raise ValueError(f"Bone {bone_name!r} not found")
        entry = entries.get(human_bone)
        if entry is None:
            entry = vrm0.humanoid.human_bones.add()
            entry.bone = human_bone
        before = entry.node.bone_name
        entry.node.bone_name = bone_name
        logger.info("Humanoid %s: %r -> %r", human_bone, before, entry.node.bone_name)


def fix_look_at(vrm0: bpy.types.PropertyGroup) -> None:
    first_person = vrm0.first_person
    if first_person.look_at_type_name != "Bone":
        raise ValueError(f"Expected bone look-at, found {first_person.look_at_type_name!r}")
    for attribute, degrees in LOOK_AT_OUTPUT_DEGREES.items():
        curve_map = getattr(first_person, attribute)
        before = curve_map.y_range
        curve_map.y_range = degrees
        logger.info("Look-at %s output: %.1f -> %.1f degrees (input range %.1f)", attribute, before, degrees, curve_map.x_range)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = script_args()
    if len(args) != 1:
        logger.error("Usage: blender -b <in.blend> --python fix_vrm_settings.py -- <out.blend>")
        return 2
    target = Path(args[0]).resolve()
    if target.exists():
        logger.error("%s already exists; milestones are never overwritten", target)
        return 1
    if Path(bpy.data.filepath).resolve() == target:
        logger.error("Output must differ from the input file")
        return 1

    arm = armature()
    vrm0 = arm.data.vrm_addon_extension.vrm0
    fix_expressions(vrm0)
    fix_humanoid(arm, vrm0)
    fix_look_at(vrm0)

    bpy.ops.wm.save_as_mainfile(filepath=str(target), compress=True, copy=True)
    logger.info("Saved %s", target)
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
