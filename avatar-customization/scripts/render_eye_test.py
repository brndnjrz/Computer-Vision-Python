"""Render eye-movement and blink checks for a milestone .blend, without saving.

Turns the LeftEye/RightEye bones by the VRM look-at maximums (read from the file)
in each direction, and renders the Blink and Joy expressions' shape keys.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender -b models/character_v1.blend \
        --python scripts/render_eye_test.py -- renders/v1/eye_test
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))

from render_previews import View, prepare_scene, render_view, script_args  # noqa: E402

logger = logging.getLogger("render_eye_test")

FACE_VIEW = View("face", (0.0, -1.0, 0.03), "face", (640, 640))
EYE_BONES = ("LeftEye", "RightEye")


def turn_eyes(arm: bpy.types.Object, yaw_deg: float, pitch_deg: float) -> None:
    """Rotate both eye bones about their own pivots. Positive yaw looks to the model's left
    (+X), positive pitch looks up. The model faces -Y with Z up."""
    rotation = Matrix.Rotation(math.radians(yaw_deg), 4, "Z") @ Matrix.Rotation(math.radians(-pitch_deg), 4, "X")
    for name in EYE_BONES:
        bone = arm.pose.bones[name]
        head = bone.bone.head_local
        bone.matrix = Matrix.Translation(head) @ rotation @ Matrix.Translation(-head) @ bone.bone.matrix_local
    bpy.context.view_layer.update()


def set_expression(vrm0: bpy.types.PropertyGroup, name: str | None) -> None:
    """Apply one VRM expression's shape binds (or none) to the face shape keys."""
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.data.shape_keys:
            for key in obj.data.shape_keys.key_blocks[1:]:
                key.value = 0.0
    if name is None:
        return
    group = next(g for g in vrm0.blend_shape_master.blend_shape_groups if g.name == name)
    for bind in group.binds:
        obj = bpy.data.objects[bind.mesh.mesh_object_name]
        obj.data.shape_keys.key_blocks[bind.index].value = min(bind.weight, 1.0)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = script_args()
    if len(args) != 1:
        logger.error("Usage: blender -b <file.blend> --python render_eye_test.py -- <output_dir>")
        return 2
    out_dir = Path(args[0]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    vrm0 = arm.data.vrm_addon_extension.vrm0
    first_person = vrm0.first_person
    outer = first_person.look_at_horizontal_outer.y_range
    up = first_person.look_at_vertical_up.y_range
    down = first_person.look_at_vertical_down.y_range
    logger.info("Look-at maximums: horizontal %.1f, up %.1f, down %.1f", outer, up, down)

    camera = prepare_scene()
    shots = [
        ("01_center", 0.0, 0.0, None),
        ("02_look_model_left", outer, 0.0, None),
        ("03_look_model_right", -outer, 0.0, None),
        ("04_look_up", 0.0, up, None),
        ("05_look_down", 0.0, -down, None),
        ("06_blink", 0.0, 0.0, "Blink"),
        ("07_joy", 0.0, 0.0, "Joy"),
    ]
    for name, yaw, pitch, expression in shots:
        turn_eyes(arm, yaw, pitch)
        set_expression(vrm0, expression)
        render_view(camera, FACE_VIEW, out_dir / f"{name}.png")
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
