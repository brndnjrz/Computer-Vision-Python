"""Render every VRM expression (shape binds and _Color material binds) as a face close-up,
without saving.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender -b models/character_v5.blend \
        --python scripts/render_expressions.py -- renders/v5/expressions [1.0 0.5 ...]
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))

from render_previews import View, prepare_scene, render_view, script_args  # noqa: E402

logger = logging.getLogger("render_expressions")

FACE_VIEW = View("face", (0.0, -1.0, 0.03), "face", (640, 640))


def reset(defaults: dict[str, tuple[float, float, float, float]]) -> None:
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.data.shape_keys:
            for key in obj.data.shape_keys.key_blocks[1:]:
                key.value = 0.0
    for name, colour in defaults.items():
        bpy.data.materials[name].vrm_addon_extension.mtoon1.pbr_metallic_roughness.base_color_factor = colour


def apply(group: bpy.types.PropertyGroup, strength: float,
          defaults: dict[str, tuple[float, float, float, float]]) -> None:
    for bind in group.binds:
        key = bpy.data.objects[bind.mesh.mesh_object_name].data.shape_keys.key_blocks[bind.index]
        key.value = min(bind.weight * strength, 1.0)
    for value in group.material_values:
        if value.property_name != "_Color" or value.material is None:
            continue
        start = defaults[value.material.name]
        target = tuple(value.target_value_as_rgba)
        mixed = tuple(a + (b - a) * strength for a, b in zip(start, target))
        value.material.vrm_addon_extension.mtoon1.pbr_metallic_roughness.base_color_factor = mixed


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = script_args()
    if not args:
        logger.error("Usage: blender -b <file.blend> --python render_expressions.py -- <output_dir> [strengths...]")
        return 2
    out_dir = Path(args[0]).resolve()
    strengths = [float(a) for a in args[1:]] or [1.0]
    out_dir.mkdir(parents=True, exist_ok=True)

    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    groups = arm.data.vrm_addon_extension.vrm0.blend_shape_master.blend_shape_groups
    defaults = {
        v.material.name: tuple(v.material.vrm_addon_extension.mtoon1.pbr_metallic_roughness.base_color_factor)
        for g in groups for v in g.material_values if v.material is not None
    }
    camera = prepare_scene()
    reset(defaults)
    render_view(camera, FACE_VIEW, out_dir / "00_neutral.png")
    for index, group in enumerate(groups, start=1):
        if not group.binds and not group.material_values:
            continue
        for strength in strengths:
            reset(defaults)
            apply(group, strength, defaults)
            suffix = "" if len(strengths) == 1 else f"_{int(strength * 100):03d}"
            name = re.sub(r"[^A-Za-z0-9_.-]+", "_", group.name)
            render_view(camera, FACE_VIEW, out_dir / f"{index:02d}_{name}{suffix}.png")
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
