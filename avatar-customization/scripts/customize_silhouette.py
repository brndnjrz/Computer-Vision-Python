"""Phase 6: a sleeker outline. Shortens the hanging kimono sleeve flaps and the long back panel.

What it does, in plain terms:
Every flap and panel hangs from a chain of physics bones ("+Sleeve...", "+HemB..."). This script
makes those bones shorter and pulls the fabric up with them, the way the armature would if you
scaled the bones along their length. Each vertex moves by the same blend of bones that already
moves it, so the cloth compresses smoothly toward the arm or waist.

Nothing is deleted and no vertices are added: the sleeve trim, the panel's cyan corner ornaments,
the vertex weights, every shape key and the spring-bone groups all stay. The printed pattern on
the shortened parts is compressed to match (an honest trade-off for keeping the trim).

The bones' rest positions are moved to match, so the rig and the mesh agree, and spring physics
keeps working on the shorter chains. Humanoid bones are never touched.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender -b models/character_v9.blend \
        --python scripts/customize_silhouette.py -- models/character_v10.blend [--sleeve 0.35] [--hem 0.42]
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))

from texture_tools import save_milestone, script_args  # noqa: E402

logger = logging.getLogger("customize_silhouette")

# Each chain is shortened from its first listed bone downward. Bones that start a chain at the
# body (the first back-panel bone at the waist, the shoulder stub) are left at full length.
SLEEVE_BONES = (
    "+SleeveB_R_A31", "+SleeveB_R_A32", "+SleeveB_R_A33",  # right sleeve, upper-arm flap
    "+SleeveB_R_A41", "+SleeveB_R_A42", "+SleeveB_R_A43",  # right sleeve, forearm flap
    "+SleeveB_L_A21", "+SleeveB_L_A22", "+SleeveB_L_A23",  # left flap under the shoulder armor
)
HEM_BONES = (
    "+HemB_L_B02", "+HemB_L_B03", "+HemB_L_B04",  # back panel, centre strips
    "+HemB_R_B02", "+HemB_R_B03", "+HemB_R_B04",
    "+HemB_L_C12", "+HemB_L_C13", "+HemB_L_C14",  # back panel, side strips
    "+HemB_R_C12", "+HemB_R_C13", "+HemB_R_C14",
)
DEFAULT_SLEEVE_SCALE = 0.35  # flaps keep 35% of their length: about 16 cm instead of 47 cm
DEFAULT_HEM_SCALE = 0.42  # panel ends around mid-thigh instead of the shins
MAX_ROLL_DRIFT = 1e-4  # bone orientation must not change, only length


def parse_options(args: list[str]) -> tuple[Path, float, float]:
    target, sleeve, hem = None, DEFAULT_SLEEVE_SCALE, DEFAULT_HEM_SCALE
    it = iter(args)
    for arg in it:
        if arg == "--sleeve":
            sleeve = float(next(it))
        elif arg == "--hem":
            hem = float(next(it))
        elif target is None:
            target = Path(arg).resolve()
        else:
            raise ValueError(f"Unexpected argument {arg!r}")
    if target is None:
        raise ValueError("Missing output .blend path")
    for name, value in (("--sleeve", sleeve), ("--hem", hem)):
        if not 0.05 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0.05 and 1.0, got {value}")
    return target, sleeve, hem


def bone_transforms(armature: bpy.types.Object, scales: dict[str, float]) -> tuple[dict[str, np.ndarray], dict]:
    """Per-bone 4x4 maps (armature space) from the old rest shape to the shortened one.

    A scaled bone keeps its head (after its parent has moved it) and its orientation, and is
    shrunk along its own length. Bones below a scaled bone follow it.
    """
    maps: dict[str, np.ndarray] = {}
    new_rest: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for bone in armature.data.bones:  # parents always come before children here
        parent_map = maps.get(bone.parent.name) if bone.parent else None
        scale = scales.get(bone.name, 1.0)
        if parent_map is None and scale == 1.0:
            continue
        local = np.array(bone.matrix_local)
        head = np.array(bone.head_local)
        tail = np.array(bone.tail_local)
        new_head = (parent_map @ np.append(head, 1.0))[:3] if parent_map is not None else head
        new_local = local.copy()
        new_local[:3, 3] = new_head
        maps[bone.name] = new_local @ np.diag([1.0, scale, 1.0, 1.0]) @ np.linalg.inv(local)
        new_rest[bone.name] = (new_head, new_head + scale * (tail - head))
    return maps, new_rest


def deform_mesh(obj: bpy.types.Object, armature: bpy.types.Object, maps: dict[str, np.ndarray]) -> int:
    """Move each vertex by its own weighted blend of the bone maps. Returns vertices moved."""
    mesh = obj.data
    groups = {g.index: g.name for g in obj.vertex_groups}
    affected = {i for i, name in groups.items() if name in maps}
    if not affected:
        return 0

    n = len(mesh.vertices)
    total = np.zeros(n)
    blend = np.zeros((n, 4, 4))
    for v in mesh.vertices:
        for g in v.groups:
            if g.weight <= 0.0 or g.group not in groups:
                continue
            total[v.index] += g.weight
            name = groups[g.group]
            blend[v.index] += g.weight * (maps[name] if name in maps else np.eye(4))
    moving = np.zeros(n, dtype=bool)
    for v in mesh.vertices:
        moving[v.index] = any(g.group in affected and g.weight > 0.0 for g in v.groups)
    blend[moving] /= total[moving][:, None, None]

    # Work in armature space so the maps apply directly.
    to_arm = np.array(armature.matrix_world.inverted() @ obj.matrix_world)
    from_arm = np.linalg.inv(to_arm)
    per_vertex = from_arm @ blend[moving] @ to_arm

    def apply(co: np.ndarray) -> np.ndarray:
        out = co.copy()
        homogeneous = np.c_[co[moving], np.ones(int(moving.sum()))]
        out[moving] = np.einsum("nij,nj->ni", per_vertex, homogeneous)[:, :3]
        return out

    if mesh.shape_keys:
        for key in mesh.shape_keys.key_blocks:
            co = np.empty(n * 3, dtype=np.float32)
            key.data.foreach_get("co", co)
            key.data.foreach_set("co", apply(co.reshape(n, 3)).astype(np.float32).ravel())
    co = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    mesh.vertices.foreach_set("co", apply(co.reshape(n, 3)).astype(np.float32).ravel())
    mesh.update()
    return int(moving.sum())


def move_rest_bones(armature: bpy.types.Object, new_rest: dict) -> None:
    before = {name: armature.data.bones[name].matrix_local.to_3x3().copy() for name in new_rest}
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    edit = armature.data.edit_bones
    for name, (head, tail) in new_rest.items():  # insertion order is parent-first
        edit[name].head = head
        edit[name].tail = tail
    bpy.ops.object.mode_set(mode="OBJECT")
    for name, rot in before.items():
        drift = max(abs(a - b) for ra, rb in zip(rot, armature.data.bones[name].matrix_local.to_3x3()) for a, b in zip(ra, rb))
        if drift > MAX_ROLL_DRIFT:
            raise RuntimeError(f"Bone {name} changed orientation by {drift:.2e}; refusing to save")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        target, sleeve, hem = parse_options(script_args())
    except ValueError as error:
        logger.error("%s", error)
        logger.error("Usage: blender -b <in.blend> --python customize_silhouette.py -- <out.blend> [--sleeve S] [--hem H]")
        return 2
    if target.exists():
        logger.error("%s already exists; milestones are never overwritten", target)
        return 1

    armature = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    missing = [b for b in SLEEVE_BONES + HEM_BONES if b not in armature.data.bones]
    if missing:
        logger.error("Bones not found: %s", missing)
        return 1
    humanoid = {b.node.bone_name for b in armature.data.vrm_addon_extension.vrm0.humanoid.human_bones}
    scales = {b: sleeve for b in SLEEVE_BONES} | {b: hem for b in HEM_BONES}
    maps, new_rest = bone_transforms(armature, scales)
    touched_humanoid = humanoid & set(new_rest)
    if touched_humanoid:
        logger.error("Would move humanoid bones %s; refusing", sorted(touched_humanoid))
        return 1
    logger.info("Sleeve flaps scaled to %.0f%%, back panel to %.0f%%; %d bones re-rested",
                100 * sleeve, 100 * hem, len(new_rest))

    for obj in bpy.data.objects:
        if obj.type == "MESH" and any(m.type == "ARMATURE" and m.object == armature for m in obj.modifiers):
            moved = deform_mesh(obj, armature, maps)
            if moved:
                logger.info("%s: %d vertices moved (vertex count unchanged: %d)", obj.name, moved, len(obj.data.vertices))
    move_rest_bones(armature, new_rest)

    save_milestone(target)
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
