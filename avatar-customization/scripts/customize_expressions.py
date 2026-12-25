"""Phase 4: new facial shape keys, a blush decal, and VRM expressions built from them.

Shape keys only move existing vertices (no topology change). They are built from the
model's own geometry: winks split the existing blink by side; smiles move the measured
mouth corners; brow shapes move the two brow pieces on the body mesh.

Blush: a thin copy of the cheek surface with a soft pink gradient, invisible (alpha 0) by
default. The Embarrassed expression fades it in with a material colour bind.

Expressions:
- Fixes Blink_L / Blink_R (real one-eye winks), fills Joy / Angry / Sorrow / Fun.
- Adds Surprised (three-vrm maps it to the standard "surprised" with migrateV0Surprised)
  and assistant expressions: Confident, Curious, Thinking, Listening, Amused, Concerned,
  Excited, Focused, Embarrassed, Playful.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender -b models/character_v4.blend \
        --python scripts/customize_expressions.py -- textures/customized models/character_v5.blend
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from texture_tools import (  # noqa: E402
    bone_world,
    hex_rgb,
    replace_image_pixels,
    save_milestone,
    save_png,
    script_args,
)

logger = logging.getLogger("customize_expressions")

FACE_MESH = "vrm-mesh"
BODY_MESH = "vrm-mesh_WithoutBlendShape"
FACE_MATERIAL = "Face 3"
BLUSH_OBJECT = "BlushDecal"

MOUTH_CORNER = np.array([0.0186, -0.1448, 1.605], dtype=np.float32)  # model's left corner, world
CORNER_SIGMA_M = 0.0085
SMILE_MOVE_M = np.array([0.0016, 0.0010, 0.0048], dtype=np.float32)  # outward, back, up
FROWN_MOVE_M = np.array([-0.0005, 0.0, -0.0036], dtype=np.float32)
EYE_WIDE_FACTOR = -0.22  # fraction of the blink motion, reversed

BROW_INNER_X = 0.02
BROW_OUTER_X = 0.075
BROW_RAISE_M = 0.0065
BROW_DOWN_M = 0.0055

BLUSH_COLOUR = "#F07A9A"
BLUSH_OFFSET_M = (0.012, -0.030)
BLUSH_EXTENT_M = (0.034, 0.020)  # half-width / half-height of each cheek patch
BLUSH_LIFT_M = 0.0007
BLUSH_ALPHA_ON = 0.75

# Expression name -> (preset, {shape key: weight}, blush alpha or None)
EXPRESSIONS: dict[str, tuple[str, dict[str, float], float | None]] = {
    "Joy": ("joy", {"Smile": 1.0, "Blink Happy": 0.55}, None),
    "Angry": ("angry", {"BrowDownLeft": 1.0, "BrowDownRight": 1.0, "Frown": 0.6, "vrc.blink_left": 0.15}, None),
    "Sorrow": ("sorrow", {"BrowInnerUp": 1.0, "Frown": 0.7, "vrc.blink_left": 0.2}, None),
    "Fun": ("fun", {"Smile": 0.7, "Blink Happy": 0.35}, None),
    "Blink_L": ("blink_l", {"WinkLeft": 1.0}, None),
    "Blink_R": ("blink_r", {"WinkRight": 1.0}, None),
    "Surprised": ("unknown", {"EyeWide": 1.0, "BrowUpLeft": 1.0, "BrowUpRight": 1.0, "vrc.v_oh": 0.45}, None),
    "Confident": ("unknown", {"SmileLeft": 0.75, "Smile": 0.2, "BrowUpRight": 0.3, "vrc.blink_left": 0.1}, None),
    "Curious": ("unknown", {"BrowUpLeft": 1.0, "EyeWide": 0.35, "vrc.v_ou": 0.1}, None),
    "Thinking": ("unknown", {"vrc.blink_left": 0.25, "vrc.v_ou": 0.22, "BrowDownRight": 0.35, "BrowUpLeft": 0.25}, None),
    "Listening": ("unknown", {"EyeWide": 0.15, "BrowUpLeft": 0.2, "BrowUpRight": 0.2, "Smile": 0.15}, None),
    "Amused": ("unknown", {"Smile": 0.6, "Blink Happy": 0.25}, None),
    "Concerned": ("unknown", {"BrowInnerUp": 0.8, "Frown": 0.25}, None),
    "Excited": ("unknown", {"Smile": 1.0, "EyeWide": 0.6, "vrc.v_aa": 0.3, "BrowUpLeft": 0.5, "BrowUpRight": 0.5}, None),
    "Focused": ("unknown", {"vrc.blink_left": 0.3, "BrowDownLeft": 0.35, "BrowDownRight": 0.35}, None),
    "Embarrassed": ("unknown", {"Smile": 0.2, "vrc.blink_left": 0.15, "BrowInnerUp": 0.4}, BLUSH_ALPHA_ON),
    "Playful": ("unknown", {"HappyWinkLeft": 1.0, "SmileLeft": 0.8, "vrc.v_ih": 0.1}, None),
}


def world_matrix(obj: bpy.types.Object) -> np.ndarray:
    return np.array(obj.matrix_world)[:3, :3].astype(np.float32)


def key_coords(key: bpy.types.ShapeKey) -> np.ndarray:
    coords = np.empty(len(key.data) * 3, dtype=np.float32)
    key.data.foreach_get("co", coords)
    return coords.reshape(-1, 3)


def add_shape_key(obj: bpy.types.Object, name: str, world_delta: np.ndarray) -> None:
    """Add a shape key = basis + delta (delta given in world space)."""
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    if name in obj.data.shape_keys.key_blocks:
        raise ValueError(f"{obj.name} already has a shape key named {name!r}")
    basis = key_coords(obj.data.shape_keys.reference_key)
    local_delta = world_delta @ np.linalg.inv(world_matrix(obj)).T
    key = obj.shape_key_add(name=name, from_mix=False)
    key.data.foreach_set("co", (basis + local_delta).astype(np.float32).ravel())
    key.value = 0.0
    moved = int((np.linalg.norm(world_delta, axis=1) > 1e-5).sum())
    logger.info("Shape key %s.%s: %d vertices moved (max %.1f mm)", obj.name, name, moved,
                1000 * float(np.linalg.norm(world_delta, axis=1).max()))


def build_face_keys() -> None:
    face = bpy.data.objects[FACE_MESH]
    matrix = world_matrix(face)
    keys = face.data.shape_keys.key_blocks
    basis = key_coords(keys["Basis"]) @ matrix.T

    def delta(name: str) -> np.ndarray:
        return key_coords(keys[name]) @ matrix.T - basis

    left = (basis[:, 0] > 0)[:, None]
    blink = delta("vrc.blink_left")
    happy = delta("Blink Happy")
    add_shape_key(face, "WinkLeft", blink * left)
    add_shape_key(face, "WinkRight", blink * ~left)
    add_shape_key(face, "HappyWinkLeft", happy * left)
    add_shape_key(face, "HappyWinkRight", happy * ~left)
    add_shape_key(face, "EyeWide", blink * EYE_WIDE_FACTOR)

    def corner_weight(side: float) -> np.ndarray:
        corner = MOUTH_CORNER * np.array([side, 1.0, 1.0], dtype=np.float32)
        return np.exp(-0.5 * (np.linalg.norm(basis - corner, axis=1) / CORNER_SIGMA_M) ** 2)[:, None]

    def corner_move(side: float, move: np.ndarray) -> np.ndarray:
        return corner_weight(side) * (move * np.array([side, 1.0, 1.0], dtype=np.float32))

    add_shape_key(face, "Smile", corner_move(1.0, SMILE_MOVE_M) + corner_move(-1.0, SMILE_MOVE_M))
    add_shape_key(face, "SmileLeft", corner_move(1.0, SMILE_MOVE_M))
    add_shape_key(face, "Frown", corner_move(1.0, FROWN_MOVE_M) + corner_move(-1.0, FROWN_MOVE_M))


def brow_vertices(body: bpy.types.Object) -> np.ndarray:
    bm = bmesh.new()
    bm.from_mesh(body.data)
    uv = bm.loops.layers.uv.active
    slots = {i for i, s in enumerate(body.material_slots) if s.material and s.material.name == FACE_MATERIAL}
    verts: set[int] = set()
    for face in bm.faces:
        if face.material_index in slots and min(l[uv].uv.y for l in face.loops) > 0.9:
            verts.update(v.index for v in face.verts)
    bm.free()
    return np.array(sorted(verts))


def build_brow_keys() -> None:
    body = bpy.data.objects[BODY_MESH]
    matrix = world_matrix(body)
    coords = np.array([v.co[:] for v in body.data.vertices], dtype=np.float32) @ matrix.T
    brows = brow_vertices(body)
    logger.info("Brow vertices: %d", len(brows))
    x = coords[:, 0]
    outer = np.clip((np.abs(x) - BROW_INNER_X) / (BROW_OUTER_X - BROW_INNER_X), 0.0, 1.0)
    inner = 1.0 - outer
    side = np.sign(x)
    on_brow = np.zeros(len(coords), dtype=bool)
    on_brow[brows] = True

    def make(selector: np.ndarray, dx: np.ndarray, dz: np.ndarray) -> np.ndarray:
        delta = np.zeros_like(coords)
        delta[:, 0] = np.where(selector, dx, 0.0)
        delta[:, 2] = np.where(selector, dz, 0.0)
        return delta

    zero = np.zeros(len(coords), dtype=np.float32)
    for label, s in (("Left", 1.0), ("Right", -1.0)):
        this_side = on_brow & (side == s)
        add_shape_key(body, f"BrowUp{label}", make(this_side, zero, np.full(len(coords), BROW_RAISE_M)))
        add_shape_key(body, f"BrowDown{label}",
                      make(this_side, -side * 0.0015 * inner, -BROW_DOWN_M * inner + 0.0005 * outer))
    add_shape_key(body, "BrowInnerUp", make(on_brow, zero, BROW_RAISE_M * inner - 0.001 * outer))


def blush_texture(size: int = 256) -> np.ndarray:
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    r = np.hypot((xs + 0.5) / size - 0.5, (ys + 0.5) / size - 0.5) / 0.5
    alpha = np.clip(np.exp(-0.5 * (r / 0.42) ** 2) - 0.06, 0.0, 1.0) / 0.94
    rgb = np.broadcast_to(hex_rgb(BLUSH_COLOUR), (size, size, 3))
    return np.concatenate([rgb, alpha[..., None]], axis=-1).astype(np.float32)


def build_blush_decal(armature: bpy.types.Object, texture_dir: Path) -> bpy.types.Material:
    face = bpy.data.objects[FACE_MESH]
    matrix = np.array(face.matrix_world)
    eyes = [bone_world(armature, "LeftEye"), bone_world(armature, "RightEye")]
    src = bmesh.new()
    src.from_mesh(face.data)
    src.verts.ensure_lookup_table()
    rot = matrix[:3, :3]
    world = np.array([v.co[:] for v in src.verts]) @ rot.T + matrix[:3, 3]
    normals = np.array([v.normal[:] for v in src.verts]) @ rot.T

    out = bmesh.new()
    uv_layer = out.loops.layers.uv.new("UVMap")
    for eye in eyes:
        side = np.sign(eye[0])
        cx, cz = eye[0] + side * BLUSH_OFFSET_M[0], eye[2] + BLUSH_OFFSET_M[1]
        u = (world[:, 0] - cx) / BLUSH_EXTENT_M[0]
        v = (world[:, 2] - cz) / BLUSH_EXTENT_M[1]
        inside = (np.abs(u) <= 1) & (np.abs(v) <= 1) & (normals[:, 1] < -0.35)
        mapping: dict[int, bmesh.types.BMVert] = {}
        for f in src.faces:
            if not all(inside[vert.index] for vert in f.verts):
                continue
            new_verts = []
            for vert in f.verts:
                if vert.index not in mapping:
                    position = world[vert.index] + normals[vert.index] * BLUSH_LIFT_M
                    mapping[vert.index] = out.verts.new(position.tolist())
                new_verts.append(mapping[vert.index])
            new_face = out.faces.new(new_verts)
            for loop in new_face.loops:
                index = next(k for k, val in mapping.items() if val is loop.vert)
                loop[uv_layer].uv = (0.5 + 0.5 * u[index] * side, 0.5 + 0.5 * v[index])
        logger.info("Blush patch (%s cheek): %d faces", "left" if side > 0 else "right", len(mapping))
    src.free()

    mesh = bpy.data.meshes.new(BLUSH_OBJECT)
    out.to_mesh(mesh)
    out.free()
    obj = bpy.data.objects.new(BLUSH_OBJECT, mesh)
    face.users_collection[0].objects.link(obj)
    obj.parent = armature
    group = obj.vertex_groups.new(name="Head")
    group.add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    modifier = obj.modifiers.new("Armature", "ARMATURE")
    modifier.object = armature

    pixels = blush_texture()
    save_png(pixels, texture_dir / "Blush.png")
    image = bpy.data.images.new("Blush", pixels.shape[1], pixels.shape[0], alpha=True)
    replace_image_pixels(image, pixels)

    material = bpy.data.materials.new("Blush")
    mesh.materials.append(material)
    bpy.ops.vrm.convert_material_to_mtoon1(material_name=material.name)
    mtoon1 = material.vrm_addon_extension.mtoon1
    mtoon1.enabled = True  # the operator builds the nodes but leaves the export flag off
    mtoon1.alpha_mode = "BLEND"
    mtoon1.double_sided = False
    mtoon1.pbr_metallic_roughness.base_color_factor = (1.0, 1.0, 1.0, 0.0)
    mtoon1.pbr_metallic_roughness.base_color_texture.index.source = image
    mtoon = mtoon1.extensions.vrmc_materials_mtoon
    mtoon.shade_color_factor = (1.0, 1.0, 1.0)
    mtoon.shade_multiply_texture.index.source = image
    logger.info("Blush material: MToon, alpha %s, default alpha 0", mtoon1.alpha_mode)
    return material


def build_expressions(vrm0: bpy.types.PropertyGroup, blush_material: bpy.types.Material) -> None:
    groups = vrm0.blend_shape_master.blend_shape_groups
    by_name = {g.name: g for g in groups}
    face_keys = set(bpy.data.objects[FACE_MESH].data.shape_keys.key_blocks.keys())
    body_keys = set(bpy.data.objects[BODY_MESH].data.shape_keys.key_blocks.keys())
    for name, (preset, binds, blush_alpha) in EXPRESSIONS.items():
        group = by_name.get(name)
        if group is None:
            group = groups.add()
            group.name = name
            group.preset_name = preset
        group.binds.clear()
        group.material_values.clear()
        for shape, weight in binds.items():
            mesh = FACE_MESH if shape in face_keys else BODY_MESH if shape in body_keys else None
            if mesh is None:
                raise ValueError(f"{name}: shape key {shape!r} not found")
            bind = group.binds.add()
            bind.mesh.mesh_object_name = mesh
            bind.index = shape
            bind.weight = weight
        if blush_alpha is not None:
            value = group.material_values.add()
            value.material = blush_material
            value.property_name = "_Color"
            value.target_value_as_rgba = (1.0, 1.0, 1.0, blush_alpha)
        logger.info("Expression %-11s (%s): %s%s", name, preset, binds,
                    f" + blush alpha {blush_alpha}" if blush_alpha is not None else "")


def reset_shape_keys() -> None:
    """Every shape key must be off at rest. The exporter writes current values as the file's
    defaults, and a shape no expression controls would then stay on in the app forever."""
    for name in (FACE_MESH, BODY_MESH):
        for key in bpy.data.objects[name].data.shape_keys.key_blocks[1:]:
            if key.value != 0.0:
                logger.warning("Shape key %s.%s was %.2f at rest; set to 0", name, key.name, key.value)
                key.value = 0.0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = script_args()
    if len(args) != 2:
        logger.error("Usage: blender -b <in.blend> --python customize_expressions.py -- <texture_dir> <out.blend>")
        return 2
    texture_dir, target = (Path(a).resolve() for a in args)
    if target.exists():
        logger.error("%s already exists; milestones are never overwritten", target)
        return 1
    armature = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    build_face_keys()
    build_brow_keys()
    blush = build_blush_decal(armature, texture_dir)
    build_expressions(armature.data.vrm_addon_extension.vrm0, blush)
    reset_shape_keys()
    save_milestone(target)
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
