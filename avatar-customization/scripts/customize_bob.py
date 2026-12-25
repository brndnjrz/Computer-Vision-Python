"""Phase 6: chin-length bob. Removes the braid and cuts the remaining hair just below the chin.

What it does, in plain terms:
1. Deletes the braid and everything hanging from it (its ribbon and tassel). These are the
   mesh pieces driven by the braid bones below its root (+HairB_L_B02 and further).
2. Cuts every other hair piece along a plane just under the chin. The plane is tilted, so the
   cut is a little lower at the front than at the back (a slight A-line), and everything
   below it is removed. Only hair pieces are cut. The face, ornaments and clothing are untouched.
3. Curls the last few centimetres of each cut end slightly in toward the head, so the ends
   round under like a bob instead of stopping flat.
4. Removes the braid's spring-bone group (the bones stay; they no longer carry any mesh).

Hair pieces are found the same way as in customize_hair.py, against the ORIGINAL hair texture,
because the current texture is already silver.

Shape keys on the body mesh (the brows) are kept. New vertices made by the cut are checked
and pinned to the rest shape, so no brow expression can pull them.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender -b models/character_v8.blend \
        --python scripts/customize_bob.py -- textures/original/Hair_Diffuse.png models/character_v9.blend
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))

from customize_hair import BODY_MESH, HAIR_MATERIAL, is_hair  # noqa: E402
from texture_tools import find_islands, load_png, save_milestone, script_args, smoothstep  # noqa: E402

logger = logging.getLogger("customize_bob")

BRAID_PREFIX = "+HairB_L_B"
BRAID_ROOT = "+HairB_L_B01"  # stays: it also drives part of the hair cap
BRAID_SPRING_COMMENT = "Hair braid"

CUT_Z_M = 1.572  # cut height at y = 0 (the chin is at about 1.57)
CUT_SLOPE = 0.10  # cut rises this much per metre toward the back
CURL_BAND_M = 0.05  # the last 5 cm above the cut curl in
CURL_IN_M = 0.010  # up to 1 cm in toward the head at the very end
HEAD_AXIS = (0.0, -0.03)  # x, y of the vertical axis the ends curl toward
STRAY_SHAPE_DELTA_M = 0.01  # brow keys move at most 6.5 mm; anything larger is a cut artefact


def cut_plane() -> tuple[Vector, Vector]:
    normal = Vector((0.0, -CUT_SLOPE, 1.0)).normalized()
    return Vector((0.0, 0.0, CUT_Z_M)), normal


def components(bm: bmesh.types.BMesh) -> list[list[bmesh.types.BMFace]]:
    seen: set[int] = set()
    out = []
    for face in bm.faces:
        if face.index in seen:
            continue
        seen.add(face.index)
        stack, comp = [face], []
        while stack:
            f = stack.pop()
            comp.append(f)
            for edge in f.edges:
                for g in edge.link_faces:
                    if g.index not in seen:
                        seen.add(g.index)
                        stack.append(g)
        out.append(comp)
    return out


def dominant_bone(faces: list[bmesh.types.BMFace], deform, names: dict[int, str]) -> str:
    totals: dict[str, float] = {}
    for vert in {v for f in faces for v in f.verts}:
        for group, weight in vert[deform].items():
            totals[names[group]] = totals.get(names[group], 0.0) + weight
    return max(totals, key=totals.get) if totals else ""


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = script_args()
    if len(args) != 2:
        logger.error("Usage: blender -b <in.blend> --python customize_bob.py -- <original Hair_Diffuse.png> <out.blend>")
        return 2
    original_texture, target = Path(args[0]).resolve(), Path(args[1]).resolve()
    if target.exists():
        logger.error("%s already exists; milestones are never overwritten", target)
        return 1

    obj = bpy.data.objects[BODY_MESH]
    to_local = obj.matrix_world.inverted()
    names = {g.index: g.name for g in obj.vertex_groups}
    vertex_count_before = len(obj.data.vertices)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    deform = bm.verts.layers.deform.active

    # 1. The braid: every piece whose main bone is a braid bone below the root.
    braid_faces = []
    for comp in components(bm):
        bone = dominant_bone(comp, deform, names)
        if bone.startswith(BRAID_PREFIX) and bone != BRAID_ROOT:
            braid_faces.extend(comp)
    braid_verts = list({v for f in braid_faces for v in f.verts})
    logger.info("Braid: %d faces, %d vertices removed", len(braid_faces), len(braid_verts))

    # 2. Hair pieces to cut (classified against the original texture).
    islands = find_islands(obj, bm, HAIR_MATERIAL, load_png(original_texture))
    braid_set = set(braid_faces)
    hair_faces = [f for island in islands if is_hair(island) for f in island.faces if f not in braid_set]
    logger.info("Hair pieces to cut: %d faces", len(hair_faces))
    bmesh.ops.delete(bm, geom=braid_verts, context="VERTS")

    hair_faces = [f for f in hair_faces if f.is_valid]
    plane_co, plane_no = cut_plane()
    local_co = to_local @ plane_co
    local_no = (to_local.to_3x3() @ plane_no).normalized()
    # Mark hair vertices for the curl step. New vertices on the cut line lie between two
    # marked vertices, so they inherit the mark.
    hair_layer = bm.verts.layers.int.new("bob_hair")
    hair_faces = [f for f in hair_faces if f.is_valid]
    hair_verts = list({v for f in hair_faces for v in f.verts})
    for v in hair_verts:
        v[hair_layer] = 1
    geom = hair_verts + list({e for f in hair_faces for e in f.edges}) + hair_faces
    result = bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-6, plane_co=local_co, plane_no=local_no, clear_inner=True)
    cut_verts = [g for g in result["geom_cut"] if isinstance(g, bmesh.types.BMVert) and g.is_valid]
    logger.info("Cut: %d new vertices along the cut line", len(cut_verts))
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    mesh = obj.data
    hair_index = np.array([i for i, a in enumerate(mesh.attributes["bob_hair"].data) if a.value == 1])
    mesh.attributes.remove(mesh.attributes["bob_hair"])
    logger.info("Body mesh vertices: %d -> %d", vertex_count_before, len(mesh.vertices))

    # Pin any vertex whose shape-key offset is not a real brow move (new cut vertices).
    keys = mesh.shape_keys.key_blocks
    basis = np.array([k.co[:] for k in keys[0].data])
    for key in keys[1:]:
        co = np.array([k.co[:] for k in key.data])
        stray = np.linalg.norm(co - basis, axis=1) > STRAY_SHAPE_DELTA_M
        if stray.any():
            logger.info("Shape key %s: %d stray vertices pinned to rest", key.name, int(stray.sum()))
            co[stray] = basis[stray]
            key.data.foreach_set("co", co.astype(np.float32).ravel())

    # 3. Curl the ends in. Applied to every shape key so expressions stay consistent.
    rotation = np.array(obj.matrix_world.to_3x3())
    translation = np.array(obj.matrix_world.translation)
    world = basis[hair_index] @ rotation.T + translation
    plane_height = CUT_Z_M + CUT_SLOPE * world[:, 1]
    above = world[:, 2] - plane_height
    weight = (1.0 - smoothstep(0.0, CURL_BAND_M, above)) ** 2
    radial = world[:, :2] - np.array(HEAD_AXIS)
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-6)
    world_delta = np.zeros_like(world)
    world_delta[:, :2] = -radial * (CURL_IN_M * weight)[:, None]
    local_delta = world_delta @ np.linalg.inv(rotation).T
    moved = int((weight > 1e-4).sum())
    for key in keys:
        co = np.array([k.co[:] for k in key.data])
        co[hair_index] += local_delta
        key.data.foreach_set("co", co.astype(np.float32).ravel())
    co = basis.copy()
    co[hair_index] += local_delta
    mesh.vertices.foreach_set("co", co.astype(np.float32).ravel())
    mesh.update()
    logger.info("Curl: %d hair vertices moved in, up to %.0f mm", moved, 1000 * CURL_IN_M)

    # 4. The braid's spring group no longer has anything to move.
    armature = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    groups = armature.data.vrm_addon_extension.vrm0.secondary_animation.bone_groups
    for i, group in enumerate(groups):
        if group.comment == BRAID_SPRING_COMMENT:
            groups.remove(i)
            logger.info("Removed spring group %r (its bones are kept)", BRAID_SPRING_COMMENT)
            break

    save_milestone(target)
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
