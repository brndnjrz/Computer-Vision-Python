"""Read-only report on the pieces that make the kimono silhouette: sleeves and the back panel.

For every connected mesh piece on the body mesh it finds the bone that moves it most. Pieces
driven by sleeve, hem or skirt bones (or that hang below the arms) are listed with their size and
position, so a trim can be planned against real numbers. Nothing is saved.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender -b models/character_v9.blend \
        --python scripts/inspect_silhouette.py -- docs/silhouette_v9.json
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from customize_bob import components  # noqa: E402
from customize_hair import BODY_MESH  # noqa: E402
from texture_tools import script_args  # noqa: E402

logger = logging.getLogger("inspect_silhouette")

WATCH_PREFIXES = ("+Sleeve", "+Hem", "+Skirt")


def bone_totals(faces: list[bmesh.types.BMFace], deform, names: dict[int, str]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for vert in {v for f in faces for v in f.verts}:
        for group, weight in vert[deform].items():
            totals[names[group]] = totals.get(names[group], 0.0) + weight
    return totals


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = script_args()
    if len(args) != 1:
        logger.error("Usage: blender -b <in.blend> --python inspect_silhouette.py -- <out.json>")
        return 2
    out = Path(args[0]).resolve()

    obj = bpy.data.objects[BODY_MESH]
    names = {g.index: g.name for g in obj.vertex_groups}
    armature = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    mw = obj.matrix_world

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    deform = bm.verts.layers.deform.active

    pieces = []
    for comp in components(bm):
        totals = bone_totals(comp, deform, names)
        if not totals:
            continue
        watched = {b: w for b, w in totals.items() if b.startswith(WATCH_PREFIXES)}
        share = sum(watched.values()) / sum(totals.values())
        if share < 0.05:
            continue
        verts = list({v for f in comp for v in f.verts})
        co = np.array([tuple(mw @ v.co) for v in verts])
        mats = sorted({obj.material_slots[f.material_index].material.name for f in comp})
        top = sorted(totals.items(), key=lambda kv: -kv[1])[:6]
        pieces.append({
            "faces": len(comp),
            "verts": len(verts),
            "watched_share": round(share, 3),
            "top_bones": [(b, round(w, 1)) for b, w in top],
            "materials": mats,
            "min": [round(x, 3) for x in co.min(axis=0)],
            "max": [round(x, 3) for x in co.max(axis=0)],
        })
    pieces.sort(key=lambda p: -p["faces"])

    bones = {}
    for bone in armature.data.bones:
        if bone.name.startswith(WATCH_PREFIXES) or bone.name in {
            "Left arm", "Left elbow", "Left wrist", "Right arm", "Right elbow", "Right wrist", "Hips", "Spine",
        }:
            head = armature.matrix_world @ bone.head_local
            tail = armature.matrix_world @ bone.tail_local
            bones[bone.name] = {
                "parent": bone.parent.name if bone.parent else None,
                "head": [round(x, 3) for x in head],
                "tail": [round(x, 3) for x in tail],
            }

    secondary = armature.data.vrm_addon_extension.vrm0.secondary_animation
    springs = [{"comment": g.comment, "bones": [b.bone_name for b in g.bones]} for g in secondary.bone_groups]

    report = {
        "body_mesh_verts": len(obj.data.vertices),
        "shape_keys": [k.name for k in obj.data.shape_keys.key_blocks] if obj.data.shape_keys else [],
        "pieces": pieces,
        "bones": bones,
        "spring_groups": springs,
    }
    out.write_text(json.dumps(report, indent=1))
    for p in pieces:
        logger.info("%5d faces share=%.2f z %.2f..%.2f x %.2f..%.2f y %.2f..%.2f %s %s",
                    p["faces"], p["watched_share"], p["min"][2], p["max"][2], p["min"][0], p["max"][0],
                    p["min"][1], p["max"][1], p["materials"], p["top_bones"][:3])
    bm.free()
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
