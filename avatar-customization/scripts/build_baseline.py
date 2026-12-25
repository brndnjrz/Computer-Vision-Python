"""Import the original VRM into an empty scene, inventory it, and save a baseline .blend.

Run headless so it never touches an open Blender session:
    /Applications/Blender.app/Contents/MacOS/Blender -b --python scripts/build_baseline.py -- \
        originals/character.vrm models/character_baseline.blend docs/blender_inventory.json

The VRM Add-on must be enabled in Blender's preferences (it is loaded from the
user's preferences, so do not pass --factory-startup).
"""

from __future__ import annotations

import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import bpy

logger = logging.getLogger("build_baseline")


def script_args() -> list[str]:
    """Return the arguments passed after ``--`` on the Blender command line."""
    return sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []


def clear_scene() -> None:
    """Remove every object and orphaned data block so the import starts clean."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for collection in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras, bpy.data.lights, bpy.data.images):
        for block in list(collection):
            if block.users == 0:
                collection.remove(block)


def mesh_report(obj: bpy.types.Object) -> dict[str, Any]:
    """Describe a mesh: size, materials per face, UV extents per material, weights on key bones."""
    mesh = obj.data
    faces_per_material: Counter[str] = Counter()
    uv_bounds: dict[str, list[float]] = {}
    uv_layer = mesh.uv_layers.active
    for poly in mesh.polygons:
        slot = obj.material_slots[poly.material_index] if obj.material_slots else None
        name = slot.material.name if slot and slot.material else "<none>"
        faces_per_material[name] += 1
        if uv_layer is None:
            continue
        bounds = uv_bounds.setdefault(name, [1e9, 1e9, -1e9, -1e9])
        for loop_index in poly.loop_indices:
            u, v = uv_layer.data[loop_index].uv
            bounds[0], bounds[1] = min(bounds[0], u), min(bounds[1], v)
            bounds[2], bounds[3] = max(bounds[2], u), max(bounds[3], v)

    group_names = {g.index: g.name for g in obj.vertex_groups}
    weighted: Counter[str] = Counter()
    for vertex in mesh.vertices:
        for g in vertex.groups:
            if g.weight > 0.01:
                weighted[group_names[g.group]] += 1
    interesting = ("Eye", "Head", "Hair", "Skirt", "Hem", "Sleeve", "Breast", "Bowknot", "EyeBone")
    key_weights = {
        name: count for name, count in sorted(weighted.items()) if any(word in name for word in interesting)
    }

    shape_keys = []
    if mesh.shape_keys:
        basis = mesh.shape_keys.reference_key
        for key in mesh.shape_keys.key_blocks:
            moved = sum(
                1 for a, b in zip(key.data, basis.data) if (a.co - b.co).length > 1e-5
            ) if key != basis else 0
            shape_keys.append({"name": key.name, "vertices_moved": moved})

    return {
        "name": obj.name,
        "data": mesh.name,
        "vertices": len(mesh.vertices),
        "faces": len(mesh.polygons),
        "dimensions_m": [round(d, 3) for d in obj.dimensions],
        "uv_layers": [layer.name for layer in mesh.uv_layers],
        "faces_per_material": dict(faces_per_material),
        "uv_bounds_per_material": {k: [round(x, 3) for x in v] for k, v in uv_bounds.items()},
        "modifiers": [f"{m.type}:{m.name}" for m in obj.modifiers],
        "vertex_groups": len(obj.vertex_groups),
        "weighted_vertices_on_secondary_bones": key_weights,
        "shape_keys": shape_keys,
    }


def material_report(material: bpy.types.Material) -> dict[str, Any]:
    """Describe a material's node setup and the images it samples."""
    images: set[str] = set()
    node_types: Counter[str] = Counter()
    groups: set[str] = set()

    def walk(tree: bpy.types.NodeTree) -> None:
        for node in tree.nodes:
            node_types[node.type] += 1
            if node.type == "TEX_IMAGE" and node.image:
                images.add(node.image.name)
            if node.type == "GROUP" and node.node_tree:
                groups.add(node.node_tree.name)
                walk(node.node_tree)

    if material.node_tree:
        walk(material.node_tree)
    mtoon: dict[str, Any] = {}
    ext = getattr(material, "vrm_addon_extension", None)
    if ext is not None:
        mtoon1 = ext.mtoon1
        mtoon = {
            "enabled": bool(getattr(mtoon1, "enabled", False)),
            "base_color_factor": [round(c, 3) for c in mtoon1.pbr_metallic_roughness.base_color_factor],
            "shade_color_factor": [round(c, 3) for c in mtoon1.extensions.vrmc_materials_mtoon.shade_color_factor],
            "emissive_factor": [round(c, 3) for c in mtoon1.emissive_factor],
        }
    return {
        "name": material.name,
        "users": material.users,
        "node_groups": sorted(groups),
        "images": sorted(images),
        "node_types": dict(node_types),
        "vrm_mtoon": mtoon,
    }


def armature_report(obj: bpy.types.Object) -> dict[str, Any]:
    """Describe the armature: bone families and the VRM 0.x humanoid mapping."""
    families: defaultdict[str, int] = defaultdict(int)
    for bone in obj.data.bones:
        name = bone.name
        family = name.lstrip("+").rstrip("0123456789_ LR").split(" ")[0] if name.startswith("+") else "humanoid/other"
        families[family] += 1

    vrm0 = obj.data.vrm_addon_extension.vrm0
    mapped = {hb.bone: hb.node.bone_name for hb in vrm0.humanoid.human_bones if hb.node.bone_name}
    return {
        "name": obj.name,
        "bones": len(obj.data.bones),
        "bone_families": dict(sorted(families.items())),
        "spec_version": obj.data.vrm_addon_extension.spec_version,
        "humanoid_mapped": len(mapped),
        "humanoid_map": mapped,
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = script_args()
    if len(args) != 3:
        logger.error("Usage: blender -b --python build_baseline.py -- <in.vrm> <out.blend> <inventory.json>")
        return 2
    source, blend_out, report_out = (Path(a).resolve() for a in args)

    clear_scene()
    result = bpy.ops.import_scene.vrm(filepath=str(source))
    logger.info("Import result: %s", result)

    report = {
        "source": source.name,
        "blender": bpy.app.version_string,
        "objects": [
            {"name": o.name, "type": o.type, "parent": o.parent.name if o.parent else None}
            for o in bpy.data.objects
        ],
        "meshes": [mesh_report(o) for o in bpy.data.objects if o.type == "MESH"],
        "materials": [material_report(m) for m in bpy.data.materials],
        "armatures": [armature_report(o) for o in bpy.data.objects if o.type == "ARMATURE"],
        "images": [
            {"name": i.name, "size": list(i.size), "packed": i.packed_file is not None, "filepath": i.filepath}
            for i in bpy.data.images
        ],
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    logger.info("Wrote %s", report_out)

    blend_out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out), compress=True)
    logger.info("Saved %s", blend_out)
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
