"""Read a .vrm (glTF binary) file directly and summarize its VRM 0.x data.

This does not need Blender. It reads the JSON chunk inside the file, so it
shows exactly what the file contains rather than what an importer made of it.

Usage:
    python3 -I scripts/inspect_vrm_file.py originals/character.vrm docs/vrm_file_summary.json
"""

from __future__ import annotations

import json
import logging
import struct
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger("inspect_vrm_file")

GLB_MAGIC = 0x46546C67
JSON_CHUNK = 0x4E4F534A
MATERIAL_COLOR_KEYS = ("_Color", "_ShadeColor", "_RimColor", "_EmissionColor", "_OutlineColor")


def read_gltf_json(path: Path) -> dict[str, Any]:
    """Return the glTF JSON document stored in a GLB/VRM file."""
    data = path.read_bytes()
    magic, version, _length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"{path} is not a GLB/VRM file")
    if version != 2:
        raise ValueError(f"Unsupported glTF container version {version}")
    chunk_length, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != JSON_CHUNK:
        raise ValueError("First GLB chunk is not JSON")
    return json.loads(data[20 : 20 + chunk_length])


def summarize(doc: dict[str, Any]) -> dict[str, Any]:
    """Pull out the parts of a VRM 0.x document that matter for customization."""
    vrm = doc.get("extensions", {}).get("VRM", {})
    nodes = doc.get("nodes", [])
    meshes = doc.get("meshes", [])

    def node_name(index: int) -> str:
        return nodes[index].get("name", f"node{index}") if 0 <= index < len(nodes) else f"node{index}"

    blend_groups = []
    for group in vrm.get("blendShapeMaster", {}).get("blendShapeGroups", []):
        binds = []
        for bind in group.get("binds", []):
            mesh = meshes[bind["mesh"]]
            targets = mesh.get("extras", {}).get("targetNames") or mesh["primitives"][0].get("extras", {}).get(
                "targetNames", []
            )
            target = targets[bind["index"]] if bind["index"] < len(targets) else f"#{bind['index']}"
            binds.append({"mesh": mesh.get("name"), "shape": target, "weight": bind.get("weight")})
        blend_groups.append(
            {
                "name": group.get("name"),
                "preset": group.get("presetName"),
                "binds": binds,
                "material_binds": len(group.get("materialValues", [])),
                "is_binary": group.get("isBinary", False),
            }
        )

    secondary = vrm.get("secondaryAnimation", {})
    spring_groups = [
        {
            "comment": g.get("comment", ""),
            "stiffness": g.get("stiffiness"),
            "gravity_power": g.get("gravityPower"),
            "drag_force": g.get("dragForce"),
            "hit_radius": g.get("hitRadius"),
            "root_bones": [node_name(b) for b in g.get("bones", [])],
            "collider_groups": g.get("colliderGroups", []),
        }
        for g in secondary.get("boneGroups", [])
    ]
    collider_groups = [
        {"node": node_name(c.get("node", -1)), "spheres": len(c.get("colliders", []))}
        for c in secondary.get("colliderGroups", [])
    ]

    first_person = vrm.get("firstPerson", {})
    look_at = {"type": first_person.get("lookAtTypeName")}
    for key, label in (
        ("lookAtHorizontalInner", "horizontal_inner"),
        ("lookAtHorizontalOuter", "horizontal_outer"),
        ("lookAtVerticalDown", "vertical_down"),
        ("lookAtVerticalUp", "vertical_up"),
    ):
        look_at[label] = first_person.get(key)

    return {
        "asset": doc.get("asset", {}),
        "extensions_used": doc.get("extensionsUsed", []),
        "vrm_spec": vrm.get("specVersion"),
        "exporter": vrm.get("exporterVersion"),
        "meta": vrm.get("meta", {}),
        "counts": {
            "nodes": len(nodes),
            "meshes": len(meshes),
            "materials": len(doc.get("materials", [])),
            "textures": len(doc.get("textures", [])),
            "images": len(doc.get("images", [])),
            "skins": len(doc.get("skins", [])),
        },
        "meshes": [
            {
                "name": m.get("name"),
                "primitives": len(m.get("primitives", [])),
                "morph_targets": len(m["primitives"][0].get("targets", [])) if m.get("primitives") else 0,
            }
            for m in meshes
        ],
        "materials": [
            {"name": m.get("name"), "alpha_mode": m.get("alphaMode", "OPAQUE"), "double_sided": m.get("doubleSided")}
            for m in doc.get("materials", [])
        ],
        "vrm_material_properties": [
            {
                "name": p.get("name"),
                "shader": p.get("shader"),
                "render_queue": p.get("renderQueue"),
                "textures": sorted(p.get("textureProperties", {}).keys()),
                "colors": {
                    k: [round(c, 3) for c in v]
                    for k, v in sorted(p.get("vectorProperties", {}).items())
                    if k in MATERIAL_COLOR_KEYS
                },
                "rim_fresnel_power": p.get("floatProperties", {}).get("_RimFresnelPower"),
            }
            for p in vrm.get("materialProperties", [])
        ],
        "images": [
            {"name": i.get("name"), "mime": i.get("mimeType")}
            for i in doc.get("images", [])
        ],
        "humanoid_bones": {b["bone"]: node_name(b["node"]) for b in vrm.get("humanoid", {}).get("humanBones", [])},
        "blend_shape_groups": blend_groups,
        "look_at": look_at,
        "spring_bone_groups": spring_groups,
        "collider_groups": collider_groups,
    }


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(argv) != 3:
        logger.error("Usage: inspect_vrm_file.py <input.vrm> <output.json>")
        return 2
    source, target = Path(argv[1]), Path(argv[2])
    summary = summarize(read_gltf_json(source))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    logger.info("Wrote %s", target)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
