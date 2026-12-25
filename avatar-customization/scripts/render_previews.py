"""Render review images of the character from a .blend file without modifying it.

A temporary camera and lights are added for the renders only; the .blend on
disk is never saved. Views: front, side, three_quarter, face, full_body.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender -b models/character_baseline.blend \
        --python scripts/render_previews.py -- renders/baseline
"""

from __future__ import annotations

import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import bpy
from mathutils import Vector

logger = logging.getLogger("render_previews")

BACKGROUND = (0.09, 0.09, 0.145)  # Midnight #171725 from the palette, in linear-ish RGB


@dataclass(frozen=True)
class View:
    """One camera placement: direction from the target towards the eye, and framing."""

    name: str
    direction: tuple[float, float, float]
    target: str  # "body" or "face"
    resolution: tuple[int, int]
    scale: float = 1.0  # frame this many times the target's height


VIEWS = (
    View("front", (0.0, -1.0, 0.05), "body", (900, 1600)),
    View("side", (1.0, 0.0, 0.05), "body", (900, 1600)),
    View("three_quarter", (0.7, -0.7, 0.12), "body", (900, 1600)),
    View("face", (0.25, -1.0, 0.05), "face", (1200, 1200)),
    View("full_body", (0.35, -1.0, 0.25), "body", (900, 1600)),
    View("back", (0.0, 1.0, 0.05), "body", (900, 1600)),
    View("head_top_back", (0.25, 0.8, 0.9), "face", (900, 900), 1.9),
    View("head_front", (0.0, -1.0, 0.15), "face", (900, 900), 1.7),
    View("head_side", (1.0, -0.15, 0.1), "face", (900, 900), 1.7),
    View("head_side_right", (-1.0, -0.15, 0.1), "face", (900, 900), 1.7),
)


def script_args() -> list[str]:
    return sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []


def pick_engine(scene: bpy.types.Scene) -> str:
    """Choose EEVEE (MToon node setups are built for it) without hardcoding the enum name."""
    items = [i.identifier for i in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    for identifier in items:
        if "EEVEE" in identifier:
            scene.render.engine = identifier
            return identifier
    return scene.render.engine


def body_frame() -> tuple[Vector, float, Vector, float]:
    """Return (body centre, body height, head centre, head height) from the armature."""
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.visible_get()]
    zs = [(o.matrix_world @ Vector(c)).z for o in meshes for c in o.bound_box]
    low, high = min(zs), max(zs)
    head = arm.matrix_world @ arm.data.bones["Head"].head_local
    eye_bone = next((b for b in arm.data.bones if b.name in ("LeftEye", "J_Adj_L_FaceEye")), None)
    eye_z = (arm.matrix_world @ eye_bone.head_local).z if eye_bone else head.z + 0.07
    face_centre = Vector((head.x, head.y, eye_z - 0.02))
    return Vector((0.0, head.y, (low + high) / 2)), high - low, face_centre, 0.30


def add_lights() -> None:
    """A soft key light from the front-left and a rim light from behind."""
    for name, rotation, energy in (
        ("PreviewKey", (math.radians(55), 0.0, math.radians(-30)), 3.0),
        ("PreviewRim", (math.radians(110), 0.0, math.radians(160)), 1.5),
    ):
        light = bpy.data.lights.new(name, "SUN")
        light.energy = energy
        obj = bpy.data.objects.new(name, light)
        obj.rotation_euler = rotation
        bpy.context.scene.collection.objects.link(obj)


def set_background(scene: bpy.types.Scene) -> None:
    world = scene.world or bpy.data.worlds.new("PreviewWorld")
    scene.world = world
    world.use_nodes = True
    background = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    background.inputs[0].default_value = (*BACKGROUND, 1.0)
    background.inputs[1].default_value = 1.0


def prepare_scene() -> bpy.types.Object:
    """Set engine, background and lights, and return a new preview camera."""
    scene = bpy.context.scene
    logger.info("Render engine: %s", pick_engine(scene))
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "Standard"  # keeps toon colours true to the textures
    set_background(scene)
    add_lights()
    camera_data = bpy.data.cameras.new("PreviewCamera")
    camera_data.lens = 50.0
    camera = bpy.data.objects.new("PreviewCamera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    return camera


def render_view(camera: bpy.types.Object, view: View, path: Path) -> None:
    """Frame the body or face for ``view`` and render a still to ``path``."""
    scene = bpy.context.scene
    camera_data = camera.data
    scene.render.resolution_x, scene.render.resolution_y = view.resolution
    body_centre, body_height, face_centre, face_height = body_frame()
    centre, height = (face_centre, face_height) if view.target == "face" else (body_centre, body_height * 1.08)
    height *= view.scale
    # With sensor fit AUTO the sensor width spans the longer image side.
    aspect = view.resolution[0] / view.resolution[1]
    sensor_vertical = camera_data.sensor_width if aspect <= 1 else camera_data.sensor_width / aspect
    vertical_fov = 2 * math.atan(sensor_vertical / (2 * camera_data.lens))
    distance = (height / 2) / math.tan(vertical_fov / 2)
    direction = Vector(view.direction).normalized()
    camera.location = centre + direction * distance
    camera.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
    camera_data.clip_end = distance * 4
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    logger.info("Rendered %s", path)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = script_args()
    if len(args) != 1:
        logger.error("Usage: blender -b <file.blend> --python render_previews.py -- <output_dir>")
        return 2
    out_dir = Path(args[0]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    camera = prepare_scene()
    for view in VIEWS:
        render_view(camera, view, out_dir / f"{view.name}.png")
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
