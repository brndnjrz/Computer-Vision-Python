"""Phase 5: headset, hair clip and pendant, built from simple shapes and skinned to the rig.

Nothing on the original meshes changes. Each accessory is its own object, so it can be hidden
or removed later. Placement comes from ray casts against the model's own surface:
- the headset band follows the measured outer hair surface over the crown, with a small gap;
- the ear cups sit just outside the hair at each side;
- the hair clip sits on the front bangs on the model's left (the original ornament is on the right);
- the pendant hangs below the collar knot.

The clip and pendant copy the bone weights of the nearest body vertex, so they move with the
hair or collar they sit on (including later spring physics). The headset follows the Head bone.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender -b models/character_v5.blend \
        --python scripts/customize_accessories.py -- models/character_v6.blend
"""

from __future__ import annotations

import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))

from texture_tools import hex_rgb, save_milestone, script_args  # noqa: E402

logger = logging.getLogger("customize_accessories")

FACE_MESH = "vrm-mesh"
BODY_MESH = "vrm-mesh_WithoutBlendShape"

# Headset
HEAD_CENTRE = Vector((0.0, -0.015, 1.655))  # band plane passes through this point (y) and arcs about it
BAND_CLEARANCE_M = 0.005
BAND_WIDTH_M = 0.014
BAND_THICKNESS_M = 0.005
BAND_STRIP_WIDTH_M = 0.004
BAND_STRIP_DEG = 68
BAND_SMOOTH_DEG = 5
CUP_RADIUS_M = 0.032
CUP_BLEND_DEG = 14  # the band bends out to meet the cups over this many degrees
CUP_DEPTH_M = 0.020
CUP_CLEARANCE_M = 0.003
CUP_RING_RADIUS_M = 0.026
CUP_PLATE_RADIUS_M = 0.022

# Hair clip
CLIP_AIM = Vector((0.065, 0.0, 1.745))  # cast from the front at this x/z
CLIP_TILT_DEG = -35.0
CLIP_LENGTH_M = 0.032
CLIP_WIDTH_M = 0.0065
CLIP_THICKNESS_M = 0.0025
CLIP_GAP_M = 0.0095
CLIP_CLEARANCE_M = 0.0015

# Pendant
PENDANT_AIM_Z = 1.472
PENDANT_HEIGHT_M = 0.026
PENDANT_WIDTH_M = 0.016
PENDANT_THICKNESS_M = 0.008
PENDANT_CLEARANCE_M = 0.002

COLOURS = {
    "Accessory Dark": ("#171725", "#0c0b16", "#493368"),
    "Accessory Silver": ("#DCD6EF", "#8f88a8", "#F3F2F8"),
    "Accessory Glow": ("#6EE7F5", "#6EE7F5", "#6EE7F5"),
}
GLOW_EMISSION = "#6EE7F5"


def srgb_to_linear(hex_value: str) -> tuple[float, float, float]:
    c = hex_rgb(hex_value).astype(np.float64)
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return tuple(float(v) for v in linear)


@dataclass
class Surface:
    tree: BVHTree
    positions: np.ndarray  # rest-pose world positions of the body mesh
    kd: KDTree

    def cast(self, origin: Vector, direction: Vector) -> tuple[Vector, Vector] | None:
        hit, normal, _index, _dist = self.tree.ray_cast(origin, direction.normalized())
        return (hit, normal) if hit is not None else None

    def outer(self, point: Vector, outward: Vector, reach: float = 0.5) -> tuple[Vector, Vector] | None:
        """First surface hit coming in from far outside along `outward`."""
        return self.cast(point + outward.normalized() * reach, -outward)


def build_surface() -> Surface:
    vertices: list[Vector] = []
    polygons: list[tuple[int, ...]] = []
    body_positions = np.zeros((0, 3))
    for name in (FACE_MESH, BODY_MESH):
        obj = bpy.data.objects[name]
        offset = len(vertices)
        world = [obj.matrix_world @ v.co for v in obj.data.vertices]
        vertices.extend(world)
        polygons.extend(tuple(i + offset for i in p.vertices) for p in obj.data.polygons)
        if name == BODY_MESH:
            body_positions = np.array([tuple(v) for v in world])
    kd = KDTree(len(body_positions))
    for i, p in enumerate(body_positions):
        kd.insert(p, i)
    kd.balance()
    return Surface(BVHTree.FromPolygons(vertices, polygons), body_positions, kd)


class MeshBuilder:
    """Collects simple closed shapes into one bmesh, each with a material slot."""

    def __init__(self) -> None:
        self.bm = bmesh.new()

    def tube(self, centres: list[Vector], normals: list[Vector], binormals: list[Vector],
             profile: list[tuple[float, float]], material: int, closed: bool = False, smooth: bool = True) -> None:
        rings = [[self.bm.verts.new(c + n * px + b * py) for px, py in profile]
                 for c, n, b in zip(centres, normals, binormals)]
        count = len(profile)
        pairs = list(zip(rings, rings[1:] + ([rings[0]] if closed else [])))
        for ring_a, ring_b in pairs:
            for j in range(count):
                face = self.bm.faces.new((ring_a[j], ring_a[(j + 1) % count], ring_b[(j + 1) % count], ring_b[j]))
                face.material_index = material
                face.smooth = smooth
        if not closed:
            for ring in (rings[0], list(reversed(rings[-1]))):
                cap = self.bm.faces.new(ring)
                cap.material_index = material
                cap.smooth = False

    def prism(self, centre: Vector, axis: Vector, u: Vector, v: Vector, outline: list[tuple[float, float]],
              depth: float, material: int, smooth: bool = False) -> None:
        """Extrude a 2D outline (in u/v) along axis, centred on centre."""
        half = axis.normalized() * (depth / 2)
        self.tube([centre - half, centre + half], [u, u], [v, v], outline, material, smooth=smooth)

    def torus(self, centre: Vector, axis: Vector, major: float, minor: float, material: int,
              segments: int = 40, sides: int = 10) -> None:
        u, v = perpendiculars(axis)
        centres, normals, binormals = [], [], []
        for i in range(segments):
            a = 2 * math.pi * i / segments
            radial = u * math.cos(a) + v * math.sin(a)
            centres.append(centre + radial * major)
            normals.append(radial)
            binormals.append(axis.normalized())
        self.tube(centres, normals, binormals, circle(minor, sides), material, closed=True)

    def bipyramid(self, centre: Vector, up: Vector, across: Vector, out: Vector,
                  height: float, width: float, thickness: float, material: int) -> None:
        ring = [self.bm.verts.new(centre + across * (width / 2) * math.cos(a) + out * (thickness / 2) * math.sin(a))
                for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
        tips = (self.bm.verts.new(centre + up * (height * 0.42)), self.bm.verts.new(centre - up * (height * 0.58)))
        for i in range(6):
            a, b = ring[i], ring[(i + 1) % 6]
            for tip, order in ((tips[0], (a, b)), (tips[1], (b, a))):
                face = self.bm.faces.new((order[0], order[1], tip))
                face.material_index = material
                face.smooth = False

    def to_object(self, name: str, materials: list[bpy.types.Material], armature: bpy.types.Object,
                  weights: dict[str, float]) -> bpy.types.Object:
        bmesh.ops.recalc_face_normals(self.bm, faces=self.bm.faces)
        mesh = bpy.data.meshes.new(name)
        self.bm.to_mesh(mesh)
        self.bm.free()
        for material in materials:
            mesh.materials.append(material)
        obj = bpy.data.objects.new(name, mesh)
        bpy.data.objects[BODY_MESH].users_collection[0].objects.link(obj)
        obj.parent = armature
        everything = list(range(len(mesh.vertices)))
        for bone, weight in weights.items():
            obj.vertex_groups.new(name=bone).add(everything, weight, "REPLACE")
        obj.modifiers.new("Armature", "ARMATURE").object = armature
        logger.info("%s: %d vertices, %d faces, weights %s", name, len(mesh.vertices), len(mesh.polygons),
                    {k: round(v, 3) for k, v in weights.items()})
        return obj


def perpendiculars(axis: Vector) -> tuple[Vector, Vector]:
    axis = axis.normalized()
    helper = Vector((0, 0, 1)) if abs(axis.z) < 0.9 else Vector((1, 0, 0))
    u = axis.cross(helper).normalized()
    return u, axis.cross(u).normalized()


def circle(radius: float, sides: int) -> list[tuple[float, float]]:
    return [(radius * math.cos(2 * math.pi * i / sides), radius * math.sin(2 * math.pi * i / sides))
            for i in range(sides)]


def rounded_rect(width: float, height: float, bevel: float) -> list[tuple[float, float]]:
    """Profile in (n, b): n spans 0..height (outward), b spans -width/2..width/2."""
    w, h, r = width / 2, height, bevel
    return [(0, -w + r), (0, w - r), (r, w), (h - r, w), (h, w - r), (h, -w + r), (h - r, -w), (r, -w)]


def elongated_hexagon(length: float, width: float) -> list[tuple[float, float]]:
    half_l, half_w, tip = length / 2, width / 2, width * 0.6
    return [(-half_l, 0), (-half_l + tip, half_w), (half_l - tip, half_w), (half_l, 0),
            (half_l - tip, -half_w), (-half_l + tip, -half_w)]


def nearest_weights(surface: Surface, point: Vector) -> dict[str, float]:
    body = bpy.data.objects[BODY_MESH]
    _co, index, _dist = surface.kd.find(point)
    names = {g.index: g.name for g in body.vertex_groups}
    weights = {names[g.group]: g.weight for g in body.data.vertices[index].groups if g.weight > 0.01}
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


def make_materials() -> dict[str, bpy.types.Material]:
    materials = {}
    for name, (base, shade, rim) in COLOURS.items():
        material = bpy.data.materials.new(name)
        bpy.ops.vrm.convert_material_to_mtoon1(material_name=material.name)
        mtoon1 = material.vrm_addon_extension.mtoon1
        mtoon1.enabled = True  # the operator builds the nodes but leaves the export flag off
        mtoon1.pbr_metallic_roughness.base_color_factor = (*srgb_to_linear(base), 1.0)
        mtoon = mtoon1.extensions.vrmc_materials_mtoon
        mtoon.shade_color_factor = srgb_to_linear(shade)
        mtoon.parametric_rim_color_factor = tuple(0.35 * c for c in srgb_to_linear(rim))
        mtoon.parametric_rim_fresnel_power_factor = 4.0
        if name == "Accessory Glow":
            mtoon1.emissive_factor = srgb_to_linear(GLOW_EMISSION)
            mtoon1.extensions.khr_materials_emissive_strength.emissive_strength = 1.0  # new materials start at 0
        materials[name] = material
    return materials


def band_profile(surface: Surface) -> tuple[np.ndarray, np.ndarray]:
    """Radius of the outer hair surface around the crown, sampled every degree, padded and smoothed
    so the band never dips into a gap between strands."""
    angles = np.arange(-90, 91, 1)
    radii = np.zeros(len(angles))
    for i, deg in enumerate(angles):
        best = 0.0
        for dy in (-BAND_WIDTH_M / 2, 0.0, BAND_WIDTH_M / 2):
            for dd in (-0.7, 0.0, 0.7):
                a = math.radians(deg + dd)
                outward = Vector((math.sin(a), 0, math.cos(a)))
                centre = HEAD_CENTRE + Vector((0, dy, 0))
                hit = surface.outer(centre, outward)
                if hit is not None:
                    best = max(best, (hit[0] - centre).dot(outward))
        radii[i] = best
    window = BAND_SMOOTH_DEG
    padded = np.pad(radii, window, mode="edge")
    rolling_max = np.array([padded[i:i + 2 * window + 1].max() for i in range(len(radii))])
    kernel = np.exp(-0.5 * (np.arange(-window, window + 1) / (window / 2)) ** 2)
    kernel /= kernel.sum()
    smooth = np.convolve(np.pad(rolling_max, window, mode="edge"), kernel, mode="valid")
    return angles, np.maximum(smooth, radii) + BAND_CLEARANCE_M


def cup_inner_x(surface: Surface, side: float) -> float:
    """Distance from the centre plane to the outermost hair inside the cup's footprint."""
    best = 0.0
    for dy in np.linspace(-CUP_RADIUS_M, CUP_RADIUS_M, 9):
        for dz in np.linspace(-CUP_RADIUS_M, CUP_RADIUS_M, 9):
            if dy * dy + dz * dz > CUP_RADIUS_M ** 2:
                continue
            point = Vector((0, HEAD_CENTRE.y + dy, HEAD_CENTRE.z + dz))
            hit = surface.outer(point, Vector((side, 0, 0)))
            if hit is not None:
                best = max(best, abs(hit[0].x))
    return best + CUP_CLEARANCE_M


def build_headset(surface: Surface, materials: dict[str, bpy.types.Material], armature: bpy.types.Object) -> None:
    angles, radii = band_profile(surface)
    cups = {side: cup_inner_x(surface, side) for side in (1.0, -1.0)}
    logger.info("Hair radius over the crown: %.3f (top) / %.3f, %.3f (sides); cup inner faces at x = %+.3f, %+.3f",
                radii[90], radii[0], radii[-1], cups[1.0], -cups[-1.0])
    for side, index in ((1.0, -1), (-1.0, 0)):
        cup_mid = cups[side] + CUP_DEPTH_M / 2
        for k in range(CUP_BLEND_DEG):
            i = index - k if side > 0 else index + k
            blend = 1.0 - k / CUP_BLEND_DEG
            radii[i] = max(radii[i], radii[i] * (1 - blend) + cup_mid * blend)

    centres, normals, binormals = [], [], []
    y_axis = Vector((0, 1, 0))
    for deg, radius in zip(angles, radii):
        a = math.radians(float(deg))
        outward = Vector((math.sin(a), 0, math.cos(a)))
        centres.append(HEAD_CENTRE + outward * float(radius))
        normals.append(outward)
        binormals.append(y_axis)
    builder = MeshBuilder()
    builder.tube(centres, normals, binormals, rounded_rect(BAND_WIDTH_M, BAND_THICKNESS_M, 0.0012), material=0)

    strip = [i for i, deg in enumerate(angles) if abs(deg) <= BAND_STRIP_DEG]
    strip_profile = rounded_rect(BAND_STRIP_WIDTH_M, 0.0008, 0.0002)
    lifted = [(n + BAND_THICKNESS_M - 0.0002, b) for n, b in strip_profile]
    builder.tube([centres[i] for i in strip], [normals[i] for i in strip], [binormals[i] for i in strip],
                 lifted, material=2)

    for side in (1.0, -1.0):
        axis = Vector((side, 0, 0))
        inner = cups[side]
        centre = Vector((side * (inner + CUP_DEPTH_M / 2), HEAD_CENTRE.y, HEAD_CENTRE.z))
        u, v = perpendiculars(axis)
        builder.prism(centre, axis, u, v, circle(CUP_RADIUS_M, 32), CUP_DEPTH_M, material=0, smooth=True)
        outer_face = centre + axis * (CUP_DEPTH_M / 2)
        builder.prism(outer_face + axis * 0.0012, axis, u, v, circle(CUP_PLATE_RADIUS_M, 32), 0.0024, material=1)
        builder.torus(outer_face + axis * 0.0008, axis, CUP_RING_RADIUS_M, 0.0016, material=2)
        # small cyan status light on the plate
        builder.prism(outer_face + axis * 0.0026 + v * 0.011, axis, u, v, circle(0.0028, 12), 0.0012, material=2)
    builder.to_object("Headset", [materials["Accessory Dark"], materials["Accessory Silver"],
                                  materials["Accessory Glow"]], armature, {"Head": 1.0})


def surface_frame(normal: Vector, tilt_deg: float) -> tuple[Vector, Vector]:
    """Two directions in the surface plane: `along` is world-up turned by tilt_deg, `across` is perpendicular."""
    up = (Vector((0, 0, 1)) - normal * normal.z).normalized()
    across = normal.cross(up).normalized()
    t = math.radians(tilt_deg)
    return (up * math.cos(t) + across * math.sin(t)).normalized(), (across * math.cos(t) - up * math.sin(t)).normalized()


def lift_to_clear(surface: Surface, centre: Vector, normal: Vector, footprint: list[Vector], clearance: float) -> Vector:
    """Push centre out along normal until every footprint point is at least `clearance` above the surface."""
    needed = 0.0
    for offset in footprint:
        point = centre + offset
        hit = surface.outer(point, normal, reach=0.05)
        if hit is not None:
            height = (point - hit[0]).dot(normal)
            needed = max(needed, clearance - height)
    return centre + normal * needed


def build_hair_clip(surface: Surface, materials: dict[str, bpy.types.Material], armature: bpy.types.Object) -> None:
    hit = surface.cast(Vector((CLIP_AIM.x, -0.5, CLIP_AIM.z)), Vector((0, 1, 0)))
    if hit is None:
        raise RuntimeError("No hair found where the clip should go")
    point, normal = hit[0], hit[1].normalized()
    along, across = surface_frame(normal, CLIP_TILT_DEG)
    builder = MeshBuilder()
    for k in (-0.5, 0.5):
        offset = across * (k * CLIP_GAP_M)
        footprint = [offset + along * (s * CLIP_LENGTH_M / 2) + across * (t * CLIP_WIDTH_M / 2)
                     for s in (-1, 0, 1) for t in (-1, 1)]
        base = lift_to_clear(surface, point + normal * (CLIP_THICKNESS_M / 2), normal, footprint, CLIP_CLEARANCE_M + CLIP_THICKNESS_M / 2)
        length = CLIP_LENGTH_M * (1.0 if k < 0 else 0.8)
        builder.prism(base + offset, normal, along, across, elongated_hexagon(length, CLIP_WIDTH_M),
                      CLIP_THICKNESS_M, material=0)
        builder.prism(base + offset + normal * (CLIP_THICKNESS_M / 2 + 0.0003), normal, along, across,
                      elongated_hexagon(length * 0.7, CLIP_WIDTH_M * 0.3), 0.0006, material=1)
    logger.info("Hair clip at %s, surface normal %s", tuple(round(v, 4) for v in point), tuple(round(v, 3) for v in normal))
    builder.to_object("HairClip", [materials["Accessory Silver"], materials["Accessory Glow"]], armature,
                      nearest_weights(surface, point))


def build_pendant(surface: Surface, materials: dict[str, bpy.types.Material], armature: bpy.types.Object) -> None:
    hit = surface.cast(Vector((0.0, -0.5, PENDANT_AIM_Z)), Vector((0, 1, 0)))
    if hit is None:
        raise RuntimeError("No chest surface found for the pendant")
    point, normal = hit[0], hit[1].normalized()
    up, across = surface_frame(normal, 0.0)
    footprint = [up * (s * PENDANT_HEIGHT_M / 2) + across * (t * PENDANT_WIDTH_M / 2) for s in (-1, 0, 1) for t in (-1, 0, 1)]
    centre = lift_to_clear(surface, point + normal * (PENDANT_THICKNESS_M / 2), normal, footprint,
                           PENDANT_CLEARANCE_M + PENDANT_THICKNESS_M / 2)
    builder = MeshBuilder()
    builder.bipyramid(centre, up, across, normal, PENDANT_HEIGHT_M, PENDANT_WIDTH_M, PENDANT_THICKNESS_M, material=1)
    cap_centre = centre + up * (PENDANT_HEIGHT_M * 0.42 + 0.0015)
    builder.prism(cap_centre, up, across, normal, circle(0.0032, 6), 0.004, material=0)
    builder.torus(cap_centre + up * 0.0052, across, 0.0035, 0.0011, material=0, segments=20, sides=8)
    logger.info("Pendant at %s, surface normal %s", tuple(round(v, 4) for v in centre), tuple(round(v, 3) for v in normal))
    builder.to_object("Pendant", [materials["Accessory Silver"], materials["Accessory Glow"]], armature,
                      nearest_weights(surface, point))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = script_args()
    if len(args) != 1:
        logger.error("Usage: blender -b <in.blend> --python customize_accessories.py -- <out.blend>")
        return 2
    target = Path(args[0]).resolve()
    if target.exists():
        logger.error("%s already exists; milestones are never overwritten", target)
        return 1
    armature = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    surface = build_surface()
    materials = make_materials()
    build_headset(surface, materials, armature)
    build_hair_clip(surface, materials, armature)
    build_pendant(surface, materials, armature)
    save_milestone(target)
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
