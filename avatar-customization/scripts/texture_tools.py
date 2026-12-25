"""Shared helpers for the texture-editing scripts (run inside Blender's Python).

- Load and save image pixels as numpy arrays (bottom row first, matching UV space).
- Paint mesh triangles into UV space with interpolated per-vertex values.
- Grow masks without crossing protected areas.
- Colour helpers: hex parsing, luminance, HSV, smoothstep, gradient ramps.
"""

from __future__ import annotations

import logging
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import bmesh
import bpy
import numpy as np

logger = logging.getLogger("texture_tools")

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def script_args() -> list[str]:
    return sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []


def hex_rgb(value: str) -> np.ndarray:
    value = value.lstrip("#")
    return np.array([int(value[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb @ LUMA


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Vectorised RGB -> HSV with hue in degrees [0, 360)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = rgb.max(axis=-1)
    minc = rgb.min(axis=-1)
    delta = maxc - minc
    safe = np.where(delta == 0, 1.0, delta)
    hue = np.where(
        maxc == r, ((g - b) / safe) % 6.0, np.where(maxc == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0)
    )
    hue = np.where(delta == 0, 0.0, hue * 60.0)
    sat = np.where(maxc == 0, 0.0, delta / np.where(maxc == 0, 1.0, maxc))
    return np.stack([hue, sat, maxc], axis=-1).astype(np.float32)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """Inverse of ``rgb_to_hsv`` (hue in degrees)."""
    h = (hsv[..., 0] % 360.0) / 60.0
    s, v = hsv[..., 1], hsv[..., 2]
    c = v * s
    x = c * (1 - np.abs(h % 2 - 1))
    zero = np.zeros_like(h)
    sector = np.floor(h).astype(int) % 6
    r = np.choose(sector, [c, x, zero, zero, x, c])
    g = np.choose(sector, [x, c, c, x, zero, zero])
    b = np.choose(sector, [zero, zero, x, c, c, x])
    m = v - c
    return np.stack([r + m, g + m, b + m], axis=-1).astype(np.float32)


def ramp(values: np.ndarray, stops: list[tuple[float, str]]) -> np.ndarray:
    """Map a scalar array to colours with a piecewise-linear gradient of (position, hex) stops."""
    positions = np.array([p for p, _ in stops], dtype=np.float32)
    colours = np.stack([hex_rgb(c) for _, c in stops])
    flat = np.clip(values.ravel(), positions[0], positions[-1])
    out = np.stack([np.interp(flat, positions, colours[:, k]) for k in range(3)], axis=-1)
    return out.reshape(*values.shape, 3).astype(np.float32)


def load_image_pixels(image: bpy.types.Image) -> np.ndarray:
    """Return an image datablock's pixels as (H, W, 4) float32, bottom row first."""
    width, height = image.size
    pixels = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    return pixels.reshape(height, width, 4)


def load_png(path: Path) -> np.ndarray:
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        return load_image_pixels(image)
    finally:
        bpy.data.images.remove(image)


def save_png(pixels: np.ndarray, path: Path, name: str = "TexturePreview") -> None:
    height, width = pixels.shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    image = bpy.data.images.new(name, width, height, alpha=True)
    try:
        image.pixels.foreach_set(pixels.astype(np.float32).ravel())
        image.filepath_raw = str(path)
        image.file_format = "PNG"
        image.save()
    finally:
        bpy.data.images.remove(image)
    logger.info("Wrote %s", path)


def replace_image_pixels(image: bpy.types.Image, pixels: np.ndarray) -> None:
    """Overwrite an image datablock in place (all materials keep pointing at it) and pack it."""
    if tuple(image.size) != (pixels.shape[1], pixels.shape[0]):
        raise ValueError(f"{image.name} is {tuple(image.size)}, new pixels are {pixels.shape[1::-1]}")
    image.pixels.foreach_set(pixels.astype(np.float32).ravel())
    image.update()
    image.pack()


def rasterize(
    faces: list[bmesh.types.BMFace],
    uv_layer: bmesh.types.BMLayerItem,
    values: np.ndarray,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Paint triangles into UV space.

    ``values`` is (vertex count, channels). Returns (coverage mask, interpolated values
    with shape (height, width, channels)).
    """
    height, width = shape
    mask = np.zeros(shape, dtype=bool)
    field = np.zeros((height, width, values.shape[1]), dtype=np.float32)
    for face in faces:
        loops = face.loops
        for i in range(1, len(loops) - 1):
            tri = (loops[0], loops[i], loops[i + 1])
            pts = np.array([(l[uv_layer].uv.x * width - 0.5, l[uv_layer].uv.y * height - 0.5) for l in tri])
            vals = values[[l.vert.index for l in tri]]
            x0, y0 = np.floor(pts.min(axis=0)).astype(int)
            x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
            x0, y0 = max(x0, 0), max(y0, 0)
            x1, y1 = min(x1, width - 1), min(y1, height - 1)
            if x1 < x0 or y1 < y0:
                continue
            xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
            (ax, ay), (bx, by), (cx, cy) = pts
            area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
            if abs(area) < 1e-9:
                continue
            w0 = ((bx - xs) * (cy - ys) - (cx - xs) * (by - ys)) / area
            w1 = ((cx - xs) * (ay - ys) - (ax - xs) * (cy - ys)) / area
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
            if not inside.any():
                continue
            sub_mask = mask[y0 : y1 + 1, x0 : x1 + 1]
            sub_field = field[y0 : y1 + 1, x0 : x1 + 1]
            sub_mask |= inside
            blended = w0[..., None] * vals[0] + w1[..., None] * vals[1] + w2[..., None] * vals[2]
            sub_field[inside] = blended[inside]
    return mask, field


def dilate(mask: np.ndarray, field: np.ndarray, blocked: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Grow the mask outward by ``steps`` pixels (never into ``blocked``), carrying field values.

    ``field`` has a trailing channel axis; rolling over axes 0 and 1 keeps channels together.
    """
    mask, field = mask.copy(), field.copy()
    for _ in range(steps):
        grown = mask.copy()
        new_field = field.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            shifted_mask = np.roll(mask, (dy, dx), axis=(0, 1))
            shifted_field = np.roll(field, (dy, dx), axis=(0, 1))
            take = shifted_mask & ~grown & ~blocked
            new_field[take] = shifted_field[take]
            grown |= take
        mask, field = grown, new_field
    return mask, field


@dataclass
class Island:
    """A connected group of faces that share one material."""

    faces: list[bmesh.types.BMFace]
    dominant_bone: str
    mean_rgb: np.ndarray

    @property
    def luminance(self) -> float:
        return float(luminance(self.mean_rgb))


def find_islands(
    obj: bpy.types.Object, bm: bmesh.types.BMesh, material_name: str, texture: np.ndarray
) -> list[Island]:
    """Split one material's faces into connected pieces; record each piece's main bone and colour."""
    height, width = texture.shape[:2]
    slots = {i for i, s in enumerate(obj.material_slots) if s.material and s.material.name == material_name}
    uv_layer = bm.loops.layers.uv.active
    deform = bm.verts.layers.deform.active
    names = {g.index: g.name for g in obj.vertex_groups}
    seen: set[int] = set()
    islands = []
    for start in bm.faces:
        if start.index in seen or start.material_index not in slots:
            continue
        stack, faces = [start], []
        seen.add(start.index)
        while stack:
            face = stack.pop()
            faces.append(face)
            for edge in face.edges:
                for other in edge.link_faces:
                    if other.index not in seen and other.material_index in slots:
                        seen.add(other.index)
                        stack.append(other)
        weights: Counter[str] = Counter()
        for vert in {v for f in faces for v in f.verts}:
            for group, weight in vert[deform].items():
                weights[names[group]] += weight
        uvs = np.array([loop[uv_layer].uv[:] for f in faces for loop in f.loops])
        rows = np.clip((uvs[:, 1] * height).astype(int), 0, height - 1)
        cols = np.clip((uvs[:, 0] * width).astype(int), 0, width - 1)
        dominant = weights.most_common(1)[0][0] if weights else ""
        islands.append(Island(faces, dominant, texture[rows, cols, :3].mean(axis=0)))
    return islands


def material_faces(obj: bpy.types.Object, bm: bmesh.types.BMesh, material_name: str) -> list[bmesh.types.BMFace]:
    slots = {i for i, s in enumerate(obj.material_slots) if s.material and s.material.name == material_name}
    return [f for f in bm.faces if f.material_index in slots]


def world_positions(obj: bpy.types.Object, bm: bmesh.types.BMesh) -> np.ndarray:
    matrix = np.array(obj.matrix_world)
    local = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    return (local @ matrix[:3, :3].T + matrix[:3, 3]).astype(np.float32)


def bone_world(armature: bpy.types.Object, bone_name: str) -> np.ndarray:
    head = armature.matrix_world @ armature.data.bones[bone_name].head_local
    return np.array(head[:], dtype=np.float32)


def save_milestone(target: Path) -> None:
    if target.exists():
        raise FileExistsError(f"{target} already exists; milestones are never overwritten")
    bpy.ops.wm.save_as_mainfile(filepath=str(target), compress=True, copy=True)
    logger.info("Saved %s", target)
