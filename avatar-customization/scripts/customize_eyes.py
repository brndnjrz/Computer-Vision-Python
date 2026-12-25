"""Phase 2: violet irises with cyan glints, violet brows, plum-tinted eyeshadow, soft blush.

Reads the textures packed in the input .blend (so it builds on earlier phases), edits
only the masked regions, and saves a new milestone.

Regions (each limited by mesh, not by guessing image coordinates):
- Iris: faces driven by the eye bones, in Hair_Diffuse.
- Brows: the two small brow pieces on the body mesh, in Face_Diffuse.
- Eyeshadow and lashes: forward-facing face-mesh texels inside an ellipse around each eye.
- Blush: face-mesh texels near a cheek point found on the face surface below each eye.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender -b models/character_v2.blend \
        --python scripts/customize_eyes.py -- textures/customized renders/v3 models/character_v3.blend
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
    dilate,
    find_islands,
    hex_rgb,
    hsv_to_rgb,
    load_image_pixels,
    luminance,
    material_faces,
    ramp,
    rasterize,
    replace_image_pixels,
    rgb_to_hsv,
    save_milestone,
    save_png,
    script_args,
    smoothstep,
    world_positions,
)

logger = logging.getLogger("customize_eyes")

BODY_MESH = "vrm-mesh_WithoutBlendShape"
FACE_MESH = "vrm-mesh"
HAIR_MATERIAL = "GenshinHair 9"
FACE_MATERIAL = "Face 3"
EYE_BONES = ("LeftEye", "RightEye", "+EyeBone_L_A01", "+EyeBone_R_A01")
CYAN = hex_rgb("#6EE7F5")

# Iris: brightness -> colour. Dark rim, rich violet body, light violet lower half.
IRIS_RAMP = [(0.0, "#140824"), (0.10, "#3a1660"), (0.25, "#7434c0"), (0.45, "#a060e8"), (0.65, "#d2b0ff")]
IRIS_CYAN_GLINT = 0.30  # how cyan the brightest lower crescent gets
IRIS_HIGHLIGHT_TO_CYAN = 0.85  # the blue highlight dot becomes this cyan

# Brows: brightness -> colour, matched to the violet hair roots.
BROW_RAMP = [(0.0, "#2a1a46"), (0.12, "#5e4590"), (0.35, "#7a62b0")]
BROW_DILATE_PX = 24  # also recolour the navy padding around the brow shape (it bleeds in at a distance)

# Eyeshadow / lashes near the eyes. The eye bones pivot deep inside the head, so regions
# are measured from the front: horizontal (x) and vertical (z) offsets only, on
# forward-facing surface.
EYE_REGION_M = (0.044, 0.026)  # half-width, half-height of the ellipse around each eye
EYE_REGION_OUTWARD_M = 0.007  # shift the ellipse toward the outer corner (eyeshadow wings)
EYE_REGION_RAISE_M = 0.004  # centre the ellipse slightly above the bone (eyeshadow sits high)
SHADOW_TARGET_HUE = 322.0  # plum
SHADOW_HUE_MIX = 0.55
LASH_TARGET = hex_rgb("#2a1838")
LASH_MIX = 0.5

# Blush.
BLUSH_COLOUR = hex_rgb("#F39BB4")
BLUSH_STRENGTH = 0.28
BLUSH_OFFSET_M = (0.012, -0.030)  # outward from the eye, downward from the eye
BLUSH_SIGMA_M = (0.015, 0.009)  # horizontal, vertical spread
FRONT_FACING = -0.35  # vertex normal y below this counts as facing forward (the model faces -Y)


def eye_islands_mask(texture: np.ndarray) -> np.ndarray:
    obj = bpy.data.objects[BODY_MESH]
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    islands = [i for i in find_islands(obj, bm, HAIR_MATERIAL, texture) if i.dominant_bone in EYE_BONES]
    faces = [f for i in islands for f in i.faces]
    zero = np.zeros((len(bm.verts), 1), dtype=np.float32)
    mask, _ = rasterize(faces, bm.loops.layers.uv.active, zero, texture.shape[:2])
    bm.free()
    logger.info("Iris pieces: %d (%d faces), %d texels", len(islands), len(faces), mask.sum())
    return mask


def recolor_iris(texture: np.ndarray, mask: np.ndarray) -> np.ndarray:
    rgb = texture[..., :3]
    hsv = rgb_to_hsv(rgb)
    lum = luminance(rgb)
    rows = np.nonzero(mask.any(axis=1))[0]
    row_index = np.arange(texture.shape[0])[:, None].astype(np.float32)
    height_in_iris = (row_index - rows.min()) / max(rows.max() - rows.min(), 1)  # 0 bottom, 1 top

    white = (hsv[..., 1] < 0.15) & (hsv[..., 2] > 0.85)
    blue_dot = (hsv[..., 0] > 215) & (hsv[..., 0] < 250) & (hsv[..., 1] > 0.4) & (hsv[..., 2] > 0.7)
    body = mask & ~white & ~blue_dot

    out = rgb.copy()
    new_body = ramp(lum, IRIS_RAMP)
    glint = IRIS_CYAN_GLINT * smoothstep(0.50, 0.68, lum) * (1 - smoothstep(0.15, 0.35, height_in_iris))
    new_body = new_body * (1 - glint[..., None]) + CYAN * glint[..., None]
    out[body] = new_body[body]
    dots = mask & blue_dot
    out[dots] = rgb[dots] * (1 - IRIS_HIGHLIGHT_TO_CYAN) + CYAN * IRIS_HIGHLIGHT_TO_CYAN
    logger.info("Iris texels: %d recoloured, %d highlight dots to cyan, %d white highlights kept",
                body.sum(), dots.sum(), (mask & white).sum())
    result = texture.copy()
    result[..., :3] = out
    return result


def face_regions(texture: np.ndarray) -> dict[str, np.ndarray]:
    """Masks and weights on Face_Diffuse: brows, eye surroundings, blush weight, face-mesh coverage."""
    shape = texture.shape[:2]
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    eyes = [bone_world(arm, "LeftEye"), bone_world(arm, "RightEye")]

    body = bpy.data.objects[BODY_MESH]
    body_bm = bmesh.new()
    body_bm.from_mesh(body.data)
    brow_islands = []
    for island in find_islands(body, body_bm, FACE_MATERIAL, texture):
        vs = [l[body_bm.loops.layers.uv.active].uv.y for f in island.faces for l in f.loops]
        if min(vs) > 0.9:
            brow_islands.append(island)
    zero = np.zeros((len(body_bm.verts), 1), dtype=np.float32)
    brow_mask, _ = rasterize([f for i in brow_islands for f in i.faces], body_bm.loops.layers.uv.active, zero, shape)
    body_bm.free()
    logger.info("Brow pieces: %d, %d texels", len(brow_islands), brow_mask.sum())

    face = bpy.data.objects[FACE_MESH]
    bm = bmesh.new()
    bm.from_mesh(face.data)
    positions = world_positions(face, bm)
    rotation = np.array(face.matrix_world)[:3, :3]
    normals = np.array([v.normal[:] for v in bm.verts], dtype=np.float32) @ rotation.T
    front = normals[:, 1] < FRONT_FACING

    eye_distance = np.full(len(positions), 9.0, dtype=np.float32)
    blush = np.zeros(len(positions), dtype=np.float32)
    for eye in eyes:
        side = np.sign(eye[0])
        ex = (positions[:, 0] - eye[0] - side * EYE_REGION_OUTWARD_M) / EYE_REGION_M[0]
        ez = (positions[:, 2] - eye[2] - EYE_REGION_RAISE_M) / EYE_REGION_M[1]
        eye_distance = np.minimum(eye_distance, np.where(front, np.sqrt(ex * ex + ez * ez), 9.0))

        cx = eye[0] + side * BLUSH_OFFSET_M[0]
        cz = eye[2] + BLUSH_OFFSET_M[1]
        dx = (positions[:, 0] - cx) / BLUSH_SIGMA_M[0]
        dz = (positions[:, 2] - cz) / BLUSH_SIGMA_M[1]
        blush = np.maximum(blush, np.where(front, np.exp(-0.5 * (dx * dx + dz * dz)), 0.0))
        logger.info("Blush centre (%s side) at x %.3f z %.3f; eye at x %.3f z %.3f",
                    "left" if side > 0 else "right", cx, cz, eye[0], eye[2])
    logger.info("Forward-facing face vertices %d of %d; inside eye ellipses %d",
                front.sum(), len(front), (eye_distance < 1).sum())

    fields = np.stack([eye_distance, blush], axis=1).astype(np.float32)
    covered, field = rasterize(material_faces(face, bm, FACE_MATERIAL), bm.loops.layers.uv.active, fields, shape)
    bm.free()
    overlap = covered & brow_mask
    logger.info("Face-mesh texels %d; overlapping the brow strip %d (brow edit skips them)", covered.sum(), overlap.sum())
    zero_field = np.zeros((*shape, 1), dtype=np.float32)
    brow_mask, _ = dilate(brow_mask, zero_field, covered, BROW_DILATE_PX)
    return {
        "brow": brow_mask & ~covered,
        "near_eye": covered & (field[..., 0] < 1.0),
        "blush": np.where(covered, field[..., 1], 0.0),
    }


def recolor_face(texture: np.ndarray, regions: dict[str, np.ndarray]) -> np.ndarray:
    rgb = texture[..., :3].copy()
    hsv = rgb_to_hsv(rgb)
    lum = luminance(rgb)

    brow = regions["brow"]
    rgb[brow] = ramp(lum, BROW_RAMP)[brow]

    near = regions["near_eye"]
    warm = (hsv[..., 0] < 30) | (hsv[..., 0] > 340)
    eyeshadow = near & warm & (hsv[..., 1] > 0.25) & (hsv[..., 2] > 0.4) & (hsv[..., 2] < 0.9)
    lashes = near & warm & (hsv[..., 2] <= 0.4)
    shifted = hsv.copy()
    shifted[..., 0] = SHADOW_TARGET_HUE
    plum = hsv_to_rgb(shifted)
    rgb[eyeshadow] = rgb[eyeshadow] * (1 - SHADOW_HUE_MIX) + plum[eyeshadow] * SHADOW_HUE_MIX
    rgb[lashes] = rgb[lashes] * (1 - LASH_MIX) + LASH_TARGET * LASH_MIX
    logger.info("Eyeshadow texels %d, lash texels %d", eyeshadow.sum(), lashes.sum())

    weight = (regions["blush"] * BLUSH_STRENGTH)[..., None]
    rgb = rgb * (1 - weight) + (rgb * BLUSH_COLOUR) * weight + BLUSH_COLOUR * weight * 0.15
    result = texture.copy()
    result[..., :3] = np.clip(rgb, 0.0, 1.0)
    return result


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = script_args()
    if len(args) != 3:
        logger.error("Usage: blender -b <in.blend> --python customize_eyes.py -- <texture_dir> <render_dir> <out.blend>")
        return 2
    texture_dir, render_dir, target = (Path(a).resolve() for a in args)
    if target.exists():
        logger.error("%s already exists; milestones are never overwritten", target)
        return 1
    version = target.stem.split("_")[-1]

    hair_image = bpy.data.images["Hair_Diffuse"]
    hair = load_image_pixels(hair_image)
    iris_mask = eye_islands_mask(hair)
    hair_new = recolor_iris(hair, iris_mask)

    face_image = bpy.data.images["Face_Diffuse"]
    face = load_image_pixels(face_image)
    regions = face_regions(face)
    face_new = recolor_face(face, regions)

    save_png(hair_new, texture_dir / f"Hair_Diffuse_{version}.png")
    save_png(face_new, texture_dir / f"Face_Diffuse_{version}.png")
    preview = face.copy()
    preview[..., :3] *= 0.5
    preview[regions["brow"], :3] = (0.2, 0.9, 0.4)
    preview[regions["near_eye"], :3] = (0.3, 0.6, 1.0)
    preview[..., 0] = np.maximum(preview[..., 0], regions["blush"])
    save_png(preview, render_dir / "face_regions.png")

    replace_image_pixels(hair_image, hair_new)
    replace_image_pixels(face_image, face_new)
    save_milestone(target)
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
