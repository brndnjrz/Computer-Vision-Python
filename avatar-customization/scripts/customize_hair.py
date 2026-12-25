"""Phase 1: recolor the hair to silver-lavender with violet roots and lavender tips.

How it works, in plain terms:
1. Find which pieces of the mesh are hair. Hair pieces use the hair material, are
   driven by the Head or +Hair* bones, and are painted dark blue-violet. Irises,
   ornaments, tassels, sleeve cords and bows share the same texture but fail one of
   those tests, so they are protected.
2. Paint those pieces' triangles into a mask on the 2048x2048 texture, and record
   each texel's distance from the crown of the head (measured on the 3D mesh).
3. Recolor each hair texel. Its brightness relative to the hair's median decides
   shadow vs. base vs. highlight, so every painted strand line and highlight survives.
   The distance from the crown decides root / length / tip color.
4. Save the new texture to textures/customized/, swap it into the hair material,
   cool the material's pink shadow tint, add a faint lavender rim, and save a new
   milestone .blend.

The original texture file is only read, never written.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender -b models/character_v1.blend \
        --python scripts/customize_hair.py -- textures/original/Hair_Diffuse.png \
        textures/customized/Hair_Diffuse.png renders/v2/hair_mask.png models/character_v2.blend

    # v8: whiter tone on top of v7, replacing only hair texels (irises and ornaments keep
    # their Phase 2 and 3 colors)
    ... -b models/character_v7.blend --python scripts/customize_hair.py -- \
        textures/original/Hair_Diffuse.png textures/customized/Hair_Diffuse_v8.png \
        renders/v8/hair_mask.png models/character_v8.blend --tone soft-white --onto-current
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from texture_tools import (  # noqa: E402
    Island,
    dilate,
    find_islands,
    hex_rgb,
    load_image_pixels,
    load_png,
    rasterize,
    replace_image_pixels,
    save_png,
    script_args,
    smoothstep,
)

logger = logging.getLogger("customize_hair")

BODY_MESH = "vrm-mesh_WithoutBlendShape"
HAIR_MATERIAL = "GenshinHair 9"
HAIR_IMAGE = "Hair_Diffuse"


@dataclass(frozen=True)
class Tone:
    """One hair look. Distances are metres from the crown, measured on the mesh."""

    silver: str  # base color along the lengths
    lavender: str  # tip color
    deep_violet: str  # root, underlayer and shadow color
    pearl: str  # highlight color
    root_solid_m: float  # full-strength root color out to here
    root_end_m: float  # root color fades out by here (the front hairline is about 0.15 away)
    root_strength: float  # 0 = no root color, 1 = fully deep violet
    root_highlight_keep: float  # highlight strength inside the root zone
    tip_start_m: float  # lavender starts here (side strands reach about 0.5, the braid 1.6)
    tip_full_m: float  # lavender is complete here
    tip_max: float  # how lavender the tips get at most (1 = fully)
    underlayer_strength: float  # inward-facing layers shade toward deep violet this much
    underlayer_fade_m: tuple[float, float]  # underlayer tint fades out over this range
    shadow_gain: float  # strand contrast below the median brightness
    highlight_gain: float  # strand contrast above it
    shadow_tone_mix: float  # shadow color = base mixed this far toward deep violet
    tip_highlight_keep: float  # highlight strength on the tips
    shade_color: tuple[float, float, float]  # MToon shadow tint (linear)
    rim_color: tuple[float, float, float]  # MToon rim light (linear)
    rim_fresnel_power: float


TONES = {
    # v2: silver lengths, strong violet roots (strengthened on request), lavender tips.
    "v2": Tone("#DCD6EF", "#AA8BE0", "#493368", "#F3F2F8",
               root_solid_m=0.08, root_end_m=0.32, root_strength=0.92, root_highlight_keep=0.35,
               tip_start_m=0.25, tip_full_m=0.75, tip_max=1.0,
               underlayer_strength=0.55, underlayer_fade_m=(0.45, 0.70),
               shadow_gain=2.6, highlight_gain=1.2, shadow_tone_mix=0.75, tip_highlight_keep=0.4,
               shade_color=(0.70, 0.66, 0.88), rim_color=(0.10, 0.07, 0.16), rim_fresnel_power=4.0),
    # v8: whiter and less violet. Near-white lengths, a lighter and shorter root tint,
    # paler lavender tips, lighter shadows.
    "soft-white": Tone("#ECEAF5", "#BBA6E6", "#6A5590", "#FAF9FD",
                       root_solid_m=0.03, root_end_m=0.20, root_strength=0.55, root_highlight_keep=0.6,
                       tip_start_m=0.22, tip_full_m=0.45, tip_max=0.55,
                       underlayer_strength=0.30, underlayer_fade_m=(0.35, 0.55),
                       shadow_gain=2.2, highlight_gain=1.2, shadow_tone_mix=0.55, tip_highlight_keep=0.6,
                       shade_color=(0.82, 0.80, 0.90), rim_color=(0.08, 0.07, 0.12), rim_fresnel_power=4.0),
}

# Underlayers: hair surfaces facing in toward the head (the inner shells you see where
# hair parts) are measured against this head centre.
HEAD_CENTRE_BELOW_CROWN_M = 0.12

DILATE_PX = 6  # grow the mask so texture filtering at seams never shows old purple



def is_hair(island: Island) -> bool:
    """Hair: driven by Head or hair bones, bluish-violet, and not light like the ornaments."""
    r, g, b = island.mean_rgb
    bone_ok = island.dominant_bone == "Head" or island.dominant_bone.startswith("+Hair")
    bluish = b > r + 0.1 and b > g + 0.1
    return bone_ok and bluish and island.luminance < 0.4


def recolor(texture: np.ndarray, mask: np.ndarray, fields: np.ndarray, tone: Tone) -> np.ndarray:
    """Return a copy of ``texture`` with the masked hair texels in the new palette."""
    silver, lavender, deep_violet, pearl = (hex_rgb(c) for c in (tone.silver, tone.lavender, tone.deep_violet, tone.pearl))
    rgb = texture[..., :3]
    luminance = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    median = float(np.median(luminance[mask]))
    relative = luminance / max(median, 1e-4)
    logger.info("Hair luminance median %.3f, 5th-95th percentile of relative brightness %.2f-%.2f",
                median, *np.percentile(relative[mask], [5, 95]))

    d = fields[..., 0:1]
    inward = fields[..., 1:2]
    tip = tone.tip_max * smoothstep(tone.tip_start_m, tone.tip_full_m, d)
    base = silver * (1 - tip) + lavender * tip
    root = tone.root_strength * (1.0 - smoothstep(tone.root_solid_m, tone.root_end_m, d))
    under = tone.underlayer_strength * smoothstep(0.0, 0.5, inward) * (1.0 - smoothstep(*tone.underlayer_fade_m, d))
    violet = np.maximum(root, under)
    base = base * (1 - violet) + deep_violet * violet

    shadow_tone = base * (1 - tone.shadow_tone_mix) + deep_violet * tone.shadow_tone_mix
    rel = relative[..., None]
    shade = np.clip((1.0 - rel) * tone.shadow_gain, 0.0, 1.0)
    light = np.clip((rel - 1.0) * tone.highlight_gain, 0.0, 1.0) * (1.0 - tip * (1.0 - tone.tip_highlight_keep))
    light *= 1.0 - (root / max(tone.root_strength, 1e-6)) * (1.0 - tone.root_highlight_keep)
    out = base * (1 - shade) + shadow_tone * shade
    out = out * (1 - light) + pearl * light

    result = texture.copy()
    result[..., :3] = np.where(mask[..., None], np.clip(out, 0.0, 1.0), rgb)
    return result


def update_material(material: bpy.types.Material, tone: Tone) -> None:
    """Set the hair material's shadow tint and rim light (MToon)."""
    mtoon = material.vrm_addon_extension.mtoon1.extensions.vrmc_materials_mtoon
    logger.info("Hair shade color %s -> %s", tuple(round(c, 3) for c in mtoon.shade_color_factor), tone.shade_color)
    mtoon.shade_color_factor = tone.shade_color
    logger.info("Hair rim color %s -> %s", tuple(round(c, 3) for c in mtoon.parametric_rim_color_factor), tone.rim_color)
    mtoon.parametric_rim_color_factor = tone.rim_color
    mtoon.parametric_rim_fresnel_power_factor = tone.rim_fresnel_power


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = script_args()
    tone_name = "v2"
    if "--tone" in args:
        i = args.index("--tone")
        tone_name = args[i + 1]
        del args[i:i + 2]
    onto_current = "--onto-current" in args
    if onto_current:
        args.remove("--onto-current")
    if len(args) != 4 or tone_name not in TONES:
        logger.error("Usage: ... -- <original.png> <customized.png> <mask_preview.png> <out.blend> "
                     "[--tone %s] [--onto-current]", "|".join(TONES))
        return 2
    tone = TONES[tone_name]
    logger.info("Tone: %s%s", tone_name, " (hair texels only, onto the current texture)" if onto_current else "")
    source, target_png, mask_png, target_blend = (Path(a).resolve() for a in args)
    if "originals" in target_png.parts or target_png == source:
        logger.error("Refusing to overwrite an original texture")
        return 1
    if target_blend.exists():
        logger.error("%s already exists; milestones are never overwritten", target_blend)
        return 1

    texture = load_png(source)
    shape = texture.shape[:2]
    obj = bpy.data.objects[BODY_MESH]
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    uv_layer = bm.loops.layers.uv.active

    islands = find_islands(obj, bm, HAIR_MATERIAL, texture)
    hair = [i for i in islands if is_hair(i)]
    other = [i for i in islands if not is_hair(i)]
    logger.info("Hair-material pieces: %d hair (%d faces), %d protected (%d faces)",
                len(hair), sum(len(i.faces) for i in hair), len(other), sum(len(i.faces) for i in other))
    logger.info("Protected by bone: %s", dict(Counter(i.dominant_bone for i in other)))

    hair_verts = [v for i in hair for f in i.faces for v in f.verts]
    coords = np.array([v.co[:] for v in hair_verts])
    top = coords[:, 2].max()
    near_top = coords[coords[:, 2] > top - 0.02]
    crown = np.array([near_top[:, 0].mean(), near_top[:, 1].mean(), top])
    centre = crown - np.array([0.0, 0.0, HEAD_CENTRE_BELOW_CROWN_M])
    positions = np.array([v.co[:] for v in bm.verts])
    normals = np.array([v.normal[:] for v in bm.verts])
    outward = positions - centre
    outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-6)
    fields = np.stack(
        [np.linalg.norm(positions - crown, axis=1), np.clip(-(normals * outward).sum(axis=1), 0.0, 1.0)], axis=1
    ).astype(np.float32)
    hair_index = sorted({v.index for v in hair_verts})
    logger.info("Crown at %s; hair spans %.2f-%.2f m from it; %.0f%% of hair vertices face inward",
                np.round(crown, 3), fields[hair_index, 0].min(), fields[hair_index, 0].max(),
                100 * (fields[hair_index, 1] > 0.2).mean())

    hair_mask, hair_fields = rasterize([f for i in hair for f in i.faces], uv_layer, fields, shape)
    protected_faces = [f for i in other for f in i.faces]
    face_obj = bpy.data.objects.get("vrm-mesh")
    protected_mask, _ = rasterize(protected_faces, uv_layer, fields, shape)
    if face_obj is not None:
        face_bm = bmesh.new()
        face_bm.from_mesh(face_obj.data)
        face_slots = {i for i, s in enumerate(face_obj.material_slots) if s.material and s.material.name == HAIR_MATERIAL}
        face_faces = [f for f in face_bm.faces if f.material_index in face_slots]
        zero = np.zeros((len(face_bm.verts), fields.shape[1]), dtype=np.float32)
        face_mask, _ = rasterize(face_faces, face_bm.loops.layers.uv.active, zero, shape)
        protected_mask |= face_mask
        face_bm.free()
    overlap = hair_mask & protected_mask
    logger.info("Texels: hair %d, protected %d, shared by both %d (kept original)",
                hair_mask.sum(), protected_mask.sum(), overlap.sum())
    hair_mask &= ~protected_mask
    hair_mask, hair_fields = dilate(hair_mask, hair_fields, protected_mask, DILATE_PX)

    result = recolor(texture, hair_mask, hair_fields, tone)
    if onto_current:
        # Keep everything later phases changed (irises, ornaments) and replace only hair texels.
        current = load_image_pixels(bpy.data.images[HAIR_IMAGE])
        current[hair_mask] = result[hair_mask]
        result = current
    target_png.parent.mkdir(parents=True, exist_ok=True)
    save_png(result, target_png, "HairCustomPreview")

    preview = texture.copy()
    preview[..., :3] *= 0.35
    preview[hair_mask, :3] = (0.2, 0.9, 0.4)
    preview[protected_mask, :3] = (0.9, 0.3, 0.3)
    mask_png.parent.mkdir(parents=True, exist_ok=True)
    save_png(preview, mask_png, "HairMaskPreview")

    replace_image_pixels(bpy.data.images[HAIR_IMAGE], result)
    update_material(bpy.data.materials[HAIR_MATERIAL], tone)
    bm.free()

    bpy.ops.wm.save_as_mainfile(filepath=str(target_blend), compress=True, copy=True)
    logger.info("Saved %s", target_blend)
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
