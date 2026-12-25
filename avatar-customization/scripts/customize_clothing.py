"""Phase 3: recolour the outfit to midnight black and pearl with violet accents, silver trim
and glowing cyan details. Also recolours the hair accessories to match.

Colour groups in Body_Diffuse (measured: purple/lilac fabric ~60%, neutral ~13%, skin ~12%,
burgundy ~11%, gold ~2%), and what each becomes:
- Purple / lilac / neutral fabric: brightness-mapped. Dark purple -> deep violet accents,
  lilac (the main kimono) -> midnight black that keeps its folds, whites -> pearl.
- Burgundy / red: -> violet.
- Gold: -> silver.
- Pale-gold patterns painted on fabric (the swirl crests and linework): -> cyan linework that
  glows through a new emission map. Bright blue-violet details (stars, flowers) do too.
- Skin: untouched. Skin and pale gold share a hue, but skin is painted much brighter
  (measured value 0.94-0.96 vs 0.62-0.71). Skin = bright skin-coloured seeds grown through
  connected skin-coloured texels, which also picks up skin shading.

The same mapping is applied to the accessory pieces in Hair_Diffuse (everything Phase 1
protected except the irises). Pieces are judged against the original hair texture, because
the hair strands are no longer dark violet after Phase 1. Pale gold there becomes silver.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender -b models/character_v3.blend \
        --python scripts/customize_clothing.py -- textures/original/Hair_Diffuse.png \
        textures/customized renders/v4 models/character_v4.blend
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from customize_eyes import EYE_BONES  # noqa: E402
from customize_hair import is_hair  # noqa: E402
from texture_tools import (  # noqa: E402
    dilate,
    find_islands,
    hex_rgb,
    load_image_pixels,
    load_png,
    luminance,
    ramp,
    rasterize,
    replace_image_pixels,
    rgb_to_hsv,
    save_milestone,
    save_png,
    script_args,
    smoothstep,
)

logger = logging.getLogger("customize_clothing")

BODY_MESH = "vrm-mesh_WithoutBlendShape"
BODY_MATERIAL = "GenshinBody 9"
HAIR_MATERIAL = "GenshinHair 9"
CYAN = hex_rgb("#6EE7F5")

# Fabric: brightness -> colour. Not monotonic on purpose: dark purple becomes violet
# accents and the light lilac kimono becomes black, so patterns read as violet on black.
FABRIC_RAMP = [
    (0.00, "#07070d"),
    (0.10, "#121220"),
    (0.22, "#3a2a5c"),
    (0.32, "#493368"),
    (0.42, "#241d38"),
    (0.52, "#171725"),
    (0.66, "#22213a"),
    (0.76, "#3c3a5a"),
    (0.84, "#cfcde0"),
    (0.92, "#F3F2F8"),
    (1.00, "#ffffff"),
]
RED_RAMP = [(0.0, "#140e24"), (0.15, "#2e2048"), (0.30, "#493368"), (0.50, "#7a5cb8"), (0.75, "#AA8BE0")]
GOLD_RAMP = [(0.0, "#1e1d28"), (0.25, "#4a4860"), (0.50, "#9c9ab0"), (0.72, "#d8d7e4"), (0.90, "#F3F2F8")]
CYAN_RAMP = [(0.0, "#0c3a44"), (0.35, "#2fb3c8"), (0.60, "#6EE7F5"), (0.85, "#c8f8ff")]

SKIN_SEED_VALUE = 0.88  # skin-coloured texels at least this bright are certainly skin
SKIN_GROW_VALUE = 0.74  # skin grows through connected skin-coloured texels at least this bright
SKIN_GROW_MAX_STEPS = 1200
EMISSION_STRENGTH = 0.85  # how bright the cyan details glow (multiplies the cyan)
BODY_SHADE_COLOR = (0.86, 0.76, 0.86)  # softer than the original pink; still warm enough for skin


def classify(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Colour groups. ``pale`` is skin-or-pale-gold; the caller decides which it is."""
    hsv = rgb_to_hsv(rgb)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    pale = ((hue < 36) | (hue >= 345)) & (sat >= 0.08) & (sat < 0.40) & (val > 0.55)
    gold = (hue >= 28) & (hue < 65) & (sat >= 0.38)
    red = ((hue >= 318) | (hue < 18)) & (sat >= 0.35) & ~gold
    accent = (hue >= 215) & (hue < 268) & (sat >= 0.35) & (val >= 0.6)
    fabric = ~pale & ~gold & ~red & ~accent
    return {"pale": pale, "gold": gold, "red": red, "accent": accent, "fabric": fabric}


def skin_mask(texture: np.ndarray) -> np.ndarray:
    """Bright skin-coloured seeds, grown through connected skin-coloured texels."""
    hsv = rgb_to_hsv(texture[..., :3])
    pale = classify(texture[..., :3])["pale"]
    allowed = pale & (hsv[..., 2] >= SKIN_GROW_VALUE)
    mask = pale & (hsv[..., 2] >= SKIN_SEED_VALUE)
    seeds = int(mask.sum())
    for step in range(SKIN_GROW_MAX_STEPS):
        grown = mask.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            grown |= np.roll(mask, (dy, dx), axis=(0, 1)) & allowed
        if (grown == mask).all():
            break
        mask = grown
    logger.info("Skin: %d seed texels grown to %d in %d steps", seeds, int(mask.sum()), step)
    return mask


def recolor(
    texture: np.ndarray, region: np.ndarray | None, skin: np.ndarray | None, pale_to: str
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Return (new texture, emission rgb, texel counts).

    ``region`` limits the edit; ``skin`` marks skin pieces (their pale texels stay);
    ``pale_to`` is "cyan" (glowing linework) or "silver" for pale-gold texels elsewhere.
    """
    rgb = texture[..., :3]
    lum = luminance(rgb)
    groups = classify(rgb)
    skin_mask = groups["pale"] & (skin if skin is not None else False)
    groups["skin"] = skin_mask
    groups["pale"] = groups["pale"] & ~skin_mask
    if region is not None:
        groups = {k: v & region for k, v in groups.items()}
    out = rgb.copy()
    out[groups["fabric"]] = ramp(lum, FABRIC_RAMP)[groups["fabric"]]
    out[groups["red"]] = ramp(lum, RED_RAMP)[groups["red"]]
    out[groups["gold"]] = ramp(lum, GOLD_RAMP)[groups["gold"]]
    out[groups["accent"]] = ramp(lum, CYAN_RAMP)[groups["accent"]]
    glow_mask = groups["accent"].copy()
    if pale_to == "cyan":
        out[groups["pale"]] = ramp(lum, CYAN_RAMP)[groups["pale"]]
        glow_mask |= groups["pale"]
    else:
        out[groups["pale"]] = ramp(lum, GOLD_RAMP)[groups["pale"]]
    glow = glow_mask[..., None] * smoothstep(0.35, 0.75, lum)[..., None]
    emission = np.clip(out * glow * EMISSION_STRENGTH, 0.0, 1.0)
    result = texture.copy()
    result[..., :3] = out
    return result, emission, {k: int(v.sum()) for k, v in groups.items()}


def accessory_region(original_texture: np.ndarray) -> np.ndarray:
    """Hair_Diffuse texels belonging to accessory pieces (not hair strands, not irises).

    Pieces are classified against the original texture, where hair is still dark violet.
    """
    texture = original_texture
    obj = bpy.data.objects[BODY_MESH]
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    uv_layer = bm.loops.layers.uv.active
    islands = find_islands(obj, bm, HAIR_MATERIAL, texture)
    accessories = [i for i in islands if not is_hair(i) and i.dominant_bone not in EYE_BONES]
    protected = [i for i in islands if is_hair(i) or i.dominant_bone in EYE_BONES]
    zero = np.zeros((len(bm.verts), 1), dtype=np.float32)
    shape = texture.shape[:2]
    acc_mask, _ = rasterize([f for i in accessories for f in i.faces], uv_layer, zero, shape)
    keep_mask, _ = rasterize([f for i in protected for f in i.faces], uv_layer, zero, shape)
    bm.free()
    acc_mask &= ~keep_mask
    acc_mask, _ = dilate(acc_mask, np.zeros((*shape, 1), dtype=np.float32), keep_mask, 4)
    logger.info("Accessory pieces in the hair texture: %d (%d texels)", len(accessories), acc_mask.sum())
    return acc_mask


def add_emission(material: bpy.types.Material, image: bpy.types.Image) -> None:
    mtoon1 = material.vrm_addon_extension.mtoon1
    mtoon1.emissive_texture.index.source = image
    mtoon1.emissive_factor = (1.0, 1.0, 1.0)
    logger.info("Emission map %s on %s", image.name, material.name)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = script_args()
    if len(args) != 4:
        logger.error("Usage: blender -b <in.blend> --python customize_clothing.py -- "
                     "<original_hair.png> <texture_dir> <render_dir> <out.blend>")
        return 2
    original_hair, texture_dir, render_dir, target = (Path(a).resolve() for a in args)
    if target.exists():
        logger.error("%s already exists; milestones are never overwritten", target)
        return 1
    version = target.stem.split("_")[-1]

    body_image = bpy.data.images["Body_Diffuse"]
    body = load_image_pixels(body_image)
    skin = skin_mask(body)
    body_new, body_emission, counts = recolor(body, None, skin, pale_to="cyan")
    logger.info("Body texels by group: %s", counts)

    hair_image = bpy.data.images["Hair_Diffuse"]
    hair = load_image_pixels(hair_image)
    region = accessory_region(load_png(original_hair))
    hair_new, hair_emission, hair_counts = recolor(hair, region, None, pale_to="silver")
    logger.info("Hair-texture accessory texels by group: %s", hair_counts)

    save_png(body_new, texture_dir / f"Body_Diffuse_{version}.png")
    save_png(hair_new, texture_dir / f"Hair_Diffuse_{version}.png")
    for name, emission in (("Body_Emission", body_emission), ("Hair_Emission", hair_emission)):
        pixels = np.concatenate([emission, np.ones((*emission.shape[:2], 1), dtype=np.float32)], axis=-1)
        save_png(pixels, texture_dir / f"{name}_{version}.png")
        image = bpy.data.images.new(name, pixels.shape[1], pixels.shape[0], alpha=True)
        replace_image_pixels(image, pixels)
        add_emission(bpy.data.materials[BODY_MATERIAL if name.startswith("Body") else HAIR_MATERIAL], image)

    groups = classify(body[..., :3])
    groups["skin"] = groups["pale"] & skin
    groups["pale"] = groups["pale"] & ~skin
    preview = body.copy()
    colours = {"fabric": (0.35, 0.25, 0.55), "skin": (1.0, 0.8, 0.6), "gold": (1.0, 0.85, 0.0),
               "red": (0.9, 0.1, 0.2), "accent": (0.0, 1.0, 1.0), "pale": (0.0, 0.8, 0.9)}
    for name, colour in colours.items():
        preview[groups[name], :3] = colour
    save_png(preview, render_dir / "clothing_groups.png")

    replace_image_pixels(body_image, body_new)
    replace_image_pixels(hair_image, hair_new)
    mtoon = bpy.data.materials[BODY_MATERIAL].vrm_addon_extension.mtoon1.extensions.vrmc_materials_mtoon
    logger.info("Body shade color %s -> %s", tuple(round(c, 3) for c in mtoon.shade_color_factor), BODY_SHADE_COLOR)
    mtoon.shade_color_factor = BODY_SHADE_COLOR
    save_milestone(target)
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
