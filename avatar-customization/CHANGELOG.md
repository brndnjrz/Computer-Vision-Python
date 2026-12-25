# Changelog

## 2026-12-24: v10 (Phase 6, sleeker outline: shorter sleeves and back panel)
Built from v9 by `scripts/customize_silhouette.py --sleeve 0.2 --hem 0.3`. Output: `models/character_v10.blend`, `models/character_v10.vrm` (SHA-256 `8a925d78...76e9a`). This is the current final model. Approved: the "strong" variant, picked from a moderate/strong comparison (moderate was sleeves 0.35, panel 0.42).
- Method: the physics bone chains that carry the flaps and panel are shortened, and each vertex moves by its own blend of those bones, so the cloth pulls up toward the arm or waist. No geometry deleted or added (13,333 vertices before and after; 2,870 moved). Trim, corner ornaments, weights, shape keys and spring groups are kept. The printed pattern on the shortened parts is compressed to match.
- Sleeve flaps: `+SleeveB_R_A31-33`, `+SleeveB_R_A41-43`, `+SleeveB_L_A21-23` scaled to 20% of their length (about 9 cm of drop instead of 47 cm).
- Back panel: `+HemB_*_B02-04` and `+HemB_*_C12-14` scaled to 30%. The first bone at the waist is unchanged. The panel now ends just below the hips instead of at the shins.
- 21 bone rest positions moved to match. Bone orientations are unchanged (checked by the script), and no humanoid bone moved (the script refuses otherwise).
- Verified:
  - Renders: `renders/v10/` and `renders/v10/expressions/`.
  - `compare_vrm.py` v9 vs v10: no structural differences.
  - `check-vrm.mjs`: all expressions as in v9, no face shape stuck on, collider penetration 0. Swing is calmer: sleeves at most 0.135 m (was 0.311), back panel at most 0.20 m (was 0.334).
- Installed in the app: `companion/frontend/public/models/character.vrm` (the app was running v9, not v7 as the notes said; v9 is backed up beside it as `character.backup-2026-12-24-v9.vrm`).

## 2026-12-24: v9 (Phase 6, chin-length bob)
Built from v8 by `scripts/customize_bob.py`. Output: `models/character_v9.blend`, `models/character_v9.vrm`. Approved: "make shorter hairstyle like a bob haircut".
- Braid removed: 1,171 faces, including its ribbon and tassel (the pieces driven by braid bones `+HairB_L_B02` and below). The braid bones are kept; they now carry no mesh.
- The remaining hair pieces (1,799 faces) are cut along a plane just under the chin: 1.557 m at the front, rising to 1.587 m at the back (a slight A-line). Everything below is removed. Only hair pieces are cut. Hair is found the same way as in Phase 1, against the original texture.
- The last 5 cm of each cut end curl in toward the head, by up to 1 cm (231 vertices), so the ends turn under.
- Body mesh: 14,220 to 13,333 vertices. The brow shape keys survive. The script checks the cut-line vertices for stray shape-key offsets and found none.
- The "Hair braid" spring group is removed. Side hair, skirt, sleeves and bows keep their physics.
- The headset, clip and pendant need no change, because the crown and ear-level hair are untouched.
- Verified:
  - Renders: `renders/v9/`.
  - Every expression re-rendered: `renders/v9/expressions_sheet.png`. Brows, winks and blush all still work.
  - Export re-imports with 53 humanoid bones.
  - `compare_vrm.py` against v7 shows only the hair material tint and the removed spring group.
  - `check-vrm.mjs` (`docs/check_vrm_v9.json`): no stuck shapes; 42 joints; nothing ends inside a collider.
- Not changed: the thin white strand below her right ear is the flower ornament's tassel, not hair.

## 2026-12-24: v8 (whiter, less violet hair)
Built from v7 by `scripts/customize_hair.py --tone soft-white --onto-current`. Output: `models/character_v8.blend`, `textures/customized/Hair_Diffuse_v8.png`.
- `customize_hair.py` now has named tone presets (`TONES`). `v2` is unchanged: re-running it reproduces the v2 texture byte for byte (checked).
- `soft-white`, changes from v2:
  - Near-white lengths (#ECEAF5).
  - Root violet 0.92 to 0.55 strength, reaching 20 cm instead of 32.
  - Paler, partial lavender tips (#BBA6E6, at most 55%).
  - Lighter underlayers and shadows (shadow violet mix 0.75 to 0.55).
  - Hair shade color (0.82, 0.80, 0.90).
- `--onto-current` replaces only hair texels, so the irises and ornaments keep their Phase 2 and 3 colors.

## 2026-12-24: correction (no sword)
- The inventory said the model had a sword on its back. It doesn't. The blade-like shape in the side view is the kimono sleeve flaps (`+SleeveB*`), which hang straight back in the T-pose and look like a blade edge-on. Confirmed by rendering with only those pieces removed (in memory, not saved). Nothing was deleted for this. Trimming the sleeves remains an optional Phase 6 item.

## 2026-12-24: app model
- `companion/frontend/public/models/character.vrm` is now v7 (on request). v2 is kept as `character.backup-2026-12-24-v2.vrm`, and the original as `character.backup-2026-12-24-original.vrm`.

## 2026-12-24: v7 (Phase 7, physics)
Built from v6 by `scripts/customize_physics.py`. Output: `models/character_v7.blend`, `models/character_v7.vrm`. - Spring bones on the model's existing physics chains. No bones were added or removed.

  | Group | Chains | Stiffness | Gravity | Drag |
  |---|---|---|---|---|
  | Hair braid | `+HairB_L_B01` (6 bones) | 1.8 | 0.10 | 0.80 |
  | Side hair | `+HairS_L_A11`, `+HairS_R_B11` | 1.2 | 0.10 | 0.50 |
  | Skirt and hem | 8 chains (`+HemB*`, `+HemF*`, `+SkirtS*`) | 1.6 | 0.15 | 0.60 |
  | Sleeves | `+SleeveB_R_A41`, `+SleeveS_L_A21` | 1.8 | 0.10 | 0.60 |
  | Bows | `+BowknotB_CB_A01`, `+BowknotF_R_A11` | 2.0 | 0.10 | 0.70 |

- Left without physics on purpose: the breast bones. The eye helper bones and the forearm twist bone are not physics bones.
- Colliders: 16 spheres on the head, neck, chest, spine, hips, thighs and knees. Upper-arm colliders were left out because the sleeves hang from the arms, so arm colliders would fight them. Any sphere that would overlap a spring joint at rest is shrunk automatically. The two chest spheres went from 10 cm to 5 cm, and the top thigh spheres from 7.5 cm to 7 cm.
- Tuning: the first pass let the braid sag 21 cm under gravity alone. Raising stiffness and lowering gravity brought that to 6 cm. Extra drag then cut the braid's swing from 47 cm to 35 cm in the stress test.
- Verified with `companion/frontend/scripts/check-vrm.mjs` (loads the file with the app's own three-vrm). Full report: `docs/check_vrm_v7.json`.
  - 48 joints, 16 colliders, all values finite.
  - Nothing is inside a collider at the end of the test.
  - The test stands still for 2 s, then sways the hips 15 cm at 1.2 Hz for 3 s. That is much stronger than the app's idle motion.
  - Sag at rest is at most 6 cm. Worst swing during the sway: braid 35 cm, back hem 33 cm, right sleeve 31 cm; the others 2-10 cm.
- Assumed, not verified: how it looks in motion in the app. Only numbers were checked, no animation was watched.

## 2026-12-24: v6 (Phase 5, accessories)
Built from v5 by `scripts/customize_accessories.py`. Output: `models/character_v6.blend`, `models/character_v6.vrm`.
- Three new objects, built from simple shapes in the script. Nothing was downloaded, and the original meshes are untouched.
  - **Headset** (Head bone): a dark band over the crown with a cyan inlay, and ear cups with silver plates, cyan rings and a small cyan status light. The band follows the measured outer hair surface (ray casts every degree, padded and smoothed) with a 5 mm gap. The cups sit 3 mm outside the hair at each side.
  - **HairClip**: two silver hexagonal bars with cyan inlays, on the front bangs on the model's left. The original ornament is on her right. It copies the bone weights of the hair under it.
  - **Pendant**: a glowing cyan gem with a silver cap and ring, hanging below the collar knot. It copies the weights of the chest under it (Chest).
- New MToon materials: Accessory Dark (#171725), Accessory Silver (#DCD6EF) and Accessory Glow (#6EE7F5, emissive).
- Fixed during the work: new materials start with emission strength 0, so the first export had no glow. The script now sets it to 1.
- Verified:
  - Renders in `renders/v6/`, including the new `head_front`, `head_side` and `head_side_right` close-ups.
  - No clipping into the hair at rest. On her right, the band passes behind the existing flower ornament.
  - Export re-imports with 6 meshes and 53 humanoid bones. `_EmissionColor` is set on Accessory Glow.

## 2026-12-24: v5 (Phase 4, expressions)
Built from v4 by `scripts/customize_expressions.py`. Output: `models/character_v5.blend`, `models/character_v5.vrm`, `textures/customized/Blush.png`.
- New face shape keys on `vrm-mesh`. They only move vertices; topology is unchanged.
  - `WinkLeft` / `WinkRight`: the existing blink split by side.
  - `HappyWinkLeft` / `HappyWinkRight`: `Blink Happy` split by side.
  - `EyeWide`: the blink reversed at 22%.
  - `Smile`, `SmileLeft` and `Frown`: the measured mouth corners moved up to 5 mm, with a soft falloff.
- New brow shape keys on the body mesh, where the brows live: `BrowUpLeft/Right`, `BrowDownLeft/Right` and `BrowInnerUp` (up to 6.5 mm).
- Blush: a thin copy of the cheek surface (`BlushDecal`, 136 faces, Head bone) with a soft pink texture. It is invisible by default (alpha 0). Embarrassed fades it in through a `_Color` material bind.
- Expressions:
  - Standard: Joy, Angry, Sorrow and Fun now do something. Blink_L and Blink_R are real one-eye winks. Surprised is added; the app maps it to the standard "surprised" preset.
  - Custom: Confident, Curious, Thinking, Listening, Amused, Concerned, Excited, Focused, Embarrassed and Playful.
  - Weights are in the `EXPRESSIONS` table at the top of the script.
- The original shape keys and the lip-sync binds (A, I, U, E, O, Blink) are unchanged.
- Fixed during the work:
  - Smile and brow moves were too faint at first and were strengthened.
  - The blush material exported as a plain material at first, because the add-on's MToon flag was off. The script now sets it.
  - `HappyWinkRight` was saved switched on at rest. Because no expression controls it, it would have kept her right eye shut in the app. All new keys are now reset to 0, and `check-vrm.mjs` reports any face shape left on at rest.
- Verified:
  - Every expression rendered: `renders/v5/expressions_sheet.png`.
  - `check-vrm.mjs`: every expression except neutral and the look directions moves the face (those four are driven by eye bones), no shapes are stuck on, and Embarrassed has its material bind.

## 2026-12-24: v4 (Phase 3, clothing color)
Built from v3 by `scripts/customize_clothing.py`. Output: `models/character_v4.blend`, `models/character_v4.vrm`, `textures/customized/Body_Diffuse_v4.png`, `Hair_Diffuse_v4.png`, `Body_Emission_v4.png`, `Hair_Emission_v4.png`.
- Kimono fabric remapped to midnight black with violet mid-tones and pearl highlights. The burgundy obi became deep violet, gold trim became silver, and the pale patterns became glowing cyan linework.
- Skin is protected by a brightness-seeded mask (skin is brighter than any pale gold pattern), grown over 65 steps: 244,645 texels.
- Accessories on the hair texture (107 pieces) are classified against the original hair texture, so hair strands are never treated as ornaments.
- Emission maps added for both materials, so the cyan linework glows. Body shade color is now a cool tone (0.86, 0.76, 0.86).
- Known minor issue: slight banding in the sleeve gradients.

## 2026-12-24: v3 (Phase 2, eyes, brows, light makeup)
Built from v2 by `scripts/customize_eyes.py`. Output: `models/character_v3.blend`, `textures/customized/Hair_Diffuse_v3.png`, `Face_Diffuse_v3.png`. Not exported on its own; v4 includes it.
- Irises: a violet ramp with a small cyan glint in the lower iris. The blue highlight dot is now cyan; white highlights are kept.
- Brows: navy to deep violet.
- Eye area: subtle plum eyeshadow and slightly softened lashes. Regions are found from the face geometry in front of each eye.
- Blush: soft pink on the cheeks, painted into the face texture.

## 2026-12-24: v2 update (stronger violet roots, at your request)
- Root tint: `ROOT_STRENGTH` 0.92, solid for the first 8 cm below the crown, fading out by 32 cm. Highlights are reduced in the root zone so the violet reads clearly.
- v2 was rebuilt with this change and installed in the app: `companion/frontend/public/models/character.vrm`, SHA-256 `eafc1fd1...21c81`. The original is kept beside it as `character.backup-2026-12-24-original.vrm`.

## 2026-12-24: v2 (Phase 1, hair color)
Built from v1 by `scripts/customize_hair.py`. Output: `models/character_v2.blend`, `models/character_v2.vrm`, `textures/customized/Hair_Diffuse.png`.
- Hair strands are recolored. Silver base, deep-violet shading, pearl highlights, a soft violet tint near the crown, deeper violet on inward-facing underlayers, and lavender from shoulder length down to the braid tip.
- The recolor is driven by each texel's brightness relative to the hair median, so the painted strand lines and highlights are kept.
- Mask: 33 hair pieces (2,694 faces) recolored. 115 pieces sharing the texture are protected: irises, ornaments, tassels, fan, sleeve cords, bows. 151 texels shared by both were left as original. Mask preview: `renders/v2/hair_mask.png`.
- Hair material (MToon): shade color pink (0.935, 0.629, 0.718) to cool lavender (0.70, 0.66, 0.88), and rim light off to a faint lavender (0.10, 0.07, 0.16), fresnel power 4. This material also covers the irises and hair ornaments, so their shadows are now cool instead of pink.
- Tuned over three passes, based on renders: more shadow contrast, stronger tips, a wider root fade, and underlayers added.
- Verified:
  - Export re-imports cleanly.
  - Structure is identical to v1 (`scripts/compare_vrm.py`); only the hair material's shade and rim colors differ.
  - Shape-key and eye renders are unchanged (`renders/v2/shape_keys_sheet.png`, `renders/v2/eye_test_sheet.png`).
- Before/after: `renders/v2/compare_sheet.png`.

## 2026-12-24: v1 (Phase 0, VRM settings fixes)
Built from the baseline by `scripts/fix_vrm_settings.py`. Output: `models/character_v1.blend`, `models/character_v1.vrm`.
- Blink: `Blink Happy` to `vrc.blink_left` (the shape that closes both eyes normally).
- Joy: empty to `Blink Happy`.
- Humanoid: mapped leftEye/rightEye to `LeftEye`/`RightEye`, and leftToes/rightToes to `Left toe`/`Right toe` (now 53 of 55).
- Look-at output range: 0 degrees to 16 (horizontal inner), 20 (horizontal outer), 16 (down), 14 (up). The irises are only 50% weighted to the eye bones, so the visible movement is about half of these values.
- Not changed: Blink_L still closes both eyes, and Blink_R still does nothing. Real winks need new shape keys (expressions phase).
- Verified:
  - Export re-imports cleanly.
  - `compare_vrm.py` against the original shows only the intended changes, plus exporter differences that don't matter: empty contact and reference metadata strings, the unused `secondary` placeholder node dropped, and material render queue 2000 to -1 ("use the shader's default", which is 2000 for opaque).
  - Eye-turn and blink renders: `renders/v1/eye_test_sheet.png`.

## 2026-12-24: Baseline (no changes to the model)
- Copied `companion/frontend/public/models/character.vrm` to `originals/character.vrm` and made it read-only (SHA-256 `5f2724d284aaa27bec55f150cf5ac2288c5761e05ed50d15ad75e08768675f21`).
- Extracted the three textures losslessly to `textures/original/`.
- Imported into an empty scene and saved `models/character_baseline.blend`.
- Rendered baseline views (`renders/baseline/`) and per-shape-key face renders (`renders/baseline/shape_keys/`).
- Wrote `docs/model_inventory.md` and `docs/customization_plan.md`.
