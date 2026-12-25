# AI Avatar Customization Project

Customize `originals/character.vrm` (VRM 0.x) into an elegant, futuristic AI assistant while keeping its identity, rig, expressions and VRM compatibility. The finished model is used by the companion app in `../companion` (`frontend/public/models/character.vrm`).

Read `docs/model_inventory.md` before editing anything. It records what the model really contains. Several names in the file are misleading (for example, `vrc.blink_left` closes both eyes). `docs/customization_plan.md` is the phased plan.

## Design direction
- Silver-lavender hair with dark violet roots and lavender tips
- Violet eyes with subtle cyan highlights
- Black and pearl-white futuristic clothing, violet accent panels, small cyan glowing details, subtle metallic trim
- Friendly, intelligent, expressive; anime aesthetic
- Palette: Silver #DCD6EF, Lavender #AA8BE0, Deep violet #493368, Midnight #171725, Pearl #F3F2F8, Cyan #6EE7F5
- Visual references: `references/reference_01-04.png`

## Technical requirements
- Never write to `originals/`. The original VRM is read-only on disk.
- Preserve humanoid bone mappings, existing facial shape keys, lip-sync expressions, spring bones and colliders, MToon materials and VRM metadata.
- No topology changes on `vrm-mesh` (the face). Shape keys there must only move vertices.
- Do not delete bones, shape keys or geometry, or apply modifiers, without approval.
- Do not download or install external assets without approval.
- Recolor textures through masks built from UV islands. `Hair_Diffuse` also holds the irises and accessories.
- Each milestone is a new `models/character_vN.blend`. Never overwrite an earlier milestone.
- Every change is a script in `scripts/`, plus an entry in `CHANGELOG.md`.

## How to run things
Blender runs headless from the terminal, so it never disturbs an open Blender window:

```bash
B=/Applications/Blender.app/Contents/MacOS/Blender
python3 -I scripts/inspect_vrm_file.py originals/character.vrm docs/vrm_file_summary.json
python3 -I scripts/extract_textures.py originals/character.vrm textures/original
$B -b --python scripts/build_baseline.py -- originals/character.vrm models/character_baseline.blend docs/blender_inventory.json
$B -b models/character_baseline.blend --python scripts/render_previews.py -- renders/baseline
$B -b models/character_baseline.blend --python scripts/render_shape_keys.py -- renders/baseline/shape_keys

# Milestones (each refuses to overwrite an existing output)
$B -b models/character_baseline.blend --python scripts/fix_vrm_settings.py -- models/character_v1.blend
$B -b models/character_v1.blend --python scripts/customize_hair.py -- textures/original/Hair_Diffuse.png \
    textures/customized/Hair_Diffuse.png renders/v2/hair_mask.png models/character_v2.blend

$B -b models/character_v2.blend --python scripts/customize_eyes.py -- textures/customized renders/v3 models/character_v3.blend
$B -b models/character_v3.blend --python scripts/customize_clothing.py -- textures/original/Hair_Diffuse.png \
    textures/customized renders/v4 models/character_v4.blend
$B -b models/character_v4.blend --python scripts/customize_expressions.py -- textures/customized models/character_v5.blend
$B -b models/character_v5.blend --python scripts/customize_accessories.py -- models/character_v6.blend
$B -b models/character_v6.blend --python scripts/customize_physics.py -- models/character_v7.blend
$B -b models/character_v7.blend --python scripts/customize_hair.py -- textures/original/Hair_Diffuse.png \
    textures/customized/Hair_Diffuse_v8.png renders/v8/hair_mask.png models/character_v8.blend --tone soft-white --onto-current
$B -b models/character_v8.blend --python scripts/customize_bob.py -- textures/original/Hair_Diffuse.png models/character_v9.blend
$B -b models/character_v9.blend --python scripts/customize_silhouette.py -- models/character_v10.blend --sleeve 0.2 --hem 0.3

# Export, validate, review
$B -b models/character_v10.blend --python scripts/export_vrm.py -- models/character_v10.vrm
$B -b models/character_v5.blend --python scripts/render_expressions.py -- renders/v5/expressions
(cd ../companion/frontend && node scripts/check-vrm.mjs ../../avatar-customization/models/character_v10.vrm)
$B -b models/character_v2.blend --python scripts/export_vrm.py -- models/character_v2.vrm
python3 -I scripts/inspect_vrm_file.py models/character_v2.vrm docs/vrm_v2_summary.json
python3 -I scripts/compare_vrm.py docs/vrm_v1_summary.json docs/vrm_v2_summary.json
$B -b models/character_v2.blend --python scripts/render_eye_test.py -- renders/v2/eye_test
../companion/backend/.venv/bin/python scripts/contact_sheet.py renders/v2/eye_test renders/v2/eye_test_sheet.png 4 300
```

`check-vrm.mjs` loads a model with the app's own three-vrm. It reports expressions that do nothing, face shapes stuck on at rest, look-at ranges, and a spring simulation (sag at rest, swing, collider penetration).

Do not pass `--factory-startup`, because the VRM Add-on loads from the user's preferences. The live Blender session (MCP for Blender) is for interactive inspection. Repeatable changes go through scripts.

## Workflow per phase
1. Inspect the current state.
2. Explain the proposed change in plain language.
3. After approval, apply it via a script to a new versioned `.blend`.
4. Render front, side, three-quarter, face and full-body previews, and look at them.
5. Check expressions, materials and rig for breakage.
6. Present the results for approval, then log them in `CHANGELOG.md`.

State clearly what was verified (rendered or read from the file) and what is assumed.

## Restrictions
- The model's license allows modification but not redistribution. `.vrm`, `.blend`, textures, renders and references are gitignored. Only scripts and docs are tracked.
