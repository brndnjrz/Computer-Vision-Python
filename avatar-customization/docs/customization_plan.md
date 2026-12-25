# Customization plan

Status (2026-12-24):
- Done: Phase 0 (v1), Phase 1 (v2, roots strengthened), Phase 2 (v3), Phase 3 (v4), Phase 4 (v5), Phase 5 (v6), Phase 7 (v7), whiter hair (v8), the Phase 6 bob haircut (v9), and the Phase 6 sleeve and back-panel trim (v10).
- The app runs v10 (installed 2026-12-24; the previous app model, v9, is backed up as `character.backup-2026-12-24-v9.vrm`).
- Remaining Phase 6 option: adding a fitted jacket layer.
- Decisions: chin-length bob instead of the braid (done in v9). Whiter, less violet hair (done in v8). Stay on VRM 0.x. There is no sword. What looked like one is the sleeve flaps; see the inventory correction.

The goal is to turn `character.vrm` into the AI assistant from `references/`: silver-white hair fading to lavender, violet eyes with cyan glints, glossy black techwear with pearl, violet and cyan linework, a headset, a hair clip and a pendant. The rig, lip-sync and VRM compatibility have to survive every step.

Every phase works the same way:
1. A script in `scripts/` makes the change on a new versioned `.blend` copy.
2. `render_previews.py` (and `render_shape_keys.py` for faces) renders before and after.
3. You approve the change.
4. The milestone is saved, and the change is logged in `CHANGELOG.md`.

## Palette

| Name | Hex | Planned use |
|---|---|---|
| Silver | #DCD6EF | Hair mid-lengths, highlights |
| Lavender | #AA8BE0 | Hair tips and underlayer, rim light, accent trim |
| Deep violet | #493368 | Hair roots, clothing accent panels, hair shading |
| Midnight | #171725 | Main clothing color, render background |
| Pearl | #F3F2F8 | Clothing panels, hair highlight peaks |
| Cyan | #6EE7F5 | Iris glints, glowing linework (emission), headset light |

## Recommended order

Phase 0 isn't in your brief. It's quick, invisible in a still image, and fixes things you'll notice immediately in the companion app. The rest follows your brief's order.

### Phase 0: Fix what is broken (settings only, no visual change). DONE: v1
- Rewire **Blink** to `vrc.blink_left` (which really closes both eyes) instead of `Blink Happy`.
- Move `Blink Happy` to **Joy** (the smiling closed eyes suit "happy"), so Joy does something.
- Leave Blink_L / Blink_R as they are for now. Real one-eye winks need new shape keys (Phase 3).
- Map the `leftEye` / `rightEye` humanoid bones to `LeftEye` / `RightEye`, and set the look-at range to about 10° horizontally and 8° vertically, so the eyes follow the camera or your hand.
- Map `leftToes` / `rightToes` while we're there.
- Files: `scripts/fix_vrm_settings.py` produces `models/character_v1.blend`.
- Check: shape-key renders, eye-bone rotation renders, then export, reimport and compare.

### Phase 1: Hair color. DONE: v2
- Build a **mask** of the hair strands from the mesh's UV islands. This excludes the irises, tassels, fan and ornaments that share the same texture.
- Recolor using the texture's own brightness, so every painted strand, highlight and shadow stays. Dark areas map to deep violet and bright areas to silver and pearl.
- Add a **root-to-tip gradient** from each texel's height on the model (computed from the mesh, not guessed): violet roots, silver lengths, lavender tips like reference 4.
- Change the hair material's pink shade color to a cool lavender, and add a faint lavender rim light.
- Original textures are never edited. Output goes to `textures/customized/Hair_Diffuse.png`.
- Files: `scripts/customize_hair.py` produces `character_v2.blend`.
- Limit: this keeps the hairstyle, including the long braid and blunt bangs. The references show straight, loose hair. Changing the style is mesh work (Phase 6 option).

### Phase 2: Eyes, brows, light makeup. DONE: v3
- Iris (in `Hair_Diffuse`, bottom right): shift it toward a clearer violet, and add a small cyan glint in the iris and pupil highlight.
- Brows: tint them from navy to deep violet so they match the new hair.
- Face: add a soft blush on the cheeks and a subtle violet tint in the eyeliner and inner lid.
- Files: `scripts/customize_eyes.py` produces `character_v3.blend`.

### Phase 3: Clothing color. DONE: v4
- The clothing is part of the body texture, not a separate mesh. Recoloring is a masked edit of `Body_Diffuse`.
- Kimono and sleeves become midnight black with pearl-white panels. The burgundy obi becomes deep violet. Gold trim becomes silver metallic. The tomoe crests and patterns become violet or cyan linework.
- Add an **emission map** so the cyan linework glows a little. This is the "illuminated details" look from references 1 and 2.
- Change the body material's shade color to a cool, near-neutral tone, so black fabric doesn't shade pink.
- Files: `scripts/customize_clothing.py` produces `character_v4.blend`.
- Limit: the silhouette stays a kimono with big sleeves and a long back panel. The references are sleek jackets and bodysuits. Recoloring gets the palette right but not the shape. See Phase 6.

### Phase 4: Expressions. DONE: v5 (see CHANGELOG for the final shape key names)
- Distinguish where each part of an expression lives:
  - **Face shape keys** (`vrm-mesh`): mouth corners, eyelids.
  - **Brow shape keys**: added to the body mesh, because the brows live there.
  - **Material expressions**: blush strength.
  - **Bones and runtime**: head tilt, gaze, idle motion. These are done in the companion app, not as shape keys.
- New shape keys, built from vertex moves only (no added or removed vertices): Smile, SmirkLeft, BrowRaiseLeft/Right, BrowInnerUp, BrowDown, EyeWide, EyeNarrow, and true WinkLeft/WinkRight.
- New expressions built from those: Confident, Curious, Thinking, Listening, Amused, Concerned, Excited, Focused, Embarrassed, Playful. Plus the standard Joy, Angry, Sorrow and Fun, so any VRM app gets emotions.
- The companion app's expression panel and reactions get updated to use them.
- Test routine: `render_shape_keys.py` renders each expression at 25%, 50% and 100% strength into a review sheet.
- This is the most hands-on phase. Each shape is scripted (selecting vertex regions and moving them), then you review the renders, and we iterate.

### Phase 5: Accessories. DONE: v6 (clip and pendant copy the weights of the surface under them)
- Headset: a band and ear cups with a cyan light ring, like reference 2.
- Hair clip: a geometric clip, like references 1 and 3.
- Pendant: a small glowing gem at the collar.
- Each is its own small mesh with its own material, weighted 100% to `Head` or `Chest`, so it moves with the rig.
- Nothing is downloaded. Everything is built from primitives in a script.

### Phase 6: Shape changes (optional, decide after Phase 3)
Choose any or none:
- ~~Hide or remove the sword~~: there is no sword. The shape was the sleeve flaps seen edge-on (see the next item).
- **Trim the kimono sleeves and back panel**: DONE in v10 (`scripts/customize_silhouette.py`, bone chains shortened, nothing deleted).
- **New hairstyle**: DONE in v9 (chin-length bob, `scripts/customize_bob.py`). Original note: shorter or loose hair instead of the braid. This replaces hair geometry, so the braid spring group from Phase 7 will need redoing: re-run `customize_physics.py` with the new hair chains. The headset band is fitted to the current hair surface, so re-run `customize_accessories.py` too. The Phase 1 recolor script can be re-run on the new hair, since it finds hair pieces by bone, material and color rather than by fixed names.
- **Add a fitted jacket or bodysuit layer** with weights copied from the body.

These are the "advanced" items. Each would get its own plan before starting.

### Phase 7: Physics and movement. DONE: v7 (breast bones deliberately left without physics; no upper-arm colliders)
- Fill the empty spring bone group: hair (`+Hair*`), skirt and hem (`+Hem*`, `+Skirt*`), sleeves (`+Sleeve*`), bows (`+Bowknot*`) and chest. Use separate stiffness per family.
- Add colliders on the head, neck, chest, upper arms and thighs, so hair and sleeves don't pass through the body.
- In the companion app: idle breathing, smoother expression transitions, eye tracking (once Phase 0 is done), and lip-sync later in the voice phase.
- Test with a short animation strip (`look` frames, or a scripted render sequence) rather than assuming it works.

## Export and validation (end of every phase that ships a .vrm)
1. Export VRM 0.x with the VRM Add-on to `models/character_custom.vrm`. Never write to `originals/`.
2. Reimport the export into an empty scene. Compare it against `docs/vrm_file_summary.json`:
   - humanoid bone count
   - expressions and their binds
   - spring bones
   - material count
3. Run the shape-key renders again on the reimported file.
4. Copy the export to `companion/frontend/public/models/character.vrm` (after backing up the current one) and check it in the app.

## Open decisions
1. Sword on her back: keep, hide, or remove later?

## Hair tuning knobs (top of scripts/customize_hair.py)
| Constant | Now | Effect |
|---|---|---|
| `ROOT_STRENGTH` / `ROOT_SOLID_M` / `ROOT_END_M` | 0.92 / 0.08 m / 0.32 m | How violet the crown gets, how far it stays solid, and where the tint ends |
| `TIP_START_M` / `TIP_FULL_M` | 0.25 / 0.75 m | Where the lavender starts and where it is complete |
| `UNDERLAYER_STRENGTH` | 0.55 | How violet the inner layers of hair get |
| `SHADOW_GAIN` / `HIGHLIGHT_GAIN` | 2.6 / 1.2 | Strand contrast |
| `HAIR_SHADE_COLOR`, `HAIR_RIM_COLOR` | lavender | MToon shadow tint and rim light |

## Other tuning knobs
| Script | Constants | Effect |
|---|---|---|
| `customize_eyes.py` | `IRIS_RAMP`, `IRIS_CYAN_GLINT`, `BROW_RAMP`, blush settings | Iris color and glint, brow color, cheek blush |
| `customize_clothing.py` | `FABRIC_RAMP`, `EMISSION_STRENGTH` | Clothing tones, linework glow |
| `customize_expressions.py` | `EXPRESSIONS`, `SMILE_MOVE_M`, `BROW_RAISE_M`, `BLUSH_ALPHA_ON` | Expression recipes and how far each shape moves |
| `customize_accessories.py` | `BAND_*`, `CUP_*`, `CLIP_*`, `PENDANT_*` | Accessory sizes, gaps and placement |
| `customize_physics.py` | `GROUPS`, `SPHERES` | Spring stiffness, gravity and drag per family, and collider sizes |
| `customize_hair.py` | `TONES` (`v2`, `soft-white`) | Hair looks. Add a preset rather than editing one, so older versions stay reproducible |
| `customize_bob.py` | `CUT_Z_M`, `CUT_SLOPE`, `CURL_BAND_M`, `CURL_IN_M` | Bob length, front-to-back angle, and how much the ends turn in |
