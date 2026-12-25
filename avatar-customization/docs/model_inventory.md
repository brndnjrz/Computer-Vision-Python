# Model inventory: character.vrm

Generated 2026-12-24 from `originals/character.vrm`. Everything here was read from the file or checked in a render. Inferences are marked **(inferred)**.

Raw data: [`vrm_file_summary.json`](vrm_file_summary.json) (straight from the file) and [`blender_inventory.json`](blender_inventory.json) (after import into Blender 5.3.1 with VRM Add-on).

## In one paragraph

This is a fan-made, Genshin-style model of the Raiden Shogun (purple braid, kimono, tomoe crests) **(inferred from the textures and renders)**. Correction, 2026-12-24: an earlier version of this note listed a sword on her back. There is no sword. The long blade-like shape in the side view is her kimono sleeve flaps (`+SleeveB*` bones) hanging straight back in the T-pose, seen edge-on. This was confirmed by rendering with only those pieces removed. It's a VRM 0.x file exported from Unity (UniVRM 0.97). It has two meshes, three 2048x2048 textures and a 112-bone rig. Lip-sync works. One blink works, but it's wired to the wrong VRM slot. There are no emotion shapes, no eyebrow shapes, no active hair physics, and eye movement is switched off. All three materials are MToon (the standard VRM toon shader), which makes recoloring safe.

## File and license

| Item | Value |
|---|---|
| VRM spec | 0.0 (VRM 0.x) |
| Exporter | UniVRM-0.97.0 / UniGLTF-2.33.0 |
| Size | 5.1 MB, SHA-256 `5f2724d2...68675f21` |
| Title / author / version | "6" / "6" / "6" (placeholder metadata) |
| License (VRoid Hub terms) | modification **allowed**, redistribution **disallowed**, credit not needed, commercial use allowed, sexual content disallowed |

What it means for you: editing it for your own use is allowed. Sharing the file or your edited version is not, so the `.vrm`, `.blend` and texture files stay out of git. The character design belongs to HoYoverse, so a fan model's license can't grant rights to the design itself. Keep this personal.

## Objects

| Object | Type | Parent | Role |
|---|---|---|---|
| `Armature` | Armature | none | Rig and VRM settings |
| `vrm-mesh` | Mesh | Armature | **Face skin, eyelids, mouth.** The only mesh with shape keys |
| `vrm-mesh_WithoutBlendShape` | Mesh | Armature | Everything else: hair, body, clothes, **irises**, **eyebrows**, accessories |
| `secondary` | Empty | Armature | Holds the VRM spring bone data (currently empty, see below) |

## Meshes

| Mesh | Vertices | Faces | Materials (face count) | Shape keys |
|---|---|---|---|---|
| `vrm-mesh` | 1,625 | 2,316 | Face 3 (2,314), GenshinHair 9 (2) | 9 incl. Basis |
| `vrm-mesh_WithoutBlendShape` | 14,220 | 19,178 | GenshinBody 9 (12,691), GenshinHair 9 (5,921), Face 3 (566) | none |

Both meshes have one UV map and an Armature modifier, and use the same 104 vertex groups.

Where the face parts live (checked by vertex weights and UV islands):

| Part | Mesh | Material / texture | Can move with |
|---|---|---|---|
| Face skin, eyelids, lips | `vrm-mesh` | Face 3 / `Face_Diffuse` | shape keys |
| Irises (about 100 vertices each) | `vrm-mesh_WithoutBlendShape` | **GenshinHair 9 / `Hair_Diffuse`**, UV region u 0.83-1.0, v 0.0-0.23 | `LeftEye`/`RightEye` bones (50% weight) plus `+EyeBone_*` helper bones (50%) |
| Eyebrows (24 faces each) | `vrm-mesh_WithoutBlendShape` | Face 3 / `Face_Diffuse`, top-right strip | nothing yet (no shape keys on this mesh) |
| Back of head, ears, neck skin (510 faces) | `vrm-mesh_WithoutBlendShape` | Face 3 / `Face_Diffuse` | bones |

## Shape keys (on `vrm-mesh`)

Checked by rendering each one at full strength (`renders/baseline/shape_keys/`):

| Shape key | What it actually does | Vertices moved |
|---|---|---|
| `Blink Happy` | Both eyes closed in a smiling "^ ^" arc | 923 |
| `vrc.blink_left` | **Both** eyes closed (a normal blink), despite the name | 923 |
| `vrc.blink_right` | **Nothing visible** (moves 1 vertex) | 1 |
| `vrc.v_aa` | Wide open "ah" mouth | 602 |
| `vrc.v_ih` | Wide, teeth-showing "ee" | 599 |
| `vrc.v_ou` | Small round "oo" | 602 |
| `vrc.v_e` | Flat "eh" | 595 |
| `vrc.v_oh` | Round "oh" | 602 |

There are no eyebrow, smile, frown, wide-eye or narrowed-eye shapes.

## VRM expressions (BlendShape groups)

| Expression | Wired to | Result in an app |
|---|---|---|
| A / I / U / E / O | `vrc.v_aa` / `v_ih` / `v_ou` / `v_e` / `v_oh` | Lip-sync works |
| Blink | `Blink Happy` | Every normal blink looks like a smile |
| Blink_L | `vrc.blink_left` | A "left wink" closes **both** eyes |
| Blink_R | `vrc.blink_right` | A "right wink" does nothing |
| Neutral, Joy, Angry, Sorrow, Fun | nothing | Exist but do nothing |
| LookUp / LookDown / LookLeft / LookRight | nothing | Fine, because look-at is bone based |

No expression uses material changes (blush, glow), so material-based expressions are a clean slate.

## Eye movement (look-at)

- Type: **Bone** (eyes turn by rotating eye bones, which is correct for this model).
- Range: `xRange 90` (input) but **`yRange 0` degrees** (output), both horizontal and vertical. The eyes are told to rotate zero degrees, so even a perfect setup would not move them.
- `leftEye` / `rightEye` humanoid bones are **not mapped**, even though `LeftEye` and `RightEye` bones exist and carry the irises.

## Armature

- 112 bones; 49 of 55 VRM humanoid bones mapped (all fingers included).
- Not mapped: `leftEye`, `rightEye` (bones exist), `leftToes`, `rightToes` (bones `Left toe` / `Right toe` exist), `upperChest`, `jaw` (no bone; fine).
- About 50 secondary bones for physics, by family: Hair (9: `+HairB_L_B01-06`, `+HairS_*`), Hem (18), Sleeve (10), Bowknot (7), Skirt (2), Breast (2), EyeBone (2). They are skinned (for example `+HairB_L_B01` moves 570 vertices).

## Physics (spring bones and colliders)

- One spring bone group (stiffness 1, drag 0.4, hit radius 0.02) with **zero bones** in it.
- **Zero collider groups.**
- What this means: hair, skirt and sleeves are rigid in any VRM viewer. The bones to drive them exist; they just aren't hooked up.

## Materials

All three are MToon (`VRM/MToon` in the file; the importer converted them to the add-on's MToon 1.0 node setup). Same settings on all three:

| Setting | Value | Note |
|---|---|---|
| Lit texture / shade texture | same image for both | Recoloring the image recolors both lit and shaded areas |
| Base color | white (1, 1, 1) | Texture shows unmodified |
| Shade color | pinkish (0.97, 0.81, 0.86) | Shadows on everything, hair included, are tinted pink. Needs to change per material for silver hair and black clothes |
| Shade toony / shift | 0.9 / 0 | Hard anime shading |
| Outline | off (mode 0) | No ink outline |
| Rim light | black (off) | Available for a lavender or cyan rim |
| Emission | black, no emission map | Glowing cyan details need an emission map added |
| Alpha | opaque, double-sided | No transparency to preserve |

| Material | Used on | Texture |
|---|---|---|
| Face 3 | face mesh, plus brows and head skin on the body mesh | `Face_Diffuse` |
| GenshinHair 9 | hair, irises, accessories | `Hair_Diffuse` |
| GenshinBody 9 | body skin and clothing | `Body_Diffuse` |

## Textures

All 2048x2048 PNG, embedded in the file. Lossless copies are in `textures/original/`.

| Texture | Contents (from viewing the atlas) |
|---|---|
| `Face_Diffuse` | Face skin with painted eye whites, lashes, eyeliner, mole, lips; brow strip and a dark hair-shadow patch at the top; flat color swatches along the bottom |
| `Hair_Diffuse` | Dark purple hair strands (braid on the left, scalp and bangs on the right) **plus** accessories: red and gold tassels, gold fan, ornaments, violet flower, and the iris (bottom right) |
| `Body_Diffuse` | Kimono panels (lilac and purple with gold tomoe), burgundy obi, black stockings, skin, sandals, sleeve crests, shoulder armor |

Important for recoloring: the hair texture also contains the irises and accessories, so a whole-image recolor would recolor them too. Recolors must use masks built from the mesh's UV islands.

## Texture vs mesh: what each change needs

| Change | Texture only | Material settings | Mesh / rig work |
|---|---|---|---|
| Silver-lavender hair with violet roots | yes (masked gradient) | shade color, rim | no |
| Violet eyes with cyan highlights | yes (iris region in `Hair_Diffuse`) | optional emission | no |
| Blush, makeup | yes (`Face_Diffuse`) | | no |
| Black / pearl / violet clothing | yes (masked recolor of `Body_Diffuse`) | shade color | no |
| Cyan glowing details | new emission map | emission factor | no |
| Eye movement | | | map eye bones, set look-at range (settings only) |
| Hair and cloth physics | | | spring bone setup (settings only, no mesh edits) |
| Fix blink and wink wiring | | | VRM expression settings only |
| New expressions (smile, brows, wide eyes) | | | new shape keys (moving vertices, no topology change) |
| Headset, hair clips, pendant | maybe a small new texture | new material | new mesh objects weighted to `Head` / `Chest` |
| Removing kimono sleeves, new techwear silhouette | | | new clothing geometry and weights (advanced) |
| Trimming the sleeve flaps (what looked like a sword) | | | deleting geometry from the body mesh (needs your approval) |
