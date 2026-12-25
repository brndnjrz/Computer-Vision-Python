"""Phase 7: spring-bone physics for hair, skirt, sleeves and bows, with body colliders.

Uses the model's existing physics bone chains (bones whose names start with "+"). No bones are
added or removed. Breast bones are deliberately left without physics; eye helper bones and the
forearm twist helper are not physics bones.

Colliders are spheres on the body bones. Any collider that would overlap a spring joint in the
rest pose is shrunk until it clears it, so nothing gets pushed out of place as soon as the
model loads.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender -b models/character_v6.blend \
        --python scripts/customize_physics.py -- models/character_v7.blend
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))

from texture_tools import save_milestone, script_args  # noqa: E402

logger = logging.getLogger("customize_physics")

REST_MARGIN_M = 0.003
MIN_COLLIDER_RADIUS_M = 0.015
VIRTUAL_TAIL_M = 0.07  # VRM 0.x players add a 7 cm tail past each chain's last bone


@dataclass(frozen=True)
class SpringGroup:
    comment: str
    prefixes: tuple[str, ...]
    stiffness: float
    gravity: float
    drag: float
    hit_radius: float
    colliders: tuple[str, ...]  # humanoid bone names


@dataclass(frozen=True)
class Sphere:
    bone: str  # humanoid bone name
    t: float  # position along the bone, 0 = head, 1 = tail
    radius: float
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)  # world-space nudge


GROUPS = (
    SpringGroup("Hair braid", ("+HairB",), 1.8, 0.10, 0.80, 0.025,
                ("head", "neck", "chest", "spine", "hips", "leftUpperLeg", "rightUpperLeg")),
    SpringGroup("Side hair", ("+HairS",), 1.2, 0.10, 0.50, 0.015, ("head", "neck", "chest")),
    SpringGroup("Skirt and hem", ("+Hem", "+Skirt"), 1.6, 0.15, 0.60, 0.020,
                ("hips", "leftUpperLeg", "rightUpperLeg", "leftLowerLeg", "rightLowerLeg")),
    SpringGroup("Sleeves", ("+Sleeve",), 1.8, 0.10, 0.60, 0.020, ("chest", "spine", "hips")),
    SpringGroup("Bows", ("+Bowknot",), 2.0, 0.10, 0.70, 0.015, ("chest", "spine", "hips")),
)

SPHERES = (
    Sphere("head", 0.6, 0.085, (0.0, -0.005, 0.0)),
    Sphere("neck", 0.4, 0.050),
    Sphere("chest", 0.25, 0.100),
    Sphere("chest", 0.65, 0.095),
    Sphere("spine", 0.5, 0.090),
    Sphere("hips", 0.0, 0.110),
    Sphere("leftUpperLeg", 0.15, 0.075),
    Sphere("leftUpperLeg", 0.55, 0.065),
    Sphere("leftUpperLeg", 0.90, 0.055),
    Sphere("rightUpperLeg", 0.15, 0.075),
    Sphere("rightUpperLeg", 0.55, 0.065),
    Sphere("rightUpperLeg", 0.90, 0.055),
    Sphere("leftLowerLeg", 0.10, 0.050),
    Sphere("leftLowerLeg", 0.50, 0.045),
    Sphere("rightLowerLeg", 0.10, 0.050),
    Sphere("rightLowerLeg", 0.50, 0.045),
)


def chain_roots(armature: bpy.types.Object, prefixes: tuple[str, ...]) -> list[str]:
    return sorted(b.name for b in armature.data.bones
                  if b.name.startswith(prefixes) and not (b.parent and b.parent.name.startswith("+")))


def joint_positions(armature: bpy.types.Object, roots: list[str]) -> list[Vector]:
    """World positions the simulation moves: every bone tail in the chains, plus the virtual end tails."""
    points = []
    for name in roots:
        root = armature.data.bones[name]
        for bone in [root, *root.children_recursive]:
            tail = armature.matrix_world @ bone.tail_local
            points.append(tail)
            if not bone.children:
                head = armature.matrix_world @ bone.head_local
                direction = (tail - head).normalized()
                points.append(tail + direction * VIRTUAL_TAIL_M)
    return points


def sphere_centre(armature: bpy.types.Object, bone_name: str, sphere: Sphere) -> Vector:
    bone = armature.data.bones[bone_name]
    head = armature.matrix_world @ bone.head_local
    tail = armature.matrix_world @ bone.tail_local
    return head + (tail - head) * sphere.t + Vector(sphere.offset)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = script_args()
    if len(args) != 1:
        logger.error("Usage: blender -b <in.blend> --python customize_physics.py -- <out.blend>")
        return 2
    target = Path(args[0]).resolve()
    if target.exists():
        logger.error("%s already exists; milestones are never overwritten", target)
        return 1

    armature = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    vrm0 = armature.data.vrm_addon_extension.vrm0
    humanoid = {h.bone: h.node.bone_name for h in vrm0.humanoid.human_bones if h.node.bone_name}
    secondary = vrm0.secondary_animation
    if len(secondary.collider_groups) or any(len(g.bones) for g in secondary.bone_groups):
        logger.error("This model already has spring bones or colliders; refusing to add a second set")
        return 1

    roots = {group.comment: chain_roots(armature, group.prefixes) for group in GROUPS}
    joints = {group.comment: joint_positions(armature, roots[group.comment]) for group in GROUPS}

    # Size every sphere so it clears the rest-pose joints of every group that uses it.
    radii: dict[Sphere, float] = {}
    for sphere in SPHERES:
        centre = sphere_centre(armature, humanoid[sphere.bone], sphere)
        radius = sphere.radius
        for group in GROUPS:
            if sphere.bone not in group.colliders:
                continue
            for point in joints[group.comment]:
                radius = min(radius, (point - centre).length - group.hit_radius - REST_MARGIN_M)
        if radius < sphere.radius:
            logger.info("Collider %s@%.2f shrunk %.3f -> %.3f to clear the rest pose", sphere.bone, sphere.t,
                        sphere.radius, radius)
        radii[sphere] = radius

    collider_group_uuid: dict[str, str] = {}
    for bone in dict.fromkeys(s.bone for s in SPHERES):
        spheres = [s for s in SPHERES if s.bone == bone and radii[s] >= MIN_COLLIDER_RADIUS_M]
        if not spheres:
            logger.warning("No collider on %s: every sphere would overlap a spring joint at rest", bone)
            continue
        bpy.ops.vrm.add_vrm0_secondary_animation_collider_group(armature_object_name=armature.name)
        index = len(secondary.collider_groups) - 1
        group = secondary.collider_groups[index]
        group.node.bone_name = humanoid[bone]
        for sphere in spheres:
            bpy.ops.vrm.add_vrm0_secondary_animation_collider_group_collider(
                armature_object_name=armature.name, collider_group_index=index, bone_name=humanoid[bone])
            empty = group.colliders[-1].bpy_object
            empty.matrix_world = Matrix.Translation(sphere_centre(armature, humanoid[bone], sphere))
            empty.empty_display_size = radii[sphere]
        collider_group_uuid[bone] = group.uuid
        logger.info("Collider group %s: %d spheres, radii %s", humanoid[bone], len(spheres),
                    [round(radii[s], 3) for s in spheres])

    for i, spec in enumerate(GROUPS):
        if i >= len(secondary.bone_groups):
            bpy.ops.vrm.add_vrm0_secondary_animation_group(armature_object_name=armature.name)
        group = secondary.bone_groups[i]
        group.comment = spec.comment
        group.stiffiness = spec.stiffness
        group.gravity_power = spec.gravity
        group.gravity_dir = (0.0, 0.0, -1.0)
        group.drag_force = spec.drag
        group.hit_radius = spec.hit_radius
        for root in roots[spec.comment]:
            group.bones.add().bone_name = root
        for bone in spec.colliders:
            if bone in collider_group_uuid:
                group.collider_groups.add().collider_group_uuid = collider_group_uuid[bone]
        logger.info("Spring group %-13s stiffness %.1f gravity %.2f drag %.2f: %s", spec.comment, spec.stiffness,
                    spec.gravity, spec.drag, roots[spec.comment])

    save_milestone(target)
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
