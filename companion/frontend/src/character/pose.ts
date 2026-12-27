import type { VRMHumanBoneName } from '@pixiv/three-vrm';

/**
 * Bone rotations in radians as [x, y, z] Euler angles, written in VRM 1.0 conventions:
 * the character faces the camera (+Z), her left hand is on screen-right (+X).
 *
 * Quick guide (VRM 1.0, starting from the T-pose every VRM model is rigged in):
 *   leftUpperArm  z: negative lowers the arm, positive raises it
 *   rightUpperArm z: positive lowers the arm, negative raises it
 *   upperArm      y: moves the arm forward (+ for right arm, - for left arm)
 *   head / neck   x: positive looks down, negative looks up
 *   head / neck   y: positive turns toward screen-right
 *   head          z: positive tilts toward her right shoulder (screen-left)
 *   spine         x: positive leans forward
 *   right fingers z: positive curls toward the palm (left fingers: negative)
 */
export type Rotation = readonly [number, number, number];

export type BonePose = Partial<Record<VRMHumanBoneName, Rotation>>;

/** Expression weights from 0 to 1, using VRM preset names (happy, sad, surprised, aa, oh, blinkLeft...). */
export type ExpressionPose = Record<string, number>;

export interface PoseFrame {
  bones: BonePose;
  expressions: ExpressionPose;
}

export const ZERO: Rotation = [0, 0, 0];

/** Fraction of the way to move toward a target this frame, independent of frame rate. */
export function dampFactor(speed: number, dt: number): number {
  return 1 - Math.exp(-speed * dt);
}

export function addRotations(a: Rotation, b: Rotation): Rotation {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function lerpRotation(a: Rotation, b: Rotation, weight: number): Rotation {
  return [a[0] + (b[0] - a[0]) * weight, a[1] + (b[1] - a[1]) * weight, a[2] + (b[2] - a[2]) * weight];
}

/**
 * Moves the bones in `over` from their `base` rotation toward `over` by `weight` (0 = base, 1 = over).
 * Bones `over` doesn't mention are left as they are, which is how a gesture takes only the arm it uses.
 */
export function blendBones(base: BonePose, over: BonePose, weight: number): BonePose {
  if (weight <= 0) return base;
  const out: BonePose = { ...base };
  for (const [name, rotation] of Object.entries(over) as [VRMHumanBoneName, Rotation][]) {
    out[name] = lerpRotation(base[name] ?? ZERO, rotation, Math.min(1, weight));
  }
  return out;
}

/** Adds `offsets`, scaled by `weight`, on top of `base`. */
export function addBones(base: BonePose, offsets: BonePose, weight = 1): BonePose {
  if (weight === 0) return base;
  const out: BonePose = { ...base };
  for (const [name, [x, y, z]] of Object.entries(offsets) as [VRMHumanBoneName, Rotation][]) {
    out[name] = addRotations(base[name] ?? ZERO, [x * weight, y * weight, z * weight]);
  }
  return out;
}

/**
 * The same pose done with the other side of the body: left and right bones swap, and turns and tilts
 * (y and z) reverse. Poses are written for the right hand and mirrored when she uses her left.
 */
export function mirrorBones(bones: BonePose): BonePose {
  const out: BonePose = {};
  for (const [name, [x, y, z]] of Object.entries(bones) as [VRMHumanBoneName, Rotation][]) {
    const other = name.startsWith('left')
      ? `right${name.slice(4)}`
      : name.startsWith('right')
        ? `left${name.slice(5)}`
        : name;
    out[other as VRMHumanBoneName] = [x, -y, -z];
  }
  return out;
}

/**
 * Like blendBones, but along a curve instead of a straight line: halfway, the bones are pushed by half
 * of `bulge` (a quadratic Bezier through the midpoint plus `bulge`). Used so a raised arm bends its
 * elbow forward on the way up instead of swinging out to the side.
 */
export function curveBones(base: BonePose, over: BonePose, bulge: BonePose, weight: number): BonePose {
  if (weight <= 0) return base;
  const w = Math.min(1, weight);
  const out: BonePose = { ...base };
  for (const [name, c] of Object.entries(over) as [VRMHumanBoneName, Rotation][]) {
    const a = base[name] ?? ZERO;
    const push = bulge[name] ?? ZERO;
    const at = (i: number) => {
      const mid = (a[i] + c[i]) / 2 + push[i];
      return (1 - w) * (1 - w) * a[i] + 2 * w * (1 - w) * mid + w * w * c[i];
    };
    out[name] = [at(0), at(1), at(2)];
  }
  return out;
}
