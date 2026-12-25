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
