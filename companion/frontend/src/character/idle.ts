import { handPose } from './hands';
import { drift } from './liveliness';
import { addRotations, blendBones, type BonePose, curveBones, type PoseFrame } from './pose';

/**
 * Her resting body: a relaxed, slightly asymmetric stance she returns to after every gesture, with
 * breathing, weight shifts and slow drift layered on top. All numbers were checked against the
 * restyled model (scripts/pose-sheet.ts) so the hands don't pass through her outfit.
 */

/**
 * Default stance: upper arms close to the body with soft elbows. Her right arm hangs loosely; her
 * left hand rests in front of her waist, beside the obi bow. Fingers gently curled on both hands.
 */
export const RELAXED_ARMS: BonePose = {
  rightUpperArm: [0, 0.12, 1.34],
  rightLowerArm: [0, 0.35, 0.05],
  rightHand: [0, 0, -0.12],
  leftUpperArm: [0, 0.08, -1.32],
  leftLowerArm: [0.6, -1.75, 0],
  leftHand: [-0.3, 0, 0.15],
  ...handPose('relaxed', 'right'),
  ...handPose('relaxed', 'left'),
};

/** Confident: right hand on her hip, elbow out. */
export const CONFIDENT_ARM: BonePose = {
  rightUpperArm: [0, -0.25, 1.0],
  rightLowerArm: [0, 0, 1.2],
  rightHand: [0, 0, 0.3],
  ...handPose('fist', 'right'),
};

/** Thinking: right hand up to her chin, index finger along it. */
export const THINKING_ARM: BonePose = {
  rightUpperArm: [0, 1.1, 1.25],
  rightLowerArm: [0.9, 0, -2.6],
  rightHand: [-1.0, 0, 0],
  ...handPose('thinking', 'right'),
};

/** On the way to her chin the elbow bends forward first, instead of the arm swinging out (see curveBones). */
const THINKING_PATH: BonePose = {
  rightUpperArm: [0, 0.3, 0],
  rightLowerArm: [0, 2.4, 0],
};

/** About 5 s per breath (radians per second). */
export const BREATH_RATE = 1.25;

export interface IdleState {
  /** Weight shift, -1 to 1: which leg she stands on, and how much. */
  weight?: number;
  /** How far into the hand-on-hip stance, 0 to 1. */
  confident?: number;
  /** How far into the hand-to-chin stance, 0 to 1. */
  thinking?: number;
}

/**
 * Resting pose at time `t`. Breathing lifts the chest and shoulders; the breathing rate wanders a
 * little and every bone drifts on its own, so the motion never visibly loops.
 */
export function idlePose(t: number, state: IdleState = {}): PoseFrame {
  const weight = state.weight ?? 0;
  const phase = t * BREATH_RATE + drift(t * 0.07, 1) * 1.0;
  const breath = Math.sin(phase);
  const inhale = (breath + 1) / 2;
  // Standing on one leg: the pelvis tilts and turns a little, the legs stay planted (they turn back by
  // the same amount), and the spine leans the other way to keep the head over the feet.
  const hipTilt = 0.04 * weight;

  let arms: BonePose = {
    ...RELAXED_ARMS,
    rightUpperArm: addRotations(RELAXED_ARMS.rightUpperArm!, [0, drift(t * 0.12, 12) * 0.025, drift(t * 0.09, 13) * 0.02]),
    leftUpperArm: addRotations(RELAXED_ARMS.leftUpperArm!, [0, drift(t * 0.11, 10) * 0.02, drift(t * 0.08, 11) * 0.015]),
    rightLowerArm: addRotations(RELAXED_ARMS.rightLowerArm!, [0, drift(t * 0.1, 15) * 0.04, 0]),
  };
  arms = blendBones(arms, CONFIDENT_ARM, state.confident ?? 0);
  arms = curveBones(arms, THINKING_ARM, THINKING_PATH, state.thinking ?? 0);

  return {
    bones: {
      hips: [0, 0.03 * weight, hipTilt],
      leftUpperLeg: [0, 0, -hipTilt],
      rightUpperLeg: [0, 0, -hipTilt],
      spine: [
        breath * 0.012 + drift(t * 0.13, 2) * 0.008,
        drift(t * 0.09, 3) * 0.02 - 0.02 * weight,
        drift(t * 0.06, 4) * 0.015 - hipTilt * 1.4,
      ],
      chest: [Math.sin(phase + 0.5) * 0.018, 0, hipTilt * 0.3],
      leftShoulder: [0, 0, inhale * 0.025],
      rightShoulder: [0, 0, -inhale * 0.025],
      neck: [drift(t * 0.21, 5) * 0.012, drift(t * 0.17, 6) * 0.02, 0],
      head: [drift(t * 0.27, 7) * 0.015, drift(t * 0.19, 8) * 0.02, drift(t * 0.15, 9) * 0.025 + hipTilt * 0.3],
      ...arms,
    },
    expressions: {},
  };
}
