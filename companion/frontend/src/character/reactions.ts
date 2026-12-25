import type { GestureName } from '../vision/types';
import { addRotations, type BonePose, type PoseFrame, type Rotation } from './pose';

/**
 * How the character reacts to each gesture.
 *
 * Expressions mix an emotion (happy, sad, surprised...) with a mouth shape (aa, ih, ou, ee, oh).
 * The mouth shapes matter: many models have few working emotions, but almost all have mouth shapes.
 * Capitalized names (Confident, Playful, Embarrassed...) are custom expressions from the restyled
 * model. If a model lacks one, expressions.ts substitutes standard ones it can do.
 *
 * Every pose here is hand-tuned and meant to be tweaked. Models differ slightly, so if an arm
 * clips through the body or a palm faces the wrong way, adjust the numbers in this file.
 * See pose.ts for which direction each axis rotates.
 */
export interface Reaction {
  /** Seconds the reaction lasts before she returns to idle. */
  duration: number;
  /** Pose at `t` seconds into the reaction. Bones not listed fall back to the idle pose. */
  pose: (t: number) => PoseFrame;
}

const HALF_PI = Math.PI / 2;

// Right hand raised beside her face, forearm up, palm toward the camera.
const RAISED_LOWER_ARM: Rotation = [0, 0, -2.2];
const RAISED_RIGHT_HAND: BonePose = {
  rightUpperArm: [0, 0.2, 0.9],
  rightLowerArm: RAISED_LOWER_ARM,
  rightHand: [-HALF_PI, 0, 0],
};

const CURLED = 1.3;
const PEACE_FINGERS: BonePose = {
  rightRingProximal: [0, 0, CURLED],
  rightRingIntermediate: [0, 0, CURLED],
  rightRingDistal: [0, 0, CURLED * 0.7],
  rightLittleProximal: [0, 0, CURLED],
  rightLittleIntermediate: [0, 0, CURLED],
  rightLittleDistal: [0, 0, CURLED * 0.7],
  rightThumbProximal: [0, -0.6, 0.4],
  rightThumbDistal: [0, -0.6, 0],
  rightIndexProximal: [0, 0.12, 0],
  rightMiddleProximal: [0, -0.12, 0],
};

const wave = (t: number): number => Math.sin(t * 11);

export const REACTIONS: Record<GestureName, Reaction> = {
  wave: {
    duration: 2.6,
    pose: (t) => ({
      bones: {
        ...RAISED_RIGHT_HAND,
        rightLowerArm: addRotations(RAISED_LOWER_ARM, [0, 0, wave(t) * 0.35]),
        head: [0, 0, 0.1],
      },
      expressions: { happy: 0.9, aa: 0.3 },
    }),
  },

  thumbs_up: {
    duration: 1.8,
    pose: (t) => ({
      bones: {
        head: [0.12 + Math.sin(t * 9) * 0.12, 0, 0],
        neck: [0.05, 0, 0],
      },
      expressions: { Confident: 1, happy: 0.3, aa: 0.25 },
    }),
  },

  thumbs_down: {
    duration: 2.2,
    pose: () => ({
      bones: {
        head: [0.22, 0, -0.08],
        spine: [0.06, 0, 0],
        leftUpperArm: [0, 0, -1.3],
        rightUpperArm: [0, 0, 1.3],
      },
      expressions: { sad: 0.7, Concerned: 0.5, ou: 0.3 },
    }),
  },

  peace: {
    duration: 2.4,
    pose: () => ({
      bones: { ...RAISED_RIGHT_HAND, ...PEACE_FINGERS, head: [0, 0, 0.15] },
      expressions: { Playful: 1, ih: 0.3 },
    }),
  },

  fist: {
    duration: 1.4,
    pose: () => ({
      bones: {
        spine: [-0.08, 0, 0],
        head: [-0.05, 0, 0],
        leftUpperArm: [0, -0.2, -1.0],
        rightUpperArm: [0, 0.2, 1.0],
      },
      expressions: { Excited: 1, oh: 0.2 },
    }),
  },

  point_up: {
    duration: 2.0,
    pose: () => ({
      bones: {
        neck: [-0.12, 0, 0],
        head: [-0.28, 0, 0],
      },
      expressions: { Curious: 1, oh: 0.25 },
    }),
  },

  love: {
    duration: 2.6,
    pose: (t) => ({
      bones: {
        spine: [0, 0, Math.sin(t * 4) * 0.06],
        head: [0, 0, Math.sin(t * 4) * 0.12],
      },
      expressions: { Embarrassed: 1, happy: 0.4, ih: 0.2 },
    }),
  },

  open_palm: {
    duration: 2.0,
    pose: () => ({
      bones: {
        rightUpperArm: [0, 0.6, 0.2],
        rightLowerArm: [0, 0, -1.2],
        rightHand: [-HALF_PI, 0, 0],
      },
      expressions: { Listening: 1, happy: 0.4, aa: 0.3 },
    }),
  },
};
