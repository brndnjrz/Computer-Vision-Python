import type { BonePose, Rotation } from './pose';
import { mirrorBones } from './pose';

/**
 * Finger poses, kept separate from arm movement: a peace sign is a hand shape, a wave is the arm moving.
 * Gestures pick a hand shape and an arm pose and blend them in together.
 *
 * Written for the right hand (fingers curl with positive z, the thumb folds across the palm with
 * negative y); `handPose` mirrors them for the left. Checked against the restyled model with
 * scripts/pose-sheet.ts.
 */
export type HandShape = 'relaxed' | 'open' | 'peace' | 'fist' | 'thumbsUp' | 'point' | 'love' | 'thinking';
export type Side = 'left' | 'right';

type FingerName = 'Index' | 'Middle' | 'Ring' | 'Little';

/** Curl of one finger's three joints (base to tip), plus a little sideways spread at the base. */
function finger(name: FingerName, base: number, middle: number, tip: number, spread = 0): BonePose {
  return {
    [`right${name}Proximal`]: [0, spread, base],
    [`right${name}Intermediate`]: [0, 0, middle],
    [`right${name}Distal`]: [0, 0, tip],
  };
}

/** The thumb's two outer joints (three-vrm names them Proximal and Distal; the Metacarpal is left alone). */
function thumb(base: Rotation, tip: Rotation): BonePose {
  return { rightThumbProximal: base, rightThumbDistal: tip };
}

const CURLED = [1.4, 1.5, 1.0] as const;
const STRAIGHT = [0, 0, 0] as const;
/** Thumb folded across the curled fingers. */
const THUMB_TUCKED = thumb([0, -1.6, 0], [0, -0.4, 0]);
const THUMB_OUT = thumb([0, 0.25, 0], [0, 0, 0]);

const RIGHT_HANDS: Record<HandShape, BonePose> = {
  // Fingers gently curled, the little finger a bit more than the index, like a hand at rest.
  relaxed: {
    ...finger('Index', 0.3, 0.45, 0.3, 0.04),
    ...finger('Middle', 0.42, 0.55, 0.35),
    ...finger('Ring', 0.5, 0.6, 0.38, -0.04),
    ...finger('Little', 0.58, 0.65, 0.4, -0.08),
    ...thumb([0, -0.35, 0], [0, -0.1, 0]),
  },
  open: {
    ...finger('Index', 0.05, 0.05, 0.05, 0.1),
    ...finger('Middle', 0.05, 0.05, 0.05),
    ...finger('Ring', 0.05, 0.05, 0.05, -0.08),
    ...finger('Little', 0.05, 0.05, 0.05, -0.16),
    ...thumb([0, 0.1, 0], [0, 0, 0]),
  },
  peace: {
    ...finger('Index', ...STRAIGHT, 0.14),
    ...finger('Middle', ...STRAIGHT, -0.14),
    ...finger('Ring', ...CURLED),
    ...finger('Little', ...CURLED),
    ...THUMB_TUCKED,
  },
  fist: {
    ...finger('Index', ...CURLED),
    ...finger('Middle', ...CURLED),
    ...finger('Ring', ...CURLED),
    ...finger('Little', ...CURLED),
    ...THUMB_TUCKED,
  },
  thumbsUp: {
    ...finger('Index', ...CURLED),
    ...finger('Middle', ...CURLED),
    ...finger('Ring', ...CURLED),
    ...finger('Little', ...CURLED),
    ...thumb([0, 0.3, 0], [0, 0, 0]),
  },
  point: {
    ...finger('Index', ...STRAIGHT),
    ...finger('Middle', ...CURLED),
    ...finger('Ring', ...CURLED),
    ...finger('Little', ...CURLED),
    ...THUMB_TUCKED,
  },
  // "I love you": thumb, index and little finger out.
  love: {
    ...finger('Index', ...STRAIGHT, 0.08),
    ...finger('Middle', ...CURLED),
    ...finger('Ring', ...CURLED),
    ...finger('Little', ...STRAIGHT, -0.12),
    ...THUMB_OUT,
  },
  // Index finger resting along the chin, the rest loosely curled.
  thinking: {
    ...finger('Index', 0.15, 0.35, 0.25),
    ...finger('Middle', 1.1, 1.2, 0.8),
    ...finger('Ring', 1.2, 1.3, 0.85),
    ...finger('Little', 1.3, 1.35, 0.9),
    ...thumb([0, -0.9, 0], [0, -0.2, 0]),
  },
};

/** Finger rotations for a hand shape on one side. */
export function handPose(shape: HandShape, side: Side = 'right'): BonePose {
  return onSide(RIGHT_HANDS[shape], side);
}

/** A pose written for the right side, done on `side`. */
export function onSide(rightPose: BonePose, side: Side): BonePose {
  return side === 'right' ? rightPose : mirrorBones(rightPose);
}
