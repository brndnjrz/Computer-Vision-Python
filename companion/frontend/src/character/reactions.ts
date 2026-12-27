import type { GestureName } from '../vision/types';
import type { Attention } from './Animator';
import { handPose } from './hands';
import { smoothstep } from './liveliness';
import { addRotations, type BonePose, type ExpressionPose, type Rotation } from './pose';

/**
 * How she answers each of your gestures: a short sequence of arm movement, hand shape, face, head and
 * gaze rather than one frozen pose.
 *
 * Every reaction plays in four phases:
 *   notice  her face and head respond first (she has seen it)
 *   raise   the arm comes up with a soft elbow (300-500 ms)
 *   hold    the gesture itself: a wave, a nod, a wink (700-1200 ms; a high five waits for you)
 *   settle  the hand relaxes and she returns to her resting pose (400-600 ms)
 *
 * A reaction only takes over the bones it lists (usually one arm and its fingers); the rest of her
 * keeps breathing and idling underneath. Arms are written for her right hand; when she answers with
 * her left, the pose is mirrored (pose.ts mirrorBones).
 *
 * Expressions mix an emotion (happy, sad, surprised...) with a mouth shape (aa, ih, ou, ee, oh).
 * Capitalized names (Confident, Curious, Embarrassed...) are custom expressions from the restyled
 * model; if a model lacks one, expressions.ts substitutes standard ones it can do. All the arm numbers
 * were checked on the restyled model with scripts/pose-sheet.ts; see pose.ts for the axis directions.
 */
export interface Timing {
  notice: number;
  raise: number;
  hold: number;
  settle: number;
}

export interface Moment {
  /** Seconds since the reaction started. */
  t: number;
  /** Seconds into the hold phase (negative before it starts). */
  holdT: number;
  /** How far the arm is raised into the gesture, 0 to 1. */
  arm: number;
  /** How strongly the face and head show the reaction, 0 to 1. */
  face: number;
}

export interface Reaction {
  timing: Timing;
  /** A high five: keeps holding while your hand stays up, for at most this many extra seconds. */
  holdWhileHeld?: number;
  /** Arm and finger rotations at full strength (right hand). Replace idle for these bones, blended by `arm`. */
  arms?: (m: Moment) => BonePose;
  /** How the arm's path curves on the way up and down (see pose.ts curveBones). */
  path?: BonePose;
  /** Head, neck and torso offsets added on top of idle, scaled by `face`. */
  body?: (m: Moment) => BonePose;
  /** Expressions at full strength, scaled by `face`. */
  face: (m: Moment) => ExpressionPose;
  /** A quick one-eyed wink this many seconds after the start. */
  winkAt?: number;
  /** Where she looks, or null to look as usual. */
  gaze?: (m: Moment) => Attention | null;
}

const HALF_PI = Math.PI / 2;

// A wink: the eye closes fast, stays shut for a moment and opens a little slower. Never held.
const WINK_CLOSE_S = 0.08;
const WINK_HOLD_S = 0.14;
const WINK_OPEN_S = 0.16;
export const WINK_TOTAL_S = WINK_CLOSE_S + WINK_HOLD_S + WINK_OPEN_S;

/** How closed the winking eye is, `s` seconds after the wink starts. */
export function winkCurve(s: number): number {
  if (s < 0 || s >= WINK_TOTAL_S) return 0;
  if (s < WINK_CLOSE_S) return smoothstep(s / WINK_CLOSE_S);
  if (s < WINK_CLOSE_S + WINK_HOLD_S) return 1;
  return 1 - smoothstep((s - WINK_CLOSE_S - WINK_HOLD_S) / WINK_OPEN_S);
}

/** Total length of a reaction, including any extra time spent holding. */
export function reactionLength(timing: Timing, extraHold = 0): number {
  return timing.notice + timing.raise + timing.hold + extraHold + timing.settle;
}

/** Where in its phases a reaction is, `t` seconds in. */
export function reactionMoment(timing: Timing, t: number, extraHold = 0): Moment {
  const holdStart = timing.notice + timing.raise;
  const settleStart = holdStart + timing.hold + extraHold;
  const fall = 1 - smoothstep((t - settleStart) / timing.settle);
  // The face leads: it starts at once and is fully there halfway through the raise.
  const face = smoothstep(t / (timing.notice + timing.raise * 0.5)) * fall;
  const arm = smoothstep((t - timing.notice) / timing.raise) * fall;
  return { t, holdT: t - holdStart, arm, face };
}

const ramp = (x: number): number => smoothstep(x);

// --- Arm poses (right arm). -----------------------------------------------------------------------

/** A raised hand comes up in front of her with the elbow bending forward, not out to the side. */
const ELBOW_FORWARD: BonePose = {
  rightUpperArm: [0, 0.4, 0],
  rightLowerArm: [0, 2.4, 0],
};

/** Hand raised beside her face, palm forward: peace sign, "I love you", pointing up. */
const BY_FACE: BonePose = {
  rightUpperArm: [0, 0.5, 1.15],
  rightLowerArm: [0, 0, -2.5],
  rightHand: [-HALF_PI, 0, 0],
};

/** Raised higher and further out for waving. */
const WAVE_LOWER_ARM: Rotation = [0, 0, -2.0];
const WAVING: BonePose = {
  rightUpperArm: [0, 0.35, 0.75],
  rightLowerArm: WAVE_LOWER_ARM,
  rightHand: [-HALF_PI, 0, 0],
};

/** Palm toward you at head height, in front of her shoulder, ready for a high five. */
const HIGH_FIVE: BonePose = {
  rightUpperArm: [0, 1.15, 0.75],
  rightLowerArm: [0, 0, -1.5],
  rightHand: [-HALF_PI, 0, 0.2],
};

/** Forearm forward at waist height, fist sideways so the thumb points up. */
const THUMBS_UP: BonePose = {
  rightUpperArm: [0, 0.45, 1.3],
  rightLowerArm: [0, 1.9, 0],
  rightHand: [0, 0, 0],
};

/** Both fists drawn up in front of her chest. */
const FISTS_TO_CHEST: BonePose = {
  rightUpperArm: [0, 0.35, 1.3],
  rightLowerArm: [0.4, 2.1, 0],
  leftUpperArm: [0, -0.35, -1.3],
  leftLowerArm: [0.4, -2.1, 0],
  ...handPose('fist', 'right'),
  ...handPose('fist', 'left'),
};

/** A single nod: down and back up over `length` seconds, starting at `start` seconds into the hold. */
function nodAt(holdT: number, start: number, length: number, size: number): number {
  const u = (holdT - start) / length;
  return u > 0 && u < 1 ? Math.sin(u * Math.PI) * size : 0;
}

export const REACTIONS: Record<GestureName, Reaction> = {
  wave: {
    timing: { notice: 0.12, raise: 0.4, hold: 1.6, settle: 0.5 },
    path: ELBOW_FORWARD,
    arms: ({ holdT }) => {
      // Side to side about 2.2 times a second, easing in after the arm is up and out before it drops.
      const swing = Math.sin(Math.max(0, holdT) * Math.PI * 2 * 2.2) * ramp(holdT / 0.25) * (1 - ramp((holdT - 1.35) / 0.25));
      return {
        ...WAVING,
        rightLowerArm: addRotations(WAVE_LOWER_ARM, [0, 0, swing * 0.45]),
        rightHand: [-HALF_PI, 0, swing * -0.12],
        ...handPose('open'),
      };
    },
    body: () => ({ head: [0, 0, 0.08], neck: [0, 0, 0.03] }),
    face: () => ({ happy: 0.9, aa: 0.25 }),
  },

  thumbs_up: {
    timing: { notice: 0.1, raise: 0.35, hold: 1.0, settle: 0.5 },
    arms: () => ({ ...THUMBS_UP, ...handPose('thumbsUp') }),
    // One nod, just as the thumb arrives.
    body: ({ holdT }) => ({ head: [0.04 + nodAt(holdT, 0, 0.45, 0.12), 0, 0.04], neck: [0.02, 0, 0] }),
    face: () => ({ happy: 0.6, Confident: 0.8, aa: 0.15 }),
  },

  thumbs_down: {
    // No hand sign back at you: brows down, a slight slump, a disappointed little "oh".
    timing: { notice: 0.1, raise: 0.4, hold: 1.3, settle: 0.6 },
    body: () => ({
      head: [0.15, 0, -0.06],
      neck: [0.04, 0, 0],
      spine: [0.04, 0, 0],
      chest: [0.03, 0, 0],
      leftShoulder: [0, 0, -0.04],
      rightShoulder: [0, 0, 0.04],
    }),
    face: () => ({ sad: 0.5, Concerned: 0.6, ou: 0.2 }),
  },

  peace: {
    timing: { notice: 0.12, raise: 0.4, hold: 1.1, settle: 0.5 },
    path: ELBOW_FORWARD,
    arms: () => ({ ...BY_FACE, ...handPose('peace') }),
    body: () => ({ head: [0, 0, 0.14], neck: [0, 0, 0.04] }),
    face: () => ({ happy: 0.75, ih: 0.2 }),
    winkAt: 0.12 + 0.4,
  },

  fist: {
    // A quick startled-cute reaction: eyes go wide for a moment, fists come up to her chest.
    timing: { notice: 0.06, raise: 0.3, hold: 0.7, settle: 0.5 },
    arms: () => FISTS_TO_CHEST,
    body: () => ({ spine: [-0.04, 0, 0], head: [-0.03, 0, 0] }),
    face: ({ t }) => {
      const startle = 1 - ramp((t - 0.35) / 0.4);
      return { surprised: 0.7 * startle, happy: 0.5 * (1 - startle), oh: 0.2 * startle };
    },
  },

  point_up: {
    // She looks up, raises a finger ("oh!"), then looks back at you.
    timing: { notice: 0.1, raise: 0.4, hold: 1.3, settle: 0.5 },
    path: ELBOW_FORWARD,
    arms: () => ({ ...BY_FACE, ...handPose('point') }),
    body: ({ holdT }) => ({ head: [-0.1 * (1 - ramp((holdT - 0.6) / 0.4)), 0, 0.05] }),
    face: () => ({ Curious: 0.9, oh: 0.2 }),
    gaze: ({ holdT }) => (holdT < 0.7 ? { x: 0.15, y: 0.85 } : null),
  },

  love: {
    // The same sign back, a warm smile, held a little longer.
    timing: { notice: 0.12, raise: 0.45, hold: 1.6, settle: 0.6 },
    path: ELBOW_FORWARD,
    arms: () => ({ ...BY_FACE, rightUpperArm: [0, 0.65, 1.15], ...handPose('love') }),
    body: ({ holdT }) => ({ head: [0, 0, 0.1 + Math.sin(Math.max(0, holdT) * 3) * 0.04], spine: [0, 0, 0.02] }),
    face: () => ({ happy: 0.8, Embarrassed: 0.45, ih: 0.15 }),
  },

  open_palm: {
    // A high five: her palm comes up toward you and waits there while yours is up (up to 4 s more).
    timing: { notice: 0.1, raise: 0.4, hold: 0.8, settle: 0.5 },
    holdWhileHeld: 4,
    path: ELBOW_FORWARD,
    arms: () => ({ ...HIGH_FIVE, ...handPose('open') }),
    body: () => ({ head: [0, 0, 0.05], spine: [0.02, 0, 0] }),
    face: () => ({ happy: 0.6, Listening: 0.5, aa: 0.2 }),
  },
};

/** Every expression any reaction asks for, so we can report which ones the model lacks. */
export function reactionExpressionNames(): string[] {
  const names = new Set<string>();
  for (const reaction of Object.values(REACTIONS)) {
    for (const t of [0.2, 0.6, 1.0, 1.5]) {
      for (const name of Object.keys(reaction.face(reactionMoment(reaction.timing, t)))) names.add(name);
    }
  }
  names.add('Playful'); // the wink
  return [...names];
}
