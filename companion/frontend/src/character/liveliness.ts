import type { Attention } from './Animator';
import type { BonePose, ExpressionPose, PoseFrame } from './pose';

/**
 * The small, irregular things that make her read as alive rather than animated: natural blinks,
 * eye darts (saccades), glances away, drifting idle motion and the occasional idle action.
 *
 * Everything random takes a `Random` function so tests can make it predictable.
 */
export type Random = () => number;

/**
 * A smooth wobble in [-1, 1] that never visibly repeats: three sines at unrelated frequencies.
 * Scale `t` to change how fast it drifts; use a different `seed` per bone so they move independently.
 */
export function drift(t: number, seed = 0): number {
  return (
    Math.sin(t + seed * 12.9898) * 0.5 +
    Math.sin(t * 2.31 + seed * 78.233) * 0.3 +
    Math.sin(t * 4.17 + seed * 37.719) * 0.2
  );
}

/** 0 to 1 with zero slope at both ends. */
export function smoothstep(x: number): number {
  const c = Math.max(0, Math.min(1, x));
  return c * c * (3 - 2 * c);
}

/** Fades a pose in over `rise` seconds and out over the last `fall` seconds of `duration`. */
export function envelope(t: number, duration: number, rise = 0.5, fall = 0.7): number {
  return smoothstep(t / rise) * smoothstep((duration - t) / fall);
}

// ---------------------------------------------------------------------------------------------
// Blinking

// A real blink closes fast, holds for an instant and reopens more slowly.
export const BLINK_CLOSE_S = 0.06;
export const BLINK_HOLD_S = 0.03;
export const BLINK_OPEN_S = 0.14;
export const BLINK_TOTAL_S = BLINK_CLOSE_S + BLINK_HOLD_S + BLINK_OPEN_S;

const BLINK_MIN_GAP_S = 1.2;
const BLINK_MEAN_EXTRA_S = 2.8; // average gap is about 4 s, like people at rest
const BLINK_MAX_GAP_S = 9;
const ATTENTIVE_GAP_FACTOR = 1.6; // people blink less while watching something closely
const DOUBLE_BLINK_CHANCE = 0.12;
const DOUBLE_BLINK_GAP_S = 0.07;
const REQUEST_MIN_SINCE_S = 0.8; // a gaze shift or reaction can trigger a blink, but not right after one
const REQUEST_CHANCE = 0.6;

/** Eyelid closure (0 open, 1 closed) `s` seconds after a blink starts. */
export function blinkCurve(s: number): number {
  if (s < 0 || s >= BLINK_TOTAL_S) return 0;
  if (s < BLINK_CLOSE_S) {
    const u = s / BLINK_CLOSE_S;
    return u * u; // speeds up as the lid comes down
  }
  if (s < BLINK_CLOSE_S + BLINK_HOLD_S) return 1;
  const u = (s - BLINK_CLOSE_S - BLINK_HOLD_S) / BLINK_OPEN_S;
  return (1 - u) * (1 - u); // lifts quickly at first, then settles
}

/** Decides when she blinks. Irregular gaps, occasional double blinks, blinks on big eye movements. */
export class Blinker {
  private startedAt = -Infinity;
  private nextAt: number;
  private secondOfDouble = false;
  private attentive = false;

  constructor(private readonly random: Random = Math.random) {
    this.nextAt = 0.5 + random() * 2;
  }

  setAttentive(attentive: boolean): void {
    this.attentive = attentive;
  }

  /** Ask for a blink soon, for example at a big gaze shift. Ignored right after a blink. */
  request(now: number): void {
    if (now - this.startedAt < REQUEST_MIN_SINCE_S || this.random() >= REQUEST_CHANCE) return;
    this.nextAt = Math.min(this.nextAt, now);
  }

  /** Eyelid closure for this moment. Call once per frame with increasing `now`. */
  update(now: number): number {
    if (now >= this.nextAt && now - this.startedAt >= BLINK_TOTAL_S) {
      this.start(now);
    }
    return blinkCurve(now - this.startedAt);
  }

  private start(now: number): void {
    this.startedAt = now;
    const double = !this.secondOfDouble && this.random() < DOUBLE_BLINK_CHANCE;
    this.secondOfDouble = double;
    this.nextAt = now + BLINK_TOTAL_S + (double ? DOUBLE_BLINK_GAP_S : this.gap());
  }

  private gap(): number {
    // Exponential spread: mostly short gaps, now and then a long one.
    const extra = -Math.log(1 - this.random() * 0.999) * BLINK_MEAN_EXTRA_S;
    const gap = Math.min(BLINK_MAX_GAP_S, BLINK_MIN_GAP_S + extra);
    return this.attentive ? gap * ATTENTIVE_GAP_FACTOR : gap;
  }
}

// ---------------------------------------------------------------------------------------------
// Gaze

const EYE_SPEED = 35; // a saccade lands in about 60 ms
const PURSUIT_SPEED = 7; // eyes track a slowly moving hand smoothly
const HEAD_SPEED = 3.5; // the head follows more slowly than the eyes
const SACCADE_JUMP = 0.15; // a target this far from where she looks makes the eyes jump instead of glide
const MICRO_MIN_S = 0.4;
const MICRO_MAX_S = 1.3;
const MICRO_SIZE_IDLE = 0.04;
const MICRO_SIZE_TRACKING = 0.02;
const GLANCE_MIN_GAP_S = 5;
const GLANCE_EXTRA_GAP_S = 7;
const GLANCE_HEAD_SHARE = 0.35; // a glance turns the head only a little
const HOLD_HEAD_SHARE = 0.45; // a held look-away (thinking) turns the head a bit more

export interface GazeOutput {
  /** Where the eyes point. */
  eyes: Attention;
  /** Where the head and neck turn. Lags behind the eyes. */
  head: Attention;
}

/**
 * Eye and head direction. With a hand in view she watches it, with tiny fixation jitter.
 * With nothing to watch she mostly looks at you, now and then glancing away and back.
 */
export class Gaze {
  private fixation: Attention = { x: 0, y: 0 };
  private eyes: Attention = { x: 0, y: 0 };
  private head: Attention = { x: 0, y: 0 };
  private micro: Attention = { x: 0, y: 0 };
  private nextMicroAt = 0;
  private glance: (Attention & { until: number }) | null = null;
  private nextGlanceAt: number;
  private hold: Attention | null = null;

  constructor(private readonly random: Random = Math.random) {
    this.nextGlanceAt = 4 + random() * GLANCE_EXTRA_GAP_S;
  }

  /** Keep looking at this spot (for example up and aside while thinking) until cleared with null. */
  setHold(target: Attention | null): void {
    this.hold = target;
  }

  /**
   * @param goal where the hand is, or straight ahead when `tracking` is false
   * @param onSaccade called with the jump size whenever the eyes jump
   */
  update(now: number, dt: number, goal: Attention, tracking: boolean, onSaccade?: (size: number) => void): GazeOutput {
    if (tracking || this.hold) {
      this.glance = null;
      this.nextGlanceAt = Math.max(this.nextGlanceAt, now + 3);
    } else if (this.glance && now >= this.glance.until) {
      this.glance = null;
    } else if (!this.glance && now >= this.nextGlanceAt) {
      this.glance = this.pickGlance(now);
      this.nextGlanceAt = this.glance.until + GLANCE_MIN_GAP_S + this.random() * GLANCE_EXTRA_GAP_S;
    }

    let microFired = false;
    if (now >= this.nextMicroAt) {
      const size = tracking ? MICRO_SIZE_TRACKING : MICRO_SIZE_IDLE;
      this.micro = { x: (this.random() * 2 - 1) * size, y: (this.random() * 2 - 1) * size };
      this.nextMicroAt = now + MICRO_MIN_S + this.random() * (MICRO_MAX_S - MICRO_MIN_S);
      microFired = true;
    }

    const target = this.hold ?? this.glance ?? goal;
    const desired = { x: target.x + this.micro.x, y: target.y + this.micro.y };
    const jump = Math.hypot(desired.x - this.fixation.x, desired.y - this.fixation.y);
    if (jump > SACCADE_JUMP || microFired) {
      this.fixation = desired;
      if (jump > SACCADE_JUMP) onSaccade?.(jump);
    } else {
      this.fixation = chase(this.fixation, desired, PURSUIT_SPEED, dt);
    }

    this.eyes = chase(this.eyes, this.fixation, EYE_SPEED, dt);
    const headGoal = this.hold
      ? scale(this.hold, HOLD_HEAD_SHARE)
      : this.glance
        ? scale(this.glance, GLANCE_HEAD_SHARE)
        : goal;
    this.head = chase(this.head, headGoal, HEAD_SPEED, dt);
    return { eyes: { ...this.eyes }, head: { ...this.head } };
  }

  private pickGlance(now: number): Attention & { until: number } {
    // Mostly sideways, a little up or down, like someone briefly thinking or looking around.
    const side = this.random() < 0.5 ? -1 : 1;
    const x = side * (0.35 + this.random() * 0.35);
    const y = (this.random() * 2 - 1) * 0.35;
    return { x, y, until: now + 0.5 + this.random() * 0.9 };
  }
}

function chase(from: Attention, to: Attention, speed: number, dt: number): Attention {
  const k = 1 - Math.exp(-speed * dt);
  return { x: from.x + (to.x - from.x) * k, y: from.y + (to.y - from.y) * k };
}

function scale(a: Attention, s: number): Attention {
  return { x: a.x * s, y: a.y * s };
}

// ---------------------------------------------------------------------------------------------
// Idle actions: small things she does on her own when nothing is happening

/** One moment of an idle action: offsets added to the idle pose, and expressions shown meanwhile. */
export interface IdleActionFrame extends PoseFrame {
  /** How far into the hand-on-hip stance, 0 to 1. */
  confident?: number;
}

export interface IdleAction {
  duration: number;
  pose: (t: number) => IdleActionFrame;
}

const RIGHT_FINGERS = ['Index', 'Middle', 'Ring', 'Little'] as const;

export const IDLE_ACTIONS = {
  tiltLeft: {
    duration: 2.6,
    pose: (t) => {
      const e = envelope(t, 2.6);
      return { bones: { head: [0.03 * e, -0.05 * e, 0.13 * e] }, expressions: { Curious: 0.3 * e } };
    },
  },
  tiltRight: {
    duration: 2.6,
    pose: (t) => {
      const e = envelope(t, 2.6);
      return { bones: { head: [0.03 * e, 0.05 * e, -0.13 * e] }, expressions: { Amused: 0.3 * e } };
    },
  },
  sigh: {
    // A slow deep breath: chest rises, then settles with softened eyes.
    duration: 3.0,
    pose: (t) => {
      const inhale = Math.sin(Math.min(1, t / 1.4) * Math.PI) * envelope(t, 3.0, 0.3, 0.6);
      return {
        bones: { chest: [-0.05 * inhale, 0, 0], spine: [-0.02 * inhale, 0, 0], head: [-0.04 * inhale, 0, 0] },
        expressions: { relaxed: 0.35 * envelope(t, 3.0, 1.2, 0.8) },
      };
    },
  },
  shift: {
    // Shift weight to one side and back, as if getting comfortable.
    duration: 3.4,
    pose: (t) => {
      const e = envelope(t, 3.4, 0.9, 1.0);
      return { bones: { spine: [0, 0.03 * e, 0.05 * e], head: [0, -0.02 * e, -0.04 * e] }, expressions: {} };
    },
  },
  fingers: {
    // The hanging hand closes a little and relaxes again, one finger after another.
    duration: 1.8,
    pose: (t) => {
      const bones: BonePose = {};
      RIGHT_FINGERS.forEach((name, i) => {
        const curl = Math.sin(Math.min(1, Math.max(0, (t - i * 0.08) / 1.4)) * Math.PI) * 0.35;
        bones[`right${name}Proximal`] = [0, 0, curl];
        bones[`right${name}Intermediate`] = [0, 0, curl * 0.8];
      });
      return { bones, expressions: {} };
    },
  },
  wrist: {
    // A small wrist adjustment on each hand, the way people shift a hand that has been still too long.
    duration: 2.2,
    pose: (t) => {
      const e = envelope(t, 2.2, 0.6, 0.8);
      return { bones: { rightHand: [0.25 * e, 0, -0.1 * e], leftHand: [0.12 * e, 0.1 * e, 0] }, expressions: {} };
    },
  },
  confident: {
    // A while with her hand on her hip, then back to relaxed.
    duration: 9,
    pose: (t) => {
      const e = envelope(t, 9, 1.0, 1.1);
      return { bones: { head: [-0.02 * e, 0, -0.04 * e] }, expressions: { Confident: 0.3 * e }, confident: e };
    },
  },
} satisfies Record<string, IdleAction>;

export type IdleActionName = keyof typeof IDLE_ACTIONS;

const IDLE_ACTION_FIRST_S = 6;
const IDLE_ACTION_MIN_GAP_S = 8;
const IDLE_ACTION_EXTRA_GAP_S = 10;

/** Picks an idle action now and then, only while she is not reacting or watching your hand. */
export class IdleScheduler {
  private active: { name: IdleActionName; startedAt: number } | null = null;
  private nextAt: number;
  private last: IdleActionName | null = null;

  constructor(private readonly random: Random = Math.random) {
    this.nextAt = IDLE_ACTION_FIRST_S + random() * 6;
  }

  /** The action playing now (and seconds into it), or null. */
  update(now: number, busy: boolean): { name: IdleActionName; t: number } | null {
    if (this.active) {
      const t = now - this.active.startedAt;
      if (t < IDLE_ACTIONS[this.active.name].duration) return { name: this.active.name, t };
      this.active = null;
    }
    if (busy) {
      this.nextAt = Math.max(this.nextAt, now + 2);
      return null;
    }
    if (now < this.nextAt) return null;

    const names = (Object.keys(IDLE_ACTIONS) as IdleActionName[]).filter((n) => n !== this.last);
    const name = names[Math.floor(this.random() * names.length) % names.length];
    this.active = { name, startedAt: now };
    this.last = name;
    this.nextAt = now + IDLE_ACTIONS[name].duration + IDLE_ACTION_MIN_GAP_S + this.random() * IDLE_ACTION_EXTRA_GAP_S;
    return { name, t: 0 };
  }

  /** Stop the current action, for example when a reaction starts. */
  cancel(): void {
    this.active = null;
  }
}

// ---------------------------------------------------------------------------------------------
// Weight shifts

const SHIFT_MIN_GAP_S = 8;
const SHIFT_EXTRA_GAP_S = 7; // a new shift every 8-15 s
const SHIFT_S = 1.8; // how long moving her weight takes

/**
 * Which leg she stands on: -1 to 1, changing every 8-15 seconds with a slow, eased shift. Usually to
 * the other side, now and then back to standing evenly.
 */
export class WeightShift {
  private from = 0;
  private to: number;
  private startedAt = 0;
  private nextAt: number;

  constructor(private readonly random: Random = Math.random) {
    this.to = (random() < 0.5 ? -1 : 1) * (0.5 + random() * 0.5);
    this.nextAt = SHIFT_MIN_GAP_S + random() * SHIFT_EXTRA_GAP_S;
  }

  update(now: number): number {
    if (now >= this.nextAt) {
      this.from = this.value(now);
      // To the other leg; now and then back to standing evenly (but never evenly twice in a row).
      const side = this.to > 0 ? -1 : this.to < 0 ? 1 : this.random() < 0.5 ? -1 : 1;
      this.to = this.to !== 0 && this.random() < 0.2 ? 0 : side * (0.5 + this.random() * 0.5);
      this.startedAt = now;
      this.nextAt = now + SHIFT_MIN_GAP_S + this.random() * SHIFT_EXTRA_GAP_S;
    }
    return this.value(now);
  }

  private value(now: number): number {
    return this.from + (this.to - this.from) * smoothstep((now - this.startedAt) / SHIFT_S);
  }
}

// ---------------------------------------------------------------------------------------------
// Reaction variety

export interface Variation {
  /** Playback speed. 1 = as authored. */
  speed: number;
  /** Strength of emotions (mouth shapes are left alone). */
  intensity: number;
  /** Size of head, neck and torso movement. */
  amplitude: number;
}

export const AS_AUTHORED: Variation = { speed: 1, intensity: 1, amplitude: 1 };

/** A slightly different take each time, softened a little: full-strength anime faces look exaggerated. */
export function pickVariation(random: Random = Math.random): Variation {
  return {
    speed: 0.9 + random() * 0.2,
    intensity: 0.72 + random() * 0.18,
    amplitude: 0.85 + random() * 0.25,
  };
}

const MOUTH = /^(aa|ih|ou|ee|oh)$/;

/** Scales emotions by `intensity`, leaving mouth shapes as they are. */
export function scaleEmotions(expressions: ExpressionPose, intensity: number): ExpressionPose {
  const out: ExpressionPose = {};
  for (const [name, weight] of Object.entries(expressions)) {
    out[name] = MOUTH.test(name) ? weight : weight * intensity;
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Resting face

/** A faint, warm expression instead of a blank stare. */
export const RESTING_FACE: ExpressionPose = { Amused: 0.12 };
/** While she watches your hand: brows lifted a touch, a small smile. */
export const ATTENTIVE_FACE: ExpressionPose = { Listening: 0.4 };
/** While her reply is being written. */
export const THINKING_FACE: ExpressionPose = { Thinking: 0.6 };
/** While you hold push-to-talk: openly attentive, more than when she just watches your hand. */
export const LISTENING_FACE: ExpressionPose = { Listening: 0.7 };
/** Strength of the emotion on each sentence she says. */
export const SPOKEN_EMOTION = 0.7;
