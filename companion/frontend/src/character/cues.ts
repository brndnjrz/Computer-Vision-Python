import type { CueName, FaceState, Point2D } from '../vision/types';
import type { Attention } from './Animator';
import { smoothstep } from './liveliness';
import type { BonePose, ExpressionPose, Rotation } from './pose';

/**
 * Her small answers to what she notices about you (Phase 4): smiling back, nodding back, a curious
 * look when your eyebrows go up, a little "oh, there you are" when you sit down or look back.
 *
 * These are face-and-head responses only. Her arms stay free, so a gesture reaction (wave, high
 * five...) can play at the same time and takes over the face while it does. Which cues deserve a
 * response, and when to stay quiet, is Phase 5's job (the attention engine); for now each one
 * that has a response here plays when it arrives.
 *
 * Head rotations follow pose.ts: head x negative lifts the chin, y positive turns toward
 * screen-right, z positive tilts toward her right shoulder (screen-left).
 */
export interface CueResponse {
  /** Seconds to come on, stay, and fade. */
  attack: number;
  hold: number;
  release: number;
  /** Expressions at full strength, scaled by the envelope. */
  face: ExpressionPose;
  /** Head and neck offsets at full strength, `t` seconds in. Scaled by the envelope. */
  body?: (t: number) => BonePose;
  /** Look straight at you while it plays. */
  eyeContact?: boolean;
}

const NOD_SIZE = 0.07;
const NOD_S = 0.38;

/** Two small nods, like "mm-hm". */
function nodBack(t: number): BonePose {
  const beat = t % NOD_S;
  const second = t >= NOD_S ? 0.6 : 1;
  const x = t < NOD_S * 2 ? Math.sin((beat / NOD_S) * Math.PI) * NOD_SIZE * second : 0;
  return { head: [x, 0, 0], neck: [x * 0.4, 0, 0] };
}

const LIFT: Rotation = [-0.05, 0, 0]; // chin up a little: "oh, hi"

export const CUE_RESPONSES: Partial<Record<CueName, CueResponse>> = {
  // You sat down: a small lift of the head and brows, then a smile, eyes on you.
  arrived: {
    attack: 0.3,
    hold: 1.2,
    release: 0.8,
    face: { happy: 0.45, surprised: 0.15 },
    body: () => ({ head: LIFT }),
    eyeContact: true,
  },
  // You looked back at her after looking away: a quick, softer version.
  looked_back: {
    attack: 0.25,
    hold: 0.6,
    release: 0.6,
    face: { happy: 0.3 },
    body: () => ({ head: [-0.03, 0, 0] }),
    eyeContact: true,
  },
  // You smiled: she smiles back, warmly, a moment later (the attack is slower than a reflex).
  smile: {
    attack: 0.45,
    hold: 1.3,
    release: 0.9,
    face: { happy: 0.7, ih: 0.1 },
    body: () => ({ head: [0, 0, 0.04] }),
    eyeContact: true,
  },
  // You nodded: she nods back.
  nod: {
    attack: 0.08,
    hold: NOD_S * 2,
    release: 0.3,
    face: { happy: 0.25, Listening: 0.3 },
    body: nodBack,
  },
  // Your eyebrows went up: curious, head tilted, waiting for what comes next.
  brows_raised: {
    attack: 0.3,
    hold: 1.0,
    release: 0.7,
    face: { Curious: 0.6 },
    body: () => ({ head: [0, 0, 0.08] }),
    eyeContact: true,
  },
  // You shook your head: a softer, slightly unsure look.
  shake: {
    attack: 0.3,
    hold: 0.9,
    release: 0.7,
    face: { Concerned: 0.35, Curious: 0.2 },
    body: () => ({ head: [0.02, 0, -0.05] }),
  },
  // You shrugged: a small amused tilt.
  shrug: {
    attack: 0.3,
    hold: 0.8,
    release: 0.6,
    face: { Amused: 0.45 },
    body: () => ({ head: [0, 0, 0.06] }),
  },
  // You leaned in: she leans in a touch too and gives you her attention.
  lean_in: {
    attack: 0.5,
    hold: 1.5,
    release: 1.0,
    face: { Listening: 0.5 },
    body: () => ({ spine: [0.03, 0, 0], head: [0.02, 0, 0] }),
    eyeContact: true,
  },
};

export interface ActiveCue {
  name: CueName;
  startedAt: number;
}

export interface CueFrame {
  bones: BonePose;
  expressions: ExpressionPose;
  /** How strongly the response shows right now, 0 to 1. */
  weight: number;
  eyeContact: boolean;
}

/** Total length of a cue response in seconds. */
export function cueLength(response: CueResponse): number {
  return response.attack + response.hold + response.release;
}

/** What a cue response adds right now, or null when it has finished (or has no response). */
export function cueFrame(elapsed: number, cue: ActiveCue | null): CueFrame | null {
  if (cue === null) return null;
  const response = CUE_RESPONSES[cue.name];
  if (!response) return null;
  const t = elapsed - cue.startedAt;
  if (t < 0 || t >= cueLength(response)) return null;
  const { attack, hold, release } = response;
  const weight =
    t < attack ? smoothstep(t / attack) : t < attack + hold ? 1 : 1 - smoothstep((t - attack - hold) / release);
  return {
    bones: response.body?.(t) ?? {},
    expressions: response.face,
    weight,
    eyeContact: response.eyeContact ?? false,
  };
}

/** Every expression a cue response may ask for (so missing ones can be reported). */
export function cueExpressionNames(): string[] {
  return [...new Set(Object.values(CUE_RESPONSES).flatMap((r) => Object.keys(r?.face ?? {})))];
}

// ---------------------------------------------------------------------------------------------
// Following your face

const DEG = Math.PI / 180;

/** Where your face is, as a gaze direction: she looks at you rather than straight ahead. */
export function faceAttention(position: Point2D): Attention {
  const clamp = (v: number) => Math.max(-1, Math.min(1, v));
  // Faces sit a little above the middle of a webcam frame, so that counts as straight ahead.
  return { x: clamp((position.x - 0.5) * 1.2), y: clamp((0.45 - position.y) * 1.2) };
}

// Echoing a head tilt: a small part of yours, mirrored, and only once it is clearly a tilt.
const TILT_DEADZONE_DEG = 4;
const TILT_SHARE = 0.45;
const TILT_MAX = 0.12; // radians

/**
 * Her head tilt (z) echoing yours, like a mirror: you tilt toward screen-right, so does she, which
 * is toward her left shoulder (negative z). Small, and nothing at all for a level head.
 */
export function tiltEcho(rollDegrees: number): number {
  const beyond = Math.max(0, Math.abs(rollDegrees) - TILT_DEADZONE_DEG) * Math.sign(rollDegrees);
  if (beyond === 0) return 0;
  return Math.max(-TILT_MAX, Math.min(TILT_MAX, -beyond * DEG * TILT_SHARE));
}

// ---------------------------------------------------------------------------------------------
// Mirror mode: your face and head drive hers directly.

const MIRROR_HEAD_SHARE = 0.8;
const MIRROR_HEAD_MAX = 0.6; // radians

/**
 * Her head as a mirror of yours: you turn toward screen-right, she turns toward screen-right
 * (head y +); you look up, she looks up (head x -); you tilt toward screen-right, so does she (z -).
 */
export function mirrorHead(face: FaceState): BonePose {
  const clamp = (v: number) => Math.max(-MIRROR_HEAD_MAX, Math.min(MIRROR_HEAD_MAX, v * DEG * MIRROR_HEAD_SHARE));
  const head: Rotation = [clamp(-face.pitch) * 0.7, clamp(face.yaw) * 0.7, clamp(-face.roll)];
  const neck: Rotation = [clamp(-face.pitch) * 0.3, clamp(face.yaw) * 0.3, 0];
  return { head, neck };
}

/**
 * Her expressions from your expression scores. The backend names left and right as seen on the
 * mirrored camera frame, so your eyeBlinkLeft closes her left eye and the result reads as a mirror.
 */
export function mirrorFace(face: FaceState): ExpressionPose {
  const e = (name: string) => face.expressions[name] ?? 0;
  const avg = (a: string, b: string) => (e(a) + e(b)) / 2;
  const clamp = (v: number) => Math.max(0, Math.min(1, v));
  const out: ExpressionPose = {
    happy: clamp(avg('mouthSmileLeft', 'mouthSmileRight') * 1.3),
    sad: clamp(avg('mouthFrownLeft', 'mouthFrownRight') * 1.2),
    angry: clamp(avg('browDownLeft', 'browDownRight') * 1.1 - 0.1),
    surprised: clamp(e('browInnerUp') * 0.7 + avg('eyeWideLeft', 'eyeWideRight') * 0.6 - 0.15),
    aa: clamp(e('jawOpen') * 1.2),
    ou: clamp(e('mouthPucker')),
    oh: clamp(e('mouthFunnel')),
    blinkLeft: clamp(e('eyeBlinkLeft') * 1.15),
    blinkRight: clamp(e('eyeBlinkRight') * 1.15),
  };
  for (const [name, value] of Object.entries(out)) {
    if (value < 0.02) delete out[name];
  }
  return out;
}
