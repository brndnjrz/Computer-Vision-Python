import type { VRM, VRMHumanBoneName } from '@pixiv/three-vrm';
import * as THREE from 'three';

import type { ThinkingMode, Tone } from '../chat/types';
import type { CueName, FaceState, GestureName, Point2D } from '../vision/types';
import { type ActiveCue, CUE_RESPONSES, type CueFrame, cueFrame, faceAttention, mirrorFace, mirrorHead, tiltEcho } from './cues';
import {
  CLOSED_MOUTH,
  type MouthShape,
  resolveExpressions,
  SPEAKING_SUFFIX,
  VISEME_NAMES,
  workingExpressions,
} from './expressions';
import { onSide, type Side } from './hands';
import { idlePose } from './idle';
import {
  addBones,
  addRotations,
  type BonePose,
  curveBones,
  dampFactor,
  type ExpressionPose,
  type PoseFrame,
  type Rotation,
  ZERO,
} from './pose';
import {
  AS_AUTHORED,
  ATTENTIVE_FACE,
  Blinker,
  Gaze,
  IDLE_ACTIONS,
  type IdleAction,
  type IdleActionName,
  IdleScheduler,
  LISTENING_FACE,
  pickVariation,
  type Random,
  RESTING_FACE,
  scaleEmotions,
  SPOKEN_EMOTION,
  THINKING_FACE,
  type Variation,
  WeightShift,
} from './liveliness';
import { type Line, readingTime, SpeechQueue, thinkingGaze } from './conversation';
import { type Moment, type Reaction, REACTIONS, reactionLength, reactionMoment, winkCurve } from './reactions';

export { idlePose } from './idle';

const POSE_SPEED = 11; // how quickly bones chase their target (higher = snappier)
// Expressions come on quickly and fade slowly, like real faces.
const EXPRESSION_ATTACK_SPEED = 12;
const EXPRESSION_RELEASE_SPEED = 3.5;
// Her hand only goes up to her chin if her reply takes a moment to come, so short waits don't
// make the arm jump up and straight back down.
const THINKING_HAND_AFTER_S = 0.8;
const STANCE_IN_SPEED = 3.5; // about 0.9 s to settle into a stance
const STANCE_OUT_SPEED = 4.5;
// Which hand mirrors you: your hand on the right of the (mirrored) camera view is opposite her left.
const MIRROR_SIDE_THRESHOLD = 0.1;
const PREVIEW_SECONDS = 1.5;
const BLINK_ON_GAZE_JUMP = 0.5; // a big eye movement often comes with a blink
// Mouth from voice loudness (RMS). Speech sits around 0.02-0.2; below the floor counts as closed.
const MOUTH_FLOOR = 0.012;
const MOUTH_GAIN = 7;
const MOUTH_MAX = 0.85;
const MOUTH_OPEN_SPEED = 30; // syllables are fast: the jaw follows within a few frames
const MOUTH_CLOSE_SPEED = 16;
// A sudden jump in loudness is a stressed word; she marks some of them with a small nod.
const EMPHASIS_LEVEL = 0.09;
const EMPHASIS_JUMP = 1.8;
const EMPHASIS_MIN_GAP_S = 0.7;
// With her vowel track the stressed words are known ahead, so the nod starts this early and its lowest
// point lands on the word (the nod peaks 0.2 s in, and the head follows its target with a short lag).
export const EMPHASIS_LEAD_S = 0.25;

/** How open her mouth should be for this voice loudness. */
export function mouthOpenness(level: number): number {
  return Math.min(MOUTH_MAX, Math.max(0, (level - MOUTH_FLOOR) * MOUTH_GAIN));
}

/**
 * The mouth shape to aim for: the vowel track from her voice when there is one, otherwise just
 * opening with loudness ("aa"), which is all that's possible before the backend has learned her vowels.
 */
export function mouthGoal(shape: MouthShape | null, level: number): MouthShape {
  return shape ?? { ...CLOSED_MOUTH, aa: mouthOpenness(level) };
}

/** While she talks, emotions that move the mouth are swapped for their speaking copies (see addSpeakingFaces). */
export function speakingFaces(expressions: ExpressionPose, working: ReadonlySet<string>): ExpressionPose {
  const out: ExpressionPose = {};
  for (const [name, weight] of Object.entries(expressions)) {
    const speaking = name + SPEAKING_SUFFIX;
    out[working.has(speaking) ? speaking : name] = weight;
  }
  return out;
}

export interface Attention {
  /** -1 (screen-left) to 1 (screen-right) */
  x: number;
  /** -1 (down) to 1 (up) */
  y: number;
}

export interface ActiveReaction {
  name: GestureName;
  startedAt: number;
  /** How this take differs from the authored reaction. Defaults to exactly as authored. */
  variation?: Variation;
  /** Which hand she answers with. Defaults to her right. */
  side?: Side;
  /** Seconds the hold has been stretched because your hand is still up (high five). */
  extraHold?: number;
}

interface PlayingReaction {
  definition: Reaction;
  moment: Moment;
  variation: Variation;
  side: Side;
}

/** Where an active reaction is in its phases right now, or null if it isn't playing. */
function playing(elapsed: number, reaction: ActiveReaction | null): PlayingReaction | null {
  if (reaction === null) return null;
  const definition = REACTIONS[reaction.name];
  const variation = reaction.variation ?? AS_AUTHORED;
  const t = (elapsed - reaction.startedAt) * variation.speed;
  const extra = reaction.extraHold ?? 0;
  if (t < 0 || t >= reactionLength(definition.timing, extra)) return null;
  return { definition, moment: reactionMoment(definition.timing, t, extra), variation, side: reaction.side ?? 'right' };
}

/** Where a reaction wants her to look (point up: up, then back at you), or null. */
export function reactionGaze(elapsed: number, reaction: ActiveReaction | null): Attention | null {
  const now = playing(elapsed, reaction);
  return now?.definition.gaze?.(now.moment) ?? null;
}

/** How closed her winking eye is right now (0 when no wink is playing). */
export function reactionWink(elapsed: number, reaction: ActiveReaction | null): number {
  const now = playing(elapsed, reaction);
  const at = now?.definition.winkAt;
  return now && at !== undefined ? winkCurve(now.moment.t - at) : 0;
}

/** Blends a reaction's face over the face she had, by `weight`. Weights near zero are dropped. */
function mixFaces(under: ExpressionPose, over: ExpressionPose, weight: number): ExpressionPose {
  const out: ExpressionPose = {};
  for (const name of new Set([...Object.keys(under), ...Object.keys(over)])) {
    const value = (under[name] ?? 0) * (1 - weight) + (over[name] ?? 0) * weight;
    if (value > 1e-4) out[name] = value;
  }
  return out;
}

export interface PoseContext {
  /** An idle action playing now, and seconds into it. */
  idleAction?: { name: IdleActionName; t: number } | null;
  /** True while she watches your hand. Changes her resting face. */
  attentive?: boolean;
  /** Her reply is being written: Thinking face, head tilted toward where she is looking. */
  thinking?: boolean;
  /** The sentence of her reply she is on, if any. */
  line?: Line | null;
  /** Seconds since she last stressed a word while talking. */
  sinceEmphasis?: number;
  /** You are talking to her (push-to-talk): eye contact, Listening face, a slight lean in. */
  listening?: boolean;
  /** Seconds since her last small "mm-hm" nod while listening. */
  sinceListenNod?: number;
  /** Weight shift, -1 to 1 (see WeightShift). */
  weight?: number;
  /** How far her hand has come up to her chin while thinking, 0 to 1. */
  thinkingStance?: number;
  /** A response to something she noticed about you (smiling back, nodding back...). */
  cue?: CueFrame | null;
  /** Her head tilt echoing yours (radians on head z). */
  tilt?: number;
  /** Mirror mode: your face and head drive hers. Arms still idle and react to gestures. */
  mirror?: FaceState | null;
  /** What kind of thinking her reply needs (recalling, analyzing, considering), while thinking. */
  thinkingMode?: ThinkingMode | null;
  /** Nobody is there: she rests, eyes lowered, until someone sits down. */
  standby?: boolean;
}

/** Her head and face while thinking, by what she is really doing. */
export const THINKING_STYLES: Record<ThinkingMode, { head: Rotation; face: ExpressionPose }> = {
  // Remembering: chin up a little, eyes up (see thinkingGaze).
  recalling: { head: [-0.08, 0, 0.04], face: { Thinking: 0.6 } },
  // Working something out: chin down, a focused look.
  analyzing: { head: [0.05, 0, 0], face: { Focused: 0.55, Thinking: 0.2 } },
  // Weighing an opinion: head tilted, curious.
  considering: { head: [-0.02, 0, 0.1], face: { Curious: 0.35, Thinking: 0.3 } },
  // Taking a close look through the camera: chin down a little, eyes intent, no hand to the chin.
  looking: { head: [0.06, 0, 0], face: { Focused: 0.45, Curious: 0.2 } },
};

/** How long she keeps looking at the object her reply is about. */
export const FOCUS_S = 5;

export const STANDBY_FACE: ExpressionPose = { relaxed: 0.35 };
const STANDBY_HEAD: Rotation = [0.07, 0, 0.03];
/** Where she rests her eyes in standby: low and a little aside (she still glances around). */
export const STANDBY_LOOK: Attention = { x: 0.2, y: -0.35 };

// Tones on a sentence: unsure tilts her head and lifts a brow for the whole sentence; solved adds a
// small smile and a firmer nod as it starts.
const UNSURE_TILT = 0.08;
const UNSURE_FACE: ExpressionPose = { Curious: 0.4 };
const TONE_EASE_S = 0.4;
const SOLVED_FACE: ExpressionPose = { happy: 0.35 };
const SOLVED_S = 1.4;
const SOLVED_NOD = 1.4;

function toneWeight(t: number, length: number): number {
  const ease = (v: number) => Math.min(1, Math.max(0, v / TONE_EASE_S));
  return Math.min(ease(t), ease(length - t));
}

// While she is talking, a response to you shows at this share, so it doesn't drown her own emotion.
const CUE_WHILE_TALKING = 0.5;

const THINKING_HEAD: Rotation = [-0.05, 0, 0.06];
const LISTENING_HEAD: Rotation = [0.03, 0, -0.04]; // chin a touch down, head tilted: leaning in
const LISTEN_NOD_SCALE = 0.8;
const LISTEN_FIRST_NOD_S = 1.4; // people don't nod the instant someone starts talking
const LISTEN_NOD_MIN_GAP_S = 2.2;
const LISTEN_NOD_EXTRA_GAP_S = 2.8;
const LISTENING_GAZE = { x: 0, y: 0 }; // straight at you
const NOD_SIZE = 0.05;
const NOD_S = 0.4;

/** A small nod at the start of each sentence, the way people mark the beat of what they say. */
function nod(t: number): number {
  return t < NOD_S ? Math.sin((t / NOD_S) * Math.PI) * NOD_SIZE : 0;
}

/** Turns head and neck toward where your hand is on screen. Added on top of any reaction. */
export function attentionOffsets(attention: Attention): BonePose {
  return {
    neck: [-attention.y * 0.15, attention.x * 0.3, 0],
    head: [-attention.y * 0.15, attention.x * 0.25, 0],
  };
}

/** Maps a palm position in mirrored camera coordinates (0..1) to an attention direction. */
export function attentionFromPalm(palm: Point2D | null): Attention {
  if (palm === null) return { x: 0, y: 0 };
  const clamp = (v: number) => Math.max(-1, Math.min(1, v));
  return { x: clamp((palm.x - 0.5) * 2), y: clamp((0.5 - palm.y) * 2) };
}

/**
 * The pose she should be in right now, built in layers:
 *   idle          resting stance, breathing, weight shift (and the hand-on-hip or thinking stance)
 *   conversation  listening, thinking or talking: head and face
 *   gesture       a reaction takes over the arm and fingers it uses and blends in its face and head
 *   attention     head turned toward your hand or where she is glancing
 * Pure function, so it is easy to test.
 */
export function targetPose(
  elapsed: number,
  reaction: ActiveReaction | null,
  attention: Attention,
  context: PoseContext = {},
): PoseFrame {
  const action = context.idleAction ? (IDLE_ACTIONS[context.idleAction.name] as IdleAction).pose(context.idleAction.t) : null;
  const idle = idlePose(elapsed, {
    weight: context.weight,
    confident: action?.confident ?? 0,
    thinking: context.thinkingStance ?? 0,
  });
  let bones: BonePose = idle.bones;
  let expressions: ExpressionPose;

  if (context.listening) {
    const ack = context.sinceListenNod === undefined ? 0 : nod(context.sinceListenNod) * LISTEN_NOD_SCALE;
    const [x, y, z] = LISTENING_HEAD;
    bones = { ...bones, head: addRotations(bones.head ?? ZERO, [x + ack, y, z]) };
    expressions = { ...LISTENING_FACE };
  } else if (context.thinking) {
    const style = context.thinkingMode ? THINKING_STYLES[context.thinkingMode] : null;
    bones = { ...bones, head: addRotations(bones.head ?? ZERO, style?.head ?? THINKING_HEAD) };
    expressions = { ...(style?.face ?? THINKING_FACE) };
  } else if (context.line) {
    const { emotion, t, duration, tone } = context.line;
    const emphasis = context.sinceEmphasis === undefined ? 0 : nod(context.sinceEmphasis) * 0.6;
    const opening = nod(t) * (tone === 'solved' ? SOLVED_NOD : 1);
    const tilt = tone === 'unsure' ? UNSURE_TILT * toneWeight(t, duration) : 0;
    bones = { ...bones, head: addRotations(bones.head ?? ZERO, [opening + emphasis, 0, tilt]) };
    expressions = emotion && emotion !== 'Neutral' ? { [emotion]: SPOKEN_EMOTION } : { ...RESTING_FACE };
    if (tone === 'unsure') expressions = mixFaces(expressions, { ...expressions, ...UNSURE_FACE }, toneWeight(t, duration));
    if (tone === 'solved') expressions = mixFaces(expressions, { ...expressions, ...SOLVED_FACE }, toneWeight(t, SOLVED_S));
  } else if (context.standby) {
    if (action) bones = addBones(bones, action.bones);
    bones = { ...bones, head: addRotations(bones.head ?? ZERO, STANDBY_HEAD) };
    expressions = { ...STANDBY_FACE };
  } else {
    if (action) bones = addBones(bones, action.bones);
    expressions = { ...(context.attentive ? ATTENTIVE_FACE : RESTING_FACE), ...(action?.expressions ?? {}) };
  }

  const cue = context.cue;
  if (cue) {
    const share = context.line || context.listening ? CUE_WHILE_TALKING : 1;
    bones = addBones(bones, cue.bones, cue.weight);
    expressions = mixFaces(expressions, cue.expressions, cue.weight * share);
  }
  if (context.tilt) {
    bones = { ...bones, head: addRotations(bones.head ?? ZERO, [0, 0, context.tilt]) };
  }

  const gesture = playing(elapsed, reaction);
  if (gesture) {
    const { definition, moment, variation, side } = gesture;
    if (definition.arms) {
      bones = curveBones(bones, onSide(definition.arms(moment), side), onSide(definition.path ?? {}, side), moment.arm);
    }
    if (definition.body) bones = addBones(bones, onSide(definition.body(moment), side), moment.face * variation.amplitude);
    expressions = mixFaces(expressions, scaleEmotions(definition.face(moment), variation.intensity), moment.face);
  }

  if (context.mirror) {
    // Your head replaces hers (no extra turn toward where she looks), and your face replaces her expression.
    return { bones: { ...bones, ...mirrorHead(context.mirror) }, expressions: mirrorFace(context.mirror) };
  }
  return { bones: addBones(bones, attentionOffsets(attention)), expressions };
}

/**
 * Drives a loaded VRM model every frame: idle motion and idle actions, reactions, natural blinking,
 * eye darts and glances, and eye contact.
 */
export class Animator {
  /** Her eyes follow this object. It sits just in front of the camera. */
  readonly lookTarget = new THREE.Object3D();

  private readonly flipForVrm0: boolean;
  private elapsed = 0;
  private reaction: ActiveReaction | null = null;
  private attentionGoal: Attention = { x: 0, y: 0 };
  private tracking = false;
  private readonly bones = new Map<VRMHumanBoneName, [number, number, number]>();
  private readonly expressions = new Map<string, number>();
  private readonly blinker: Blinker;
  private readonly gaze: Gaze;
  private readonly idle: IdleScheduler;
  private readonly weightShift: WeightShift;
  private readonly working: Set<string>;
  private readonly winkExpression: string;
  private winkShown = false;
  private handHeld = false;
  private thinkingSince = 0;
  private thinkingLook: Attention | null = null;
  private thinkingStance = 0;
  private preview: { name: string; until: number } | null = null;
  private cue: ActiveCue | null = null;
  private face: FaceState | null = null;
  private mirror = false;
  private standby = false;
  private thinkingMode: ThinkingMode | null = null;
  private thinking = false;
  private focus: { at: Attention; until: number } | null = null;
  private listening = false;
  private nextListenNodAt = Infinity;
  private lastListenNodAt = -Infinity;
  private readonly speech = new SpeechQueue();
  private voiceLevel: () => number = () => 0;
  private voiceShape: () => MouthShape | null = () => null;
  private voiceStress: () => boolean = () => false;
  private readonly mouth: MouthShape = { ...CLOSED_MOUTH };
  private loudnessAverage = 0;
  private lastEmphasisAt = -Infinity;

  constructor(
    private readonly vrm: VRM,
    camera: THREE.Camera,
    private readonly random: Random = Math.random,
  ) {
    this.blinker = new Blinker(random);
    this.gaze = new Gaze(random);
    this.idle = new IdleScheduler(random);
    this.weightShift = new WeightShift(random);
    // VRM 0.x models are rigged facing the other way, so x and z rotations are mirrored.
    this.flipForVrm0 = vrm.meta?.metaVersion === '0';
    this.working = workingExpressions(vrm);
    // Playful is this model's happy wink (one eye closed, smiling). A plain one-eyed blink otherwise.
    this.winkExpression = this.working.has('Playful') ? 'Playful' : 'blinkLeft';
    camera.add(this.lookTarget);
    if (vrm.lookAt) {
      vrm.lookAt.target = this.lookTarget;
    }
  }

  trigger(name: GestureName): void {
    const current = this.reaction;
    if (current?.name === name && this.isPlaying(current)) {
      return;
    }
    // She mirrors you: your hand on the right of the camera view is answered with her left hand.
    const side: Side = this.tracking && this.attentionGoal.x > MIRROR_SIDE_THRESHOLD ? 'left' : 'right';
    this.reaction = { name, startedAt: this.elapsed, variation: pickVariation(this.random), side, extraHold: 0 };
    this.idle.cancel();
    // People often blink as their expression changes.
    this.blinker.request(this.elapsed);
  }

  /** She noticed something about you (a smile, a nod, you sat down...) and may respond. */
  notice(name: CueName): void {
    if (name === 'left') {
      this.face = null;
      return;
    }
    if (!CUE_RESPONSES[name]) return;
    const current = this.cue;
    if (current?.name === name && cueFrame(this.elapsed, current) !== null) return;
    this.cue = { name, startedAt: this.elapsed };
    this.idle.cancel();
    if (name === 'arrived' || name === 'looked_back') this.blinker.request(this.elapsed);
  }

  /** Your face this frame, or null when face tracking is not running. She looks at you and echoes a tilt. */
  setFace(face: FaceState | null): void {
    this.face = face?.detected ? face : null;
  }

  /** Mirror mode: your expressions and head drive hers directly. */
  setMirror(on: boolean): void {
    this.mirror = on;
  }

  /** Whether your hand is still held up flat (open palm), so a high five keeps waiting for you. */
  setHandHeld(held: boolean): void {
    this.handHeld = held;
  }

  /** Show one expression at full strength for a moment, exactly as the model defines it. */
  previewExpression(name: string): void {
    this.preview = { name, until: this.elapsed + PREVIEW_SECONDS };
  }

  /**
   * Her reply is being written (true) or has started or failed (false). `mode` is what kind of
   * thinking it needs, which changes where she looks and her face.
   */
  setThinking(thinking: boolean, mode: ThinkingMode | null = null): void {
    if (thinking === this.thinking) return;
    this.thinking = thinking;
    this.thinkingMode = thinking ? mode : null;
    this.thinkingLook = thinking ? thinkingGaze(this.random, mode) : null;
    this.thinkingSince = this.elapsed;
    if (thinking) {
      this.speech.clear();
      this.idle.cancel();
    }
    // Looking away and back usually comes with a blink.
    this.blinker.request(this.elapsed);
  }

  /** You started (true) or stopped (false) talking to her with push-to-talk. */
  setListening(listening: boolean): void {
    if (listening === this.listening) return;
    this.listening = listening;
    if (listening) {
      // You talking over her ends what she was saying.
      this.setThinking(false);
      this.speech.clear();
      this.idle.cancel();
      this.nextListenNodAt = this.elapsed + LISTEN_FIRST_NOD_S + this.random() * LISTEN_NOD_EXTRA_GAP_S * 0.5;
    } else {
      this.nextListenNodAt = Infinity;
    }
    this.blinker.request(this.elapsed);
  }

  /**
   * Show one sentence of her reply. Sentences play one after another. With her voice, `duration`
   * is the length of its audio; without, she takes about as long as reading it.
   */
  say(text: string, emotion: string | null, duration?: number, tone: Tone | null = null): void {
    this.setThinking(false);
    this.speech.add(emotion, duration ?? readingTime(text), tone);
  }

  /** Nobody is there (true): she rests with her eyes lowered. False when someone sits down. */
  setStandby(on: boolean): void {
    if (on === this.standby) return;
    this.standby = on;
    this.blinker.request(this.elapsed);
  }

  /** Where to read her voice's loudness each frame. Her mouth follows it. */
  setVoiceLevel(source: () => number): void {
    this.voiceLevel = source;
  }

  /** Where to read her mouth shape (from her voice's vowel track) each frame, if there is one. */
  setVoiceShape(source: () => MouthShape | null): void {
    this.voiceShape = source;
  }

  /** Where to learn that a stressed word is coming (true once per word, EMPHASIS_LEAD_S ahead). */
  setVoiceStress(source: () => boolean): void {
    this.voiceStress = source;
  }

  /** Stop the current reply, for example when the connection drops. */
  stopSpeaking(): void {
    this.setThinking(false);
    this.speech.clear();
  }

  /**
   * Her reply is about the object at `point` (mirrored camera coordinates, like your hand): she looks
   * toward it for a few seconds. Null looks away again.
   */
  setFocus(point: Point2D | null, seconds: number = FOCUS_S): void {
    this.focus = point ? { at: attentionFromPalm(point), until: this.elapsed + seconds } : null;
    if (point) this.blinker.request(this.elapsed);
  }

  setAttention(palm: Point2D | null): void {
    this.attentionGoal = attentionFromPalm(palm);
    this.tracking = palm !== null;
  }

  update(dt: number): void {
    this.elapsed += dt;
    this.extendHighFive(dt);
    this.blinker.setAttentive(this.tracking);
    const cue = cueFrame(this.elapsed, this.cue);
    // With your face in view she looks at you, not just straight ahead. Your hand still wins.
    const you = this.face ? faceAttention(this.face.position) : LISTENING_GAZE;
    if (this.focus && this.elapsed >= this.focus.until) this.focus = null;
    const focus = this.focus?.at ?? null;
    this.gaze.setHold(
      reactionGaze(this.elapsed, this.reaction) ??
        focus ??
        (this.listening ? you : this.thinking ? this.thinkingLook : cue?.eyeContact ? you : null),
    );
    const goal = focus ?? (this.tracking ? this.attentionGoal : this.standby ? STANDBY_LOOK : you);
    const gaze = this.gaze.update(this.elapsed, dt, goal, this.tracking || focus !== null, (size) => {
      if (size > BLINK_ON_GAZE_JUMP) this.blinker.request(this.elapsed);
    });
    this.lookTarget.position.set(gaze.eyes.x * 0.6, gaze.eyes.y * 0.4, 0);

    const reacting = this.reaction !== null && this.isPlaying(this.reaction);
    const line = this.speech.update(this.elapsed);
    this.updateMouth(dt);
    if (this.listening && this.elapsed >= this.nextListenNodAt) {
      this.lastListenNodAt = this.elapsed;
      this.nextListenNodAt = this.elapsed + LISTEN_NOD_MIN_GAP_S + this.random() * LISTEN_NOD_EXTRA_GAP_S;
    }
    const mirroring = this.mirror && this.face !== null;
    const busy = reacting || this.tracking || this.thinking || this.listening || line !== null || cue !== null || mirroring;
    const idleAction = this.idle.update(this.elapsed, busy);
    const pondering = this.thinking && this.thinkingMode !== 'looking';
    const handToChin = pondering && this.elapsed - this.thinkingSince >= THINKING_HAND_AFTER_S ? 1 : 0;
    const stanceSpeed = handToChin > this.thinkingStance ? STANCE_IN_SPEED : STANCE_OUT_SPEED;
    this.thinkingStance += (handToChin - this.thinkingStance) * dampFactor(stanceSpeed, dt);
    const target = targetPose(this.elapsed, this.reaction, gaze.head, {
      idleAction,
      attentive: this.tracking,
      thinking: this.thinking,
      line,
      sinceEmphasis: this.elapsed - this.lastEmphasisAt,
      listening: this.listening,
      sinceListenNod: this.elapsed - this.lastListenNodAt,
      weight: this.weightShift.update(this.elapsed),
      thinkingStance: this.thinkingStance,
      cue,
      tilt: this.face?.calibrated ? tiltEcho(this.face.roll) : 0,
      mirror: mirroring ? this.face : null,
      thinkingMode: this.thinkingMode,
      standby: this.standby,
    });
    this.applyBones(target.bones, dampFactor(POSE_SPEED, dt));
    const previewing = this.preview !== null && this.elapsed < this.preview.until;
    const resolved = previewing ? { [this.preview!.name]: 1 } : resolveExpressions(target.expressions, this.working);
    const expressions = line && !previewing ? speakingFaces(resolved, this.working) : resolved;
    this.applyExpressions(
      expressions,
      dt,
      previewing,
      previewing ? 0 : reactionWink(this.elapsed, this.reaction),
      mirroring && !previewing,
    );
  }

  /** While your palm stays up, her high five keeps waiting (up to the reaction's limit). */
  private extendHighFive(dt: number): void {
    const reaction = this.reaction;
    if (!reaction || !this.handHeld) return;
    const { timing, holdWhileHeld } = REACTIONS[reaction.name];
    if (!holdWhileHeld) return;
    const speed = reaction.variation?.speed ?? 1;
    const t = (this.elapsed - reaction.startedAt) * speed;
    const extra = reaction.extraHold ?? 0;
    const holdEnd = timing.notice + timing.raise + timing.hold;
    // Only while still holding (allowing for this frame's step): once she has started lowering her
    // hand, she finishes.
    if (t > holdEnd + extra + dt * speed * 1.5) return;
    reaction.extraHold = Math.min(holdWhileHeld, Math.max(extra, t - holdEnd + dt * speed));
  }

  private updateMouth(dt: number): void {
    const level = this.voiceLevel();
    const shape = this.voiceShape();
    const goal = mouthGoal(shape, level);
    for (const name of VISEME_NAMES) {
      const speed = goal[name] > this.mouth[name] ? MOUTH_OPEN_SPEED : MOUTH_CLOSE_SPEED;
      this.mouth[name] += (goal[name] - this.mouth[name]) * dampFactor(speed, dt);
    }
    // Stressed words: known ahead from her vowel track when there is one, otherwise noticed as a
    // sudden jump in loudness (which lands a little late).
    const stressed =
      shape !== null
        ? this.voiceStress()
        : level > EMPHASIS_LEVEL && level > this.loudnessAverage * EMPHASIS_JUMP;
    if (stressed && this.elapsed - this.lastEmphasisAt > EMPHASIS_MIN_GAP_S) {
      this.lastEmphasisAt = this.elapsed;
    }
    this.loudnessAverage += (level - this.loudnessAverage) * dampFactor(2, dt);
  }

  private isPlaying(reaction: ActiveReaction): boolean {
    return playing(this.elapsed, reaction) !== null;
  }

  /** Remove the look-at helper from the camera. Call when the model is replaced. */
  detach(): void {
    this.lookTarget.removeFromParent();
  }

  private applyBones(target: BonePose, step: number): void {
    const names = new Set<VRMHumanBoneName>([...this.bones.keys(), ...(Object.keys(target) as VRMHumanBoneName[])]);
    for (const name of names) {
      const goal = target[name] ?? ZERO;
      const current = this.bones.get(name) ?? [0, 0, 0];
      for (let i = 0; i < 3; i += 1) {
        current[i] += (goal[i] - current[i]) * step;
      }
      if (target[name] === undefined && current.every((v) => Math.abs(v) < 1e-4)) {
        this.bones.delete(name);
      } else {
        this.bones.set(name, current);
      }

      const node = this.vrm.humanoid.getNormalizedBoneNode(name);
      if (!node) continue;
      const [x, y, z] = current;
      node.rotation.set(this.flipForVrm0 ? -x : x, y, this.flipForVrm0 ? -z : z);
    }
  }

  private applyExpressions(
    target: ExpressionPose,
    dt: number,
    previewing: boolean,
    wink: number,
    yourBlinks = false,
  ): void {
    const manager = this.vrm.expressionManager;
    if (!manager) return;

    const attack = dampFactor(EXPRESSION_ATTACK_SPEED, dt);
    const release = dampFactor(EXPRESSION_RELEASE_SPEED, dt);
    const names = new Set<string>([...this.expressions.keys(), ...Object.keys(target)]);
    for (const name of names) {
      const goal = target[name] ?? 0;
      const current = this.expressions.get(name) ?? 0;
      // A preview must show one expression on its own, so others clear at the fast rate.
      const step = previewing || goal > current ? attack : release;
      const value = current + (goal - current) * step;
      if (target[name] === undefined && value < 1e-3) {
        this.expressions.delete(name);
        manager.setValue(name, 0);
      } else {
        this.expressions.set(name, value);
        manager.setValue(name, value);
      }
    }

    // Blinking is applied directly (no smoothing) because it must be fast. It fades out on its own
    // while an emotion is showing, because blendBlinkWithEmotions (expressions.ts) sets that up at load.
    // In mirror mode your blinks are hers (blinkLeft and blinkRight come with the expressions).
    const blink = this.blinker.update(this.elapsed);
    if (!yourBlinks) manager.setValue('blink', blink);
    // A wink is quick, so like a blink it is applied directly rather than smoothed.
    if (wink > 1e-3 || this.winkShown) {
      manager.setValue(this.winkExpression, Math.max(this.expressions.get(this.winkExpression) ?? 0, wink));
      this.winkShown = wink > 1e-3;
    }
    // Her voice shapes her mouth on top of whatever the expression asks for (mouth shapes don't blend
    // with emotions the way blinks do, so the larger of the two wins).
    for (const name of VISEME_NAMES) {
      if (this.mouth[name] > 0.005 || this.expressions.has(name)) {
        manager.setValue(name, Math.max(this.expressions.get(name) ?? 0, this.mouth[name]));
      }
    }
  }
}
