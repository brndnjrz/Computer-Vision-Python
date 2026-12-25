import type { VRM, VRMHumanBoneName } from '@pixiv/three-vrm';
import * as THREE from 'three';

import type { GestureName, Point2D } from '../vision/types';
import {
  CLOSED_MOUTH,
  type MouthShape,
  resolveExpressions,
  SPEAKING_SUFFIX,
  VISEME_NAMES,
  workingExpressions,
} from './expressions';
import { addRotations, dampFactor, type BonePose, type ExpressionPose, type PoseFrame, type Rotation, ZERO } from './pose';
import {
  AS_AUTHORED,
  ATTENTIVE_FACE,
  Blinker,
  drift,
  Gaze,
  IDLE_ACTIONS,
  LISTENING_FACE,
  type IdleActionName,
  IdleScheduler,
  pickVariation,
  type Random,
  RESTING_FACE,
  scaleEmotions,
  SPOKEN_EMOTION,
  THINKING_FACE,
  type Variation,
} from './liveliness';
import { type Line, readingTime, SpeechQueue, thinkingGaze } from './conversation';
import { REACTIONS } from './reactions';

const POSE_SPEED = 11; // how quickly bones chase their target (higher = snappier)
// Expressions come on quickly and fade slowly, like real faces.
const EXPRESSION_ATTACK_SPEED = 12;
const EXPRESSION_RELEASE_SPEED = 3.5;
// In a reaction the head moves first and the body follows this many seconds later.
const BODY_LAG_S = 0.09;
const LEAD_BONES = new Set<VRMHumanBoneName>(['head', 'neck']);
const SCALED_BONES = new Set<VRMHumanBoneName>(['head', 'neck', 'spine', 'chest']);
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
}

/**
 * Resting pose: arms down, breathing and a slow sway. The breathing rate wanders a little and every
 * bone drifts on its own, so the motion never visibly loops.
 */
export function idlePose(t: number): PoseFrame {
  const phase = t * 1.6 + drift(t * 0.07, 1) * 1.2;
  const breath = Math.sin(phase);
  return {
    bones: {
      spine: [breath * 0.015 + drift(t * 0.13, 2) * 0.008, drift(t * 0.09, 3) * 0.02, drift(t * 0.06, 4) * 0.022],
      chest: [Math.sin(phase + 0.5) * 0.015, 0, 0],
      neck: [drift(t * 0.21, 5) * 0.012, drift(t * 0.17, 6) * 0.02, 0],
      head: [drift(t * 0.27, 7) * 0.015, drift(t * 0.19, 8) * 0.02, drift(t * 0.15, 9) * 0.025],
      leftUpperArm: [0, drift(t * 0.11, 10) * 0.03, -1.2 + drift(t * 0.08, 11) * 0.03],
      rightUpperArm: [0, drift(t * 0.12, 12) * 0.03, 1.2 + drift(t * 0.09, 13) * 0.03],
      leftLowerArm: [0, 0, -0.1 + drift(t * 0.1, 14) * 0.03],
      rightLowerArm: [0, 0, 0.1 + drift(t * 0.1, 15) * 0.03],
    },
    expressions: {},
  };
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
}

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

function scaleRotation([x, y, z]: Rotation, s: number): Rotation {
  return [x * s, y * s, z * s];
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
 * The pose she should be in right now: idle (plus an idle action or her resting face), overlaid by
 * the active reaction (if any), plus head attention. Pure function, so it is easy to test.
 */
export function targetPose(
  elapsed: number,
  reaction: ActiveReaction | null,
  attention: Attention,
  context: PoseContext = {},
): PoseFrame {
  const idle = idlePose(elapsed);
  let bones: BonePose = idle.bones;
  let expressions: ExpressionPose = idle.expressions;
  let reacting = false;

  if (reaction !== null) {
    const variation = reaction.variation ?? AS_AUTHORED;
    const definition = REACTIONS[reaction.name];
    const t = (elapsed - reaction.startedAt) * variation.speed;
    if (t >= 0 && t < definition.duration) {
      reacting = true;
      const lead = definition.pose(t);
      // The body plays slightly behind the head; before it starts, it stays in the idle pose.
      const body = t >= BODY_LAG_S ? definition.pose(t - BODY_LAG_S) : { bones: {}, expressions: {} };
      bones = { ...idle.bones };
      for (const name of Object.keys({ ...body.bones, ...lead.bones }) as VRMHumanBoneName[]) {
        const source = LEAD_BONES.has(name) ? lead.bones[name] : body.bones[name];
        if (source === undefined) continue;
        bones[name] = SCALED_BONES.has(name) ? scaleRotation(source, variation.amplitude) : source;
      }
      expressions = scaleEmotions(lead.expressions, variation.intensity);
    }
  }

  if (!reacting && context.listening) {
    const ack = context.sinceListenNod === undefined ? 0 : nod(context.sinceListenNod) * LISTEN_NOD_SCALE;
    const [x, y, z] = LISTENING_HEAD;
    bones = { ...bones, head: addRotations(bones.head ?? ZERO, [x + ack, y, z]) };
    expressions = { ...LISTENING_FACE };
  } else if (!reacting && context.thinking) {
    bones = { ...bones, head: addRotations(bones.head ?? ZERO, THINKING_HEAD) };
    expressions = { ...THINKING_FACE };
  } else if (!reacting && context.line) {
    const { emotion, t } = context.line;
    const emphasis = context.sinceEmphasis === undefined ? 0 : nod(context.sinceEmphasis) * 0.6;
    bones = { ...bones, head: addRotations(bones.head ?? ZERO, [nod(t) + emphasis, 0, 0]) };
    expressions = emotion && emotion !== 'Neutral' ? { [emotion]: SPOKEN_EMOTION } : { ...RESTING_FACE };
  } else if (!reacting) {
    const action = context.idleAction ? IDLE_ACTIONS[context.idleAction.name].pose(context.idleAction.t) : null;
    if (action) {
      bones = { ...bones };
      for (const [name, offset] of Object.entries(action.bones) as [VRMHumanBoneName, Rotation][]) {
        bones[name] = addRotations(bones[name] ?? ZERO, offset);
      }
    }
    expressions = { ...(context.attentive ? ATTENTIVE_FACE : RESTING_FACE), ...(action?.expressions ?? {}) };
  }

  const withAttention: BonePose = { ...bones };
  for (const [name, offset] of Object.entries(attentionOffsets(attention)) as [VRMHumanBoneName, Rotation][]) {
    withAttention[name] = addRotations(bones[name] ?? ZERO, offset);
  }
  return { bones: withAttention, expressions };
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
  private readonly working: Set<string>;
  private preview: { name: string; until: number } | null = null;
  private thinking = false;
  private listening = false;
  private nextListenNodAt = Infinity;
  private lastListenNodAt = -Infinity;
  private readonly speech = new SpeechQueue();
  private voiceLevel: () => number = () => 0;
  private voiceShape: () => MouthShape | null = () => null;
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
    // VRM 0.x models are rigged facing the other way, so x and z rotations are mirrored.
    this.flipForVrm0 = vrm.meta?.metaVersion === '0';
    this.working = workingExpressions(vrm);
    camera.add(this.lookTarget);
    if (vrm.lookAt) {
      vrm.lookAt.target = this.lookTarget;
    }
  }

  trigger(name: GestureName): void {
    const current = this.reaction;
    if (current?.name === name && this.elapsed - current.startedAt < REACTIONS[name].duration) {
      return;
    }
    this.reaction = { name, startedAt: this.elapsed, variation: pickVariation(this.random) };
    this.idle.cancel();
    // People often blink as their expression changes.
    this.blinker.request(this.elapsed);
  }

  /** Show one expression at full strength for a moment, exactly as the model defines it. */
  previewExpression(name: string): void {
    this.preview = { name, until: this.elapsed + PREVIEW_SECONDS };
  }

  /** Her reply is being written (true) or has started or failed (false). */
  setThinking(thinking: boolean): void {
    if (thinking === this.thinking) return;
    this.thinking = thinking;
    this.gaze.setHold(thinking ? thinkingGaze(this.random) : null);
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
      this.gaze.setHold(LISTENING_GAZE);
      this.nextListenNodAt = this.elapsed + LISTEN_FIRST_NOD_S + this.random() * LISTEN_NOD_EXTRA_GAP_S * 0.5;
    } else {
      this.gaze.setHold(null);
      this.nextListenNodAt = Infinity;
    }
    this.blinker.request(this.elapsed);
  }

  /**
   * Show one sentence of her reply. Sentences play one after another. With her voice, `duration`
   * is the length of its audio; without, she takes about as long as reading it.
   */
  say(text: string, emotion: string | null, duration?: number): void {
    this.setThinking(false);
    this.speech.add(emotion, duration ?? readingTime(text));
  }

  /** Where to read her voice's loudness each frame. Her mouth follows it. */
  setVoiceLevel(source: () => number): void {
    this.voiceLevel = source;
  }

  /** Where to read her mouth shape (from her voice's vowel track) each frame, if there is one. */
  setVoiceShape(source: () => MouthShape | null): void {
    this.voiceShape = source;
  }

  /** Stop the current reply, for example when the connection drops. */
  stopSpeaking(): void {
    this.setThinking(false);
    this.speech.clear();
  }

  setAttention(palm: Point2D | null): void {
    this.attentionGoal = attentionFromPalm(palm);
    this.tracking = palm !== null;
  }

  update(dt: number): void {
    this.elapsed += dt;
    this.blinker.setAttentive(this.tracking);
    const gaze = this.gaze.update(this.elapsed, dt, this.attentionGoal, this.tracking, (size) => {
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
    const busy = reacting || this.tracking || this.thinking || this.listening || line !== null;
    const idleAction = this.idle.update(this.elapsed, busy);
    const target = targetPose(this.elapsed, this.reaction, gaze.head, {
      idleAction,
      attentive: this.tracking,
      thinking: this.thinking,
      line,
      sinceEmphasis: this.elapsed - this.lastEmphasisAt,
      listening: this.listening,
      sinceListenNod: this.elapsed - this.lastListenNodAt,
    });
    this.applyBones(target.bones, dampFactor(POSE_SPEED, dt));
    const previewing = this.preview !== null && this.elapsed < this.preview.until;
    const resolved = previewing ? { [this.preview!.name]: 1 } : resolveExpressions(target.expressions, this.working);
    const expressions = line && !previewing ? speakingFaces(resolved, this.working) : resolved;
    this.applyExpressions(expressions, dt, previewing);
  }

  private updateMouth(dt: number): void {
    const level = this.voiceLevel();
    const goal = mouthGoal(this.voiceShape(), level);
    for (const name of VISEME_NAMES) {
      const speed = goal[name] > this.mouth[name] ? MOUTH_OPEN_SPEED : MOUTH_CLOSE_SPEED;
      this.mouth[name] += (goal[name] - this.mouth[name]) * dampFactor(speed, dt);
    }
    if (
      level > EMPHASIS_LEVEL &&
      level > this.loudnessAverage * EMPHASIS_JUMP &&
      this.elapsed - this.lastEmphasisAt > EMPHASIS_MIN_GAP_S
    ) {
      this.lastEmphasisAt = this.elapsed;
    }
    this.loudnessAverage += (level - this.loudnessAverage) * dampFactor(2, dt);
  }

  private isPlaying(reaction: ActiveReaction): boolean {
    const speed = reaction.variation?.speed ?? 1;
    return (this.elapsed - reaction.startedAt) * speed < REACTIONS[reaction.name].duration;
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

  private applyExpressions(target: ExpressionPose, dt: number, previewing: boolean): void {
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
    manager.setValue('blink', this.blinker.update(this.elapsed));
    // Her voice shapes her mouth on top of whatever the expression asks for (mouth shapes don't blend
    // with emotions the way blinks do, so the larger of the two wins).
    for (const name of VISEME_NAMES) {
      if (this.mouth[name] > 0.005 || this.expressions.has(name)) {
        manager.setValue(name, Math.max(this.expressions.get(name) ?? 0, this.mouth[name]));
      }
    }
  }
}
