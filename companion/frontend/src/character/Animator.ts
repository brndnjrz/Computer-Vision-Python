import type { VRM, VRMHumanBoneName } from '@pixiv/three-vrm';
import * as THREE from 'three';

import type { GestureName, Point2D } from '../vision/types';
import { resolveExpressions, workingExpressions } from './expressions';
import { addRotations, dampFactor, type BonePose, type ExpressionPose, type PoseFrame, type Rotation, ZERO } from './pose';
import { REACTIONS } from './reactions';

const POSE_SPEED = 14; // how quickly bones and expressions chase their target (higher = snappier)
const ATTENTION_SPEED = 4; // how quickly her head turns toward your hand
const BLINK_DURATION = 0.15;
const BLINK_MIN_GAP = 2;
const BLINK_MAX_GAP = 6;
const PREVIEW_SECONDS = 1.5;

export interface Attention {
  /** -1 (screen-left) to 1 (screen-right) */
  x: number;
  /** -1 (down) to 1 (up) */
  y: number;
}

export interface ActiveReaction {
  name: GestureName;
  startedAt: number;
}

/** Resting pose: arms down, gentle breathing and sway. */
export function idlePose(t: number): PoseFrame {
  const breath = Math.sin(t * 1.6);
  return {
    bones: {
      spine: [breath * 0.015, 0, Math.sin(t * 0.5) * 0.015],
      chest: [Math.sin(t * 1.6 + 0.5) * 0.015, 0, 0],
      leftUpperArm: [0, 0, -1.2],
      rightUpperArm: [0, 0, 1.2],
      leftLowerArm: [0, 0, -0.1],
      rightLowerArm: [0, 0, 0.1],
    },
    expressions: {},
  };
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
 * The pose she should be in right now: idle, overlaid by the active reaction (if any),
 * plus head attention. Pure function, so it is easy to test.
 */
export function targetPose(elapsed: number, reaction: ActiveReaction | null, attention: Attention): PoseFrame {
  const idle = idlePose(elapsed);
  let bones: BonePose = idle.bones;
  let expressions: ExpressionPose = idle.expressions;

  if (reaction !== null) {
    const t = elapsed - reaction.startedAt;
    if (t >= 0 && t < REACTIONS[reaction.name].duration) {
      const frame = REACTIONS[reaction.name].pose(t);
      bones = { ...idle.bones, ...frame.bones };
      expressions = { ...idle.expressions, ...frame.expressions };
    }
  }

  const withAttention: BonePose = { ...bones };
  for (const [name, offset] of Object.entries(attentionOffsets(attention)) as [VRMHumanBoneName, Rotation][]) {
    withAttention[name] = addRotations(bones[name] ?? ZERO, offset);
  }
  return { bones: withAttention, expressions };
}

/** Drives a loaded VRM model every frame: idle motion, reactions, blinking and eye contact. */
export class Animator {
  /** Her eyes follow this object. It sits just in front of the camera. */
  readonly lookTarget = new THREE.Object3D();

  private readonly flipForVrm0: boolean;
  private elapsed = 0;
  private reaction: ActiveReaction | null = null;
  private attentionGoal: Attention = { x: 0, y: 0 };
  private attention: Attention = { x: 0, y: 0 };
  private readonly bones = new Map<VRMHumanBoneName, [number, number, number]>();
  private readonly expressions = new Map<string, number>();
  private nextBlinkAt = 1 + Math.random() * 2;
  private readonly working: Set<string>;
  private preview: { name: string; until: number } | null = null;

  constructor(
    private readonly vrm: VRM,
    camera: THREE.Camera,
  ) {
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
    this.reaction = { name, startedAt: this.elapsed };
  }

  /** Show one expression at full strength for a moment, exactly as the model defines it. */
  previewExpression(name: string): void {
    this.preview = { name, until: this.elapsed + PREVIEW_SECONDS };
  }

  setAttention(palm: Point2D | null): void {
    this.attentionGoal = attentionFromPalm(palm);
  }

  update(dt: number): void {
    this.elapsed += dt;
    const attentionStep = dampFactor(ATTENTION_SPEED, dt);
    this.attention = {
      x: this.attention.x + (this.attentionGoal.x - this.attention.x) * attentionStep,
      y: this.attention.y + (this.attentionGoal.y - this.attention.y) * attentionStep,
    };
    this.lookTarget.position.set(this.attention.x * 0.6, this.attention.y * 0.4, 0);

    const target = targetPose(this.elapsed, this.reaction, this.attention);
    const step = dampFactor(POSE_SPEED, dt);
    this.applyBones(target.bones, step);
    const previewing = this.preview !== null && this.elapsed < this.preview.until;
    const expressions = previewing
      ? { [this.preview!.name]: 1 }
      : resolveExpressions(target.expressions, this.working);
    this.applyExpressions(expressions, step);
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

  private applyExpressions(target: ExpressionPose, step: number): void {
    const manager = this.vrm.expressionManager;
    if (!manager) return;

    const names = new Set<string>([...this.expressions.keys(), ...Object.keys(target)]);
    for (const name of names) {
      const goal = target[name] ?? 0;
      const value = (this.expressions.get(name) ?? 0) + (goal - (this.expressions.get(name) ?? 0)) * step;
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
    manager.setValue('blink', this.blinkWeight());
  }

  private blinkWeight(): number {
    const sinceStart = this.elapsed - this.nextBlinkAt;
    if (sinceStart < 0) return 0;
    if (sinceStart > BLINK_DURATION) {
      this.nextBlinkAt = this.elapsed + BLINK_MIN_GAP + Math.random() * (BLINK_MAX_GAP - BLINK_MIN_GAP);
      return 0;
    }
    return Math.sin((sinceStart / BLINK_DURATION) * Math.PI);
  }
}
