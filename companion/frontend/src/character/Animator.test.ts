import { describe, expect, it } from 'vitest';

import type { VRM } from '@pixiv/three-vrm';
import * as THREE from 'three';

import type { GestureName } from '../vision/types';
import {
  FOCUS_S,
  Animator,
  attentionFromPalm,
  idlePose,
  mouthGoal,
  mouthOpenness,
  reactionGaze,
  reactionWink,
  speakingFaces,
  targetPose,
} from './Animator';
import { RELAXED_ARMS, THINKING_ARM } from './idle';
import { AS_AUTHORED, ATTENTIVE_FACE, RESTING_FACE, SPOKEN_EMOTION, THINKING_FACE } from './liveliness';
import { REACTIONS, reactionLength, reactionMoment, WINK_TOTAL_S } from './reactions';

const CENTER = { x: 0, y: 0 };

describe('targetPose', () => {
  it('is the idle pose with her resting face when no reaction is active', () => {
    const pose = targetPose(1, null, CENTER);
    expect(pose.bones.rightUpperArm).toEqual(idlePose(1).bones.rightUpperArm);
    expect(pose.expressions).toEqual(RESTING_FACE);
  });

  it('shows the attentive face while she watches a hand', () => {
    expect(targetPose(1, null, CENTER, { attentive: true }).expressions).toEqual(ATTENTIVE_FACE);
  });

  // The wave starts at 1 s; by 2 s it is in its hold phase (arm fully up, face fully on).
  it('overlays the active reaction on top of idle', () => {
    const pose = targetPose(2, { name: 'wave', startedAt: 1 }, CENTER);
    expect(pose.expressions.happy).toBeGreaterThan(0);
    expect(pose.bones.rightUpperArm).not.toEqual(idlePose(2).bones.rightUpperArm);
    // Bones the reaction does not mention keep their idle values: the other arm keeps idling.
    expect(pose.bones.leftUpperArm).toEqual(idlePose(2).bones.leftUpperArm);
    expect(pose.bones.spine).toEqual(idlePose(2).bones.spine);
  });

  it('returns to idle once the reaction has finished', () => {
    const pose = targetPose(10, { name: 'wave', startedAt: 1 }, CENTER);
    expect(pose.expressions).toEqual(RESTING_FACE);
    expect(pose.bones.rightUpperArm).toEqual(idlePose(10).bones.rightUpperArm);
  });

  it('drops the resting face during a reaction', () => {
    const pose = targetPose(2, { name: 'thumbs_down', startedAt: 1 }, CENTER);
    expect(pose.expressions.Amused).toBeUndefined();
    expect(pose.expressions.sad).toBeGreaterThan(0);
  });

  it('notices first: the face reacts before the arm starts to rise', () => {
    const early = targetPose(1.08, { name: 'peace', startedAt: 1, variation: AS_AUTHORED }, CENTER);
    expect(early.expressions.happy).toBeGreaterThan(0);
    expect(early.bones.rightUpperArm).toEqual(idlePose(1.08).bones.rightUpperArm);
    const held = targetPose(2, { name: 'peace', startedAt: 1, variation: AS_AUTHORED }, CENTER);
    expect(held.bones.rightUpperArm).toEqual(REACTIONS.peace.arms!(reactionMoment(REACTIONS.peace.timing, 1)).rightUpperArm);
  });

  it('raises the arm within 300-500 ms of the notice and settles within 400-600 ms', () => {
    for (const reaction of Object.values(REACTIONS)) {
      expect(reaction.timing.raise).toBeGreaterThanOrEqual(0.3);
      expect(reaction.timing.raise).toBeLessThanOrEqual(0.5);
      expect(reaction.timing.settle).toBeGreaterThanOrEqual(0.4);
      expect(reaction.timing.settle).toBeLessThanOrEqual(0.6);
    }
  });

  it('answers with her left hand when told to, mirroring the pose', () => {
    const right = targetPose(2, { name: 'peace', startedAt: 1, side: 'right' }, CENTER);
    const left = targetPose(2, { name: 'peace', startedAt: 1, side: 'left' }, CENTER);
    expect(left.bones.rightUpperArm).toEqual(idlePose(2).bones.rightUpperArm);
    const [x, y, z] = right.bones.rightUpperArm!;
    expect(left.bones.leftUpperArm).toEqual([x, -y, -z]);
  });

  it('softens emotions but keeps mouth shapes when varied', () => {
    const soft = { speed: 1, intensity: 0.5, amplitude: 1 };
    const pose = targetPose(2, { name: 'wave', startedAt: 1, variation: soft }, CENTER);
    const authored = REACTIONS.wave.face(reactionMoment(REACTIONS.wave.timing, 1));
    expect(pose.expressions.happy).toBeCloseTo(authored.happy * 0.5);
    expect(pose.expressions.aa).toBeCloseTo(authored.aa);
  });

  it('plays a faster take for a shorter time', () => {
    const fast = { speed: 1.1, intensity: 1, amplitude: 1 };
    const end = 1 + reactionLength(REACTIONS.wave.timing) / 1.1;
    expect(targetPose(end - 0.2, { name: 'wave', startedAt: 1, variation: fast }, CENTER).expressions.happy).toBeGreaterThan(0);
    expect(targetPose(end + 0.01, { name: 'wave', startedAt: 1, variation: fast }, CENTER).expressions).toEqual(RESTING_FACE);
  });

  it('keeps a high five up while it is being held', () => {
    const length = reactionLength(REACTIONS.open_palm.timing);
    const plain = targetPose(1 + length - 0.01, { name: 'open_palm', startedAt: 1 }, CENTER);
    const held = targetPose(1 + length - 0.01, { name: 'open_palm', startedAt: 1, extraHold: 2 }, CENTER);
    const idleArm = idlePose(1 + length - 0.01).bones.rightUpperArm!;
    const raised = REACTIONS.open_palm.arms!(reactionMoment(REACTIONS.open_palm.timing, 1)).rightUpperArm!;
    expect(Math.abs(plain.bones.rightUpperArm![1] - idleArm[1])).toBeLessThan(0.05);
    expect(held.bones.rightUpperArm).toEqual(raised);
  });

  it('shows the Thinking face and tilts her head while her reply is written', () => {
    const pose = targetPose(1, null, CENTER, { thinking: true, idleAction: { name: 'tiltLeft', t: 1.3 } });
    expect(pose.expressions).toEqual(THINKING_FACE);
    expect(pose.bones.head![2]).toBeGreaterThan(idlePose(1).bones.head![2]);
  });

  it('shows each sentence\'s emotion and nods as it starts', () => {
    const start = targetPose(1, null, CENTER, { line: { emotion: 'Curious', t: 0.2, duration: 2 } });
    expect(start.expressions).toEqual({ Curious: SPOKEN_EMOTION });
    expect(start.bones.head![0]).toBeGreaterThan(idlePose(1).bones.head![0] + 0.03);
    const later = targetPose(1, null, CENTER, { line: { emotion: 'Neutral', t: 1, duration: 2 } });
    expect(later.expressions).toEqual(RESTING_FACE);
  });

  it('lets a gesture reaction interrupt her talking', () => {
    const pose = targetPose(2, { name: 'wave', startedAt: 1 }, CENTER, { line: { emotion: 'Curious', t: 0.2, duration: 2 } });
    expect(pose.expressions.Curious).toBeUndefined();
    expect(pose.expressions.happy).toBeGreaterThan(0);
  });

  it('adds an idle action on top of the idle pose', () => {
    const plain = targetPose(1, null, CENTER);
    const tilted = targetPose(1, null, CENTER, { idleAction: { name: 'tiltLeft', t: 1.3 } });
    expect(tilted.bones.head![2]).toBeGreaterThan(plain.bones.head![2] + 0.1);
    expect(tilted.expressions.Curious).toBeGreaterThan(0);
  });

  it('turns the head toward the hand', () => {
    const right = targetPose(1, null, { x: 1, y: 0 });
    const left = targetPose(1, null, { x: -1, y: 0 });
    expect(right.bones.head![1]).toBeGreaterThan(0);
    expect(left.bones.head![1]).toBeLessThan(0);
  });
});

describe('idlePose', () => {
  it('never repeats exactly and stays small', () => {
    const a = idlePose(3).bones.head!;
    const b = idlePose(3 + (2 * Math.PI) / 1.6).bones.head!; // one old breathing cycle later
    expect(a).not.toEqual(b);
    for (let t = 0; t < 120; t += 0.37) {
      for (const v of idlePose(t).bones.head!) expect(Math.abs(v)).toBeLessThan(0.07);
    }
  });
});

describe('listening', () => {
  it('shows the Listening face and leans in while you talk', () => {
    const pose = targetPose(2, null, CENTER, { listening: true, sinceListenNod: 10 });
    expect(pose.expressions).toEqual({ Listening: 0.7 });
    const idle = targetPose(2, null, CENTER);
    expect(pose.bones.head![2]).toBeLessThan(idle.bones.head![2]); // head tilted
  });

  it('gives a small nod now and then', () => {
    const still = targetPose(2, null, CENTER, { listening: true, sinceListenNod: 10 });
    const nodding = targetPose(2, null, CENTER, { listening: true, sinceListenNod: 0.2 });
    expect(nodding.bones.head![0]).toBeGreaterThan(still.bones.head![0] + 0.02);
  });

  it('listening wins over a sentence she was in the middle of', () => {
    const line = { emotion: 'Excited', t: 1, duration: 3 };
    expect(targetPose(2, null, CENTER, { listening: true, line }).expressions).toEqual({ Listening: 0.7 });
  });
});

describe('mouthGoal', () => {
  it('follows the vowel track from her voice when there is one', () => {
    const shape = { aa: 0, ih: 0, ou: 0.6, ee: 0, oh: 0.1 };
    expect(mouthGoal(shape, 0.2)).toEqual(shape);
  });

  it('opens with loudness alone before her vowels are known', () => {
    expect(mouthGoal(null, 0.06)).toEqual({ aa: mouthOpenness(0.06), ih: 0, ou: 0, ee: 0, oh: 0 });
  });
});

describe('speakingFaces', () => {
  it('swaps emotions that move the mouth for their speaking copies', () => {
    const working = new Set(['Excited', 'Excited__speaking', 'Amused']);
    expect(speakingFaces({ Excited: 0.7, Amused: 0.2 }, working)).toEqual({ Excited__speaking: 0.7, Amused: 0.2 });
  });
});

describe('mouthOpenness', () => {
  it('stays closed for near-silence, opens with loudness, and never gapes', () => {
    expect(mouthOpenness(0)).toBe(0);
    expect(mouthOpenness(0.01)).toBe(0);
    expect(mouthOpenness(0.06)).toBeGreaterThan(0.25);
    expect(mouthOpenness(0.12)).toBeGreaterThan(mouthOpenness(0.06));
    expect(mouthOpenness(1)).toBeLessThanOrEqual(0.85);
  });
});

describe('emphasis nods', () => {
  it('nods a little on a stressed word while talking', () => {
    const line = { emotion: null, t: 1, duration: 3 };
    const calm = targetPose(2, null, CENTER, { line, sinceEmphasis: 5 });
    const stressed = targetPose(2, null, CENTER, { line, sinceEmphasis: 0.2 });
    expect(stressed.bones.head![0]).toBeGreaterThan(calm.bones.head![0] + 0.02);
  });
});

describe('attentionFromPalm', () => {
  it('maps the frame center to looking straight ahead', () => {
    expect(attentionFromPalm({ x: 0.5, y: 0.5 })).toEqual({ x: 0, y: 0 });
  });

  it('maps top-right of the frame to up and right', () => {
    expect(attentionFromPalm({ x: 1, y: 0 })).toEqual({ x: 1, y: 1 });
  });

  it('looks ahead when no hand is visible', () => {
    expect(attentionFromPalm(null)).toEqual({ x: 0, y: 0 });
  });
});

describe('REACTIONS', () => {
  it.each(Object.keys(REACTIONS) as GestureName[])('%s produces finite numbers throughout', (name) => {
    const reaction = REACTIONS[name];
    for (let t = 0; t < reactionLength(reaction.timing); t += 0.05) {
      const m = reactionMoment(reaction.timing, t);
      const bones = { ...(reaction.arms?.(m) ?? {}), ...(reaction.body?.(m) ?? {}) };
      for (const rotation of Object.values(bones)) {
        expect(rotation!.every(Number.isFinite)).toBe(true);
      }
      for (const weight of Object.values(reaction.face(m))) {
        expect(weight).toBeGreaterThanOrEqual(0);
        expect(weight).toBeLessThanOrEqual(1);
      }
    }
  });

  it('winks once, briefly, as the peace sign arrives', () => {
    const peace = { name: 'peace' as const, startedAt: 1, variation: AS_AUTHORED };
    const at = 1 + REACTIONS.peace.winkAt!;
    expect(reactionWink(at - 0.05, peace)).toBe(0);
    expect(reactionWink(at + 0.12, peace)).toBe(1);
    expect(reactionWink(at + WINK_TOTAL_S + 0.01, peace)).toBe(0);
    expect(WINK_TOTAL_S).toBeLessThan(0.5);
    expect(reactionWink(1.5, { name: 'wave', startedAt: 1 })).toBe(0);
  });

  it('looks up when pointing up, then back at you', () => {
    const point = { name: 'point_up' as const, startedAt: 1, variation: AS_AUTHORED };
    expect(reactionGaze(1.7, point)!.y).toBeGreaterThan(0.5);
    expect(reactionGaze(2.6, point)).toBeNull();
    expect(reactionGaze(1.7, null)).toBeNull();
  });
});

/** Just enough of a VRM for the Animator: bones as plain objects, no face. */
function fakeVrm(): VRM {
  const nodes = new Map<string, THREE.Object3D>();
  return {
    meta: { metaVersion: '1' },
    lookAt: null,
    expressionManager: undefined,
    humanoid: {
      getNormalizedBoneNode: (name: string) => {
        if (!nodes.has(name)) nodes.set(name, new THREE.Object3D());
        return nodes.get(name)!;
      },
    },
  } as unknown as VRM;
}

function run(animator: Animator, seconds: number): void {
  for (let t = 0; t < seconds; t += 1 / 60) animator.update(1 / 60);
}

function boneZ(vrm: VRM, name: 'rightUpperArm' | 'leftUpperArm'): number {
  return vrm.humanoid.getNormalizedBoneNode(name)!.rotation.z;
}

describe('Animator', () => {
  it('waits with a high five while your palm stays up, then lowers it when you drop yours', () => {
    const vrm = fakeVrm();
    const animator = new Animator(vrm, new THREE.PerspectiveCamera(), () => 0.5);
    run(animator, 1);
    animator.setHandHeld(true);
    animator.trigger('open_palm');
    run(animator, 3.5); // well past the 1.8 s it lasts on its own
    const raised = REACTIONS.open_palm.arms!(reactionMoment(REACTIONS.open_palm.timing, 1)).rightUpperArm![2];
    expect(boneZ(vrm, 'rightUpperArm')).toBeCloseTo(raised, 1);
    animator.setHandHeld(false);
    run(animator, 1.2);
    expect(boneZ(vrm, 'rightUpperArm')).toBeCloseTo(RELAXED_ARMS.rightUpperArm![2], 1);
  });

  it('gives up on a high five after a few seconds', () => {
    const vrm = fakeVrm();
    const animator = new Animator(vrm, new THREE.PerspectiveCamera(), () => 0.5);
    animator.setHandHeld(true);
    animator.trigger('open_palm');
    run(animator, 2 + REACTIONS.open_palm.holdWhileHeld! + 1);
    expect(boneZ(vrm, 'rightUpperArm')).toBeCloseTo(RELAXED_ARMS.rightUpperArm![2], 1);
  });

  it('mirrors you: a hand on the right of the camera view is answered with her left hand', () => {
    const vrm = fakeVrm();
    const animator = new Animator(vrm, new THREE.PerspectiveCamera(), () => 0.5);
    animator.setAttention({ x: 0.85, y: 0.5 });
    animator.trigger('peace');
    run(animator, 1);
    expect(boneZ(vrm, 'leftUpperArm')).toBeCloseTo(-REACTIONS.peace.arms!(reactionMoment(REACTIONS.peace.timing, 1)).rightUpperArm![2], 1);
    expect(boneZ(vrm, 'rightUpperArm')).toBeCloseTo(RELAXED_ARMS.rightUpperArm![2], 1);
  });

  it('brings a hand to her chin only when her reply takes a moment', () => {
    const vrm = fakeVrm();
    const animator = new Animator(vrm, new THREE.PerspectiveCamera(), () => 0.5);
    animator.setThinking(true);
    run(animator, 0.6);
    expect(boneZ(vrm, 'rightUpperArm')).toBeCloseTo(RELAXED_ARMS.rightUpperArm![2], 1);
    run(animator, 2);
    expect(boneZ(vrm, 'rightUpperArm')).toBeCloseTo(THINKING_ARM.rightUpperArm![2], 1);
    animator.setThinking(false);
    run(animator, 1.5);
    expect(boneZ(vrm, 'rightUpperArm')).toBeCloseTo(RELAXED_ARMS.rightUpperArm![2], 1);
  });

  it('nods on a stressed word announced by her vowel track', () => {
    const nodDepth = (announce: boolean): number => {
      const vrm = fakeVrm();
      const animator = new Animator(vrm, new THREE.PerspectiveCamera(), () => 0.5);
      let told = false;
      animator.setVoiceShape(() => ({ aa: 0.3, ih: 0, ou: 0, ee: 0, oh: 0 }));
      animator.setVoiceStress(() => (announce && !told ? (told = true) : false));
      animator.say('A sentence long enough to be stressed somewhere in the middle.', null, 4);
      run(animator, 1.2); // past the nod that starts every sentence
      told = false;
      let deepest = -Infinity;
      for (let t = 0; t < 0.5; t += 1 / 60) {
        animator.update(1 / 60);
        deepest = Math.max(deepest, vrm.humanoid.getNormalizedBoneNode('head')!.rotation.x);
      }
      return deepest;
    };
    expect(nodDepth(true)).toBeGreaterThan(nodDepth(false) + 0.015);
  });
});

describe('looking at what you show her', () => {
  it('looks toward the object her reply is about, then back', () => {
    const vrm = fakeVrm();
    const animator = new Animator(vrm, new THREE.PerspectiveCamera(), () => 0.5);
    run(animator, 1);
    const before = animator.lookTarget.position.x;
    animator.setFocus({ x: 0.9, y: 0.5 });
    run(animator, 1);
    const focused = animator.lookTarget.position.x;
    expect(focused).toBeGreaterThan(before + 0.2);
    run(animator, FOCUS_S + 1);
    expect(animator.lookTarget.position.x).toBeLessThan(focused - 0.2);
  });

  it('keeps her hands down while she takes a close look', () => {
    const vrm = fakeVrm();
    const animator = new Animator(vrm, new THREE.PerspectiveCamera(), () => 0.5);
    animator.setThinking(true, 'looking');
    run(animator, 3);
    expect(boneZ(vrm, 'rightUpperArm')).toBeCloseTo(RELAXED_ARMS.rightUpperArm![2], 1);
  });
});
