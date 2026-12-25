import { describe, expect, it } from 'vitest';

import type { GestureName } from '../vision/types';
import { attentionFromPalm, idlePose, mouthGoal, mouthOpenness, speakingFaces, targetPose } from './Animator';
import { AS_AUTHORED, ATTENTIVE_FACE, RESTING_FACE, SPOKEN_EMOTION, THINKING_FACE } from './liveliness';
import { REACTIONS } from './reactions';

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

  it('overlays the active reaction on top of idle', () => {
    const pose = targetPose(1.5, { name: 'wave', startedAt: 1 }, CENTER);
    expect(pose.expressions.happy).toBeGreaterThan(0);
    expect(pose.bones.rightUpperArm).not.toEqual(idlePose(1.5).bones.rightUpperArm);
    // Bones the reaction does not mention keep their idle values.
    expect(pose.bones.leftUpperArm).toEqual(idlePose(1.5).bones.leftUpperArm);
  });

  it('returns to idle once the reaction has finished', () => {
    const pose = targetPose(10, { name: 'wave', startedAt: 1 }, CENTER);
    expect(pose.expressions).toEqual(RESTING_FACE);
  });

  it('drops the resting face during a reaction', () => {
    const pose = targetPose(1.5, { name: 'thumbs_down', startedAt: 1 }, CENTER);
    expect(pose.expressions.Amused).toBeUndefined();
    expect(pose.expressions.sad).toBeGreaterThan(0);
  });

  it('moves the head before the body', () => {
    // 0.05 s in: the head has its reaction pose, the arms are still idle.
    const pose = targetPose(1.05, { name: 'wave', startedAt: 1, variation: AS_AUTHORED }, CENTER);
    expect(pose.bones.head).toEqual(REACTIONS.wave.pose(0.05).bones.head);
    expect(pose.bones.rightUpperArm).toEqual(idlePose(1.05).bones.rightUpperArm);
    const later = targetPose(1.5, { name: 'wave', startedAt: 1, variation: AS_AUTHORED }, CENTER);
    expect(later.bones.rightUpperArm).toEqual(REACTIONS.wave.pose(0.5 - 0.09).bones.rightUpperArm);
  });

  it('softens emotions but keeps mouth shapes when varied', () => {
    const soft = { speed: 1, intensity: 0.5, amplitude: 1 };
    const pose = targetPose(1.5, { name: 'wave', startedAt: 1, variation: soft }, CENTER);
    const authored = REACTIONS.wave.pose(0.5).expressions;
    expect(pose.expressions.happy).toBeCloseTo(authored.happy * 0.5);
    expect(pose.expressions.aa).toBeCloseTo(authored.aa);
  });

  it('plays a faster take for a shorter time', () => {
    const fast = { speed: 1.1, intensity: 1, amplitude: 1 };
    const end = 1 + REACTIONS.wave.duration / 1.1;
    expect(targetPose(end - 0.01, { name: 'wave', startedAt: 1, variation: fast }, CENTER).expressions.happy).toBeGreaterThan(0);
    expect(targetPose(end + 0.01, { name: 'wave', startedAt: 1, variation: fast }, CENTER).expressions).toEqual(RESTING_FACE);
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
    const pose = targetPose(1.5, { name: 'wave', startedAt: 1 }, CENTER, { line: { emotion: 'Curious', t: 0.2, duration: 2 } });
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
    for (let t = 0; t < reaction.duration; t += 0.1) {
      const frame = reaction.pose(t);
      for (const rotation of Object.values(frame.bones)) {
        expect(rotation!.every(Number.isFinite)).toBe(true);
      }
      for (const weight of Object.values(frame.expressions)) {
        expect(weight).toBeGreaterThanOrEqual(0);
        expect(weight).toBeLessThanOrEqual(1);
      }
    }
  });
});
