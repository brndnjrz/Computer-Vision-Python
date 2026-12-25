import { describe, expect, it } from 'vitest';

import type { GestureName } from '../vision/types';
import { attentionFromPalm, idlePose, targetPose } from './Animator';
import { REACTIONS } from './reactions';

const CENTER = { x: 0, y: 0 };

describe('targetPose', () => {
  it('is the idle pose when no reaction is active', () => {
    const pose = targetPose(1, null, CENTER);
    expect(pose.bones.rightUpperArm).toEqual(idlePose(1).bones.rightUpperArm);
    expect(pose.expressions).toEqual({});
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
    expect(pose.expressions).toEqual({});
  });

  it('turns the head toward the hand', () => {
    const right = targetPose(1, null, { x: 1, y: 0 });
    const left = targetPose(1, null, { x: -1, y: 0 });
    expect(right.bones.head![1]).toBeGreaterThan(0);
    expect(left.bones.head![1]).toBeLessThan(0);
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
