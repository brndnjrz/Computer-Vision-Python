import { describe, expect, it } from 'vitest';

import { STANDBY_FACE, THINKING_STYLES, targetPose } from './Animator';
import { thinkingGaze } from './conversation';
import { RESTING_FACE, THINKING_FACE } from './liveliness';

const CENTER = { x: 0, y: 0 };
const half = () => 0.5;

describe('thinking by what she is really doing', () => {
  it('looks up to remember, down to work something out, aside to weigh an opinion', () => {
    expect(thinkingGaze(half, 'recalling').y).toBeGreaterThan(0.5);
    expect(thinkingGaze(half, 'analyzing').y).toBeLessThan(0);
    expect(Math.abs(thinkingGaze(half, 'considering').y)).toBeLessThan(0.2);
    expect(Math.abs(thinkingGaze(half, 'considering').x)).toBeGreaterThan(0.4);
  });

  it('shows the face for each kind of thinking, and the usual one otherwise', () => {
    expect(targetPose(1, null, CENTER, { thinking: true, thinkingMode: 'analyzing' }).expressions).toEqual(
      THINKING_STYLES.analyzing.face,
    );
    expect(targetPose(1, null, CENTER, { thinking: true }).expressions).toEqual(THINKING_FACE);
  });

  it('tilts her head when weighing an opinion', () => {
    const plain = targetPose(1, null, CENTER, { thinking: true }).bones.head![2];
    const weighing = targetPose(1, null, CENTER, { thinking: true, thinkingMode: 'considering' }).bones.head![2];
    expect(weighing).toBeGreaterThan(plain);
  });
});

describe('sentence tones', () => {
  const line = (tone: 'unsure' | 'solved' | null, t: number) => ({ emotion: 'Confident', t, duration: 3, tone });

  it('unsure: head tilted and a curious brow through the sentence, easing in and out', () => {
    const plain = targetPose(1, null, CENTER, { line: line(null, 1.5) });
    const unsure = targetPose(1, null, CENTER, { line: line('unsure', 1.5) });
    expect(unsure.bones.head![2] - plain.bones.head![2]).toBeCloseTo(0.08, 3);
    expect(unsure.expressions.Curious).toBeCloseTo(0.4, 3);
    expect(targetPose(1, null, CENTER, { line: line('unsure', 0) }).expressions.Curious ?? 0).toBe(0);
  });

  it('solved: a small smile and a firmer nod as the sentence starts', () => {
    const plain = targetPose(1, null, CENTER, { line: line(null, 0.2) });
    const solved = targetPose(1, null, CENTER, { line: line('solved', 0.7) });
    expect(solved.expressions.happy).toBeGreaterThan(0.3);
    expect(targetPose(1, null, CENTER, { line: line('solved', 0.2) }).bones.head![0]).toBeGreaterThan(plain.bones.head![0]);
    expect(targetPose(1, null, CENTER, { line: line('solved', 2) }).expressions.happy ?? 0).toBe(0);
  });
});

describe('standby', () => {
  it('rests with a calm face and her head a little lowered', () => {
    const engaged = targetPose(1, null, CENTER);
    const resting = targetPose(1, null, CENTER, { standby: true });
    expect(resting.expressions).toEqual(STANDBY_FACE);
    expect(engaged.expressions).toEqual(RESTING_FACE);
    expect(resting.bones.head![0]).toBeGreaterThan(engaged.bones.head![0]);
  });

  it('wakes for a reply: talking wins over standby', () => {
    const pose = targetPose(1, null, CENTER, { standby: true, line: { emotion: 'Amused', t: 1, duration: 2 } });
    expect(pose.expressions.Amused).toBeGreaterThan(0.5);
  });
});

describe('taking a close look', () => {
  it('looks at the camera, a touch low, with an intent face', () => {
    const gaze = thinkingGaze(half, 'looking');
    expect(gaze.x).toBe(0);
    expect(gaze.y).toBeLessThan(0);
    expect(targetPose(1, null, CENTER, { thinking: true, thinkingMode: 'looking' }).expressions).toEqual(
      THINKING_STYLES.looking.face,
    );
  });
});
