import { describe, expect, it } from 'vitest';

import { handPose, type HandShape } from './hands';
import { CONFIDENT_ARM, idlePose, RELAXED_ARMS, THINKING_ARM } from './idle';
import { blendBones, curveBones, mirrorBones } from './pose';

describe('idlePose', () => {
  it('rests in the relaxed, asymmetric stance', () => {
    const bones = idlePose(0).bones;
    // One hand rests at her waist (elbow well bent), the other hangs with a soft elbow.
    expect(Math.abs(bones.leftLowerArm![1])).toBeGreaterThan(1.2);
    expect(Math.abs(bones.rightLowerArm![1])).toBeLessThan(0.5);
    expect(bones.rightIndexIntermediate![2]).toBeGreaterThan(0.2); // fingers gently curled
  });

  it('breathes about every 5 seconds', () => {
    // The breathing rate wanders a little, so count chest peaks over a minute instead of one cycle.
    let peaks = 0;
    let previous = idlePose(0).bones.chest![0];
    let rising = false;
    for (let t = 0.05; t < 60; t += 0.05) {
      const value = idlePose(t).bones.chest![0];
      if (rising && value < previous) peaks += 1;
      rising = value > previous;
      previous = value;
    }
    expect(peaks).toBeGreaterThanOrEqual(10);
    expect(peaks).toBeLessThanOrEqual(15);
  });

  it('shifts her weight from the hips while her legs stay planted and her spine balances', () => {
    const bones = idlePose(3, { weight: 1 }).bones;
    expect(bones.hips![2]).toBeGreaterThan(0.03);
    expect(bones.hips![2] + bones.leftUpperLeg![2]).toBeCloseTo(0);
    expect(bones.spine![2]).toBeLessThan(0);
  });

  it('blends into the hand-on-hip and thinking stances', () => {
    const close = (a: readonly number[], b: readonly number[]) => a.forEach((v, i) => expect(v).toBeCloseTo(b[i], 6));
    close(idlePose(3, { confident: 1 }).bones.rightUpperArm!, CONFIDENT_ARM.rightUpperArm!);
    close(idlePose(3, { thinking: 1 }).bones.rightLowerArm!, THINKING_ARM.rightLowerArm!);
    // Only the arm that moves: her other hand stays at her waist.
    expect(idlePose(3, { thinking: 1 }).bones.leftLowerArm).toEqual(RELAXED_ARMS.leftLowerArm);
  });
});

describe('hands', () => {
  it.each(['relaxed', 'open', 'peace', 'fist', 'thumbsUp', 'point', 'love', 'thinking'] as HandShape[])(
    '%s only moves finger bones, with finite numbers',
    (shape) => {
      for (const [name, rotation] of Object.entries(handPose(shape))) {
        expect(name).toMatch(/^right(Thumb|Index|Middle|Ring|Little)(Proximal|Intermediate|Distal)$/);
        expect(rotation!.every(Number.isFinite)).toBe(true);
      }
    },
  );

  it('makes a peace sign: index and middle straight, ring and little curled, thumb tucked', () => {
    const peace = handPose('peace');
    expect(peace.rightIndexIntermediate![2]).toBe(0);
    expect(peace.rightMiddleIntermediate![2]).toBe(0);
    expect(peace.rightRingIntermediate![2]).toBeGreaterThan(1);
    expect(peace.rightLittleIntermediate![2]).toBeGreaterThan(1);
    expect(peace.rightThumbProximal![1]).toBeLessThan(-1);
  });

  it('mirrors a shape onto the left hand', () => {
    expect(handPose('fist', 'left').leftIndexProximal).toEqual([0, -0, -1.4]);
  });
});

describe('pose helpers', () => {
  it('mirrors left and right, reversing turns and tilts', () => {
    expect(mirrorBones({ rightUpperArm: [0.1, 0.2, 0.3], head: [0.1, 0.2, 0.3] })).toEqual({
      leftUpperArm: [0.1, -0.2, -0.3],
      head: [0.1, -0.2, -0.3],
    });
  });

  it('blends only the bones it is given', () => {
    const base = { head: [0, 0, 0] as const, spine: [1, 1, 1] as const };
    expect(blendBones(base, { head: [1, 0, 0] }, 0.5)).toEqual({ head: [0.5, 0, 0], spine: [1, 1, 1] });
    expect(blendBones(base, { head: [1, 0, 0] }, 0)).toBe(base);
  });

  it('curves the path through the bulge but starts and ends in the same place', () => {
    const base = { rightLowerArm: [0, 0, 0] as const };
    const over = { rightLowerArm: [0, 0, -2] as const };
    const bulge = { rightLowerArm: [0, 2, 0] as const };
    expect(curveBones(base, over, bulge, 1).rightLowerArm).toEqual([0, 0, -2]);
    expect(curveBones(base, over, bulge, 0)).toBe(base);
    const mid = curveBones(base, over, bulge, 0.5).rightLowerArm!;
    expect(mid[1]).toBeCloseTo(1); // half the bulge, halfway
    expect(mid[2]).toBeCloseTo(-1);
  });
});
