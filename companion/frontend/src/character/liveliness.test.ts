import { describe, expect, it } from 'vitest';

import {
  BLINK_CLOSE_S,
  BLINK_TOTAL_S,
  Blinker,
  blinkCurve,
  drift,
  Gaze,
  IDLE_ACTIONS,
  type IdleActionName,
  IdleScheduler,
  pickVariation,
  type Random,
  scaleEmotions,
  WeightShift,
} from './liveliness';

/** Plays back the given numbers in a loop, so random choices are predictable. */
function sequence(...values: number[]): Random {
  let i = 0;
  return () => values[i++ % values.length];
}

const FRAME = 1 / 60;

describe('drift', () => {
  it('stays within -1..1 and changes smoothly', () => {
    let previous = drift(0, 3);
    for (let t = FRAME; t < 200; t += FRAME) {
      const value = drift(t, 3);
      expect(Math.abs(value)).toBeLessThanOrEqual(1);
      expect(Math.abs(value - previous)).toBeLessThan(0.1);
      previous = value;
    }
  });
});

describe('blinkCurve', () => {
  it('closes fully, faster than it opens', () => {
    expect(blinkCurve(0)).toBe(0);
    expect(blinkCurve(BLINK_CLOSE_S + 0.01)).toBe(1);
    expect(blinkCurve(BLINK_TOTAL_S)).toBe(0);
    const closing = BLINK_CLOSE_S;
    const opening = BLINK_TOTAL_S - BLINK_CLOSE_S;
    expect(opening).toBeGreaterThan(closing * 2);
  });
});

describe('Blinker', () => {
  function blinkStarts(blinker: Blinker, seconds: number): number[] {
    const starts: number[] = [];
    let previous = 0;
    for (let t = 0; t < seconds; t += FRAME) {
      const weight = blinker.update(t);
      if (weight > 0 && previous === 0) starts.push(t);
      previous = weight;
    }
    return starts;
  }

  it('blinks at irregular intervals, about every 4 seconds', () => {
    let seed = 1;
    const random = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    const starts = blinkStarts(new Blinker(random), 600);
    const gaps = starts.slice(1).map((t, i) => t - starts[i]);
    const mean = gaps.reduce((a, b) => a + b, 0) / gaps.length;
    expect(mean).toBeGreaterThan(2.5);
    expect(mean).toBeLessThan(5.5);
    expect(new Set(gaps.map((g) => g.toFixed(1))).size).toBeGreaterThan(10);
  });

  it('sometimes blinks twice in quick succession', () => {
    // First random sets the start time; 0.05 < double-blink chance makes the first blink a double.
    const starts = blinkStarts(new Blinker(sequence(0, 0.05, 0.5)), 3);
    expect(starts[1] - starts[0]).toBeLessThan(BLINK_TOTAL_S + 0.15);
  });

  it('blinks soon after a request, but not right after another blink', () => {
    // 0.9: first blink not before 2.3 s. 0.1: the request is accepted. 0.5: not a double blink.
    const blinker = new Blinker(sequence(0.9, 0.1, 0.5, 0.5));
    for (let t = 0; t < 1; t += FRAME) expect(blinker.update(t)).toBe(0);
    blinker.request(1);
    blinker.update(1 + FRAME); // the blink starts on this frame, lid still open
    expect(blinker.update(1 + 2 * FRAME)).toBeGreaterThan(0);
    blinker.request(1.2); // too soon after the last blink
    for (let t = 1 + 3 * FRAME; t < 1.6; t += FRAME) {
      if (t > 1 + BLINK_TOTAL_S + FRAME) expect(blinker.update(t)).toBe(0);
      else blinker.update(t);
    }
  });
});

describe('Gaze', () => {
  it('jumps to a new target quickly instead of gliding', () => {
    const gaze = new Gaze(sequence(0.5));
    let jumps = 0;
    for (let t = 0; t < 1; t += FRAME) gaze.update(t, FRAME, { x: 0, y: 0 }, true);
    let out = gaze.update(1, FRAME, { x: 0.8, y: 0 }, true, () => (jumps += 1));
    for (let i = 0; i < 6; i += 1) out = gaze.update(1 + (i + 1) * FRAME, FRAME, { x: 0.8, y: 0 }, true);
    expect(jumps).toBe(1);
    expect(out.eyes.x).toBeGreaterThan(0.7); // eyes are there within 0.1 s
    expect(out.head.x).toBeLessThan(out.eyes.x); // the head lags behind
  });

  it('glances away now and then when nothing is in view, then looks back', () => {
    const gaze = new Gaze(sequence(0.3, 0.7, 0.2, 0.9));
    let maxAway = 0;
    let last = { x: 0, y: 0 };
    for (let t = 0; t < 30; t += FRAME) {
      last = gaze.update(t, FRAME, { x: 0, y: 0 }, false).eyes;
      maxAway = Math.max(maxAway, Math.abs(last.x));
    }
    expect(maxAway).toBeGreaterThan(0.3);
    expect(Math.abs(last.x)).toBeLessThan(maxAway);
  });

  it('holds a look-away until released, then comes back', () => {
    const gaze = new Gaze(sequence(0.5));
    gaze.setHold({ x: 0.5, y: 0.45 });
    let out = gaze.update(0, FRAME, { x: 0, y: 0 }, false);
    for (let t = FRAME; t < 2; t += FRAME) out = gaze.update(t, FRAME, { x: 0, y: 0 }, false);
    expect(out.eyes.x).toBeGreaterThan(0.4);
    expect(out.head.x).toBeGreaterThan(0.15);
    expect(out.head.x).toBeLessThan(out.eyes.x);
    gaze.setHold(null);
    for (let t = 2; t < 4; t += FRAME) out = gaze.update(t, FRAME, { x: 0, y: 0 }, true);
    expect(Math.abs(out.eyes.x)).toBeLessThan(0.05);
  });

  it('keeps tiny fixation jitter while watching a hand', () => {
    const gaze = new Gaze(sequence(0.1, 0.9, 0.4, 0.7));
    for (let t = 0; t < 10; t += FRAME) {
      const { eyes } = gaze.update(t, FRAME, { x: 0.2, y: 0.1 }, true);
      if (t > 1) {
        expect(Math.abs(eyes.x - 0.2)).toBeLessThan(0.05);
        expect(Math.abs(eyes.y - 0.1)).toBeLessThan(0.05);
      }
    }
  });
});

describe('IdleScheduler', () => {
  it('plays an idle action when nothing else is going on, never the same one twice in a row', () => {
    const scheduler = new IdleScheduler(sequence(0, 0.6, 0.2));
    const played: IdleActionName[] = [];
    for (let t = 0; t < 120; t += FRAME) {
      const action = scheduler.update(t, false);
      if (action?.t === 0) played.push(action.name);
    }
    expect(played.length).toBeGreaterThan(3);
    for (let i = 1; i < played.length; i += 1) expect(played[i]).not.toBe(played[i - 1]);
  });

  it('waits while she is busy', () => {
    const scheduler = new IdleScheduler(sequence(0));
    for (let t = 0; t < 60; t += FRAME) expect(scheduler.update(t, true)).toBeNull();
  });

  it.each(Object.keys(IDLE_ACTIONS) as IdleActionName[])('%s starts and ends at rest', (name) => {
    const action = IDLE_ACTIONS[name];
    for (const t of [0, action.duration]) {
      const frame = action.pose(t);
      for (const rotation of Object.values(frame.bones)) {
        for (const v of rotation!) expect(Math.abs(v)).toBeLessThan(1e-6);
      }
      for (const weight of Object.values(frame.expressions)) expect(weight).toBeLessThan(1e-6);
    }
  });
});

describe('WeightShift', () => {
  it('shifts every 8-15 seconds, slowly, and stays within one leg either way', () => {
    let r = 0;
    const shift = new WeightShift(() => ((r = (r * 9301 + 49297) % 233280) / 233280));
    const changes: number[] = [];
    let previous = shift.update(0);
    let moving = false;
    for (let t = FRAME; t < 120; t += FRAME) {
      const value = shift.update(t);
      expect(Math.abs(value)).toBeLessThanOrEqual(1);
      expect(Math.abs(value - previous)).toBeLessThan(0.035); // never a jump
      const nowMoving = Math.abs(value - previous) > 1e-6;
      if (nowMoving && !moving) changes.push(t);
      moving = nowMoving;
      previous = value;
    }
    const gaps = changes.slice(1).map((t, i) => t - changes[i]);
    expect(gaps.length).toBeGreaterThan(5);
    for (const gap of gaps.slice(1)) {
      expect(gap).toBeGreaterThanOrEqual(7.9);
      expect(gap).toBeLessThanOrEqual(15.1);
    }
  });
});

describe('variation', () => {
  it('stays close to the authored reaction', () => {
    for (const r of [0, 0.5, 0.999]) {
      const v = pickVariation(() => r);
      expect(v.speed).toBeGreaterThanOrEqual(0.9);
      expect(v.speed).toBeLessThanOrEqual(1.1);
      expect(v.intensity).toBeLessThanOrEqual(0.9);
      expect(v.amplitude).toBeGreaterThanOrEqual(0.85);
    }
  });

  it('scales emotions only', () => {
    expect(scaleEmotions({ happy: 1, aa: 0.3 }, 0.5)).toEqual({ happy: 0.5, aa: 0.3 });
  });
});
