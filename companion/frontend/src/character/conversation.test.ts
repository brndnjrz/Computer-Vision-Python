import { describe, expect, it } from 'vitest';

import { readingTime, SpeechQueue, thinkingGaze } from './conversation';

describe('readingTime', () => {
  it('is longer for longer sentences, within limits', () => {
    expect(readingTime('Hi!')).toBe(1.2);
    expect(readingTime('a'.repeat(70))).toBeCloseTo(5);
    expect(readingTime('a'.repeat(1000))).toBe(7);
  });
});

describe('SpeechQueue', () => {
  it('plays sentences one after another, back to back', () => {
    const queue = new SpeechQueue();
    queue.add('Excited', 2);
    queue.add('Curious', 1.5);
    expect(queue.update(10)).toEqual({ emotion: 'Excited', t: 0, duration: 2, tone: null });
    expect(queue.update(11.5)?.emotion).toBe('Excited');
    const second = queue.update(12.5);
    expect(second?.emotion).toBe('Curious');
    expect(second?.t).toBeCloseTo(0.5); // started exactly when the first ended, at 12
    expect(queue.update(14)).toBeNull();
    expect(queue.active).toBe(false);
  });

  it('starts a sentence that arrives after a pause right away', () => {
    const queue = new SpeechQueue();
    expect(queue.update(5)).toBeNull();
    queue.add(null, 1.2);
    expect(queue.update(6)).toEqual({ emotion: null, t: 0, duration: 1.2, tone: null });
  });

  it('clear stops everything', () => {
    const queue = new SpeechQueue();
    queue.add('Amused', 2);
    queue.update(0);
    queue.clear();
    expect(queue.update(0.5)).toBeNull();
  });
});

describe('thinkingGaze', () => {
  it('looks up and to one side', () => {
    for (const r of [0.1, 0.9]) {
      const gaze = thinkingGaze(() => r);
      expect(gaze.y).toBeGreaterThan(0.3);
      expect(Math.abs(gaze.x)).toBeGreaterThan(0.3);
    }
  });
});
