import { describe, expect, it } from 'vitest';

import { DETECTOR, rms, SpeechDetector } from './speechDetector';

const BLOCK_S = 0.02;

/** Feed `seconds` of audio at one loudness; returns the events that came out. */
function play(detector: SpeechDetector, level: number, seconds: number, her = 0): string[] {
  const events: string[] = [];
  for (let t = 0; t < seconds - 1e-9; t += BLOCK_S) {
    const event = detector.feed(level, BLOCK_S, her);
    if (event) events.push(event);
  }
  return events;
}

describe('SpeechDetector', () => {
  it('notices you start and stop talking', () => {
    const detector = new SpeechDetector();
    expect(play(detector, 0.003, 1)).toEqual([]); // quiet room
    expect(play(detector, 0.08, 1)).toEqual(['start']);
    expect(detector.isTalking).toBe(true);
    expect(play(detector, 0.003, 0.5)).toEqual([]); // a pause between words
    expect(play(detector, 0.08, 0.5)).toEqual([]);
    expect(play(detector, 0.003, 1)).toEqual(['end']);
    expect(detector.isTalking).toBe(false);
  });

  it('ignores a click too short to be speech', () => {
    const detector = new SpeechDetector();
    play(detector, 0.003, 1);
    expect(play(detector, 0.2, 0.1)).toEqual([]);
  });

  it('calls a short burst a discard, not words', () => {
    const detector = new SpeechDetector();
    play(detector, 0.003, 1);
    expect([...play(detector, 0.1, 0.2), ...play(detector, 0.003, 1)]).toEqual(['start', 'discard']);
  });

  it('learns a noisy room, so the fan alone is not you', () => {
    const detector = new SpeechDetector();
    expect(play(detector, 0.02, 8)).toEqual([]); // steady background noise from the start
    expect(detector.threshold()).toBeGreaterThan(0.05);
    expect(play(detector, 0.15, 0.5)).toEqual(['start']); // clearly louder speech still counts
  });

  it('a fan that switches on later ends up as background, not an endless turn', () => {
    const detector = new SpeechDetector();
    play(detector, 0.003, 1);
    const events = play(detector, 0.03, 8);
    // It counts as a turn at first (the backend then finds no words in it), and is background
    // within a few seconds, long before the 30 s limit.
    expect(events).toHaveLength(2);
    expect(events[0]).toBe('start');
    expect(detector.isTalking).toBe(false);
    expect(play(detector, 0.03, 5)).toEqual([]);
  });

  it('her own voice coming back through the speakers does not count as you', () => {
    const detector = new SpeechDetector();
    play(detector, 0.003, 1);
    // The microphone hears her at about half her playback loudness: below the echo threshold.
    expect(play(detector, 0.05, 3, 0.15)).toEqual([]);
  });

  it('you can still talk over her, if you are clearly louder for a moment', () => {
    const detector = new SpeechDetector();
    play(detector, 0.003, 1);
    expect(play(detector, 0.2, 0.25, 0.15)).toEqual([]); // too brief to cut her off
    expect(play(detector, 0.2, 0.3, 0.15)).toEqual(['start']);
  });

  it('with headphones it learns there is no echo, so interrupting her gets easy', () => {
    const detector = new SpeechDetector();
    play(detector, 0.003, 1);
    play(detector, 0.003, 6, 0.15); // she talks; the microphone hears nothing of her
    expect(detector.echoGain).toBeLessThan(0.1);
    expect(play(detector, 0.06, 0.5, 0.15)).toEqual(['start']); // an ordinary voice cuts in
  });

  it('with loud speakers it learns the strong echo, so her voice never cuts her off', () => {
    const detector = new SpeechDetector();
    play(detector, 0.003, 1);
    expect(play(detector, 0.15, 6, 0.15)).toEqual([]); // the microphone hears her at full strength
    expect(detector.echoGain).toBeGreaterThan(0.8);
  });

  it('does not learn her voice as background noise', () => {
    const detector = new SpeechDetector();
    play(detector, 0.003, 1);
    const before = detector.noiseFloor;
    play(detector, 0.05, 5, 0.15);
    expect(detector.noiseFloor).toBeCloseTo(before, 5);
  });

  it('sends a very long turn after the limit', () => {
    const detector = new SpeechDetector();
    play(detector, 0.003, 1);
    const events: string[] = [];
    // Natural speech: words with short gaps, for longer than the limit.
    for (let t = 0; t < DETECTOR.maxSeconds + 1; t += 0.4) {
      events.push(...play(detector, 0.1, 0.3), ...play(detector, 0.003, 0.1));
    }
    expect(events.slice(0, 2)).toEqual(['start', 'end']);
  });
});

describe('rms', () => {
  it('measures loudness', () => {
    expect(rms(new Float32Array([0.5, -0.5, 0.5, -0.5]))).toBeCloseTo(0.5);
    expect(rms(new Float32Array(0))).toBe(0);
  });
});
