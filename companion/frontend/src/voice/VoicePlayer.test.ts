import { describe, expect, it, vi } from 'vitest';

import { mouthAt, stressPoints, VoicePlayer } from './VoicePlayer';

const track = { fps: 50, rows: [[0, 0, 0, 0, 0], [100, 0, 0, 0, 0], [0, 0, 80, 0, 0]] };

describe('mouthAt', () => {
  it('reads the frame for that moment of the sentence', () => {
    expect(mouthAt(track, 0.02)).toEqual({ aa: 1, ih: 0, ou: 0, ee: 0, oh: 0 });
  });

  it('blends between frames so the mouth moves smoothly', () => {
    const halfway = mouthAt(track, 0.03);
    expect(halfway.aa).toBeCloseTo(0.5);
    expect(halfway.ou).toBeCloseTo(0.4);
  });

  it('is closed before and after the sentence', () => {
    expect(mouthAt(track, -0.1)).toEqual({ aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 });
    expect(mouthAt(track, 5)).toEqual({ aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 });
  });
});

describe('stressPoints', () => {
  const FPS = 50;
  /** A sentence of syllables: mouth opening `open` (0-1) for each 0.2 s, as an "aa" track. */
  function syllables(open: number[]) {
    const rows: number[][] = [];
    for (const o of open) {
      for (let i = 0; i < 10; i += 1) rows.push([Math.round(o * 100 * Math.sin((i / 10) * Math.PI)), 0, 0, 0, 0]);
    }
    return { rows, fps: FPS };
  }

  it('finds the syllables that open clearly wider than the rest', () => {
    const track = syllables([0.3, 0.3, 0.3, 0.3, 0.75, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.8, 0.3, 0.3]);
    const points = stressPoints(track);
    expect(points).toHaveLength(2);
    expect(points[0]).toBeCloseTo(0.9, 1); // the middle of syllable 5
    expect(points[1]).toBeCloseTo(2.3, 1);
  });

  it('finds nothing in even speech or silence, and skips the very start', () => {
    expect(stressPoints(syllables([0.4, 0.4, 0.4, 0.4, 0.4, 0.4]))).toEqual([]);
    expect(stressPoints({ rows: [[0, 0, 0, 0, 0]], fps: FPS })).toEqual([]);
    expect(stressPoints(syllables([0.9, 0.3, 0.3, 0.3, 0.3]))).toEqual([]);
  });

  it('keeps stresses at least 0.7 s apart', () => {
    const points = stressPoints(syllables([0.3, 0.3, 0.3, 0.8, 0.3, 0.8, 0.3, 0.3, 0.3, 0.3]));
    expect(points).toHaveLength(1);
  });
});

/** Just enough of the Web Audio API for the player: sources end when the test says so. */
class FakeSource {
  buffer: { duration: number } | null = null;
  onended: (() => void) | null = null;
  connect(): void {}
  start(): void {
    FakeContext.started.push(this);
  }
  stop(): void {}
}

class FakeContext {
  static started: FakeSource[] = [];
  state = 'running';
  currentTime = 0;
  outputLatency = 0;
  destination = {};
  createAnalyser() {
    return { fftSize: 1024, connect() {}, getFloatTimeDomainData() {} };
  }
  createBufferSource() {
    return new FakeSource();
  }
  async decodeAudioData() {
    return { duration: 1 };
  }
  async resume() {}
}

describe('VoicePlayer.hold', () => {
  it('finishes the sentence she is on, waits, then carries on when released', async () => {
    vi.stubGlobal('AudioContext', FakeContext);
    FakeContext.started = [];
    const player = new VoicePlayer();
    const starts: number[] = [];
    await player.enqueue(0, 'AAAA', () => starts.push(0));
    await player.enqueue(1, 'AAAA', () => starts.push(1));
    expect(starts).toEqual([0]);

    player.hold(true);
    FakeContext.started[0].onended!(); // sentence 0 ends while you are looking away
    expect(starts).toEqual([0]);
    expect(player.playing()).toBe(true); // she still has something to say

    player.hold(false);
    expect(starts).toEqual([0, 1]);
    vi.unstubAllGlobals();
  });
});
