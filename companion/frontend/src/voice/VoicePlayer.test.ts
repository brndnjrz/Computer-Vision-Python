import { describe, expect, it } from 'vitest';

import { mouthAt } from './VoicePlayer';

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
