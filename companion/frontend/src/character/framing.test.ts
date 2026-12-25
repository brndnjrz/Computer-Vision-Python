import { describe, expect, it } from 'vitest';

import { type BodyHeights, fitDistance, framingBox } from './framing';

// Roughly the shape of a 1.6 m anime model.
const body: BodyHeights = { head: 1.4, chest: 1.15, hips: 0.85, feet: 0.05 };

describe('framingBox', () => {
  it('keeps the top of her head and hair in every mode', () => {
    for (const mode of ['face', 'upper', 'full'] as const) {
      const box = framingBox(body, mode);
      expect(box.centerY + box.height / 2).toBeGreaterThan(body.head + 0.15);
    }
  });

  it('shows more of her body as the mode widens', () => {
    const face = framingBox(body, 'face');
    const upper = framingBox(body, 'upper');
    const full = framingBox(body, 'full');
    expect(face.height).toBeLessThan(upper.height);
    expect(upper.height).toBeLessThan(full.height);
    expect(upper.centerY - upper.height / 2).toBeLessThan(body.hips);
    expect(full.centerY - full.height / 2).toBeLessThan(body.feet);
  });
});

describe('fitDistance', () => {
  it('moves the camera back for taller boxes', () => {
    const near = fitDistance({ centerY: 1, height: 0.5, width: 0.4 }, 30, 1.5);
    const far = fitDistance({ centerY: 1, height: 1.5, width: 0.4 }, 30, 1.5);
    expect(far).toBeGreaterThan(near);
  });

  it('moves the camera back in a narrow window so raised arms still fit', () => {
    const box = { centerY: 1, height: 1, width: 1 };
    expect(fitDistance(box, 30, 0.5)).toBeGreaterThan(fitDistance(box, 30, 2));
  });
});
