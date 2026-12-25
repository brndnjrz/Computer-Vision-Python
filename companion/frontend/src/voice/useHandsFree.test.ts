import { act, renderHook } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import type { MicSource } from './MicStream';
import { useHandsFree } from './useHandsFree';

const RATE = 48000;
const BLOCK = 960; // 20 ms

/** A microphone the test speaks into. */
class FakeMic implements MicSource {
  onBlock: ((samples: Float32Array, rate: number) => void) | null = null;
  fail: Error | null = null;
  stopped = 0;
  async start(onBlock: (samples: Float32Array, rate: number) => void): Promise<void> {
    if (this.fail) throw this.fail;
    this.onBlock = onBlock;
  }
  stop(): void {
    this.stopped += 1;
    this.onBlock = null;
  }
  /** `seconds` of a tone at loudness about `level`. */
  speak(level: number, seconds: number): void {
    const amplitude = level * Math.SQRT2;
    for (let n = 0; n < (seconds * RATE) / BLOCK; n++) {
      const block = new Float32Array(BLOCK).map((_, i) => amplitude * Math.sin((2 * Math.PI * 220 * i) / RATE));
      this.onBlock?.(block, RATE);
    }
  }
}

function setup(herLevel = 0) {
  const mic = new FakeMic();
  const onSpeechStart = vi.fn();
  const onUtterance = vi.fn();
  const onDiscard = vi.fn();
  const hook = renderHook(
    ({ enabled }) => useHandsFree({ mic, enabled, herLevel: () => herLevel, onSpeechStart, onUtterance, onDiscard }),
    { initialProps: { enabled: true } },
  );
  return { mic, onSpeechStart, onUtterance, onDiscard, hook };
}

const flush = () => act(async () => undefined);

describe('useHandsFree', () => {
  it('hears you, then sends what you said as a 16 kHz WAV including your first word', async () => {
    const { mic, onSpeechStart, onUtterance, hook } = setup();
    await flush();
    expect(hook.result.current.state).toBe('waiting');
    act(() => mic.speak(0.002, 1));
    act(() => mic.speak(0.1, 1));
    expect(onSpeechStart).toHaveBeenCalledTimes(1);
    expect(hook.result.current.state).toBe('hearing');
    act(() => mic.speak(0.002, 1));
    expect(onUtterance).toHaveBeenCalledTimes(1);
    const recording = onUtterance.mock.calls[0][0];
    expect(recording.mime).toBe('audio/wav');
    expect(atob(recording.base64).slice(0, 4)).toBe('RIFF');
    // 1 s of speech + 0.8 s of trailing quiet, plus the pre-roll before she noticed you.
    expect(recording.seconds).toBeGreaterThan(1.8);
    expect(recording.seconds).toBeLessThan(2.6);
    expect(hook.result.current.state).toBe('waiting');
  });

  it('a short knock is discarded, not sent', async () => {
    const { mic, onUtterance, onDiscard } = setup();
    await flush();
    act(() => mic.speak(0.002, 1));
    act(() => mic.speak(0.2, 0.22));
    act(() => mic.speak(0.002, 1));
    expect(onUtterance).not.toHaveBeenCalled();
    expect(onDiscard).toHaveBeenCalledTimes(1);
  });

  it('her voice through the speakers does not trigger it', async () => {
    const { mic, onSpeechStart } = setup(0.15);
    await flush();
    act(() => mic.speak(0.05, 2));
    expect(onSpeechStart).not.toHaveBeenCalled();
  });

  it('turning it off closes the microphone', async () => {
    const { mic, hook } = setup();
    await flush();
    hook.rerender({ enabled: false });
    expect(mic.stopped).toBe(1);
    expect(hook.result.current.state).toBe('off');
  });

  it('explains a blocked microphone', async () => {
    const mic = new FakeMic();
    mic.fail = new DOMException('denied', 'NotAllowedError');
    const { result } = renderHook(() =>
      useHandsFree({ mic, enabled: true, herLevel: () => 0, onSpeechStart: vi.fn(), onUtterance: vi.fn(), onDiscard: vi.fn() }),
    );
    await flush();
    expect(result.current.state).toBe('error');
    expect(result.current.error).toMatch(/blocked/);
  });
});
