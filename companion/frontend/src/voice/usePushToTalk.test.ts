import { act, renderHook } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import type { RecorderLike, Recording } from './MicRecorder';
import { TOO_SHORT, usePushToTalk } from './usePushToTalk';

/** A microphone that records whatever the test says it did. */
class FakeRecorder implements RecorderLike {
  recording: Recording | null = { base64: 'UklGRg==', mime: 'audio/webm', seconds: 2 };
  failStart: Error | null = null;
  started = 0;
  cancelled = 0;
  start = vi.fn(async () => {
    this.started += 1;
    if (this.failStart) throw this.failStart;
  });
  stop = vi.fn(async () => this.recording);
  cancel = vi.fn(() => {
    this.cancelled += 1;
  });
}

function setup(enabled = true) {
  const recorder = new FakeRecorder();
  const onStart = vi.fn();
  const onRecording = vi.fn();
  const onCancel = vi.fn();
  const hook = renderHook(({ on }) => usePushToTalk({ recorder, enabled: on, onStart, onRecording, onCancel }), {
    initialProps: { on: enabled },
  });
  return { recorder, onStart, onRecording, onCancel, hook };
}

const flush = () => act(async () => undefined);

function key(type: 'keydown' | 'keyup', target: EventTarget = window, repeat = false) {
  const event = new KeyboardEvent(type, { code: 'Space', key: ' ', bubbles: true, cancelable: true, repeat });
  target.dispatchEvent(event);
  return event;
}

describe('usePushToTalk', () => {
  it('records while held and sends when you let go', async () => {
    const { recorder, onStart, onRecording, hook } = setup();
    act(() => hook.result.current.press());
    await flush();
    expect(onStart).toHaveBeenCalledTimes(1);
    expect(hook.result.current.state).toBe('recording');
    act(() => hook.result.current.release());
    await flush();
    expect(hook.result.current.state).toBe('idle');
    expect(onRecording).toHaveBeenCalledWith(recorder.recording);
  });

  it('treats a quick tap as a mistake and says how to use it', async () => {
    const { recorder, onRecording, onCancel, hook } = setup();
    recorder.recording = { base64: 'x', mime: 'audio/webm', seconds: 0.1 };
    act(() => hook.result.current.press());
    await flush();
    act(() => hook.result.current.release());
    await flush();
    expect(onRecording).not.toHaveBeenCalled();
    expect(onCancel).toHaveBeenCalled();
    expect(hook.result.current.hint).toBe(TOO_SHORT);
  });

  it('explains a blocked microphone', async () => {
    const { recorder, onCancel, hook } = setup();
    recorder.failStart = new DOMException('denied', 'NotAllowedError');
    act(() => hook.result.current.press());
    await flush();
    expect(hook.result.current.state).toBe('idle');
    expect(hook.result.current.hint).toMatch(/blocked/);
    expect(onCancel).toHaveBeenCalled();
  });

  it('does nothing while disabled', async () => {
    const { recorder, onStart, hook } = setup(false);
    act(() => hook.result.current.press());
    await flush();
    expect(recorder.started).toBe(0);
    expect(onStart).not.toHaveBeenCalled();
  });

  it('holding Space talks, and key repeats do not restart it', async () => {
    const { recorder, onRecording } = setup();
    act(() => {
      key('keydown');
      key('keydown', window, true);
    });
    await flush();
    expect(recorder.started).toBe(1);
    act(() => {
      key('keyup');
    });
    await flush();
    expect(onRecording).toHaveBeenCalledTimes(1);
  });

  it('leaves Space alone while you type in a text box', async () => {
    const { recorder } = setup();
    const box = document.createElement('textarea');
    document.body.appendChild(box);
    let event!: KeyboardEvent;
    act(() => {
      event = key('keydown', box);
    });
    await flush();
    expect(recorder.started).toBe(0);
    expect(event.defaultPrevented).toBe(false);
    box.remove();
  });

  it('sends what it has if you switch windows mid-press', async () => {
    const { onRecording, hook } = setup();
    act(() => hook.result.current.press());
    await flush();
    act(() => {
      window.dispatchEvent(new Event('blur'));
    });
    await flush();
    expect(onRecording).toHaveBeenCalledTimes(1);
  });

  it('frees the microphone if the app closes mid-recording', async () => {
    const { recorder, hook } = setup();
    act(() => hook.result.current.press());
    await flush();
    hook.unmount();
    expect(recorder.cancelled).toBe(1);
  });
});
