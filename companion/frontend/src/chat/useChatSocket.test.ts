import { act, renderHook } from '@testing-library/react';
import { StrictMode } from 'react';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import { useChatSocket } from './useChatSocket';

/** A WebSocket stand-in the test controls: open it, deliver messages, see what was sent. */
class FakeSocket {
  static OPEN = 1;
  static instances: FakeSocket[] = [];
  readyState = 0;
  sent: string[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((event: { data: string }) => void) | null = null;
  onclose: (() => void) | null = null;

  constructor(public url: string) {
    FakeSocket.instances.push(this);
  }

  send(data: string): void {
    this.sent.push(data);
  }

  close(): void {
    this.readyState = 3;
    // Real sockets report the close later, not inside close().
    queueMicrotask(() => this.onclose?.());
  }

  open(): void {
    this.readyState = FakeSocket.OPEN;
    this.onopen?.();
  }

  receive(message: object): void {
    this.onmessage?.({ data: JSON.stringify(message) });
  }
}

const READY = {
  type: 'status',
  status: { state: 'ready', model: 'llama3.2', detail: null },
  companion: 'NOVA',
  voice: { state: 'ready', voice: 'af_heart', detail: null },
  hearing: { state: 'ready', model: 'small.en', detail: null },
};
const realWebSocket = globalThis.WebSocket;

beforeEach(() => {
  FakeSocket.instances = [];
  globalThis.WebSocket = FakeSocket as unknown as typeof WebSocket;
});

afterEach(() => {
  globalThis.WebSocket = realWebSocket;
});

describe('useChatSocket', () => {
  it('still sends after React StrictMode connects twice', async () => {
    const { result } = renderHook(() => useChatSocket({}, 'ws://test/ws/chat'), { wrapper: StrictMode });
    await act(async () => {
      await Promise.resolve(); // let the first (discarded) socket report its close
    });
    const live = FakeSocket.instances[FakeSocket.instances.length - 1];
    act(() => {
      live.open();
      live.receive(READY);
    });

    act(() => result.current.send('hello'));

    expect(live.sent).toEqual([JSON.stringify({ type: 'user_message', text: 'hello', speak: true })]);
    expect(result.current.chat.entries).toEqual([{ id: 1, role: 'user', text: 'hello' }]);
  });

  it('sends a push-to-talk recording', () => {
    const { result } = renderHook(() => useChatSocket({}, 'ws://test/ws/chat'));
    const live = FakeSocket.instances[FakeSocket.instances.length - 1];
    act(() => {
      live.open();
      live.receive(READY);
    });

    act(() => result.current.sendRecording('UklGRg==', 'audio/webm', false));

    expect(live.sent).toEqual([
      JSON.stringify({ type: 'voice_message', audio_base64: 'UklGRg==', mime: 'audio/webm', speak: false, hands_free: false }),
    ]);
    expect(result.current.chat.busy).toBe(true);
  });

  it('asks for a close look only when told to, and reports what her reply is about', () => {
    const focus: [number, number, string][] = [];
    const { result } = renderHook(() =>
      useChatSocket({ onFocus: (x, y, label) => focus.push([x, y, label]) }, 'ws://test/ws/chat'),
    );
    const live = FakeSocket.instances[FakeSocket.instances.length - 1];
    act(() => {
      live.open();
      live.receive(READY);
    });

    act(() => result.current.send('what is this', true, true));
    act(() => live.receive({ type: 'focus', object_id: 4, label: 'cup', x: 0.7, y: 0.5 }));
    act(() => result.current.sendRecording('UklGRg==', 'audio/webm', true, false, true));

    expect(live.sent).toEqual([
      JSON.stringify({ type: 'user_message', text: 'what is this', speak: true, look: true }),
      JSON.stringify({ type: 'voice_message', audio_base64: 'UklGRg==', mime: 'audio/webm', speak: true, hands_free: false, look: true }),
    ]);
    expect(focus).toEqual([[0.7, 0.5, 'cup']]);
  });

  it('tells the backend when you talk over her', () => {
    const { result } = renderHook(() => useChatSocket({}, 'ws://test/ws/chat'));
    const live = FakeSocket.instances[FakeSocket.instances.length - 1];
    act(() => live.open());
    act(() => result.current.interrupt(2));
    expect(live.sent).toEqual([JSON.stringify({ type: 'interrupt', spoken: 2 })]);
  });

  it('says so when a message cannot be sent, instead of dropping it', () => {
    const { result } = renderHook(() => useChatSocket({}, 'ws://test/ws/chat'));
    act(() => result.current.send('hello')); // the socket never opened

    expect(result.current.chat.entries).toEqual([
      { id: 1, role: 'error', text: "Not connected to the backend, so that message wasn't sent. Try again in a moment." },
    ]);
  });

  it('ignores messages from a socket it has already replaced', async () => {
    const { result } = renderHook(() => useChatSocket({}, 'ws://test/ws/chat'), { wrapper: StrictMode });
    const stale = FakeSocket.instances[0];
    act(() => stale.receive({ ...READY, companion: 'Stale' }));
    expect(result.current.chat.companion).toBe('NOVA');
  });
});
