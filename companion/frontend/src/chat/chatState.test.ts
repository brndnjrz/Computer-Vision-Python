import { describe, expect, it } from 'vitest';

import { type ChatAction, type ChatState, chatReducer, INITIAL_CHAT } from './chatState';

function run(...actions: ChatAction[]): ChatState {
  return actions.reduce(chatReducer, INITIAL_CHAT);
}

const ready: ChatAction = {
  kind: 'server',
  message: {
    type: 'status',
    status: { state: 'ready', model: 'llama3.2', detail: null },
    companion: 'Nova',
    voice: { state: 'ready', voice: 'af_heart', detail: null },
  },
};

describe('chatReducer', () => {
  it('builds her reply sentence by sentence', () => {
    const state = run(
      ready,
      { kind: 'sent', text: 'hi' },
      { kind: 'server', message: { type: 'thinking' } },
      { kind: 'server', message: { type: 'sentence', index: 0, text: 'Hello!', emotion: 'Excited' } },
    );
    expect(state.busy).toBe(true);
    expect(state.entries).toEqual([
      { id: 1, role: 'user', text: 'hi' },
      { id: 2, role: 'companion', sentences: [{ text: 'Hello!', emotion: 'Excited' }], pending: true },
    ]);

    const done = chatReducer(state, { kind: 'server', message: { type: 'done', text: 'Hello!' } });
    expect(done.busy).toBe(false);
    expect(done.entries[1]).toMatchObject({ pending: false });
  });

  it('replaces an empty pending reply with the error', () => {
    const state = run(
      ready,
      { kind: 'sent', text: 'hi' },
      { kind: 'server', message: { type: 'thinking' } },
      { kind: 'server', message: { type: 'error', detail: "Ollama isn't running." } },
    );
    expect(state.busy).toBe(false);
    expect(state.entries.map((e) => e.role)).toEqual(['user', 'error']);
  });

  it('keeps a partial reply when the connection drops, and says so', () => {
    const state = run(
      { kind: 'sent', text: 'hi' },
      { kind: 'server', message: { type: 'thinking' } },
      { kind: 'server', message: { type: 'sentence', index: 0, text: 'Hello!', emotion: null } },
      { kind: 'disconnected' },
    );
    expect(state.busy).toBe(false);
    expect(state.entries.map((e) => e.role)).toEqual(['user', 'companion', 'error']);
    expect(state.entries[1]).toMatchObject({ pending: false });
  });

  it('keeps the voice status and notes a voice failure in the conversation', () => {
    const state = run(ready, { kind: 'server', message: { type: 'voice_error', detail: 'engine crashed' } });
    expect(state.voice?.state).toBe('ready');
    expect(state.entries).toEqual([{ id: 1, role: 'error', text: 'Her voice stopped: engine crashed' }]);
  });

  it('ignores a disconnect while idle', () => {
    const state = run(ready, { kind: 'disconnected' });
    expect(state.entries).toEqual([]);
    expect(state.status?.state).toBe('ready');
  });

  it('takes her name from the status', () => {
    const state = run({
      kind: 'server',
      message: {
        type: 'status',
        status: { state: 'ready', model: 'm', detail: null },
        companion: 'Aiko',
        voice: { state: 'disabled', voice: 'af_heart', detail: null },
      },
    });
    expect(state.companion).toBe('Aiko');
  });
});
