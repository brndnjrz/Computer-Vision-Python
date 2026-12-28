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
    companion: 'NOVA',
    voice: { state: 'ready', voice: 'af_heart', detail: null },
    hearing: { state: 'ready', model: 'small.en', detail: null },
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
        hearing: { state: 'disabled', model: 'small.en', detail: null },
      },
    });
    expect(state.companion).toBe('Aiko');
  });

  it('shows a recording as "hearing you" until her words come back', () => {
    const sent = run(ready, { kind: 'sentRecording' });
    expect(sent.busy).toBe(true);
    expect(sent.entries).toEqual([{ id: 1, role: 'user', text: '', transcribing: true }]);
    const heard = run(
      ready,
      { kind: 'sentRecording' },
      { kind: 'server', message: { type: 'heard', text: 'Hi Nova' } },
      { kind: 'server', message: { type: 'thinking' } },
    );
    expect(heard.entries[0]).toEqual({ id: 1, role: 'user', text: 'Hi Nova' });
    expect(heard.entries[1].role).toBe('companion');
    expect(heard.busy).toBe(true);
  });

  it('drops the recording placeholder when nothing was heard', () => {
    const state = run(
      ready,
      { kind: 'sentRecording' },
      { kind: 'server', message: { type: 'error', detail: "I didn't catch any words in that." } },
    );
    expect(state.busy).toBe(false);
    expect(state.entries).toEqual([{ id: 2, role: 'error', text: "I didn't catch any words in that." }]);
  });

  it('keeps the speech recognition status', () => {
    expect(run(ready).hearing?.state).toBe('ready');
  });

  it('quietly drops a hands-free recording with no words', () => {
    const state = run(ready, { kind: 'sentRecording' }, { kind: 'server', message: { type: 'not_heard' } });
    expect(state.entries).toEqual([]);
    expect(state.busy).toBe(false);
  });

  it('closes her reply when you talk over her, even if your next message is already on its way', () => {
    const state = run(
      ready,
      { kind: 'sent', text: 'tell me a story' },
      { kind: 'server', message: { type: 'thinking' } },
      { kind: 'server', message: { type: 'sentence', index: 0, text: 'Once upon a time.', emotion: null } },
      { kind: 'sentRecording' },
      { kind: 'server', message: { type: 'interrupted' } },
    );
    expect(state.entries[1]).toMatchObject({ role: 'companion', pending: false });
    expect(state.busy).toBe(true); // still hearing your new message
    const next = chatReducer(chatReducer(state, { kind: 'server', message: { type: 'heard', text: 'wait' } }), {
      kind: 'server',
      message: { type: 'thinking' },
    });
    expect(next.entries.map((e) => e.role)).toEqual(['user', 'companion', 'user', 'companion']);
  });
});

describe('a greeting she starts herself', () => {
  it('shows as her reply and counts as busy until it is done, with no message from you', () => {
    const thinking = run(ready, { kind: 'server', message: { type: 'thinking', mode: null } });
    expect(thinking.busy).toBe(true);
    const done = [
      { kind: 'server', message: { type: 'sentence', index: 0, text: 'Welcome back!', emotion: 'Amused', tone: null } },
      { kind: 'server', message: { type: 'done', text: 'Welcome back!' } },
    ].reduce((state, action) => chatReducer(state, action as ChatAction), thinking);
    expect(done.busy).toBe(false);
    expect(done.entries).toEqual([{ id: 1, role: 'companion', sentences: [{ text: 'Welcome back!', emotion: 'Amused' }], pending: false }]);
  });
});

describe('taking a close look', () => {
  it('marks her pending reply as looking, then fills it in', () => {
    const looking = run(ready, { kind: 'sent', text: 'what is this' }, { kind: 'server', message: { type: 'thinking', mode: 'looking' } });
    expect(looking.entries[1]).toEqual({ id: 2, role: 'companion', sentences: [], pending: true, looking: true });
    const answered = chatReducer(looking, {
      kind: 'server',
      message: { type: 'sentence', index: 0, text: 'A mug.', emotion: null },
    });
    expect(answered.entries[1]).toMatchObject({ sentences: [{ text: 'A mug.', emotion: null }] });
  });

  it('ignores the focus message (the character uses it)', () => {
    const state = run(ready);
    expect(chatReducer(state, { kind: 'server', message: { type: 'focus', object_id: 3, label: 'cup', x: 0.6, y: 0.5 } })).toBe(state);
  });
});
