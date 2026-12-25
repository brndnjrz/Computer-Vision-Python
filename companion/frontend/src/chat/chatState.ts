import type { BrainStatus, HearingStatus, ServerMessage, VoiceStatus } from './types';

export interface Sentence {
  text: string;
  emotion: string | null;
}

export type ChatEntry =
  /** `transcribing`: a push-to-talk recording whose words haven't come back yet. */
  | { id: number; role: 'user'; text: string; transcribing?: boolean }
  | { id: number; role: 'companion'; sentences: Sentence[]; pending: boolean }
  | { id: number; role: 'error'; text: string };

export interface ChatState {
  status: BrainStatus | null;
  voice: VoiceStatus | null;
  hearing: HearingStatus | null;
  companion: string;
  entries: ChatEntry[];
  /** True from sending a message until her reply is finished (or fails). */
  busy: boolean;
  nextId: number;
}

export const INITIAL_CHAT: ChatState = {
  status: null,
  voice: null,
  hearing: null,
  companion: 'Nova',
  entries: [],
  busy: false,
  nextId: 1,
};

export type ChatAction =
  | { kind: 'sent'; text: string }
  | { kind: 'sentRecording' }
  | { kind: 'server'; message: ServerMessage }
  | { kind: 'disconnected' };

const MAX_ENTRIES = 100;

/** A chat entry before it has an id (Omit applied to each kind of entry separately). */
type NewEntry = ChatEntry extends infer E ? (E extends ChatEntry ? Omit<E, 'id'> : never) : never;

function withEntry(state: ChatState, entry: NewEntry): ChatState {
  const entries = [...state.entries, { ...entry, id: state.nextId } as ChatEntry].slice(-MAX_ENTRIES);
  return { ...state, entries, nextId: state.nextId + 1 };
}

/** Replaces her reply that is still being written, if there is one. */
function updatePending(state: ChatState, update: (sentences: Sentence[]) => { sentences: Sentence[]; pending: boolean }): ChatState {
  const last = state.entries[state.entries.length - 1];
  if (last?.role !== 'companion' || !last.pending) return state;
  const entries = [...state.entries.slice(0, -1), { ...last, ...update(last.sentences) }];
  return { ...state, entries };
}

/** Drops her unfinished reply if nothing has arrived yet, otherwise marks it finished. */
function closePending(state: ChatState): ChatState {
  const last = state.entries[state.entries.length - 1];
  if (last?.role !== 'companion' || !last.pending) return state;
  if (last.sentences.length === 0) return { ...state, entries: state.entries.slice(0, -1) };
  return updatePending(state, (sentences) => ({ sentences, pending: false }));
}

/** Your recording's words, once they are known. Without words, its placeholder goes away. */
function settleRecording(state: ChatState, text: string | null): ChatState {
  const isRecording = (e: ChatEntry) => e.role === 'user' && e.transcribing === true;
  let index = state.entries.length - 1;
  while (index >= 0 && !isRecording(state.entries[index])) index -= 1;
  if (index < 0) return state;
  const entries =
    text === null
      ? state.entries.filter((_, i) => i !== index)
      : state.entries.map((e, i) => (i === index ? { id: e.id, role: 'user' as const, text } : e));
  return { ...state, entries };
}

/** How the chat changes for each event. Pure, so it is easy to test. */
export function chatReducer(state: ChatState, action: ChatAction): ChatState {
  switch (action.kind) {
    case 'sent':
      return { ...withEntry(state, { role: 'user', text: action.text }), busy: true };
    case 'sentRecording':
      return { ...withEntry(state, { role: 'user', text: '', transcribing: true }), busy: true };
    case 'disconnected': {
      if (!state.busy) return state;
      const closed = { ...settleRecording(closePending(state), null), busy: false };
      return withEntry(closed, { role: 'error', text: 'The connection dropped before she finished. Try again.' });
    }
    case 'server': {
      const message = action.message;
      switch (message.type) {
        case 'status':
          return {
            ...state,
            status: message.status,
            companion: message.companion,
            voice: message.voice,
            hearing: message.hearing,
          };
        case 'heard':
          return settleRecording(state, message.text);
        case 'voice_error':
          return withEntry(state, { role: 'error', text: `Her voice stopped: ${message.detail}` });
        case 'thinking':
          return withEntry(state, { role: 'companion', sentences: [], pending: true });
        case 'sentence':
          return updatePending(state, (sentences) => ({
            sentences: [...sentences, { text: message.text, emotion: message.emotion }],
            pending: true,
          }));
        case 'done':
          return { ...updatePending(state, (sentences) => ({ sentences, pending: false })), busy: false };
        case 'error':
          return {
            ...withEntry(settleRecording(closePending(state), null), { role: 'error', text: message.detail }),
            busy: false,
          };
        default:
          return state;
      }
    }
    default:
      return state;
  }
}
