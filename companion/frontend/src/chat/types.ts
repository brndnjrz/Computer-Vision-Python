// Mirrors backend/chat/protocol.py. Keep the two in sync.

export type BrainState = 'ready' | 'unavailable' | 'model_missing';

export interface BrainStatus {
  state: BrainState;
  model: string;
  detail: string | null;
}

export type ServerMessage =
  | { type: 'status'; status: BrainStatus; companion: string }
  | { type: 'thinking' }
  | { type: 'sentence'; index: number; text: string; emotion: string | null }
  | { type: 'done'; text: string }
  | { type: 'error'; detail: string };

export type ClientMessage = { type: 'user_message'; text: string } | { type: 'check_status' };

export const MAX_MESSAGE_CHARS = 2000;
