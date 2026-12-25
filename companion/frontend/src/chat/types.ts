// Mirrors backend/chat/protocol.py. Keep the two in sync.

export type BrainState = 'ready' | 'unavailable' | 'model_missing';

export interface BrainStatus {
  state: BrainState;
  model: string;
  detail: string | null;
}

export type VoiceState = 'ready' | 'not_installed' | 'model_missing' | 'disabled' | 'error';

export interface VoiceStatus {
  state: VoiceState;
  voice: string;
  detail: string | null;
}

export type HearingState = VoiceState;

export interface HearingStatus {
  state: HearingState;
  model: string;
  detail: string | null;
}

export type ServerMessage =
  | { type: 'status'; status: BrainStatus; companion: string; voice: VoiceStatus; hearing: HearingStatus }
  | { type: 'heard'; text: string }
  | { type: 'not_heard' }
  | { type: 'interrupted' }
  | { type: 'thinking' }
  | { type: 'sentence'; index: number; text: string; emotion: string | null }
  | {
      type: 'audio';
      index: number;
      duration: number;
      wav_base64: string;
      /** Her mouth shapes in step with the audio: rows of [aa, ih, ou, ee, oh], 0-100. */
      visemes?: number[][] | null;
      viseme_fps?: number;
    }
  | { type: 'voice_error'; detail: string }
  | { type: 'done'; text: string }
  | { type: 'error'; detail: string };

export type ClientMessage =
  | { type: 'user_message'; text: string; speak: boolean }
  | { type: 'voice_message'; audio_base64: string; mime: string; speak: boolean; hands_free: boolean }
  | { type: 'interrupt'; spoken: number | null }
  | { type: 'check_status' };

export const MAX_MESSAGE_CHARS = 2000;
