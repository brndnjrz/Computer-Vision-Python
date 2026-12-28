import { useCallback, useEffect, useReducer, useRef, useState } from 'react';

import type { ConnectionState } from '../vision/types';
import { type ChatState, chatReducer, INITIAL_CHAT } from './chatState';
import type { MouthTrack } from '../voice/VoicePlayer';
import type { ClientMessage, ServerMessage, ThinkingMode, Tone } from './types';

const MIN_RETRY_MS = 1000;
const MAX_RETRY_MS = 5000;
const NOT_SENT = "Not connected to the backend, so that message wasn't sent. Try again in a moment.";

export interface ChatHandlers {
  /** She started on a reply. */
  onThinking?: (mode: ThinkingMode | null) => void;
  /** Her reply is about the object at x, y in the mirrored preview (0..1). */
  onFocus?: (x: number, y: number, label: string) => void;
  /** One finished sentence of her reply. */
  onSentence?: (index: number, text: string, emotion: string | null, tone: Tone | null) => void;
  /** Her voice for sentence `index` (base64 WAV), with her mouth shapes for it if known. */
  onAudio?: (index: number, wavBase64: string, duration: number, mouth: MouthTrack | null) => void;
  /** Her voice failed for the rest of this reply. */
  onVoiceError?: () => void;
  /** Her reply finished, or failed. */
  onReplyEnd?: () => void;
  /** The connection dropped. */
  onDisconnect?: () => void;
}

export interface ChatSocket {
  connection: ConnectionState;
  chat: ChatState;
  /** Send a message. `speak` false keeps her quiet for this reply; `look` sends a camera frame with it. */
  send: (text: string, speak?: boolean, look?: boolean) => void;
  /** Send a push-to-talk recording. Her reply follows once she has heard it. */
  sendRecording: (audioBase64: string, mime: string, speak?: boolean, handsFree?: boolean, look?: boolean) => void;
  /** You talked over her: stop her reply. `spoken` is how many of her sentences you heard. */
  interrupt: (spoken: number | null) => void;
  /** You came back after a long time away. The backend decides whether she says hello. */
  greet: (awaySeconds: number, speak: boolean) => void;
  recheck: () => void;
}

export function chatSocketUrl(location: Location = window.location): string {
  const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocol}//${location.host}/ws/chat`;
}

/** Connects to the backend's /ws/chat and reconnects automatically if it drops. */
export function useChatSocket(handlers: ChatHandlers, url: string = chatSocketUrl()): ChatSocket {
  const [connection, setConnection] = useState<ConnectionState>('connecting');
  const [chat, dispatch] = useReducer(chatReducer, INITIAL_CHAT);
  const socketRef = useRef<WebSocket | null>(null);
  const handlersRef = useRef(handlers);
  handlersRef.current = handlers;

  useEffect(() => {
    let retryTimer: ReturnType<typeof setTimeout> | undefined;
    let retryDelay = MIN_RETRY_MS;
    let disposed = false;

    const connect = () => {
      setConnection('connecting');
      const socket = new WebSocket(url);
      socketRef.current = socket;
      // React StrictMode (development) connects, disconnects and reconnects at once. A replaced
      // socket can still report events afterwards; they must not touch the live connection.
      const current = () => !disposed && socketRef.current === socket;

      socket.onopen = () => {
        if (!current()) return;
        retryDelay = MIN_RETRY_MS;
        setConnection('open');
      };

      socket.onmessage = (event: MessageEvent<string>) => {
        if (!current()) return;
        let message: ServerMessage;
        try {
          message = JSON.parse(event.data) as ServerMessage;
        } catch {
          return;
        }
        dispatch({ kind: 'server', message });
        if (message.type === 'thinking') handlersRef.current.onThinking?.(message.mode ?? null);
        if (message.type === 'focus') handlersRef.current.onFocus?.(message.x, message.y, message.label);
        if (message.type === 'sentence') {
          handlersRef.current.onSentence?.(message.index, message.text, message.emotion, message.tone ?? null);
        }
        if (message.type === 'audio') {
          const mouth = message.visemes?.length ? { rows: message.visemes, fps: message.viseme_fps ?? 50 } : null;
          handlersRef.current.onAudio?.(message.index, message.wav_base64, message.duration, mouth);
        }
        if (message.type === 'voice_error') handlersRef.current.onVoiceError?.();
        if (['done', 'error', 'interrupted', 'not_heard'].includes(message.type)) handlersRef.current.onReplyEnd?.();
      };

      socket.onclose = () => {
        if (!current()) return;
        socketRef.current = null;
        dispatch({ kind: 'disconnected' });
        handlersRef.current.onReplyEnd?.();
        handlersRef.current.onDisconnect?.();
        setConnection('closed');
        retryTimer = setTimeout(connect, retryDelay);
        retryDelay = Math.min(retryDelay * 2, MAX_RETRY_MS);
      };
    };

    connect();
    return () => {
      disposed = true;
      clearTimeout(retryTimer);
      socketRef.current?.close();
      socketRef.current = null;
    };
  }, [url]);

  const post = useCallback((message: ClientMessage): boolean => {
    const socket = socketRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN) return false;
    socket.send(JSON.stringify(message));
    return true;
  }, []);

  const send = useCallback(
    (text: string, speak = true, look = false) => {
      const trimmed = text.trim();
      if (!trimmed) return;
      if (post({ type: 'user_message', text: trimmed, speak, ...(look ? { look } : {}) })) {
        dispatch({ kind: 'sent', text: trimmed });
      } else {
        dispatch({ kind: 'server', message: { type: 'error', detail: NOT_SENT } });
      }
    },
    [post],
  );
  const sendRecording = useCallback(
    (audioBase64: string, mime: string, speak = true, handsFree = false, look = false) => {
      const message: ClientMessage = { type: 'voice_message', audio_base64: audioBase64, mime, speak, hands_free: handsFree };
      if (post(look ? { ...message, look } : message)) {
        dispatch({ kind: 'sentRecording' });
      } else {
        dispatch({ kind: 'server', message: { type: 'error', detail: NOT_SENT } });
      }
    },
    [post],
  );
  const interrupt = useCallback(
    (spoken: number | null) => {
      post({ type: 'interrupt', spoken });
    },
    [post],
  );
  const greet = useCallback(
    (awaySeconds: number, speak: boolean) => {
      post({ type: 'greet', away_s: Math.max(0, awaySeconds), speak });
    },
    [post],
  );
  const recheck = useCallback(() => {
    post({ type: 'check_status' });
  }, [post]);

  return { connection, chat, send, sendRecording, interrupt, greet, recheck };
}
