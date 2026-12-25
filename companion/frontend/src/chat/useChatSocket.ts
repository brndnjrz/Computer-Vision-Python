import { useCallback, useEffect, useReducer, useRef, useState } from 'react';

import type { ConnectionState } from '../vision/types';
import { type ChatState, chatReducer, INITIAL_CHAT } from './chatState';
import type { ClientMessage, ServerMessage } from './types';

const MIN_RETRY_MS = 1000;
const MAX_RETRY_MS = 5000;
const NOT_SENT = "Not connected to the backend, so that message wasn't sent. Try again in a moment.";

export interface ChatHandlers {
  /** She started on a reply. */
  onThinking?: () => void;
  /** One finished sentence of her reply. */
  onSentence?: (text: string, emotion: string | null) => void;
  /** Her reply finished, or failed. */
  onReplyEnd?: () => void;
}

export interface ChatSocket {
  connection: ConnectionState;
  chat: ChatState;
  send: (text: string) => void;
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
        if (message.type === 'thinking') handlersRef.current.onThinking?.();
        if (message.type === 'sentence') handlersRef.current.onSentence?.(message.text, message.emotion);
        if (message.type === 'done' || message.type === 'error') handlersRef.current.onReplyEnd?.();
      };

      socket.onclose = () => {
        if (!current()) return;
        socketRef.current = null;
        dispatch({ kind: 'disconnected' });
        handlersRef.current.onReplyEnd?.();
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
    (text: string) => {
      const trimmed = text.trim();
      if (!trimmed) return;
      if (post({ type: 'user_message', text: trimmed })) {
        dispatch({ kind: 'sent', text: trimmed });
      } else {
        dispatch({ kind: 'server', message: { type: 'error', detail: NOT_SENT } });
      }
    },
    [post],
  );
  const recheck = useCallback(() => {
    post({ type: 'check_status' });
  }, [post]);

  return { connection, chat, send, recheck };
}
