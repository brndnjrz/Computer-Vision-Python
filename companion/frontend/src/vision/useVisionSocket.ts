import { useEffect, useRef, useState } from 'react';

import type { ConnectionState, CueEvent, GestureEvent, VisionUpdate } from './types';

const MAX_RECENT_EVENTS = 6;
const UI_REFRESH_MS = 100;
const MIN_RETRY_MS = 1000;
const MAX_RETRY_MS = 5000;

export interface VisionHandlers {
  /** Called for every message (about 30 per second). Must be cheap: no React state updates. */
  onUpdate?: (update: VisionUpdate) => void;
  /** Called once per gesture event. */
  onEvent?: (event: GestureEvent) => void;
  /** Called once per thing she noticed about you (smile, nod, sat down...). */
  onCue?: (cue: CueEvent) => void;
}

export interface VisionSocketState {
  connection: ConnectionState;
  /** Latest update, refreshed for the UI about 10 times per second. */
  latest: VisionUpdate | null;
  recentEvents: GestureEvent[];
  recentCues: CueEvent[];
}

export function visionSocketUrl(location: Location = window.location): string {
  const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocol}//${location.host}/ws/vision`;
}

/** Connects to the backend's /ws/vision stream and reconnects automatically if it drops. */
export function useVisionSocket(handlers: VisionHandlers, url: string = visionSocketUrl()): VisionSocketState {
  const [connection, setConnection] = useState<ConnectionState>('connecting');
  const [latest, setLatest] = useState<VisionUpdate | null>(null);
  const [recentEvents, setRecentEvents] = useState<GestureEvent[]>([]);
  const [recentCues, setRecentCues] = useState<CueEvent[]>([]);

  // Kept in refs so new handler functions or fast messages never force a reconnect.
  const handlersRef = useRef(handlers);
  handlersRef.current = handlers;
  const latestRef = useRef<VisionUpdate | null>(null);

  useEffect(() => {
    let socket: WebSocket | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | undefined;
    let retryDelay = MIN_RETRY_MS;
    let disposed = false;

    const connect = () => {
      setConnection('connecting');
      socket = new WebSocket(url);

      socket.onopen = () => {
        retryDelay = MIN_RETRY_MS;
        setConnection('open');
      };

      socket.onmessage = (message: MessageEvent<string>) => {
        let update: VisionUpdate;
        try {
          update = JSON.parse(message.data) as VisionUpdate;
        } catch {
          return;
        }
        latestRef.current = update;
        handlersRef.current.onUpdate?.(update);
        if (update.events.length > 0) {
          update.events.forEach((event) => handlersRef.current.onEvent?.(event));
          setRecentEvents((prev) => [...update.events.slice().reverse(), ...prev].slice(0, MAX_RECENT_EVENTS));
        }
        const cues = update.cues ?? [];
        if (cues.length > 0) {
          cues.forEach((cue) => handlersRef.current.onCue?.(cue));
          setRecentCues((prev) => [...cues.slice().reverse(), ...prev].slice(0, MAX_RECENT_EVENTS));
        }
      };

      socket.onclose = () => {
        if (disposed) return;
        setConnection('closed');
        retryTimer = setTimeout(connect, retryDelay);
        retryDelay = Math.min(retryDelay * 2, MAX_RETRY_MS);
      };
    };

    connect();
    const uiTimer = setInterval(() => setLatest(latestRef.current), UI_REFRESH_MS);

    return () => {
      disposed = true;
      clearTimeout(retryTimer);
      clearInterval(uiTimer);
      socket?.close();
    };
  }, [url]);

  return { connection, latest, recentEvents, recentCues };
}
