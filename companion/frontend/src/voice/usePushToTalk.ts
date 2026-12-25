import { useCallback, useEffect, useRef, useState } from 'react';

import { micErrorMessage, type RecorderLike, type Recording } from './MicRecorder';

/** Shorter than this is a tap, not speech. */
export const MIN_RECORDING_S = 0.4;
/** A recording stops and sends itself after this long. */
export const MAX_RECORDING_S = 30;
export const TOO_SHORT = 'Hold the button (or Space) the whole time you talk, then let go.';

export type TalkState = 'idle' | 'starting' | 'recording';

export interface PushToTalkOptions {
  recorder: RecorderLike;
  /** False while she can't take a message (not connected, model or speech recognition not ready, busy). */
  enabled: boolean;
  /** You pressed: she should stop talking and start listening. */
  onStart: () => void;
  /** You let go with something recorded. */
  onRecording: (recording: Recording) => void;
  /** Nothing to send (too short, or the microphone failed). */
  onCancel: () => void;
}

export interface PushToTalk {
  state: TalkState;
  /** Why the last try didn't send, if it didn't. */
  hint: string | null;
  press: () => void;
  release: () => void;
}

/** Text fields keep the Space key for typing. */
function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName);
}

/** Hold the mic button, or Space when you aren't typing, to talk; let go to send. */
export function usePushToTalk({ recorder, enabled, onStart, onRecording, onCancel }: PushToTalkOptions): PushToTalk {
  const [state, setState] = useState<TalkState>('idle');
  const [hint, setHint] = useState<string | null>(null);
  // Key and pointer events can arrive between renders, so the live state is kept in a ref.
  const phase = useRef<TalkState>('idle');
  const maxTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const callbacks = useRef({ onStart, onRecording, onCancel });
  callbacks.current = { onStart, onRecording, onCancel };

  const go = (next: TalkState) => {
    phase.current = next;
    setState(next);
  };

  const release = useCallback(() => {
    if (phase.current === 'idle') return;
    clearTimeout(maxTimer.current);
    go('idle');
    recorder
      .stop()
      .then((recording) => {
        if (!recording || recording.seconds < MIN_RECORDING_S) {
          setHint(TOO_SHORT);
          callbacks.current.onCancel();
          return;
        }
        callbacks.current.onRecording(recording);
      })
      .catch((error: unknown) => {
        setHint(micErrorMessage(error));
        callbacks.current.onCancel();
      });
  }, [recorder]);

  const press = useCallback(() => {
    if (!enabled || phase.current !== 'idle') return;
    go('starting');
    setHint(null);
    callbacks.current.onStart();
    recorder.start().then(
      () => {
        if (phase.current !== 'starting') return; // already let go; release() handles it
        go('recording');
        maxTimer.current = setTimeout(release, MAX_RECORDING_S * 1000);
      },
      (error: unknown) => {
        if (phase.current === 'idle') return;
        go('idle');
        recorder.cancel();
        setHint(micErrorMessage(error));
        callbacks.current.onCancel();
      },
    );
  }, [enabled, recorder, release]);

  useEffect(() => {
    const down = (event: KeyboardEvent) => {
      if (event.code !== 'Space' || isTyping(event.target)) return;
      event.preventDefault(); // no page scroll, no button click
      if (!event.repeat) press();
    };
    const up = (event: KeyboardEvent) => {
      if (event.code !== 'Space' || phase.current === 'idle') return;
      event.preventDefault();
      release();
    };
    // Switching windows mid-press would otherwise leave the microphone recording.
    const blur = () => release();
    window.addEventListener('keydown', down);
    window.addEventListener('keyup', up);
    window.addEventListener('blur', blur);
    return () => {
      window.removeEventListener('keydown', down);
      window.removeEventListener('keyup', up);
      window.removeEventListener('blur', blur);
    };
  }, [press, release]);

  // Unmounting mid-recording: throw it away and free the microphone.
  useEffect(
    () => () => {
      clearTimeout(maxTimer.current);
      if (phase.current !== 'idle') recorder.cancel();
    },
    [recorder],
  );

  return { state, hint, press, release };
}
