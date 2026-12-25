import { useEffect, useRef, useState } from 'react';

import { micErrorMessage, type Recording } from './MicRecorder';
import type { MicSource } from './MicStream';
import { type DetectorSettings, DETECTOR, rms, SpeechDetector } from './speechDetector';
import { bytesToBase64, concat, downsample, encodeWav, SEND_RATE } from './wav';

/** Audio kept from before you were noticed, so your first word is in the recording. */
export const PRE_ROLL_S = 0.7;
const LEVEL_UPDATES_PER_S = 12;

export type HandsFreeState = 'off' | 'starting' | 'waiting' | 'hearing' | 'error';

export interface HandsFreeOptions {
  mic: MicSource;
  /** Hands-free switched on, and she can take a message. */
  enabled: boolean;
  /** How loud her voice is right now (0 when quiet), so her own voice doesn't count as yours. */
  herLevel: () => number;
  /** You started talking. */
  onSpeechStart: () => void;
  /** You finished talking: your words, ready to send. */
  onUtterance: (recording: Recording) => void;
  /** It was only a short sound, not words. */
  onDiscard: () => void;
  settings?: DetectorSettings;
}

export interface HandsFree {
  state: HandsFreeState;
  error: string | null;
  /** Microphone loudness, and the loudness that counts as speech (for the level meter). */
  level: number;
  threshold: number;
}

/** Listens all the time while enabled, and hands over each thing you say as a recording. */
export function useHandsFree({
  mic,
  enabled,
  herLevel,
  onSpeechStart,
  onUtterance,
  onDiscard,
  settings = DETECTOR,
}: HandsFreeOptions): HandsFree {
  const [state, setState] = useState<HandsFreeState>('off');
  const [error, setError] = useState<string | null>(null);
  const [meter, setMeter] = useState({ level: 0, threshold: settings.minLevel });
  const callbacks = useRef({ herLevel, onSpeechStart, onUtterance, onDiscard });
  callbacks.current = { herLevel, onSpeechStart, onUtterance, onDiscard };

  useEffect(() => {
    if (!enabled) {
      setState('off');
      return;
    }
    let live = true;
    const detector = new SpeechDetector(settings);
    const preRoll: Float32Array[] = [];
    let preRollSamples = 0;
    let turn: Float32Array[] | null = null;
    let sinceMeter = 0;

    const onBlock = (samples: Float32Array, rate: number) => {
      if (!live) return;
      const seconds = samples.length / rate;
      const level = rms(samples);
      const her = callbacks.current.herLevel();

      preRoll.push(samples);
      preRollSamples += samples.length;
      while (preRollSamples - preRoll[0].length > PRE_ROLL_S * rate) preRollSamples -= preRoll.shift()!.length;

      const event = detector.feed(level, seconds, her);
      if (turn) turn.push(samples);
      if (event === 'start') {
        turn = [...preRoll];
        setState('hearing');
        callbacks.current.onSpeechStart();
      } else if (event === 'end' && turn) {
        const samples16k = downsample(concat(turn), rate, SEND_RATE);
        turn = null;
        setState('waiting');
        callbacks.current.onUtterance({
          base64: bytesToBase64(encodeWav(samples16k, SEND_RATE)),
          mime: 'audio/wav',
          seconds: samples16k.length / SEND_RATE,
        });
      } else if (event === 'discard') {
        turn = null;
        setState('waiting');
        callbacks.current.onDiscard();
      }

      sinceMeter += seconds;
      if (sinceMeter >= 1 / LEVEL_UPDATES_PER_S) {
        sinceMeter = 0;
        setMeter({ level, threshold: detector.threshold(her) });
      }
    };

    setState('starting');
    setError(null);
    mic.start(onBlock).then(
      () => {
        // Switched off while the microphone was still opening: close it again.
        if (!live) mic.stop();
        else setState((current) => (current === 'starting' ? 'waiting' : current));
      },
      (reason: unknown) => {
        if (!live) return;
        setState('error');
        setError(micErrorMessage(reason));
      },
    );
    return () => {
      live = false;
      // Turned off mid-sentence: let her stop listening.
      if (turn) callbacks.current.onDiscard();
      mic.stop();
    };
  }, [enabled, mic, settings]);

  return { state: enabled ? state : 'off', error, level: meter.level, threshold: meter.threshold };
}
