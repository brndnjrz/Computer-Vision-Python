import { useEffect, useMemo, useRef, useState } from 'react';

import { type Activity, AttentionEngine, type AttentionOutput, type AttentionStatus } from './AttentionEngine';

const TICK_MS = 100;
const STATUS_EVERY_TICKS = 5; // the panel refreshes twice a second

/** Seconds on a steady clock, shared by everything that talks to the engine. */
export function attentionNow(): number {
  return performance.now() / 1000;
}

export interface Attention {
  engine: AttentionEngine;
  /** For the Vision panel: refreshed about twice a second. */
  status: AttentionStatus;
}

/**
 * One attention engine for the app. `output` and `activity` may change on every render; the engine
 * always uses the latest ones. It reads her activity and runs its timers ten times a second.
 */
export function useAttention(output: AttentionOutput, activity: () => Activity): Attention {
  const outputRef = useRef(output);
  outputRef.current = output;
  const activityRef = useRef(activity);
  activityRef.current = activity;

  const engine = useMemo(
    () =>
      new AttentionEngine({
        react: (name) => outputRef.current.react(name),
        respond: (name) => outputRef.current.respond(name),
        setStandby: (on) => outputRef.current.setStandby(on),
        holdSpeech: (on) => outputRef.current.holdSpeech(on),
        stopSpeech: () => outputRef.current.stopSpeech(),
        greetAloud: (away) => outputRef.current.greetAloud(away),
      }),
    [],
  );
  const [status, setStatus] = useState<AttentionStatus>(() => engine.status());

  useEffect(() => {
    let ticks = 0;
    let shown = '';
    const timer = setInterval(() => {
      engine.setActivity(activityRef.current());
      engine.update(attentionNow());
      ticks += 1;
      if (ticks % STATUS_EVERY_TICKS === 0) {
        const next = engine.status();
        const key = JSON.stringify(next);
        if (key !== shown) {
          shown = key;
          setStatus(next);
        }
      }
    }, TICK_MS);
    return () => clearInterval(timer);
  }, [engine]);

  return { engine, status };
}
