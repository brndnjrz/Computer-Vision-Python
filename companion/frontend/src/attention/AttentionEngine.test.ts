import { describe, expect, it } from 'vitest';

import {
  ARM_GAP_S,
  AttentionEngine,
  type AttentionOutput,
  CUE_GAP_S,
  PAUSE_MAX_S,
  REPEAT_WINDOW_S,
  SPOKEN_GREETING_AWAY_S,
} from './AttentionEngine';

/** Records everything the engine asks her to do. */
function setup() {
  const calls: string[] = [];
  const output: AttentionOutput = {
    react: (name) => calls.push(`react ${name}`),
    respond: (name) => calls.push(`respond ${name}`),
    setStandby: (on) => calls.push(`standby ${on}`),
    holdSpeech: (on) => calls.push(`hold ${on}`),
    stopSpeech: () => calls.push('stop'),
    greetAloud: (away) => calls.push(`greet ${Math.round(away)}`),
  };
  const engine = new AttentionEngine(output);
  const take = () => calls.splice(0, calls.length);
  return { engine, take };
}

describe('gestures', () => {
  it('gets a full reaction when she is free', () => {
    const { engine, take } = setup();
    engine.gesture(1, 'wave');
    expect(take()).toEqual(['react wave']);
  });

  it('gets only a face answer while she is talking, listening or thinking: no waving mid-answer', () => {
    const { engine, take } = setup();
    engine.setActivity('speaking');
    engine.gesture(1, 'wave');
    engine.gesture(10, 'thumbs_up');
    engine.setActivity('thinking');
    engine.gesture(20, 'thumbs_down');
    expect(take()).toEqual(['respond smile', 'respond nod', 'respond shake']);
    expect(engine.status().decisions[0].outcome).toBe('small answer (she is thinking)');
  });

  it('answers the same gesture smaller the second time and not at all the third', () => {
    const { engine, take } = setup();
    engine.gesture(1, 'peace');
    engine.gesture(3, 'peace');
    engine.gesture(5, 'peace');
    expect(take()).toEqual(['react peace', 'respond smile']);
    engine.gesture(1 + REPEAT_WINDOW_S + 5, 'peace');
    expect(take()).toEqual(['react peace']);
  });

  it('never starts two full reactions too close together', () => {
    const { engine, take } = setup();
    engine.gesture(1, 'wave');
    engine.gesture(1 + ARM_GAP_S / 2, 'thumbs_up');
    engine.gesture(1 + ARM_GAP_S * 2, 'love');
    expect(take()).toEqual(['react wave', 'respond nod', 'react love']);
  });
});

describe('cues', () => {
  it('smiles back, then not again for a while', () => {
    const { engine, take } = setup();
    engine.cue(1, 'smile');
    engine.cue(4, 'smile');
    engine.cue(12, 'smile');
    expect(take()).toEqual(['respond smile', 'respond smile']);
  });

  it('spaces different responses out', () => {
    const { engine, take } = setup();
    engine.cue(1, 'smile');
    engine.cue(1 + CUE_GAP_S / 2, 'nod');
    engine.cue(1 + CUE_GAP_S + 0.1, 'nod');
    expect(take()).toEqual(['respond smile', 'respond nod']);
  });

  it('lets a nod pass while she talks, but still smiles back', () => {
    const { engine, take } = setup();
    engine.setActivity('speaking');
    engine.cue(1, 'nod');
    engine.cue(5, 'smile');
    expect(take()).toEqual(['respond smile']);
    expect(engine.status().decisions[1].outcome).toBe('let pass (she is speaking)');
  });

  it('only notices cues she has no answer for', () => {
    const { engine, take } = setup();
    engine.cue(1, 'arms_crossed');
    expect(take()).toEqual([]);
    expect(engine.status().decisions[0]).toEqual({ at: 1, input: 'noticed: arms_crossed', outcome: 'noticed' });
  });
});

describe('presence', () => {
  it('waits in standby for someone to sit down, then greets them with a wave', () => {
    const { engine, take } = setup();
    engine.setPresence(true, false);
    expect(take()).toEqual(['standby true']);
    expect(engine.status().mode).toBe('standby');
    engine.cue(5, 'arrived');
    expect(take()).toEqual(['standby false', 'respond arrived', 'react wave']);
    expect(engine.status().mode).toBe('engaged');
  });

  it('stays engaged without face or body tracking', () => {
    const { engine, take } = setup();
    engine.setPresence(false, false);
    expect(take()).toEqual([]);
    expect(engine.status().mode).toBe('engaged');
  });

  it('rests when you leave, stopping a reply she was in the middle of', () => {
    const { engine, take } = setup();
    engine.cue(1, 'arrived');
    take();
    engine.setActivity('speaking');
    engine.cue(30, 'left');
    expect(take()).toEqual(['hold false', 'stop', 'standby true']);
  });

  it('just says "there you are" after a short absence', () => {
    const { engine, take } = setup();
    engine.cue(1, 'arrived');
    engine.cue(30, 'left');
    take();
    engine.cue(35, 'arrived');
    expect(take()).toEqual(['standby false', 'respond looked_back']);
  });

  it('may welcome you back out loud after a long absence, but not the first time you sit down', () => {
    const { engine, take } = setup();
    engine.cue(1, 'arrived');
    expect(take().some((call) => call.startsWith('greet'))).toBe(false);
    engine.cue(30, 'left');
    take();
    engine.cue(30 + SPOKEN_GREETING_AWAY_S + 60, 'arrived');
    expect(take()).toEqual(['standby false', 'respond arrived', 'react wave', `greet ${SPOKEN_GREETING_AWAY_S + 60}`]);
  });

  it('greets silently after a long absence if she is busy', () => {
    const { engine, take } = setup();
    engine.cue(1, 'arrived');
    engine.cue(30, 'left');
    engine.setActivity('thinking');
    take();
    engine.cue(30 + SPOKEN_GREETING_AWAY_S * 2, 'arrived');
    expect(take()).toEqual(['standby false', 'respond arrived']);
  });
});

describe('pausing when you look away', () => {
  function talking() {
    const s = setup();
    s.engine.cue(1, 'arrived');
    s.engine.setActivity('speaking');
    s.take();
    return s;
  }

  it('finishes the sentence and waits, then carries on when you look back', () => {
    const { engine, take } = talking();
    engine.cue(10, 'looked_away');
    expect(take()).toEqual(['hold true']);
    expect(engine.status().waiting).toBe(true);
    engine.cue(12, 'looked_back');
    expect(take()).toEqual(['hold false', 'respond looked_back']);
    expect(engine.status().waiting).toBe(false);
  });

  it('carries on anyway after a few seconds', () => {
    const { engine, take } = talking();
    engine.cue(10, 'looked_away');
    take();
    engine.update(10 + PAUSE_MAX_S - 0.5);
    expect(take()).toEqual([]);
    engine.update(10 + PAUSE_MAX_S);
    expect(take()).toEqual(['hold false']);
  });

  it('stops waiting when her reply ends', () => {
    const { engine, take } = talking();
    engine.cue(10, 'looked_away');
    take();
    engine.setActivity('idle');
    expect(take()).toEqual(['hold false']);
  });

  it('does not pause when she is not talking', () => {
    const { engine, take } = setup();
    engine.cue(10, 'looked_away');
    expect(take()).toEqual([]);
  });
});
