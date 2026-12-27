import { describe, expect, it, vi } from 'vitest';

import { ReplyVoice } from './ReplyVoice';
import type { PlayerLike } from './VoicePlayer';

/** Plays instantly when told to; `fail` makes decoding reject. */
class FakePlayer implements PlayerLike {
  started: ((duration: number) => void)[] = [];
  stops = 0;
  fail = false;
  unlock(): void {}
  async enqueue(_index: number, _wav: string, onStart: (duration: number) => void): Promise<void> {
    if (this.fail) throw new Error('bad audio');
    this.started.push(onStart);
  }
  stop(): void {
    this.stops += 1;
  }
  level(): number {
    return 0;
  }
  playing(): boolean {
    return this.started.length > 0;
  }
  shape(): null {
    return null;
  }
  takeStress(): boolean {
    return false;
  }
  hold(): void {}
}

function setup() {
  const say = vi.fn();
  const player = new FakePlayer();
  return { say, player, voice: new ReplyVoice({ say }, player) };
}

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

describe('ReplyVoice', () => {
  it('shows each sentence when its audio starts, for the audio length', async () => {
    const { say, player, voice } = setup();
    voice.begin(true);
    voice.sentence(0, 'Hi!', 'Excited');
    expect(say).not.toHaveBeenCalled(); // waits for her voice
    voice.audio(0, 'wav');
    await flush();
    player.started[0](1.4);
    expect(say).toHaveBeenCalledWith('Hi!', 'Excited', 1.4);
  });

  it('shows sentences straight away without voice', () => {
    const { say, voice } = setup();
    voice.begin(false);
    voice.sentence(0, 'Hi!', 'Excited');
    expect(say).toHaveBeenCalledWith('Hi!', 'Excited');
  });

  it('after a voice failure, shows the silent sentences but keeps the ones with audio in sync', async () => {
    const { say, player, voice } = setup();
    voice.begin(true);
    voice.sentence(0, 'One.', 'Amused');
    voice.audio(0, 'wav');
    voice.sentence(1, 'Two.', 'Curious');
    voice.sentence(2, 'Three.', null);
    voice.voiceFailed();
    expect(say.mock.calls).toEqual([
      ['Two.', 'Curious'],
      ['Three.', null],
    ]);
    await flush();
    player.started[0](0.8);
    expect(say).toHaveBeenLastCalledWith('One.', 'Amused', 0.8);
    voice.sentence(3, 'Four.', null); // later sentences no longer wait
    expect(say).toHaveBeenLastCalledWith('Four.', null);
  });

  it('treats audio it cannot decode as a voice failure', async () => {
    const { say, player, voice } = setup();
    player.fail = true;
    voice.begin(true);
    voice.sentence(0, 'Hi!', null);
    voice.audio(0, 'garbage');
    await flush();
    expect(say).toHaveBeenCalledWith('Hi!', null);
  });

  it('a new reply stops the previous one', () => {
    const { player, voice } = setup();
    voice.begin(true);
    voice.begin(true);
    expect(player.stops).toBe(2);
  });

  it('counts how many sentences you heard, and is speaking while audio plays', async () => {
    const { player, voice } = setup();
    voice.begin(true);
    voice.sentence(0, 'One.', null);
    voice.sentence(1, 'Two.', null);
    voice.audio(0, 'wav');
    voice.audio(1, 'wav');
    await flush();
    player.started[0](1);
    expect(voice.spoken()).toBe(1);
    expect(voice.speaking()).toBe(true);
  });

  it('after being stopped, ignores the rest of that reply', async () => {
    const { say, player, voice } = setup();
    voice.begin(true);
    voice.stop();
    voice.sentence(0, 'Stale.', null);
    voice.audio(0, 'wav');
    await flush();
    expect(say).not.toHaveBeenCalled();
    expect(player.started).toEqual([]);
    expect(voice.speaking()).toBe(false);
  });
});

describe('ReplyVoice tones', () => {
  it('passes a sentence tone through to her face when the audio starts', async () => {
    const { say, player, voice } = setup();
    voice.begin(true);
    voice.sentence(0, 'Maybe so.', 'Curious', 'unsure');
    voice.audio(0, 'AAAA');
    await flush();
    player.started[0](1.5);
    expect(say).toHaveBeenCalledWith('Maybe so.', 'Curious', 1.5, 'unsure');
  });
});
