/**
 * Plays her voice: one WAV per sentence, strictly in order, with no gaps between sentences.
 * Also measures how loud she is right now, which drives her mouth.
 *
 * Browsers only allow sound after the user has interacted with the page, so call `unlock()` from
 * a click or key press (sending a message is one).
 */

import { CLOSED_MOUTH, type MouthShape, VISEME_NAMES } from '../character/expressions';

/** Her mouth shapes for one sentence, from the backend: rows of [aa, ih, ou, ee, oh] at 0-100. */
export interface MouthTrack {
  rows: number[][];
  fps: number;
}

/** The mouth shape `seconds` into a sentence, blending neighbouring frames so it moves smoothly. */
export function mouthAt(track: MouthTrack, seconds: number): MouthShape {
  const position = seconds * track.fps;
  const i = Math.floor(position);
  if (i < 0 || i >= track.rows.length) return { ...CLOSED_MOUTH };
  const next = track.rows[Math.min(i + 1, track.rows.length - 1)];
  const mix = position - i;
  const shape = { ...CLOSED_MOUTH };
  VISEME_NAMES.forEach((name, n) => {
    shape[name] = ((track.rows[i][n] ?? 0) * (1 - mix) + (next[n] ?? 0) * mix) / 100;
  });
  return shape;
}

export interface PlayerLike {
  unlock(): void;
  /** Queue sentence `index`. `onStart` runs when it actually begins playing. Rejects if it can't be decoded. */
  enqueue(index: number, wavBase64: string, onStart: (duration: number) => void, mouth?: MouthTrack | null): Promise<void>;
  /** Stop playing and forget everything queued. The next reply starts again at sentence 0. */
  stop(): void;
  /** Loudness right now, 0 (silent) to about 1. */
  level(): number;
  /** True while she is saying something, or has more queued to say. */
  playing(): boolean;
  /** Her mouth shape right now, from the sentence's track (null without one: then loudness drives it). */
  shape(): MouthShape | null;
}

function decodeBase64(data: string): ArrayBuffer {
  const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
  return bytes.buffer;
}

export class VoicePlayer implements PlayerLike {
  private context: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private samples: Float32Array<ArrayBuffer> | null = null;
  private readonly ready = new Map<
    number,
    { buffer: AudioBuffer; onStart: (duration: number) => void; mouth: MouthTrack | null }
  >();
  private mouth: MouthTrack | null = null;
  private startedAt = 0;
  private nextIndex = 0;
  private source: AudioBufferSourceNode | null = null;
  private generation = 0;

  unlock(): void {
    if (!this.context) {
      this.context = new AudioContext();
      this.analyser = this.context.createAnalyser();
      this.analyser.fftSize = 1024;
      this.analyser.connect(this.context.destination);
      this.samples = new Float32Array(this.analyser.fftSize);
    }
    if (this.context.state === 'suspended') void this.context.resume();
  }

  async enqueue(
    index: number,
    wavBase64: string,
    onStart: (duration: number) => void,
    mouth: MouthTrack | null = null,
  ): Promise<void> {
    this.unlock();
    const generation = this.generation;
    const buffer = await this.context!.decodeAudioData(decodeBase64(wavBase64));
    if (generation !== this.generation) return; // a newer reply started while this was decoding
    this.ready.set(index, { buffer, onStart, mouth });
    this.playNext();
  }

  stop(): void {
    this.generation += 1;
    this.ready.clear();
    this.nextIndex = 0;
    if (this.source) {
      this.source.onended = null;
      this.source.stop();
      this.source = null;
    }
  }

  shape(): MouthShape | null {
    if (!this.context || !this.source || !this.mouth) return null;
    // The sound you hear trails what the audio graph is playing by the output latency.
    const heard = this.context.currentTime - this.startedAt - (this.context.outputLatency || 0);
    return mouthAt(this.mouth, heard);
  }

  playing(): boolean {
    return this.source !== null || this.ready.size > 0;
  }

  level(): number {
    if (!this.analyser || !this.samples || !this.source) return 0;
    this.analyser.getFloatTimeDomainData(this.samples);
    let sum = 0;
    for (const v of this.samples) sum += v * v;
    return Math.sqrt(sum / this.samples.length);
  }

  private playNext(): void {
    if (this.source || !this.context || !this.analyser) return;
    const item = this.ready.get(this.nextIndex);
    if (!item) return;
    this.ready.delete(this.nextIndex);
    const source = this.context.createBufferSource();
    source.buffer = item.buffer;
    source.connect(this.analyser);
    source.onended = () => {
      if (this.source !== source) return;
      this.source = null;
      this.nextIndex += 1;
      this.playNext();
    };
    this.source = source;
    this.mouth = item.mouth;
    this.startedAt = this.context.currentTime;
    source.start(this.startedAt);
    item.onStart(item.buffer.duration);
  }
}
