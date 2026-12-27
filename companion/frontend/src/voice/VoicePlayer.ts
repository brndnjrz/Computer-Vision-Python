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

// A stressed syllable: the mouth opens clearly wider than usual for this sentence, at a local peak.
const STRESS_SMOOTH_FRAMES = 1; // average with this many frames either side
const STRESS_PEAK_FRAMES = 6; // the widest point within this many frames either side (about 0.12 s)
const STRESS_MIN_OPEN = 0.25;
const STRESS_ABOVE_AVERAGE = 1.3; // compared with the typical syllable
const STRESS_MIN_GAP_S = 0.7;
// Every sentence already starts with a small nod (Animator), so stresses this early are skipped.
const STRESS_SKIP_START_S = 0.5;

/**
 * When (seconds into the sentence) she stresses a word, judged from how wide her mouth opens.
 * Known as soon as the sentence arrives, so her nods can be timed to land on the word, not after it.
 */
export function stressPoints(track: MouthTrack): number[] {
  const open = track.rows.map((row) => row.reduce((sum, v) => sum + v, 0) / 100);
  const smooth = open.map((_, i) => {
    let sum = 0;
    let count = 0;
    for (let j = i - STRESS_SMOOTH_FRAMES; j <= i + STRESS_SMOOTH_FRAMES; j += 1) {
      if (j >= 0 && j < open.length) {
        sum += open[j];
        count += 1;
      }
    }
    return sum / count;
  });
  const isPeak = (i: number, reach: number): boolean => {
    for (let j = Math.max(0, i - reach); j <= Math.min(smooth.length - 1, i + reach); j += 1) {
      if (smooth[j] > smooth[i] || (smooth[j] === smooth[i] && j < i)) return false;
    }
    return true;
  };
  // Each syllable's widest moment; a stressed one opens clearly wider than the typical syllable.
  const syllables = smooth.map((_, i) => i).filter((i) => smooth[i] > 0.05 && isPeak(i, 3));
  if (syllables.length === 0) return [];
  const typical = syllables.reduce((sum, i) => sum + smooth[i], 0) / syllables.length;
  const points: number[] = [];
  for (const i of syllables) {
    const t = i / track.fps;
    if (t < STRESS_SKIP_START_S || smooth[i] < STRESS_MIN_OPEN || smooth[i] < typical * STRESS_ABOVE_AVERAGE) continue;
    if (!isPeak(i, STRESS_PEAK_FRAMES)) continue;
    if (points.length === 0 || t - points[points.length - 1] >= STRESS_MIN_GAP_S) points.push(t);
  }
  return points;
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
  /**
   * Hold (true): finish the sentence she is on, then wait before starting the next one, for example
   * while you look away. Release (false) carries on. stop() also releases.
   */
  hold(on: boolean): void;
  /** Her mouth shape right now, from the sentence's track (null without one: then loudness drives it). */
  shape(): MouthShape | null;
  /**
   * True once for each stressed word, `lead` seconds before you hear it (needs the sentence's mouth
   * track). Lets her nod land on the word.
   */
  takeStress(lead: number): boolean;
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
  private stresses: number[] = [];
  private nextStress = 0;
  private startedAt = 0;
  private nextIndex = 0;
  private source: AudioBufferSourceNode | null = null;
  private generation = 0;
  private held = false;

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

  hold(on: boolean): void {
    this.held = on;
    if (!on) this.playNext();
  }

  stop(): void {
    this.held = false;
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
    return mouthAt(this.mouth, this.heardTime(this.context));
  }

  takeStress(lead: number): boolean {
    if (!this.context || !this.source || this.nextStress >= this.stresses.length) return false;
    if (this.heardTime(this.context) < this.stresses[this.nextStress] - lead) return false;
    this.nextStress += 1;
    return true;
  }

  /** Seconds into the current sentence that you are hearing right now. */
  private heardTime(context: AudioContext): number {
    // The sound you hear trails what the audio graph is playing by the output latency.
    return context.currentTime - this.startedAt - (context.outputLatency || 0);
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
    if (this.held || this.source || !this.context || !this.analyser) return;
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
    this.stresses = item.mouth ? stressPoints(item.mouth) : [];
    this.nextStress = 0;
    this.startedAt = this.context.currentTime;
    source.start(this.startedAt);
    item.onStart(item.buffer.duration);
  }
}
