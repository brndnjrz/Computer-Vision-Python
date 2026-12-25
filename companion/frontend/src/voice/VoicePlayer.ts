/**
 * Plays her voice: one WAV per sentence, strictly in order, with no gaps between sentences.
 * Also measures how loud she is right now, which drives her mouth.
 *
 * Browsers only allow sound after the user has interacted with the page, so call `unlock()` from
 * a click or key press (sending a message is one).
 */

export interface PlayerLike {
  unlock(): void;
  /** Queue sentence `index`. `onStart` runs when it actually begins playing. Rejects if it can't be decoded. */
  enqueue(index: number, wavBase64: string, onStart: (duration: number) => void): Promise<void>;
  /** Stop playing and forget everything queued. The next reply starts again at sentence 0. */
  stop(): void;
  /** Loudness right now, 0 (silent) to about 1. */
  level(): number;
}

function decodeBase64(data: string): ArrayBuffer {
  const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
  return bytes.buffer;
}

export class VoicePlayer implements PlayerLike {
  private context: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private samples: Float32Array<ArrayBuffer> | null = null;
  private readonly ready = new Map<number, { buffer: AudioBuffer; onStart: (duration: number) => void }>();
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

  async enqueue(index: number, wavBase64: string, onStart: (duration: number) => void): Promise<void> {
    this.unlock();
    const generation = this.generation;
    const buffer = await this.context!.decodeAudioData(decodeBase64(wavBase64));
    if (generation !== this.generation) return; // a newer reply started while this was decoding
    this.ready.set(index, { buffer, onStart });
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
    source.start();
    item.onStart(item.buffer.duration);
  }
}
