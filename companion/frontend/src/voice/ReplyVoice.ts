import type { PlayerLike } from './VoicePlayer';

export interface SpeechOutput {
  /** Show a sentence on her face. With `duration`, for exactly that long (the audio length). */
  say(text: string, emotion: string | null, duration?: number): void;
}

/**
 * Keeps her face in step with her voice for one reply at a time.
 *
 * Text for a sentence arrives first and its audio shortly after. With voice on, the sentence waits
 * and her face changes when its audio starts playing, for exactly as long as it plays. With voice
 * off, or once the voice has failed, sentences show straight away for their reading time.
 */
export class ReplyVoice {
  private expectAudio = false;
  private readonly waiting = new Map<number, { text: string; emotion: string | null }>();
  /** Sentences whose audio has arrived; they keep waiting for it even if the voice fails later. */
  private readonly hasAudio = new Set<number>();

  constructor(
    private readonly output: SpeechOutput,
    private readonly player: PlayerLike,
  ) {}

  /** A new reply is starting. Stops anything still playing from the last one. */
  begin(withVoice: boolean): void {
    this.player.stop();
    this.waiting.clear();
    this.hasAudio.clear();
    this.expectAudio = withVoice;
  }

  sentence(index: number, text: string, emotion: string | null): void {
    if (this.expectAudio || this.hasAudio.has(index)) {
      this.waiting.set(index, { text, emotion });
    } else {
      this.output.say(text, emotion);
    }
  }

  audio(index: number, wavBase64: string): void {
    if (!this.expectAudio) return;
    this.hasAudio.add(index);
    this.player
      .enqueue(index, wavBase64, (duration) => {
        const line = this.waiting.get(index);
        if (!line) return;
        this.waiting.delete(index);
        this.output.say(line.text, line.emotion, duration);
      })
      .catch(() => {
        this.hasAudio.delete(index);
        this.voiceFailed();
      });
  }

  /** No more audio is coming for this reply: show the remaining sentences without it. */
  voiceFailed(): void {
    if (!this.expectAudio) return;
    this.expectAudio = false;
    const silent = [...this.waiting.entries()].filter(([i]) => !this.hasAudio.has(i)).sort(([a], [b]) => a - b);
    for (const [index, line] of silent) {
      this.waiting.delete(index);
      this.output.say(line.text, line.emotion);
    }
  }

  stop(): void {
    this.player.stop();
    this.waiting.clear();
    this.hasAudio.clear();
    this.expectAudio = false;
  }
}
