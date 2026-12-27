import type { Tone } from '../chat/types';
import type { MouthTrack, PlayerLike } from './VoicePlayer';

export interface SpeechOutput {
  /** Show a sentence on her face. With `duration`, for exactly that long (the audio length). */
  say(text: string, emotion: string | null, duration?: number, tone?: Tone | null): void;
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
  private readonly waiting = new Map<number, { text: string; emotion: string | null; tone: Tone | null }>();
  /** Sentences whose audio has arrived; they keep waiting for it even if the voice fails later. */
  private readonly hasAudio = new Set<number>();
  /** False after stop(): anything still arriving for that reply is dropped. */
  private open = true;
  /** How many of her sentences you have heard (or seen) so far in this reply. */
  private spokenCount = 0;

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
    this.open = true;
    this.spokenCount = 0;
  }

  /** Is she saying something right now? (With her voice off, she is never heard talking.) */
  speaking(): boolean {
    return this.open && this.player.playing();
  }

  /** How many of her sentences have started so far: what you heard before talking over her. */
  spoken(): number {
    return this.spokenCount;
  }

  sentence(index: number, text: string, emotion: string | null, tone: Tone | null = null): void {
    if (!this.open) return;
    if (this.expectAudio || this.hasAudio.has(index)) {
      this.waiting.set(index, { text, emotion, tone });
    } else {
      this.show(index, text, emotion, undefined, tone);
    }
  }

  audio(index: number, wavBase64: string, mouth: MouthTrack | null = null): void {
    if (!this.open || !this.expectAudio) return;
    this.hasAudio.add(index);
    this.player
      .enqueue(
        index,
        wavBase64,
        (duration) => {
          const line = this.waiting.get(index);
          if (!line) return;
          this.waiting.delete(index);
          this.show(index, line.text, line.emotion, duration, line.tone);
        },
        mouth,
      )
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
      this.show(index, line.text, line.emotion, undefined, line.tone);
    }
  }

  /** Stop this reply: silence her and drop anything still arriving for it. */
  stop(): void {
    this.player.stop();
    this.waiting.clear();
    this.hasAudio.clear();
    this.expectAudio = false;
    this.open = false;
  }

  private show(index: number, text: string, emotion: string | null, duration?: number, tone: Tone | null = null): void {
    this.spokenCount = Math.max(this.spokenCount, index + 1);
    if (tone) this.output.say(text, emotion, duration, tone);
    else if (duration === undefined) this.output.say(text, emotion);
    else this.output.say(text, emotion, duration);
  }
}
