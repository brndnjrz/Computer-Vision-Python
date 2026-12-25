import type { Attention } from './Animator';
import type { Random } from './liveliness';

/**
 * Her side of a conversation, before she has a voice (Phase 3a): each sentence of her reply shows
 * its emotion for about as long as it takes to read. Phase 3b swaps reading time for the audio length.
 */

const READING_CHARS_PER_S = 14;
const MIN_SENTENCE_S = 1.2;
const MAX_SENTENCE_S = 7;

/** Seconds a sentence stays on her face. */
export function readingTime(text: string): number {
  return Math.min(MAX_SENTENCE_S, Math.max(MIN_SENTENCE_S, text.length / READING_CHARS_PER_S));
}

export interface Line {
  /** Emotion to show, or null for her ordinary talking face. */
  emotion: string | null;
  /** Seconds into this sentence. */
  t: number;
  duration: number;
}

/** Sentences waiting their turn. Each starts when the one before it ends. */
export class SpeechQueue {
  private queue: { emotion: string | null; duration: number }[] = [];
  private current: { emotion: string | null; duration: number; startedAt: number } | null = null;

  add(emotion: string | null, duration: number): void {
    this.queue.push({ emotion, duration });
  }

  clear(): void {
    this.queue = [];
    this.current = null;
  }

  get active(): boolean {
    return this.current !== null || this.queue.length > 0;
  }

  update(now: number): Line | null {
    if (this.current && now - this.current.startedAt >= this.current.duration) {
      const endedAt = this.current.startedAt + this.current.duration;
      this.current = null;
      const next = this.queue.shift();
      // Back to back: the next sentence starts exactly when this one ended.
      if (next) this.current = { ...next, startedAt: endedAt };
    }
    if (!this.current) {
      const next = this.queue.shift();
      if (!next) return null;
      this.current = { ...next, startedAt: now };
    }
    return { emotion: this.current.emotion, t: now - this.current.startedAt, duration: this.current.duration };
  }
}

/** Where she looks while thinking: up and off to one side, like people searching for words. */
export function thinkingGaze(random: Random = Math.random): Attention {
  const side = random() < 0.5 ? -1 : 1;
  return { x: side * (0.4 + random() * 0.15), y: 0.4 + random() * 0.1 };
}
