/**
 * Notices when you start and stop talking, from the microphone's loudness alone.
 *
 * It learns the room's background noise and counts as speech anything clearly louder for a moment.
 * While she talks it also learns how much of her voice the microphone picks up (a lot from laptop
 * speakers, almost none with headphones or echo cancellation), so only you can interrupt her.
 * The background is the quietest moment of the last few seconds: speech always has small gaps
 * between words, steady noise (a fan, a hum) doesn't, so a fan is learned in seconds but you are not.
 * While she is talking, her own voice comes back through the speakers, so speech must also beat
 * her loudness and last a little longer before it counts: that is what lets you interrupt her
 * without her interrupting herself. Pure (no browser APIs), so it is easy to test.
 */

export interface DetectorSettings {
  /** Quietest loudness (RMS) that can count as speech, however quiet the room is. */
  minLevel: number;
  /** Speech must be this many times louder than the background noise. */
  noiseFactor: number;
  /** ...and, while she talks, this many times louder than the echo of her voice it expects. */
  echoMargin: number;
  /** Echo assumed before it has been measured: the microphone hears her at half her loudness. */
  initialEchoGain: number;
  /** Her loudest moment this far back counts (an echo arrives a little late and lingers). */
  echoHoldSeconds: number;
  /** Seconds of loudness before it counts as you talking. */
  startSeconds: number;
  /** The same while she is talking (her voice and short sounds shouldn't cut her off). */
  startSecondsOverHer: number;
  /** Seconds of quiet that mean you have finished. */
  endSilenceSeconds: number;
  /** Less speech than this is a cough or a click, not words. */
  minSpeechSeconds: number;
  /** A turn is cut off and sent after this long. */
  maxSeconds: number;
  /** How far back to look for the quietest moment (the background noise). */
  noiseWindowSeconds: number;
  /** After switching on, only listen to the room for this long before anything counts as speech. */
  calibrateSeconds: number;
}

export const DETECTOR: DetectorSettings = {
  minLevel: 0.012,
  noiseFactor: 3,
  echoMargin: 2.2,
  initialEchoGain: 0.5,
  echoHoldSeconds: 0.3,
  startSeconds: 0.18,
  startSecondsOverHer: 0.35,
  endSilenceSeconds: 0.8,
  minSpeechSeconds: 0.35,
  maxSeconds: 30,
  noiseWindowSeconds: 3,
  calibrateSeconds: 0.5,
};

/** Below this, she counts as silent (her voice level comes from the player, 0 when quiet). */
const HER_SILENCE = 0.005;
/** Once you're talking, quieter syllables still count (so a soft word doesn't end your turn). */
const HOLD_FACTOR = 0.7;
/** How fast the echo estimate follows what the microphone hears of her (per second): up, down. */
const ECHO_RISE = 1.5;
const ECHO_FALL = 0.4;
const MIN_ECHO_GAIN = 0.03;

export type DetectorEvent = 'start' | 'end' | 'discard';

export class SpeechDetector {
  /** The room's background loudness. */
  noiseFloor = 0.004;
  private clock = 0;
  private readonly recent: { at: number; level: number }[] = [];
  private readonly herRecent: { at: number; level: number }[] = [];
  /** How loud the microphone hears her, relative to how loud she plays. */
  echoGain: number;
  private talking = false;
  private loudFor = 0;
  private quietFor = 0;
  private voicedFor = 0;
  private talkingFor = 0;

  constructor(private readonly settings: DetectorSettings = DETECTOR) {
    this.echoGain = settings.initialEchoGain;
  }

  get isTalking(): boolean {
    return this.talking;
  }

  /** What loudness counts as speech right now, given how loud she has been just now. */
  threshold(herLevel = this.herPeak()): number {
    const { minLevel, noiseFactor, echoMargin } = this.settings;
    return Math.max(minLevel, this.noiseFloor * noiseFactor, herLevel * this.echoGain * echoMargin);
  }

  /**
   * Feed one short block of microphone audio.
   * @param level its loudness (RMS)
   * @param seconds how long the block is
   * @param herLevel how loud her voice is right now (0 when she is quiet)
   * @returns 'start' when you start talking, 'end' when you finish, 'discard' for a too-short sound
   */
  feed(level: number, seconds: number, herLevel = 0): DetectorEvent | null {
    const s = this.settings;
    this.clock += seconds;
    // Learn the background, but not from her voice: it would make you harder to hear after she stops.
    if (herLevel < HER_SILENCE) this.learnNoise(level);
    const herPeak = this.trackHer(herLevel);
    const threshold = this.threshold(herPeak);
    // While she talks and the sound is explained by her echo, learn how strong that echo is.
    if (!this.talking && herPeak >= HER_SILENCE && level <= threshold) this.learnEcho(level / herPeak, seconds);

    if (!this.talking) {
      if (this.clock < s.calibrateSeconds) return null;
      if (level > threshold) {
        this.loudFor += seconds;
      } else {
        this.loudFor = Math.max(0, this.loudFor - seconds * 2); // brief dips are forgiven
      }
      const needed = herLevel >= HER_SILENCE ? s.startSecondsOverHer : s.startSeconds;
      if (this.loudFor < needed) return null;
      this.talking = true;
      this.voicedFor = this.loudFor;
      this.talkingFor = this.loudFor;
      this.loudFor = 0;
      this.quietFor = 0;
      return 'start';
    }

    this.talkingFor += seconds;
    if (level > threshold * HOLD_FACTOR) {
      this.voicedFor += seconds;
      this.quietFor = 0;
    } else {
      this.quietFor += seconds;
    }
    if (this.quietFor < s.endSilenceSeconds && this.talkingFor < s.maxSeconds) return null;
    this.talking = false;
    const enough = this.voicedFor >= s.minSpeechSeconds;
    this.voicedFor = 0;
    this.talkingFor = 0;
    return enough ? 'end' : 'discard';
  }

  /** Stop listening to the current turn without an event (for example when turning hands-free off). */
  reset(): void {
    this.talking = false;
    this.loudFor = this.quietFor = this.voicedFor = this.talkingFor = 0;
  }

  private herPeak(): number {
    let peak = 0;
    for (const entry of this.herRecent) peak = Math.max(peak, entry.level);
    return peak;
  }

  private trackHer(level: number): number {
    this.herRecent.push({ at: this.clock, level });
    const since = this.clock - this.settings.echoHoldSeconds;
    while (this.herRecent.length > 1 && this.herRecent[0].at < since) this.herRecent.shift();
    return this.herPeak();
  }

  private learnEcho(ratio: number, seconds: number): void {
    const rate = ratio > this.echoGain ? ECHO_RISE : ECHO_FALL;
    this.echoGain += (ratio - this.echoGain) * Math.min(1, rate * seconds);
    this.echoGain = Math.max(MIN_ECHO_GAIN, this.echoGain);
  }

  private learnNoise(level: number): void {
    this.recent.push({ at: this.clock, level });
    const since = this.clock - this.settings.noiseWindowSeconds;
    while (this.recent.length > 1 && this.recent[0].at < since) this.recent.shift();
    let quietest = Infinity;
    for (const entry of this.recent) quietest = Math.min(quietest, entry.level);
    this.noiseFloor = Math.max(0.0005, quietest);
  }
}

export function rms(samples: Float32Array): number {
  let sum = 0;
  for (const v of samples) sum += v * v;
  return samples.length ? Math.sqrt(sum / samples.length) : 0;
}
