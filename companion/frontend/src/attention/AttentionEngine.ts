import type { CueName, GestureName } from '../vision/types';

/**
 * The attention engine (Phase 5): decides *whether* and *how* she reacts to what she notices, so she
 * feels aware rather than twitchy.
 *
 * Everything she sees (your gestures, your face and body cues, you arriving or leaving) comes here
 * first, together with what she is doing (idle, listening, thinking, speaking). The engine then:
 *
 *   - picks the size of the reaction: a full-body gesture when she is free, only a face-and-head
 *     acknowledgement while she is talking, listening or thinking (no waving mid-answer)
 *   - stops repeats: the same gesture again soon gets a smaller answer, then none
 *   - spaces reactions out: one cue response at a time, each cue with its own cooldown
 *   - handles presence: standby when you leave, looking up and greeting you when you return
 *     (with a wave after a real absence, and on rare occasions a spoken welcome)
 *   - pauses her mid-reply when you look away: she finishes the sentence and waits for you,
 *     for a few seconds at most
 *
 * Pure logic with a clock passed in, so every rule is testable. It acts through AttentionOutput.
 */

export type Activity = 'idle' | 'listening' | 'thinking' | 'speaking';
export type Mode = 'engaged' | 'standby';

export interface AttentionOutput {
  /** A full gesture reaction (arm, fingers, face). */
  react(name: GestureName): void;
  /** A face-and-head response to a cue (smiling back, nodding back...). */
  respond(name: CueName): void;
  /** Nobody there (true) or someone is (false). */
  setStandby(on: boolean): void;
  /** Hold her voice after the current sentence (true), or carry on (false). */
  holdSpeech(on: boolean): void;
  /** Stop her reply: you left while she was talking. */
  stopSpeech(): void;
  /** Ask the backend whether she should welcome you back out loud (it keeps that rare). */
  greetAloud(awaySeconds: number): void;
}

/** What the engine decided about the last thing it saw, for the Vision panel. */
export interface Decision {
  at: number;
  input: string;
  outcome: string;
}

export interface AttentionStatus {
  mode: Mode;
  /** She paused her reply because you looked away. */
  waiting: boolean;
  decisions: Decision[];
}

// While she is busy, a gesture gets this face-only answer instead of her arm (none: just noticed).
export const ACKNOWLEDGE: Record<GestureName, CueName | null> = {
  wave: 'smile',
  thumbs_up: 'nod',
  thumbs_down: 'shake',
  peace: 'smile',
  fist: 'brows_raised',
  point_up: 'brows_raised',
  love: 'smile',
  open_palm: 'smile',
};

// The same gesture again within this window gets a smaller answer; a third time, none.
export const REPEAT_WINDOW_S = 8;
// Two full reactions never start closer together than this.
export const ARM_GAP_S = 1.2;

// Seconds before the same cue gets a response again.
export const CUE_COOLDOWN_S: Partial<Record<CueName, number>> = {
  smile: 8,
  nod: 4,
  brows_raised: 6,
  shake: 6,
  shrug: 6,
  lean_in: 20,
  looked_back: 10,
};
// Any two cue responses are at least this far apart (presence greetings excepted).
export const CUE_GAP_S = 2.5;

// Cues she lets pass while doing something: nodding back while she talks would be odd, and so would
// reacting to a raised brow or a shrug in the middle of her own sentence.
const IGNORED_WHILE: Record<Activity, ReadonlySet<CueName>> = {
  idle: new Set(),
  listening: new Set(['nod', 'shrug', 'lean_in']),
  thinking: new Set(['nod', 'brows_raised', 'shrug', 'lean_in']),
  speaking: new Set(['nod', 'brows_raised', 'shrug', 'lean_in']),
};

// Presence.
export const SHORT_ABSENCE_S = 15; // back this soon: just a "there you are", no wave
export const SPOKEN_GREETING_AWAY_S = 600; // the backend also checks this and keeps it rare
export const PAUSE_MAX_S = 4; // she waits this long for you to look back, then carries on

const MAX_DECISIONS = 6;

export class AttentionEngine {
  private activity: Activity = 'idle';
  private mode: Mode = 'engaged';
  private tracking = false;
  private everArrived = false;
  private leftAt: number | null = null;
  private waitingSince: number | null = null;
  private lastArmAt = -Infinity;
  private lastCueAt = -Infinity;
  private readonly lastCue = new Map<CueName, number>();
  private readonly gestureHistory = new Map<GestureName, number[]>();
  private readonly decisions: Decision[] = [];

  constructor(private readonly output: AttentionOutput) {}

  /**
   * Whether presence can be seen at all (face or body tracking running), and whether someone is
   * there. Without it she simply stays engaged; with it, an empty seat means standby until you arrive.
   * Cheap to call with every vision update.
   */
  setPresence(tracking: boolean, present: boolean): void {
    if (tracking === this.tracking) return;
    this.tracking = tracking;
    if (tracking && !present && this.mode === 'engaged') {
      this.mode = 'standby';
      this.output.setStandby(true);
    } else if (!tracking && this.mode === 'standby') {
      this.mode = 'engaged';
      this.output.setStandby(false);
    }
  }

  /** What she is doing right now. Cheap to call every frame. */
  setActivity(activity: Activity): void {
    if (activity === this.activity) return;
    this.activity = activity;
    if (activity !== 'speaking' && this.waitingSince !== null) this.stopWaiting();
  }

  /** Call every frame (or a few times a second) for the timers. */
  update(now: number): void {
    if (this.waitingSince !== null && now - this.waitingSince >= PAUSE_MAX_S) {
      // You are still looking away; maybe you are listening while doing something else.
      this.stopWaiting();
      this.note(now, 'still looking away', 'carried on talking');
    }
  }

  status(): AttentionStatus {
    return { mode: this.mode, waiting: this.waitingSince !== null, decisions: [...this.decisions] };
  }

  gesture(now: number, name: GestureName): void {
    const label = `gesture: ${name}`;
    if (this.mode === 'standby') {
      // A hand in view before the face is: someone is there after all, so answer it as usual.
      this.mode = 'engaged';
      this.output.setStandby(false);
    }
    const recent = (this.gestureHistory.get(name) ?? []).filter((t) => now - t < REPEAT_WINDOW_S);
    this.gestureHistory.set(name, [...recent, now]);

    if (recent.length >= 2) {
      this.note(now, label, 'ignored: you did that a moment ago');
      return;
    }
    const busy = this.activity !== 'idle';
    if (!busy && recent.length === 0 && now - this.lastArmAt >= ARM_GAP_S) {
      this.lastArmAt = now;
      this.output.react(name);
      this.note(now, label, 'full reaction');
      return;
    }
    const ack = ACKNOWLEDGE[name];
    if (ack === null) {
      this.note(now, label, 'noticed');
      return;
    }
    this.output.respond(ack);
    this.lastCueAt = now;
    const why = busy ? `she is ${this.activity}` : 'again so soon';
    this.note(now, label, `small answer (${why})`);
  }

  cue(now: number, name: CueName): void {
    const label = `noticed: ${name}`;
    switch (name) {
      case 'arrived':
        this.arrived(now);
        return;
      case 'left':
        this.left(now);
        return;
      case 'looked_away':
        if (this.activity === 'speaking' && this.mode === 'engaged') {
          this.waitingSince = now;
          this.output.holdSpeech(true);
          this.note(now, label, 'pausing after this sentence');
        } else {
          this.note(now, label, 'noticed');
        }
        return;
      case 'looked_back':
        if (this.waitingSince !== null) {
          this.stopWaiting();
          this.respondNow(now, 'looked_back');
          this.note(now, label, 'carrying on where she paused');
          return;
        }
        break;
      default:
        break;
    }

    if (IGNORED_WHILE[this.activity].has(name)) {
      this.note(now, label, `let pass (she is ${this.activity})`);
      return;
    }
    const cooldown = CUE_COOLDOWN_S[name];
    if (cooldown === undefined) {
      this.note(now, label, 'noticed');
      return;
    }
    const last = this.lastCue.get(name) ?? -Infinity;
    if (now - last < cooldown) {
      this.note(now, label, 'let pass (answered that recently)');
      return;
    }
    if (now - this.lastCueAt < CUE_GAP_S) {
      this.note(now, label, 'let pass (just responded to something)');
      return;
    }
    this.respondNow(now, name);
    this.note(now, label, 'responded');
  }

  private arrived(now: number): void {
    const away = this.leftAt === null ? null : now - this.leftAt;
    const first = !this.everArrived;
    this.everArrived = true;
    this.leftAt = null;
    this.mode = 'engaged';
    this.output.setStandby(false);

    if (away !== null && away < SHORT_ABSENCE_S) {
      this.respondNow(now, 'looked_back');
      this.note(now, 'noticed: arrived', 'there you are (short absence)');
      return;
    }
    this.respondNow(now, 'arrived');
    if (this.activity === 'idle' && now - this.lastArmAt >= ARM_GAP_S) {
      this.lastArmAt = now;
      this.gestureHistory.set('wave', [now]);
      this.output.react('wave');
    }
    if (!first && away !== null && away >= SPOKEN_GREETING_AWAY_S && this.activity === 'idle') {
      this.output.greetAloud(away);
      this.note(now, 'noticed: arrived', `greeted you (away ${Math.round(away / 60)} min, may say hello)`);
      return;
    }
    this.note(now, 'noticed: arrived', first ? 'greeted you' : 'welcomed you back');
  }

  private left(now: number): void {
    this.leftAt = now;
    this.mode = 'standby';
    this.waitingSince = null;
    this.output.holdSpeech(false);
    if (this.activity === 'speaking' || this.activity === 'thinking') {
      this.output.stopSpeech();
      this.note(now, 'noticed: left', 'stopped talking, resting');
    } else {
      this.note(now, 'noticed: left', 'resting until you are back');
    }
    this.output.setStandby(true);
  }

  private respondNow(now: number, name: CueName): void {
    this.lastCue.set(name, now);
    this.lastCueAt = now;
    this.output.respond(name);
  }

  private stopWaiting(): void {
    this.waitingSince = null;
    this.output.holdSpeech(false);
  }

  private note(at: number, input: string, outcome: string): void {
    this.decisions.unshift({ at, input, outcome });
    this.decisions.length = Math.min(this.decisions.length, MAX_DECISIONS);
  }
}
