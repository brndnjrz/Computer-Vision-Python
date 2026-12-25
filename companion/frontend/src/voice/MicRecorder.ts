/** One push-to-talk recording, ready to send to the backend. */
export interface Recording {
  base64: string;
  mime: string;
  seconds: number;
}

/** What push-to-talk needs from a microphone. Tests swap in a fake. */
export interface RecorderLike {
  /** Resolves once it is actually recording. Rejects if the microphone can't be used. */
  start(): Promise<void>;
  /** Stops and returns what was recorded, or null if nothing was. */
  stop(): Promise<Recording | null>;
  /** Stops and throws the recording away. */
  cancel(): void;
}

/** Formats to try, best first. Chrome and Firefox record webm/opus; Safari records mp4. */
export const MIME_CANDIDATES = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg;codecs=opus'];

export function pickMimeType(isSupported: (type: string) => boolean): string | undefined {
  return MIME_CANDIDATES.find((type) => isSupported(type));
}

export function blobToBase64(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    // A data URL is "data:<type>;base64,<data>"; keep only the data.
    reader.onload = () => resolve(String(reader.result).slice(String(reader.result).indexOf(',') + 1));
    reader.onerror = () => reject(reader.error ?? new Error('Could not read the recording'));
    reader.readAsDataURL(blob);
  });
}

/** A short explanation of why the microphone couldn't be used. */
export function micErrorMessage(error: unknown): string {
  const name = error instanceof Error || error instanceof DOMException ? error.name : '';
  if (name === 'NotAllowedError' || name === 'SecurityError') {
    return "Microphone access is blocked. Allow it in the browser's site settings (the icon left of the address), then try again.";
  }
  if (name === 'NotFoundError' || name === 'OverconstrainedError') {
    return 'No microphone was found. Plug one in or pick one in System Settings > Sound > Input.';
  }
  if (name === 'NotReadableError') {
    return 'The microphone is busy in another app. Close that app or pick another input, then try again.';
  }
  if (typeof MediaRecorder === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
    return "This browser can't record audio. Try Chrome, Edge, Firefox or Safari.";
  }
  return "The microphone couldn't start. Try again.";
}

/**
 * Records from the microphone with MediaRecorder. The microphone is opened for each recording and
 * released straight after, so the browser's "mic in use" indicator is only on while you talk.
 */
export class MicRecorder implements RecorderLike {
  private stream: MediaStream | null = null;
  private recorder: MediaRecorder | null = null;
  private chunks: Blob[] = [];
  private startedAt = 0;
  private starting: Promise<void> | null = null;

  start(): Promise<void> {
    this.starting = this.open();
    return this.starting;
  }

  private async open(): Promise<void> {
    if (typeof MediaRecorder === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      throw new Error('MediaRecorder unavailable');
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const mimeType = pickMimeType((type) => MediaRecorder.isTypeSupported(type));
    const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    this.chunks = [];
    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) this.chunks.push(event.data);
    };
    recorder.start();
    this.stream = stream;
    this.recorder = recorder;
    this.startedAt = performance.now();
  }

  async stop(): Promise<Recording | null> {
    // Let go before the microphone opened: wait for it, then stop straight away (too short to send).
    await this.starting?.catch(() => undefined);
    const recorder = this.recorder;
    if (!recorder || recorder.state === 'inactive') {
      this.release();
      return null;
    }
    const seconds = (performance.now() - this.startedAt) / 1000;
    const stopped = new Promise<void>((resolve) => {
      recorder.onstop = () => resolve();
    });
    recorder.stop();
    await stopped;
    const mime = recorder.mimeType || this.chunks[0]?.type || 'audio/webm';
    const blob = new Blob(this.chunks, { type: mime });
    this.release();
    if (blob.size === 0) return null;
    return { base64: await blobToBase64(blob), mime, seconds };
  }

  cancel(): void {
    if (this.recorder && this.recorder.state !== 'inactive') {
      this.recorder.onstop = null;
      this.recorder.stop();
    }
    this.release();
  }

  private release(): void {
    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = null;
    this.recorder = null;
    this.chunks = [];
    this.starting = null;
  }
}
