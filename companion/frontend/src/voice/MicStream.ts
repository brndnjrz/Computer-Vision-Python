/**
 * The microphone for hands-free mode: raw audio, block by block, for as long as it is on.
 *
 * Raw samples (rather than MediaRecorder) let the detector judge each block as it arrives, and let
 * a turn include the half second before it was noticed, so your first word isn't cut off.
 */

export interface MicSource {
  /** Opens the microphone and calls `onBlock` for every block of samples. Resolves once it is listening. */
  start(onBlock: (samples: Float32Array, sampleRate: number) => void): Promise<void>;
  stop(): void;
}

const BLOCK = 1024; // about 21 ms at 48 kHz

// Runs on the audio thread. Collects the 128-sample frames the browser delivers into larger blocks.
const CAPTURE_WORKLET = `
class NovaCapture extends AudioWorkletProcessor {
  constructor() { super(); this.block = new Float32Array(${BLOCK}); this.filled = 0; }
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (channel) {
      let i = 0;
      while (i < channel.length) {
        const n = Math.min(channel.length - i, this.block.length - this.filled);
        this.block.set(channel.subarray(i, i + n), this.filled);
        this.filled += n; i += n;
        if (this.filled === this.block.length) { this.port.postMessage(this.block.slice(0)); this.filled = 0; }
      }
    }
    return true;
  }
}
registerProcessor('nova-capture', NovaCapture);
`;

export class MicStream implements MicSource {
  private stream: MediaStream | null = null;
  private context: AudioContext | null = null;
  private node: AudioWorkletNode | null = null;

  async start(onBlock: (samples: Float32Array, sampleRate: number) => void): Promise<void> {
    this.stop();
    if (!navigator.mediaDevices?.getUserMedia || typeof AudioWorkletNode === 'undefined') {
      throw new Error('Hands-free mode needs a browser with microphone access and AudioWorklet');
    }
    // Echo cancellation removes most of her voice from the microphone; the detector handles the rest.
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    let context: AudioContext | null = null;
    try {
      context = new AudioContext();
      const url = URL.createObjectURL(new Blob([CAPTURE_WORKLET], { type: 'application/javascript' }));
      try {
        await context.audioWorklet.addModule(url);
      } finally {
        URL.revokeObjectURL(url);
      }
      const node = new AudioWorkletNode(context, 'nova-capture', { numberOfOutputs: 0 });
      const sampleRate = context.sampleRate;
      node.port.onmessage = (event: MessageEvent<Float32Array>) => onBlock(event.data, sampleRate);
      context.createMediaStreamSource(stream).connect(node);
      if (context.state === 'suspended') await context.resume();
      this.stream = stream;
      this.context = context;
      this.node = node;
    } catch (error) {
      void context?.close();
      stream.getTracks().forEach((track) => track.stop());
      throw error;
    }
  }

  stop(): void {
    this.node?.port.close();
    this.node?.disconnect();
    void this.context?.close();
    this.stream?.getTracks().forEach((track) => track.stop());
    this.node = null;
    this.context = null;
    this.stream = null;
  }
}
