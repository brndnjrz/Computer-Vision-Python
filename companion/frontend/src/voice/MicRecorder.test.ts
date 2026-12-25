import { describe, expect, it } from 'vitest';

import { blobToBase64, micErrorMessage, pickMimeType } from './MicRecorder';

describe('pickMimeType', () => {
  it('prefers webm/opus, and falls back to mp4 for Safari', () => {
    expect(pickMimeType(() => true)).toBe('audio/webm;codecs=opus');
    expect(pickMimeType((type) => type === 'audio/mp4')).toBe('audio/mp4');
    expect(pickMimeType(() => false)).toBeUndefined();
  });
});

describe('blobToBase64', () => {
  it('encodes the recording', async () => {
    expect(await blobToBase64(new Blob(['RIFF']))).toBe(btoa('RIFF'));
  });

  it('copes with recordings larger than one chunk', async () => {
    const bytes = new Uint8Array(100_000).map((_, i) => i % 256);
    const encoded = await blobToBase64(new Blob([bytes]));
    const decoded = Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0));
    expect(decoded).toEqual(bytes);
  });
});

describe('micErrorMessage', () => {
  it('explains a blocked microphone', () => {
    expect(micErrorMessage(new DOMException('denied', 'NotAllowedError'))).toMatch(/blocked/);
  });

  it('explains a missing microphone', () => {
    expect(micErrorMessage(new DOMException('none', 'NotFoundError'))).toMatch(/No microphone/);
  });
});
