import { describe, expect, it } from 'vitest';
import {
  canCaptureStageVideo,
  listSupportedVideoMimeTypes,
  pickVideoMimeType,
  videoExtensionForMime,
} from './exportVideo';

describe('pickVideoMimeType', () => {
  it('prefers WebM VP9+Opus when audio tracks are present', () => {
    const supported = new Set([
      'video/mp4;codecs=avc1,mp4a.40.2',
      'video/webm;codecs=vp9,opus',
      'video/webm',
    ]);
    expect(pickVideoMimeType((t) => supported.has(t), true)).toBe('video/webm;codecs=vp9,opus');
  });

  it('chooses video-only candidates when no audio tracks are captured', () => {
    const supported = new Set(['video/webm;codecs=vp8', 'video/webm']);
    expect(pickVideoMimeType((t) => supported.has(t), false)).toBe('video/webm;codecs=vp8');
  });

  it('falls back to MP4 when WebM is unavailable', () => {
    expect(pickVideoMimeType((t) => t.startsWith('video/mp4'), true)).toBe('video/mp4;codecs=avc1,mp4a.40.2');
  });

  it('returns empty string when no candidates match', () => {
    expect(pickVideoMimeType(() => false)).toBe('');
  });

  it('includes default unconstrained fallback in mime queue', () => {
    const queue = listSupportedVideoMimeTypes(true, (t) => t === 'video/webm');
    expect(queue).toEqual(['video/webm', '']);
  });
});

describe('videoExtensionForMime', () => {
  it('maps mp4 and webm mime types accurately', () => {
    expect(videoExtensionForMime('video/mp4;codecs=avc1,mp4a.40.2')).toBe('mp4');
    expect(videoExtensionForMime('video/webm;codecs=vp9,opus')).toBe('webm');
    expect(videoExtensionForMime('')).toBe('webm');
  });
});

describe('canCaptureStageVideo', () => {
  it('returns false for missing canvas or missing capture APIs', () => {
    expect(canCaptureStageVideo(null)).toBe(false);
    const fakeCanvas = {} as HTMLCanvasElement;
    expect(canCaptureStageVideo(fakeCanvas)).toBe(false);
  });
});
