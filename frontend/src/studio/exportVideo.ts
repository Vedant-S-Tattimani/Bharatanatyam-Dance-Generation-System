export interface RecordedStageVideo {
  url: string;
  filename: string;
  mimeType: string;
  ext: 'mp4' | 'webm';
  sizeBytes: number;
}

export interface StageRecorderHandle {
  stop: (cancel?: boolean) => void;
  readonly mimeType: string;
}

interface CapturableMediaElement extends HTMLAudioElement {
  captureStream?: () => MediaStream;
  mozCaptureStream?: () => MediaStream;
}

interface AudioCaptureBridge {
  ctx: AudioContext;
  dest: MediaStreamAudioDestinationNode;
}

export const VIDEO_AUDIO_MIME_CANDIDATES = [
  'video/webm;codecs=vp9,opus',
  'video/webm;codecs=vp8,opus',
  'video/webm',
  'video/mp4;codecs=avc1,mp4a.40.2',
  'video/mp4',
] as const;

export const VIDEO_ONLY_MIME_CANDIDATES = [
  'video/webm;codecs=vp9',
  'video/webm;codecs=vp8',
  'video/webm',
  'video/mp4;codecs=avc1',
  'video/mp4',
] as const;

const audioBridges = new WeakMap<HTMLAudioElement, AudioCaptureBridge>();

export function pickVideoMimeType(
  isTypeSupported: (type: string) => boolean = (t) =>
    typeof MediaRecorder !== 'undefined' && typeof MediaRecorder.isTypeSupported === 'function'
      ? MediaRecorder.isTypeSupported(t)
      : false,
  hasAudio = true,
): string {
  const candidates = hasAudio ? VIDEO_AUDIO_MIME_CANDIDATES : VIDEO_ONLY_MIME_CANDIDATES;
  return candidates.find((candidate) => isTypeSupported(candidate)) ?? '';
}

export function listSupportedVideoMimeTypes(
  hasAudio: boolean,
  isTypeSupported: (type: string) => boolean = (t) =>
    typeof MediaRecorder !== 'undefined' && typeof MediaRecorder.isTypeSupported === 'function'
      ? MediaRecorder.isTypeSupported(t)
      : false,
): string[] {
  const candidates = hasAudio ? VIDEO_AUDIO_MIME_CANDIDATES : VIDEO_ONLY_MIME_CANDIDATES;
  const supported = candidates.filter((candidate) => isTypeSupported(candidate));
  return [...supported, ''];
}

export function videoExtensionForMime(mimeType: string): 'mp4' | 'webm' {
  return mimeType.toLowerCase().includes('mp4') ? 'mp4' : 'webm';
}

export function canCaptureStageVideo(canvas: HTMLCanvasElement | null): boolean {
  return Boolean(
    canvas &&
      typeof canvas.captureStream === 'function' &&
      typeof MediaRecorder !== 'undefined',
  );
}

function getAudioCaptureTracks(audio: HTMLAudioElement): MediaStreamTrack[] {
  const media = audio as CapturableMediaElement;
  try {
    // Prefer Web Audio MediaStreamAudioDestinationNode: it drives a continuous
    // live Opus clock so Chromium MediaRecorder never stalls waiting on element frames.
    const AudioCtx =
      window.AudioContext ??
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (AudioCtx) {
      let bridge = audioBridges.get(audio);
      if (!bridge) {
        const ctx = new AudioCtx();
        const source = ctx.createMediaElementSource(audio);
        const dest = ctx.createMediaStreamDestination();
        source.connect(ctx.destination);
        source.connect(dest);
        bridge = { ctx, dest };
        audioBridges.set(audio, bridge);
      }
      if (bridge.ctx.state === 'suspended') {
        void bridge.ctx.resume();
      }
      const tracks = bridge.dest.stream.getAudioTracks();
      if (tracks.length > 0) return tracks;
    }

    if (typeof media.captureStream === 'function') {
      const captured = media.captureStream();
      const tracks = captured.getAudioTracks();
      if (tracks.length > 0) return tracks;
    } else if (typeof media.mozCaptureStream === 'function') {
      const captured = media.mozCaptureStream();
      const tracks = captured.getAudioTracks();
      if (tracks.length > 0) return tracks;
    }
  } catch {
    return [];
  }
  return [];
}

export interface StartStageRecordingOptions {
  canvas: HTMLCanvasElement;
  audio: HTMLAudioElement;
  jobId: string;
  fps?: number;
  videoBitsPerSecond?: number;
  onComplete: (video: RecordedStageVideo) => void;
  onError: (message: string) => void;
}

export function startStageVideoRecording({
  canvas,
  audio,
  jobId,
  fps = 30,
  videoBitsPerSecond = 6_000_000,
  onComplete,
  onError,
}: StartStageRecordingOptions): StageRecorderHandle {
  const stream = new MediaStream();
  const videoStream = canvas.captureStream(fps);
  for (const track of videoStream.getVideoTracks()) {
    stream.addTrack(track);
  }
  const audioTracks = getAudioCaptureTracks(audio);
  for (const track of audioTracks) {
    stream.addTrack(track);
  }

  const mimeQueue = listSupportedVideoMimeTypes(audioTracks.length > 0);
  let attemptIdx = 0;
  let activeRecorder: MediaRecorder | null = null;
  let activeMime = '';
  let finished = false;
  let aborted = false;

  const stopTracks = () => {
    audio.removeEventListener('ended', onAudioEnded);
    for (const track of videoStream.getTracks()) {
      track.stop();
    }
  };

  const onAudioEnded = () => {
    if (activeRecorder && activeRecorder.state === 'recording') {
      activeRecorder.stop();
    }
  };

  const tryStart = (): void => {
    if (finished || aborted) return;
    const candidate = mimeQueue[attemptIdx] ?? '';
    activeMime = candidate;
    let recorder: MediaRecorder;
    try {
      recorder = candidate
        ? new MediaRecorder(stream, { mimeType: candidate, videoBitsPerSecond })
        : new MediaRecorder(stream);
    } catch (cause) {
      if (attemptIdx + 1 < mimeQueue.length) {
        attemptIdx += 1;
        tryStart();
        return;
      }
      finished = true;
      stopTracks();
      onError(cause instanceof Error ? cause.message : 'Could not initialize browser video encoder.');
      return;
    }

    activeRecorder = recorder;
    const chunks: BlobPart[] = [];
    let errored = false;

    recorder.ondataavailable = (event: BlobEvent) => {
      if (event.data && event.data.size > 0) {
        chunks.push(event.data);
      }
    };

    recorder.onerror = (event: Event) => {
      errored = true;
      if (finished || aborted) return;
      if (chunks.length === 0 && attemptIdx + 1 < mimeQueue.length) {
        attemptIdx += 1;
        tryStart();
        return;
      }
      finished = true;
      stopTracks();
      const errObj = (event as Event & { error?: DOMException }).error;
      const detail = errObj?.message ? ` (${errObj.message})` : '';
      onError(`Stage video recording encountered a browser encoder error${detail}.`);
    };

    recorder.onstop = () => {
      if (finished || errored) return;
      finished = true;
      stopTracks();
      if (aborted) return;

      const actualMime = recorder.mimeType || activeMime || 'video/webm';
      const blob = new Blob(chunks, { type: actualMime });
      if (chunks.length === 0 || blob.size === 0) {
        onError('No stage video frames were captured.');
        return;
      }

      const ext = videoExtensionForMime(actualMime);
      const safeId = jobId.replace(/[^A-Za-z0-9_-]/g, '') || 'stage';
      onComplete({
        url: URL.createObjectURL(blob),
        filename: `nritya-3d-${safeId}.${ext}`,
        mimeType: actualMime,
        ext,
        sizeBytes: blob.size,
      });
    };

    try {
      recorder.start(250);
    } catch (cause) {
      errored = true;
      if (attemptIdx + 1 < mimeQueue.length) {
        attemptIdx += 1;
        tryStart();
        return;
      }
      finished = true;
      stopTracks();
      onError(cause instanceof Error ? cause.message : 'Could not start stage video recorder.');
    }
  };

  audio.pause();
  audio.currentTime = 0;
  audio.addEventListener('ended', onAudioEnded);
  tryStart();

  return {
    get mimeType() {
      return activeMime;
    },
    stop: (cancel = false) => {
      if (cancel) aborted = true;
      if (activeRecorder && activeRecorder.state === 'recording') {
        activeRecorder.stop();
      } else if (!finished) {
        finished = true;
        stopTracks();
      }
    },
  };
}
