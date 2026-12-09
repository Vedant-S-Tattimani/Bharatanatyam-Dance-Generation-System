let sharedContext: AudioContext | null = null;

export function getAudioContext(): AudioContext {
  if (sharedContext) return sharedContext;
  const Ctor =
    window.AudioContext ??
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!Ctor) throw new Error('Web Audio is not available in this browser.');
  sharedContext = new Ctor();
  return sharedContext;
}

export async function decodeAudioFile(file: File): Promise<AudioBuffer> {
  const bytes = await file.arrayBuffer();
  return getAudioContext().decodeAudioData(bytes.slice(0));
}

export async function decodeAudioUrl(url: string, signal?: AbortSignal): Promise<AudioBuffer> {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`Audio request failed with HTTP ${response.status}.`);
  const bytes = await response.arrayBuffer();
  if (signal?.aborted) throw new DOMException('Audio loading cancelled.', 'AbortError');
  return getAudioContext().decodeAudioData(bytes.slice(0));
}

/** Peak envelope for display only; values are normalised to 0..1. */
export function computePeaks(buffer: AudioBuffer, buckets = 900): Float32Array {
  const count = Math.max(32, Math.floor(buckets));
  const peaks = new Float32Array(count);
  const channels = Math.min(2, buffer.numberOfChannels);
  const frames = buffer.length;
  if (frames === 0) return peaks;

  for (let bucket = 0; bucket < count; bucket += 1) {
    const start = Math.floor((bucket / count) * frames);
    const end = Math.max(start + 1, Math.floor(((bucket + 1) / count) * frames));
    const stride = Math.max(1, Math.floor((end - start) / 48));
    let peak = 0;
    for (let channel = 0; channel < channels; channel += 1) {
      const data = buffer.getChannelData(channel);
      for (let i = start; i < end; i += stride) {
        const value = Math.abs(data[i] ?? 0);
        if (value > peak) peak = value;
      }
    }
    peaks[bucket] = peak;
  }

  let max = 0;
  for (const peak of peaks) if (peak > max) max = peak;
  if (max > 0) for (let i = 0; i < peaks.length; i += 1) peaks[i] = (peaks[i] ?? 0) / max;
  return peaks;
}

function writeAscii(view: DataView, offset: number, value: string): void {
  for (let i = 0; i < value.length; i += 1) view.setUint8(offset + i, value.charCodeAt(i));
}

/** Encode a slice of a decoded buffer as 16-bit PCM WAV. Used for honest client-side excerpting. */
export function audioBufferToWav(buffer: AudioBuffer, startSeconds: number, endSeconds: number): Blob {
  const sampleRate = buffer.sampleRate;
  const start = Math.max(0, Math.floor(startSeconds * sampleRate));
  const end = Math.min(buffer.length, Math.max(start + 1, Math.floor(endSeconds * sampleRate)));
  const frameCount = end - start;
  const channels = Math.min(2, Math.max(1, buffer.numberOfChannels));
  const bytesPerSample = 2;
  const blockAlign = channels * bytesPerSample;
  const dataBytes = frameCount * blockAlign;
  const arrayBuffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(arrayBuffer);

  writeAscii(view, 0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(view, 8, 'WAVE');
  writeAscii(view, 12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * blockAlign, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, 16, true);
  writeAscii(view, 36, 'data');
  view.setUint32(40, dataBytes, true);

  const channelData: Float32Array[] = [];
  for (let channel = 0; channel < channels; channel += 1) {
    channelData.push(buffer.getChannelData(channel));
  }

  let offset = 44;
  for (let frame = start; frame < end; frame += 1) {
    for (let channel = 0; channel < channels; channel += 1) {
      const sample = Math.max(-1, Math.min(1, channelData[channel]?.[frame] ?? 0));
      view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
      offset += 2;
    }
  }
  return new Blob([arrayBuffer], { type: 'audio/wav' });
}

/**
 * Trim the first N seconds in the browser before upload, because the engine has no duration
 * parameter. Returns the original file when it is already no longer than the excerpt.
 */
export async function trimAudioFile(file: File, seconds: number): Promise<File> {
  const buffer = await decodeAudioFile(file);
  if (buffer.duration <= seconds + 0.05) return file;
  const blob = audioBufferToWav(buffer, 0, seconds);
  const base = file.name.replace(/\.[^.]+$/, '') || 'excerpt';
  return new File([blob], `${base}-${Math.round(seconds)}s.wav`, { type: 'audio/wav' });
}
