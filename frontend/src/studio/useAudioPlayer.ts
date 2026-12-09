import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import { clamp } from '@/lib/format';

interface AudioPlayerOptions {
  fallbackDuration?: number;
  onFrame?: (time: number) => void;
}

export interface AudioPlayerApi {
  audioRef: RefObject<HTMLAudioElement | null>;
  src: string | null;
  setSource: (src: string | null) => void;
  playing: boolean;
  currentTime: number;
  duration: number;
  volume: number;
  muted: boolean;
  error: string | null;
  play: () => void;
  pause: () => void;
  toggle: () => void;
  seek: (time: number) => void;
  skip: (delta: number) => void;
  setVolume: (volume: number) => void;
  setMuted: (muted: boolean) => void;
  clearError: () => void;
}

/**
 * A small HTMLAudioElement controller. The animation loop drives the 3D stage at
 * display rate, while React state is refreshed at roughly 10 Hz for labels.
 * Duration falls back to the job duration when the media metadata is not available.
 */
export function useAudioPlayer({
  fallbackDuration = 0,
  onFrame,
}: AudioPlayerOptions = {}): AudioPlayerApi {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const srcRef = useRef<string | null>(null);
  const onFrameRef = useRef(onFrame);
  const fallbackRef = useRef(fallbackDuration);
  const timeRef = useRef(0);

  const [src, setSrc] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(fallbackDuration);
  const [volume, setVolumeState] = useState(0.85);
  const [muted, setMutedState] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    onFrameRef.current = onFrame;
  }, [onFrame]);

  useEffect(() => {
    fallbackRef.current = fallbackDuration;
  }, [fallbackDuration]);

  useEffect(() => {
    if (src === null) setDuration(fallbackDuration);
    else if (fallbackDuration > 0) {
      setDuration((current) => (current > 0 ? current : fallbackDuration));
    }
  }, [fallbackDuration, src]);

  const setSource = useCallback((next: string | null) => {
    srcRef.current = next;
    setSrc(next);
    setCurrentTime(0);
    timeRef.current = 0;
    setDuration(fallbackRef.current || 0);
    setPlaying(false);
    setError(null);
  }, []);

  const seek = useCallback((time: number) => {
    const audio = audioRef.current;
    const mediaDuration =
      audio && Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : 0;
    const total = mediaDuration || fallbackRef.current;
    if (total <= 0) return;
    const target = clamp(time, 0, total);
    if (audio && srcRef.current) {
      try {
        audio.currentTime = target;
      } catch {
        // Metadata may not be ready yet; the frame and label still track the target.
      }
    }
    timeRef.current = target;
    setCurrentTime(target);
    onFrameRef.current?.(target);
  }, []);

  const play = useCallback(() => {
    const audio = audioRef.current;
    if (!audio || !srcRef.current) return;
    setError(null);
    try {
      const promise = audio.play();
      if (promise) {
        promise.catch((cause: unknown) => {
          setPlaying(false);
          setError(
            cause instanceof DOMException && cause.name === 'NotAllowedError'
              ? 'The browser blocked playback. Press play again to allow audio.'
              : 'Audio playback could not start. The timeline still scrubs the stage.',
          );
        });
      }
    } catch {
      setPlaying(false);
      setError('Audio playback could not start. The timeline still scrubs the stage.');
    }
  }, []);

  const pause = useCallback(() => {
    audioRef.current?.pause();
    setPlaying(false);
  }, []);

  const toggle = useCallback(() => {
    const audio = audioRef.current;
    if (!audio) return;
    if (audio.paused) play();
    else pause();
  }, [pause, play]);

  const skip = useCallback(
    (delta: number) => {
      const audio = audioRef.current;
      const from =
        audio && Number.isFinite(audio.currentTime) && audio.currentTime > 0
          ? audio.currentTime
          : timeRef.current;
      seek(from + delta);
    },
    [seek],
  );

  const setVolume = useCallback((next: number) => {
    setVolumeState(clamp(next, 0, 1));
    if (next > 0) setMutedState(false);
  }, []);

  const setMuted = useCallback((next: boolean) => setMutedState(next), []);
  const clearError = useCallback(() => setError(null), []);

  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;

    const readDuration = () => {
      const value = Number(audio.duration);
      if (Number.isFinite(value) && value > 0) setDuration(value);
      else if (fallbackRef.current > 0) setDuration(fallbackRef.current);
    };
    const onPlay = () => {
      setPlaying(true);
      setError(null);
    };
    const onPause = () => setPlaying(false);
    const onEnded = () => {
      setPlaying(false);
      const value = Number(audio.duration);
      const total = Number.isFinite(value) && value > 0 ? value : fallbackRef.current;
      timeRef.current = total;
      setCurrentTime(total);
      onFrameRef.current?.(total);
    };
    const onError = () => {
      if (!srcRef.current) return;
      setPlaying(false);
      setError('The retained audio could not be decoded by this browser. The timeline can still move the stage.');
    };
    const onVolumeChange = () => {
      setVolumeState(audio.volume);
      setMutedState(audio.muted);
    };

    readDuration();
    audio.addEventListener('loadedmetadata', readDuration);
    audio.addEventListener('durationchange', readDuration);
    audio.addEventListener('play', onPlay);
    audio.addEventListener('pause', onPause);
    audio.addEventListener('ended', onEnded);
    audio.addEventListener('error', onError);
    audio.addEventListener('volumechange', onVolumeChange);

    return () => {
      audio.removeEventListener('loadedmetadata', readDuration);
      audio.removeEventListener('durationchange', readDuration);
      audio.removeEventListener('play', onPlay);
      audio.removeEventListener('pause', onPause);
      audio.removeEventListener('ended', onEnded);
      audio.removeEventListener('error', onError);
      audio.removeEventListener('volumechange', onVolumeChange);
    };
  }, []);

  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;
    audio.volume = volume;
    audio.muted = muted;
  }, [muted, volume]);

  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;
    if (src === null) {
      audio.pause();
      setPlaying(false);
      setCurrentTime(0);
      timeRef.current = 0;
    }
  }, [src]);

  useEffect(() => {
    if (!playing) return undefined;
    let frame = 0;
    let lastLabel = 0;

    const tick = (now: number) => {
      const audio = audioRef.current;
      if (!audio) return;
      const time = audio.currentTime;
      timeRef.current = time;
      onFrameRef.current?.(time);
      if (now - lastLabel > 90) {
        lastLabel = now;
        setCurrentTime(time);
      }
      frame = window.requestAnimationFrame(tick);
    };

    frame = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(frame);
  }, [playing]);

  return {
    audioRef,
    src,
    setSource,
    playing,
    currentTime,
    duration,
    volume,
    muted,
    error,
    play,
    pause,
    toggle,
    seek,
    skip,
    setVolume,
    setMuted,
    clearError,
  };
}
