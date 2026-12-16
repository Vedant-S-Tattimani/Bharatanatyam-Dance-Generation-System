import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import { clamp } from '@/lib/format';

export type AudioStatus = 'idle' | 'loading' | 'ready' | 'error';
export type ClockMode = 'audio-pll' | 'silent-clock' | 'buffering';

export interface AudioSyncMetrics {
  clockMode: ClockMode;
  audioStatus: AudioStatus;
  playing: boolean;
  completed: boolean;
  loopCount: number;
  masterTimeS: number;
  audioTimeS: number;
  lastDriftMs: number;
  meanDriftMs: number;
  maxDriftMs: number;
  driftSamples: number;
  missedFrames: number;
  interruptions: number;
  audioErrors: number;
}

interface AudioPlayerOptions {
  fallbackDuration?: number;
  initialLoop?: boolean;
  onFrame?: (time: number) => void;
}

export interface AudioPlayerApi {
  audioRef: RefObject<HTMLAudioElement | null>;
  src: string | null;
  setSource: (src: string | null) => void;
  playing: boolean;
  completed: boolean;
  audioStatus: AudioStatus;
  currentTime: number;
  duration: number;
  volume: number;
  muted: boolean;
  playbackRate: number;
  loop: boolean;
  error: string | null;
  play: () => void;
  pause: () => void;
  toggle: () => void;
  seek: (time: number) => void;
  skip: (delta: number) => void;
  retryAudio: () => void;
  setVolume: (volume: number) => void;
  setMuted: (muted: boolean) => void;
  setPlaybackRate: (rate: number) => void;
  setLoop: (loop: boolean) => void;
  clearError: () => void;
  getSyncMetrics: () => AudioSyncMetrics;
}

const PLL_GAIN = 0.14;
const HARD_RESYNC_THRESHOLD_S = 0.045;
const LOOP_EDGE_GUARD_S = 0.08;
const DROPPED_FRAME_MS = 50;

export interface MasterClockStepInput {
  waitingForAudioStart?: boolean;
  baseMediaS: number;
  basePerfMs: number;
  nowMs: number;
  playbackRate: number;
  totalDurationS: number;
  loop: boolean;
}

export interface MasterClockStepResult {
  nextTimeS: number;
  baseMediaS: number;
  basePerfMs: number;
  wrapped: boolean;
  completed: boolean;
}

/** Advance the deterministic master clock and apply synchronous loop/completion semantics. */
export function computeMasterClockStep(input: MasterClockStepInput): MasterClockStepResult {
  if (input.waitingForAudioStart) {
    return { nextTimeS: 0, baseMediaS: 0, basePerfMs: input.nowMs, wrapped: false, completed: false };
  }
  const rawTime =
    input.baseMediaS + ((input.nowMs - input.basePerfMs) / 1000) * input.playbackRate;
  const total = input.totalDurationS;
  if (total > 0 && rawTime >= total) {
    if (input.loop) {
      const wrappedTime = rawTime % total;
      return {
        nextTimeS: wrappedTime,
        baseMediaS: wrappedTime,
        basePerfMs: input.nowMs,
        wrapped: true,
        completed: false,
      };
    }
    return {
      nextTimeS: total,
      baseMediaS: total,
      basePerfMs: input.nowMs,
      wrapped: false,
      completed: true,
    };
  }
  return {
    nextTimeS: Math.max(0, rawTime),
    baseMediaS: input.baseMediaS,
    basePerfMs: input.basePerfMs,
    wrapped: false,
    completed: false,
  };
}

export interface PllPhaseInput {
  mediaTimeS: number;
  masterTimeS: number;
  baseMediaS: number;
  basePerfMs: number;
  nowMs: number;
  totalDurationS: number;
}

export interface PllPhaseResult {
  nextTimeS: number;
  baseMediaS: number;
  basePerfMs: number;
  driftMs: number | null;
  action: 'edge-skip' | 'pll-adjust' | 'hard-resync' | 'rewind-audio';
}

/** Phase-lock master clock smoothly toward live audio hardware time outside loop boundaries. */
export function computePllPhaseCorrection(input: PllPhaseInput): PllPhaseResult {
  const { mediaTimeS, masterTimeS, baseMediaS, basePerfMs, nowMs, totalDurationS } = input;
  const nearLoopBoundary =
    totalDurationS > 0 &&
    (masterTimeS < LOOP_EDGE_GUARD_S ||
      masterTimeS > totalDurationS - LOOP_EDGE_GUARD_S ||
      mediaTimeS > totalDurationS - LOOP_EDGE_GUARD_S);

  if (nearLoopBoundary) {
    return { nextTimeS: masterTimeS, baseMediaS, basePerfMs, driftMs: null, action: 'edge-skip' };
  }

  const driftS = mediaTimeS - masterTimeS;
  const driftMs = Math.abs(driftS) * 1000;
  if (Math.abs(driftS) <= HARD_RESYNC_THRESHOLD_S) {
    return {
      nextTimeS: masterTimeS + driftS * PLL_GAIN,
      baseMediaS: baseMediaS + driftS * PLL_GAIN,
      basePerfMs,
      driftMs,
      action: 'pll-adjust',
    };
  }
  if (mediaTimeS < 0.04 && masterTimeS > 0.25) {
    return { nextTimeS: masterTimeS, baseMediaS, basePerfMs, driftMs, action: 'rewind-audio' };
  }
  return {
    nextTimeS: mediaTimeS,
    baseMediaS: mediaTimeS,
    basePerfMs: nowMs,
    driftMs,
    action: 'hard-resync',
  };
}

/**
 * Deterministic shared playback clock driving both Three.js animation and UI.
 * Uses a single monotonic performance.now() anchor gently phase-locked (PLL) to
 * hardware HTMLAudioElement.currentTime when media playback is active, wrapping
 * identically at sequence duration_s and recovering cleanly across buffering,
 * tab visibility switches, playback-rate shifts, or failed audio loads.
 */
export function useAudioPlayer({
  fallbackDuration = 0,
  initialLoop = false,
  onFrame,
}: AudioPlayerOptions = {}): AudioPlayerApi {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const srcRef = useRef<string | null>(null);
  const retryAbortRef = useRef<AbortController | null>(null);
  const onFrameRef = useRef(onFrame);
  const fallbackRef = useRef(fallbackDuration);

  const timeRef = useRef(0);
  const baseMediaSRef = useRef(0);
  const basePerfMsRef = useRef(0);
  const prevTickNowRef = useRef(0);
  const lastMediaTimeRef = useRef(-1);
  const lastMediaReadMsRef = useRef(0);
  const useSilentClockRef = useRef(false);
  const clockModeRef = useRef<ClockMode>('silent-clock');
  const playbackRateRef = useRef(1);
  const loopRef = useRef(initialLoop);
  const playingRef = useRef(false);
  const playPendingRef = useRef(false);

  const loopCountRef = useRef(0);
  const missedFramesRef = useRef(0);
  const interruptionsRef = useRef(0);
  const audioErrorsRef = useRef(0);
  const driftSamplesRef = useRef(0);
  const driftSumMsRef = useRef(0);
  const maxDriftMsRef = useRef(0);
  const lastDriftMsRef = useRef(0);
  const completedRef = useRef(false);
  const audioStatusRef = useRef<AudioStatus>('idle');

  const [src, setSrc] = useState<string | null>(null);
  const [playing, setPlayingState] = useState(false);
  const [completed, setCompletedState] = useState(false);
  const [audioStatus, setAudioStatusState] = useState<AudioStatus>('idle');
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(fallbackDuration);
  const [volume, setVolumeState] = useState(0.85);
  const [muted, setMutedState] = useState(false);
  const [playbackRate, setPlaybackRateState] = useState(1);
  const [loop, setLoopState] = useState(initialLoop);
  const [error, setError] = useState<string | null>(null);

  const setPlaying = useCallback((next: boolean) => {
    playingRef.current = next;
    setPlayingState(next);
  }, []);

  const setCompleted = useCallback((next: boolean) => {
    completedRef.current = next;
    setCompletedState(next);
  }, []);

  const setAudioStatus = useCallback((next: AudioStatus) => {
    audioStatusRef.current = next;
    setAudioStatusState(next);
  }, []);

  const resolveDuration = useCallback((): number => {
    const audio = audioRef.current;
    const mediaDur = audio && Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : 0;
    return fallbackRef.current > 0 ? fallbackRef.current : mediaDur;
  }, []);

  useEffect(() => {
    onFrameRef.current = onFrame;
  }, [onFrame]);

  useEffect(() => {
    fallbackRef.current = fallbackDuration;
  }, [fallbackDuration]);

  useEffect(() => {
    const now = performance.now();
    baseMediaSRef.current = timeRef.current;
    basePerfMsRef.current = now;
    playbackRateRef.current = playbackRate;
    const audio = audioRef.current;
    if (audio) audio.playbackRate = playbackRate;
  }, [playbackRate]);

  useEffect(() => {
    loopRef.current = loop;
    const audio = audioRef.current;
    if (audio) audio.loop = loop;
  }, [loop]);

  useEffect(() => {
    if (src === null) setDuration(fallbackDuration);
    else if (fallbackDuration > 0) {
      setDuration(fallbackDuration);
    }
  }, [fallbackDuration, src]);

  const resetSyncStats = useCallback(() => {
    loopCountRef.current = 0;
    missedFramesRef.current = 0;
    interruptionsRef.current = 0;
    driftSamplesRef.current = 0;
    driftSumMsRef.current = 0;
    maxDriftMsRef.current = 0;
    lastDriftMsRef.current = 0;
  }, []);

  const setSource = useCallback(
    (next: string | null) => {
      retryAbortRef.current?.abort();
      retryAbortRef.current = null;
      const audio = audioRef.current;
      if (audio) {
        try {
          audio.pause();
          audio.currentTime = 0;
        } catch {
          // Ignore reset errors on uninitialized media elements.
        }
      }
      playPendingRef.current = false;
      srcRef.current = next;
      useSilentClockRef.current = next === null;
      clockModeRef.current = next === null ? 'silent-clock' : 'buffering';
      lastMediaTimeRef.current = -1;
      lastMediaReadMsRef.current = 0;
      timeRef.current = 0;
      baseMediaSRef.current = 0;
      basePerfMsRef.current = performance.now();
      prevTickNowRef.current = 0;
      resetSyncStats();
      setSrc(next);
      setAudioStatus(next === null ? 'idle' : 'loading');
      setCurrentTime(0);
      setDuration(fallbackRef.current || 0);
      setPlaying(false);
      setCompleted(false);
      setError(null);
      onFrameRef.current?.(0);
    },
    [resetSyncStats, setAudioStatus, setCompleted, setPlaying],
  );

  const seek = useCallback(
    (time: number) => {
      const total = resolveDuration();
      if (total <= 0) return;
      const target = clamp(time, 0, total);
      const now = performance.now();
      baseMediaSRef.current = target;
      basePerfMsRef.current = now;
      prevTickNowRef.current = now;
      timeRef.current = target;
      lastMediaTimeRef.current = target;
      lastMediaReadMsRef.current = now;

      const isDone = target >= total - 1e-4 && !loopRef.current;
      setCompleted(isDone);
      if (isDone && playingRef.current) {
        audioRef.current?.pause();
        setPlaying(false);
      }

      const audio = audioRef.current;
      if (audio && srcRef.current && audioStatusRef.current !== 'error') {
        try {
          const mediaDur = Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : total;
          audio.currentTime = clamp(target, 0, mediaDur);
        } catch {
          // Metadata may not be ready yet; delayed canplay handler will seek.
        }
      }
      setCurrentTime(target);
      onFrameRef.current?.(target);
    },
    [resolveDuration, setCompleted, setPlaying],
  );

  const play = useCallback(() => {
    if (playingRef.current || playPendingRef.current) return;
    const audio = audioRef.current;
    const total = resolveDuration();
    if (completedRef.current || (total > 0 && timeRef.current >= total - 1e-3)) {
      timeRef.current = 0;
      baseMediaSRef.current = 0;
      if (audio && srcRef.current) {
        try {
          audio.currentTime = 0;
        } catch {
          // Ignore seek failures before metadata load.
        }
      }
      setCurrentTime(0);
      onFrameRef.current?.(0);
    }

    setCompleted(false);
    if (audioStatusRef.current !== 'error') setError(null);
    const now = performance.now();
    baseMediaSRef.current = timeRef.current;
    basePerfMsRef.current = now;
    prevTickNowRef.current = now;
    lastMediaTimeRef.current = audio ? audio.currentTime : -1;
    lastMediaReadMsRef.current = now;

    if (!audio || !srcRef.current || audioStatusRef.current === 'error') {
      useSilentClockRef.current = true;
      clockModeRef.current = 'silent-clock';
      setPlaying(true);
      return;
    }

    useSilentClockRef.current = false;
    clockModeRef.current = audio.readyState >= 2 ? 'audio-pll' : 'buffering';
    try {
      audio.loop = loopRef.current;
      audio.playbackRate = playbackRateRef.current;
      if (audio.readyState >= 2 && Math.abs(audio.currentTime - timeRef.current) > HARD_RESYNC_THRESHOLD_S) {
        const mediaDur = Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : timeRef.current;
        audio.currentTime = clamp(timeRef.current, 0, mediaDur);
      }
      const promise = audio.play();
      setPlaying(true);
      if (promise) {
        playPendingRef.current = true;
        promise
          .then(() => {
            playPendingRef.current = false;
            if (!playingRef.current) {
              audio.pause();
            }
          })
          .catch(() => {
            playPendingRef.current = false;
            useSilentClockRef.current = true;
            clockModeRef.current = 'silent-clock';
          });
      }
    } catch {
      playPendingRef.current = false;
      useSilentClockRef.current = true;
      clockModeRef.current = 'silent-clock';
      setPlaying(true);
    }
  }, [resolveDuration, setCompleted, setPlaying]);

  const pause = useCallback(() => {
    playPendingRef.current = false;
    const now = performance.now();
    baseMediaSRef.current = timeRef.current;
    basePerfMsRef.current = now;
    useSilentClockRef.current = false;
    audioRef.current?.pause();
    setPlaying(false);
  }, [setPlaying]);

  const toggle = useCallback(() => {
    if (playingRef.current) pause();
    else play();
  }, [pause, play]);

  const skip = useCallback(
    (delta: number) => {
      seek(timeRef.current + delta);
    },
    [seek],
  );

  const retryAudio = useCallback(() => {
    const audio = audioRef.current;
    const activeUrl = srcRef.current;
    if (!audio || !activeUrl) return;
    retryAbortRef.current?.abort();
    const controller = new AbortController();
    retryAbortRef.current = controller;
    const targetTime = timeRef.current;
    useSilentClockRef.current = false;
    setError(null);
    setAudioStatus('loading');
    clockModeRef.current = 'buffering';
    const baseClean = activeUrl.replace(/([?&])retry=\d+(&|$)/, (_, sep: string, tail: string) => (tail ? sep : ''));
    const bust = `${baseClean}${baseClean.includes('?') ? '&' : '?'}retry=${Date.now()}`;
    setSrc(bust);
    audio.src = bust;
    audio.load();
    audio.addEventListener(
      'canplay',
      () => {
        try {
          const mediaDur = Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : targetTime;
          audio.currentTime = clamp(targetTime, 0, mediaDur);
          audio.playbackRate = playbackRateRef.current;
          if (playingRef.current) {
            void audio.play().catch(() => {
              useSilentClockRef.current = true;
              clockModeRef.current = 'silent-clock';
            });
          }
        } catch {
          // Ignore seek edge failure.
        }
      },
      { once: true, signal: controller.signal },
    );
  }, [setAudioStatus]);

  const setVolume = useCallback((next: number) => {
    setVolumeState(clamp(next, 0, 1));
    if (next > 0) setMutedState(false);
  }, []);

  const setMuted = useCallback((next: boolean) => setMutedState(next), []);
  const setPlaybackRate = useCallback((rate: number) => setPlaybackRateState(clamp(rate, 0.25, 2)), []);
  const setLoop = useCallback((next: boolean) => setLoopState(next), []);
  const clearError = useCallback(() => setError(null), []);

  const getSyncMetrics = useCallback((): AudioSyncMetrics => {
    const audio = audioRef.current;
    const samples = driftSamplesRef.current;
    return {
      clockMode: clockModeRef.current,
      audioStatus: audioStatusRef.current,
      playing: playingRef.current,
      completed: completedRef.current,
      loopCount: loopCountRef.current,
      masterTimeS: Number(timeRef.current.toFixed(4)),
      audioTimeS: audio ? Number(audio.currentTime.toFixed(4)) : 0,
      lastDriftMs: Number(lastDriftMsRef.current.toFixed(2)),
      meanDriftMs: Number((samples > 0 ? driftSumMsRef.current / samples : 0).toFixed(2)),
      maxDriftMs: Number(maxDriftMsRef.current.toFixed(2)),
      driftSamples: samples,
      missedFrames: missedFramesRef.current,
      interruptions: interruptionsRef.current,
      audioErrors: audioErrorsRef.current,
    };
  }, []);

  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;

    const readDuration = () => {
      const value = Number(audio.duration);
      if (fallbackRef.current > 0) setDuration(fallbackRef.current);
      else if (Number.isFinite(value) && value > 0) setDuration(value);
    };
    const onCanPlay = () => {
      if (!srcRef.current) return;
      setAudioStatus('ready');
      setError(null);
      if (playingRef.current && !useSilentClockRef.current) {
        const mediaDur = Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : timeRef.current;
        if (Math.abs(audio.currentTime - timeRef.current) > HARD_RESYNC_THRESHOLD_S) {
          try {
            audio.currentTime = clamp(timeRef.current, 0, mediaDur);
          } catch {
            // Ignore pre-seek errors.
          }
        }
        clockModeRef.current = 'audio-pll';
        if (audio.paused) {
          void audio.play().catch(() => {
            useSilentClockRef.current = true;
            clockModeRef.current = 'silent-clock';
          });
        }
      }
    };
    const onPlay = () => {
      useSilentClockRef.current = false;
      clockModeRef.current = audio.readyState >= 2 ? 'audio-pll' : 'buffering';
      baseMediaSRef.current = timeRef.current;
      basePerfMsRef.current = performance.now();
      setPlaying(true);
      setCompleted(false);
      setError(null);
    };
    const onPlaying = () => {
      useSilentClockRef.current = false;
      clockModeRef.current = 'audio-pll';
      // Align master clock if cold audio backend startup delayed sample 1 past initial threshold.
      if (
        driftSamplesRef.current === 0 &&
        timeRef.current < 0.35 &&
        Math.abs(audio.currentTime - timeRef.current) > HARD_RESYNC_THRESHOLD_S
      ) {
        const mediaT = Number.isFinite(audio.currentTime) ? audio.currentTime : 0;
        const now = performance.now();
        baseMediaSRef.current = mediaT;
        basePerfMsRef.current = now;
        prevTickNowRef.current = now;
        timeRef.current = mediaT;
        lastMediaTimeRef.current = mediaT;
        lastMediaReadMsRef.current = now;
        onFrameRef.current?.(mediaT);
      }
    };
    const onPause = () => {
      if (!useSilentClockRef.current && playingRef.current && !audio.ended) {
        if (audioStatusRef.current === 'ready' && document.visibilityState === 'visible') {
          baseMediaSRef.current = timeRef.current;
          basePerfMsRef.current = performance.now();
          setPlaying(false);
        }
      }
    };
    const onWaiting = () => {
      if (playingRef.current && !useSilentClockRef.current) {
        interruptionsRef.current += 1;
        clockModeRef.current = 'buffering';
      }
    };
    const onEnded = () => {
      if (loopRef.current) {
        audio.currentTime = 0;
        loopCountRef.current += 1;
        baseMediaSRef.current = 0;
        basePerfMsRef.current = performance.now();
        timeRef.current = 0;
        void audio.play().catch(() => {
          useSilentClockRef.current = true;
          clockModeRef.current = 'silent-clock';
        });
        return;
      }
      const total = resolveDuration();
      timeRef.current = total;
      baseMediaSRef.current = total;
      basePerfMsRef.current = performance.now();
      setPlaying(false);
      setCompleted(true);
      setCurrentTime(total);
      onFrameRef.current?.(total);
    };
    const onError = () => {
      if (!srcRef.current) return;
      audioErrorsRef.current += 1;
      interruptionsRef.current += 1;
      useSilentClockRef.current = true;
      clockModeRef.current = 'silent-clock';
      setAudioStatus('error');
      setError('Audio stream failed to load — animation continues on the deterministic fallback clock.');
    };
    const onVolumeChange = () => {
      setVolumeState(audio.volume);
      setMutedState(audio.muted);
    };
    const onVisibilityChange = () => {
      const now = performance.now();
      prevTickNowRef.current = now;
      if (!playingRef.current) return;
      if (document.visibilityState === 'visible') {
        const total = resolveDuration();
        if (!useSilentClockRef.current && audio.readyState >= 2 && !audio.paused && total > 0) {
          const mediaT = clamp(audio.currentTime, 0, total);
          baseMediaSRef.current = mediaT;
          timeRef.current = mediaT;
          lastMediaTimeRef.current = mediaT;
          lastMediaReadMsRef.current = now;
        } else {
          baseMediaSRef.current = timeRef.current;
        }
        basePerfMsRef.current = now;
        setCurrentTime(timeRef.current);
        onFrameRef.current?.(timeRef.current);
      }
    };

    readDuration();
    audio.addEventListener('loadedmetadata', readDuration);
    audio.addEventListener('durationchange', readDuration);
    audio.addEventListener('canplay', onCanPlay);
    audio.addEventListener('play', onPlay);
    audio.addEventListener('playing', onPlaying);
    audio.addEventListener('pause', onPause);
    audio.addEventListener('waiting', onWaiting);
    audio.addEventListener('stalled', onWaiting);
    audio.addEventListener('ended', onEnded);
    audio.addEventListener('error', onError);
    audio.addEventListener('volumechange', onVolumeChange);
    document.addEventListener('visibilitychange', onVisibilityChange);

    return () => {
      retryAbortRef.current?.abort();
      retryAbortRef.current = null;
      audio.removeEventListener('loadedmetadata', readDuration);
      audio.removeEventListener('durationchange', readDuration);
      audio.removeEventListener('canplay', onCanPlay);
      audio.removeEventListener('play', onPlay);
      audio.removeEventListener('playing', onPlaying);
      audio.removeEventListener('pause', onPause);
      audio.removeEventListener('waiting', onWaiting);
      audio.removeEventListener('stalled', onWaiting);
      audio.removeEventListener('ended', onEnded);
      audio.removeEventListener('error', onError);
      audio.removeEventListener('volumechange', onVolumeChange);
      document.removeEventListener('visibilitychange', onVisibilityChange);
    };
  }, [resolveDuration, setAudioStatus, setCompleted, setPlaying]);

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
      setCurrentTime(0);
      timeRef.current = 0;
    }
  }, [src]);

  useEffect(() => {
    if (!playing) return undefined;
    let frame = 0;
    let lastLabel = 0;
    const bootNow = performance.now();
    basePerfMsRef.current = bootNow;
    baseMediaSRef.current = timeRef.current;
    prevTickNowRef.current = bootNow;

    const tick = (now: number) => {
      if (!playingRef.current) return;
      const frameDeltaMs = prevTickNowRef.current > 0 ? now - prevTickNowRef.current : 16.67;
      if (frameDeltaMs > DROPPED_FRAME_MS) {
        missedFramesRef.current += Math.max(1, Math.round(frameDeltaMs / 16.67) - 1);
      }
      prevTickNowRef.current = now;

      const audio = audioRef.current;
      const total = resolveDuration();
      const step = computeMasterClockStep({
        // play() may resolve while the media clock is still at zero.
        waitingForAudioStart: Boolean(
          audio && srcRef.current && !useSilentClockRef.current &&
          audio.currentTime === 0 && timeRef.current === 0
        ),
        baseMediaS: baseMediaSRef.current,
        basePerfMs: basePerfMsRef.current,
        nowMs: now,
        playbackRate: playbackRateRef.current,
        totalDurationS: total,
        loop: loopRef.current,
      });
      let nextTime = step.nextTimeS;
      baseMediaSRef.current = step.baseMediaS;
      basePerfMsRef.current = step.basePerfMs;
      const justWrapped = step.wrapped;

      if (justWrapped) {
        loopCountRef.current += 1;
        lastMediaTimeRef.current = nextTime;
        lastMediaReadMsRef.current = now;
        if (audio && !useSilentClockRef.current && srcRef.current && audio.readyState >= 2) {
          try {
            audio.currentTime = nextTime;
            if (audio.paused && audioStatusRef.current !== 'error') {
              void audio.play().catch(() => {
                useSilentClockRef.current = true;
                clockModeRef.current = 'silent-clock';
              });
            }
          } catch {
            // Ignore seek edge failure.
          }
        }
      } else if (step.completed) {
        timeRef.current = nextTime;
        if (audio && !audio.paused) audio.pause();
        setPlaying(false);
        setCompleted(true);
        setCurrentTime(nextTime);
        onFrameRef.current?.(nextTime);
        return;
      }

      if (
        !justWrapped &&
        !useSilentClockRef.current &&
        audio &&
        !audio.paused &&
        srcRef.current &&
        audio.readyState >= 2
      ) {
        const mediaT = audio.currentTime;
        if (Math.abs(mediaT - lastMediaTimeRef.current) > 1e-4) {
          lastMediaTimeRef.current = mediaT;
          lastMediaReadMsRef.current = now;
          clockModeRef.current = 'audio-pll';

          const pll = computePllPhaseCorrection({
            mediaTimeS: mediaT,
            masterTimeS: nextTime,
            baseMediaS: baseMediaSRef.current,
            basePerfMs: basePerfMsRef.current,
            nowMs: now,
            totalDurationS: total,
          });
          if (pll.driftMs !== null) {
            lastDriftMsRef.current = pll.driftMs;
            maxDriftMsRef.current = Math.max(maxDriftMsRef.current, pll.driftMs);
            driftSumMsRef.current += pll.driftMs;
            driftSamplesRef.current += 1;
          }
          if (pll.action === 'rewind-audio') {
            try {
              audio.currentTime = nextTime;
            } catch {
              // Ignore media seek failure.
            }
          } else {
            baseMediaSRef.current = pll.baseMediaS;
            basePerfMsRef.current = pll.basePerfMs;
            nextTime = pll.nextTimeS;
          }
        } else if (now - lastMediaReadMsRef.current > 250) {
          clockModeRef.current = 'buffering';
        }
      } else if (useSilentClockRef.current || audioStatusRef.current === 'error') {
        clockModeRef.current = 'silent-clock';
      } else {
        clockModeRef.current = 'buffering';
      }

      timeRef.current = nextTime;
      onFrameRef.current?.(nextTime);
      if (now - lastLabel > 90) {
        lastLabel = now;
        setCurrentTime(nextTime);
      }
      frame = window.requestAnimationFrame(tick);
    };

    frame = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(frame);
  }, [playing, resolveDuration, setCompleted, setPlaying]);

  return {
    audioRef,
    src,
    setSource,
    playing,
    completed,
    audioStatus,
    currentTime,
    duration,
    volume,
    muted,
    playbackRate,
    loop,
    error,
    play,
    pause,
    toggle,
    seek,
    skip,
    retryAudio,
    setVolume,
    setMuted,
    setPlaybackRate,
    setLoop,
    clearError,
    getSyncMetrics,
  };
}
