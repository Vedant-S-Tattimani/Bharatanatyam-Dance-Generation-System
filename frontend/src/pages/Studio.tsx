import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import {
  AudioLines,
  CircleExclamationPoint,
  Clock,
  Download,
  Info,
  ListMusic,
  LoaderCircle,
  PanelRight,
  Settings2,
  Square,
  Upload,
  Video,
  X,
} from 'lucide-react';
import { buttonClass, Button } from '@/components/Button';
import { Dialog } from '@/components/Dialog';
import { Eyebrow, StatusDot } from '@/components/ui';
import { useEngine } from '@/hooks/useEngine';
import { useMediaQuery } from '@/hooks/useMediaQuery';
import {
  generateChoreography,
  getDemoFile,
  getDemoInfo,
  getJob,
  realignJob,
  sourceMediaUrl,
} from '@/lib/api';
import { decodeAudioFile, loadAudioPeaksUrl, trimAudioFile } from '@/lib/audio';
import { errorMessage, formatBytes, formatTime, titleCase } from '@/lib/format';
import type { ChoreographyJob, DemoInfo, StudioSettings } from '@/lib/types';
import { DEFAULT_SETTINGS } from '@/lib/types';
import {
  canCaptureStageVideo,
  startStageVideoRecording,
  type RecordedStageVideo,
  type StageRecorderHandle,
} from '@/studio/exportVideo';
import { buildSegments, estimateHandDepthScale, playbackDuration, segmentIndexAt } from '@/studio/job';
import { HistoryDialog } from '@/studio/HistoryDialog';
import { Inspector } from '@/studio/Inspector';
import { PhraseTimeline } from '@/studio/PhraseTimeline';
import { isBusy, type StudioPhase } from '@/studio/phase';
import { SettingsDialog } from '@/studio/SettingsDialog';
import { StudioStage, type StudioStageHandle } from '@/studio/StudioStage';
import { Transport } from '@/studio/Transport';
import { UploadCard, isVideoRecording, validateAudioFile } from '@/studio/UploadCard';
import { useAudioPlayer } from '@/studio/useAudioPlayer';
import { Waveform, type WaveformHandle } from '@/studio/Waveform';
import {
  clipToChoreographyJob,
  loadClipBundle,
  loadClipManifest,
  loadExtraPoses,
  type ClipBundle,
  type ClipManifestEntry,
  type ExtraPosesBundle,
} from '@/three/clipLoader';
import type { StageFraming, ValidationPoseSelection } from '@/three/dancer3dV2';

type View = '3d' | '2d';
type Framing = StageFraming;
type DetailTab = 'phrases' | 'recording' | 'engine';
type WaveformStatus = 'idle' | 'loading' | 'ready' | 'error';

/** Phase 3G gate. Defaults to false; the 75-bone engine only loads when explicitly enabled. */
const V2_CHARACTER_ENABLED = import.meta.env.VITE_NRITYA_CHARACTER_V2 === 'true';

const VALIDATION_POSE_OPTIONS: ReadonlyArray<{ id: string; pose: ValidationPoseSelection }> = [
  { id: 'L01', pose: { source: 'extra', frame: 0, label: 'Neutral Standing (L01)' } },
  { id: 'U01', pose: { source: 'embedded', frame: 0, label: 'Neutral A-Pose (U01)' } },
  { id: 'U04', pose: { source: 'embedded', frame: 1, label: 'Shoulder 140° PSD (U04)' } },
  { id: 'U09', pose: { source: 'embedded', frame: 2, label: 'Pataka Mudra (U09)' } },
  { id: 'U10', pose: { source: 'embedded', frame: 3, label: 'Tripataka Mudra (U10)' } },
  { id: 'U11', pose: { source: 'embedded', frame: 4, label: 'Anjali Clasp PSD (U11)' } },
  { id: 'L02', pose: { source: 'embedded', frame: 5, label: 'Araimandi (L02)' } },
  { id: 'L03', pose: { source: 'embedded', frame: 8, label: 'Deep Araimandi (L03)' } },
  { id: 'L05', pose: { source: 'embedded', frame: 6, label: 'Demi-Pointe (L05)' } },
  { id: 'L07', pose: { source: 'embedded', frame: 7, label: 'Single-Leg Stance (L07)' } },
  { id: 'L09', pose: { source: 'extra', frame: 1, label: 'Jump Takeoff (L09)' } },
  { id: 'L10', pose: { source: 'embedded', frame: 11, label: 'Jump Landing (L10)' } },
];

export default function Studio() {
  const engine = useEngine();
  const isMobile = useMediaQuery('(max-width: 900px)');
  const [searchParams, setSearchParams] = useSearchParams();

  const [settings, setSettings] = useState<StudioSettings>(DEFAULT_SETTINGS);
  const [file, setFile] = useState<File | null>(null);
  const [fileDuration, setFileDuration] = useState<number | null>(null);
  const [job, setJob] = useState<ChoreographyJob | null>(null);
  const [phase, setPhase] = useState<StudioPhase>('idle');
  const [uploadProgress, setUploadProgress] = useState(0);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [waveformStatus, setWaveformStatus] = useState<WaveformStatus>('idle');
  const [peaks, setPeaks] = useState<Float32Array | null>(null);
  const [view, setView] = useState<View>('3d');
  const [framing, setFraming] = useState<Framing>('full');
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [demoInfo, setDemoInfo] = useState<DemoInfo | null>(null);
  const [demoLoading, setDemoLoading] = useState(false);
  const [detailTab, setDetailTab] = useState<DetailTab>('phrases');
  const [mobileDetailsOpen, setMobileDetailsOpen] = useState(false);
  const [recording, setRecording] = useState(false);
  const [exportedVideo, setExportedVideo] = useState<RecordedStageVideo | null>(null);

  const stageRef = useRef<StudioStageHandle>(null);
  const waveformRef = useRef<WaveformHandle>(null);
  const abortRef = useRef<AbortController | null>(null);
  const waveformAbortRef = useRef<AbortController | null>(null);
  const recorderRef = useRef<StageRecorderHandle | null>(null);
  const exportedUrlRef = useRef<string | null>(null);
  const fileTokenRef = useRef(0);
  const loadTokenRef = useRef(0);
  const bootedRef = useRef(false);
  const startedAtRef = useRef(0);
  const clipAbortRef = useRef<AbortController | null>(null);
  const clipTokenRef = useRef(0);
  const lastRequestedClipIdRef = useRef<string | null>(null);
  const clipLoopBootstrappedRef = useRef(false);

  const [clipManifest, setClipManifest] = useState<ClipManifestEntry[]>([]);
  const [activeClipBundle, setActiveClipBundle] = useState<ClipBundle | null>(null);
  const [clipLoading, setClipLoading] = useState(false);
  const [clipError, setClipError] = useState<string | null>(null);
  const [manifestError, setManifestError] = useState<string | null>(null);
  const [extraPoses, setExtraPoses] = useState<ExtraPosesBundle | null>(null);
  const [validationPose, setValidationPose] = useState<ValidationPoseSelection | null>(null);

  const handleFrame = useCallback((time: number) => {
    stageRef.current?.renderAt(time);
    waveformRef.current?.setTime(time);
  }, []);

  const player = useAudioPlayer({
    fallbackDuration: job ? playbackDuration(job) : 0,
    initialLoop: false,
    onFrame: handleFrame,
  });
  const {
    audioRef,
    setSource,
    play: playAudio,
    pause: pauseAudio,
    seek: seekAudio,
    skip: skipAudio,
    toggle,
    setVolume,
    setMuted,
    setLoop,
    setPlaybackRate,
    retryAudio,
  } = player;

  const seek = useCallback((time: number) => {
    stageRef.current?.resetMotion();
    seekAudio(time);
  }, [seekAudio]);

  const skip = useCallback((seconds: number) => {
    stageRef.current?.resetMotion();
    skipAudio(seconds);
  }, [skipAudio]);

  const segments = useMemo(() => (job ? buildSegments(job) : []), [job]);
  const currentIndex = segmentIndexAt(segments, player.currentTime);
  const activeSegment = currentIndex >= 0 ? segments[currentIndex] ?? null : null;
  const handDepthScale = useMemo(
    () => (job ? estimateHandDepthScale(job.frames) : 1),
    [job],
  );
  const duration = player.duration > 0 ? player.duration : job ? playbackDuration(job) : 0;
  const busy = isBusy(phase);
  const families = engine.catalogue?.confirmed_adavu_categories ?? [];
  const familiesPending = engine.loading;
  const talaLabel = job ? titleCase(job.tala) : titleCase(settings.tala);
  const sourceLabel = job?.audio_analysis.source_file ?? file?.name ?? 'No recording selected';
  const audioReady = Boolean(player.src);
  const replayActivePhrase = useCallback(() => {
    if (!audioReady || !activeSegment) return;
    seek(activeSegment.start);
    void playAudio();
  }, [activeSegment, audioReady, playAudio, seek]);

  const loadWaveform = useCallback(async (url: string) => {
    waveformAbortRef.current?.abort();
    const controller = new AbortController();
    waveformAbortRef.current = controller;
    setWaveformStatus('loading');
    setPeaks(null);
    try {
      const nextPeaks = await loadAudioPeaksUrl(url, controller.signal);
      if (controller.signal.aborted) return;
      setPeaks(nextPeaks);
      setWaveformStatus('ready');
    } catch {
      if (controller.signal.aborted) return;
      setWaveformStatus('error');
    }
  }, []);

  const readFileDuration = useCallback(async (nextFile: File) => {
    const token = fileTokenRef.current + 1;
    fileTokenRef.current = token;
    try {
      const buffer = await decodeAudioFile(nextFile);
      if (fileTokenRef.current === token) setFileDuration(buffer.duration);
    } catch {
      if (fileTokenRef.current === token) setFileDuration(null);
    }
  }, []);

  const closeExportedVideo = useCallback(() => {
    setExportedVideo((current) => {
      if (current) URL.revokeObjectURL(current.url);
      exportedUrlRef.current = null;
      return null;
    });
  }, []);

  const applyJob = useCallback(
    (nextJob: ChoreographyJob, options?: { clipBundle?: ClipBundle | null; customAudioUrl?: string | null; skipUrlParam?: boolean }) => {
      recorderRef.current?.stop(true);
      recorderRef.current = null;
      setRecording(false);
      closeExportedVideo();
      pauseAudio();
      setValidationPose(null);
      setActiveClipBundle(options?.clipBundle ?? null);
      if (!options?.clipBundle) setLoop(false);
      setJob(nextJob);
      setPhase('ready');
      setError(null);
      setUploadOpen(false);
      setUploadProgress(0);
      const url =
        options?.customAudioUrl !== undefined
          ? options.customAudioUrl
          : nextJob.source_available === false
            ? null
            : sourceMediaUrl(nextJob.job_id);
      setSource(url);
      if (options?.skipUrlParam) {
        setSearchParams(
          (previous) => {
            const next = new URLSearchParams(previous);
            next.delete('job');
            return next;
          },
          { replace: true },
        );
      } else {
        setSearchParams(
          (previous) => {
            const next = new URLSearchParams(previous);
            next.set('job', nextJob.job_id);
            return next;
          },
          { replace: true },
        );
      }
      if (url) {
        void loadWaveform(url);
      } else {
        setPeaks(null);
        setWaveformStatus('error');
      }
    },
    [closeExportedVideo, loadWaveform, pauseAudio, setLoop, setSearchParams, setSource],
  );

  const loadJob = useCallback(
    async (jobId: string) => {
      const token = loadTokenRef.current + 1;
      loadTokenRef.current = token;
      setError(null);
      setPhase('loading-job');
      pauseAudio();
      try {
        const full = await getJob(jobId);
        if (loadTokenRef.current !== token) return;
        applyJob(full);
      } catch (cause) {
        if (loadTokenRef.current !== token) return;
        setPhase(job ? 'ready' : 'idle');
        setError(errorMessage(cause));
      }
    },
    [applyJob, job, pauseAudio],
  );

  const selectPhase3C2Clip = useCallback(
    async (clipId: string, entriesOverride?: ClipManifestEntry[], bypassCache = false) => {
      const list = entriesOverride ?? clipManifest;
      const entry = list.find((item) => item.clip_id === clipId);
      if (!entry) return;
      clipAbortRef.current?.abort();
      const controller = new AbortController();
      clipAbortRef.current = controller;
      const token = clipTokenRef.current + 1;
      clipTokenRef.current = token;
      lastRequestedClipIdRef.current = clipId;
      setClipLoading(true);
      setClipError(null);
      pauseAudio();
      try {
        setError(null);
        const bundle = await loadClipBundle(entry.url, {
          signal: controller.signal,
          bypassCache,
        });
        if (clipTokenRef.current !== token || controller.signal.aborted) return;
        const clipJob = clipToChoreographyJob(bundle);
        if (!clipLoopBootstrappedRef.current) {
          clipLoopBootstrappedRef.current = true;
          setLoop(true);
        }
        applyJob(clipJob, {
          clipBundle: bundle,
          customAudioUrl: bundle.audio_url ?? null,
          skipUrlParam: true,
        });
      } catch (cause) {
        if (clipTokenRef.current !== token || controller.signal.aborted) return;
        if (cause instanceof Error && cause.name === 'AbortError') return;
        setClipError(`Failed to load clip "${entry.title}": ${errorMessage(cause)}`);
      } finally {
        if (clipTokenRef.current === token) setClipLoading(false);
      }
    },
    [applyJob, clipManifest, pauseAudio, setLoop],
  );

  const loadManifestAndDefaultClip = useCallback(async () => {
    try {
      setManifestError(null);
      const manifest = await loadClipManifest();
      setClipManifest(manifest.clips);
      if (manifest.extra_poses_url) {
        void loadExtraPoses(manifest.extra_poses_url).then(setExtraPoses).catch(() => {});
      }
      const first = manifest.clips[0];
      if (first) {
        await selectPhase3C2Clip(first.clip_id, manifest.clips);
      }
    } catch (cause) {
      setManifestError(`Failed to load clip manifest: ${errorMessage(cause)}`);
    }
  }, [selectPhase3C2Clip]);

  const acceptFile = useCallback(
    (nextFile: File) => {
      if (isBusy(phase)) return;
      const invalid = validateAudioFile(nextFile);
      if (invalid) {
        setError(invalid);
        return;
      }
      setError(null);
      setFile(nextFile);
      setFileDuration(null);
      setUploadProgress(0);
      setPhase(job ? 'ready' : 'idle');
      if (!isVideoRecording(nextFile.name)) void readFileDuration(nextFile);
    },
    [job, phase, readFileDuration],
  );

  const clearFile = useCallback(() => {
    if (isBusy(phase)) return;
    setFile(null);
    setFileDuration(null);
    setUploadProgress(0);
    setError(null);
    if (!job) setPhase('idle');
  }, [job, phase]);

  const loadDemo = useCallback(async () => {
    if (demoLoading || isBusy(phase)) return;
    setDemoLoading(true);
    setError(null);
    try {
      const demo = await getDemoFile();
      acceptFile(demo);
    } catch (cause) {
      setError(errorMessage(cause));
    } finally {
      setDemoLoading(false);
    }
  }, [acceptFile, demoLoading, phase]);

  const generate = useCallback(async () => {
    if (!file || isBusy(phase)) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    startedAtRef.current = performance.now();
    setElapsed(0);
    setUploadProgress(0);
    setError(null);
    pauseAudio();
    setPhase('preparing');

    try {
      let uploadFile = file;
      if (settings.durationMode !== 'full' && !isVideoRecording(file.name)) {
        uploadFile = await trimAudioFile(file, Number(settings.durationMode));
      }
      if (controller.signal.aborted) throw new DOMException('Cancelled', 'AbortError');

      setPhase('uploading');
      const generated = await generateChoreography(uploadFile, settings, {
        signal: controller.signal,
        onUploadProgress: (fraction) => {
          setUploadProgress(fraction);
          if (fraction >= 0.999) setPhase('analyzing');
        },
      });

      setPhase('analyzing');
      const full = await getJob(generated.job_id, controller.signal);
      if (controller.signal.aborted) return;
      setUploadProgress(1);
      applyJob(full);
    } catch (cause) {
      if (cause instanceof DOMException && cause.name === 'AbortError') {
        setPhase(job ? 'ready' : 'idle');
        return;
      }
      setPhase('error');
      setError(errorMessage(cause));
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
    }
  }, [applyJob, file, job, pauseAudio, phase, settings]);

  const readAlignmentPlayhead = useCallback(() => audioRef.current?.currentTime ?? 0, [audioRef]);

  const applyGridOffset = useCallback(async (deltaMs: number) => {
    if (!job?.generation_recipe || job.source_available !== true || busy || recording) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    startedAtRef.current = performance.now();
    setElapsed(0);
    setError(null);
    pauseAudio();
    setPhase('analyzing');
    try {
      const result = await realignJob(job.job_id, deltaMs, controller.signal);
      const adjusted = await getJob(result.job_id, controller.signal);
      if (!controller.signal.aborted) applyJob(adjusted);
    } catch (cause) {
      setPhase('ready');
      if (!(cause instanceof DOMException && cause.name === 'AbortError')) setError(errorMessage(cause));
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
    }
  }, [applyJob, busy, job, pauseAudio, recording]);
  const beatAlignment = useMemo(() => ({
    readPlayhead: readAlignmentPlayhead,
    apply: (deltaMs: number) => void applyGridOffset(deltaMs),
    disabled: busy || recording || !audioReady,
  }), [applyGridOffset, audioReady, busy, readAlignmentPlayhead, recording]);

  const cancelGeneration = useCallback(() => {
    abortRef.current?.abort();
    setPhase(job ? 'ready' : 'idle');
    setError(null);
  }, [job]);

  const selectHistory = useCallback(
    (jobId: string) => {
      setHistoryOpen(false);
      void loadJob(jobId);
    },
    [loadJob],
  );

  useEffect(() => {
    if (bootedRef.current) return;
    bootedRef.current = true;
    const parameter = searchParams.get('job');
    if (parameter) {
      void loadJob(parameter);
      return;
    }
    if (V2_CHARACTER_ENABLED) void loadManifestAndDefaultClip();
  }, [loadJob, loadManifestAndDefaultClip, searchParams]);

  useEffect(() => {
    const controller = new AbortController();
    getDemoInfo(controller.signal)
      .then((info) => {
        if (!controller.signal.aborted) setDemoInfo(info);
      })
      .catch(() => {
        if (!controller.signal.aborted) setDemoInfo(null);
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!busy || phase === 'loading-job') {
      setElapsed(0);
      return undefined;
    }
    const started = startedAtRef.current || performance.now();
    const update = () => setElapsed((performance.now() - started) / 1000);
    update();
    const timer = window.setInterval(update, 250);
    return () => window.clearInterval(timer);
  }, [busy, phase]);

  useEffect(
    () => () => {
      abortRef.current?.abort();
      waveformAbortRef.current?.abort();
      recorderRef.current?.stop(true);
      if (exportedUrlRef.current) {
        URL.revokeObjectURL(exportedUrlRef.current);
        exportedUrlRef.current = null;
      }
    },
    [],
  );

  const toggleRecording = useCallback(() => {
    if (recording) {
      recorderRef.current?.stop();
      recorderRef.current = null;
      pauseAudio();
      setRecording(false);
      return;
    }
    if (!job || !audioReady) {
      setError('Retained source audio is required to record stage video.');
      return;
    }
    const canvas = stageRef.current?.getCanvas() ?? null;
    const audio = audioRef.current;
    if (!canCaptureStageVideo(canvas) || !canvas || !audio) {
      setError('Live 3D canvas recording is not supported in this browser.');
      return;
    }

    setError(null);
    closeExportedVideo();
    seek(0);
    setRecording(true);
    try {
      const handle = startStageVideoRecording({
        canvas,
        audio,
        jobId: job.job_id,
        onComplete: (video) => {
          recorderRef.current = null;
          setRecording(false);
          exportedUrlRef.current = video.url;
          setExportedVideo(video);
        },
        onError: (message) => {
          recorderRef.current = null;
          setRecording(false);
          setError(message);
        },
      });
      recorderRef.current = handle;
      playAudio();
    } catch {
      recorderRef.current = null;
      setRecording(false);
      setError('Could not start stage video recording.');
    }
  }, [audioReady, audioRef, closeExportedVideo, job, pauseAudio, playAudio, recording, seek]);

  useEffect(() => {
    if (!job) return undefined;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented) return;
      const target = event.target as HTMLElement | null;
      if (target?.closest('input, textarea, select, button, a, [contenteditable="true"]')) return;
      if (event.code === 'Space') {
        event.preventDefault();
        toggle();
      } else if (event.key === 'ArrowLeft') {
        event.preventDefault();
        skip(-5);
      } else if (event.key === 'ArrowRight') {
        event.preventDefault();
        skip(5);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [job, skip, toggle]);

  const goPrevPhrase = useCallback(() => {
    if (segments.length === 0) return;
    if (currentIndex < 0) {
      seek(0);
      return;
    }
    const current = segments[currentIndex];
    const previous = currentIndex > 0 ? segments[currentIndex - 1] : null;
    if (previous && current && player.currentTime - current.start < 1.2) seek(previous.start);
    else if (current) seek(current.start);
  }, [currentIndex, player.currentTime, seek, segments]);

  const goNextPhrase = useCallback(() => {
    if (segments.length === 0) return;
    const next = segments[currentIndex + 1] ?? segments[segments.length - 1];
    if (next) seek(next.start);
  }, [currentIndex, seek, segments]);

  const openDetails = (tab: DetailTab) => {
    setDetailTab(tab);
    setMobileDetailsOpen(true);
  };

  const uploadCard = (
    <UploadCard
      file={file}
      fileDuration={fileDuration}
      settings={settings}
      demoAvailable={demoInfo ? demoInfo.available : null}
      demoLoading={demoLoading}
      phase={phase}
      uploadProgress={uploadProgress}
      elapsed={elapsed}
      error={error}
      hasJob={Boolean(job)}
      onFile={acceptFile}
      onDemo={() => void loadDemo()}
      onClear={clearFile}
      onGenerate={() => void generate()}
      onOpenSettings={() => setSettingsOpen(true)}
      onCancel={cancelGeneration}
    />
  );

  const handleSelectClipById = useCallback(
    (clipId: string) => selectPhase3C2Clip(clipId),
    [selectPhase3C2Clip],
  );

  const handleSelectValidationPose = useCallback(
    (nextPose: ValidationPoseSelection | null) => {
      if (nextPose) pauseAudio();
      setValidationPose(nextPose);
    },
    [pauseAudio],
  );

  const playbackState = useMemo(() => {
    if (busy || clipLoading) return 'loading';
    if (player.error) return 'audio-error';
    if (player.playing) return 'playing';
    if (player.completed) return 'completed';
    if (job) return 'ready';
    return 'idle';
  }, [busy, clipLoading, job, player.completed, player.error, player.playing]);

  const getPlaybackState = useCallback(() => playbackState, [playbackState]);

  const stage = (
    <div className="studio-stage-frame">
      <StudioStage
        ref={stageRef}
        job={job}
        clipBundle={activeClipBundle}
        extraPoses={extraPoses}
        validationPose={validationPose}
        view={view}
        onViewChange={setView}
        framing={framing}
        onFramingChange={setFraming}
        handDepthScale={handDepthScale}
        activeSegment={activeSegment}
      onReplayPhrase={audioReady && activeSegment ? replayActivePhrase : undefined}
        onSelectClipById={handleSelectClipById}
        onSelectValidationPose={handleSelectValidationPose}
        getSyncMetrics={player.getSyncMetrics}
        getPlaybackState={getPlaybackState}
      />
      {busy && (
        <div className="stage-progress" role="status" aria-live="polite">
          <div className="stage-progress__card">
            <LoaderCircle className="spin" size={20} aria-hidden="true" />
            <div>
              <p className="stage-progress__title">
                {phase === 'preparing' && 'Preparing the excerpt'}
                {phase === 'uploading' && `Uploading recording · ${Math.round(uploadProgress * 100)}%`}
                {phase === 'analyzing' && `Analysing and planning · ${formatTime(elapsed)}`}
                {phase === 'loading-job' && 'Opening the stored session'}
              </p>
              {phase === 'uploading' && (
                <div
                  className="progress-track progress-track--light"
                  role="progressbar"
                  aria-label="Upload progress"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={Math.round(uploadProgress * 100)}
                >
                  <span className="progress-track__fill" style={{ width: `${uploadProgress * 100}%` }} />
                </div>
              )}
              {(phase === 'analyzing' || phase === 'loading-job') && (
                <div className="progress-track progress-track--light progress-track--indeterminate" aria-hidden="true">
                  <span className="progress-track__fill" />
                </div>
              )}
              <p className="stage-progress__note">
                {phase === 'analyzing'
                  ? 'The engine reports no intermediate analysis progress.'
                  : 'Keeping the current session visible while this completes.'}
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );

  const activeBannerError = manifestError ?? clipError ?? (!uploadOpen && job ? error : null);
  const errorBanner = activeBannerError ? (
    <div className="studio-alert" role="alert">
      <CircleExclamationPoint size={16} aria-hidden="true" />
      <p>{activeBannerError}</p>
      {manifestError ? (
        <button
          type="button"
          className="studio-inline-retry"
          onClick={() => void loadManifestAndDefaultClip()}
        >
          Retry manifest
        </button>
      ) : clipError && lastRequestedClipIdRef.current ? (
        <button
          type="button"
          className="studio-inline-retry"
          onClick={() => void selectPhase3C2Clip(lastRequestedClipIdRef.current!, undefined, true)}
        >
          Retry clip
        </button>
      ) : null}
      <button
        type="button"
        className="studio-alert__close"
        onClick={() => {
          setManifestError(null);
          setClipError(null);
          setError(null);
        }}
        aria-label="Dismiss error"
      >
        <X size={15} aria-hidden="true" />
      </button>
    </div>
  ) : null;

  const transport = (
    <Transport
      playing={player.playing}
      currentTime={player.currentTime}
      duration={duration}
      volume={player.volume}
      muted={player.muted}
      audioReady={audioReady}
      activeSegment={activeSegment}
      activeIndex={currentIndex}
      segmentCount={segments.length}
      onToggle={toggle}
      onSkip={skip}
      onVolume={setVolume}
      onMute={setMuted}
      onPrevPhrase={goPrevPhrase}
      onNextPhrase={goNextPhrase}
      compact={isMobile}
    />
  );

  const waveform = (
    <Waveform
      ref={waveformRef}
      peaks={peaks}
      duration={duration}
      beats={job?.audio_analysis.beats ?? []}
      segments={segments}
      status={waveformStatus}
      onSeek={seek}
    />
  );

  const bars = (
    <>
      <audio
        ref={player.audioRef}
        src={player.src ?? undefined}
        preload="metadata"
        className="visually-hidden"
      />
      <header className="studio-bar">
        <div className="studio-bar__title">
          <Eyebrow className="eyebrow--dark">[ 01 ] / Choreography</Eyebrow>
          <div className="studio-bar__heading">
            <h1>Studio.</h1>
            <span className="studio-bar__source" title={sourceLabel}>{sourceLabel}</span>
          </div>
        </div>
        <div className="studio-bar__meta">
          <span className="studio-bar__status">
            <StatusDot tone={engine.loading ? 'pending' : engine.online ? 'online' : 'offline'} />
            {engine.loading ? 'Connecting' : engine.online ? 'Engine online' : 'Engine offline'}
          </span>
          <span
            className="studio-bar__preview"
            data-playback-state={V2_CHARACTER_ENABLED ? playbackState : undefined}
          >
            {V2_CHARACTER_ENABLED ? `Phase 3C.2 · ${playbackState}` : 'Research preview'}
          </span>
        </div>
        {V2_CHARACTER_ENABLED && (
          <div className="studio-bar__sequence-bar" role="group" aria-label="Phase 3C.2 sequences and poses">
            {clipManifest.map((clip) => (
              <button
                key={clip.clip_id}
                type="button"
                className={`studio-seq-pill${activeClipBundle?.clip_id === clip.clip_id && !validationPose ? ' is-active' : ''}`}
                aria-pressed={activeClipBundle?.clip_id === clip.clip_id && !validationPose}
                onClick={() => void selectPhase3C2Clip(clip.clip_id)}
                disabled={clipLoading}
              >
                {clip.title}
              </button>
            ))}
            {clipManifest.length > 0 && (
              <>
                <select
                  className="studio-pose-select"
                  aria-label="Inspect validation pose"
                  value={validationPose ? `${validationPose.source}:${validationPose.frame}` : ''}
                  onChange={(event) => {
                    const value = event.target.value;
                    if (!value) {
                      setValidationPose(null);
                      return;
                    }
                    const match = VALIDATION_POSE_OPTIONS.find(
                      (option) => `${option.pose.source}:${option.pose.frame}` === value,
                    );
                    if (match) {
                      pauseAudio();
                      setValidationPose(match.pose);
                    }
                  }}
                >
                  <option value="">Clip playback</option>
                  {VALIDATION_POSE_OPTIONS.map((option) => (
                    <option key={option.id} value={`${option.pose.source}:${option.pose.frame}`}>
                      Pose: {option.pose.label}
                    </option>
                  ))}
                </select>
                {activeClipBundle && (
                  <>
                    <button
                      type="button"
                      className={`studio-seq-pill${player.playbackRate !== 1 ? ' is-active' : ''}`}
                      title="Cycle playback speed (0.5x, 1x, 1.5x)"
                      onClick={() => {
                        const next =
                          player.playbackRate === 1 ? 0.5 : player.playbackRate === 0.5 ? 1.5 : 1;
                        setPlaybackRate(next);
                      }}
                    >
                      {player.playbackRate}x
                    </button>
                    <button
                      type="button"
                      className={`studio-seq-pill${player.loop ? ' is-active' : ''}`}
                      aria-pressed={player.loop}
                      onClick={() => setLoop(!player.loop)}
                    >
                      Loop
                    </button>
                  </>
                )}
              </>
            )}
            {clipLoading && <span className="studio-bar__clip-note">Loading sequence…</span>}
            {(clipError ?? manifestError) && (
              <span className="studio-bar__clip-note studio-bar__clip-note--error" role="status">
                {clipError ?? manifestError}
              </span>
            )}
          </div>
        )}
        <div className="studio-bar__actions">
          {job && (
            <button
              type="button"
              className={`studio-action${recording ? ' is-recording' : ''}`}
              onClick={toggleRecording}
              aria-label={recording ? 'Stop recording' : 'Record video'}
              disabled={busy || (!recording && !audioReady)}
              title={recording ? 'Stop recording and save video' : 'Record live 3D WebGL stage video'}
            >
              {recording ? (
                <Square size={15} aria-hidden="true" />
              ) : (
                <Video size={16} aria-hidden="true" />
              )}
              <span>{recording ? 'Stop recording' : 'Record video'}</span>
            </button>
          )}
          {job && (
            <button
              type="button"
              className="studio-action"
              onClick={() => setUploadOpen(true)}
              aria-label="New recording"
              aria-haspopup="dialog"
              disabled={busy || recording}
            >
              <Upload size={16} aria-hidden="true" />
              <span>New recording</span>
            </button>
          )}
          <button
            type="button"
            className="studio-action"
            onClick={() => setHistoryOpen(true)}
            aria-label="History"
            aria-haspopup="dialog"
            disabled={busy || recording}
          >
            <Clock size={16} aria-hidden="true" />
            <span>History</span>
          </button>
          <button
            type="button"
            className="studio-action"
            onClick={() => setSettingsOpen(true)}
            aria-label="Settings"
            aria-haspopup="dialog"
          >
            <Settings2 size={16} aria-hidden="true" />
            <span>Settings</span>
          </button>
        </div>
      </header>
    </>
  );

  const dialogs = (
    <>
      <SettingsDialog
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        settings={settings}
        families={families}
        familiesPending={familiesPending}
        onApply={setSettings}
      />
      <HistoryDialog
        open={historyOpen}
        onClose={() => setHistoryOpen(false)}
        currentJobId={job?.job_id ?? null}
        onSelect={selectHistory}
      />
      <Dialog
        open={uploadOpen}
        onClose={() => setUploadOpen(false)}
        title="New recording"
        description="Generate a new response without leaving the current session."
        size="lg"
        className="upload-dialog"
      >
        {uploadCard}
      </Dialog>
      {job && (
        <Dialog
          open={mobileDetailsOpen}
          onClose={() => setMobileDetailsOpen(false)}
          title="Session detail"
          description={`${talaLabel} · ${segments.length} phrases · ${formatTime(duration)}`}
          size="lg"
          className="details-dialog"
        >
          <Inspector
            key={`${job.job_id}-${detailTab}`}
            job={job}
            segments={segments}
            currentIndex={currentIndex}
            onSeek={(time) => {
              seek(time);
              setMobileDetailsOpen(false);
            }}
            initialTab={detailTab}
            beatAlignment={beatAlignment}
          />
        </Dialog>
      )}
      {exportedVideo && (
        <Dialog
          open={Boolean(exportedVideo)}
          onClose={closeExportedVideo}
          title="Exported stage video"
          description={`Live 3D WebGL recording · ${exportedVideo.ext.toUpperCase()} · ${formatBytes(exportedVideo.sizeBytes)}`}
          size="lg"
          footer={(
            <div className="export-video__footer">
              <a
                href={exportedVideo.url}
                download={exportedVideo.filename}
                className={buttonClass('primary', 'sm')}
              >
                <span className="btn__icon" aria-hidden="true">
                  <Download size={15} />
                </span>
                <span>Download {exportedVideo.ext.toUpperCase()}</span>
              </a>
              <Button variant="ghost" size="sm" onClick={closeExportedVideo}>
                Close
              </Button>
            </div>
          )}
        >
          <div className="export-video">
            <video
              controls
              autoPlay
              playsInline
              src={exportedVideo.url}
              className="export-video__player"
            />
          </div>
        </Dialog>
      )}
    </>
  );

  if (isMobile) {
    return (
      <div className="studio-page studio-page--mobile">
        {bars}
        {errorBanner}
        <div className="studio-mobile">
          {stage}
          {job ? (
            <>
              <div className="studio-mobile__transport">
                {transport}
                {waveform}
                <PhraseTimeline
                  segments={segments}
                  duration={duration}
                  currentIndex={currentIndex}
                  onSeek={seek}
                  compact
                />
              </div>
              <div className="studio-mobile__dock">
                <button type="button" className="studio-mobile__detail" onClick={() => openDetails('phrases')}>
                  <ListMusic size={16} aria-hidden="true" />
                  <span>Phrases</span>
                  <span className="studio-mobile__count">{segments.length}</span>
                </button>
                <button type="button" className="studio-mobile__detail" onClick={() => openDetails('recording')}>
                  <AudioLines size={16} aria-hidden="true" />
                  <span>Session</span>
                </button>
                <button type="button" className="studio-mobile__detail" onClick={() => openDetails('engine')}>
                  <PanelRight size={16} aria-hidden="true" />
                  <span>Engine</span>
                </button>
              </div>
              {player.error && (
                <p className="studio-inline-alert" role="alert">
                  <Info size={14} aria-hidden="true" />
                  <span>{player.error}</span>
                  <button type="button" className="studio-inline-retry" onClick={retryAudio}>
                    Retry audio
                  </button>
                </p>
              )}
            </>
          ) : (
            <div className="studio-mobile__upload">
              <div className="studio-mobile__intro">
                <p className="eyebrow eyebrow--dark">Getting started</p>
                <h2>Recorded movement, arranged to your rhythm.</h2>
                <p>
                  Upload a piece of music. The engine reads its beat, retrieves recorded adavu
                  phrases, and builds a stage you can inspect phrase by phrase.
                </p>
              </div>
              {uploadCard}
            </div>
          )}
        </div>
        {dialogs}
      </div>
    );
  }

  return (
    <div className="studio-page">
      {bars}
      {errorBanner}
      <div className="studio-shell">
        <div className={`studio-grid${job ? ' has-job' : ''}`}>
          <div className="studio-main">
            {stage}
            {job ? (
              <>
                {transport}
                {waveform}
                <PhraseTimeline
                  segments={segments}
                  duration={duration}
                  currentIndex={currentIndex}
                  onSeek={seek}
                />
                {!audioReady && (
                  <p className="studio-inline-alert" role="status">
                    <Info size={14} aria-hidden="true" />
                    The engine did not retain the source audio for this session. Timeline clicks
                    still move the recorded stage, but audio playback is unavailable.
                  </p>
                )}
                {player.error && (
                  <p className="studio-inline-alert" role="alert">
                    <Info size={14} aria-hidden="true" />
                    <span>{player.error}</span>
                    <button type="button" className="studio-inline-retry" onClick={retryAudio}>
                      Retry audio
                    </button>
                  </p>
                )}
              </>
            ) : (
              <div className="studio-idle-copy">
                <Eyebrow className="eyebrow--dark">Before you begin</Eyebrow>
                <h2>Start with a recording.</h2>
                <p>
                  The dancer holds a resting pose until your recording is ready. Once the engine has arranged the steps, press play to follow the sequence.
                </p>
                <ol className="studio-steps">
                  <li><span>01</span> Choose a recording and, if you know it, its tala.</li>
                  <li><span>02</span> The engine estimates beats and retrieves recorded phrases.</li>
                  <li><span>03</span> Inspect every phrase, join score, and hand-shape prior.</li>
                </ol>
              </div>
            )}
          </div>

          <aside className="studio-aside" aria-label="Session workspace">
            {job ? (
              <Inspector
                job={job}
                segments={segments}
                currentIndex={currentIndex}
                onSeek={seek}
                beatAlignment={beatAlignment}
              />
            ) : (
              uploadCard
            )}
          </aside>
        </div>
        <p className="studio-footnote">
          Nritya retrieves recorded Bharatanatyam phrases from a local dataset and re-times them.
          It does not generate new joint motion or claim artistic validation. Dataset CC BY-NC-ND 4.0.
        </p>
      </div>
      {dialogs}
    </div>
  );
}
