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
  sourceMediaUrl,
} from '@/lib/api';
import { computePeaks, decodeAudioFile, decodeAudioUrl, trimAudioFile } from '@/lib/audio';
import { errorMessage, formatBytes, formatTime, titleCase } from '@/lib/format';
import type { ChoreographyJob, DemoInfo, StudioSettings } from '@/lib/types';
import { DEFAULT_SETTINGS } from '@/lib/types';
import {
  canCaptureStageVideo,
  startStageVideoRecording,
  type RecordedStageVideo,
  type StageRecorderHandle,
} from '@/studio/exportVideo';
import { buildSegments, estimateHandDepthScale, segmentIndexAt } from '@/studio/job';
import { HistoryDialog } from '@/studio/HistoryDialog';
import { Inspector } from '@/studio/Inspector';
import { PhraseTimeline } from '@/studio/PhraseTimeline';
import { isBusy, type StudioPhase } from '@/studio/phase';
import { SettingsDialog } from '@/studio/SettingsDialog';
import { StudioStage, type StudioStageHandle } from '@/studio/StudioStage';
import { Transport } from '@/studio/Transport';
import { UploadCard, validateAudioFile } from '@/studio/UploadCard';
import { useAudioPlayer } from '@/studio/useAudioPlayer';
import { Waveform, type WaveformHandle } from '@/studio/Waveform';

type View = '3d' | '2d';
type Framing = 'full' | 'upper' | 'wide';
type DetailTab = 'phrases' | 'recording' | 'engine';
type WaveformStatus = 'idle' | 'loading' | 'ready' | 'error';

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

  const handleFrame = useCallback((time: number) => {
    stageRef.current?.renderAt(time);
    waveformRef.current?.setTime(time);
  }, []);

  const player = useAudioPlayer({
    fallbackDuration: job?.duration_s ?? 0,
    onFrame: handleFrame,
  });
  const { audioRef, setSource, play: playAudio, pause: pauseAudio, seek, skip, toggle, setVolume, setMuted } = player;

  const segments = useMemo(() => (job ? buildSegments(job) : []), [job]);
  const currentIndex = segmentIndexAt(segments, player.currentTime);
  const activeSegment = currentIndex >= 0 ? segments[currentIndex] ?? null : null;
  const handDepthScale = useMemo(
    () => (job ? estimateHandDepthScale(job.frames) : 1),
    [job],
  );
  const duration = player.duration > 0 ? player.duration : job?.duration_s ?? 0;
  const busy = isBusy(phase);
  const families = engine.catalogue?.confirmed_adavu_categories ?? [];
  const familiesPending = engine.loading;
  const talaLabel = job ? titleCase(job.tala) : titleCase(settings.tala);
  const sourceLabel = job?.audio_analysis.source_file ?? file?.name ?? 'No recording selected';
  const audioReady = Boolean(player.src);

  const loadWaveform = useCallback(async (url: string) => {
    waveformAbortRef.current?.abort();
    const controller = new AbortController();
    waveformAbortRef.current = controller;
    setWaveformStatus('loading');
    setPeaks(null);
    try {
      const buffer = await decodeAudioUrl(url, controller.signal);
      if (controller.signal.aborted) return;
      setPeaks(computePeaks(buffer));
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
    (nextJob: ChoreographyJob) => {
      recorderRef.current?.stop(true);
      recorderRef.current = null;
      setRecording(false);
      closeExportedVideo();
      pauseAudio();
      setJob(nextJob);
      setPhase('ready');
      setError(null);
      setUploadOpen(false);
      setUploadProgress(0);
      const url =
        nextJob.source_available === false ? null : sourceMediaUrl(nextJob.job_id);
      setSource(url);
      setSearchParams(
        (previous) => {
          const next = new URLSearchParams(previous);
          next.set('job', nextJob.job_id);
          return next;
        },
        { replace: true },
      );
      if (url) {
        void loadWaveform(url);
      } else {
        setPeaks(null);
        setWaveformStatus('error');
      }
    },
    [closeExportedVideo, loadWaveform, pauseAudio, setSearchParams, setSource],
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
      void readFileDuration(nextFile);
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
      if (settings.durationMode !== 'full') {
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
    if (parameter) void loadJob(parameter);
  }, [loadJob, searchParams]);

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

  const stage = (
    <div className="studio-stage-frame">
      <StudioStage
        ref={stageRef}
        job={job}
        view={view}
        onViewChange={setView}
        framing={framing}
        onFramingChange={setFraming}
        handDepthScale={handDepthScale}
        activeSegment={activeSegment}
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

  const errorBanner =
    error && !uploadOpen && job ? (
      <div className="studio-alert" role="alert">
        <CircleExclamationPoint size={16} aria-hidden="true" />
        <p>{error}</p>
        <button type="button" className="studio-alert__close" onClick={() => setError(null)} aria-label="Dismiss error">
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
          <Eyebrow className="eyebrow--dark">AI Dance Studio</Eyebrow>
          <div className="studio-bar__heading">
            <h1>Studio</h1>
            <span className="studio-bar__source" title={sourceLabel}>{sourceLabel}</span>
          </div>
        </div>
        <div className="studio-bar__meta">
          <span className="studio-bar__status">
            <StatusDot tone={engine.loading ? 'pending' : engine.online ? 'online' : 'offline'} />
            {engine.loading ? 'Connecting' : engine.online ? 'Engine online' : 'Engine offline'}
          </span>
          <span className="studio-bar__preview">Research preview</span>
        </div>
        <div className="studio-bar__actions">
          {job && (
            <button
              type="button"
              className={`studio-action${recording ? ' is-recording' : ''}`}
              onClick={toggleRecording}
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
            disabled={busy || recording}
          >
            <Clock size={16} aria-hidden="true" />
            <span>History</span>
          </button>
          <button
            type="button"
            className="studio-action"
            onClick={() => setSettingsOpen(true)}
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
                  <Info size={14} aria-hidden="true" /> {player.error}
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
                    <Info size={14} aria-hidden="true" /> {player.error}
                  </p>
                )}
              </>
            ) : (
              <div className="studio-idle-copy">
                <Eyebrow className="eyebrow--dark">Before you begin</Eyebrow>
                <h2>Nothing is generated until the engine answers.</h2>
                <p>
                  The stage on the left is a recorded resting pose, not a preview of invented
                  choreography. Add audio to receive a real phrase timeline.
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
              />
            ) : (
              uploadCard
            )}
          </aside>
        </div>
        <p className="studio-footnote">
          NATYA AI retrieves recorded Bharatanatyam phrases from a local dataset and re-times them.
          It does not generate new joint motion or claim artistic validation. Dataset CC BY-NC-ND 4.0.
        </p>
      </div>
      {dialogs}
    </div>
  );
}
