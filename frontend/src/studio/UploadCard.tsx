import { useId, useState, type DragEvent } from 'react';
import {
  AudioLines,
  CircleExclamationPoint,
  FileMusic,
  LoaderCircle,
  Settings2,
  Upload,
  X,
} from 'lucide-react';
import { Button } from '@/components/Button';
import { TALAS, type StudioSettings } from '@/lib/types';
import { formatBytes, formatTime, titleCase } from '@/lib/format';
import type { StudioPhase } from '@/studio/phase';

interface UploadCardProps {
  file: File | null;
  fileDuration: number | null;
  settings: StudioSettings;
  demoAvailable: boolean | null;
  demoLoading: boolean;
  phase: StudioPhase;
  uploadProgress: number;
  elapsed: number;
  error: string | null;
  hasJob: boolean;
  onFile: (file: File) => void;
  onDemo: () => void;
  onClear: () => void;
  onGenerate: () => void;
  onOpenSettings: () => void;
  onCancel: () => void;
}

export const ACCEPTED_RECORDINGS = '.mp3,.wav,.m4a,.flac,.ogg,.aac,.mp4,.mov,.mkv,.webm';
export const isVideoRecording = (name: string) => /\.(mp4|mov|mkv|webm)$/i.test(name);
const MAX_BYTES = 500 * 1024 * 1024;

export function validateAudioFile(file: File): string | null {
  const allowed = /\.(mp3|wav|m4a|flac|ogg|aac)$/i;
  if (!allowed.test(file.name) && !isVideoRecording(file.name)) {
    return 'Choose a supported audio or video recording.';
  }
  if (file.size > MAX_BYTES) {
    return `That file is ${formatBytes(file.size)}. The engine accepts recordings up to 500 MB.`;
  }
  if (file.size === 0) return 'That file is empty.';
  return null;
}

function durationLabel(mode: StudioSettings['durationMode']): string {
  return mode === 'full' ? 'Full recording' : `First ${mode} seconds`;
}

export function UploadCard({
  file,
  fileDuration,
  settings,
  demoAvailable,
  demoLoading,
  phase,
  uploadProgress,
  elapsed,
  error,
  hasJob,
  onFile,
  onDemo,
  onClear,
  onGenerate,
  onOpenSettings,
  onCancel,
}: UploadCardProps) {
  const inputId = useId();
  const [dragging, setDragging] = useState(false);
  const busy = phase === 'preparing' || phase === 'uploading' || phase === 'analyzing';
  const tala = TALAS.find((option) => option.value === settings.tala);
  const percent = Math.round(uploadProgress * 100);

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    const dropped = event.dataTransfer.files?.[0];
    if (dropped) onFile(dropped);
  };

  return (
    <section className="upload-card" aria-labelledby="upload-heading">
      <div className="upload-card__head">
        <div>
          <p className="eyebrow eyebrow--dark">New recording</p>
          <h2 className="upload-card__title" id="upload-heading">
            {file ? 'Ready to play.' : 'Add music.'}
          </h2>
        </div>
        <span className="upload-card__badge">Soundtrack only</span>
      </div>

      <div
        className={`dropzone${dragging ? ' is-dragging' : ''}${file ? ' has-file' : ''}`}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
      >
        <input
          id={inputId}
          type="file"
          className="visually-hidden"
          accept={ACCEPTED_RECORDINGS}
          onChange={(event) => {
            const selected = event.target.files?.[0];
            if (selected) onFile(selected);
            event.target.value = '';
          }}
        />
        <label htmlFor={inputId} className="dropzone__main">
          <span className="dropzone__icon" aria-hidden="true">
            {file ? <FileMusic size={22} /> : <Upload size={22} />}
          </span>
          <span className="dropzone__body">
            <span className="dropzone__title">
              {file ? file.name : 'Choose an audio or video file'}
            </span>
            <span className="dropzone__meta">
              {file
                ? `${formatBytes(file.size)}${fileDuration ? ` · ${formatTime(fileDuration)}` : ''} · choose another`
                : 'MP3, WAV, M4A, FLAC, OGG, AAC, MP4, MOV, MKV, WebM · up to 500 MB'}
            </span>
          </span>
          {!file && <span className="dropzone__action">Browse</span>}
        </label>
        {file && (
          <button
            type="button"
            className="dropzone__clear"
            aria-label="Remove this recording"
            onClick={onClear}
          >
            <X size={16} aria-hidden="true" />
          </button>
        )}
      </div>

      {file && isVideoRecording(file.name) && (
        <p className="upload-progress__note">Only the soundtrack drives the dance. Video frames are not used or kept.</p>
      )}

      {!file && (
        <div className="demo-row">
          <div>
            <p className="demo-row__label">No recording at hand?</p>
            <p className="demo-row__note">
              Try a short excerpt from the movement library.
            </p>
          </div>
          {demoAvailable === true ? (
            <Button
              variant="ghost"
              size="sm"
              onClick={onDemo}
              disabled={demoLoading}
              icon={demoLoading ? <LoaderCircle className="spin" size={14} /> : <AudioLines size={14} />}
            >
              {demoLoading ? 'Loading' : 'Use demo'}
            </Button>
          ) : demoAvailable === false ? (
            <span className="demo-row__unavailable">Demo not installed</span>
          ) : (
            <span className="demo-row__unavailable">Checking demo…</span>
          )}
        </div>
      )}

      <button type="button" className="settings-summary" onClick={onOpenSettings} disabled={busy}>
        <Settings2 size={15} aria-hidden="true" />
        <span className="settings-summary__main">
          <span>{tala?.label ?? titleCase(settings.tala)} tala</span>
          <span className="settings-summary__sep" aria-hidden="true">·</span>
          <span>{settings.fps} fps</span>
          <span className="settings-summary__sep" aria-hidden="true">·</span>
          <span>{file && isVideoRecording(file.name) ? 'Full video soundtrack' : durationLabel(settings.durationMode)}</span>
          {settings.includeUnconfirmed && (
            <>
              <span className="settings-summary__sep" aria-hidden="true">·</span>
              <span>unconfirmed on</span>
            </>
          )}
        </span>
        <span className="settings-summary__action">Adjust</span>
      </button>

      {busy ? (
        <div className="upload-progress" role="status">
          {phase === 'preparing' && (
            <>
              <p className="upload-progress__title">Preparing recording</p>
              <p className="upload-progress__note">
                {file && isVideoRecording(file.name)
                  ? 'Studio uses the full soundtrack, not the video frames.'
                  : `Preparing the ${durationLabel(settings.durationMode).toLowerCase()} in this browser.`}
              </p>
            </>
          )}
          {phase === 'uploading' && (
            <>
              <div className="upload-progress__head">
                <p className="upload-progress__title">Uploading recording</p>
                <span className="upload-progress__value">{percent}%</span>
              </div>
              <div
                className="progress-track"
                role="progressbar"
                aria-label="Upload progress"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={percent}
              >
                <span className="progress-track__fill" style={{ width: `${percent}%` }} />
              </div>
              <p className="upload-progress__note">Real upload progress. Analysis begins on the engine after the file arrives.</p>
            </>
          )}
          {phase === 'analyzing' && (
            <>
              <div className="upload-progress__head">
                <p className="upload-progress__title">Analysing and planning</p>
                <span className="upload-progress__value">{formatTime(elapsed)}</span>
              </div>
              <div className="progress-track progress-track--indeterminate" role="progressbar" aria-label="Analysis in progress">
                <span className="progress-track__fill" />
              </div>
              <p className="upload-progress__note">
                The engine analyses rhythm, retrieves recorded phrases, and scores joins in one
                synchronous run. It does not stream step-by-step progress.
              </p>
            </>
          )}
          <button type="button" className="text-button text-button--dark" onClick={onCancel}>
            Cancel generation
          </button>
        </div>
      ) : (
        <Button
          size="lg"
          variant="inverse"
          block
          onClick={onGenerate}
          disabled={!file}
          trailingIcon={<AudioLines size={16} />}
        >
          {hasJob ? 'Generate a new response' : 'Generate choreography'}
        </Button>
      )}

      {error && (
        <p className="upload-error" role="alert">
          <CircleExclamationPoint size={15} aria-hidden="true" />
          <span>{error}</span>
        </p>
      )}

      <p className="upload-card__terms">
        Audio is written to the local engine output directory and remains on this machine. The
        movement dataset is CC BY-NC-ND 4.0; this build is for non-commercial research and
        education.
      </p>
    </section>
  );
}
