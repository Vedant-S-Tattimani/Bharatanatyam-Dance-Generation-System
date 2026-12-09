import {
  Pause,
  Play,
  RotateCcw,
  RotateCw,
  SkipBack,
  SkipForward,
  Volume1,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { formatTimecode, prettyAdavu } from '@/lib/format';
import type { PhraseSegment } from '@/lib/types';

interface TransportProps {
  playing: boolean;
  currentTime: number;
  duration: number;
  volume: number;
  muted: boolean;
  audioReady: boolean;
  activeSegment: PhraseSegment | null;
  activeIndex: number;
  segmentCount: number;
  onToggle: () => void;
  onSkip: (delta: number) => void;
  onVolume: (volume: number) => void;
  onMute: (muted: boolean) => void;
  onPrevPhrase: () => void;
  onNextPhrase: () => void;
  compact?: boolean;
}

function volumeIcon(volume: number, muted: boolean) {
  if (muted || volume === 0) return <VolumeX size={17} aria-hidden="true" />;
  if (volume < 0.5) return <Volume1 size={17} aria-hidden="true" />;
  return <Volume2 size={17} aria-hidden="true" />;
}

export function Transport({
  playing,
  currentTime,
  duration,
  volume,
  muted,
  audioReady,
  activeSegment,
  activeIndex,
  segmentCount,
  onToggle,
  onSkip,
  onVolume,
  onMute,
  onPrevPhrase,
  onNextPhrase,
  compact = false,
}: TransportProps) {
  const phraseLabel = activeSegment
    ? `${activeIndex + 1} of ${segmentCount} · ${prettyAdavu(activeSegment.adavu)}`
    : segmentCount > 0
      ? 'Between phrases'
      : 'No phrases';

  return (
    <div className={`transport${compact ? ' transport--compact' : ''}`}>
      <div className="transport__controls">
        <button
          type="button"
          className="transport__skip"
          onClick={() => onSkip(-5)}
          aria-label="Back five seconds"
          title="Back five seconds (←)"
        >
          <RotateCcw aria-hidden="true" size={18} />
          <span>5</span>
        </button>

        <button
          type="button"
          className="transport__play"
          onClick={onToggle}
          disabled={!audioReady}
          aria-label={playing ? 'Pause choreography' : 'Play choreography'}
          title={audioReady ? 'Play or pause (space)' : 'Retained audio is not available'}
        >
          {playing ? <Pause aria-hidden="true" size={20} /> : <Play aria-hidden="true" size={20} />}
        </button>

        <button
          type="button"
          className="transport__skip"
          onClick={() => onSkip(5)}
          aria-label="Forward five seconds"
          title="Forward five seconds (→)"
        >
          <RotateCw aria-hidden="true" size={18} />
          <span>5</span>
        </button>
      </div>

      {!compact && (
        <div className="transport__phrases">
          <button
            type="button"
            className="transport__phrase-btn"
            onClick={onPrevPhrase}
            aria-label="Previous phrase"
            title="Previous phrase"
            disabled={segmentCount === 0}
          >
            <SkipBack aria-hidden="true" size={16} />
          </button>
          <div className="transport__now">
            <span className="transport__phrase">{phraseLabel}</span>
            <span className="transport__clock">
              {formatTimecode(currentTime)} <span aria-hidden="true">/</span>{' '}
              {formatTimecode(duration)}
            </span>
          </div>
          <button
            type="button"
            className="transport__phrase-btn"
            onClick={onNextPhrase}
            aria-label="Next phrase"
            title="Next phrase"
            disabled={segmentCount === 0}
          >
            <SkipForward aria-hidden="true" size={16} />
          </button>
        </div>
      )}

      {compact && (
        <div className="transport__now transport__now--compact">
          <span className="transport__phrase">{phraseLabel}</span>
          <span className="transport__clock">{formatTimecode(currentTime)}</span>
        </div>
      )}

      {!compact && (
        <div className="transport__volume">
          <button
            type="button"
            className="transport__volume-btn"
            onClick={() => onMute(!muted)}
            aria-label={muted ? 'Unmute audio' : 'Mute audio'}
            title={muted ? 'Unmute' : 'Mute'}
          >
            {volumeIcon(volume, muted)}
          </button>
          <label className="transport__range">
            <span className="visually-hidden">Volume</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={muted ? 0 : volume}
              onChange={(event) => onVolume(Number(event.target.value))}
            />
          </label>
          <span className="transport__volume-value">{Math.round((muted ? 0 : volume) * 100)}</span>
        </div>
      )}
    </div>
  );
}
