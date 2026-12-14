import { memo, useEffect, useRef } from 'react';
import { formatTime, prettyAdavu } from '@/lib/format';
import type { PhraseSegment } from '@/lib/types';

interface PhraseTimelineProps {
  segments: PhraseSegment[];
  duration: number;
  currentIndex: number;
  onSeek: (time: number) => void;
  compact?: boolean;
}

export const PhraseTimeline = memo(function PhraseTimeline({
  segments,
  duration,
  currentIndex,
  onSeek,
  compact = false,
}: PhraseTimelineProps) {
  const trackRef = useRef<HTMLOListElement>(null);

  useEffect(() => {
    if (!compact) return;
    const active = trackRef.current?.querySelector<HTMLElement>('[data-active="true"]');
    active?.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'center' });
  }, [compact, currentIndex]);

  if (segments.length === 0) {
    return (
      <div className={`timeline${compact ? ' timeline--compact' : ''}`}>
        <div className="timeline__head">
          <span>Phrase timeline</span>
          <span>No phrases yet</span>
        </div>
        <p className="timeline__empty">The timeline appears once the engine has planned a recording.</p>
      </div>
    );
  }

  return (
    <div className={`timeline${compact ? ' timeline--compact' : ''}`}>
      <div className="timeline__head">
        <span>Phrase timeline</span>
        <span>
          {segments.length} recorded {segments.length === 1 ? 'phrase' : 'phrases'}
          {duration > 0 ? ` · ${formatTime(duration)}` : ''}
        </span>
      </div>
      <ol className="timeline__track" ref={trackRef} aria-label="Phrase timeline">
        {segments.map((segment, index) => {
          const active = index === currentIndex;
          const length = Math.max(segment.end - segment.start, 0.2);
          return (
            <li
              key={`${segment.unitId}-${index}`}
              className="timeline__item"
              style={{ flexGrow: length }}
            >
              <button
                type="button"
                className={`timeline__phrase${active ? ' is-active' : ''}${segment.confirmed ? '' : ' is-unconfirmed'}`}
                onClick={() => onSeek(segment.start)}
                aria-current={active ? 'true' : undefined}
                aria-label={`${prettyAdavu(segment.adavu)}, phrase ${index + 1} of ${segments.length}, ${formatTime(segment.start)} to ${formatTime(segment.end)}${segment.confirmed ? '' : ', unconfirmed'}`}
                title={`${prettyAdavu(segment.adavu)} · ${formatTime(segment.start)}–${formatTime(segment.end)}`}
                data-active={active ? 'true' : 'false'}
              >
                <span className="timeline__index">{String(index + 1).padStart(2, '0')}</span>
                <span className="timeline__name">{prettyAdavu(segment.adavu)}</span>
                <span className="timeline__span">{formatTime(segment.start)}</span>
              </button>
            </li>
          );
        })}
      </ol>
    </div>
  );
});
