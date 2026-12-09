import { formatDecimal, formatPercent, formatTime, prettyAdavu, prettyLabel } from '@/lib/format';
import type { PhraseSegment } from '@/lib/types';

interface PhrasesPanelProps {
  segments: PhraseSegment[];
  currentIndex: number;
  onSeek: (time: number) => void;
}

export function PhrasesPanel({ segments, currentIndex, onSeek }: PhrasesPanelProps) {
  if (segments.length === 0) {
    return (
      <div className="panel-stack">
        <p className="panel-note">No recorded phrases were scheduled for this job.</p>
      </div>
    );
  }

  return (
    <div className="panel-stack">
      <div className="phrase-list" aria-label="Scheduled phrases">
        {segments.map((segment, index) => {
          const active = index === currentIndex;
          const labels = segment.mudraLabels.slice(0, 3);
          const extra = segment.mudraLabels.length - labels.length;
          return (
            <button
              type="button"
              key={`${segment.unitId}-${index}`}
              className={`phrase-row${active ? ' is-active' : ''}`}
              onClick={() => onSeek(segment.start)}
              aria-current={active ? 'true' : undefined}
              aria-label={`Seek to phrase ${index + 1}, ${prettyAdavu(segment.adavu)}, at ${formatTime(segment.start)}`}
            >
              <span className="phrase-row__index">{String(index + 1).padStart(2, '0')}</span>
              <span className="phrase-row__body">
                <span className="phrase-row__head">
                  <span className="phrase-row__name">{prettyAdavu(segment.adavu)}</span>
                  <span className="phrase-row__time">
                    {formatTime(segment.start)}–{formatTime(segment.end)}
                  </span>
                </span>
                <span className="phrase-row__source">{segment.sourceStem}</span>
                <span className="phrase-row__meta">
                  {segment.confirmed ? (
                    <span className="mini-tag">Confirmed</span>
                  ) : (
                    <span className="mini-tag mini-tag--warn">Unconfirmed</span>
                  )}
                  {segment.transitionScore != null && (
                    <span className="mini-tag mini-tag--quiet">
                      Join {formatDecimal(segment.transitionScore, 2)}
                    </span>
                  )}
                  {segment.mudraLabels.length > 0 && (
                    <span className="mini-tag mini-tag--quiet">
                      Mudra {Math.round(segment.mudraConfidence * 100)}%
                    </span>
                  )}
                </span>
                {labels.length > 0 && (
                  <span className="phrase-row__mudras">
                    {labels.map((label) => (
                      <span key={label}>{prettyLabel(label)}</span>
                    ))}
                    {extra > 0 && <span>+{extra}</span>}
                  </span>
                )}
              </span>
            </button>
          );
        })}
      </div>
      <p className="panel-footnote">
        Mudra labels describe classified hand shapes, not semantic meaning. Join scores rank
        recorded phrase boundaries; they are not expert choreography scores.
      </p>
      <p className="panel-note panel-note--small">
        {segments.filter((segment) => !segment.confirmed).length > 0
          ? `${formatPercent(
              segments.filter((segment) => segment.confirmed).length / segments.length,
              0,
            )} of scheduled phrases are confirmed by the catalogue rules.`
          : 'All scheduled phrases are confirmed by the catalogue rules.'}
      </p>
    </div>
  );
}
