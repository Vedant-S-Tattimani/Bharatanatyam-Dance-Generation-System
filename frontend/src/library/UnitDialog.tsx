import { Link } from 'react-router-dom';
import { Dialog } from '@/components/Dialog';
import { Button } from '@/components/Button';
import { PoseFigure } from '@/library/PoseFigure';
import { formatDecimal, formatPercent, formatTime, prettyAdavu } from '@/lib/format';
import type { CatalogueUnit } from '@/lib/types';

interface UnitDialogProps {
  unit: CatalogueUnit | null;
  open: boolean;
  onClose: () => void;
  onFilterFamily: (family: string) => void;
}

function Coverage({ label, value }: { label: string; value: number }) {
  const fraction = Math.max(0, Math.min(1, Number(value) || 0));
  return (
    <div className="coverage">
      <div className="coverage__head">
        <span>{label}</span>
        <span>{formatPercent(fraction, 0)}</span>
      </div>
      <div
        className="coverage__track"
        role="progressbar"
        aria-label={`${label} hand landmark coverage`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(fraction * 100)}
      >
        <span className="coverage__fill" style={{ width: `${fraction * 100}%` }} />
      </div>
    </div>
  );
}

export function UnitDialog({ unit, open, onClose, onFilterFamily }: UnitDialogProps) {
  return (
    <Dialog
      open={open && unit !== null}
      onClose={onClose}
      title={unit ? prettyAdavu(unit.adavu) : 'Phrase detail'}
      description={unit ? `${unit.source_stem} · ${unit.unit_id}` : undefined}
      size="lg"
      footer={
        unit ? (
          <>
            <Button variant="ghost" onClick={onClose}>Close</Button>
            <div className="dialog__footer-group">
              <Button
                variant="secondary"
                onClick={() => {
                  onFilterFamily(unit.adavu);
                  onClose();
                }}
              >
                Filter this family
              </Button>
              <Button to="/studio">Open the studio</Button>
            </div>
          </>
        ) : null
      }
    >
      {unit && (
        <div className="unit-detail">
          <div className="unit-detail__badges">
            <span className={`badge ${unit.confirmed ? 'badge--confirmed' : 'badge--unconfirmed'}`}>
              {unit.confirmed ? 'Confirmed phrase' : 'Unconfirmed phrase'}
            </span>
            <span className="badge badge--quiet">{unit.beat_count} beats</span>
            <span className="badge badge--quiet">{formatTime(unit.duration_s)}</span>
          </div>

          <div className="pose-pair">
            <figure className="pose-pair__item">
              <PoseFigure pose={unit.start_pose} label={`Start pose of ${prettyAdavu(unit.adavu)}`} />
              <figcaption>Start · recorded frame {unit.start_frame}</figcaption>
            </figure>
            <span className="pose-pair__arrow" aria-hidden="true">→</span>
            <figure className="pose-pair__item">
              <PoseFigure pose={unit.end_pose} tone="muted" label={`End pose of ${prettyAdavu(unit.adavu)}`} />
              <figcaption>End · recorded frame {unit.end_frame}</figcaption>
            </figure>
          </div>

          <dl className="detail-grid">
            <div><dt>Duration</dt><dd>{formatDecimal(unit.duration_s, 2)} s</dd></div>
            <div><dt>Beats</dt><dd>{unit.beat_count} × {unit.tala_beats}-beat cycle</dd></div>
            <div><dt>Source tempo</dt><dd>{formatDecimal(unit.bpm, 1)} BPM</dd></div>
            <div><dt>Frames</dt><dd>{unit.start_frame}–{unit.end_frame} at {formatDecimal(unit.fps, 1)} fps</dd></div>
            <div><dt>Foot strikes</dt><dd>{unit.foot_strikes.length}</dd></div>
            <div><dt>Beat source</dt><dd>{unit.beat_source}</dd></div>
          </dl>

          <section className="unit-detail__section" aria-labelledby="coverage-heading">
            <h3 id="coverage-heading">Hand landmark coverage</h3>
            <p className="unit-detail__note">
              The share of frames in this phrase where MediaPipe detected hand landmarks. Missing
              hands are never invented; the studio renders only what was recorded.
            </p>
            <div className="coverage-grid">
              <Coverage label="Left hand" value={unit.left_hand_ratio} />
              <Coverage label="Right hand" value={unit.right_hand_ratio} />
            </div>
          </section>

          <section className="unit-detail__section" aria-labelledby="beats-heading">
            <h3 id="beats-heading">Recorded beat times</h3>
            {unit.beat_times_s.length > 0 ? (
              <ul className="beat-chips">
                {unit.beat_times_s.map((time, index) => (
                  <li key={`${time}-${index}`} className="beat-chip">
                    <span className="beat-chip__index">{index + 1}</span>
                    <span>{time.toFixed(3)} s</span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="unit-detail__note">No beat times were stored for this phrase.</p>
            )}
          </section>

          <p className="unit-detail__footnote">
            Boundary poses show the first and last recorded frames. The studio plays every frame in
            between and aligns the phrase to the beat grid of your recording.
            {' '}
            <Link to="/about" onClick={onClose}>Read how retrieval works</Link>.
          </p>
        </div>
      )}
    </Dialog>
  );
}
