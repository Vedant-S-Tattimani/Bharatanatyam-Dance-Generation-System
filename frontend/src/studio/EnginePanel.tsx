import { Info } from 'lucide-react';
import { formatDecimal, formatPercent, prettyLabel, titleCase } from '@/lib/format';
import type { ChoreographyJob } from '@/lib/types';

export function EnginePanel({ job }: { job: ChoreographyJob }) {
  const strikes = job.planned_foot_strikes_vs_beats;
  const quant = job.frame_quantization_check_ms;
  const join = job.transition_planning;
  const mudra = job.mudra_planning;

  return (
    <div className="panel-stack">
      <section className="panel-block" aria-labelledby="planning-heading">
        <h3 className="panel-block__title" id="planning-heading">Planning</h3>
        <dl className="detail-list">
          <div><dt>Phrases</dt><dd>{job.phrase_count}</dd></div>
          <div><dt>Unique families</dt><dd>{job.adavus_used.length}</dd></div>
          <div><dt>Source clips</dt><dd>{job.source_stems_used.length}</dd></div>
          <div><dt>Timeline</dt><dd>{job.fps} fps · {job.n_frames.toLocaleString()} frames</dd></div>
          <div><dt>Unconfirmed allowed</dt><dd>{job.include_unconfirmed ? 'Yes' : 'No'}</dd></div>
          <div><dt>Beat source</dt><dd>{titleCase(job.beat_source)}</dd></div>
        </dl>
      </section>

      <section className="panel-block" aria-labelledby="priors-heading">
        <h3 className="panel-block__title" id="priors-heading">Priors used</h3>
        <dl className="detail-list">
          <div><dt>Join prior</dt><dd>{join.enabled ? `${join.scored_joins} joins scored` : 'Off'}</dd></div>
          {join.enabled && (
            <>
              <div><dt>Mean join score</dt><dd>{formatDecimal(join.mean_score, 2)}</dd></div>
              <div><dt>Model</dt><dd className="detail-list__name">{join.model}</dd></div>
            </>
          )}
          <div>
            <dt>Mudra prior</dt>
            <dd>{mudra.enabled ? `${mudra.annotated_units.toLocaleString()} units annotated` : 'Off'}</dd>
          </div>
          {mudra.enabled && mudra.selected_labels.length > 0 && (
            <div><dt>Selected shapes</dt><dd>{mudra.selected_labels.map(prettyLabel).join(', ')}</dd></div>
          )}
        </dl>
        {join.scope && <p className="panel-note">{join.scope}</p>}
      </section>

      <section className="panel-block" aria-labelledby="checks-heading">
        <h3 className="panel-block__title" id="checks-heading">Checks</h3>
        <dl className="detail-list">
          <div>
            <dt>Foot strikes</dt>
            <dd>{strikes.strike_count} across {strikes.beat_count} beats</dd>
          </div>
          <div>
            <dt>Median strike error</dt>
            <dd>{formatDecimal(strikes.median_ms, 1)} ms</dd>
          </div>
          <div>
            <dt>Same-tempo baseline</dt>
            <dd>{formatDecimal(strikes.same_tempo_random_baseline_ms, 1)} ms</dd>
          </div>
          <div>
            <dt>Frame quantisation</dt>
            <dd>{formatDecimal(quant.median_ms, 1)} ms median · {formatDecimal(quant.p95_ms, 1)} ms p95</dd>
          </div>
          <div>
            <dt>Body join distance</dt>
            <dd>{formatDecimal(job.transition_metrics.body.median_torso, 3)} torso median</dd>
          </div>
        </dl>
        <p className="panel-note">
          Foot-strike alignment compares recorded strike events with the estimated beat grid. A
          lower number does not verify musical accuracy; the beat source above is the engine&apos;s
          own estimate unless it says verified.
        </p>
      </section>

      <p className="panel-footnote">
        <Info size={13} aria-hidden="true" />
        Movement is retrieved from recorded phrases and re-timed. No joint angles are synthesised
        and no generated choreography is claimed to be artistically validated.
      </p>

      <p className="panel-note panel-note--small">
        Unconfirmed phrases excluded: {job.excluded_stems.length > 0 ? job.excluded_stems.join(', ') : 'none'}.
        Confirmed share of scheduled phrases: {formatPercent(
          job.timeline_events.length > 0
            ? job.timeline_events.filter((event) => event.confirmed).length / job.timeline_events.length
            : null,
          0,
        )}.
      </p>
    </div>
  );
}
