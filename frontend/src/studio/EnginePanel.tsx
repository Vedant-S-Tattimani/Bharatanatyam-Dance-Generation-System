import { Info } from 'lucide-react';
import { Button } from '@/components/Button';
import { formatDecimal, formatPercent, prettyLabel, titleCase } from '@/lib/format';
import type { ChoreographyJob, PhraseSegment } from '@/lib/types';

export function EnginePanel({ job, segments, onSeek }: { job: ChoreographyJob; segments: PhraseSegment[]; onSeek: (time: number) => void }) {
  if (job.beat_source === 'source_video_aligned') {
    return (
      <section className="panel-block">
        <h3 className="panel-block__title">Recorded clip</h3>
        <p className="panel-note">
          This clip plays at the timing of the original recording. The choreography planner
          did not measure foot strikes, phrase transitions or frame timing for this playback.
        </p>
      </section>
    );
  }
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

      {job.phrase_plan && job.phrase_plan.length > 0 && (
        <section className="panel-block" aria-labelledby="choices-heading">
          <h3 className="panel-block__title" id="choices-heading">Movement choices</h3>
          <p className="panel-note">
            {job.phrase_plan.filter(p => p.section_start).length} estimated section changes from
            loudness and onset density. The planner also favors recorded step density and
            footfalls that fit the local percussion. Negative values favor a choice.
          </p>
          {job.sequence_search && (
            <p className="panel-note">
              {job.sequence_search.full_units} of {job.phrase_plan.length} full units.
              {' '}The planner compares total costs across sequences, including foot timing and transitions.
            </p>
          )}
          {job.phrase_plan.map(p => (
            <details key={p.target_beats_s[0]}>
              <summary>
                {formatDecimal(p.target_beats_s[0] ?? 0, 2)}s · {prettyLabel(p.adavu)}
                {p.section_start && ' · Section change'}
              </summary>
              <p className="panel-note">
                {p.unit_id} · {p.cropped ? 'Excerpt' : 'Full unit'} · {p.window_bpm} BPM
                {p.is_sam_start && ' · Sam on selected grid'}
              </p>
              {typeof p.target_beats_s[0] === 'number' && (
                <Button size="sm" variant="ghost" onClick={() => onSeek(p.target_beats_s[0] ?? 0)}>
                  Jump to this phrase
                </Button>
              )}
              {p.audio_rhythm && (
                <p className="panel-note">
                  Percussion: {prettyLabel(p.audio_rhythm.texture)} ({formatDecimal(p.audio_rhythm.onsets_per_beat, 2)} onsets/beat).
                  {p.audio_rhythm.matched_accents !== null && p.audio_rhythm.accented_beats > 0 &&
                    <span>{' '}{p.audio_rhythm.matched_accents}/{p.audio_rhythm.accented_beats} nearby accents matched by recorded footfalls.</span>}
                </p>
              )}
              <dl className="detail-list">
                {Object.entries(p.cost_terms).filter(([key]) => key !== 'tie_break').map(([key, cost]) => (
                  <div key={key}><dt>{titleCase(key)}</dt><dd>{formatDecimal(cost, 3)}</dd></div>
                ))}
                <div><dt>Total cost</dt><dd>{formatDecimal(p.total_cost, 3)}</dd></div>
              </dl>
            </details>
          ))}
        </section>
      )}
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
        Nritya builds each routine from recorded adavu phrases, re-times them to the song, and
        blends the joins. It does not invent new Bharatanatyam steps or validate their artistry.
      </p>

      <p className="panel-note panel-note--small">
        Excluded source stems: {job.excluded_stems.length > 0 ? job.excluded_stems.join(', ') : 'none'}.
        Confirmed share of scheduled phrases: {formatPercent(
          segments.length > 0
            ? segments.filter((segment) => segment.confirmed).length / segments.length
            : null,
          0,
        )}.
      </p>
    </div>
  );
}
