import { Info } from 'lucide-react';
import { formatDecimal, formatPercent, formatTime, prettyLabel, titleCase } from '@/lib/format';
import { TALAS, type ChoreographyJob } from '@/lib/types';

export function RecordingPanel({ job }: { job: ChoreographyJob }) {
  const analysis = job.audio_analysis;
  const tala = TALAS.find((option) => option.value === analysis.tala);
  const intensity = Number(job.affect.intensity_score);

  return (
    <div className="panel-stack">
      <section className="panel-block" aria-labelledby="recording-heading">
        <h3 className="panel-block__title" id="recording-heading">Recording</h3>
        <dl className="detail-list">
          <div>
            <dt>File</dt>
            <dd className="detail-list__name" title={analysis.source_file}>
              {analysis.source_file}
            </dd>
          </div>
          <div><dt>Length</dt><dd>{formatTime(analysis.duration_s)}</dd></div>
          <div><dt>Sample rate</dt><dd>{analysis.sample_rate.toLocaleString()} Hz</dd></div>
          <div>
            <dt>Tala</dt>
            <dd>{tala ? `${tala.label} · ${tala.beats} beats` : titleCase(analysis.tala)}</dd>
          </div>
          {analysis.nadai && (
            <div>
              <dt>Nadai</dt>
              <dd>{titleCase(analysis.nadai.gati)} · {analysis.nadai.subdivision} sub-beats</dd>
            </div>
          )}
          <div><dt>Detected tempo</dt><dd>{formatDecimal(job.song_bpm, 1)} BPM</dd></div>
          <div><dt>Beats tracked</dt><dd>{analysis.beat_count.toLocaleString()}</dd></div>
          <div><dt>First sam</dt><dd>{analysis.first_sam_index + 1} · {analysis.sam_source}</dd></div>
          {typeof analysis.musical_patterns.cadence_count === 'number' && analysis.musical_patterns.cadence_count > 0 && (
            <div><dt>Korvai cadences</dt><dd>{analysis.musical_patterns.cadence_count}</dd></div>
          )}
          <div><dt>Beat source</dt><dd>{titleCase(job.beat_source)}</dd></div>
          <div><dt>Percussion</dt><dd>{prettyLabel(analysis.separation_backend)}</dd></div>
          <div><dt>Onsets</dt><dd>{analysis.onset_count.toLocaleString()}</dd></div>
          {analysis.tempo_scale !== 1 && (
            <div><dt>Tempo scale</dt><dd>×{formatDecimal(analysis.tempo_scale, 2)}</dd></div>
          )}
          {analysis.offset_ms !== 0 && (
            <div><dt>Grid offset</dt><dd>{formatDecimal(analysis.offset_ms, 0)} ms</dd></div>
          )}
        </dl>
        <p className="panel-note">{analysis.separation_detail}</p>
      </section>

      <section className="panel-block" aria-labelledby="affect-heading">
        <h3 className="panel-block__title" id="affect-heading">Affect estimate</h3>
        <div className="affect-head">
          <span className="affect-label">{prettyLabel(job.affect.label)}</span>
          <span className="affect-score">{formatPercent(Number.isFinite(intensity) ? intensity : null, 0)} intensity</span>
        </div>
        <div
          className="affect-meter"
          role="meter"
          aria-label="Estimated intensity"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round((Number.isFinite(intensity) ? intensity : 0) * 100)}
        >
          <span style={{ width: `${Math.round((Number.isFinite(intensity) ? intensity : 0) * 100)}%` }} />
        </div>
        <dl className="detail-list detail-list--compact">
          <div><dt>Mean energy</dt><dd>{formatDecimal(job.affect.energy_mean, 3)}</dd></div>
          <div><dt>Peak energy</dt><dd>{formatDecimal(job.affect.energy_peak, 3)}</dd></div>
          <div><dt>Brightness</dt><dd>{formatDecimal(job.affect.brightness_mean, 2)}</dd></div>
          <div><dt>Onsets / 10 s</dt><dd>{formatDecimal(job.affect.onset_density_per_10s, 1)}</dd></div>
        </dl>
        <p className="panel-note">
          {job.affect.basis}
          {job.affect.rasa_hint ? ` Suggested context: ${prettyLabel(job.affect.rasa_hint)}.` : ''}
        </p>
        <p className="panel-footnote">
          <Info size={13} aria-hidden="true" />
          This is a transparent heuristic over loudness, brightness, onset density, and tempo — not
          emotion detection, audience response, or a claim about rasa.
        </p>
      </section>
    </div>
  );
}
