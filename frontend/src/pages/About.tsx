import { Link } from 'react-router-dom';
import { ArrowRight, ArrowUpRight, Check, Minus } from 'lucide-react';
import { Button } from '@/components/Button';
import { Photo } from '@/components/Photo';
import { Reveal } from '@/components/Reveal';
import { Eyebrow, StatusDot } from '@/components/ui';
import { useEngine } from '@/hooks/useEngine';
import { photos, aboutPhoto } from '@/lib/photos';
import {
  formatDate,
  formatDecimal,
  formatPercent,
  prettyLabel,
} from '@/lib/format';

const PIPELINE = [
  {
    number: '01',
    title: 'Analyse the recording',
    tag: 'Measured',
    body: 'librosa computes the onset envelope, beat track, RMS energy, and spectral brightness. Demucs (htdemucs) can isolate percussion first; when it is unavailable, harmonic-percussive source separation is the fallback. The sam and tala grid are estimated from the chosen cycle.',
    artefact: 'Tempo, beats, sam, five energy/brightness contours',
  },
  {
    number: '02',
    title: 'Retrieve recorded phrases',
    tag: 'Retrieved',
    body: 'The catalogue stores clean segments of recorded adavu motion with boundary poses, beat times, foot strikes, and genuine hand landmarks where MediaPipe found them. The planner arranges and retimes those recorded phrases to fit the chosen rhythm.',
    artefact: 'Confirmed phrase units with boundary poses, beat times, and hand coverage',
  },
  {
    number: '03',
    title: 'Score the joins',
    tag: 'Scored',
    body: 'A locally trained logistic model scores how naturally one recorded phrase flows into the next. A second model scores hand-shape compatibility, and a motion refiner reduces errors in the recorded pose sequence. Each is a bounded prior with a published scope.',
    artefact: 'Join score, mudra labels, transition metrics',
  },
  {
    number: '04',
    title: 'Render the stage',
    tag: 'Rendered',
    body: 'Selected frames are interpolated onto a constant-fps timeline and aligned to the beat grid. The browser stage drives a rigged mesh from the recorded joint directions; the landmark view draws only the joints and hands that were recorded.',
    artefact: '3D stage, waveform, phrase timeline, per-phrase detail',
  },
];

const LIMITS = [
  {
    title: 'It retrieves; it does not compose.',
    body: 'Every pose comes from a recorded adavu phrase. There is no generative model of new Bharatanatyam movement, and no claim that the result is an expert choreography.',
  },
  {
    title: 'The affect label is a heuristic.',
    body: 'Calm, flowing, bright, and driving are derived from loudness, brightness, onset density, and tempo. They are not detected emotions, audience responses, or rasa in the classical sense.',
  },
  {
    title: 'Catalogue quality is provisional.',
    body: 'The local catalogue is marked provisional. ThaThaiThamAdavu remains unconfirmed because its source clips carry an ambiguous alias, and it is excluded unless you opt in.',
  },
  {
    title: 'No expert validation exists.',
    body: 'There are no human labels for beat accuracy, mudra correctness, or choreographic quality. Published metrics describe bounded machine-learning tasks, not cultural or artistic judgement.',
  },
  {
    title: 'Missing landmarks stay missing.',
    body: 'Hand landmarks are absent in many frames. The stage does not invent fingers or fill gaps with generated poses; the interface reports coverage instead.',
  },
  {
    title: 'The body mesh is approximate.',
    body: 'The rigged dancer derives from a locally supplied FBX with no accompanying licence file. Its skin weights and bind pose are approximate, and it is used only in this local research build.',
  },
];

function MetricRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="metric-row">
      <dt>{label}</dt>
      <dd>{value}</dd>
    </div>
  );
}

export default function About() {
  const engine = useEngine();
  const model = engine.model;
  const mudra = model?.metadata;
  const mudraMetrics = mudra?.metrics;
  const join = model?.transition_prior.metadata;
  const joinMetrics = join?.metrics;
  const refiner = model?.motion_refiner;

  return (
    <div className="about-page">
      <section className="about-head shell" aria-labelledby="about-title">
        <Reveal className="about-head__copy">
          <Eyebrow>[ 03 ] / About</Eyebrow>
          <h1 className="display-1" id="about-title">
            Inside
            <br />
            <em>Nritya.</em>
          </h1>
          <p className="section__lede">
            Nritya arranges recorded Bharatanatyam movements to fit your music. Follow the process from the first detected beat to a dancer on the 3D stage.
          </p>
          <div className="about-head__status">
            <p>
              <StatusDot tone={engine.loading ? 'pending' : engine.online ? 'online' : 'offline'} />
              {engine.loading
                ? 'Contacting the local engine'
                : engine.online
                  ? 'Engine online'
                  : 'Engine offline — metadata below may be pending'}
            </p>
            {engine.health?.gpu_name && (
              <p className="about-head__gpu">{engine.health.gpu_name}</p>
            )}
          </div>
          <div className="about-head__actions">
            <Button to="/studio" trailingIcon={<ArrowRight size={15} />}>
              Open the studio
            </Button>
            <Button href="/docs" variant="secondary">
              API reference
            </Button>
          </div>
        </Reveal>
        <Reveal className="about-head__media" delay={0.08}>
          <Photo
            photo={aboutPhoto}
            credit={false}
            priority
            sizes="(max-width: 760px) 92vw, 44vw"
            objectPosition="50% 32%"
          />
        </Reveal>
      </section>

      <section className="section section--tinted" aria-labelledby="pipeline-heading">
        <div className="shell">
          <Reveal className="section__head">
            <Eyebrow>[ 01 ] / Pipeline</Eyebrow>
            <h2 className="display-2" id="pipeline-heading">
              From sound
              <br />
              <em>to stage.</em>
            </h2>
          </Reveal>
          <div className="pipeline">
            {PIPELINE.map((step, index) => (
              <Reveal className="pipeline__row" key={step.number} delay={index * 0.04}>
                <span className="pipeline__number">{step.number}</span>
                <div className="pipeline__title-wrap">
                  <h3>{step.title}</h3>
                  <span className="pipeline__tag">{step.tag}</span>
                </div>
                <div className="pipeline__body">
                  <p>{step.body}</p>
                  <p className="pipeline__artefact">{step.artefact}</p>
                </div>
              </Reveal>
            ))}
          </div>
        </div>
      </section>

      <section className="section shell" aria-labelledby="models-heading">
        <Reveal className="section__head">
          <Eyebrow>[ 02 ] / Models on record</Eyebrow>
          <h2 className="display-2" id="models-heading">
            Model results.
          </h2>
          <p className="section__lede">
            These values are read live from <code>/api/model-info</code>. When an artifact is
            missing, the value is marked pending rather than inferred.
          </p>
        </Reveal>

        <div className="model-grid">
          <Reveal className="model-card">
            <div className="model-card__head">
              <h3>Hand-shape prior</h3>
              <span className={`badge ${mudra ? 'badge--confirmed' : 'badge--quiet'}`}>
                {mudra ? 'Available' : 'Pending'}
              </span>
            </div>
            <p className="model-card__task">{prettyLabel(mudra?.task ?? 'single hand mudra classification')}</p>
            <p className="model-card__value">{formatPercent(mudraMetrics?.balanced_accuracy)}</p>
            <p className="model-card__unit">balanced accuracy</p>
            <dl className="metric-list">
              <MetricRow label="Accuracy" value={formatPercent(mudraMetrics?.accuracy)} />
              <MetricRow label="Macro F1" value={formatPercent(mudraMetrics?.macro_f1)} />
              <MetricRow
                label="Test samples"
                value={mudraMetrics?.test_samples?.toLocaleString() ?? '—'}
              />
              <MetricRow label="Classes" value={mudra?.class_names.length.toString() ?? '—'} />
              <MetricRow label="Created" value={formatDate(mudra?.created_at)} />
            </dl>
            <p className="model-card__scope">
              Reads 21 wrist-relative landmarks with mirror augmentation. It ranks recorded phrases
              by hand shape; it does not verify mudra semantics or generate hand poses.
            </p>
            <p className="model-card__id">{model?.version ?? 'metadata pending'}</p>
          </Reveal>

          <Reveal className="model-card" delay={0.05}>
            <div className="model-card__head">
              <h3>Recorded-join prior</h3>
              <span className={`badge ${join ? 'badge--confirmed' : 'badge--quiet'}`}>
                {join ? 'Available' : 'Pending'}
              </span>
            </div>
            <p className="model-card__task">{prettyLabel(join?.task ?? 'recorded join flow classification')}</p>
            <p className="model-card__value">{formatPercent(joinMetrics?.balanced_accuracy)}</p>
            <p className="model-card__unit">balanced accuracy</p>
            <dl className="metric-list">
              <MetricRow label="ROC AUC" value={formatPercent(joinMetrics?.roc_auc)} />
              <MetricRow label="Average precision" value={formatPercent(joinMetrics?.average_precision)} />
              <MetricRow label="Chance rate" value={formatPercent(joinMetrics?.chance_rate)} />
              <MetricRow
                label="Scored sources"
                value={model?.transition_prior.summary_unit_count?.toLocaleString() ?? '—'}
              />
            </dl>
            <p className="model-card__scope">
              {join?.scope ??
                'A bounded join-ordering prior trained on recorded motion. Not expert choreography supervision.'}
            </p>
            <p className="model-card__id">{model?.transition_prior.version ?? 'metadata pending'}</p>
          </Reveal>

          <Reveal className="model-card" delay={0.1}>
            <div className="model-card__head">
              <h3>Motion refiner</h3>
              <span className={`badge ${refiner?.available ? 'badge--confirmed' : 'badge--quiet'}`}>
                {refiner?.available ? 'Available' : 'Pending'}
              </span>
            </div>
            <p className="model-card__task">Conditional pose refinement</p>
            <p className="model-card__value">
              {refiner?.metrics?.relative_error_reduction_pct == null
                ? '—'
                : `${formatDecimal(refiner.metrics.relative_error_reduction_pct)}%`}
            </p>
            <p className="model-card__unit">relative error reduction</p>
            <dl className="metric-list">
              <MetricRow
                label="Refined MPJPE"
                value={formatDecimal(refiner?.metrics?.val_masked_mpjpe_torso, 4)}
              />
              <MetricRow
                label="Corrupted baseline"
                value={formatDecimal(refiner?.metrics?.corrupted_baseline_mpjpe_torso, 4)}
              />
              <MetricRow
                label="Hand MAE"
                value={formatDecimal(refiner?.metrics?.val_hand_mae_torso, 4)}
              />
              <MetricRow
                label="ARKit MAE"
                value={formatDecimal(refiner?.metrics?.val_arkit_mae, 4)}
              />
            </dl>
            <p className="model-card__scope">
              Validation compares refined poses with a deliberately corrupted version of the same
              recorded motion. This is error correction, not pose generation.
            </p>
            <p className="model-card__id">{refiner?.version ?? 'metadata pending'}</p>
          </Reveal>
        </div>
      </section>

      <section className="section section--charcoal" aria-labelledby="limits-heading">
        <div className="shell">
          <Reveal className="section__head">
            <Eyebrow>[ 03 ] / Limits</Eyebrow>
            <h2 className="display-2 display-2--light" id="limits-heading">
              Current limits.
            </h2>
            <p className="section__lede section__lede--light">
              Use the scores to compare phrases. A dance teacher can judge how well the steps fit the music and tradition.
            </p>
          </Reveal>
          <ul className="limits-list">
            {LIMITS.map((limit, index) => (
              <li key={limit.title}>
                <Reveal className="limit-row" delay={index * 0.03}>
                  <span className="limit-row__mark" aria-hidden="true"><Minus size={16} /></span>
                  <div>
                    <h3>{limit.title}</h3>
                    <p>{limit.body}</p>
                  </div>
                </Reveal>
              </li>
            ))}
          </ul>
        </div>
      </section>

      <section className="section shell" id="credits" aria-labelledby="credits-heading">
        <Reveal className="section__head">
          <Eyebrow>[ 04 ] / Credits &amp; licences</Eyebrow>
          <h2 className="display-2" id="credits-heading">
            Credits.
          </h2>
          <p className="section__lede">
            The movement, photographs, fonts, and libraries in this build carry their own terms.
            They are listed here in full.
          </p>
        </Reveal>

        <div className="credits">
          <div className="credits__block">
            <h3>Movement dataset</h3>
            <p>
              <strong>Bharatanatyam Adavus</strong> by Vibhuti Shah (dataset{' '}
              <code>vibhuti16/bharatnatyam_adavus</code>, revision{' '}
              <code>2c4f81e</code>) is licensed{' '}
              <a
                href="https://creativecommons.org/licenses/by-nc-nd/4.0/"
                target="_blank"
                rel="noreferrer"
              >
                CC BY-NC-ND 4.0
              </a>
              . Non-commercial research and educational use only; no redistribution of adapted
              motion. Source video, extracted motion, audio, jobs, and model weights stay local and
              gitignored.
            </p>
          </div>

          <div className="credits__block">
            <h3>Mudra dataset</h3>
            <p>
              <a
                href="https://huggingface.co/datasets/Samarth0710/bharatanatyam-mudra-dataset"
                target="_blank"
                rel="noreferrer"
              >
                Samarth0710/bharatanatyam-mudra-dataset
              </a>{' '}
              (revision <code>b3df2f9</code>) is licensed MIT. The classifier is derived from
              genuine MediaPipe hand landmarks and is distributed as a local, gitignored artifact.
            </p>
          </div>

          <div className="credits__block">
            <h3>Software</h3>
            <p>
              FastAPI, librosa, Demucs, MediaPipe, scikit-learn, React, Vite, and Three.js r160 (MIT).
              The 3D mesh derives from a locally supplied FBX whose archive included no licence or
              attribution file; it is used only in this local research build and is not treated as
              licensed redistribution.
            </p>
          </div>

          <div className="credits__block">
            <h3>Typefaces</h3>
            <p>
              <a href="/fonts/ANTON_LICENSE.txt" target="_blank" rel="noreferrer">Anton</a>,{' '}
              <a href="/fonts/NEWSREADER_LICENSE.txt" target="_blank" rel="noreferrer">Newsreader</a>{' '}
              and{' '}
              <a href="/fonts/MANROPE_LICENSE.txt" target="_blank" rel="noreferrer">Manrope</a>{' '}
              are self-hosted under the SIL Open Font License. Fonts load locally.
            </p>
          </div>
        </div>

        <div className="photo-credits">
          <div className="photo-credits__head">
            <h3>Performance photography</h3>
            <p>Performance photography from Wikimedia Commons, self-hosted with attribution.</p>
          </div>
          <ul className="photo-credits__list">
            {photos.map((photo) => (
              <li key={photo.file} className="photo-credit">
                <img
                  src={`/photos/${photo.file}`}
                  alt=""
                  width={72}
                  height={72}
                  loading="lazy"
                  decoding="async"
                />
                <div>
                  <p className="photo-credit__caption">{photo.caption}</p>
                  <p className="photo-credit__meta">
                    {photo.artist} ·{' '}
                    <a href={photo.licenseUrl} target="_blank" rel="noreferrer">
                      {photo.license}
                    </a>{' '}
                    ·{' '}
                    <a href={photo.source} target="_blank" rel="noreferrer">
                      Wikimedia Commons
                    </a>
                  </p>
                </div>
              </li>
            ))}
          </ul>
        </div>

        <div className="credits__footer">
          <p>
            <Check size={14} aria-hidden="true" /> All figures on this page are read from the
            running engine or omitted.
          </p>
          <Link to="/studio" className="text-link">
            Open the studio <ArrowUpRight size={14} aria-hidden="true" />
          </Link>
        </div>
      </section>
    </div>
  );
}
