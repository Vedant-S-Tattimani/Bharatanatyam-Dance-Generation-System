import { useMemo } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, ArrowUpRight, Compass, Disc3, Layers } from 'lucide-react';
import { Button } from '@/components/Button';
import { Photo } from '@/components/Photo';
import { Reveal } from '@/components/Reveal';
import { Eyebrow, StatusDot } from '@/components/ui';
import { useEngine } from '@/hooks/useEngine';
import {
  ensemblePhoto,
  heroPhoto,
  khajurahoPhoto,
  performanceOnePhoto,
} from '@/lib/photos';
import { formatDecimal, formatPercent, formatTime, prettyAdavu } from '@/lib/format';
import { TALAS } from '@/lib/types';

interface StatProps {
  value: string | number | null;
  label: string;
}

function Stat({ value, label }: StatProps) {
  return (
    <div className={`stat${value == null ? ' is-pending' : ''}`}>
      <span className="stat__value">{value ?? '—'}</span>
      <span className="stat__label">{label}</span>
    </div>
  );
}

const GRAMMAR = [
  {
    number: '01',
    title: 'Adavu',
    body: 'A sequence of steps, bends, and gestures. The library holds recorded phrases from the adavu families — retrieved as whole movements, never synthesised joint by joint.',
  },
  {
    number: '02',
    title: 'Tala',
    body: 'The rhythmic cycle that holds the form together. The engine supports five talas and aligns phrase boundaries to the beats it detects in your recording.',
  },
  {
    number: '03',
    title: 'Mudra',
    body: 'Hand shapes that carry meaning. A locally trained landmark classifier scores compatible phrases as a soft prior. It reads shape; it does not author choreography.',
  },
];

const PROCESS = [
  {
    number: '01',
    title: 'Listen',
    body: 'Estimate tempo, a beat grid, the sam, and one of five tala cycles. Separated percussion can improve the beat estimate; it is optional and slower.',
    tag: 'Measured',
  },
  {
    number: '02',
    title: 'Read',
    body: 'Trace energy, spectral brightness, and onset density across the recording. The resulting calm, flowing, bright, or driving label is a transparent heuristic — not an emotion classifier.',
    tag: 'Measured',
  },
  {
    number: '03',
    title: 'Arrange',
    body: 'Retrieve recorded adavu phrases, score their joins, and align each boundary to the beat. A hand-shape prior can favour phrases whose recorded mudras suit the passage.',
    tag: 'Retrieved · scored',
  },
  {
    number: '04',
    title: 'Watch',
    body: 'Interpolate the recorded pose frames onto a timeline, drive a rigged dancer in the browser, and expose every phrase, beat, and confidence value in the studio.',
    tag: 'Rendered',
  },
];

export default function Landing() {
  const engine = useEngine();
  const catalogue = engine.catalogue;
  const model = engine.model;

  const confirmedUnits = catalogue?.confirmed_units ?? null;
  const familyCount = catalogue?.confirmed_adavu_categories.length ?? null;
  const mudraClasses = model?.metadata?.class_names.length ?? null;
  const mudraAccuracy = model?.metadata?.metrics?.balanced_accuracy ?? null;
  const joinAccuracy = model?.transition_prior.metadata?.metrics?.balanced_accuracy ?? null;
  const refinerGain = model?.motion_refiner.metrics?.relative_error_reduction_pct ?? null;

  const familyPreview = useMemo(() => {
    if (!catalogue) return [];
    return catalogue.confirmed_adavu_categories
      .map((name) => {
        const summary = catalogue.per_adavu_summary[name];
        return summary ? { name, ...summary } : null;
      })
      .filter((entry): entry is NonNullable<typeof entry> => entry !== null)
      .sort((a, b) => b.phrase_units - a.phrase_units)
      .slice(0, 6);
  }, [catalogue]);

  return (
    <div className="landing">
      <section className="hero shell" aria-labelledby="hero-title">
        <Reveal className="hero__copy">
          <Eyebrow>
            <span className="eyebrow__line" aria-hidden="true" />
            Bharatanatyam · Research preview
          </Eyebrow>
          <h1 className="hero__title" id="hero-title">
            Where music
            <br />
            becomes <em>movement.</em>
          </h1>
          <p className="hero__lede">
            NATYA AI listens for the tala, reads the energy of a recording, and arranges recorded
            adavu phrases into a performance you can inspect — frame by frame, beat by beat.
          </p>
          <div className="hero__actions">
            <Button to="/studio" size="lg" trailingIcon={<ArrowRight size={16} />}>
              Open the studio
            </Button>
            <Button to="/library" size="lg" variant="secondary">
              Browse the movement library
            </Button>
          </div>
          <p className="hero__note">
            <StatusDot tone={engine.loading ? 'pending' : engine.online ? 'online' : 'offline'} />
            {engine.loading
              ? 'Connecting to the local engine'
              : engine.online
                ? 'Engine online · every value below comes from the running model'
                : 'Engine offline · live figures remain pending'}
          </p>
        </Reveal>

        <Reveal className="hero__media" delay={0.12} y={24}>
          <div className="hero__photo-wrap">
            <Photo
              photo={heroPhoto}
              priority
              caption
              sizes="(max-width: 900px) 92vw, 42vw"
              objectPosition="50% 28%"
              className="hero__photo"
            />
            <div className="hero__annotation" aria-hidden="true">
              <span>Aramandi</span>
              <span className="hero__annotation-line" />
              <span>Seva Sadan, Bengaluru</span>
            </div>
          </div>
        </Reveal>

        <div className="hero__stats" aria-label="Engine figures">
          <Stat value={confirmedUnits?.toLocaleString() ?? null} label="confirmed phrase units" />
          <Stat value={familyCount} label="adavu families" />
          <Stat value={mudraClasses} label="mudra classes" />
          <Stat value={TALAS.length} label="supported talas" />
        </div>
      </section>

      <section className="section shell" aria-labelledby="grammar-title">
        <Reveal className="section__head">
          <Eyebrow>The form</Eyebrow>
          <h2 className="display-2" id="grammar-title">
            Bharatanatyam has a grammar.
            <br />
            <em>The studio works inside it.</em>
          </h2>
          <p className="section__lede">
            The movement is not improvised from an empty model. It is built from adavus, organised
            by tala, and articulated through mudras. NATYA AI treats those structures as the
            material of the work.
          </p>
        </Reveal>

        <div className="grammar-grid">
          {GRAMMAR.map((item, index) => (
            <Reveal key={item.number} className="grammar-item" delay={index * 0.06}>
              <span className="grammar-item__number">{item.number}</span>
              <h3 className="grammar-item__title">{item.title}</h3>
              <p className="grammar-item__body">{item.body}</p>
            </Reveal>
          ))}
        </div>

        <Reveal className="section__aside">
          <Link to="/about" className="text-link">
            Read the method <ArrowUpRight size={14} aria-hidden="true" />
          </Link>
        </Reveal>
      </section>

      <section className="band band--charcoal" aria-labelledby="process-title">
        <div className="shell band__grid">
          <Reveal className="band__copy">
            <Eyebrow>Method</Eyebrow>
            <h2 className="display-2 display-2--light" id="process-title">
              From a recording
              <br />
              <em>to a stage.</em>
            </h2>
            <p className="band__lede">
              Four steps, each with a visible artefact in the studio. Nothing is hidden behind a
              single “generate” moment.
            </p>
            <Button to="/studio" variant="inverse" trailingIcon={<ArrowRight size={16} />}>
              Take a recording in
            </Button>
          </Reveal>

          <Reveal className="band__photo" delay={0.1}>
            <Photo
              photo={ensemblePhoto}
              caption
              sizes="(max-width: 900px) 92vw, 45vw"
              objectPosition="50% 45%"
            />
          </Reveal>
        </div>

        <div className="shell process">
          {PROCESS.map((step, index) => (
            <Reveal key={step.number} className="process__row" delay={index * 0.04}>
              <span className="process__number">{step.number}</span>
              <div className="process__title-wrap">
                <h3 className="process__title">{step.title}</h3>
                <span className="process__tag">{step.tag}</span>
              </div>
              <p className="process__body">{step.body}</p>
            </Reveal>
          ))}
        </div>
      </section>

      <section className="section shell" aria-labelledby="library-title">
        <div className="split">
          <Reveal className="split__media">
            <Photo
              photo={performanceOnePhoto}
              caption
              sizes="(max-width: 900px) 92vw, 42vw"
              objectPosition="50% 30%"
            />
          </Reveal>
          <Reveal className="split__copy" delay={0.08}>
            <Eyebrow>The library</Eyebrow>
            <h2 className="display-2" id="library-title">
              The library
              <br />
              <em>is the model.</em>
            </h2>
            <p className="section__lede">
              Every phrase was performed by a dancer and recorded. The studio retrieves those
              phrases, re-times them, and scores the joins. It does not invent poses or claim a
              choreography it cannot trace.
            </p>
            <div className="family-list" aria-label="Adavu families by phrase count">
              {familyPreview.length > 0 ? (
                familyPreview.map((family) => (
                  <Link
                    key={family.name}
                    to={`/library?family=${encodeURIComponent(family.name)}`}
                    className="family-row"
                  >
                    <span className="family-row__name">{prettyAdavu(family.name)}</span>
                    <span className="family-row__meta">
                      {family.phrase_units} phrases · {formatTime(family.clean_dur_s)}
                    </span>
                    <ArrowUpRight size={14} aria-hidden="true" />
                  </Link>
                ))
              ) : (
                <div className="family-row family-row--pending">
                  <span className="family-row__name">
                    {engine.loading ? 'Reading the catalogue…' : 'Catalogue unavailable'}
                  </span>
                  <span className="family-row__meta">Family counts appear when the engine responds</span>
                </div>
              )}
            </div>
            <Button to="/library" variant="secondary" trailingIcon={<ArrowRight size={15} />}>
              Browse the full library
            </Button>
          </Reveal>
        </div>
      </section>

      <section className="section section--tinted" aria-labelledby="evidence-title">
        <div className="shell">
          <Reveal className="section__head">
            <Eyebrow>Evidence</Eyebrow>
            <h2 className="display-2" id="evidence-title">
              Built to be questioned.
            </h2>
            <p className="section__lede">
              The engine publishes its held-out metrics and the limits of each model. A high score
              on a bounded task is not a claim of good choreography.
            </p>
          </Reveal>

          <div className="metric-grid">
            <Reveal className="metric-card" delay={0}>
              <span className="metric-card__icon" aria-hidden="true"><Compass size={18} /></span>
              <p className="metric-card__label">Hand-shape prior</p>
              <p className="metric-card__value">{formatPercent(mudraAccuracy)}</p>
              <p className="metric-card__unit">balanced accuracy · held-out landmarks</p>
              <p className="metric-card__note">
                {model?.metadata?.metrics?.test_samples
                  ? `${model.metadata.metrics.test_samples.toLocaleString()} test samples, grouped by source image.`
                  : 'Awaiting model metadata.'}
              </p>
            </Reveal>

            <Reveal className="metric-card" delay={0.05}>
              <span className="metric-card__icon" aria-hidden="true"><Layers size={18} /></span>
              <p className="metric-card__label">Recorded-join prior</p>
              <p className="metric-card__value">{formatPercent(joinAccuracy)}</p>
              <p className="metric-card__unit">balanced accuracy · held-out joins</p>
              <p className="metric-card__note">
                A bounded ordering prior trained on recorded motion, not expert choreography
                supervision.
              </p>
            </Reveal>

            <Reveal className="metric-card" delay={0.1}>
              <span className="metric-card__icon" aria-hidden="true"><Disc3 size={18} /></span>
              <p className="metric-card__label">Motion refiner</p>
              <p className="metric-card__value">
                {refinerGain == null ? '—' : `${formatDecimal(refinerGain)}%`}
              </p>
              <p className="metric-card__unit">lower masked MPJPE · validation</p>
              <p className="metric-card__note">
                Measured against a deliberately corrupted pose baseline. It corrects recorded
                motion; it does not create new movement.
              </p>
            </Reveal>
          </div>

          <Reveal className="section__aside">
            <Link to="/about" className="text-link">
              How the engine works <ArrowUpRight size={14} aria-hidden="true" />
            </Link>
          </Reveal>
        </div>
      </section>

      <section className="closing shell" aria-labelledby="closing-title">
        <Reveal className="closing__copy">
          <Eyebrow>Begin</Eyebrow>
          <h2 className="display-2" id="closing-title">
            Bring a piece
            <br />
            <em>of music.</em>
          </h2>
          <p className="section__lede">
            Upload a recording, choose the tala if you know it, and watch the engine build a
            phrase-by-phrase response. The demo excerpt is there if you want to look first.
          </p>
          <div className="closing__actions">
            <Button to="/studio" size="lg" trailingIcon={<ArrowRight size={16} />}>
              Open the studio
            </Button>
            <Link to="/about" className="text-link">
              Read the limitations
            </Link>
          </div>
        </Reveal>
        <Reveal className="closing__media" delay={0.1}>
          <Photo
            photo={khajurahoPhoto}
            caption
            sizes="(max-width: 900px) 92vw, 38vw"
            objectPosition="50% 32%"
          />
        </Reveal>
      </section>
    </div>
  );
}
