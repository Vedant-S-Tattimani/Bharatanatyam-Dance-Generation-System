import { Link } from 'react-router-dom';
import { ArrowRight, ArrowUpRight } from 'lucide-react';
import { useEngine } from '@/hooks/useEngine';
import { ensemblePhoto, heroPhoto, performanceOnePhoto, shivaPhoto, photoSrc } from '@/lib/photos';
import { formatTime, prettyAdavu } from '@/lib/format';

const chapters = [
  {
    title: 'Find the rhythm.', tag: 'Tala', image: ensemblePhoto, position: '50% 44%',
    text: 'Choose a recording and one of five tala cycles. Nritya tracks beats, accents, and changes in energy across your song.',
    url: '/studio', action: 'Choose a recording',
  },
  {
    title: 'Read the steps.', tag: 'Adavu', image: heroPhoto, position: '50% 27%',
    text: 'Browse recorded steps by family and duration. See how each phrase begins and ends before trying it with music.',
    url: '/library', action: 'Browse recorded steps',
  },
  {
    title: 'Follow the hands.', tag: 'Mudra', image: shivaPhoto, position: '50% 25%',
    text: 'Follow the hand shapes and transitions between recorded phrases. The studio shows the scores and flags missing landmarks.',
    url: '/about', action: 'See how Nritya works',
  },
];

function PrintAction({ to, children }: { to: string; children: string }) {
  return (
    <Link className="print-action" to={to}>
      {children}
      <span aria-hidden="true"><ArrowUpRight /></span>
    </Link>
  );
}

export default function Landing() {
  const { catalogue, loading } = useEngine();
  const families = (catalogue?.confirmed_adavu_categories ?? [])
    .filter((name) => catalogue?.per_adavu_summary[name])
    .sort((a, b) => (catalogue?.per_adavu_summary[b]?.phrase_units ?? 0)
      - (catalogue?.per_adavu_summary[a]?.phrase_units ?? 0))
    .slice(0, 5);

  return (
    <div className="landing shell">
      <section className="poster" data-enter="" aria-labelledby="hero-title" aria-describedby="hero-subtitle">
        <div className="poster-copy">
          <p className="index-label">AI choreography studio</p>
          <h1 id="hero-title">Nritya<span className="visually-hidden">: Bharatanatyam choreography studio</span></h1>
          <p className="poster-sub" id="hero-subtitle">Bharatanatyam<br />set to your music.</p>
          <div className="poster-action">
            <p>Upload a song, arrange recorded dance phrases to its rhythm, and watch the performance in 3D.</p>
            <PrintAction to="/studio">Open studio</PrintAction>
          </div>
        </div>
        <div className="poster-art">
          <img
            src="/brand/nritya.webp"
            alt="Illustration of a Bharatanatyam dancer with jasmine in her hair and red fingertips"
            width="1254" height="1254" fetchPriority="high"
          />
          <span aria-hidden="true">[ 001 ]</span>
        </div>
      </section>

      <section className="chapters" aria-labelledby="chapters-title">
        <h2 className="print-rule" id="chapters-title">[ 01 ] / Elements of dance</h2>
        <div className="chapter-grid">
          {chapters.map(({ title, tag, image, position, url, action, text }, i) => (
            <article className={`chapter chapter--${i + 1}`} key={tag}>
              <figure className="chapter-image">
                <img src={photoSrc(image)} width={image.width} height={image.height} loading="lazy"
                  decoding="async" alt={image.alt} style={{ objectPosition: position }} />
                <span aria-hidden="true">[ 00{i + 2} ]</span>
              </figure>
              <div className="chapter-copy">
                <p className="print-meta"><b>0{i + 1}</b> {tag}</p>
                <h3>{title}</h3>
                <p className="chapter-text">{text}</p>
                <Link className="ink-link" to={url}>{action} <ArrowUpRight size={17} aria-hidden="true" /></Link>
              </div>
            </article>
          ))}
        </div>
      </section>

      <section className="archive" aria-labelledby="archive-title">
        <h2 className="print-rule" id="archive-title">[ 02 ] / Movement library</h2>
        <div className="archive-body">
          <div className="archive-lead">
            <h3>Adavu index.</h3>
            <figure className="archive-art">
              <img src={photoSrc(performanceOnePhoto)} width={performanceOnePhoto.width}
                height={performanceOnePhoto.height} alt={performanceOnePhoto.alt} loading="lazy" decoding="async" />
              <figcaption>Recorded phrase catalogue</figcaption>
            </figure>
          </div>
          <div className="archive-list">
            {families.map((name, i) => {
              const family = catalogue?.per_adavu_summary[name];
              return family && (
                <Link className="archive-row" key={name} to={`/library?family=${encodeURIComponent(name)}`}>
                  <span className="print-meta" aria-hidden="true">0{i + 1}</span>
                  <strong>{prettyAdavu(name)}</strong>
                  <span className="archive-row__detail">{family.phrase_units} phrases · {formatTime(family.clean_dur_s)}</span>
                  <ArrowRight aria-hidden="true" />
                </Link>
              );
            })}
            {!families.length && (
              <p className="archive-empty" role="status">
                {loading ? 'Reading the movement catalogue…' : 'Connect the local engine to see the recorded adavu families.'}
              </p>
            )}
            <Link className="ink-link" to="/library">Explore all movements <ArrowUpRight size={17} aria-hidden="true" /></Link>
          </div>
        </div>
      </section>

      <section className="closing-poster" aria-labelledby="closing-poster-title">
        <p className="print-meta">[ 03 ] / The studio</p>
        <div className="closing-poster__body">
          <h2 id="closing-poster-title">Bring a song.<br />See it move.</h2>
          <div className="closing-poster__action">
            <p>Start with your music or try the bundled demo. Then watch the recorded steps line up with the beat.</p>
            <PrintAction to="/studio">Open the studio</PrintAction>
          </div>
        </div>
      </section>
    </div>
  );
}
