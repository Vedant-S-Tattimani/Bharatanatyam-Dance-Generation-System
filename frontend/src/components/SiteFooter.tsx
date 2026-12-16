import { Link } from 'react-router-dom';
import { Logo } from '@/components/Logo';
import { StatusDot } from '@/components/ui';
import { useEngine } from '@/hooks/useEngine';

export function SiteFooter() {
  const year = new Date().getFullYear();
  const engine = useEngine();

  return (
    <footer className="site-footer">
      <div className="shell">
        <div className="site-footer__top">
          <div className="site-footer__brand">
            <Logo />
            <p className="site-footer__tagline">
              A research studio for music-driven Bharatanatyam. Recorded movement, rhythm analysis,
              and a stage you can inspect.
            </p>
            <p className="site-footer__status">
              <StatusDot tone={engine.loading ? 'pending' : engine.online ? 'online' : 'offline'} />
              {engine.loading ? 'Checking the engine' : engine.online ? 'Engine online' : 'Engine offline'}
            </p>
          </div>

          <nav className="site-footer__col" aria-label="Explore">
            <p className="site-footer__heading">[ 01 ] / Explore</p>
            <Link to="/studio">AI Dance Studio</Link>
            <Link to="/library">Movement Library</Link>
            <Link to="/about">About the technology</Link>
            <Link to="/about#credits">Photography credits</Link>
          </nav>

          <nav className="site-footer__col" aria-label="Engine">
            <p className="site-footer__heading">[ 02 ] / Engine</p>
            <a href="/docs" target="_blank" rel="noreferrer">API reference</a>
            <a href="/api/health" target="_blank" rel="noreferrer">Health</a>
            <a href="/api/catalogue" target="_blank" rel="noreferrer">Catalogue summary</a>
            <a href="/api/model-info" target="_blank" rel="noreferrer">Model metadata</a>
          </nav>

          <div className="site-footer__col">
            <p className="site-footer__heading">[ 03 ] / Licences</p>
            <a href="/fonts/ANTON_LICENSE.txt" target="_blank" rel="noreferrer">Anton (OFL)</a>
            <a href="/fonts/NEWSREADER_LICENSE.txt" target="_blank" rel="noreferrer">
              Newsreader (OFL)
            </a>
            <a href="/fonts/MANROPE_LICENSE.txt" target="_blank" rel="noreferrer">
              Manrope (OFL)
            </a>
            <p className="site-footer__fine">Photographs remain the property of their makers.</p>
          </div>
        </div>

        <div className="site-footer__bottom">
          <p>© {year} Nritya · Research preview</p>
          <p>Bharatanatyam choreography studio.</p>
        </div>
      </div>
    </footer>
  );
}
