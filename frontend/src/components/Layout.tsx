import { useEffect } from 'react';
import { Outlet, useLocation } from 'react-router-dom';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';

const TITLES: Record<string, string> = {
  '/': 'NATYA AI — Where Music Becomes Movement',
  '/studio': 'AI Dance Studio — NATYA AI',
  '/library': 'Movement Library — NATYA AI',
  '/about': 'Technology — NATYA AI',
};

function ScrollManager() {
  const { pathname, hash } = useLocation();

  useEffect(() => {
    document.title = TITLES[pathname] ?? 'Page not found — NATYA AI';
  }, [pathname]);

  useEffect(() => {
    if (hash) {
      const id = hash.slice(1);
      const timer = window.setTimeout(() => {
        const element = document.getElementById(id);
        if (element) element.scrollIntoView({ block: 'start' });
      }, 80);
      return () => window.clearTimeout(timer);
    }
    window.scrollTo(0, 0);
    return undefined;
  }, [pathname, hash]);

  return null;
}

export function Layout() {
  const { pathname } = useLocation();
  const isStudio = pathname.startsWith('/studio');

  return (
    <div className="site">
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <ScrollManager />
      <SiteHeader />
      <main id="main" className={isStudio ? 'site-main site-main--studio' : 'site-main'}>
        <Outlet />
      </main>
      {!isStudio && <SiteFooter />}
    </div>
  );
}
