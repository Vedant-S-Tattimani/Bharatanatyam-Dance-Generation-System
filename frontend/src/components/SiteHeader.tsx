import { useEffect, useRef, useState } from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import { ArrowRight, ArrowUpRight, Menu, X } from 'lucide-react';
import { Logo } from '@/components/Logo';

const pages = [
  { to: '/studio', label: 'Studio' },
  { to: '/library', label: 'Library' },
  { to: '/about', label: 'About' },
];

export function SiteHeader() {
  const [open, setOpen] = useState(false);
  const toggle = useRef<HTMLButtonElement>(null);
  const location = useLocation();

  useEffect(() => {
    setOpen(false);
  }, [location]);

  useEffect(() => {
    if (!open) return;
    const close = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setOpen(false);
        toggle.current?.focus();
      }
    };
    document.addEventListener('keydown', close);
    return () => document.removeEventListener('keydown', close);
  }, [open]);

  return (
    <header className="mast shell" onBlur={event => {
      if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false);
    }}>
      <Logo />
      <button type="button" ref={toggle} aria-controls="navigation" aria-expanded={open}
        aria-label={open ? 'Close navigation' : 'Open navigation'}
        className="mast-toggle" onClick={() => setOpen((previous) => !previous)}>
        {open ? <>Close <X /></> : <>Menu <Menu /></>}
      </button>
      <nav id="navigation" aria-label="Primary" className={open ? 'mast-links expanded' : 'mast-links'}>
        {pages.map(({ to, label }, i) => (
          <NavLink key={to} to={to} onClick={() => setOpen(false)}>
            <span aria-hidden="true">0{i + 1} / {i === 0 ? <ArrowUpRight /> : <ArrowRight />}</span>
            <strong>{label}</strong>
          </NavLink>
        ))}
      </nav>
    </header>
  );
}
