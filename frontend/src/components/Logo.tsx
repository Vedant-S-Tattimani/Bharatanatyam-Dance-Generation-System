import { Link } from 'react-router-dom';

interface LogoProps {
  compact?: boolean;
  className?: string;
}

export function Logo({ compact = false, className = '' }: LogoProps) {
  return (
    <Link to="/" className={`brand ${className}`.trim()} aria-label="NATYA AI — home">
      <svg className="brand__mark" viewBox="0 0 32 32" fill="none" aria-hidden="true">
        <path
          d="M6.5 25.5V15.4a9.5 9.5 0 0 1 19 0v10.1"
          stroke="currentColor"
          strokeWidth="1.15"
          strokeLinecap="round"
        />
        <path
          d="M11.6 25.5V16.9a4.4 4.4 0 0 1 8.8 0v8.6"
          stroke="var(--bronze)"
          strokeWidth="1.05"
          strokeLinecap="round"
        />
        <circle cx="16" cy="6.7" r="1.35" fill="var(--bronze)" />
      </svg>
      <span className="brand__word">
        NATYA{!compact && <span className="brand__ai">AI</span>}
      </span>
    </Link>
  );
}
