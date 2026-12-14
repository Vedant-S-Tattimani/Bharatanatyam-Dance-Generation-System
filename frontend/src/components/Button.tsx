import type { ButtonHTMLAttributes, ReactNode } from 'react';
import { Link } from 'react-router-dom';

type Variant = 'primary' | 'secondary' | 'ghost' | 'inverse';
type Size = 'sm' | 'md' | 'lg';

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
  size?: Size;
  to?: string;
  href?: string;
  icon?: ReactNode;
  trailingIcon?: ReactNode;
  block?: boolean;
}

export function buttonClass(
  variant: Variant = 'primary',
  size: Size = 'md',
  block = false,
): string {
  return ['btn', `btn--${variant}`, `btn--${size}`, block ? 'btn--block' : ''].filter(Boolean).join(' ');
}

export function Button({
  variant = 'primary',
  size = 'md',
  to,
  href,
  icon,
  trailingIcon,
  block = false,
  className = '',
  children,
  ...rest
}: ButtonProps) {
  const classes = `${buttonClass(variant, size, block)} ${className}`.trim();
  const content = (
    <>
      {icon && <span className="btn__icon" aria-hidden="true">{icon}</span>}
      <span>{children}</span>
      {trailingIcon && <span className="btn__icon" aria-hidden="true">{trailingIcon}</span>}
    </>
  );

  if (to) {
    return (
      <Link to={to} className={classes}>
        {content}
      </Link>
    );
  }
  if (href) {
    return (
      <a href={href} className={classes} target="_blank" rel="noreferrer">
        {content}
      </a>
    );
  }
  return (
    <button type="button" className={classes} {...rest}>
      {content}
    </button>
  );
}
