import { useId, type ButtonHTMLAttributes, type ReactNode } from 'react';
import { CircleExclamationPoint, LoaderCircle } from 'lucide-react';
import { Button } from '@/components/Button';

export function Eyebrow({ children, className = '' }: { children: ReactNode; className?: string }) {
  return <p className={`eyebrow ${className}`.trim()}>{children}</p>;
}

export function StatusDot({ tone = 'pending' }: { tone?: 'online' | 'offline' | 'pending' | 'bronze' }) {
  return <span className={`status-dot status-dot--${tone}`} aria-hidden="true" />;
}

export function Spinner({ label = 'Loading' }: { label?: string }) {
  return (
    <span className="spinner" role="status" aria-label={label}>
      <LoaderCircle aria-hidden="true" />
    </span>
  );
}

interface IconButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  label: string;
  tone?: 'light' | 'dark';
}

export function IconButton({ label, tone = 'light', className = '', children, ...rest }: IconButtonProps) {
  return (
    <button
      type="button"
      className={`icon-btn icon-btn--${tone} ${className}`.trim()}
      aria-label={label}
      title={label}
      {...rest}
    >
      {children}
    </button>
  );
}

export function LoadingBlock({ title = 'Loading', message }: { title?: string; message?: string }) {
  return (
    <div className="state-block state-block--loading" role="status">
      <Spinner label={title} />
      <div>
        <p className="state-block__title">{title}</p>
        {message && <p className="state-block__message">{message}</p>}
      </div>
    </div>
  );
}

export function ErrorBlock({
  title = 'Something went wrong',
  message,
  onRetry,
  retryLabel = 'Try again',
}: {
  title?: string;
  message: string;
  onRetry?: () => void;
  retryLabel?: string;
}) {
  return (
    <div className="state-block state-block--error" role="alert">
      <CircleExclamationPoint aria-hidden="true" />
      <div>
        <p className="state-block__title">{title}</p>
        <p className="state-block__message">{message}</p>
        {onRetry && (
          <Button variant="secondary" size="sm" onClick={onRetry} className="state-block__action">
            {retryLabel}
          </Button>
        )}
      </div>
    </div>
  );
}

export function EmptyState({
  icon,
  title,
  message,
  action,
}: {
  icon?: ReactNode;
  title: string;
  message: string;
  action?: ReactNode;
}) {
  return (
    <div className="empty-state">
      {icon && <div className="empty-state__icon" aria-hidden="true">{icon}</div>}
      <p className="empty-state__title">{title}</p>
      <p className="empty-state__message">{message}</p>
      {action && <div className="empty-state__action">{action}</div>}
    </div>
  );
}

export function VisuallyHidden({ children }: { children: ReactNode }) {
  return <span className="visually-hidden">{children}</span>;
}

interface ToggleProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: string;
  description?: string;
  disabled?: boolean;
}

export function Toggle({ checked, onChange, label, description, disabled = false }: ToggleProps) {
  const id = useId();
  const descriptionId = useId();
  return (
    <div className={`toggle-field${disabled ? ' is-disabled' : ''}`}>
      <div className="toggle-field__copy">
        <label className="toggle-field__label" htmlFor={id}>{label}</label>
        {description && (
          <p className="toggle-field__description" id={descriptionId}>{description}</p>
        )}
      </div>
      <input
        id={id}
        type="checkbox"
        role="switch"
        className="toggle-field__input"
        checked={checked}
        disabled={disabled}
        aria-describedby={description ? descriptionId : undefined}
        onChange={(event) => onChange(event.target.checked)}
      />
      <span className="toggle-field__track" aria-hidden="true">
        <span className="toggle-field__thumb" />
      </span>
    </div>
  );
}
