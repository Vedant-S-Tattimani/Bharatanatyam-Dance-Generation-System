import { useEffect, useId, useState } from 'react';
import { Check, Dices, Info } from 'lucide-react';
import { Dialog } from '@/components/Dialog';
import { Button } from '@/components/Button';
import { Toggle } from '@/components/ui';
import { TALAS, DEFAULT_SETTINGS, type DurationMode, type StudioSettings } from '@/lib/types';
import { prettyAdavu, titleCase } from '@/lib/format';

interface SettingsDialogProps {
  open: boolean;
  onClose: () => void;
  settings: StudioSettings;
  families: string[];
  familiesPending: boolean;
  onApply: (settings: StudioSettings) => void;
}

const DURATIONS: Array<{ value: DurationMode; label: string; note: string }> = [
  { value: 'full', label: 'Full', note: 'Send the whole recording' },
  { value: '15', label: '0:15', note: 'Trim in browser' },
  { value: '30', label: '0:30', note: 'Trim in browser' },
  { value: '60', label: '1:00', note: 'Trim in browser' },
];

export function SettingsDialog({
  open,
  onClose,
  settings,
  families,
  familiesPending,
  onApply,
}: SettingsDialogProps) {
  const [draft, setDraft] = useState<StudioSettings>(settings);
  const groupId = useId();

  useEffect(() => {
    if (open) setDraft(settings);
  }, [open, settings]);

  const update = <K extends keyof StudioSettings>(key: K, value: StudioSettings[K]) => {
    setDraft((current) => ({ ...current, [key]: value }));
  };

  const toggleFamily = (family: string) => {
    setDraft((current) => {
      const selected = current.allowedAdavus.includes(family)
        ? current.allowedAdavus.filter((name) => name !== family)
        : [...current.allowedAdavus, family];
      return { ...current, allowedAdavus: selected };
    });
  };

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="Studio settings"
      description="These settings are sent with the next generation. A session keeps the values it was built with."
      size="lg"
      className="settings-dialog"
      footer={
        <>
          <Button variant="ghost" onClick={() => setDraft(DEFAULT_SETTINGS)}>
            Reset to defaults
          </Button>
          <div className="dialog__footer-group">
            <Button variant="secondary" onClick={onClose}>Cancel</Button>
            <Button
              onClick={() => {
                onApply(draft);
                onClose();
              }}
              icon={<Check size={15} />}
            >
              Apply settings
            </Button>
          </div>
        </>
      }
    >
      <div className="settings-form">
        <fieldset className="settings-section">
          <legend className="settings-section__title">Tala cycle</legend>
          <p className="settings-section__hint">
            The engine assumes a cycle but still estimates the beat grid from your recording. If
            you are unsure, leave Adi selected.
          </p>
          <div className="option-grid" aria-label="Tala cycle">
            {TALAS.map((option) => {
              const selected = draft.tala === option.value;
              return (
                <label
                  key={option.value}
                  className={`option-card${selected ? ' is-selected' : ''}`}
                >
                  <input
                    type="radio"
                    name={`${groupId}-tala`}
                    value={option.value}
                    checked={selected}
                    onChange={() => update('tala', option.value)}
                    className="visually-hidden"
                  />
                  <span className="option-card__title">{option.label}</span>
                  <span className="option-card__meta">{option.beats} beats</span>
                  <span className="option-card__detail">{option.angams}</span>
                </label>
              );
            })}
          </div>
        </fieldset>

        <fieldset className="settings-section">
          <legend className="settings-section__title">Beat grid</legend>
          <div className="range-field">
            <div className="range-field__head">
              <label htmlFor={`${groupId}-tempo`}>Tempo multiplier</label>
              <output htmlFor={`${groupId}-tempo`}>×{draft.tempoScale.toFixed(2)}</output>
            </div>
            <input
              id={`${groupId}-tempo`}
              type="range"
              min={0.5}
              max={2}
              step={0.01}
              value={draft.tempoScale}
              onChange={(event) => update('tempoScale', Number(event.target.value))}
            />
            <p className="range-field__note">
              Alters the beat grid used to place phrases. The audio is not time-stretched by the
              browser or the engine. 2× inserts midpoints; 0.5× keeps every second beat.
            </p>
          </div>
          <div className="range-field">
            <div className="range-field__head">
              <label htmlFor={`${groupId}-offset`}>Grid offset</label>
              <output htmlFor={`${groupId}-offset`}>
                {draft.offsetMs > 0 ? '+' : ''}{draft.offsetMs} ms
              </output>
            </div>
            <input
              id={`${groupId}-offset`}
              type="range"
              min={-1000}
              max={1000}
              step={10}
              value={draft.offsetMs}
              onChange={(event) => update('offsetMs', Number(event.target.value))}
            />
            <p className="range-field__note">
              Shifts every estimated beat after tempo scaling. Useful when the first sam is heard
              late; it does not move the audio itself.
            </p>
          </div>
        </fieldset>

        <fieldset className="settings-section">
          <legend className="settings-section__title">Movement library</legend>
          <p className="settings-section__hint">
            Limit the planner to specific adavu families. No selection means the whole confirmed
            catalogue is available.
          </p>
          {familiesPending ? (
            <p className="settings-section__pending">Reading families from the engine…</p>
          ) : families.length === 0 ? (
            <p className="settings-section__pending">
              Families are unavailable while the engine is offline. The planner will use its
              catalogue defaults.
            </p>
          ) : (
            <div className="chip-grid" role="group" aria-label="Allowed adavu families">
              {families.map((family) => {
                const selected = draft.allowedAdavus.includes(family);
                return (
                  <label key={family} className={`chip${selected ? ' is-selected' : ''}`}>
                    <input
                      type="checkbox"
                      className="visually-hidden"
                      checked={selected}
                      onChange={() => toggleFamily(family)}
                    />
                    <Check size={12} aria-hidden="true" className="chip__check" />
                    <span>{prettyAdavu(family)}</span>
                  </label>
                );
              })}
            </div>
          )}
          {draft.allowedAdavus.length > 0 && (
            <button
              type="button"
              className="text-button"
              onClick={() => update('allowedAdavus', [])}
            >
              Clear selection ({draft.allowedAdavus.length})
            </button>
          )}
          <div className="toggle-list">
            <Toggle
              checked={draft.includeUnconfirmed}
              onChange={(value) => update('includeUnconfirmed', value)}
              label="Include unconfirmed phrases"
              description="ThaThaiThamAdavu is unconfirmed because its source clips carry an ambiguous name. It is excluded by default."
            />
          </div>
        </fieldset>

        <fieldset className="settings-section">
          <legend className="settings-section__title">Excerpt &amp; timeline</legend>
          <p className="settings-section__hint">
            The engine has no duration parameter, so an excerpt is trimmed losslessly in this
            browser before upload.
          </p>
          <div className="option-grid option-grid--four" aria-label="Recording excerpt">
            {DURATIONS.map((option) => {
              const selected = draft.durationMode === option.value;
              return (
                <label
                  key={option.value}
                  className={`option-card option-card--small${selected ? ' is-selected' : ''}`}
                >
                  <input
                    type="radio"
                    name={`${groupId}-duration`}
                    value={option.value}
                    checked={selected}
                    onChange={() => update('durationMode', option.value)}
                    className="visually-hidden"
                  />
                  <span className="option-card__title">{option.label}</span>
                  <span className="option-card__detail">{option.note}</span>
                </label>
              );
            })}
          </div>

          <div className="settings-row">
            <div>
              <p className="settings-row__label">Timeline rate</p>
              <p className="settings-row__note">Constant-FPS grid used for recorded frames.</p>
            </div>
            <div className="segmented" role="group" aria-label="Timeline frame rate">
              {[24, 30, 60].map((fps) => (
                <button
                  key={fps}
                  type="button"
                  aria-pressed={draft.fps === fps}
                  onClick={() => update('fps', fps as StudioSettings['fps'])}
                >
                  {fps} fps
                </button>
              ))}
            </div>
          </div>

          <Toggle
            checked={draft.useDemucs}
            onChange={(value) => update('useDemucs', value)}
            label="Separate percussion with Demucs"
            description="Improves the beat estimate on dense recordings. It is slower and requires the local model; harmonic-percussive separation is the fallback."
          />
        </fieldset>

        <fieldset className="settings-section">
          <legend className="settings-section__title">Reproducibility</legend>
          <div className="settings-row">
            <div>
              <p className="settings-row__label">Planner seed</p>
              <p className="settings-row__note">Same seed, catalogue, and recording → same selection.</p>
            </div>
            <div className="seed-field">
              <label className="visually-hidden" htmlFor={`${groupId}-seed`}>Planner seed</label>
              <input
                id={`${groupId}-seed`}
                type="number"
                min={0}
                max={4294967295}
                value={draft.seed}
                onChange={(event) => {
                  const value = Number(event.target.value);
                  if (Number.isFinite(value) && value >= 0) update('seed', Math.floor(value));
                }}
              />
              <button
                type="button"
                className="seed-field__random"
                onClick={() => update('seed', Math.floor(Math.random() * 4294967295))}
                aria-label="Randomise planner seed"
                title="Randomise seed"
              >
                <Dices size={16} aria-hidden="true" />
              </button>
            </div>
          </div>
        </fieldset>

        <p className="settings-form__note">
          <Info size={14} aria-hidden="true" />
          Current session: {titleCase(settings.tala)} · {settings.fps} fps ·{' '}
          {settings.durationMode === 'full' ? 'full recording' : `${settings.durationMode}s excerpt`}.
          Applying new values does not rebuild the open job.
        </p>
      </div>
    </Dialog>
  );
}
