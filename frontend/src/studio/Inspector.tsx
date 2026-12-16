import { memo, useId, useState, type KeyboardEvent } from 'react';
import { EnginePanel } from '@/studio/EnginePanel';
import type { BeatAlignmentActions } from '@/studio/BeatAlignment';
import { PhrasesPanel } from '@/studio/PhrasesPanel';
import { RecordingPanel } from '@/studio/RecordingPanel';
import type { ChoreographyJob, PhraseSegment } from '@/lib/types';

type Tab = 'phrases' | 'recording' | 'engine';

const TABS: Array<{ id: Tab; label: string }> = [
  { id: 'phrases', label: 'Phrases' },
  { id: 'recording', label: 'Recording' },
  { id: 'engine', label: 'Engine' },
];

interface InspectorProps {
  job: ChoreographyJob;
  segments: PhraseSegment[];
  currentIndex: number;
  onSeek: (time: number) => void;
  initialTab?: Tab;
  beatAlignment?: BeatAlignmentActions;
}

export const Inspector = memo(function Inspector({ job, segments, currentIndex, onSeek, initialTab = 'phrases', beatAlignment }: InspectorProps) {
  const [tab, setTab] = useState<Tab>(initialTab);
  const baseId = useId();

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const current = TABS.findIndex((item) => item.id === tab);
    let next = current;
    if (event.key === 'ArrowLeft') next = (current - 1 + TABS.length) % TABS.length;
    if (event.key === 'ArrowRight') next = (current + 1) % TABS.length;
    if (event.key === 'Home') next = 0;
    if (event.key === 'End') next = TABS.length - 1;
    const target = TABS[next];
    if (!target) return;
    setTab(target.id);
    const buttons = event.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]');
    buttons[next]?.focus();
  };

  return (
    <div className="inspector">
      <div className="inspector__tabs" role="tablist" aria-label="Session detail" onKeyDown={onKeyDown}>
        {TABS.map((item) => (
          <button
            key={item.id}
            id={`${baseId}-tab-${item.id}`}
            type="button"
            role="tab"
            aria-selected={tab === item.id}
            aria-controls={`${baseId}-panel-${item.id}`}
            tabIndex={tab === item.id ? 0 : -1}
            className={`inspector__tab${tab === item.id ? ' is-active' : ''}`}
            onClick={() => setTab(item.id)}
          >
            {item.label}
            {item.id === 'phrases' && <span className="inspector__count">{segments.length}</span>}
          </button>
        ))}
      </div>

      <div
        id={`${baseId}-panel-${tab}`}
        role="tabpanel"
        aria-labelledby={`${baseId}-tab-${tab}`}
        className="inspector__panel"
      >
        {tab === 'phrases' && (
          <PhrasesPanel segments={segments} currentIndex={currentIndex} onSeek={onSeek} />
        )}
        {tab === 'recording' && <RecordingPanel job={job} beatAlignment={beatAlignment} />}
        {tab === 'engine' && <EnginePanel job={job} segments={segments} onSeek={onSeek} />}
      </div>
    </div>
  );
});
