import { useState } from 'react';
import { Button } from '@/components/Button';
import type { ChoreographyJob } from '@/lib/types';
import { MAX_GRID_NUDGE_MS, offsetForPlayhead } from './beatAlignmentMath';

export interface BeatAlignmentActions {
  readPlayhead: () => number;
  apply: (deltaMs: number) => void;
  disabled: boolean;
}

const signedMs = (value: number) => `${value > 0 ? '+' : ''}${value} ms`;

export function BeatAlignment({ job, actions }: { job: ChoreographyJob; actions: BeatAlignmentActions }) {
  const [nudge, setNudge] = useState(0);
  const [hint, setHint] = useState('');
  if (!job.generation_recipe || job.source_available !== true) {
    return (
      <section className="panel-block">
        <h3 className="panel-block__title">Beat alignment</h3>
        <p className="panel-note">Generate a new session with retained audio to adjust its beat grid here.</p>
      </section>
    );
  }
  const step = (change: number) => {
    setHint('');
    setNudge((current) => Math.max(-MAX_GRID_NUDGE_MS, Math.min(MAX_GRID_NUDGE_MS, current + change)));
  };
  const fromPlayhead = () => {
    const result = offsetForPlayhead(actions.readPlayhead(), job.audio_analysis.beats);
    if (result === null) {
      setHint('Move the playhead closer to the estimated beat you want to shift.');
    } else {
      setHint(result === 0 ? 'The nearest estimated beat is already at the playhead.' : '');
      setNudge(result);
    }
  };
  return (
    <section className="panel-block">
      <h3 className="panel-block__title">Beat alignment</h3>
      <p className="panel-note">
        If the dancer is early or late, pause or scrub to a beat you hear, then use the playhead.
        This moves the estimated grid, not the audio.
      </p>
      <div className="beat-alignment__buttons">
        <Button variant="secondary" size="sm" disabled={actions.disabled || nudge <= -250} onClick={() => step(-50)}>−50 ms</Button>
        <Button variant="secondary" size="sm" disabled={actions.disabled || nudge >= 250} onClick={() => step(50)}>+50 ms</Button>
        <Button variant="ghost" size="sm" disabled={actions.disabled} onClick={fromPlayhead}>Use playhead</Button>
      </div>
      <p className="panel-note" role="status">
        {hint || `Proposed adjustment: ${signedMs(nudge)}. Total offset: ${signedMs((job.audio_analysis.offset_ms || 0) + nudge)}.`}
      </p>
      <Button size="sm" disabled={actions.disabled || nudge === 0} onClick={() => actions.apply(nudge)}>
        Regenerate with offset
      </Button>
      <p className="panel-note panel-note--small">Studio saves an adjusted copy. The original remains in History.</p>
      {job.grid_realignment && <p className="panel-note">Last applied adjustment: {signedMs(job.grid_realignment.delta_ms)}.</p>}
    </section>
  );
}
