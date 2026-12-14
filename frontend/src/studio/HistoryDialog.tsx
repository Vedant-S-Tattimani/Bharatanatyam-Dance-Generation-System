import { useCallback, useEffect, useState } from 'react';
import { ChevronRight, Clock, FileMusic, RefreshCw } from 'lucide-react';
import { Dialog } from '@/components/Dialog';
import { Button } from '@/components/Button';
import { EmptyState, ErrorBlock, LoadingBlock } from '@/components/ui';
import { listJobs } from '@/lib/api';
import { errorMessage, formatDecimal, formatTime } from '@/lib/format';
import { TALAS, type JobSummary } from '@/lib/types';

interface HistoryDialogProps {
  open: boolean;
  onClose: () => void;
  currentJobId: string | null;
  onSelect: (jobId: string) => void;
}

export function HistoryDialog({ open, onClose, currentJobId, onSelect }: HistoryDialogProps) {
  const [jobs, setJobs] = useState<JobSummary[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);

  const load = useCallback((signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    return listJobs(12, signal)
      .then((payload) => {
        setJobs(payload);
        setLoading(false);
      })
      .catch((cause: unknown) => {
        if (cause instanceof DOMException && cause.name === 'AbortError') return;
        setError(errorMessage(cause));
        setLoading(false);
      });
  }, []);

  useEffect(() => {
    if (!open) return undefined;
    const controller = new AbortController();
    void load(controller.signal);
    return () => controller.abort();
  }, [load, open, reloadKey]);

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="Recent sessions"
      description="Plans stored in the local engine output directory, newest first."
      footer={<Button variant="secondary" onClick={onClose}>Close</Button>}
    >
      <div className="history">
        {loading && !jobs && (
          <LoadingBlock title="Reading session history" message="Listing jobs from the local output directory." />
        )}

        {error && (
          <ErrorBlock
            title="History could not be loaded"
            message={error}
            onRetry={() => setReloadKey((key) => key + 1)}
          />
        )}

        {!error && jobs && jobs.length === 0 && (
          <EmptyState
            icon={<Clock size={20} />}
            title="No sessions yet"
            message="Generated sessions are written to the engine's output folder and will appear here."
          />
        )}

        {!error && jobs && jobs.length > 0 && (
          <>
            <div className="history__bar">
              <span>{jobs.length} recent {jobs.length === 1 ? 'session' : 'sessions'}</span>
              <button
                type="button"
                className="text-button"
                onClick={() => setReloadKey((key) => key + 1)}
                disabled={loading}
              >
                <RefreshCw size={13} aria-hidden="true" className={loading ? 'spin' : undefined} />
                Refresh
              </button>
            </div>
            <ul className="history__list">
              {jobs.map((job) => {
                const tala = TALAS.find((option) => option.value === job.tala);
                const current = job.job_id === currentJobId;
                return (
                  <li key={job.job_id}>
                    <button
                      type="button"
                      className={`history-row${current ? ' is-current' : ''}`}
                      onClick={() => onSelect(job.job_id)}
                      aria-current={current ? 'true' : undefined}
                    >
                      <span className="history-row__icon" aria-hidden="true">
                        <FileMusic size={17} />
                      </span>
                      <span className="history-row__body">
                        <span className="history-row__head">
                          <span className="history-row__name">{job.source_file}</span>
                          {current && <span className="mini-tag">Open</span>}
                        </span>
                        <span className="history-row__meta">
                          {tala?.label ?? job.tala} · {formatDecimal(job.song_bpm, 1)} BPM ·{' '}
                          {formatTime(job.duration_s)} · {job.phrase_count} phrases
                        </span>
                        <span className="history-row__sub">
                          {job.adavus_used.length} families ·{' '}
                          {job.source_available ? 'audio retained' : 'audio not retained'}
                        </span>
                      </span>
                      <ChevronRight size={16} aria-hidden="true" className="history-row__chevron" />
                    </button>
                  </li>
                );
              })}
            </ul>
            <p className="panel-footnote">
              Older sessions are not deleted by this interface. Audio is only replayable when the
              engine retained the uploaded source.
            </p>
          </>
        )}
      </div>
    </Dialog>
  );
}
