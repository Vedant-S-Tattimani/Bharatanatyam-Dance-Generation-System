export type StudioPhase =
  | 'idle'
  | 'preparing'
  | 'uploading'
  | 'analyzing'
  | 'loading-job'
  | 'ready'
  | 'error';

export const BUSY_PHASES: readonly StudioPhase[] = ['preparing', 'uploading', 'analyzing', 'loading-job'];

export function isBusy(phase: StudioPhase): boolean {
  return BUSY_PHASES.includes(phase);
}
