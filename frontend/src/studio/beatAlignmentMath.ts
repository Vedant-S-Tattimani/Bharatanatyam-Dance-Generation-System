export const MAX_GRID_NUDGE_MS = 250;

export function offsetForPlayhead(time: number, beats: readonly {time_s:number}[]): number | null {
  if (!Number.isFinite(time) || time < 0) return null;
  let nearest: number | null = null;
  for (const beat of beats) {
    if (!Number.isFinite(beat.time_s)) continue;
    const delta = time - beat.time_s;
    if (nearest === null || Math.abs(delta) < Math.abs(nearest)) nearest = delta;
  }
  if (nearest === null || Math.abs(nearest) > MAX_GRID_NUDGE_MS / 1000 + 1e-8) return null;
  const ms=Math.round(nearest * 1000);
  return ms === 0 ? 0 : ms;
}
