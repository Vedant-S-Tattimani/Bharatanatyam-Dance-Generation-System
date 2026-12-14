/**
 * Strict parity telemetry aggregation helpers.
 *
 * Preserves real numeric measurements (`0` remains `0` when legitimately measured)
 * and keeps missing or non-finite values explicitly `null` rather than silently
 * coercing missing fields to `0` or losing errors to `-Infinity`.
 */

export interface ClipParitySampleInput {
  frame: number;
  bonesChecked?: number | null;
  maxBoneErrMm?: number | null;
  maxProbeVertErrMm?: number | null;
  maxMorphErr?: number | null;
  minVertexY?: number | null;
  nanCount?: number | null;
}

export interface ClipParitySummary {
  maxBoneErrMm: number | null;
  maxVertErrMm: number | null;
  maxPsdErr: number | null;
  minBoneCheckedCount: number | null;
  minVertexYM: number | null;
  nanCountTotal: number | null;
  samplesCount: number;
}

export function strictMaxFiniteOrNull(values: ReadonlyArray<number | null | undefined>): number | null {
  if (values.length === 0) return null;
  let best = -Infinity;
  for (let i = 0; i < values.length; i += 1) {
    const v = values[i];
    if (typeof v !== 'number' || !Number.isFinite(v)) {
      return null;
    }
    if (v > best) best = v;
  }
  return Number(best.toFixed(6));
}

export function strictMinFiniteOrNull(values: ReadonlyArray<number | null | undefined>): number | null {
  if (values.length === 0) return null;
  let best = Infinity;
  for (let i = 0; i < values.length; i += 1) {
    const v = values[i];
    if (typeof v !== 'number' || !Number.isFinite(v)) {
      return null;
    }
    if (v < best) best = v;
  }
  return Number(best.toFixed(6));
}

export function strictSumFiniteOrNull(values: ReadonlyArray<number | null | undefined>): number | null {
  if (values.length === 0) return null;
  let sum = 0;
  for (let i = 0; i < values.length; i += 1) {
    const v = values[i];
    if (typeof v !== 'number' || !Number.isFinite(v)) {
      return null;
    }
    sum += v;
  }
  return sum;
}

export function summarizeClipParitySamples(samples: ReadonlyArray<ClipParitySampleInput>): ClipParitySummary {
  return {
    maxBoneErrMm: strictMaxFiniteOrNull(samples.map((s) => s.maxBoneErrMm)),
    maxVertErrMm: strictMaxFiniteOrNull(samples.map((s) => s.maxProbeVertErrMm)),
    maxPsdErr: strictMaxFiniteOrNull(samples.map((s) => s.maxMorphErr)),
    minBoneCheckedCount: strictMinFiniteOrNull(samples.map((s) => s.bonesChecked)),
    minVertexYM: strictMinFiniteOrNull(samples.map((s) => s.minVertexY)),
    nanCountTotal: strictSumFiniteOrNull(samples.map((s) => s.nanCount)),
    samplesCount: samples.length,
  };
}
