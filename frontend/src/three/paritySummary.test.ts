import { describe, expect, it } from 'vitest';
import {
  strictMaxFiniteOrNull,
  strictMinFiniteOrNull,
  strictSumFiniteOrNull,
  summarizeClipParitySamples,
} from './paritySummary';

describe('paritySummary telemetry serialization', () => {
  it('preserves genuine zero and small sub-millimeter measurements without loss', () => {
    const summary = summarizeClipParitySamples([
      {
        frame: 0,
        bonesChecked: 75,
        maxBoneErrMm: 0,
        maxProbeVertErrMm: 0.0081,
        maxMorphErr: 0,
        minVertexY: 0,
        nanCount: 0,
      },
      {
        frame: 74,
        bonesChecked: 75,
        maxBoneErrMm: 0.0297,
        maxProbeVertErrMm: 0.0283,
        maxMorphErr: 0.00001,
        minVertexY: 0.0015,
        nanCount: 0,
      },
    ]);

    expect(summary).toEqual({
      maxBoneErrMm: 0.0297,
      maxVertErrMm: 0.0283,
      maxPsdErr: 0.00001,
      minBoneCheckedCount: 75,
      minVertexYM: 0,
      nanCountTotal: 0,
      samplesCount: 2,
    });
  });

  it('keeps missing, undefined, null, or NaN fields explicitly null rather than coercing to zero', () => {
    expect(strictMaxFiniteOrNull([])).toBeNull();
    expect(strictMinFiniteOrNull([])).toBeNull();
    expect(strictSumFiniteOrNull([])).toBeNull();
    expect(strictMaxFiniteOrNull([0.01, undefined])).toBeNull();
    expect(strictMaxFiniteOrNull([0.01, Number.NaN])).toBeNull();

    const incomplete = summarizeClipParitySamples([
      { frame: 0, maxProbeVertErrMm: 0.012 },
    ]);
    expect(incomplete.maxVertErrMm).toBe(0.012);
    expect(incomplete.maxBoneErrMm).toBeNull();
    expect(incomplete.maxPsdErr).toBeNull();
    expect(incomplete.nanCountTotal).toBeNull();
    expect(incomplete.samplesCount).toBe(1);
  });
});

