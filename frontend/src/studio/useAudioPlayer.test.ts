import { describe, expect, it } from 'vitest';
import { computeMasterClockStep, computePllPhaseCorrection } from './useAudioPlayer';

describe('useAudioPlayer deterministic clock math', () => {
  it('discards startup latency while the audio clock is still at zero', () => {
    const input = { baseMediaS: 0, basePerfMs: 100, nowMs: 360, playbackRate: 1, totalDurationS: 8, loop: false };
    const held = computeMasterClockStep({ ...input, waitingForAudioStart: true });
    expect(held.nextTimeS).toBe(0);
    expect(computeMasterClockStep({ ...input, basePerfMs: held.basePerfMs, nowMs: 376 }).nextTimeS).toBeCloseTo(0.016);
  });

  it('advances smoothly at 1x, 0.5x, and 1.5x playback rates without drift', () => {
    const step1 = computeMasterClockStep({
      baseMediaS: 1.0,
      basePerfMs: 1000,
      nowMs: 1500,
      playbackRate: 1.0,
      totalDurationS: 4.9667,
      loop: true,
    });
    expect(step1.nextTimeS).toBeCloseTo(1.5, 6);
    expect(step1.wrapped).toBe(false);
    expect(step1.completed).toBe(false);

    const stepHalf = computeMasterClockStep({
      baseMediaS: 1.0,
      basePerfMs: 1000,
      nowMs: 1500,
      playbackRate: 0.5,
      totalDurationS: 4.9667,
      loop: true,
    });
    expect(stepHalf.nextTimeS).toBeCloseTo(1.25, 6);

    const stepFast = computeMasterClockStep({
      baseMediaS: 1.0,
      basePerfMs: 1000,
      nowMs: 1500,
      playbackRate: 1.5,
      totalDurationS: 4.9667,
      loop: true,
    });
    expect(stepFast.nextTimeS).toBeCloseTo(1.75, 6);
  });

  it('wraps synchronously at clip duration_s when looping is enabled', () => {
    const wrapped = computeMasterClockStep({
      baseMediaS: 4.9,
      basePerfMs: 1000,
      nowMs: 1100,
      playbackRate: 1.0,
      totalDurationS: 4.9667,
      loop: true,
    });
    expect(wrapped.wrapped).toBe(true);
    expect(wrapped.completed).toBe(false);
    expect(wrapped.nextTimeS).toBeCloseTo(5.0 % 4.9667, 5);
    expect(wrapped.baseMediaS).toBeCloseTo(wrapped.nextTimeS, 6);
    expect(wrapped.basePerfMs).toBe(1100);
  });

  it('clamps at clip duration_s and marks completed when loop is disabled', () => {
    const done = computeMasterClockStep({
      baseMediaS: 4.9,
      basePerfMs: 1000,
      nowMs: 1200,
      playbackRate: 1.0,
      totalDurationS: 4.9667,
      loop: false,
    });
    expect(done.wrapped).toBe(false);
    expect(done.completed).toBe(true);
    expect(done.nextTimeS).toBeCloseTo(4.9667, 6);
  });

  it('applies gentle PLL adjustment for small drift and skips boundary edges', () => {
    const pll = computePllPhaseCorrection({
      mediaTimeS: 2.02,
      masterTimeS: 2.0,
      baseMediaS: 2.0,
      basePerfMs: 5000,
      nowMs: 5000,
      totalDurationS: 4.9667,
    });
    expect(pll.action).toBe('pll-adjust');
    expect(pll.driftMs).toBeCloseTo(20, 4);
    expect(pll.nextTimeS).toBeCloseTo(2.0028, 5);

    const edge = computePllPhaseCorrection({
      mediaTimeS: 0.02,
      masterTimeS: 4.94,
      baseMediaS: 4.94,
      basePerfMs: 5000,
      nowMs: 5000,
      totalDurationS: 4.9667,
    });
    expect(edge.action).toBe('edge-skip');
    expect(edge.driftMs).toBeNull();
  });

  it('hard-resyncs large drift and requests audio rewind when audio wrapped prematurely', () => {
    const resync = computePllPhaseCorrection({
      mediaTimeS: 2.8,
      masterTimeS: 2.6,
      baseMediaS: 2.6,
      basePerfMs: 5000,
      nowMs: 5200,
      totalDurationS: 4.9667,
    });
    expect(resync.action).toBe('hard-resync');
    expect(resync.nextTimeS).toBeCloseTo(2.8, 6);
    expect(resync.basePerfMs).toBe(5200);

    const rewind = computePllPhaseCorrection({
      mediaTimeS: 0.01,
      masterTimeS: 2.5,
      baseMediaS: 2.5,
      basePerfMs: 5000,
      nowMs: 5200,
      totalDurationS: 4.9667,
    });
    expect(rewind.action).toBe('rewind-audio');
  });
});

