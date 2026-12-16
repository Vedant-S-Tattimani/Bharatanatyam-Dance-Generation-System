import { describe, expect, it } from 'vitest';
import {
  DEFAULT_FOOT_CONTACT_CONFIG,
  FootContactSolver,
  POSE_SMOOTH_TAU_S,
  smoothLinearStep,
  smoothingAlpha,
  contactFootLift,
  crossedLanding,
  readFootLift,
  resolvePoseStep,
} from './contact';

const DT = 1 / 30;
const REACH = 0.765;
const UR = {
  localX: 0.1,
  localZ: 0,
  rootX: 0,
  heightTorso: 0.03,
  hipX: 0,
  hipY: 0.78,
  hipZ: 0,
  ankleY: 0.07,
  reachM: REACH,
  dtS: DT,
};

function pin(solver: FootContactSolver, frame = UR) {
  // The first low + slow frame satisfies the one-frame entry dwell; the second
  // call confirms the pin holds.
  const first = solver.update(frame);
  if (first.locked) return first;
  return solver.update(frame);
}

describe('smoothingAlpha', () => {
  it('produces the same response over one second at 30, 60 and 120 FPS', () => {
    const responses = [30, 60, 120].map((fps) => {
      const dt = 1 / fps;
      const alpha = smoothingAlpha(dt, POSE_SMOOTH_TAU_S);
      let value = 0;
      for (let i = 0; i < fps; i += 1) value += (1 - value) * alpha;
      return value;
    });
    const expected = 1 - Math.exp(-1 / POSE_SMOOTH_TAU_S);
    for (const value of responses) {
      expect(value).toBeCloseTo(expected, 5);
    }
  });

  it('is a no-op for non-positive or invalid inputs', () => {
    expect(smoothingAlpha(0, 0.02)).toBe(0);
    expect(smoothingAlpha(-1, 0.02)).toBe(0);
    expect(smoothingAlpha(0.016, 0)).toBe(0);
    expect(smoothingAlpha(Number.NaN, 0.02)).toBe(0);
  });
});

describe('smoothLinearStep', () => {
  // The rig receives targets that are linear interpolations of 30 fps source
  // frames. Sampling the same polyline at 60/120 Hz and integrating exactly must
  // give the same value at the same animation time.
  const ramp = (t: number) => (t < 0.5 ? 0.6 * t : 0.3 - 0.4 * (t - 0.5));

  function runAt(fps: number, seconds: number): Map<number, number> {
    const dt = 1 / fps;
    let current = ramp(0);
    let previous = ramp(0);
    const out = new Map<number, number>();
    for (let k = 1; k <= fps * seconds; k += 1) {
      const t = k * dt;
      const target = ramp(t);
      current = smoothLinearStep(current, previous, target, dt, POSE_SMOOTH_TAU_S);
      previous = target;
      const grid = Math.round(t * 30) / 30;
      if (Math.abs(t - grid) < 1e-9) out.set(grid, current);
    }
    return out;
  }

  it('gives identical values at 30, 60 and 120 FPS on a linear target', () => {
    const at30 = runAt(30, 1);
    for (const fps of [60, 120]) {
      const other = runAt(fps, 1);
      for (const [t, value] of at30) {
        expect(other.get(t)).toBeCloseTo(value, 9);
      }
    }
  });

  it('matches the exponential response for a constant target', () => {
    let value = 0;
    const dt = 1 / 60;
    for (let i = 0; i < 60; i += 1) {
      value = smoothLinearStep(value, 1, 1, dt, 0.2);
    }
    expect(value).toBeCloseTo(1 - Math.exp(-1 / 0.2), 9);
  });

  it('does not let a one-step target spike whip the state backwards', () => {
    const dt = 1 / 120;
    const afterSpike = smoothLinearStep(0, 0, 0.1, dt, POSE_SMOOTH_TAU_S);
    expect(afterSpike).toBeGreaterThan(0);
    expect(afterSpike).toBeLessThan(0.1);
    // A spurious spike that immediately reverts must not push the state below 0.
    const back = smoothLinearStep(afterSpike, 0.1, 0, dt, POSE_SMOOTH_TAU_S);
    expect(back).toBeGreaterThan(-0.02);
  });

  it('returns the target for invalid timing or a seek', () => {
    expect(smoothLinearStep(0.3, 0.2, 0.5, 0, POSE_SMOOTH_TAU_S)).toBe(0.5);
    expect(smoothLinearStep(0.3, 0.2, 0.5, 1 / 60, 0)).toBe(0.5);
    expect(smoothLinearStep(Number.NaN, 0.2, 0.5, 1 / 60, POSE_SMOOTH_TAU_S)).toBe(0.5);
  });
});

describe('FootContactSolver', () => {
  it('does not pin a foot that is moving in the world', () => {
    const solver = new FootContactSolver();
    // 5 cm per 30 fps frame = 1.5 m/s, well above the 0.3 m/s entry speed.
    // The first sample has no speed estimate, so start from two slow frames and
    // then accelerate: the first frame must not blind-lock.
    solver.update({ ...UR, localX: 0.1 });
    let out = solver.update({ ...UR, localX: 0.12 });
    expect(out.locked).toBe(false);
    for (let i = 2; i < 5; i += 1) {
      out = solver.update({ ...UR, localX: 0.1 + i * 0.05 });
      expect(out.locked).toBe(false);
    }
    expect(solver.snapshot().lockCount).toBe(0);
  });

  it('does not pin a lifted foot even when it is slow', () => {
    const solver = new FootContactSolver();
    const lifted = { ...UR, heightTorso: 0.2 };
    solver.update(lifted);
    const out = solver.update(lifted);
    expect(out.locked).toBe(false);
  });

  it('pins after the dwell and holds through root travel', () => {
    const solver = new FootContactSolver();
    const lock = pin(solver);
    expect(lock.locked).toBe(true);
    expect(lock.event).toBe('lock');
    const pinnedX = lock.x;

    // Body translates 4 cm; the pose foot stays still in character space and the
    // leg absorbs it (inside the 4.5 cm stretch budget).
    for (let i = 1; i <= 4; i += 1) {
      const out = solver.update({ ...UR, rootX: i * 0.01 });
      expect(out.locked).toBe(true);
      expect(out.x).toBeCloseTo(pinnedX, 10);
    }
    expect(solver.snapshot().lockCount).toBe(1);

    // Beyond the stretch budget the pin must be surrendered, not stretched.
    const released = solver.update({ ...UR, rootX: 0.09 });
    expect(released.locked).toBe(false);
    expect(released.event).toBe('stretch-release');
  });

  it('pins where the contact began, not where the dwell ended', () => {
    const solver = new FootContactSolver({ enterDwellS: 0.05 });
    // Warm-up frame establishes a speed estimate without entering (the first
    // sample after a reset has no previous position).
    solver.update({ ...UR, localX: 0.092 });
    solver.update({ ...UR, localX: 0.1 }); // run starts here, 0.24 m/s
    const out = solver.update({ ...UR, localX: 0.105 }); // dwell ends here
    expect(out.locked).toBe(true);
    // The pin must be the run-start position so 60/120 fps pin the same world
    // spot even though the dwell ends on a different display frame.
    expect(out.x).toBeCloseTo(0.1, 10);
  });

  it('holds a foot inside the hysteresis band after locking', () => {
    const solver = new FootContactSolver();
    pin(solver);
    // Ramp to 0.07 (above entry, below release) slowly enough not to count as a
    // lift, then hold. 0.07 must stay pinned inside the hysteresis band.
    for (const h of [0.04, 0.05, 0.06, 0.07]) solver.update({ ...UR, heightTorso: h });
    for (let i = 0; i < 5; i += 1) {
      expect(solver.update({ ...UR, heightTorso: 0.07 }).locked).toBe(true);
    }
  });

  it('releases when the recorded foot deviates past the stretch budget', () => {
    const solver = new FootContactSolver();
    pin(solver);
    const out = solver.update({ ...UR, localX: UR.localX + 0.09 });
    expect(out.locked).toBe(false);
    expect(out.event).toBe('stretch-release');
    expect(solver.snapshot().stretchReleaseCount).toBe(1);
  });

  it('eases from the pin to the recorded foot instead of teleporting', () => {
    const solver = new FootContactSolver();
    const lock = pin(solver);
    const target = UR.localX + 0.09;
    solver.update({ ...UR, localX: target }); // stretch release, returns the pin

    const first = solver.update({ ...UR, localX: target });
    const gap = target - lock.x;
    expect(first.locked).toBe(false);
    // First blended step must move far less than the full gap.
    expect(first.x - lock.x).toBeGreaterThan(0);
    expect(first.x - lock.x).toBeLessThan(Math.abs(gap) * 0.5);

    let last = first.x;
    for (let i = 0; i < 12; i += 1) {
      last = solver.update({ ...UR, localX: target }).x;
    }
    expect(last).toBeCloseTo(target, 6);
  });

  it('releases a pinned foot that starts swinging fast', () => {
    const solver = new FootContactSolver();
    pin(solver);
    const out = solver.update({ ...UR, localX: UR.localX + 0.04, heightTorso: 0.03 });
    // 4 cm in one 30 fps frame is 1.2 m/s, above exitSpeedMps.
    expect(out.event === 'release' || out.event === 'stretch-release').toBe(true);
    expect(out.locked).toBe(false);
  });

  it('surrenders a pin the leg cannot reach', () => {
    const solver = new FootContactSolver();
    pin(solver);
    const out = solver.update({
      ...UR,
      hipX: 1.2, // 1.2 m horizontal from the pinned ankle, beyond thigh+shin
      hipY: 0.78,
    });
    expect(out.locked).toBe(false);
    expect(out.event).toBe('forced-release');
    expect(solver.snapshot().forcedReleaseCount).toBe(1);
  });

  it('resets instantly on a seek', () => {
    const solver = new FootContactSolver();
    pin(solver);
    expect(solver.snapshot().locked).toBe(true);
    const out = solver.update({ ...UR, localX: 0.4, rootX: 0.25, snap: true });
    expect(out.locked).toBe(false);
    expect(out.x).toBeCloseTo(0.65, 10);
    expect(out.z).toBe(0);
    expect(solver.snapshot().locked).toBe(false);
    expect(solver.snapshot().blendS).toBe(0);
  });

  it('never reports a positive lock duration without the dwell', () => {
    const solver = new FootContactSolver({ enterDwellS: 0.2 });
    let locked = false;
    for (let i = 0; i < 4; i += 1) {
      locked = solver.update(UR).locked || locked;
    }
    expect(locked).toBe(false);
    expect(DEFAULT_FOOT_CONTACT_CONFIG.enterDwellS).toBeLessThan(0.2);
  });
});

describe('recorded contact and playback discontinuities', () => {
  it('distinguishes observed zero from missing, invalid, and serialized null height', () => {
    expect(readFootLift(0)).toBe(0);
    for (const height of [null, undefined, '', Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(readFootLift(height)).toBeNull();
      expect(contactFootLift(height, 0.18, 0.07, 0)).toBe(0.2);
      expect(contactFootLift(height, 0.07, 0.18, 0)).toBe(0.02);
      expect(contactFootLift(height, 0.18, 0.18, 0.19)).toBe(0.2);
    }
  });

  it('does not mark an impact until two real heights cross the thresholds', () => {
    expect(crossedLanding(0.16, 0.01)).toBe(true);
    expect(crossedLanding(0.16, null)).toBe(false);
    expect(crossedLanding(null, 0.01)).toBe(false);
    expect(crossedLanding(0.08, 0.01)).toBe(false);
  });

  it('snaps on small backward or intentional forward seeks without moving when time is held', () => {
    expect(resolvePoseStep(1.7, 1.68)).toEqual({ snap: true, held: false, dtS: 0 });
    expect(resolvePoseStep(1.7, 1.75, true)).toEqual({ snap: true, held: false, dtS: 0 });
    expect(resolvePoseStep(1.7, 1.7)).toEqual({ snap: false, held: true, dtS: 0 });
    expect(resolvePoseStep(1.7, 1.75).dtS).toBeCloseTo(0.05, 10);
  });

  it('does not count a normal toe-off as an over-stretched contact', () => {
    const solver = new FootContactSolver();
    pin(solver);
    const result = solver.update({ ...UR, localX: UR.localX + 0.04 });
    expect(result.event).toBe('release');
    expect(solver.snapshot().releaseCount).toBe(1);
    expect(solver.snapshot().stretchReleaseCount).toBe(0);
    expect(solver.snapshot().forcedReleaseCount).toBe(0);
  });
});
