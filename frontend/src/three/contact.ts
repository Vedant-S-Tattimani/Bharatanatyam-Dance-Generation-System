/**
 * Contact-aware foot locking and time-based pose smoothing.
 *
 * Heights are the extractor's `foot_l_y` / `foot_r_y` signal in torso units:
 * 0 = the rolling floor baseline, > 0 = the foot is lifted. The entry threshold
 * (0.055 TU ≈ 2.5 cm) and release threshold (0.085 TU ≈ 3.9 cm) match the
 * extractor's own `contact_thresh_torso` and the renderer's former grounded
 * threshold, with a 3 cm band of hysteresis between them.
 *
 * Distances are metres, speeds metres/second, times seconds. The solver is
 * independent of Three.js so it can be unit-tested without a WebGL context.
 *
 * Contact entry uses **world** foot speed (pose + root travel). A travelling
 * step moves the foot through the world even when the pose keeps it still
 * relative to the hips, so world speed is the only honest "is it swinging?"
 * signal. Height alone is not enough: recorded slide steps stay low.
 *
 * Release eases from the pin to the recorded foot over `releaseBlendS` instead
 * of teleporting. That keeps every single-frame displacement small enough to be
 * indistinguishable from the start of a step, and it is why the pin can be
 * strict without producing visible pops.
 */

/** Stop carrying momentum across seeks and never advance the filters on a held time. */
export function resolvePoseStep(previousTime: number, time: number, reset = false) {
  const delta = time - previousTime;
  const snap = reset || !Number.isFinite(delta) || delta < -0.00001 || delta > 0.18;
  const held = !snap && delta <= 0.00001;
  return {
    snap,
    held,
    dtS: snap || held ? 0 : clamp(delta, 0.001, 0.1),
  };
}

/** Missing heights are not measured zero. Older frames can use relative ankle height for contact. */
export function readFootLift(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? Math.max(0, value) : null;
}

export function contactFootLift(value: unknown, ankleM: number, otherAnkleM: number, jumpTorso: number): number {
  const recorded = readFootLift(value);
  if (recorded !== null) return recorded;
  if (!Number.isFinite(ankleM) || !Number.isFinite(otherAnkleM) || jumpTorso > 0.085) return 0.2;
  return ankleM <= otherAnkleM + 0.03 ? 0.02 : 0.2;
}

/** Decorative stage marks require two observed heights and cannot invent an impact through a gap. */
export function crossedLanding(previous: number | null, current: number | null): boolean {
  return previous !== null && current !== null && previous > 0.1 && current <= 0.075;
}

export type ContactEvent = 'lock' | 'release' | 'stretch-release' | 'forced-release';

export interface FootContactConfig {
  /** Torso units. Enter contact at or below this height. Default 0.055 (2.5 cm). */
  readonly enterHeightTorso: number;
  /** Torso units. Release the pin above this height. Default 0.085 (3.9 cm). */
  readonly releaseHeightTorso: number;
  /** Metres/second. A foot already moving faster than this in the world is stepping, not planted. */
  readonly enterSpeedMps: number;
  /** Metres/second. A pinned foot moving faster than this is released (swing). */
  readonly exitSpeedMps: number;
  /** Torso units/second upward. A genuine lift releases the pin even below the height threshold. */
  readonly releaseUpSpeedTorsoPerS: number;
  /** Seconds the foot must stay low and slow before it is pinned. */
  readonly enterDwellS: number;
  /** Seconds the lift conditions must hold before the pin is released. */
  readonly releaseDwellS: number;
  /** Seconds a pinned foot must exceed `exitSpeedMps` before it is released as a swing. */
  readonly swingDwellS: number;
  /** Seconds to ignore contact after a release, preventing lock/release chatter. */
  readonly releaseCooldownS: number;
  /** Seconds to ignore contact after an over-reach release. */
  readonly forcedReleaseCooldownS: number;
  /**
   * Metres. Maximum distance the recorded foot may travel away from the pin
   * before the pin is surrendered. Bounds how much leg stretch a pin can hide;
   * 0.07 m is ~9% of leg length and well inside the analytic IK reach.
   */
  readonly maxPinDeviationM: number;
  /** Seconds to ease from the pin to the recorded foot after any release. */
  readonly releaseBlendS: number;
  /** Fraction of thigh+shin reach. Never pin or hold past this distance. */
  readonly reachGuardFraction: number;
}

export const DEFAULT_FOOT_CONTACT_CONFIG: FootContactConfig = Object.freeze({
  enterHeightTorso: 0.055,
  releaseHeightTorso: 0.085,
  enterSpeedMps: 0.3,
  exitSpeedMps: 0.8,
  releaseUpSpeedTorsoPerS: 1.0,
  // The choreography is authored at 30 fps, so thresholds that need to resolve
  // to the same real time at 30/60/120 FPS are one source frame (33.3 ms).
  // A longer dwell quantizes to 2 frames (66.7 ms) at 30 FPS but only 3 at 60,
  // which made pins land on different source frames per refresh rate.
  enterDwellS: 1 / 30,
  releaseDwellS: 2 / 30,
  swingDwellS: 0.03,
  releaseCooldownS: 0.03,
  forcedReleaseCooldownS: 0.2,
  maxPinDeviationM: 0.07,
  releaseBlendS: 0.18,
  reachGuardFraction: 0.985,
});

/**
 * Pose smoothing time constant. 20 ms is ~0.6 frames at 30 fps and ~1.2 frames
 * at 60 fps: enough to suppress landmark jitter without adding visible lag to
 * rhythmic footwork. Frame-rate independence comes from the exponential form.
 */
export const POSE_SMOOTH_TAU_S = 0.02;

/** Face/gaze smoothing time constant. Faces may lag the body slightly. */
export const FACE_SMOOTH_TAU_S = 0.06;

/**
 * Frame-rate-independent first-order smoothing factor.
 * `alpha` is the fraction of the way to move toward the target this step.
 */
export function smoothingAlpha(dtS: number, tauS: number): number {
  if (!(dtS > 0) || !(tauS > 0) || !Number.isFinite(dtS) || !Number.isFinite(tauS)) return 0;
  return 1 - Math.exp(-dtS / tauS);
}

/**
 * Metres/second. A target step faster than this is treated as a landmark
 * dropout, not motion: the target is held for that step instead of being
 * ramped. Without this guard a spurious jump makes the exact ramp solution
 * overshoot in the opposite direction at high frame rates. 12 m/s is well above
 * the fastest recorded limb and only rejects true dropouts.
 */
export const MAX_TARGET_SPEED_MPS = 12;

/**
 * Exact first-order smoothing for a target that moves linearly across this
 * step. Splitting the same target ramp into 2 or 4 substeps produces the same
 * filter state at the same animation time, so 30/60/120 FPS agree. Plain
 * `alpha = 1 - exp(-dt/tau)` is exact only for a constant target and leaves a
 * `dt/2` phase lag that differs by refresh rate.
 *
 * `previousTarget` is the target from the previous update. On the first frame
 * or after a seek, pass the same value for `current`, `previousTarget` and
 * `target`.
 */
export function smoothLinearStep(
  current: number,
  previousTarget: number,
  target: number,
  dtS: number,
  tauS: number,
): number {
  if (!Number.isFinite(current) || !Number.isFinite(previousTarget) || !Number.isFinite(target)) {
    return target;
  }
  if (!(dtS > 0) || !(tauS > 0) || !Number.isFinite(dtS) || !Number.isFinite(tauS)) return target;
  const delta = target - previousTarget;
  if (Math.abs(delta) > MAX_TARGET_SPEED_MPS * dtS) return current;
  const lead = (tauS * delta) / dtS;
  const decay = Math.exp(-dtS / tauS);
  return target - lead + (current - previousTarget + lead) * decay;
}

export interface FootContactInput {
  /** Pose ankle X in character-local space (no root travel). */
  readonly localX: number;
  /** Pose ankle Z in character-local space. */
  readonly localZ: number;
  /**
   * Unfiltered ankle X, character-local. Contact speed is measured here rather
   * than on the smoothed position: differentiating the filtered pose over a
   * short display step amplifies millimetre filter differences into large
   * velocity noise and makes contact decisions depend on refresh rate.
   */
  readonly speedLocalX?: number;
  /** Unfiltered ankle Z, character-local (defaults to `localZ`). */
  readonly speedLocalZ?: number;
  /** World X translation applied to the dancer root. */
  readonly rootX: number;
  /** Foot height above the floor baseline, torso units. */
  readonly heightTorso: number;
  readonly hipX: number;
  readonly hipY: number;
  readonly hipZ: number;
  readonly ankleY: number;
  /** Maximum leg reach in metres (thigh + shin). */
  readonly reachM: number;
  readonly dtS: number;
  /** True when the caller is seeking: reset the pin and return the raw pose. */
  readonly snap?: boolean;
}

export interface FootContactOutput {
  /** World-space ankle target X. */
  readonly x: number;
  /** World-space ankle target Z. */
  readonly z: number;
  readonly locked: boolean;
  readonly event: ContactEvent | null;
  /** World-space foot speed of the recorded pose, metres/second. */
  readonly speedMps: number;
  readonly heightTorso: number;
  /** Distance from hip to the final target, as a fraction of `reachM`. */
  readonly reachRatio: number;
  /** Distance between the recorded foot and the pin, metres. 0 when unlocked. */
  readonly pinDeviationM: number;
}

export interface FootContactSnapshot {
  readonly locked: boolean;
  readonly x: number;
  readonly z: number;
  readonly blendS: number;
  readonly lockCount: number;
  readonly releaseCount: number;
  readonly stretchReleaseCount: number;
  readonly forcedReleaseCount: number;
}

function clamp(value: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, value));
}

function distance3(
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
): number {
  return Math.hypot(ax - bx, ay - by, az - bz);
}

function smoothstep(t: number): number {
  const x = clamp(t, 0, 1);
  return x * x * (3 - 2 * x);
}

/** Tolerance for summed animation time, so 4 x 1/120 s satisfies a 1/30 s dwell. */
const TIME_EPS = 1e-9;

/**
 * One foot's contact state machine.
 *
 * The pin holds a **world-space** position while the pose stays character-local.
 * This lets root travel move the body without dragging a planted foot.
 */
export class FootContactSolver {
  readonly config: FootContactConfig;

  private locked = false;
  private x = 0;
  private z = 0;
  private lowS = 0;
  private highS = 0;
  private swingS = 0;
  private cooldownS = 0;
  private lastWorldX: number | null = null;
  private lastWorldZ: number | null = null;
  private lastHeight: number | null = null;
  private candidateX = 0;
  private candidateZ = 0;
  private blendS = 0;
  private blendFromX = 0;
  private blendFromZ = 0;
  private lockCount = 0;
  private releaseCount = 0;
  private stretchReleaseCount = 0;
  private forcedReleaseCount = 0;

  constructor(config: Partial<FootContactConfig> = {}) {
    this.config = Object.freeze({ ...DEFAULT_FOOT_CONTACT_CONFIG, ...config });
  }

  /** Reset state and cumulative counters (new job, teardown, tests). */
  reset(): void {
    this.resetState();
    this.lockCount = 0;
    this.releaseCount = 0;
    this.stretchReleaseCount = 0;
    this.forcedReleaseCount = 0;
  }

  /** Reset the pin without losing the cumulative counters (seek). */
  private resetState(): void {
    this.locked = false;
    this.x = 0;
    this.z = 0;
    this.lowS = 0;
    this.highS = 0;
    this.swingS = 0;
    this.cooldownS = 0;
    this.blendS = 0;
    this.blendFromX = 0;
    this.blendFromZ = 0;
    this.lastWorldX = null;
    this.lastWorldZ = null;
    this.lastHeight = null;
    this.candidateX = 0;
    this.candidateZ = 0;
  }

  update(input: FootContactInput): FootContactOutput {
    const dt = clamp(Number.isFinite(input.dtS) && input.dtS > 0 ? input.dtS : 0.033, 0.001, 0.1);
    const worldX = input.localX + input.rootX;
    const worldZ = input.localZ;
    const speedWorldX = (Number.isFinite(input.speedLocalX) ? (input.speedLocalX as number) : input.localX) + input.rootX;
    const speedWorldZ = Number.isFinite(input.speedLocalZ) ? (input.speedLocalZ as number) : input.localZ;
    const height = Number.isFinite(input.heightTorso) ? Math.max(0, input.heightTorso) : Infinity;
    const reach = Number.isFinite(input.reachM) && input.reachM > 0 ? input.reachM : 0;
    const rawRatio = reach > 0
      ? distance3(worldX, input.ankleY, worldZ, input.hipX, input.hipY, input.hipZ) / reach
      : Infinity;

    if (input.snap) {
      this.resetState();
      this.lastWorldX = speedWorldX;
      this.lastWorldZ = speedWorldZ;
      this.lastHeight = height;
      return {
        x: worldX,
        z: worldZ,
        locked: false,
        event: null,
        speedMps: 0,
        heightTorso: height,
        reachRatio: rawRatio,
        pinDeviationM: 0,
      };
    }

    const speed = this.lastWorldX === null || this.lastWorldZ === null
      ? 0
      : Math.hypot(speedWorldX - this.lastWorldX, speedWorldZ - this.lastWorldZ) / dt;
    const hadPrevious = this.lastWorldX !== null && this.lastWorldZ !== null;
    const heightSpeed = this.lastHeight === null ? 0 : (height - this.lastHeight) / dt;
    this.lastWorldX = speedWorldX;
    this.lastWorldZ = speedWorldZ;
    this.lastHeight = height;
    this.cooldownS = Math.max(0, this.cooldownS - dt);

    const release = (event: ContactEvent, forced: boolean): FootContactOutput => {
      this.locked = false;
      this.lowS = 0;
      this.highS = 0;
      this.swingS = 0;
      this.cooldownS = forced ? this.config.forcedReleaseCooldownS : this.config.releaseCooldownS;
      this.blendS = this.config.releaseBlendS;
      this.blendFromX = this.x;
      this.blendFromZ = this.z;
      this.releaseCount += 1;
      if (forced) this.forcedReleaseCount += 1;
      if (event === 'stretch-release') this.stretchReleaseCount += 1;
      return {
        x: this.x,
        z: this.z,
        locked: false,
        event,
        speedMps: speed,
        heightTorso: height,
        reachRatio: rawRatio,
        pinDeviationM: 0,
      };
    };

    if (!this.locked) {
      if (this.blendS > 0) {        // Ease from the old pin toward the recorded foot. Entry is blocked until
        // the hand-over completes, so a release can never chatter back on immediately.
        this.blendS = Math.max(0, this.blendS - dt);
        const t = this.blendS > 0 ? 1 - this.blendS / this.config.releaseBlendS : 1;
        const e = smoothstep(t);
        const outX = this.blendFromX + (worldX - this.blendFromX) * e;
        const outZ = this.blendFromZ + (worldZ - this.blendFromZ) * e;
        return {
          x: outX,
          z: outZ,
          locked: false,
          event: null,
          speedMps: speed,
          heightTorso: height,
          reachRatio: rawRatio,
          pinDeviationM: 0,
        };
      }

      const canEnter = hadPrevious
        && height <= this.config.enterHeightTorso
        && speed <= this.config.enterSpeedMps
        && rawRatio <= this.config.reachGuardFraction
        && this.cooldownS <= 0;
      // Latch where the low/slow run began. The pin is then placed at the start
      // of the contact rather than at the end of the dwell, so the same foot
      // plant pins to the same spot at 30, 60 or 120 FPS even though the dwell
      // ends on a different frame number.
      if (canEnter && this.lowS <= 0) {
        this.candidateX = worldX;
        this.candidateZ = worldZ;
      }
      this.lowS = canEnter ? this.lowS + dt : 0;

      if (this.lowS + TIME_EPS >= this.config.enterDwellS) {
        this.locked = true;
        this.x = this.candidateX;
        this.z = this.candidateZ;
        this.lowS = 0;
        this.highS = 0;
        this.swingS = 0;
        this.lockCount += 1;
        return {
          x: this.x,
          z: this.z,
          locked: true,
          event: 'lock',
          speedMps: speed,
          heightTorso: height,
          reachRatio: rawRatio,
          pinDeviationM: 0,
        };
      }

      return {
        x: worldX,
        z: worldZ,
        locked: false,
        event: null,
        speedMps: speed,
        heightTorso: height,
        reachRatio: rawRatio,
        pinDeviationM: 0,
      };
    }

    const pinDeviation = Math.hypot(worldX - this.x, worldZ - this.z);
    const lockedRatio = reach > 0
      ? distance3(this.x, input.ankleY, this.z, input.hipX, input.hipY, input.hipZ) / reach
      : Infinity;

    // Unreachable pin: the leg cannot hold it, so surrender immediately.
    if (lockedRatio > this.config.reachGuardFraction) return release('forced-release', true);

    // The recorded foot has travelled too far from the pin to keep pretending it
    // is planted; surrender before the leg visibly stretches.
    if (pinDeviation > this.config.maxPinDeviationM) return release('stretch-release', false);

    // A pinned foot that starts moving fast in the world is swinging. Require
    // the fast phase to last a short dwell so a single high-rate velocity spike
    // cannot release one frame earlier at 120 FPS than at 30 FPS.
    this.swingS = speed > this.config.exitSpeedMps ? this.swingS + dt : 0;
    if (this.swingS + TIME_EPS >= this.config.swingDwellS) return release('release', false);

    const lifted = height > this.config.releaseHeightTorso
      || (heightSpeed > this.config.releaseUpSpeedTorsoPerS && height > this.config.enterHeightTorso);
    this.highS = lifted ? this.highS + dt : 0;

    if (this.highS + TIME_EPS >= this.config.releaseDwellS) return release('release', false);

    return {
      x: this.x,
      z: this.z,
      locked: true,
      event: null,
      speedMps: speed,
      heightTorso: height,
      reachRatio: lockedRatio,
      pinDeviationM: pinDeviation,
    };
  }

  snapshot(): FootContactSnapshot {
    return {
      locked: this.locked,
      x: this.x,
      z: this.z,
      blendS: this.blendS,
      lockCount: this.lockCount,
      releaseCount: this.releaseCount,
      stretchReleaseCount: this.stretchReleaseCount,
      forcedReleaseCount: this.forcedReleaseCount,
    };
  }
}
