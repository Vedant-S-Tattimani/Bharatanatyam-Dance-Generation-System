import * as THREE from 'three';
import { smoothingAlpha } from './contact';
const bound = (x: number, low: number, high: number) => Math.max(low, Math.min(high, x));
const finite = (x: unknown): x is number => typeof x === 'number' && Number.isFinite(x);
const amount = (x: unknown) => finite(x) ? bound(x, 0, 1) : 0;
const signed = (x: unknown) => finite(x) ? bound(x, -1, 1) : 0;

export type HandPoint = [number, number, number];

export function readHandCapture(input: unknown, depth: number) {
  if (!Array.isArray(input) || input.length !== 21) return null;
  const points: THREE.Vector3[] = [];
  const dep = finite(depth) ? bound(depth, .20, 1) : .58;
  for (const a of input) {
    if (!Array.isArray(a) || a.length !== 3) return null;
    const [x,y,z]=a;
    if (!finite(x) || !finite(y) || !finite(z)) return null;
    points.push(new THREE.Vector3(x,-y,-z*dep));
  }
  const wrist = points[0]!;
  const along = points[9]!.clone().sub(wrist);
  const across = points[5]!.clone().sub(points[17]!);
  const length=along.length(), spread=across.length();
  if (length<.0003 || spread/length<.23 || spread/length>1.55) return null;
  if (Math.abs(along.clone().normalize().dot(across.clone().normalize()))>.90) return null;
  return { points, along, across, palmLength: length };
}

export function limitedSegment(
  before: THREE.Vector3 | null, direction: THREE.Vector3, palmLength: number,
  bendLimitRad: number,
) {
  const length=direction.length();
  if (length<.075*palmLength || length>.95*palmLength) return null;
  const fit=direction.clone().normalize();
  if (!before || before.lengthSq()<1e-9) return fit;
  const base=before.clone().normalize();
  const angle=base.angleTo(fit);
  if (angle<=bendLimitRad) return fit;
  const rotation=new THREE.Quaternion().setFromUnitVectors(base,fit);
  const clipped=new THREE.Quaternion().slerp(rotation,bendLimitRad/Math.max(angle,1e-6));
  return base.applyQuaternion(clipped);
}

/** Interphalangeal joints flex mainly in a hinge plane. A large sideways
 * bend in an estimated PIP/DIP link is more likely a crossing landmark than an
 * intentional fan. We retain ordinary knuckle spread and do not assume palm
 * chirality or impose this finger guard on the thumb. */
export function limitedFingerHinge(
  preceding: THREE.Vector3, fit: THREE.Vector3, acrossPalm: THREE.Vector3, joint: 'middle' | 'tip',
) {
  const axis=preceding.clone().normalize();
  const lateral=acrossPalm.clone().addScaledVector(axis,-acrossPalm.dot(axis));
  if (lateral.lengthSq()<1e-8) return fit;
  lateral.normalize();
  const side=fit.dot(lateral);
  const guard=joint==='middle'?.25:.17;
  if (Math.abs(side)<=guard) return fit;
  const inPlane=fit.clone().addScaledVector(lateral,-side);
  if (inPlane.lengthSq()<1e-8) return axis;
  const capped=inPlane.normalize().multiplyScalar(Math.sqrt(1-guard*guard))
    .addScaledVector(lateral,Math.sign(side)*guard);
  const limit=joint==='middle'?1.90:1.40;
  const angle=axis.angleTo(capped);
  if (angle<=limit) return capped;
  return axis.applyQuaternion(new THREE.Quaternion().slerp(
    new THREE.Quaternion().setFromUnitVectors(axis,capped),limit/angle,
  ));
}

export const HOLD_CAPTURE_SECONDS=.14;
export const RELEASE_SECONDS=.32;

export function missingHandRelease(secondsMissing: number) {
  if (!Number.isFinite(secondsMissing)) return 1;
  const p=bound((secondsMissing-HOLD_CAPTURE_SECONDS)/RELEASE_SECONDS,0,1);
  return p*p*(3-2*p);
}

export function poseRotationStep(
  previous: THREE.Quaternion, target: THREE.Quaternion, dt: number,
  radPerSecond: number, tau: number, snap: boolean,
) {
  if (snap) return target.clone();
  const elapsed=bound(dt,.001,.085);
  const shortArc=previous.angleTo(target);
  const a=1-Math.exp(-elapsed/tau);
  return previous.clone().slerp(target,Math.min(a,radPerSecond*elapsed/Math.max(shortArc,1e-8)));
}

/** Last good joint orientation is the dropout anchor, not the recovery origin. */
export class HandJointTracking {
  private observed: THREE.Quaternion | null = null;
  private visible: THREE.Quaternion | null = null;
  private lastSeen = -Infinity;

  step(target: THREE.Quaternion | null, fallback: THREE.Quaternion, time: number,
       dt: number, maxSpeed: number, tau: number, snap: boolean) {
    if (snap) {
      this.observed=null;
      this.visible=null;
      this.lastSeen=-Infinity;
    }
    if (target) {
      this.visible=poseRotationStep(this.visible ?? fallback,target,dt,maxSpeed,tau,snap);
      this.observed=this.visible;
      this.lastSeen=time;
    } else {
      this.visible=this.observed?.clone().slerp(fallback,missingHandRelease(time-this.lastSeen)) ?? fallback.clone();
    }
    return this.visible;
  }
}

type GazeSample = { gazeX: number; gazeY: number; gazeConfidence: number };
type GazeState = { x: number; y: number; lastSeen: number };

export const neutralTrackedGaze = (): GazeState => ({x:0,y:0,lastSeen:-Infinity});

const openEyeWeight = (blink: number) => 1-bound((blink-.30)/.54,0,1);
const softNeutral = (value: number) => Math.sign(value)*bound((Math.abs(value)-.055)/.945,0,1);

/** Keep eyes stable during a blink, without inventing a new target through a long gap. */
export function stepTrackedGaze(previous: GazeState, capture: GazeSample, time: number, dt: number, snap: boolean): GazeState {
  const reliable=capture.gazeConfidence>=.30;
  const x=reliable?softNeutral(capture.gazeX):0, y=reliable?softNeutral(capture.gazeY):0;
  if (snap) return reliable?{x,y,lastSeen:time}:neutralTrackedGaze();
  if (!reliable && time-previous.lastSeen<.15) return previous;
  const dx=x-previous.x, dy=y-previous.y;
  const tau=reliable?.037+(1-capture.gazeConfidence)*.045:.14;
  const elapsed=bound(dt,0,.085);
  const weight=Math.min(smoothingAlpha(elapsed,tau),14*elapsed/Math.max(Math.hypot(dx,dy),1e-8));
  return {x:previous.x+dx*weight,y:previous.y+dy*weight,lastSeen:reliable?time:previous.lastSeen};
}

function vectorOf(v: unknown, n: number): v is number[] {
  return Array.isArray(v) && v.length === n && Array.from(v).every(finite);
}

export function readFacialCapture(arkit: unknown, summary: unknown) {
  if (vectorOf(arkit,52)) {
    const lid = (blink: number, squint: number, wide: number) => {
      const partial = bound(.06 + .23 * amount(squint) - .09 * amount(wide), 0, .28);
      return amount(blink) + (1 - amount(blink)) * partial;
    };
    // Weighted source evidence; a noisy tracking estimate must not peg an
    // expression at full intensity or open the jaw against a closed mouth.
    const brow = (inner: number, outer: number, down: number) =>
      Math.max(0, .33 * amount(inner) + .50 * amount(outer) - .40 * amount(down));
    // A closed eyelid makes its own look directions unreliable. Let an open
    // eye carry a wink, but never drive a saccade from a fully closed pair.
    const openL=openEyeWeight(amount(arkit[8])), openR=openEyeWeight(amount(arkit[9]));
    const weight=Math.max(openL+openR,1e-8);
    const gazeX=(openL*(amount(arkit[14])-amount(arkit[12]))+openR*(amount(arkit[13])-amount(arkit[15])))/weight;
    const gazeY=(openL*(amount(arkit[16])-amount(arkit[10]))+openR*(amount(arkit[17])-amount(arkit[11])))/weight;
    return {
      signal:'recorded' as const, gazeX, gazeY, gazeConfidence:Math.max(openL,openR),
      channels:{
        NR_Blink_L:lid(arkit[8]!,arkit[18]!,arkit[20]!), NR_Blink_R:lid(arkit[9]!,arkit[19]!,arkit[21]!),
        NR_Smile_L:amount(arkit[43])*.9, NR_Smile_R:amount(arkit[44])*.9,
        NR_Brow_L:brow(arkit[2]!,arkit[3]!,arkit[0]!),
        NR_Brow_R:brow(arkit[2]!,arkit[4]!,arkit[1]!),
        NR_Jaw:Math.max(0, amount(arkit[24])*.53-amount(arkit[26])*.26),
      },
    };
  }
  if (vectorOf(summary,7)) {
    return {
      signal:'recorded-summary' as const, gazeX:signed(summary[5]), gazeY:signed(summary[6]), gazeConfidence:.78*openEyeWeight(amount(summary[3])),
      channels:{
        NR_Blink_L:amount(summary[3]), NR_Blink_R:amount(summary[3]),
        NR_Smile_L:amount(summary[0])*.64, NR_Smile_R:amount(summary[0])*.64,
        NR_Brow_L:amount(summary[1])*.55, NR_Brow_R:amount(summary[1])*.55,
        NR_Jaw:amount(summary[4])*.51,
      },
    };
  }
  return {
    signal:'missing' as const, gazeX:0, gazeY:0, gazeConfidence:0,
    channels:{NR_Blink_L:0, NR_Blink_R:0, NR_Smile_L:0, NR_Smile_R:0, NR_Brow_L:0, NR_Brow_R:0, NR_Jaw:0},
  };
}
