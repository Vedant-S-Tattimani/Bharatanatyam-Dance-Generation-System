import * as THREE from 'three';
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
    const gazeX=(amount(arkit[14])+amount(arkit[13])-amount(arkit[15])-amount(arkit[12]))*.5;
    const gazeY=(amount(arkit[16])+amount(arkit[17])-amount(arkit[10])-amount(arkit[11]))*.5;
    return {
      signal:'recorded' as const, gazeX, gazeY,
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
      signal:'recorded-summary' as const, gazeX:signed(summary[5]), gazeY:signed(summary[6]),
      channels:{
        NR_Blink_L:amount(summary[3]), NR_Blink_R:amount(summary[3]),
        NR_Smile_L:amount(summary[0])*.64, NR_Smile_R:amount(summary[0])*.64,
        NR_Brow_L:amount(summary[1])*.55, NR_Brow_R:amount(summary[1])*.55,
        NR_Jaw:amount(summary[4])*.51,
      },
    };
  }
  return {
    signal:'missing' as const, gazeX:0, gazeY:0,
    channels:{NR_Blink_L:0, NR_Blink_R:0, NR_Smile_L:0, NR_Smile_R:0, NR_Brow_L:0, NR_Brow_R:0, NR_Jaw:0},
  };
}
