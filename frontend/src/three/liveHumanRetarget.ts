import * as THREE from 'three';
import type { DancerUpdateOptions, MotionFrame } from '@/lib/types';
import { limitedSegment, missingHandRelease, poseRotationStep, readFacialCapture, readHandCapture } from './liveTrackingQuality';
import { FootContactSolver, contactFootLift, POSE_SMOOTH_TAU_S, resolvePoseStep, smoothLinearStep, smoothingAlpha } from './contact';

const UNIT = 0.46;
const UP = new THREE.Vector3(0, 1, 0);
const FORWARD = new THREE.Vector3(0, 0, 1);
const SIDE = new THREE.Vector3(1, 0, 0);
const bound = (n: number, a: number, b: number) => Math.max(a, Math.min(b, n));
const number = (n: unknown): number => typeof n === 'number' && Number.isFinite(n) ? n : 0;
const vec = (x: unknown, zScale = 1) => {
  if (!Array.isArray(x) || x.length !== 3 || !x.every((n) => typeof n === 'number' && Number.isFinite(n))) return null;
  return new THREE.Vector3(x[0], -x[1], -x[2] * zScale);
};
const projected = (v: THREE.Vector3, normal: THREE.Vector3) => v.clone().addScaledVector(normal, -v.dot(normal));

export function limbBasis(axis: THREE.Vector3, reference: THREE.Vector3): THREE.Quaternion | null {
  if (axis.lengthSq() < 1e-7) return null;
  const y = axis.clone().normalize();
  let z = projected(reference, y);
  if (z.lengthSq() < 1e-7) z = projected(Math.abs(y.z) < 0.8 ? FORWARD : SIDE, y);
  z.normalize();
  const x = y.clone().cross(z).normalize();
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
}

export function targetTwoBone(origin: THREE.Vector3, target: THREE.Vector3, bend: THREE.Vector3, upper: number, lower: number) {
  const delta = target.clone().sub(origin);
  const d = bound(delta.length(), Math.abs(upper - lower) + 0.002, upper + lower - 0.002);
  const direction = delta.lengthSq() > 1e-7 ? delta.normalize() : UP.clone().negate();
  let p = projected(bend, direction);
  if (p.lengthSq() < 1e-7) p = projected(Math.abs(direction.z) < 0.8 ? FORWARD : SIDE, direction);
  const along = (upper * upper - lower * lower + d * d) / (2 * d);
  const rise = Math.sqrt(Math.max(0, upper * upper - along * along));
  return {
    joint: origin.clone().addScaledVector(direction, along).addScaledVector(p.normalize(), rise),
    end: origin.clone().addScaledVector(direction, d),
  };
}

export function bodyLandmarks(frame: MotionFrame) {
  if (!Array.isArray(frame.pose_world) || frame.pose_world.length < 33) return null;
  const coords: THREE.Vector3[] = [];
  for (let i = 0; i < 33; i++) {
    const p = vec(frame.pose_world[i]);
    if (!p) return null;
    coords.push(p.multiplyScalar(UNIT));
  }
  const sole = Math.min(...[27, 28, 29, 30, 31, 32].map((i) => coords[i]!.y));
  const jump = bound(number(frame.jump_y), -0.04, 0.9);
  coords.forEach((p) => { p.y -= sole - jump * UNIT; });
  return { coords, jump, travel: bound(number(frame.travel_x), -1.5, 1.5) * UNIT };
}

const fingers = [
  ['thumb', [1, 2, 3, 4]], ['f_index', [5, 6, 7, 8]], ['f_middle', [9, 10, 11, 12]],
  ['f_ring', [13, 14, 15, 16]], ['f_pinky', [17, 18, 19, 20]],
] as const;
const at = (a: THREE.Vector3[], i: number): THREE.Vector3 => {
  const p=a[i];
  if (!p) throw new RangeError('Incomplete retarget landmarks');
  return p;
};
const dir = (a: THREE.Vector3[], from: number, to: number) => at(a, to).clone().sub(at(a, from));
const mid = (a: THREE.Vector3[], i: number, j: number) => at(a, i).clone().lerp(at(a, j), 0.5);
type Side = 'L' | 'R';
type Rest = { bone: THREE.Bone; position: THREE.Vector3; rotation: THREE.Quaternion; local: THREE.Quaternion };

export class LiveHumanRig {
  private rest = new Map<string, Rest>();
  private find: (name: string) => THREE.Bone | undefined;
  private meshes: THREE.SkinnedMesh[];
  private contacts = { L: new FootContactSolver(), R: new FootContactSolver() };
  private poseTime = Number.NaN;
  private prev: THREE.Vector3[] | null = null;
  private smooth: THREE.Vector3[] | null = null;
  private travel = 0;
  private previousTravel = 0;
  private lastFace = new Map<string, number>();
  private handLastSeen = { L: -Infinity, R: -Infinity };
  private handMetrics = { L: { observed: 0, missing: 0, rejectedLinks: 0 }, R: { observed: 0, missing: 0, rejectedLinks: 0 } };
  private gaze = { x: 0, y: 0 };
  private faceLastSeen = -Infinity;
  private lastHand = new Map<string, THREE.Quaternion>();
  private metrics = { frames: 0, supportedL: false, supportedR: false };

  constructor(find: (name: string) => THREE.Bone | undefined, meshes: THREE.SkinnedMesh[]) {
    this.find = find;
    this.meshes = meshes;
    for (const required of ['DEF-spine','DEF-spine.003','DEF-spine.006','DEF-hand.L','DEF-hand.R','DEF-foot.L','DEF-foot.R']) {
      if (!this.bind(required)) throw new Error(`The redesigned dancer is missing ${required}`);
    }
    if (!meshes.some((m) => 'NR_Blink_L' in (m.morphTargetDictionary ?? {}))) {
      throw new Error('The redesigned dancer facial controls are missing.');
    }
  }

  reset() {
    this.poseTime = Number.NaN;
    this.prev = null;
    this.smooth = null;
    this.contacts.L.reset();
    this.contacts.R.reset();
    this.lastHand.clear();
    this.lastFace.clear();
    this.handLastSeen = { L: -Infinity, R: -Infinity };
    this.gaze = { x: 0, y: 0 };
    this.faceLastSeen = -Infinity;
  }

  get diagnostics() { return { ...this.metrics, hands: this.handMetrics }; }

  private bind(name: string): Rest | undefined {
    const cached = this.rest.get(name);
    if (cached) return cached;
    const bone = this.find(name);
    if (!bone) return undefined;
    bone.updateWorldMatrix(true, false);
    const rest = {
      bone, position: bone.getWorldPosition(new THREE.Vector3()),
      rotation: bone.getWorldQuaternion(new THREE.Quaternion()), local: bone.quaternion.clone(),
    };
    this.rest.set(name, rest);
    return rest;
  }

  private saveChildReferences() {
    for (const side of ['L','R'] as const) {
      for (const prefix of ['shoulder','upper_arm','forearm','hand','thigh','shin','foot','toe','eye']) this.bind(`DEF-${prefix}.${side}`);
      for (const [key] of fingers) for (let i=1;i<=3;i++) this.bind(`DEF-${key}.0${i}.${side}`);
    }
    for (const section of [1, 2, 3, 4, 5, 6]) this.bind(`DEF-spine.00${section}`);
  }

  private position(name: string) {
    return this.bind(name)?.bone.getWorldPosition(new THREE.Vector3()) ?? new THREE.Vector3();
  }

  private setWorld(item: Rest, desired: THREE.Quaternion) {
    const parent = item.bone.parent;
    item.bone.quaternion.copy(parent ? parent.getWorldQuaternion(new THREE.Quaternion()).invert().multiply(desired) : desired);
    item.bone.updateWorldMatrix(false, false);
  }

  private aim(name: string, child: string | null, axis: THREE.Vector3, guide: THREE.Vector3, baseGuide = FORWARD) {
    const item = this.bind(name);
    if (!item || axis.lengthSq() < 1e-7) return;
    const childRest = child ? this.bind(child) : null;
    const from = childRest ? childRest.position.clone().sub(item.position) : UP.clone().applyQuaternion(item.rotation);
    const a = limbBasis(from, baseGuide);
    const b = limbBasis(axis, guide);
    if (a && b) this.setWorld(item, b.multiply(a.invert()).multiply(item.rotation));
  }

  private morph(name: string, v: number) {
    for (const mesh of this.meshes) {
      const i = mesh.morphTargetDictionary?.[name];
      if (i !== undefined && mesh.morphTargetInfluences) mesh.morphTargetInfluences[i] = bound(v, 0, 1);
    }
  }

  update(frame: MotionFrame, opts: DancerUpdateOptions = {}) {
    const raw = bodyLandmarks(frame);
    if (!raw) return null;
    if (this.metrics.frames === 0) this.saveChildReferences();
    const time = Number.isFinite(opts.clockS) ? Number(opts.clockS) : frame.t;
    const step = resolvePoseStep(this.poseTime, time, opts.snap);
    if (step.held) return null;
    const snap = step.snap || !this.smooth || !this.prev;
    const dt = snap ? 1/30 : step.dtS;
    if (snap || !this.smooth || !this.prev) {
      this.smooth = raw.coords.map((p) => p.clone());
      this.travel = raw.travel;
    } else {
      const prev = this.prev;
      this.smooth.forEach((p,i) => {
        const prevP = at(prev,i), want = at(raw.coords,i);
        p.set(smoothLinearStep(p.x,prevP.x,want.x,dt,POSE_SMOOTH_TAU_S),
          smoothLinearStep(p.y,prevP.y,want.y,dt,POSE_SMOOTH_TAU_S),
          smoothLinearStep(p.z,prevP.z,want.z,dt,POSE_SMOOTH_TAU_S));
      });
      this.travel = smoothLinearStep(this.travel,this.previousTravel,raw.travel,dt,POSE_SMOOTH_TAU_S);
    }
    this.prev = raw.coords;
    this.previousTravel = raw.travel;
    this.poseTime = time;
    const p = this.smooth;
    const hip = mid(p,23,24), chest=mid(p,11,12);
    const root = this.bind('DEF-spine')!;
    const hipSide = dir(p,24,23).setY(0);
    const pelvisForward = hipSide.lengthSq()>1e-7 ? hipSide.normalize().cross(UP) : FORWARD.clone();
    const rootYaw = new THREE.Quaternion().setFromUnitVectors(FORWARD,pelvisForward);
    this.setWorld(root, rootYaw.multiply(root.rotation));
    const footRest = 0.072;
    const rawHipHeight = hip.y + footRest - Math.min(at(p,27).y,at(p,28).y) + raw.jump*UNIT;
    const rootTarget = new THREE.Vector3(
      root.position.x + this.travel + bound(hip.x,-0.16,0.16),
      bound(rawHipHeight,0.46,1.09),
      root.position.z + bound(hip.z,-0.24,0.24),
    );
    root.bone.position.copy(root.bone.parent?.worldToLocal(rootTarget.clone()) ?? rootTarget);
    root.bone.updateWorldMatrix(true,false);
    const chestSide = dir(p,12,11);
    const up = chest.clone().sub(hip).normalize();
    let front = chestSide.cross(up).normalize();
    if (front.lengthSq() < 1e-7) front = pelvisForward;
    this.aim('DEF-spine.002','DEF-spine.004',up,front);
    const headNormal = dir(p,8,7);
    const noseForward = at(p,0).clone().sub(mid(p,7,8));
    const headUp = noseForward.clone().cross(headNormal).normalize();
    if (headUp.dot(up) < 0) headUp.negate();
    this.aim('DEF-spine.006',null,headUp.lerp(up,.20),noseForward);

    for (const [side,s,e,w,h,k,a,to,other] of [
      ['L',11,13,15,23,25,27,31,28], ['R',12,14,16,24,26,28,32,27],
    ] as const) {
      const upper=dir(p,s,e), fore=dir(p,e,w);
      const rollGuide = front.clone().lerp(upper.clone().cross(fore).normalize().multiplyScalar(side==='L'?-1:1),.23);
      this.aim(`DEF-upper_arm.${side}`,`DEF-forearm.${side}`,upper,rollGuide);
      this.aim(`DEF-forearm.${side}`,`DEF-hand.${side}`,fore,rollGuide);
      const uplift = Math.acos(bound(upper.clone().normalize().dot(UP.clone().negate()),-1,1));
      this.morph(`PSD_Axilla_Abduct_${side}`,(uplift-1.47)/1.03);
      this.morph(`PSD_Axilla_Adduct_${side}`,(0.68-uplift)/0.62);
      this.hand(side,side==='L'?frame.left_hand_rel:frame.right_hand_rel,fore,front,opts,snap,dt,time);

      const [thigh,shin,foot,toe] = [`DEF-thigh.${side}`,`DEF-shin.${side}`,`DEF-foot.${side}`,`DEF-toe.${side}`] as const;
      const bindThigh=this.bind(thigh)!,bindShin=this.bind(shin)!,bindFoot=this.bind(foot)!;
      const lengthA=bindThigh.position.distanceTo(bindShin.position), lengthB=bindShin.position.distanceTo(bindFoot.position);
      const center=this.position(thigh);
      const height=contactFootLift(side==='L'?frame.foot_l_y:frame.foot_r_y,at(p,a).y,at(p,other).y,raw.jump);
      const y=bound(at(p,a).y+.033,.048,.49);
      const contact=this.contacts[side].update({
        localX:at(p,a).x, localZ:at(p,a).z, speedLocalX:at(raw.coords,a).x, speedLocalZ:at(raw.coords,a).z,
        rootX:this.travel, heightTorso:height, hipX:center.x,hipY:center.y,hipZ:center.z,
        ankleY:y,reachM:lengthA+lengthB,dtS:dt,snap,
      });
      const bend=dir(p,h,k).lerp(pelvisForward,.45);
      const solved=targetTwoBone(center,new THREE.Vector3(contact.x,y,contact.z),bend,lengthA,lengthB);
      this.aim(thigh,shin,solved.joint.clone().sub(center),bend);
      this.aim(shin,foot,solved.end.clone().sub(solved.joint),bend);
      const footDirection=dir(p,a,to);
      if (contact.locked) footDirection.y=bound(footDirection.y,-.046,.025);
      this.aim(foot,toe,footDirection,UP,UP);
      this.metrics[side==='L'?'supportedL':'supportedR']=contact.locked;
    }
    this.face(frame,snap,dt,time);
    this.metrics.frames++;
    return dt;
  }

  private hand(side: Side, rel: unknown, fore: THREE.Vector3, front: THREE.Vector3, opts: DancerUpdateOptions, snap: boolean, dt: number, time: number) {
    if (snap) {
      this.handLastSeen[side] = -Infinity;
      for (const n of this.lastHand.keys()) if (n.endsWith(`.${side}`)) this.lastHand.delete(n);
    }
    const handName=`DEF-hand.${side}`;
    const hand = this.bind(handName)!;
    const index=`DEF-f_index.01.${side}`,middle=`DEF-f_middle.01.${side}`,pinky=`DEF-f_pinky.01.${side}`;
    const capture=readHandCapture(rel,number(opts.handDepthScale)||.58);
    const apply=(n:string,b:Rest,w:number,tau:number)=>{
      const prev=this.lastHand.get(n)??b.local;
      b.bone.quaternion.copy(poseRotationStep(prev,b.bone.quaternion,dt,w,tau,snap));
      this.lastHand.set(n,b.bone.quaternion.clone());
      b.bone.updateWorldMatrix(false,false);
    };
    if (!capture) {
      this.handMetrics[side].missing++;
      const release=missingHandRelease(time-this.handLastSeen[side]);
      this.aim(handName,middle,fore,front);
      hand.bone.quaternion.copy((this.lastHand.get(handName)??hand.local).clone().slerp(hand.bone.quaternion,release));
      hand.bone.updateWorldMatrix(false,false);
      for (const [n] of fingers) for (let j=1;j<=3;j++) {
        const name=`DEF-${n}.0${j}.${side}`, b=this.bind(name);
        if (b) b.bone.quaternion.copy(this.lastHand.get(name) ?? b.local).slerp(b.local,release);
      }
      return;
    }
    this.handMetrics[side].observed++;
    this.handLastSeen[side]=time;
    const {points:q,along,across,palmLength}=capture;
    const restAcross=this.bind(index)!.position.clone().sub(this.bind(pinky)!.position);
    const axis=along.normalize().lerp(fore.clone().normalize(),.10);
    this.aim(handName,middle,axis,across,restAcross);
    apply(handName,hand,13,.038);
    for (const [name,chain] of fingers) {
      let preceding: THREE.Vector3 | null=null;
      for (let j=0;j<3;j++) {
        const key=`DEF-${name}.0${j+1}.${side}`;
        const item=this.bind(key)!;
        const child=j<2?`DEF-${name}.0${j+2}.${side}`:null;
        const delta=dir(q,chain[j]!,chain[j+1]!);
        const target=limitedSegment(preceding,delta,palmLength,name==='thumb'?1.61:1.99);
        if (!target) {
          this.handMetrics[side].rejectedLinks++;
          item.bone.quaternion.copy(this.lastHand.get(key)??item.local);
          continue;
        }
        preceding=target;
        this.aim(key,child,target,across,restAcross);
        apply(key,item,17,.032);
      }
    }
  }

  private face(frame: MotionFrame,snap: boolean,dt: number,time: number) {
    if (snap) {
      this.lastFace.clear();
      this.gaze = {x:0,y:0};
      this.faceLastSeen = -Infinity;
    }
    const capture=readFacialCapture(frame.face_arkit,frame.face_expr);
    if (capture.signal!=='missing') this.faceLastSeen=time;
    // Hold brief dropouts, then ease back to the authored neutral face. No inferred emotion.
    const keep=capture.signal==='missing' && time-this.faceLastSeen<.12;
    if (!keep) {
      for (const [key,value] of Object.entries(capture.channels)) {
        const old=this.lastFace.get(key)??0;
        const tau=key.startsWith('NR_Blink')?(value > old ? .018 : .044):key === 'NR_Jaw' ? .058 : .073;
        const w=snap?1:smoothingAlpha(dt,tau);
        this.lastFace.set(key,old+(bound(value,0,1)-old)*w);
      }
      const w=snap?1:smoothingAlpha(dt,.062);
      this.gaze.x+=(capture.gazeX-this.gaze.x)*w;
      this.gaze.y+=(capture.gazeY-this.gaze.y)*w;
    }
    for (const [key,value] of this.lastFace) this.morph(key,value);
    const head=this.bind('DEF-spine.006')!;
    const headDelta=head.bone.getWorldQuaternion(new THREE.Quaternion()).multiply(head.rotation.clone().invert());
    const yaw=new THREE.Quaternion().setFromAxisAngle(UP.clone().applyQuaternion(headDelta),this.gaze.x*.19);
    const pitch=new THREE.Quaternion().setFromAxisAngle(SIDE.clone().applyQuaternion(headDelta),-this.gaze.y*.13);
    for (const side of ['L','R'] as const){
      const eye=this.bind(`DEF-eye.${side}`);
      if (eye) this.setWorld(eye,yaw.clone().multiply(pitch).multiply(headDelta).multiply(eye.rotation));
    }
  }
}
