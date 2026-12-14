/**
 * Isolated Phase 3E Production Fallback Rig Adapter (67-bone `natya_dancer_fallback.glb`).
 *
 * Used strictly when loading or validating the experimental Phase 3C.2 75-bone GLB fails
 * (missing/corrupt GLB, skeleton contract mismatch), keeping 3D playback functional without
 * touching production `frontend/src/three/dancer3d.js`.
 */

import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import type { DancerUpdateOptions, MotionFrame } from '@/lib/types';
import { FootContactSolver, POSE_SMOOTH_TAU_S, smoothLinearStep } from '@/three/contact';

const TORSO_TO_METERS = 0.46;
const POSE_RESYNC_JUMP_S = 0.18;
const HAND_DEPTH_LIMIT = 0.35;
const HAND_DEPTH_SCALE_MIN = 0.05;
const HAND_DEPTH_SCALE_MAX = 1.0;
const UP = new THREE.Vector3(0, 1, 0);
const Z_AXIS = new THREE.Vector3(0, 0, 1);
const FOOT_INDICES: readonly number[] = [27, 28, 29, 30, 31, 32];

const FINGER_CHAINS: ReadonlyArray<readonly [string, readonly [number, number, number, number]]> = [
  ['thumb', [1, 2, 3, 4]],
  ['index', [5, 6, 7, 8]],
  ['middle', [9, 10, 11, 12]],
  ['ring', [13, 14, 15, 16]],
  ['pinky', [17, 18, 19, 20]],
];

const REST_POS = {
  upperArm_L: new THREE.Vector3(0.158, 1.3, 0),
  forearm_L: new THREE.Vector3(0.348, 1.135, 0.005),
  hand_L: new THREE.Vector3(0.518, 0.988, 0.01),
  upperArm_R: new THREE.Vector3(-0.158, 1.3, 0),
  forearm_R: new THREE.Vector3(-0.348, 1.135, 0.005),
  hand_R: new THREE.Vector3(-0.518, 0.988, 0.01),
  thigh_L: new THREE.Vector3(0.095, 0.84, 0),
  shin_L: new THREE.Vector3(0.095, 0.455, 0.005),
  foot_L: new THREE.Vector3(0.095, 0.075, -0.01),
  thigh_R: new THREE.Vector3(-0.095, 0.84, 0),
  shin_R: new THREE.Vector3(-0.095, 0.455, 0.005),
  foot_R: new THREE.Vector3(-0.095, 0.075, -0.01),
} as const;

const REST_THIGH_LEN = REST_POS.thigh_L.distanceTo(REST_POS.shin_L);
const REST_SHIN_LEN = REST_POS.shin_L.distanceTo(REST_POS.foot_L);

interface RestBasis {
  matInv: THREE.Matrix4;
  axis: THREE.Vector3;
}

function makeRestBasis(fromPt: THREE.Vector3, toPt: THREE.Vector3): RestBasis {
  const axis = toPt.clone().sub(fromPt).normalize();
  const side = new THREE.Vector3().crossVectors(Z_AXIS, axis);
  if (side.lengthSq() < 1e-6) side.set(1, 0, 0);
  side.normalize();
  const orthoPole = new THREE.Vector3().crossVectors(axis, side).normalize();
  const mat = new THREE.Matrix4().makeBasis(side, axis, orthoPole);
  return { matInv: mat.clone().transpose(), axis };
}

const REST_BASIS = {
  upperArmL: makeRestBasis(REST_POS.upperArm_L, REST_POS.forearm_L),
  forearmL: makeRestBasis(REST_POS.forearm_L, REST_POS.hand_L),
  upperArmR: makeRestBasis(REST_POS.upperArm_R, REST_POS.forearm_R),
  forearmR: makeRestBasis(REST_POS.forearm_R, REST_POS.hand_R),
  thighL: makeRestBasis(REST_POS.thigh_L, REST_POS.shin_L),
  shinL: makeRestBasis(REST_POS.shin_L, REST_POS.foot_L),
  thighR: makeRestBasis(REST_POS.thigh_R, REST_POS.shin_R),
  shinR: makeRestBasis(REST_POS.shin_R, REST_POS.foot_R),
} as const;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function finiteVecTuple(values: number[] | undefined): [number, number, number] | null {
  if (!Array.isArray(values) || values.length < 3) return null;
  const x = Number(values[0]);
  const y = Number(values[1]);
  const z = Number(values[2]);
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return null;
  return [x, y, z];
}

function fallbackHandDepthScale(relLandmarks: number[][]): number {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  for (const p of relLandmarks) {
    const x = Number(p?.[0]) || 0;
    const y = Number(p?.[1]) || 0;
    const z = Number(p?.[2]) || 0;
    minX = Math.min(minX, x);
    maxX = Math.max(maxX, x);
    minY = Math.min(minY, y);
    maxY = Math.max(maxY, y);
    minZ = Math.min(minZ, z);
    maxZ = Math.max(maxZ, z);
  }
  const xy = Math.max(maxX - minX, maxY - minY);
  const z = maxZ - minZ;
  if (!(xy > 1e-4) || !(z > 1e-4)) return 1;
  return clamp(xy / z, HAND_DEPTH_SCALE_MIN, HAND_DEPTH_SCALE_MAX);
}

export interface LegacyFallbackRig {
  readonly root: THREE.Object3D;
  readonly bones: Map<string, THREE.Bone>;
  readonly meshes: THREE.Mesh[];
  readonly highMaterials: Map<THREE.Mesh, THREE.Material>;
  readonly lowMaterials: Map<THREE.Mesh, THREE.Material>;
  readonly boneCount: number;
  update(frame: MotionFrame, opts: DancerUpdateOptions): { rootX: number; footLX: number; footLZ: number; footRX: number; footRZ: number };
  setQuality(profile: 'high' | 'low'): void;
  setWireframe(enabled: boolean): void;
  dispose(): void;
}

export async function loadLegacyFallbackRig(url: string, initialQuality: 'high' | 'low'): Promise<LegacyFallbackRig> {
  const loader = new GLTFLoader();
  const gltf = await loader.loadAsync(url);
  const root = gltf.scene;
  const bones = new Map<string, THREE.Bone>();
  const meshes: THREE.Mesh[] = [];
  const highMaterials = new Map<THREE.Mesh, THREE.Material>();
  const lowMaterials = new Map<THREE.Mesh, THREE.Material>();

  root.traverse((obj) => {
    if (obj instanceof THREE.Bone) {
      bones.set(obj.name, obj);
    }
    if (obj instanceof THREE.Mesh) {
      obj.frustumCulled = false;
      meshes.push(obj);
      const m = obj.material;
      if (m instanceof THREE.MeshStandardMaterial) {
        const isAlphaCard = m.name === 'HairCards' || m.name === 'EyelashCards';
        obj.castShadow = !isAlphaCard;
        obj.receiveShadow = !isAlphaCard;

        const lowMat = new THREE.MeshStandardMaterial({
          name: `${m.name}_low`,
          color: m.color.clone(),
          map: m.map,
          normalMap: m.normalMap,
          roughnessMap: m.roughnessMap,
          metalnessMap: m.metalnessMap,
          emissiveMap: m.emissiveMap,
          normalScale: m.normalScale.clone(),
          emissive: m.emissive.clone(),
          roughness: m.roughness,
          metalness: m.metalness,
          side: m.side,
          transparent: isAlphaCard ? true : m.transparent,
          depthWrite: isAlphaCard ? false : m.depthWrite,
          alphaTest: isAlphaCard ? 0.02 : m.alphaTest,
        });
        const highMat = new THREE.MeshPhysicalMaterial({
          name: m.name,
          color: m.color.clone(),
          map: m.map,
          normalMap: m.normalMap,
          roughnessMap: m.roughnessMap,
          metalnessMap: m.metalnessMap,
          emissiveMap: m.emissiveMap,
          normalScale: m.normalScale.clone(),
          emissive: m.emissive.clone(),
          roughness: m.roughness,
          metalness: m.metalness,
          side: m.side,
          transparent: isAlphaCard ? true : m.transparent,
          depthWrite: isAlphaCard ? false : m.depthWrite,
          alphaTest: isAlphaCard ? 0.02 : m.alphaTest,
          sheen: m.name === 'CrimsonSilk' ? 0.78 : m.name === 'SkinFace' || m.name === 'SkinBody' ? 0.24 : 0,
          sheenRoughness: m.name === 'CrimsonSilk' ? 0.42 : 0.68,
          sheenColor: new THREE.Color(m.name === 'CrimsonSilk' ? 0xff9aa8 : 0xffcfb4),
          clearcoat: m.name === 'Eye' ? 0.92 : m.name === 'SkinFace' || m.name === 'SkinBody' ? 0.04 : 0,
          clearcoatRoughness: m.name === 'Eye' ? 0.06 : 0.65,
        });
        highMaterials.set(obj, highMat);
        lowMaterials.set(obj, lowMat);
        obj.material = initialQuality === 'low' ? lowMat : highMat;
        m.dispose();
      }
    }
  });

  if (bones.size < 20) {
    throw new Error(`Fallback production GLB invalid (only ${bones.size} bones found)`);
  }

  let smoothedPoints: THREE.Vector3[] | null = null;
  let prevTargets: THREE.Vector3[] | null = null;
  let smoothedTravelX = 0;
  let prevTravelTarget = 0;
  let smoothedJumpY = 0;
  let prevJumpTarget = 0;
  let lastFrameT = 0;
  const footContact = { L: new FootContactSolver(), R: new FootContactSolver() };
  const prevHandNorm = { L: new THREE.Vector3(0, 0, 1), R: new THREE.Vector3(0, 0, 1) };
  const prevHandNormValid = { L: false, R: false };

  const tmpMatA = new THREE.Matrix4();
  const tmpMatB = new THREE.Matrix4();
  const tmpQuatA = new THREE.Quaternion();
  const tmpQuatB = new THREE.Quaternion();
  const tmpDir = new THREE.Vector3();
  const tmpRight = new THREE.Vector3();
  const tmpFwd = new THREE.Vector3();
  const tmpWorldPos = new THREE.Vector3();
  const tmpVecA = new THREE.Vector3();
  const tmpVecB = new THREE.Vector3();

  const setWorldQuat = (bone: THREE.Bone | undefined, qWorld: THREE.Quaternion) => {
    if (!bone) return;
    if (bone.parent) {
      bone.parent.updateWorldMatrix(true, false);
      bone.parent.getWorldQuaternion(tmpQuatA);
      bone.quaternion.copy(tmpQuatA).invert().multiply(qWorld);
    } else {
      bone.quaternion.copy(qWorld);
    }
    bone.updateWorldMatrix(false, false);
  };

  const aimLimb = (
    bone: THREE.Bone | undefined,
    rest: RestBasis,
    startPt: THREE.Vector3,
    endPt: THREE.Vector3,
    poleHint: THREE.Vector3,
  ) => {
    if (!bone) return;
    const dir = tmpDir.subVectors(endPt, startPt);
    if (dir.lengthSq() < 1e-6) return;
    dir.normalize();
    const side = tmpRight.crossVectors(poleHint, dir);
    if (side.lengthSq() < 1e-5) {
      side.crossVectors(UP, dir);
      if (side.lengthSq() < 1e-5) side.set(1, 0, 0);
    }
    side.normalize();
    const ortho = tmpFwd.crossVectors(dir, side).normalize();
    tmpMatA.makeBasis(side, dir, ortho);
    tmpMatB.multiplyMatrices(tmpMatA, rest.matInv);
    setWorldQuat(bone, tmpQuatB.setFromRotationMatrix(tmpMatB));
  };

  const solveLegIK = (
    hipPos: THREE.Vector3,
    ankleTarget: THREE.Vector3,
    poleDir: THREE.Vector3,
  ): { kneePos: THREE.Vector3; anklePos: THREE.Vector3 } => {
    const toAnkle = tmpVecA.subVectors(ankleTarget, hipPos);
    const rawLen = toAnkle.length();
    const minLen = Math.max(0.14, Math.abs(REST_THIGH_LEN - REST_SHIN_LEN) + 0.02);
    const maxLen = REST_THIGH_LEN + REST_SHIN_LEN - 0.004;
    const dist = clamp(rawLen, minLen, maxLen);
    const dir = rawLen > 1e-5 ? toAnkle.multiplyScalar(1 / rawLen).clone() : new THREE.Vector3(0, -1, 0);
    const cosA = clamp((REST_THIGH_LEN ** 2 + dist ** 2 - REST_SHIN_LEN ** 2) / (2 * REST_THIGH_LEN * dist), -1, 1);
    const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));
    const bendDir = poleDir.clone().addScaledVector(dir, -poleDir.dot(dir));
    if (bendDir.lengthSq() < 1e-5) bendDir.set(0, 0, 1).addScaledVector(dir, -dir.z);
    if (bendDir.lengthSq() > 1e-6) bendDir.normalize();
    const kneePos = hipPos.clone().addScaledVector(dir, REST_THIGH_LEN * cosA).addScaledVector(bendDir, REST_THIGH_LEN * sinA);
    const anklePos = hipPos.clone().addScaledVector(dir, dist);
    return { kneePos, anklePos };
  };

  const updateHands = (side: 'L' | 'R', rel: number[][] | null | undefined, handDepthScale: number | undefined) => {
    const handBone = bones.get(`hand_${side}`);
    const forearmBone = bones.get(`forearm_${side}`);
    if (!handBone || !forearmBone || !Array.isArray(rel) || rel.length < 21) return;
    const scale = Number.isFinite(Number(handDepthScale)) && Number(handDepthScale) > 0
      ? clamp(Number(handDepthScale), HAND_DEPTH_SCALE_MIN, HAND_DEPTH_SCALE_MAX)
      : fallbackHandDepthScale(rel);
    const worldPts = rel.map((p) =>
      new THREE.Vector3(
        (Number(p?.[0]) || 0) * TORSO_TO_METERS,
        -(Number(p?.[1]) || 0) * TORSO_TO_METERS,
        -clamp((Number(p?.[2]) || 0) * scale, -HAND_DEPTH_LIMIT, HAND_DEPTH_LIMIT) * TORSO_TO_METERS,
      ),
    );
    const palmFwd = worldPts[9]!.clone().sub(worldPts[0]!);
    const palmLat = side === 'L' ? worldPts[5]!.clone().sub(worldPts[17]!) : worldPts[17]!.clone().sub(worldPts[5]!);
    if (palmFwd.lengthSq() > 1e-6 && palmLat.lengthSq() > 1e-6) {
      palmFwd.normalize();
      const palmNorm = new THREE.Vector3().crossVectors(palmFwd, palmLat).normalize();
      if (prevHandNormValid[side] && palmNorm.dot(prevHandNorm[side]) < 0) palmNorm.negate();
      prevHandNorm[side].copy(palmNorm);
      prevHandNormValid[side] = true;
      const orthoLat = new THREE.Vector3().crossVectors(palmNorm, palmFwd).normalize();
      const rFwd = REST_BASIS[side === 'L' ? 'forearmL' : 'forearmR'].axis;
      const rLat = new THREE.Vector3().crossVectors(Z_AXIS, rFwd).normalize();
      tmpMatA.makeBasis(palmFwd, orthoLat, palmNorm);
      tmpMatB.makeBasis(rFwd, rLat, Z_AXIS);
      tmpMatB.multiplyMatrices(tmpMatA, tmpMatB.transpose());
      setWorldQuat(handBone, tmpQuatB.setFromRotationMatrix(tmpMatB));
    }
    for (const [fName, chain] of FINGER_CHAINS) {
      for (let seg = 0; seg < 3; seg += 1) {
        const bone = bones.get(`${fName}${seg + 1}_${side}`);
        if (!bone || !bone.parent) continue;
        const a = worldPts[chain[seg]!]!;
        const b = worldPts[chain[seg + 1]!]!;
        const dir = tmpDir.subVectors(b, a);
        if (dir.lengthSq() < 1e-7) continue;
        dir.normalize();
        const childBone = seg < 2 ? bones.get(`${fName}${seg + 2}_${side}`) : undefined;
        const restSegDir = (childBone ? childBone.position : bone.position).clone().normalize();
        bone.parent.updateWorldMatrix(true, false);
        bone.parent.getWorldQuaternion(tmpQuatA);
        const worldRestDir = restSegDir.applyQuaternion(tmpQuatA);
        tmpQuatB.setFromUnitVectors(worldRestDir.normalize(), dir);
        bone.getWorldQuaternion(tmpQuatA);
        setWorldQuat(bone, tmpQuatB.multiply(tmpQuatA));
      }
    }
  };

  return {
    root,
    bones,
    meshes,
    highMaterials,
    lowMaterials,
    boneCount: bones.size,
    update(frame, opts) {
      const pose = frame.pose_world;
      let ankleLX = 0.095;
      let ankleLZ = 0;
      let ankleRX = -0.095;
      let ankleRZ = 0;
      let rootX = 0;

      if (!Array.isArray(pose) || pose.length < 33) {
        return { rootX, footLX: ankleLX, footLZ: ankleLZ, footRX: ankleRX, footRZ: ankleRZ };
      }

      const raw: Array<[number, number, number]> = [];
      for (let i = 0; i < 33; i += 1) {
        const v = finiteVecTuple(pose[i]);
        if (!v) return { rootX, footLX: ankleLX, footLZ: ankleLZ, footRX: ankleRX, footRZ: ankleRZ };
        raw.push(v);
      }

      let footMaxY = -Infinity;
      for (const idx of FOOT_INDICES) {
        footMaxY = Math.max(footMaxY, raw[idx]![1]);
      }
      const frameT = Number(frame.t) || 0;
      const rawDelta = Math.abs(frameT - lastFrameT);
      const snap = !smoothedPoints || !Number.isFinite(rawDelta) || rawDelta > POSE_RESYNC_JUMP_S;
      const dtS = snap ? 0 : clamp(rawDelta, 0.001, 0.1);
      lastFrameT = frameT;

      const targetTravelX = clamp(Number(frame.travel_x) || 0, -1.5, 1.5);
      const targetJumpY = clamp(Number(frame.jump_y) || 0, -0.05, 0.9);
      if (snap || !smoothedPoints || !prevTargets) {
        smoothedPoints = raw.map(() => new THREE.Vector3());
        prevTargets = raw.map(() => new THREE.Vector3());
        smoothedTravelX = targetTravelX;
        smoothedJumpY = targetJumpY;
      } else {
        smoothedTravelX = smoothLinearStep(smoothedTravelX, prevTravelTarget, targetTravelX, dtS, POSE_SMOOTH_TAU_S);
        smoothedJumpY = smoothLinearStep(smoothedJumpY, prevJumpTarget, targetJumpY, dtS, POSE_SMOOTH_TAU_S);
      }
      prevTravelTarget = targetTravelX;
      prevJumpTarget = targetJumpY;

      const zSign = ((raw[2]![2] + raw[5]![2]) * 0.5) > ((raw[7]![2] + raw[8]![2]) * 0.5 + 0.03) ? 1 : -1;
      const lift = (footMaxY + targetJumpY) * TORSO_TO_METERS;
      const pts = smoothedPoints;
      const prevPts = prevTargets;
      for (let i = 0; i < 33; i += 1) {
        const p = raw[i]!;
        const tx = p[0] * TORSO_TO_METERS;
        const ty = Math.max(0.018, -p[1] * TORSO_TO_METERS + lift);
        const tz = clamp(p[2] * zSign, -1.6, 1.6) * TORSO_TO_METERS;
        const prev = prevPts[i]!;
        if (snap) pts[i]!.set(tx, ty, tz);
        else {
          pts[i]!.set(
            smoothLinearStep(pts[i]!.x, prev.x, tx, dtS, POSE_SMOOTH_TAU_S),
            smoothLinearStep(pts[i]!.y, prev.y, ty, dtS, POSE_SMOOTH_TAU_S),
            smoothLinearStep(pts[i]!.z, prev.z, tz, dtS, POSE_SMOOTH_TAU_S),
          );
        }
        prev.set(tx, ty, tz);
      }

      rootX = smoothedTravelX * TORSO_TO_METERS;
      root.position.x = rootX;

      const hipsBone = bones.get('hips');
      if (!hipsBone) return { rootX, footLX: ankleLX, footLZ: ankleLZ, footRX: ankleRX, footRZ: ankleRZ };

      const hipCenter = tmpVecA.copy(pts[23]!).add(pts[24]!).multiplyScalar(0.5);
      const chest = tmpVecB.copy(pts[11]!).add(pts[12]!).multiplyScalar(0.5);
      const spineUp = chest.clone().sub(hipCenter).normalize();
      const hipRight = pts[23]!.clone().sub(pts[24]!).normalize();
      const torsoRightRaw = pts[11]!.clone().sub(pts[12]!).normalize();
      const torsoFwd = new THREE.Vector3().crossVectors(torsoRightRaw, spineUp).normalize();
      const pelvisFwd = new THREE.Vector3().crossVectors(hipRight, spineUp).normalize();
      const pelvisRight = new THREE.Vector3().crossVectors(spineUp, pelvisFwd).normalize();
      const torsoRight = new THREE.Vector3().crossVectors(spineUp, torsoFwd).normalize();
      const breathe = opts.idlePhase ? Math.sin(opts.idlePhase * 1.4) * 0.005 : 0;

      hipsBone.position.set(hipCenter.x, hipCenter.y + breathe, hipCenter.z);
      tmpMatA.makeBasis(pelvisRight, spineUp, pelvisFwd);
      hipsBone.quaternion.setFromRotationMatrix(tmpMatA);
      hipsBone.updateWorldMatrix(false, true);

      const chestBone = bones.get('chest');
      if (chestBone) {
        tmpMatA.makeBasis(torsoRight, spineUp, torsoFwd);
        setWorldQuat(chestBone, tmpQuatB.setFromRotationMatrix(tmpMatA));
      }

      const earMid = pts[7]!.clone().add(pts[8]!).multiplyScalar(0.5);
      const eyeMid = pts[2]!.clone().add(pts[5]!).multiplyScalar(0.5);
      const rawFwd = eyeMid.sub(earMid);
      const headFwd = rawFwd.lengthSq() > 1e-4 ? rawFwd.normalize().lerp(torsoFwd, 0.38).normalize() : torsoFwd.clone();
      if (headFwd.dot(torsoFwd) < 0) headFwd.negate();
      headFwd.y = clamp(headFwd.y, -0.06, 0.08);
      headFwd.normalize();
      const rawEarR = pts[7]!.clone().sub(pts[8]!);
      const headRight = rawEarR.lengthSq() > 1e-4 ? rawEarR.normalize().lerp(torsoRight, 0.25).normalize() : torsoRight.clone();
      if (headRight.dot(torsoRight) < 0) headRight.negate();
      const headUp = new THREE.Vector3().crossVectors(headFwd, headRight).normalize();
      const headRightOrtho = new THREE.Vector3().crossVectors(headUp, headFwd).normalize();

      const neckBone = bones.get('neck');
      if (neckBone) {
        const neckDir = earMid.clone().sub(chest).normalize();
        const neckFwd = headFwd.clone().lerp(torsoFwd, 0.5).normalize();
        const neckRight = new THREE.Vector3().crossVectors(neckDir, neckFwd).normalize();
        const neckOrthoFwd = new THREE.Vector3().crossVectors(neckRight, neckDir).normalize();
        tmpMatA.makeBasis(neckRight, neckDir, neckOrthoFwd);
        setWorldQuat(neckBone, tmpQuatB.setFromRotationMatrix(tmpMatA));
      }

      const headBone = bones.get('head');
      if (headBone) {
        tmpMatA.makeBasis(headRightOrtho, headUp, headFwd);
        setWorldQuat(headBone, tmpQuatB.setFromRotationMatrix(tmpMatA));
      }

      for (const [side, sIdx, eIdx, wIdx, rel] of [
        ['L', 11, 13, 15, frame.left_hand_rel] as const,
        ['R', 12, 14, 16, frame.right_hand_rel] as const,
      ]) {
        const uVec = pts[eIdx]!.clone().sub(pts[sIdx]!);
        const fVec = pts[wIdx]!.clone().sub(pts[eIdx]!);
        const armPole = new THREE.Vector3().crossVectors(fVec, uVec);
        if (side === 'R') armPole.negate();
        if (armPole.lengthSq() < 1e-4) armPole.copy(torsoFwd);
        else armPole.lerp(torsoFwd, 0.35).normalize();

        aimLimb(bones.get(`upperArm_${side}`), REST_BASIS[side === 'L' ? 'upperArmL' : 'upperArmR'], pts[sIdx]!, pts[eIdx]!, armPole);
        aimLimb(bones.get(`forearm_${side}`), REST_BASIS[side === 'L' ? 'forearmL' : 'forearmR'], pts[eIdx]!, pts[wIdx]!, armPole);
        updateHands(side, rel, opts.handDepthScale);
      }

      const flRaw = Number(frame.foot_l_y);
      const frRaw = Number(frame.foot_r_y);
      const footHeights = {
        L: Number.isFinite(flRaw) ? flRaw : (pts[27]!.y <= pts[28]!.y + 0.03 ? 0.02 : 0.2),
        R: Number.isFinite(frRaw) ? frRaw : (pts[28]!.y <= pts[27]!.y + 0.03 ? 0.02 : 0.2),
      };

      for (const [side, hIdx, kIdx, aIdx, fIdx] of [
        ['L', 23, 25, 27, 31] as const,
        ['R', 24, 26, 28, 32] as const,
      ]) {
        const thighBone = bones.get(`thigh_${side}`);
        const shinBone = bones.get(`shin_${side}`);
        const footBone = bones.get(`foot_${side}`);
        const kneePole = new THREE.Vector3(pts[kIdx]!.x - pts[hIdx]!.x, 0, Math.max(0.18, pts[kIdx]!.z - pts[hIdx]!.z));
        if (kneePole.lengthSq() < 1e-4) kneePole.copy(pelvisFwd);
        else kneePole.normalize();

        if (thighBone) thighBone.getWorldPosition(tmpWorldPos);
        else tmpWorldPos.set(pts[hIdx]!.x + rootX, pts[hIdx]!.y, pts[hIdx]!.z);

        const ankleH = pts[aIdx]!.y;
        const contact = footContact[side].update({
          localX: pts[aIdx]!.x,
          localZ: pts[aIdx]!.z,
          rootX,
          heightTorso: footHeights[side],
          hipX: tmpWorldPos.x,
          hipY: tmpWorldPos.y,
          hipZ: tmpWorldPos.z,
          ankleY: ankleH,
          reachM: REST_THIGH_LEN + REST_SHIN_LEN,
          dtS: dtS || 1 / 60,
          snap,
        });
        const ankleTarget = new THREE.Vector3(contact.x - rootX, ankleH, contact.z);
        const hipLocal = new THREE.Vector3(tmpWorldPos.x - rootX, tmpWorldPos.y, tmpWorldPos.z);
        const ik = solveLegIK(hipLocal, ankleTarget, kneePole);
        aimLimb(thighBone, REST_BASIS[side === 'L' ? 'thighL' : 'thighR'], hipLocal, ik.kneePos, kneePole);
        aimLimb(shinBone, REST_BASIS[side === 'L' ? 'shinL' : 'shinR'], ik.kneePos, ik.anklePos, kneePole);

        if (footBone) {
          const fDir = pts[fIdx]!.clone().sub(pts[aIdx]!);
          if (fDir.lengthSq() > 1e-5) {
            fDir.normalize();
            if (contact.locked) {
              fDir.y = clamp(fDir.y, -0.32, 0.35);
              fDir.normalize();
            }
            const fSide = new THREE.Vector3().crossVectors(UP, fDir);
            if (fSide.lengthSq() < 1e-5) fSide.copy(pelvisRight);
            else fSide.normalize();
            const fUp = new THREE.Vector3().crossVectors(fDir, fSide).normalize();
            tmpMatA.makeBasis(fSide, fUp, fDir);
            setWorldQuat(footBone, tmpQuatB.setFromRotationMatrix(tmpMatA));
          }
        }
      }

      hipsBone.updateWorldMatrix(true, true);
      let minAnkleY = Infinity;
      const footL = bones.get('foot_L');
      const footR = bones.get('foot_R');
      if (footL) {
        footL.getWorldPosition(tmpWorldPos);
        minAnkleY = Math.min(minAnkleY, tmpWorldPos.y);
        ankleLX = tmpWorldPos.x;
        ankleLZ = tmpWorldPos.z;
      }
      if (footR) {
        footR.getWorldPosition(tmpWorldPos);
        minAnkleY = Math.min(minAnkleY, tmpWorldPos.y);
        ankleRX = tmpWorldPos.x;
        ankleRZ = tmpWorldPos.z;
      }
      if (Number.isFinite(minAnkleY)) {
        const desired = 0.068 + clamp(smoothedJumpY, 0, 0.8) * TORSO_TO_METERS;
        hipsBone.position.y += desired - minAnkleY;
        hipsBone.updateWorldMatrix(true, true);
      }

      return { rootX, footLX: ankleLX, footLZ: ankleLZ, footRX: ankleRX, footRZ: ankleRZ };
    },
    setQuality(profile) {
      for (const m of meshes) {
        const target = profile === 'low' ? lowMaterials.get(m) : highMaterials.get(m);
        if (target) m.material = target;
      }
    },
    setWireframe(enabled) {
      for (const map of [highMaterials, lowMaterials]) {
        for (const mat of map.values()) {
          if (mat instanceof THREE.MeshStandardMaterial) {
            mat.wireframe = enabled;
          }
        }
      }
    },
    dispose() {
      const disposedMats = new Set<THREE.Material>();
      const disposedTexs = new Set<THREE.Texture>();
      const disposeMatTex = (mat: THREE.Material | undefined) => {
        if (!mat || disposedMats.has(mat)) return;
        disposedMats.add(mat);
        if (mat instanceof THREE.MeshStandardMaterial) {
          for (const tex of [mat.map, mat.normalMap, mat.roughnessMap, mat.metalnessMap, mat.emissiveMap, mat.alphaMap]) {
            if (tex && !disposedTexs.has(tex)) {
              disposedTexs.add(tex);
              tex.dispose();
            }
          }
        }
        mat.dispose();
      };
      for (const m of meshes) {
        m.geometry.dispose();
        if (m instanceof THREE.SkinnedMesh) m.skeleton.dispose();
        disposeMatTex(highMaterials.get(m));
        disposeMatTex(lowMaterials.get(m));
      }
      bones.clear();
      meshes.length = 0;
      highMaterials.clear();
      lowMaterials.clear();
    },
  };
}
