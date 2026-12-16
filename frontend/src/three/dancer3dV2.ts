/**
 * Phase 3D Experimental Three.js 0.160.1 Character Engine for `nritya_dancer_v2.glb`.
 *
 * Drives the validated 75-bone Rigify `DEF-*` deform skeleton and 4 Axilla PSD morph
 * targets (`PSD_Axilla_Abduct_{L,R}`, `PSD_Axilla_Adduct_{L,R}`) via exact glTF
 * AnimationClips exported from Phase 3C.2 sequences, validation pose clips, and a
 * compatible `MotionFrame` landmark adapter for Studio fallback jobs.
 *
 * Loads `frontend/public/models/nritya_dancer_v2.glb`. On load failure (missing/corrupt
 * GLB, skeleton contract mismatch) automatically falls back to the 67-bone production
 * rig via `legacyFallback67`, preserving the existing `Dancer3DApi` contract.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader, type GLTF } from 'three/addons/loaders/GLTFLoader.js';
import type { DancerUpdateOptions, MotionFrame } from '@/lib/types';
import { FootContactSolver, POSE_SMOOTH_TAU_S, smoothingAlpha } from '@/three/contact';
import {
  buildAnimationClip,
  type ClipBundle,
  type ExtraPosesBundle,
} from '@/three/clipLoader';
import { loadLegacyFallbackRig, type LegacyFallbackRig } from '@/three/legacyFallback67';

import { LiveHumanRig } from './liveHumanRetarget';
import { minimumHandViewDistance } from './handsCamera';
export type StageFraming = 'full' | 'upper' | 'wide' | 'shoulder' | 'hands' | 'feet';
export type QualityProfile = 'high' | 'low';
export type ActiveRigMode = 'phase3c2-75' | 'nritya-human-75' | 'production-fallback-67';

export interface ValidationPoseSelection {
  source: 'embedded' | 'extra';
  frame: number;
  label?: string;
}

export interface GlbStructureReport {
  threeVersion: string;
  loadTimeMs: number;
  skinJointCount: number;
  uniqueSkeletonCount: number;
  roots: string[];
  helperBoneCount: number;
  inverseBindMatricesCount: number;
  ibmNaNCount: number;
  skinWeightSumMin: number;
  skinWeightSumMax: number;
  invalidWeightSums: number;
  maxInfluences: number;
  morphTargetsCount: number;
  morphTargetDictionary: Record<string, number>;
  meshObjectNames: string[];
  materials: string[];
  meshScale: [number, number, number];
  restBoundingBoxY: [number, number];
  restHeightM: number;
  embeddedClipNames: string[];
}

export interface PerfSnapshot {
  qualityProfile: QualityProfile;
  drawCalls: number;
  triangles: number;
  fpsEstimate: number;
  lastFrameMs: number;
  jsHeapMB: number | null;
  nanTransformCount: number;
}

export interface ParityProbeResult {
  bonesChecked: number;
  missingBones: string[];
  maxBoneErrMm: number;
  maxProbeVertErrMm: number;
  maxMorphErr: number;
  minVertexY: number;
  nanCount: number;
}

export interface RigProbe {
  bones: Record<string, [number, number, number]>;
  minFootY: number | null;
  morphs: Record<string, number>;
  clipTimeS: number | null;
}

export interface DancerUpdateOptionsWithSnap extends DancerUpdateOptions {
  snap?: boolean;
}

export interface LoadDancerOptions {
  liveUploadModel?: boolean;
  mount: HTMLElement;
  modelUrl?: string;
  fallbackModelUrl?: string;
  disableFallback?: boolean;
  qualityProfile?: QualityProfile;
  onContextLost?: () => void;
  onContextRestored?: () => void;
}

export interface LoadDancerResult {
  articulated: boolean;
  humanMesh: boolean;
  activeRigMode: ActiveRigMode;
  fallbackReason: string | null;
  structure: GlbStructureReport | null;
}

export interface Dancer3DApi {
  load(options: LoadDancerOptions): Promise<LoadDancerResult>;
  update(frame: MotionFrame, options?: DancerUpdateOptions): void;
  setActiveClip(bundle: ClipBundle | null, transitionS?: number): void;
  setClipTime(timeS: number, options?: DancerUpdateOptionsWithSnap): void;
  setValidationPose(
    source: 'embedded' | 'extra',
    frameIdx: number,
    extraBundle?: ExtraPosesBundle | null,
    fps?: number,
  ): void;
  clearValidationPose(): void;
  resize(width: number, height: number): void;
  setFraming(mode: StageFraming): void;
  resetOrbit(): void;
  setSkeletonVisible(visible: boolean): void;
  setWireframe(enabled: boolean): void;
  setQualityProfile(profile: QualityProfile): void;
  getQualityProfile(): QualityProfile;
  getActiveRigMode(): ActiveRigMode;
  getFallbackReason(): string | null;
  getMorphInfluences(): Record<string, number>;
  inspectStructure(): GlbStructureReport | null;
  getPerfSnapshot(): PerfSnapshot;
  registerRestProbes(restProbesGltf: Record<string, [number, number, number]>): Record<string, number>;
  evaluateBlenderParity(
    expectedBonesGltf: Record<string, [number, number, number]>,
    expectedProbesGltf: Record<string, [number, number, number]>,
    expectedPsd: Record<string, number>,
  ): ParityProbeResult;
  snapshot(): unknown;
  probeRig(): RigProbe;
  setVisible(visible: boolean): void;
  dispose(): void;
  resetHandContinuity(): void;
  isContextLost(): boolean;
  getCanvas(): HTMLCanvasElement | null;
  readonly ready: boolean;
}

const DEFAULT_MODEL_URL = '/models/nritya_dancer_v2.glb';
const DEFAULT_FALLBACK_MODEL_URL = '/models/natya_dancer_fallback.glb';
const TORSO_TO_METERS = 0.46;
const CROSSFADE_DEFAULT_S = 0.18;
const EXPECTED_BONE_COUNT = 75;
const EXPECTED_ROOT_NAME = 'DEF-spine';
const HELPER_PREFIXES = ['ORG-', 'MCH-', 'CTRL', 'WGT-'];

/** Raised when a newer load() supersedes this one; never treated as a load failure. */
class SupersededLoadError extends Error {
  constructor() {
    super('Superseded by a newer character load');
    this.name = 'SupersededLoadError';
  }
}

const FINGER_CHAINS: ReadonlyArray<readonly [string, readonly [number, number, number, number]]> = [
  ['thumb', [1, 2, 3, 4]],
  ['f_index', [5, 6, 7, 8]],
  ['f_middle', [9, 10, 11, 12]],
  ['f_ring', [13, 14, 15, 16]],
  ['f_pinky', [17, 18, 19, 20]],
];

interface StageFloor {
  group: THREE.Group;
  contactShadow: THREE.Mesh;
  beatRing: THREE.Mesh;
  pulseMat: THREE.MeshBasicMaterial;
  stampL: { mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial };
  stampR: { mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial };
}

interface ActiveTransition {
  prevAction: THREE.AnimationAction;
  nextAction: THREE.AnimationAction;
  elapsedS: number;
  durationS: number;
}

const tmpVecA = new THREE.Vector3();
const tmpVecB = new THREE.Vector3();
const tmpVecC = new THREE.Vector3();
const tmpQuatA = new THREE.Quaternion();
const registeredProbeIndices = new Map<string, number>();

let mountEl: HTMLElement | null = null;
let renderer: THREE.WebGLRenderer | null = null;
let scene: THREE.Scene | null = null;
let camera: THREE.PerspectiveCamera | null = null;
let orbit: OrbitControls | null = null;
let keyLight: THREE.DirectionalLight | null = null;
let rimLightRef: THREE.DirectionalLight | null = null;
let stageFloor: StageFloor | null = null;
let activeLoadToken = 0;
let contextLost = false;
let domContextLostHandler: ((ev: Event) => void) | null = null;
let domContextRestoredHandler: (() => void) | null = null;
let userOnContextLost: (() => void) | null = null;
let userOnContextRestored: (() => void) | null = null;

let modelRoot: THREE.Object3D | null = null;
let fallbackRig: LegacyFallbackRig | null = null;
let activeRigMode: ActiveRigMode = 'phase3c2-75';
let fallbackReason: string | null = null;
let skelHelper: THREE.SkeletonHelper | null = null;
let bodySkinnedMesh: THREE.SkinnedMesh | null = null;
let allMeshes: THREE.Mesh[] = [];
let allSkinnedMeshes: THREE.SkinnedMesh[] = [];
let uniqueSkeletons: THREE.Skeleton[] = [];
const highMaterialMap = new Map<THREE.Mesh, THREE.Material>();
const lowMaterialMap = new Map<THREE.Mesh, THREE.Material>();
const boneMap = new Map<string, THREE.Bone>();
const restLocalPos = new Map<string, THREE.Vector3>();
const restLocalQuat = new Map<string, THREE.Quaternion>();

let cachedSpineBone: THREE.Bone | null = null;
let cachedToeL: THREE.Bone | null = null;
let cachedToeR: THREE.Bone | null = null;
let hotCheckBones: THREE.Bone[] = [];

let mixer: THREE.AnimationMixer | null = null;
let embeddedActions: THREE.AnimationAction[] = [];
const clipActionCache = new Map<string, THREE.AnimationAction>();
let activeClipAction: THREE.AnimationAction | null = null;
let activeClipId: string | null = null;
let activeTransition: ActiveTransition | null = null;
let validationModeActive = false;
let currentFraming: StageFraming = 'full';
let handOrbitOverride = false;
const CLOSEUP_BONES=['DEF-hand.L','DEF-hand.R','DEF-f_index.03.L','DEF-f_index.03.R',
  'DEF-f_middle.03.L','DEF-f_middle.03.R','DEF-f_pinky.03.L','DEF-f_pinky.03.R',
  'DEF-thumb.03.L','DEF-thumb.03.R'];
let currentQuality: QualityProfile = 'high';
let structureReport: GlbStructureReport | null = null;
let wireframeEnabled = false;
let liveHumanRig: LiveHumanRig | null = null;
let isReady = false;

let lastClockS = 0;
let lastFrameRenderMs = 0;
let smoothedFps = 60;
let lastTickNowMs = 0;
let lastHeapPollMs = 0;
let cachedJsHeapMB: number | null = null;
let nanTransformCount = 0;
let prevFootLY = 0;
let prevFootRY = 0;
let stampPulseL = 0;
let stampPulseR = 0;
let smoothedCamX = 0;

const footContact = {
  L: new FootContactSolver(),
  R: new FootContactSolver(),
};

function clamp(value: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, value));
}

function getFiniteVec3(tuple: number[] | undefined): THREE.Vector3 | null {
  if (!tuple || tuple.length < 3) return null;
  const x = Number(tuple[0]);
  const y = Number(tuple[1]);
  const z = Number(tuple[2]);
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return null;
  return new THREE.Vector3(x, y, z);
}

/**
 * Compute deformed world-space vertex position including active PSD morph targets and
 * Linear Blend Skinning using Three.js 0.160.1 SkinnedMesh.getVertexPosition.
 */
function computeDeformedVertexWorld(
  mesh: THREE.SkinnedMesh,
  index: number,
  target: THREE.Vector3,
): THREE.Vector3 {
  mesh.getVertexPosition(index, target);
  target.applyMatrix4(mesh.matrixWorld);
  return target;
}

function resolveBone(rawName: string): THREE.Bone | undefined {
  return boneMap.get(rawName) ?? boneMap.get(THREE.PropertyBinding.sanitizeNodeName(rawName));
}

function updateUniqueSkeletons(): void {
  for (let i = 0; i < uniqueSkeletons.length; i += 1) {
    uniqueSkeletons[i]!.update();
  }
}

function verifyHotBonesNoNaN(): number {
  let count = 0;
  for (let i = 0; i < hotCheckBones.length; i += 1) {
    const elems = hotCheckBones[i]!.matrixWorld.elements;
    if (
      !Number.isFinite(elems[12]) ||
      !Number.isFinite(elems[13]) ||
      !Number.isFinite(elems[14]) ||
      !Number.isFinite(elems[0]) ||
      !Number.isFinite(elems[5]) ||
      !Number.isFinite(elems[10])
    ) {
      count += 1;
    }
  }
  nanTransformCount += count;
  return count;
}

function verifyAllBonesNoNaN(): number {
  let count = 0;
  for (const bone of boneMap.values()) {
    for (const v of bone.matrixWorld.elements) {
      if (!Number.isFinite(v)) count += 1;
    }
  }
  nanTransformCount += count;
  return count;
}

function buildFloor(): StageFloor {
  const group = new THREE.Group();

  const discGeo = new THREE.CircleGeometry(1.28, 64);
  discGeo.rotateX(-Math.PI / 2);
  const discMat = new THREE.MeshStandardMaterial({ color: 0x3b2116, roughness: 0.56, metalness: 0.08 });
  const discMesh = new THREE.Mesh(discGeo, discMat);
  discMesh.receiveShadow = true;
  group.add(discMesh);

  const ringGeo = new THREE.RingGeometry(0.86, 0.885, 64);
  ringGeo.rotateX(-Math.PI / 2);
  const ringMat = new THREE.MeshBasicMaterial({ color: 0xebb954, transparent: true, opacity: 0.34 });
  const ring = new THREE.Mesh(ringGeo, ringMat);
  ring.position.y = 0.0015;
  group.add(ring);

  const shadowGeo = new THREE.CircleGeometry(0.28, 32);
  shadowGeo.rotateX(-Math.PI / 2);
  const shadowMat = new THREE.MeshBasicMaterial({ color: 0x030408, transparent: true, opacity: 0.35 });
  const contactShadow = new THREE.Mesh(shadowGeo, shadowMat);
  contactShadow.position.y = 0.002;
  group.add(contactShadow);

  const pulseGeo = new THREE.RingGeometry(0.32, 0.35, 44);
  pulseGeo.rotateX(-Math.PI / 2);
  const pulseMat = new THREE.MeshBasicMaterial({ color: 0xe6785b, transparent: true, opacity: 0 });
  const beatRing = new THREE.Mesh(pulseGeo, pulseMat);
  beatRing.position.y = 0.003;
  group.add(beatRing);

  const makeFootRipple = () => {
    const g = new THREE.RingGeometry(0.055, 0.075, 24);
    g.rotateX(-Math.PI / 2);
    const m = new THREE.MeshBasicMaterial({ color: 0xf4cb72, transparent: true, opacity: 0 });
    const mesh = new THREE.Mesh(g, m);
    mesh.position.y = 0.004;
    group.add(mesh);
    return { mesh, mat: m };
  };

  return { group, contactShadow, beatRing, pulseMat, stampL: makeFootRipple(), stampR: makeFootRipple() };
}

function getCameraPreset(mode: StageFraming, aspect: number, offsetX = 0): { pos: [number, number, number]; target: [number, number, number] } {
  const aspectPad = Math.max(0, 1.08 - (aspect || 1)) * 0.85;
  switch (mode) {
    case 'upper':
      return { pos: [offsetX, 1.15, 2.15 + aspectPad * 0.55], target: [offsetX, 1.12, 0] };
    case 'wide':
      return { pos: [offsetX, 1.02, 3.6 + aspectPad], target: [offsetX, 0.82, 0] };
    case 'shoulder':
      return { pos: [offsetX + 0.32, 1.32, 1.02 + aspectPad * 0.2], target: [offsetX + 0.14, 1.24, 0] };
    case 'hands':
      return { pos: [offsetX, 1.19, 1.88 + aspectPad * 0.60], target: [offsetX, 1.19, 0] };
    case 'feet':
      return { pos: [offsetX + 0.35, 0.34, 1.18 + aspectPad * 0.2], target: [offsetX, 0.14, 0] };
    case 'full':
    default:
      return { pos: [offsetX, 1.04, 3.52 + aspectPad], target: [offsetX, 0.9, 0] };
  }
}

function applyFraming(mode: StageFraming, offsetX = 0, snapOrbit = true): void {
  currentFraming = mode;
  handOrbitOverride = false;
  if (!camera) return;
  const preset = getCameraPreset(mode, camera.aspect, offsetX);
  camera.position.set(preset.pos[0], preset.pos[1], preset.pos[2]);
  if (orbit && snapOrbit) {
    orbit.maxDistance=5.5;
    orbit.target.set(preset.target[0], preset.target[1], preset.target[2]);
    orbit.update();
  } else {
    camera.lookAt(preset.target[0], preset.target[1], preset.target[2]);
  }
}

function updateLiveHandFraming(dt: number, snap = false): void {
  if (!camera || !orbit || !liveHumanRig || currentFraming !== 'hands' || handOrbitOverride) return;
  const head=resolveBone('DEF-spine.006');
  const torso=resolveBone('DEF-spine.003');
  if (!head || !torso) return;
  const headPoint=head.getWorldPosition(new THREE.Vector3());
  const body=torso.getWorldPosition(new THREE.Vector3());
  const points=[headPoint.clone().add(new THREE.Vector3(0,.16,0))];
  for (const name of CLOSEUP_BONES) {
    const bone=resolveBone(name);
    if (bone) points.push(bone.getWorldPosition(new THREE.Vector3()));
  }
  const move=snap?1:smoothingAlpha(dt,.125);
  const x=THREE.MathUtils.lerp(orbit.target.x,body.x,move);
  const y=THREE.MathUtils.lerp(orbit.target.y,THREE.MathUtils.clamp(headPoint.y-.28,.93,1.27),move);
  const necessary=minimumHandViewDistance(points,x,y,camera.aspect,camera.fov);
  // Widen as soon as the silhouette needs it, close gradually to avoid a zoom pulse.
  const z=snap?necessary:Math.max(necessary,THREE.MathUtils.lerp(camera.position.z,necessary,smoothingAlpha(dt,.28)));
  orbit.maxDistance=Math.max(5.5,z+.2);
  orbit.target.set(x,y,0);
  camera.position.set(x,y,z);
  orbit.update();
}

function renderScene(): void {
  if (!renderer || !scene || !camera || contextLost) return;
  const t0 = performance.now();
  renderer.render(scene, camera);
  const t1 = performance.now();
  lastFrameRenderMs = t1 - t0;
  if (lastTickNowMs > 0) {
    const wallDt = t1 - lastTickNowMs;
    if (wallDt > 1 && wallDt < 500) {
      const instFps = 1000 / wallDt;
      smoothedFps = smoothedFps * 0.85 + instFps * 0.15;
    }
  }
  lastTickNowMs = t1;
}

function updateFloorEffects(opts: DancerUpdateOptions, dtS: number): void {
  if (!stageFloor) return;
  const spine = cachedSpineBone ?? resolveBone('DEF-spine');
  const toeL = cachedToeL ?? resolveBone('DEF-toe.L');
  const toeR = cachedToeR ?? resolveBone('DEF-toe.R');

  const rootPos = tmpVecA;
  if (spine) spine.getWorldPosition(rootPos);
  else rootPos.set(0, 0.85, 0);

  stageFloor.contactShadow.position.set(rootPos.x, 0.002, rootPos.z);
  stageFloor.beatRing.position.set(rootPos.x, 0.003, rootPos.z);

  const beatPulse = clamp(Number(opts.beatPulse) || 0, 0, 1);
  const onsetPulse = clamp(Number(opts.onsetPulse) || 0, 0, 1);
  const isSam = Boolean(opts.isSam);
  const activePulse = Math.max(beatPulse, onsetPulse * 0.7);
  const pulseScale = 1 + (1 - activePulse) * (isSam ? 1.15 : 0.78);
  stageFloor.beatRing.scale.set(pulseScale, 1, pulseScale);
  stageFloor.pulseMat.opacity = activePulse * (isSam ? 0.72 : 0.42);

  if (toeL) {
    toeL.getWorldPosition(tmpVecB);
    if (prevFootLY > 0.08 && tmpVecB.y <= 0.055) stampPulseL = 1;
    prevFootLY = tmpVecB.y;
    stageFloor.stampL.mesh.position.set(tmpVecB.x, 0.004, tmpVecB.z);
  }
  if (toeR) {
    toeR.getWorldPosition(tmpVecC);
    if (prevFootRY > 0.08 && tmpVecC.y <= 0.055) stampPulseR = 1;
    prevFootRY = tmpVecC.y;
    stageFloor.stampR.mesh.position.set(tmpVecC.x, 0.004, tmpVecC.z);
  }

  stampPulseL = Math.max(0, stampPulseL - dtS * 3.0);
  stampPulseR = Math.max(0, stampPulseR - dtS * 3.0);
  const sL = 1 + (1 - stampPulseL) * 1.4;
  const sR = 1 + (1 - stampPulseR) * 1.4;
  stageFloor.stampL.mesh.scale.set(sL, 1, sL);
  stageFloor.stampL.mat.opacity = stampPulseL * 0.65;
  stageFloor.stampR.mesh.scale.set(sR, 1, sR);
  stageFloor.stampR.mat.opacity = stampPulseR * 0.65;
}

function inspectLoadedModel(gltf: GLTF, loadTimeMs: number): GlbStructureReport {
  if (!modelRoot || !bodySkinnedMesh) {
    throw new Error('Phase 3C.2 GLB missing HumanBody_Production SkinnedMesh');
  }

  const skel = bodySkinnedMesh.skeleton;
  const geom = bodySkinnedMesh.geometry;
  const posAttr = geom.getAttribute('position');
  const wAttr = geom.getAttribute('skinWeight');

  let minWeightSum = 999;
  let maxWeightSum = -999;
  let invalidWeights = 0;
  let maxInfluences = 0;
  if (wAttr) {
    for (let i = 0; i < wAttr.count; i += 1) {
      const x = wAttr.getX(i);
      const y = wAttr.getY(i);
      const z = wAttr.getZ(i);
      const w = wAttr.getW(i);
      const s = x + y + z + w;
      minWeightSum = Math.min(minWeightSum, s);
      maxWeightSum = Math.max(maxWeightSum, s);
      if (Math.abs(s - 1.0) > 1e-3 || !Number.isFinite(s)) invalidWeights += 1;
      const influences = [x, y, z, w].filter((value) => Number.isFinite(value) && value > 1e-6).length;
      if (influences > maxInfluences) maxInfluences = influences;
    }
  }

  let ibmNaNCount = 0;
  for (const m of skel.boneInverses) {
    for (const v of m.elements) {
      if (!Number.isFinite(v)) ibmNaNCount += 1;
    }
  }

  let helperBoneCount = 0;
  const roots: string[] = [];
  for (const b of skel.bones) {
    if (HELPER_PREFIXES.some((pfx) => b.name.startsWith(pfx))) helperBoneCount += 1;
    const parent = b.parent;
    if (!parent || !('isBone' in parent && parent.isBone)) roots.push(b.name);
  }

  modelRoot.updateMatrixWorld(true);
  updateUniqueSkeletons();
  const box = new THREE.Box3();
  const vPos = new THREE.Vector3();
  for (let i = 0; i < posAttr.count; i += 1) {
    computeDeformedVertexWorld(bodySkinnedMesh, i, vPos);
    box.expandByPoint(vPos);
  }

  const matNames = new Set<string>();
  for (const m of allMeshes) {
    if (Array.isArray(m.material)) m.material.forEach((mat) => matNames.add(mat.name));
    else if (m.material) matNames.add(m.material.name);
  }

  const dict: Record<string, number> = {};
  if (bodySkinnedMesh.morphTargetDictionary) {
    for (const [k, v] of Object.entries(bodySkinnedMesh.morphTargetDictionary)) dict[k] = v;
  }

  return {
    threeVersion: THREE.REVISION,
    loadTimeMs: Number(loadTimeMs.toFixed(2)),
    skinJointCount: skel.bones.length,
    uniqueSkeletonCount: uniqueSkeletons.length,
    roots,
    helperBoneCount,
    inverseBindMatricesCount: skel.boneInverses.length,
    ibmNaNCount,
    skinWeightSumMin: Number(minWeightSum.toFixed(6)),
    skinWeightSumMax: Number(maxWeightSum.toFixed(6)),
    invalidWeightSums: invalidWeights,
    maxInfluences,
    morphTargetsCount: (bodySkinnedMesh.morphTargetInfluences ?? []).length,
    morphTargetDictionary: dict,
    meshObjectNames: allMeshes.map((m) => m.name).sort(),
    materials: [...matNames].sort(),
    meshScale: [
      Number(bodySkinnedMesh.scale.x.toFixed(4)),
      Number(bodySkinnedMesh.scale.y.toFixed(4)),
      Number(bodySkinnedMesh.scale.z.toFixed(4)),
    ],
    restBoundingBoxY: [Number(box.min.y.toFixed(4)), Number(box.max.y.toFixed(4))],
    restHeightM: Number((box.max.y - box.min.y).toFixed(4)),
    embeddedClipNames: gltf.animations.map((a) => a.name),
  };
}

function resetRigToRest(): void {
  for (const [name, bone] of boneMap.entries()) {
    const p = restLocalPos.get(name);
    const q = restLocalQuat.get(name);
    if (p) bone.position.copy(p);
    if (q) bone.quaternion.copy(q);
  }
  if (bodySkinnedMesh?.morphTargetInfluences) {
    bodySkinnedMesh.morphTargetInfluences.fill(0);
  }
}

function setBoneWorldQuaternion(bone: THREE.Bone | undefined, worldQuat: THREE.Quaternion): void {
  if (!bone || !bone.parent) return;
  bone.parent.updateWorldMatrix(true, false);
  bone.parent.getWorldQuaternion(tmpQuatA);
  bone.quaternion.copy(tmpQuatA.invert().multiply(worldQuat));
}

function aimLimbBone(boneName: string, startPt: THREE.Vector3, endPt: THREE.Vector3): void {
  const bone = resolveBone(boneName);
  const rq = bone ? restLocalQuat.get(bone.name) : undefined;
  if (!bone || !rq) return;
  const dir = tmpVecB.subVectors(endPt, startPt);
  if (dir.lengthSq() < 1e-6) return;
  dir.normalize();
  bone.quaternion.copy(rq);
  if (bone.parent) {
    bone.parent.updateWorldMatrix(true, false);
  }
  bone.updateWorldMatrix(false, false);
  const restWorldAxis = new THREE.Vector3(0, 1, 0).applyQuaternion(bone.getWorldQuaternion(tmpQuatA));
  const delta = new THREE.Quaternion().setFromUnitVectors(restWorldAxis.normalize(), dir);
  setBoneWorldQuaternion(bone, delta.multiply(tmpQuatA));
}

/**
 * Fallback Studio `MotionFrame` landmark adapter driving `DEF-*` hierarchy cleanly
 * whenever viewing Studio idle/backend landmark payloads instead of a baked Phase 3C.2 clip.
 */
function applyLandmarkFrameFallback(frame: MotionFrame, opts: DancerUpdateOptions): void {
  const pose = frame.pose_world;
  if (!Array.isArray(pose) || pose.length < 33 || !modelRoot) return;

  resetRigToRest();
  const pts: THREE.Vector3[] = [];
  for (let i = 0; i < 33; i += 1) {
    const raw = getFiniteVec3(pose[i]);
    if (!raw) return;
    pts.push(new THREE.Vector3(raw.x * TORSO_TO_METERS, -raw.y * TORSO_TO_METERS, -raw.z * TORSO_TO_METERS));
  }

  let lowestFootY = Infinity;
  for (const idx of [27, 28, 29, 30, 31, 32]) {
    lowestFootY = Math.min(lowestFootY, pts[idx]!.y);
  }
  const shiftY = Number.isFinite(lowestFootY) ? -lowestFootY : 0;
  for (const p of pts) p.y += shiftY;

  const hipMid = pts[23]!.clone().add(pts[24]!).multiplyScalar(0.5);
  const shoulderMid = pts[11]!.clone().add(pts[12]!).multiplyScalar(0.5);
  const travelX = clamp(Number(frame.travel_x) || 0, -1.5, 1.5);

  const spineBone = resolveBone('DEF-spine');
  const rpSpine = spineBone ? restLocalPos.get(spineBone.name) : undefined;
  if (spineBone && rpSpine) {
    spineBone.position.set(rpSpine.x + travelX, rpSpine.y + clamp((hipMid.y - 0.85) * 0.4, -0.35, 0.25), rpSpine.z);
  }

  const spineDir = shoulderMid.clone().sub(hipMid);
  if (spineDir.lengthSq() > 1e-5) {
    const spineUpper = resolveBone('DEF-spine.003');
    if (spineUpper) aimLimbBone('DEF-spine.003', hipMid, shoulderMid);
  }

  for (const [side, sIdx, eIdx, wIdx] of [
    ['L', 11, 13, 15] as const,
    ['R', 12, 14, 16] as const,
  ]) {
    aimLimbBone(`DEF-upper_arm.${side}`, pts[sIdx]!, pts[eIdx]!);
    aimLimbBone(`DEF-forearm.${side}`, pts[eIdx]!, pts[wIdx]!);
    const armVec = pts[eIdx]!.clone().sub(pts[sIdx]!).normalize();
    const abd = clamp((Math.acos(clamp(-armVec.y, -1, 1)) * 180 / Math.PI - 90) / 50, 0, 1);
    const dict = bodySkinnedMesh?.morphTargetDictionary;
    const inf = bodySkinnedMesh?.morphTargetInfluences;
    if (dict && inf) {
      const idxAbd = dict[`PSD_Axilla_Abduct_${side}`];
      if (idxAbd !== undefined) inf[idxAbd] = abd;
    }
  }

  const dtS = 1 / 60;
  for (const [side, hIdx, kIdx, aIdx] of [
    ['L', 23, 25, 27] as const,
    ['R', 24, 26, 28] as const,
  ]) {
    const fc = footContact[side].update({
      localX: pts[aIdx]!.x,
      localZ: pts[aIdx]!.z,
      rootX: travelX,
      heightTorso: Number(side === 'L' ? frame.foot_l_y : frame.foot_r_y) || 0,
      hipX: pts[hIdx]!.x + travelX,
      hipY: pts[hIdx]!.y,
      hipZ: pts[hIdx]!.z,
      ankleY: pts[aIdx]!.y,
      reachM: 0.78,
      dtS,
      snap: true,
    });
    const kTgt = new THREE.Vector3(pts[kIdx]!.x, pts[kIdx]!.y, pts[kIdx]!.z);
    const aTgt = new THREE.Vector3(fc.x - travelX, pts[aIdx]!.y, fc.z);
    aimLimbBone(`DEF-thigh.${side}`, pts[hIdx]!, kTgt);
    aimLimbBone(`DEF-shin.${side}`, kTgt, aTgt);
  }

  for (const [side, rel] of [
    ['L', frame.left_hand_rel] as const,
    ['R', frame.right_hand_rel] as const,
  ]) {
    if (!Array.isArray(rel) || rel.length < 21) continue;
    for (const [fName, chain] of FINGER_CHAINS) {
      for (let seg = 0; seg < 3; seg += 1) {
        const bName = `DEF-${fName}.0${seg + 1}.${side}`;
        const pA = getFiniteVec3(rel[chain[seg]!]);
        const pB = getFiniteVec3(rel[chain[seg + 1]!]);
        if (pA && pB) aimLimbBone(bName, pA, pB);
      }
    }
  }

  modelRoot.updateMatrixWorld(true);
  updateUniqueSkeletons();
  updateFloorEffects(opts, dtS);
}

function applyQualitySettings(profile: QualityProfile): void {
  currentQuality = profile;
  if (!renderer || !keyLight) return;

  const isLow = profile === 'low';
  const maxDpr = isLow ? 0.75 : 2;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, maxDpr));

  keyLight.castShadow = !isLow;
  if (rimLightRef) rimLightRef.visible = !isLow;
  renderer.shadowMap.autoUpdate = !isLow;
  if (!isLow) {
    const mapRes = 2048;
    if (keyLight.shadow.mapSize.width !== mapRes) {
      keyLight.shadow.mapSize.set(mapRes, mapRes);
      keyLight.shadow.map?.dispose();
      keyLight.shadow.map = null;
    }
    renderer.shadowMap.needsUpdate = true;
  }

  if (stageFloor) {
    const cMat = stageFloor.contactShadow.material;
    if (cMat instanceof THREE.MeshBasicMaterial) cMat.opacity = isLow ? 0.52 : 0.35;
  }

  if (activeRigMode === 'production-fallback-67' && fallbackRig) {
    fallbackRig.setQuality(profile);
  } else {
    for (let i = 0; i < allMeshes.length; i += 1) {
      const mesh = allMeshes[i]!;
      const mat = isLow ? lowMaterialMap.get(mesh) : highMaterialMap.get(mesh);
      if (mat) mesh.material = mat;
    }
  }
  renderScene();
}

function disposeMaterialWithTextures(mat: THREE.Material, disposedMats: Set<THREE.Material>, disposedTexs: Set<THREE.Texture>): void {
  if (disposedMats.has(mat)) return;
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
}

function disposeSceneMeshes(rootObj: THREE.Object3D): void {
  const mats = new Set<THREE.Material>();
  const texs = new Set<THREE.Texture>();
  rootObj.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      obj.geometry.dispose();
      const arr = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const m of arr) {
        if (m) disposeMaterialWithTextures(m, mats, texs);
      }
      if (obj instanceof THREE.SkinnedMesh) obj.skeleton.dispose();
    }
  });
}

function disposeExperimentalMeshData(): void {
  liveHumanRig = null;
  mixer?.stopAllAction();
  if (modelRoot && mixer) mixer.uncacheRoot(modelRoot);
  if (skelHelper && scene) scene.remove(skelHelper);
  skelHelper?.dispose();
  skelHelper = null;
  if (modelRoot && scene) scene.remove(modelRoot);
  const disposedMats = new Set<THREE.Material>();
  const disposedTexs = new Set<THREE.Texture>();
  for (const m of allMeshes) {
    m.geometry.dispose();
    const hm = highMaterialMap.get(m);
    const lm = lowMaterialMap.get(m);
    if (hm) disposeMaterialWithTextures(hm, disposedMats, disposedTexs);
    if (lm) disposeMaterialWithTextures(lm, disposedMats, disposedTexs);
    const orig = Array.isArray(m.material) ? m.material : [m.material];
    for (const om of orig) {
      if (om) disposeMaterialWithTextures(om, disposedMats, disposedTexs);
    }
  }
  for (const sk of uniqueSkeletons) sk.dispose();
  uniqueSkeletons = [];
  allMeshes = [];
  allSkinnedMeshes = [];
  highMaterialMap.clear();
  lowMaterialMap.clear();
  bodySkinnedMesh = null;
  modelRoot = null;
  cachedSpineBone = null;
  cachedToeL = null;
  cachedToeR = null;
  hotCheckBones = [];
  boneMap.clear();
  restLocalPos.clear();
  restLocalQuat.clear();
  embeddedActions = [];
  clipActionCache.clear();
  activeClipAction = null;
  mixer = null;
}

async function load(options: LoadDancerOptions): Promise<LoadDancerResult> {
  const {
    mount: nextMount,
    modelUrl = DEFAULT_MODEL_URL,
    fallbackModelUrl = DEFAULT_FALLBACK_MODEL_URL,
    disableFallback = false,
    qualityProfile = 'high',
    onContextLost,
    onContextRestored,
  } = options;
  if (!nextMount) throw new Error('Missing 3D stage mount');
  if (!window.WebGLRenderingContext) throw new Error('WebGL is not available in this browser');
  dispose();

  const loadToken = ++activeLoadToken;
  userOnContextLost = onContextLost ?? null;
  userOnContextRestored = onContextRestored ?? null;
  mountEl = nextMount;
  currentQuality = qualityProfile;
  activeRigMode = options.liveUploadModel ? 'nritya-human-75' : 'phase3c2-75';
  fallbackReason = null;
  contextLost = false;

  renderer = new THREE.WebGLRenderer({
    antialias: qualityProfile === 'high',
    alpha: false,
    powerPreference: qualityProfile === 'low' ? 'low-power' : 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, qualityProfile === 'low' ? 0.75 : 2));
  renderer.setClearColor(0x160c0f, 1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.06;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.autoUpdate = qualityProfile !== 'low';
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  domContextLostHandler = (ev: Event) => {
    ev.preventDefault();
    contextLost = true;
    userOnContextLost?.();
  };
  domContextRestoredHandler = () => {
    contextLost = false;
    renderScene();
    userOnContextRestored?.();
  };
  renderer.domElement.addEventListener('webglcontextlost', domContextLostHandler);
  renderer.domElement.addEventListener('webglcontextrestored', domContextRestoredHandler);
  mountEl.appendChild(renderer.domElement);

  scene = new THREE.Scene();
  scene.fog = new THREE.Fog(0x160c0f, 4.6, 9.5);

  camera = new THREE.PerspectiveCamera(34, 1, 0.05, 30);
  orbit = new OrbitControls(camera, renderer.domElement);
  orbit.enableDamping = true;
  orbit.dampingFactor = 0.08;
  orbit.minDistance = 0.65;
  orbit.maxDistance = 5.5;
  orbit.addEventListener('start',()=>{handOrbitOverride=true;});
  applyFraming('full', 0, true);

  scene.add(new THREE.HemisphereLight(0xfff1de, 0x3b1a1c, 1.35));
  keyLight = new THREE.DirectionalLight(0xffead2, 1.85);
  keyLight.position.set(1.8, 3.2, 2.5);
  keyLight.castShadow = qualityProfile !== 'low';
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.near = 0.5;
  keyLight.shadow.camera.far = 9.0;
  keyLight.shadow.camera.left = -1.5;
  keyLight.shadow.camera.right = 1.5;
  keyLight.shadow.camera.top = 2.1;
  keyLight.shadow.camera.bottom = -0.35;
  keyLight.shadow.bias = -0.0003;
  keyLight.shadow.normalBias = 0.018;
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(0xd2def5, 0.72);
  fillLight.position.set(-1.6, 1.6, 2.2);
  scene.add(fillLight);

  const rimLight = new THREE.DirectionalLight(0xf3c36a, 1.1);
  rimLight.position.set(-1.4, 2.1, -2.0);
  rimLight.visible = qualityProfile !== 'low';
  rimLightRef = rimLight;
  scene.add(rimLight);

  stageFloor = buildFloor();
  scene.add(stageFloor.group);

  const loader = new GLTFLoader();
  try {
    const tStart = performance.now();
    const gltf = await loader.loadAsync(modelUrl);
    if (loadToken !== activeLoadToken) {
      disposeSceneMeshes(gltf.scene);
      throw new SupersededLoadError();
    }
    const loadTimeMs = performance.now() - tStart;

    modelRoot = gltf.scene;
    const skelSet = new Set<THREE.Skeleton>();

    modelRoot.traverse((obj) => {
      if (obj instanceof THREE.Bone) {
        boneMap.set(obj.name, obj);
        restLocalPos.set(obj.name, obj.position.clone());
        restLocalQuat.set(obj.name, obj.quaternion.clone());
      }
      if (obj instanceof THREE.Mesh) {
        obj.frustumCulled = false;
        const isBody = obj.name.includes('HumanBody');
        obj.castShadow = isBody || Boolean(options.liveUploadModel);
        obj.receiveShadow = isBody || Boolean(options.liveUploadModel);
        allMeshes.push(obj);
        if (obj instanceof THREE.SkinnedMesh) {
          allSkinnedMeshes.push(obj);
          skelSet.add(obj.skeleton);
          if (isBody) bodySkinnedMesh = obj;
        }
        const mat = obj.material;
        if (mat instanceof THREE.MeshStandardMaterial) {
          const lowMat = new THREE.MeshStandardMaterial({
            name: `${mat.name}_low`,
            vertexColors: mat.vertexColors,
            map: mat.map,
            color: mat.color.clone(),
            roughness: mat.name === 'Phase3A_Anatomy_Neutral' ? 0.56 : mat.roughness,
            metalness: mat.metalness,
            wireframe: wireframeEnabled,
          });
          const highMat = new THREE.MeshPhysicalMaterial({
            name: mat.name,
            color: mat.color.clone(),
            vertexColors: mat.vertexColors,
            map: mat.map,
            normalMap: mat.normalMap,
            roughness: mat.name === 'Phase3A_Anatomy_Neutral' ? 0.52 : mat.roughness,
            metalness: mat.metalness,
            sheen: mat.name === 'Phase3A_Anatomy_Neutral' ? 0.16 : 0,
            sheenColor: new THREE.Color(0xffd2b8),
            sheenRoughness: 0.72,
            clearcoat: options.liveUploadModel ? 0.06 : mat.name === 'Eye_Realistic' ? 0.85 : 0.02,
            clearcoatRoughness: mat.name === 'Eye_Realistic' ? 0.08 : 0.65,
            wireframe: wireframeEnabled,
          });
          highMaterialMap.set(obj, highMat);
          lowMaterialMap.set(obj, lowMat);
          obj.material = qualityProfile === 'low' ? lowMat : highMat;
          mat.dispose();
        }
      }
    });

    uniqueSkeletons = [...skelSet];
    cachedSpineBone = resolveBone('DEF-spine') ?? null;
    cachedToeL = resolveBone('DEF-toe.L') ?? null;
    cachedToeR = resolveBone('DEF-toe.R') ?? null;
    hotCheckBones = [
      cachedSpineBone,
      resolveBone('DEF-spine.006') ?? null,
      resolveBone('DEF-hand.L') ?? null,
      resolveBone('DEF-hand.R') ?? null,
      resolveBone('DEF-foot.L') ?? null,
      resolveBone('DEF-foot.R') ?? null,
    ].filter((b): b is THREE.Bone => b !== null);

    scene.add(modelRoot);

    skelHelper = new THREE.SkeletonHelper(modelRoot);
    skelHelper.visible = false;
    scene.add(skelHelper);

    structureReport = inspectLoadedModel(gltf, loadTimeMs);
    if (structureReport.skinJointCount !== EXPECTED_BONE_COUNT) {
      throw new Error(`Expected ${EXPECTED_BONE_COUNT} deform bones, found ${structureReport.skinJointCount}`);
    }
    if (structureReport.helperBoneCount > 0) {
      throw new Error(`Unexpected helper bones leaked into deform skeleton (${structureReport.helperBoneCount})`);
    }
    if (!structureReport.roots.includes(EXPECTED_ROOT_NAME)) {
      throw new Error(`Missing expected root bone ${EXPECTED_ROOT_NAME}`);
    }
    if (structureReport.ibmNaNCount > 0 || structureReport.invalidWeightSums > 0) {
      throw new Error('GLB skeleton failed IBM or weight-sum validation');
    }

    if (options.liveUploadModel) liveHumanRig = new LiveHumanRig(resolveBone, allSkinnedMeshes);
    mixer = new THREE.AnimationMixer(modelRoot);
    embeddedActions = gltf.animations.map((clip) => {
      const act = mixer!.clipAction(clip);
      act.setLoop(THREE.LoopRepeat, Infinity);
      act.enabled = true;
      return act;
    });

    isReady = true;
    applyQualitySettings(qualityProfile);
    resetRigToRest();
    mountEl.classList.add('is-active');
    renderScene();
    return {
      articulated: true,
      humanMesh: Boolean(bodySkinnedMesh),
      activeRigMode,
      fallbackReason: null,
      structure: structureReport,
    };
  } catch (err) {
    if (err instanceof SupersededLoadError) throw err;
    const reason = err instanceof Error ? err.message : 'Experimental Phase 3C.2 GLB failed to load';
    disposeExperimentalMeshData();
    if (disableFallback) {
      throw err;
    }
    console.warn('[Phase3E Fallback] Experimental GLB failed, switching to production fallback rig:', reason);
    const nextFallback = await loadLegacyFallbackRig(fallbackModelUrl, qualityProfile);
    if (loadToken !== activeLoadToken) {
      nextFallback.dispose();
      throw new SupersededLoadError();
    }
    fallbackRig = nextFallback;
    activeRigMode = 'production-fallback-67';
    fallbackReason = reason;
    scene.add(fallbackRig.root);
    skelHelper = new THREE.SkeletonHelper(fallbackRig.root);
    skelHelper.visible = false;
    scene.add(skelHelper);
    isReady = true;
    applyQualitySettings(qualityProfile);
    mountEl.classList.add('is-active');
    renderScene();
    return {
      articulated: true,
      humanMesh: true,
      activeRigMode,
      fallbackReason,
      structure: null,
    };
  }
}

function setActiveClip(bundle: ClipBundle | null, transitionS = CROSSFADE_DEFAULT_S): void {
  if (!isReady) return;
  if (activeRigMode === 'production-fallback-67') {
    activeClipAction = null;
    activeClipId = bundle?.clip_id ?? null;
    activeTransition = null;
    return;
  }
  if (!mixer) return;
  validationModeActive = false;

  for (const act of embeddedActions) {
    act.stop();
    act.enabled = false;
  }

  if (!bundle) {
    if (activeClipAction) activeClipAction.stop();
    activeClipAction = null;
    activeClipId = null;
    activeTransition = null;
    resetRigToRest();
    renderScene();
    return;
  }

  let action = clipActionCache.get(bundle.clip_id);
  if (!action) {
    const clip = buildAnimationClip(bundle.clip_id, bundle.tracks, bundle.duration_s);
    action = mixer.clipAction(clip);
    action.setLoop(THREE.LoopRepeat, Infinity);
    clipActionCache.set(bundle.clip_id, action);
  }

  if (activeTransition && activeTransition.prevAction !== action) {
    activeTransition.prevAction.stop();
    activeTransition.prevAction.enabled = false;
    activeTransition = null;
  }

  const prev = activeClipAction;
  if (prev && prev !== action && transitionS > 0.01) {
    action.reset();
    action.time = 0;
    action.enabled = true;
    action.setEffectiveTimeScale(1);
    action.setEffectiveWeight(0);
    action.play();
    activeTransition = { prevAction: prev, nextAction: action, elapsedS: 0, durationS: transitionS };
  } else {
    if (prev && prev !== action) {
      prev.stop();
      prev.enabled = false;
    }
    activeTransition = null;
    action.reset();
    action.time = 0;
    action.enabled = true;
    action.setEffectiveWeight(1);
    action.play();
  }

  activeClipAction = action;
  activeClipId = bundle.clip_id;
}

function setClipTime(timeS: number, options: DancerUpdateOptionsWithSnap = {}): void {
  if (!isReady || !mixer || !modelRoot || !activeClipAction) return;
  validationModeActive = false;

  const rawDt = Number.isFinite(timeS - lastClockS) ? Math.abs(timeS - lastClockS) : 0;
  const isJumpOrSeek = options.snap === true || rawDt > 0.18;
  const dtS = isJumpOrSeek ? 0 : clamp(rawDt, 0.001, 0.08);
  lastClockS = timeS;

  const clipDur = activeClipAction.getClip().duration;
  const clampedT = Number.isFinite(timeS) ? clamp(timeS, 0, Math.max(0, clipDur)) : 0;

  if (activeTransition) {
    if (isJumpOrSeek || activeTransition.durationS <= 0.01) {
      activeTransition.prevAction.stop();
      activeTransition.prevAction.enabled = false;
      activeTransition.nextAction.setEffectiveWeight(1);
      activeTransition = null;
    } else {
      activeTransition.elapsedS += dtS;
      const u = clamp(activeTransition.elapsedS / Math.max(0.01, activeTransition.durationS), 0, 1);
      const s = u * u * (3 - 2 * u);
      activeTransition.prevAction.setEffectiveWeight(1 - s);
      activeTransition.nextAction.setEffectiveWeight(s);
      if (u >= 1) {
        activeTransition.prevAction.stop();
        activeTransition.prevAction.enabled = false;
        activeTransition.nextAction.setEffectiveWeight(1);
        activeTransition = null;
      }
    }
  } else {
    activeClipAction.setEffectiveWeight(1);
  }

  activeClipAction.time = clampedT;
  mixer.update(0);
  modelRoot.updateMatrixWorld(true);
  updateUniqueSkeletons();
  verifyHotBonesNoNaN();
  updateFloorEffects(options, dtS);

  const spine = cachedSpineBone;
  if (spine && (currentFraming === 'full' || currentFraming === 'wide')) {
    const camAlpha = smoothingAlpha(dtS || 1 / 60, POSE_SMOOTH_TAU_S * 12);
    const rx = spine.position.x;
    smoothedCamX += (rx * 0.28 - smoothedCamX) * camAlpha;
  }
  renderScene();
}

function setValidationPose(
  source: 'embedded' | 'extra',
  frameIdx: number,
  extraBundle: ExtraPosesBundle | null = null,
  fps = 24,
): void {
  if (!isReady || !mixer || !modelRoot) return;
  validationModeActive = true;
  activeTransition = null;

  if (activeClipAction) {
    activeClipAction.stop();
    activeClipAction.enabled = false;
  }

  if (source === 'extra' && extraBundle) {
    const key = '__phase3d_extra_poses__';
    let extraAction = clipActionCache.get(key);
    if (!extraAction) {
      const clip = buildAnimationClip(key, extraBundle.tracks);
      extraAction = mixer.clipAction(clip);
      clipActionCache.set(key, extraAction);
    }
    for (const act of embeddedActions) {
      act.stop();
      act.enabled = false;
    }
    extraAction.enabled = true;
    extraAction.setEffectiveWeight(1);
    extraAction.play();
    extraAction.time = frameIdx / extraBundle.fps;
  } else {
    const extraAct = clipActionCache.get('__phase3d_extra_poses__');
    if (extraAct) {
      extraAct.stop();
      extraAct.enabled = false;
    }
    for (const act of embeddedActions) {
      act.enabled = true;
      act.setEffectiveWeight(1);
      act.play();
      act.time = frameIdx / fps;
    }
  }

  mixer.update(0);
  modelRoot.updateMatrixWorld(true);
  updateUniqueSkeletons();
  verifyAllBonesNoNaN();
  updateFloorEffects({}, 0);
  renderScene();
}

function clearValidationPose(): void {
  validationModeActive = false;
  for (const act of embeddedActions) {
    act.stop();
    act.enabled = false;
  }
  const extraAct = clipActionCache.get('__phase3d_extra_poses__');
  if (extraAct) {
    extraAct.stop();
    extraAct.enabled = false;
  }
}

function update(frame: MotionFrame, options: DancerUpdateOptions = {}): void {
  if (!isReady) return;
  if (activeRigMode === 'production-fallback-67' && fallbackRig) {
    const res = fallbackRig.update(frame, options);
    if (stageFloor) {
      stageFloor.contactShadow.position.x = res.rootX;
      stageFloor.beatRing.position.x = res.rootX;
      const beatPulse = clamp(Number(options.beatPulse) || 0, 0, 1);
      const pulseScale = 1 + (1 - beatPulse) * (options.isSam ? 1.15 : 0.78);
      stageFloor.beatRing.scale.set(pulseScale, 1, pulseScale);
      stageFloor.pulseMat.opacity = beatPulse * (options.isSam ? 0.72 : 0.42);
    }
    renderScene();
    return;
  }
  if (validationModeActive) return;
  if (activeClipAction && activeClipId) {
    setClipTime(Number(frame.t) || 0, options);
    return;
  }
    if (liveHumanRig) {
      const dt = liveHumanRig.update(frame, options);
      lastClockS = Number(options.clockS ?? frame.t) || 0;
      if (dt !== null) {
        modelRoot?.updateMatrixWorld(true);
        updateUniqueSkeletons();
        updateFloorEffects(options, dt);
        updateLiveHandFraming(dt,options.snap===true);
      }
    } else {
      applyLandmarkFrameFallback(frame, options);
    }
  verifyHotBonesNoNaN();
  renderScene();
}

function registerRestProbes(
  restProbesGltf: Record<string, [number, number, number]>,
): Record<string, number> {
  if (!modelRoot || !bodySkinnedMesh || !mixer) {
    throw new Error('Model is not loaded');
  }
  const prevClips: Array<{ act: THREE.AnimationAction; time: number; w: number; enabled: boolean }> = [];
  for (const act of [...embeddedActions, ...clipActionCache.values()]) {
    prevClips.push({ act, time: act.time, w: act.getEffectiveWeight(), enabled: act.enabled });
    act.stop();
    act.enabled = false;
  }
  resetRigToRest();
  for (const act of embeddedActions) {
    act.enabled = true;
    act.setEffectiveWeight(1);
    act.play();
    act.time = 0;
  }
  mixer.update(0);
  modelRoot.updateMatrixWorld(true);
  updateUniqueSkeletons();

  const posAttr = bodySkinnedMesh.geometry.getAttribute('position');
  const meshPos = new THREE.Vector3();
  const mapped: Record<string, number> = {};
  registeredProbeIndices.clear();
  for (const [pname, pt] of Object.entries(restProbesGltf)) {
    tmpVecB.set(pt[0], pt[1], pt[2]);
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < posAttr.count; i += 1) {
      computeDeformedVertexWorld(bodySkinnedMesh, i, meshPos);
      const d = meshPos.distanceTo(tmpVecB);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    registeredProbeIndices.set(pname, bestIdx);
    mapped[pname] = Number((bestDist * 1000).toFixed(4));
  }

  for (const act of embeddedActions) {
    act.stop();
    act.enabled = false;
  }
  for (const prev of prevClips) {
    prev.act.enabled = prev.enabled;
    prev.act.setEffectiveWeight(prev.w);
    if (prev.enabled) prev.act.play();
    prev.act.time = prev.time;
  }
  mixer.update(0);
  modelRoot.updateMatrixWorld(true);
  updateUniqueSkeletons();
  return mapped;
}

function evaluateBlenderParity(
  expectedBonesGltf: Record<string, [number, number, number]>,
  expectedProbesGltf: Record<string, [number, number, number]>,
  expectedPsd: Record<string, number>,
): ParityProbeResult {
  if (!modelRoot || !bodySkinnedMesh) {
    throw new Error('Model is not loaded');
  }
  modelRoot.updateMatrixWorld(true);
  updateUniqueSkeletons();
  verifyAllBonesNoNaN();

  let maxBoneErrMm = 0;
  let bonesChecked = 0;
  const missingBones: string[] = [];
  const wb = new THREE.Vector3();
  for (const [bName, expPos] of Object.entries(expectedBonesGltf)) {
    const bone = resolveBone(bName);
    if (!bone) {
      missingBones.push(bName);
      continue;
    }
    bonesChecked += 1;
    bone.getWorldPosition(wb);
    const errMm = wb.distanceTo(tmpVecA.set(expPos[0], expPos[1], expPos[2])) * 1000;
    maxBoneErrMm = Math.max(maxBoneErrMm, errMm);
  }
  if (missingBones.length > 0) {
    throw new Error(`Parity check failed: missing bones (${missingBones.join(', ')})`);
  }

  const posAttr = bodySkinnedMesh.geometry.getAttribute('position');
  let maxProbeVertErrMm = 0;
  let minVertexY = Infinity;
  const savedInf = [...(bodySkinnedMesh.morphTargetInfluences ?? [])];
  const meshPos = new THREE.Vector3();

  for (let i = 0; i < posAttr.count; i += 1) {
    computeDeformedVertexWorld(bodySkinnedMesh, i, meshPos);
    if (meshPos.y < minVertexY) minVertexY = meshPos.y;
  }

  for (const [pname, expPt] of Object.entries(expectedProbesGltf)) {
    tmpVecB.set(expPt[0], expPt[1], expPt[2]);
    const exactIdx = registeredProbeIndices.get(pname);
    if (exactIdx !== undefined) {
      computeDeformedVertexWorld(bodySkinnedMesh, exactIdx, meshPos);
      maxProbeVertErrMm = Math.max(maxProbeVertErrMm, meshPos.distanceTo(tmpVecB) * 1000);
    } else {
      let bestMm = Infinity;
      for (let i = 0; i < posAttr.count; i += 1) {
        computeDeformedVertexWorld(bodySkinnedMesh, i, meshPos);
        const d = meshPos.distanceTo(tmpVecB) * 1000;
        if (d < bestMm) bestMm = d;
      }
      maxProbeVertErrMm = Math.max(maxProbeVertErrMm, bestMm);
    }
  }

  if (bodySkinnedMesh.morphTargetInfluences) {
    for (let i = 0; i < savedInf.length; i += 1) {
      bodySkinnedMesh.morphTargetInfluences[i] = savedInf[i] ?? 0;
    }
  }

  let maxMorphErr = 0;
  const dict = bodySkinnedMesh.morphTargetDictionary;
  const inf = bodySkinnedMesh.morphTargetInfluences;
  if (dict && inf) {
    for (const [k, expW] of Object.entries(expectedPsd)) {
      const idx = dict[k];
      if (idx !== undefined) {
        maxMorphErr = Math.max(maxMorphErr, Math.abs((inf[idx] ?? 0) - expW));
      }
    }
  }

  return {
    bonesChecked,
    missingBones,
    maxBoneErrMm: Number(maxBoneErrMm.toFixed(4)),
    maxProbeVertErrMm: Number(maxProbeVertErrMm.toFixed(4)),
    maxMorphErr: Number(maxMorphErr.toFixed(5)),
    minVertexY: Number(minVertexY.toFixed(5)),
    nanCount: nanTransformCount,
  };
}

function getMorphInfluences(): Record<string, number> {
  const out: Record<string, number> = {};
  const dict = bodySkinnedMesh?.morphTargetDictionary;
  const inf = bodySkinnedMesh?.morphTargetInfluences;
  if (dict && inf) {
    for (const [k, idx] of Object.entries(dict)) {
      out[k] = Number((inf[idx] ?? 0).toFixed(4));
    }
  }
  return out;
}

function resize(width: number, height: number): void {
  if (!renderer || !camera) return;
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, currentQuality === 'low' ? 0.75 : 2));
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  updateLiveHandFraming(0,true);
  if (isReady) renderScene();
}

function setFraming(mode: StageFraming): void {
  applyFraming(mode, smoothedCamX, true);
  updateLiveHandFraming(0,true);
  if (isReady) renderScene();
}

function resetOrbit(): void {
  applyFraming(currentFraming, smoothedCamX, true);
  updateLiveHandFraming(0,true);
  if (isReady) renderScene();
}

/**
 * Diagnostics-only orbit rotation used by the Phase 3G audit harness.
 * Not part of the production Dancer3DApi surface.
 */
function rotateOrbitForAudit(deltaDeg: number): boolean {
  if (!orbit || !camera) return false;
  const offset = new THREE.Vector3().subVectors(camera.position, orbit.target);
  const spherical = new THREE.Spherical().setFromVector3(offset);
  spherical.theta += THREE.MathUtils.degToRad(deltaDeg);
  spherical.phi = THREE.MathUtils.clamp(spherical.phi, 0.25, Math.PI - 0.25);
  offset.setFromSpherical(spherical);
  camera.position.copy(orbit.target).add(offset);
  camera.lookAt(orbit.target);
  orbit.update();
  if (isReady) renderScene();
  return true;
}

function setSkeletonVisible(visible: boolean): void {
  if (skelHelper) skelHelper.visible = visible;
  if (isReady) renderScene();
}

function setWireframe(enabled: boolean): void {
  wireframeEnabled = enabled;
  if (activeRigMode === 'production-fallback-67' && fallbackRig) {
    fallbackRig.setWireframe(enabled);
  } else {
    for (const mat of highMaterialMap.values()) {
      if (mat instanceof THREE.MeshStandardMaterial) mat.wireframe = enabled;
    }
    for (const mat of lowMaterialMap.values()) {
      if (mat instanceof THREE.MeshStandardMaterial) mat.wireframe = enabled;
    }
  }
  if (isReady) renderScene();
}

function getPerfSnapshot(): PerfSnapshot {
  const info = renderer?.info;
  const nowMs = performance.now();
  if (nowMs - lastHeapPollMs >= 500 || cachedJsHeapMB === null) {
    lastHeapPollMs = nowMs;
    const mem = (performance as Performance & { memory?: { usedJSHeapSize: number } }).memory;
    cachedJsHeapMB = mem ? Number((mem.usedJSHeapSize / (1024 * 1024)).toFixed(2)) : null;
  }
  return {
    qualityProfile: currentQuality,
    drawCalls: info?.render.calls ?? 0,
    triangles: info?.render.triangles ?? 0,
    fpsEstimate: Number(smoothedFps.toFixed(1)),
    lastFrameMs: Number(lastFrameRenderMs.toFixed(3)),
    jsHeapMB: cachedJsHeapMB,
    nanTransformCount,
  };
}

function snapshot(): unknown {
  if (!isReady) return null;
  const spine = cachedSpineBone ?? fallbackRig?.bones.get('hips') ?? null;
  const rootPos = new THREE.Vector3();
  if (spine) spine.getWorldPosition(rootPos);
  return {
    ready: isReady,
    activeRigMode,
    fallbackReason,
    activeClipId,
    validationModeActive,
    clipTimeS: activeClipAction ? Number(activeClipAction.time.toFixed(4)) : null,
    clipDurationS: activeClipAction ? Number(activeClipAction.getClip().duration.toFixed(4)) : null,
    masterClockS: Number(lastClockS.toFixed(4)),
    root: [rootPos.x, rootPos.y, rootPos.z].map((n) => Number(n.toFixed(4))),
    morphs: getMorphInfluences(),
    liveRetarget: liveHumanRig?.diagnostics ?? null,
    structure: structureReport,
    perf: getPerfSnapshot(),
  };
}

function probeRig(): RigProbe {
  const names = [
    'DEF-spine',
    'DEF-hand.L',
    'DEF-hand.R',
    'DEF-foot.L',
    'DEF-foot.R',
    'DEF-toe.L',
    'DEF-toe.R',
  ];
  const bones: Record<string, [number, number, number]> = {};
  let minFootY = Infinity;
  if (activeRigMode === 'production-fallback-67' && fallbackRig) {
    for (const [key, fallbackName] of [
      ['DEF-hand.L', 'hand_L'],
      ['DEF-hand.R', 'hand_R'],
      ['DEF-foot.L', 'foot_L'],
      ['DEF-foot.R', 'foot_R'],
      ['DEF-toe.L', 'foot_L'],
      ['DEF-toe.R', 'foot_R'],
    ] as const) {
      const bone = fallbackRig.bones.get(fallbackName);
      if (!bone) continue;
      bone.getWorldPosition(tmpVecC);
      bones[key] = [Number(tmpVecC.x.toFixed(4)), Number(tmpVecC.y.toFixed(4)), Number(tmpVecC.z.toFixed(4))];
      if (key.startsWith('DEF-foot')) minFootY = Math.min(minFootY, tmpVecC.y);
    }
  } else {
    for (const name of names) {
      const bone = resolveBone(name);
      if (!bone) continue;
      bone.getWorldPosition(tmpVecC);
      bones[name] = [Number(tmpVecC.x.toFixed(4)), Number(tmpVecC.y.toFixed(4)), Number(tmpVecC.z.toFixed(4))];
      if (name.startsWith('DEF-foot') || name.startsWith('DEF-toe')) {
        minFootY = Math.min(minFootY, tmpVecC.y);
      }
    }
  }
  return {
    bones,
    minFootY: Number.isFinite(minFootY) ? Number(minFootY.toFixed(4)) : null,
    morphs: getMorphInfluences(),
    clipTimeS: activeClipAction ? Number(activeClipAction.time.toFixed(4)) : null,
  };
}

function setVisible(active: boolean): void {
  if (mountEl) mountEl.style.visibility = active ? 'visible' : 'hidden';
}

function resetHandContinuity(): void {
  liveHumanRig?.reset();
  footContact.L.reset();
  footContact.R.reset();
}

function dispose(): void {
  activeLoadToken += 1;
  contextLost = false;
  isReady = false;
  activeTransition = null;
  activeClipAction = null;
  activeClipId = null;
  validationModeActive = false;
  fallbackRig?.dispose();
  fallbackRig = null;
  disposeExperimentalMeshData();
  activeRigMode = 'phase3c2-75';
  fallbackReason = null;
  registeredProbeIndices.clear();
  structureReport = null;
  nanTransformCount = 0;
  lastClockS = 0;
  lastHeapPollMs = 0;
  cachedJsHeapMB = null;
  smoothedCamX = 0;
  prevFootLY = 0;
  prevFootRY = 0;
  stampPulseL = 0;
  stampPulseR = 0;
  resetHandContinuity();
  if (stageFloor) {
    stageFloor.group.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.geometry.dispose();
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const mt of mats) mt.dispose();
      }
    });
  }
  stageFloor = null;
  if (keyLight?.shadow.map) {
    keyLight.shadow.map.dispose();
    keyLight.shadow.map = null;
  }
  keyLight = null;
  rimLightRef = null;
  orbit?.dispose();
  orbit = null;
  if (renderer) {
    if (domContextLostHandler) renderer.domElement.removeEventListener('webglcontextlost', domContextLostHandler);
    if (domContextRestoredHandler) renderer.domElement.removeEventListener('webglcontextrestored', domContextRestoredHandler);
    domContextLostHandler = null;
    domContextRestoredHandler = null;
    userOnContextLost = null;
    userOnContextRestored = null;
    renderer.dispose();
    renderer.domElement.remove();
  }
  renderer = null;
  scene = null;
  camera = null;
  mountEl = null;
}

const api: Dancer3DApi = {  load,
  update,
  setActiveClip,
  setClipTime,
  setValidationPose,
  clearValidationPose,
  resize,
  setFraming,
  resetOrbit,
  setSkeletonVisible,
  setWireframe,
  setQualityProfile: applyQualitySettings,
  getQualityProfile: () => currentQuality,
  getActiveRigMode: () => activeRigMode,
  getFallbackReason: () => fallbackReason,
  getMorphInfluences,
  inspectStructure: () => structureReport,
  getPerfSnapshot,
  registerRestProbes,
  evaluateBlenderParity,
  snapshot,
  probeRig,
  setVisible,
  dispose,
  resetHandContinuity,
  isContextLost: () => contextLost,
  getCanvas: () => (renderer ? renderer.domElement : null),
  get ready() {
    return isReady;
  },
};

// Internal Phase 3G audit hook. Present only when the diagnostics flag is
// explicitly enabled for a validation build; absent from normal true/false builds.
if (import.meta.env.VITE_PHASE3G_DIAGNOSTICS === 'true' && typeof window !== 'undefined') {
  (window as unknown as { __NATYA_PHASE3G__?: Dancer3DApi }).__NATYA_PHASE3G__ = api;
  (window as unknown as { __NATYA_PHASE3G_AUDIT__?: { rotateOrbitByDegrees: typeof rotateOrbitForAudit } }).__NATYA_PHASE3G_AUDIT__ = {
    rotateOrbitByDegrees: rotateOrbitForAudit,
  };
}

export default api;
