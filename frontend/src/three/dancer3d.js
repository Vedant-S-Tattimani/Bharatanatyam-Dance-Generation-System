/* Sculpted human 3D Bharatanatyam dancer in Three.js, driven by recorded pose_world & hand landmarks. */
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import {
  FACE_SMOOTH_TAU_S,
  FootContactSolver,
  POSE_SMOOTH_TAU_S,
  smoothLinearStep,
  smoothingAlpha,
} from './contact';

const TORSO_TO_METERS = 0.46;
// A pose-time jump larger than this is a seek/loop, not real motion. 0.18 s is
// over 5 frames at 30 fps, well above normal playback jitter.
const POSE_RESYNC_JUMP_S = 0.18;
const UP = new THREE.Vector3(0, 1, 0);
const Z_AXIS = new THREE.Vector3(0, 0, 1);
const FOOT_INDICES = [27, 28, 29, 30, 31, 32];
const HUMAN_GLB_URL = '/models/natya_dancer.glb';

// MediaPipe image-landmark hand depth is noisy and, in jobs extracted before the
// crop-vs-frame z conversion was corrected, inflated ~5-7x relative to the in-plane
// X/Y axes. Rather than a blind constant, the stage estimates one depth scale per job
// (see estimateHandDepthScale in app.js) so depth can never dominate the pose; the rig
// still consumes only recorded landmarks. X/Y are never altered and no pose is invented.
const HAND_DEPTH_LIMIT = 0.35;
const HAND_DEPTH_SCALE_MIN = 0.05;
const HAND_DEPTH_SCALE_MAX = 1.0;

// Per-frame fallback when no job-level scale is supplied (e.g. the idle pose): make
// the depth extent no larger than the wider in-plane extent.
function fallbackHandDepthScale(relLandmarks) {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (const p of relLandmarks) {
    const x = Number(p[0]) || 0;
    const y = Number(p[1]) || 0;
    const z = Number(p[2]) || 0;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  const xy = Math.max(maxX - minX, maxY - minY);
  const z = maxZ - minZ;
  if (!(xy > 1e-4) || !(z > 1e-4)) return 1;
  return clamp(xy / z, HAND_DEPTH_SCALE_MIN, HAND_DEPTH_SCALE_MAX);
}

const REST_POS = {
  hips: new THREE.Vector3(0.0, 0.870, 0.0),
  spine: new THREE.Vector3(0.0, 1.000, 0.005),
  chest: new THREE.Vector3(0.0, 1.170, 0.010),
  neck: new THREE.Vector3(0.0, 1.335, 0.0),
  head: new THREE.Vector3(0.0, 1.420, 0.004),
  eye_L: new THREE.Vector3(0.029, 1.506, 0.0715),
  eye_R: new THREE.Vector3(-0.029, 1.506, 0.0715),
  braid: new THREE.Vector3(0.0, 1.415, -0.068),
  shoulder_L: new THREE.Vector3(0.062, 1.315, 0.0),
  upperArm_L: new THREE.Vector3(0.158, 1.300, 0.0),
  forearm_L: new THREE.Vector3(0.348, 1.135, 0.005),
  hand_L: new THREE.Vector3(0.518, 0.988, 0.010),
  shoulder_R: new THREE.Vector3(-0.062, 1.315, 0.0),
  upperArm_R: new THREE.Vector3(-0.158, 1.300, 0.0),
  forearm_R: new THREE.Vector3(-0.348, 1.135, 0.005),
  hand_R: new THREE.Vector3(-0.518, 0.988, 0.010),
  thigh_L: new THREE.Vector3(0.095, 0.840, 0.0),
  shin_L: new THREE.Vector3(0.095, 0.455, 0.005),
  foot_L: new THREE.Vector3(0.095, 0.075, -0.010),
  toe_L: new THREE.Vector3(0.095, 0.018, 0.068),
  thigh_R: new THREE.Vector3(-0.095, 0.840, 0.0),
  shin_R: new THREE.Vector3(-0.095, 0.455, 0.005),
  foot_R: new THREE.Vector3(-0.095, 0.075, -0.010),
  toe_R: new THREE.Vector3(-0.095, 0.018, 0.068),
};

const REST_THIGH_LEN = REST_POS.thigh_L.distanceTo(REST_POS.shin_L);
const REST_SHIN_LEN = REST_POS.shin_L.distanceTo(REST_POS.foot_L);

const FINGER_CHAINS = [
  ['thumb', [1, 2, 3, 4]],
  ['index', [5, 6, 7, 8]],
  ['middle', [9, 10, 11, 12]],
  ['ring', [13, 14, 15, 16]],
  ['pinky', [17, 18, 19, 20]],
];

const ARKIT_52_NAMES = [
  'browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight',
  'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight',
  'eyeBlinkLeft', 'eyeBlinkRight', 'eyeLookDownLeft', 'eyeLookDownRight',
  'eyeLookInLeft', 'eyeLookInRight', 'eyeLookOutLeft', 'eyeLookOutRight',
  'eyeLookUpLeft', 'eyeLookUpRight', 'eyeSquintLeft', 'eyeSquintRight',
  'eyeWideLeft', 'eyeWideRight',
  'jawForward', 'jawLeft', 'jawOpen', 'jawRight',
  'mouthClose', 'mouthDimpleLeft', 'mouthDimpleRight', 'mouthFrownLeft', 'mouthFrownRight',
  'mouthFunnel', 'mouthLeft', 'mouthLowerDownLeft', 'mouthLowerDownRight',
  'mouthPressLeft', 'mouthPressRight', 'mouthPucker', 'mouthRight',
  'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper',
  'mouthSmileLeft', 'mouthSmileRight', 'mouthStretchLeft', 'mouthStretchRight',
  'mouthUpperUpLeft', 'mouthUpperUpRight',
  'noseSneerLeft', 'noseSneerRight', 'tongueOut',
];
const ARKIT_INDEX = Object.fromEntries(ARKIT_52_NAMES.map((n, i) => [n, i]));

let renderer = null;
let scene = null;
let camera = null;
let mount = null;
let dancer = null;
let glbRig = null;
let stageFloor = null;
let ready = false;
let currentFraming = 'full';
let smoothedCamX = 0;
let smoothedCamZoom = 0;
let smoothedPoints = null;
let prevPointTargets = null;
let smoothedTravelX = 0;
let prevTravelTarget = 0;
let smoothedJumpY = 0;
let prevJumpTarget = 0;
let prevTravelX = 0;
let prevJumpY = 0;
let smoothedGazeX = 0;
let smoothedGazeY = 0;
let smoothedSmile = 0.25;
let smoothedBrowRaise = 0.1;
let smoothedBrowFocus = 0.0;
const smoothedArkit = new Float32Array(ARKIT_52_NAMES.length);
const springStates = {
  visiri_L: { rx: 0, rz: 0, vx: 0, vz: 0 },
  visiri_C: { rx: 0, rz: 0, vx: 0, vz: 0 },
  visiri_R: { rx: 0, rz: 0, vx: 0, vz: 0 },
  jhumka_L: { rx: 0, rz: 0, vx: 0, vz: 0 },
  jhumka_R: { rx: 0, rz: 0, vx: 0, vz: 0 },
  braid: { rx: 0, rz: 0, vx: 0, vz: 0 },
  braid_1: { rx: 0, rz: 0, vx: 0, vz: 0 },
  braid_2: { rx: 0, rz: 0, vx: 0, vz: 0 },
  braid_3: { rx: 0, rz: 0, vx: 0, vz: 0 },
};
let prevFootLY = 0;
let prevFootRY = 0;
let stampPulseL = 0;
let stampPulseR = 0;
let lastFrameTime = 0;
// Palm-facing normal is ambiguous from 2D landmarks, so keep it continuous with
// the previous frame (starting from the palm-forward rest normal) instead of
// letting the cross-product sign flip and spin the wrist 180 degrees.
const prevHandNorm = {
  L: new THREE.Vector3(0, 0, 1),
  R: new THREE.Vector3(0, 0, 1),
};
const prevHandNormValid = { L: false, R: false };

// Re-anchor palm-normal continuity on the next hand frame (e.g. when a new job loads),
// so a new clip cannot inherit the previous clip's facing and end up rolled 180 degrees.
function resetHandContinuity() {
  prevHandNormValid.L = false;
  prevHandNormValid.R = false;
}
const footContact = {
  L: new FootContactSolver(),
  R: new FootContactSolver(),
};

function emptyIk() {
  return {
    rawLen: 0,
    reachM: REST_THIGH_LEN + REST_SHIN_LEN,
    clamped: false,
    targetX: 0,
    targetY: 0,
    targetZ: 0,
  };
}
let lastIk = { L: emptyIk(), R: emptyIk() };

const tmpVecA = new THREE.Vector3();
const tmpVecB = new THREE.Vector3();
const tmpVecC = new THREE.Vector3();
const tmpDir = new THREE.Vector3();
const tmpRight = new THREE.Vector3();
const tmpUp = new THREE.Vector3();
const tmpFwd = new THREE.Vector3();
const tmpMatA = new THREE.Matrix4();
const tmpMatB = new THREE.Matrix4();
const tmpQuatA = new THREE.Quaternion();
const tmpQuatB = new THREE.Quaternion();
const tmpWorldPos = new THREE.Vector3();
const tmpWorldPos2 = new THREE.Vector3();

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function finiteVec(values) {
  if (!Array.isArray(values) || values.length < 3) return null;
  const x = Number(values[0]);
  const y = Number(values[1]);
  const z = Number(values[2]);
  if (![x, y, z].every(Number.isFinite)) return null;
  return [x, y, z];
}

function orientBasis(obj, right, up, forward) {
  tmpMatA.makeBasis(right, up, forward);
  obj.quaternion.setFromRotationMatrix(tmpMatA);
}

function makeRestBasis(fromName, toName, poleHint) {
  const a = REST_POS[fromName];
  const b = REST_POS[toName];
  const axis = b.clone().sub(a).normalize();
  const side = new THREE.Vector3().crossVectors(poleHint, axis);
  if (side.lengthSq() < 1e-6) side.set(1, 0, 0);
  side.normalize();
  const orthoPole = new THREE.Vector3().crossVectors(axis, side).normalize();
  const mat = new THREE.Matrix4().makeBasis(side, axis, orthoPole);
  return { matInv: mat.clone().transpose(), axis };
}

const REST_BASIS = {
  upperArmL: makeRestBasis('upperArm_L', 'forearm_L', Z_AXIS),
  forearmL: makeRestBasis('forearm_L', 'hand_L', Z_AXIS),
  upperArmR: makeRestBasis('upperArm_R', 'forearm_R', Z_AXIS),
  forearmR: makeRestBasis('forearm_R', 'hand_R', Z_AXIS),
  thighL: makeRestBasis('thigh_L', 'shin_L', Z_AXIS),
  shinL: makeRestBasis('shin_L', 'foot_L', Z_AXIS),
  thighR: makeRestBasis('thigh_R', 'shin_R', Z_AXIS),
  shinR: makeRestBasis('shin_R', 'foot_R', Z_AXIS),
};

function solveTwoBoneLegIK(hipPos, ankleTarget, thighLen, shinLen, poleDir) {
  const toAnkle = new THREE.Vector3().subVectors(ankleTarget, hipPos);
  const rawLen = toAnkle.length();
  const minLen = Math.max(0.14, Math.abs(thighLen - shinLen) + 0.02);
  const maxLen = thighLen + shinLen - 0.004;
  const dist = clamp(rawLen, minLen, maxLen);
  const dir = rawLen > 1e-5 ? toAnkle.multiplyScalar(1 / rawLen) : new THREE.Vector3(0, -1, 0);

  const cosA = clamp((thighLen * thighLen + dist * dist - shinLen * shinLen) / (2 * thighLen * dist), -1, 1);
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));

  // Orthogonal bend direction in the knee-turnout plane
  const bendDir = poleDir.clone().addScaledVector(dir, -poleDir.dot(dir));
  if (bendDir.lengthSq() < 1e-5) {
    bendDir.set(0, 0, 1).addScaledVector(dir, -dir.z);
  }
  if (bendDir.lengthSq() > 1e-6) bendDir.normalize();

  const kneePos = hipPos.clone()
    .addScaledVector(dir, thighLen * cosA)
    .addScaledVector(bendDir, thighLen * sinA);
  const resolvedAnkle = hipPos.clone().addScaledVector(dir, dist);
  return { kneePos, anklePos: resolvedAnkle };
}

function setBoneWorldQuaternion(bone, qWorld) {
  if (!bone) return;
  if (bone.parent) {
    bone.parent.updateWorldMatrix(true, false);
    bone.parent.getWorldQuaternion(tmpQuatA);
    bone.quaternion.copy(tmpQuatA).invert().multiply(qWorld);
  } else {
    bone.quaternion.copy(qWorld);
  }
  bone.updateWorldMatrix(false, false);
}

function aimLimbBone(bone, restInfo, startPt, endPt, poleHint) {
  if (!bone) return;
  const dir = tmpDir.subVectors(endPt, startPt);
  if (dir.lengthSq() < 1e-6) return;
  dir.normalize();
  let side = tmpRight.crossVectors(poleHint, dir);
  if (side.lengthSq() < 1e-5) {
    side.crossVectors(UP, dir);
    if (side.lengthSq() < 1e-5) side.set(1, 0, 0);
  }
  side.normalize();
  const orthoPole = tmpFwd.crossVectors(dir, side).normalize();
  tmpMatA.makeBasis(side, dir, orthoPole);
  tmpMatB.multiplyMatrices(tmpMatA, restInfo.matInv);
  tmpQuatB.setFromRotationMatrix(tmpMatB);
  setBoneWorldQuaternion(bone, tmpQuatB);
}

function buildDancer() {
  // Lightweight articulated fallback used only when WebGL/GLB is unavailable in headless unit tests.
  const group = new THREE.Group();
  const torsoGroup = new THREE.Group();
  const skirtGroup = new THREE.Group();
  const headGroup = new THREE.Group();
  const j = () => new THREE.Object3D();
  group.add(torsoGroup, skirtGroup, headGroup);
  return {
    group,
    torsoGroup,
    skirtGroup,
    headGroup,
    joints: {
      shL: j(), shR: j(), elL: j(), elR: j(),
      wrL: j(), wrR: j(), knL: j(), knR: j(),
      anL: j(), anR: j(), toeL: j(), toeR: j(),
    },
  };
}

function buildStageFloor() {
  const floorGroup = new THREE.Group();

  const discGeo = new THREE.CircleGeometry(1.22, 64);
  discGeo.rotateX(-Math.PI / 2);
  const discMat = new THREE.MeshStandardMaterial({ color: 0x3b2116, roughness: 0.48, metalness: 0.10 });
  const discMesh = new THREE.Mesh(discGeo, discMat);
  discMesh.receiveShadow = true;
  floorGroup.add(discMesh);

  const ringGeo = new THREE.RingGeometry(0.84, 0.865, 64);
  ringGeo.rotateX(-Math.PI / 2);
  const ringMat = new THREE.MeshBasicMaterial({ color: 0xebb954, transparent: true, opacity: 0.32 });
  const ring = new THREE.Mesh(ringGeo, ringMat);
  ring.position.y = 0.002;
  floorGroup.add(ring);

  const shadowGeo = new THREE.CircleGeometry(0.32, 32);
  shadowGeo.rotateX(-Math.PI / 2);
  const shadowMat = new THREE.MeshBasicMaterial({ color: 0x030408, transparent: true, opacity: 0.45 });
  const contactShadow = new THREE.Mesh(shadowGeo, shadowMat);
  contactShadow.position.y = 0.003;
  floorGroup.add(contactShadow);

  const pulseGeo = new THREE.RingGeometry(0.34, 0.37, 44);
  pulseGeo.rotateX(-Math.PI / 2);
  const pulseMat = new THREE.MeshBasicMaterial({ color: 0xe6785b, transparent: true, opacity: 0 });
  const beatRing = new THREE.Mesh(pulseGeo, pulseMat);
  beatRing.position.y = 0.004;
  floorGroup.add(beatRing);

  const makeFootRipple = () => {
    const g = new THREE.RingGeometry(0.055, 0.075, 24);
    g.rotateX(-Math.PI / 2);
    const m = new THREE.MeshBasicMaterial({ color: 0xf4cb72, transparent: true, opacity: 0 });
    const mesh = new THREE.Mesh(g, m);
    mesh.position.y = 0.005;
    floorGroup.add(mesh);
    return { mesh, mat: m };
  };

  return {
    floorGroup,
    contactShadow,
    beatRing,
    pulseMat,
    stampL: makeFootRipple(),
    stampR: makeFootRipple(),
  };
}

/**
 * Convert one recorded frame into **character-local** pose points.
 *
 * The recorded `travel_x` is deliberately NOT baked into every point any more.
 * It is returned as `rootX` and applied once at the dancer root, so a foot
 * planted in the world does not inherit the body's lateral gait. The recorded
 * X/Y/Z keep their original torso-unit conventions; only the global offset moved.
 *
 * `dtS` is elapsed animation time (not wall clock), so the smoothing response is
 * identical at 30, 60 and 120 display FPS. `snap` bypasses smoothing entirely,
 * which is what makes the first frame after a seek exact.
 */
function extractPoints(frame, dtS, snap) {
  const pose = frame && frame.pose_world;
  if (!Array.isArray(pose) || pose.length < 33) return null;

  const raw = [];
  for (let i = 0; i < 33; i++) {
    const v = finiteVec(pose[i]);
    if (!v) return null;
    raw.push(v);
  }

  let footMaxY = -Infinity;
  for (const idx of FOOT_INDICES) {
    if (raw[idx][1] > footMaxY) footMaxY = raw[idx][1];
  }
  if (!Number.isFinite(footMaxY)) return null;

  const travelX = clamp(Number(frame.travel_x) || 0, -1.5, 1.5);
  const jumpY = clamp(Number(frame.jump_y) || 0, -0.05, 0.9);

  // Smooth the local pose with the exact linear-ramp filter. The target pose is
  // a linear interpolation of the recorded frames, so splitting a step into
  // more substeps must not change the result. Plain alpha blending leaves a
  // half-step lag that makes 30 FPS trail 120 FPS by up to ~2 cm on fast limbs.
  const first = !smoothedPoints || snap;
  if (first) {
    smoothedPoints = raw.map(() => new THREE.Vector3());
    prevPointTargets = raw.map(() => new THREE.Vector3());
    smoothedTravelX = travelX;
    smoothedJumpY = jumpY;
  } else {
    smoothedTravelX = smoothLinearStep(smoothedTravelX, prevTravelTarget, travelX, dtS, POSE_SMOOTH_TAU_S);
    smoothedJumpY = smoothLinearStep(smoothedJumpY, prevJumpTarget, jumpY, dtS, POSE_SMOOTH_TAU_S);
  }
  prevTravelTarget = travelX;
  prevJumpTarget = jumpY;

  // `jump_y` is already a clean extracted trajectory, so it enters the pose
  // target directly. That keeps the target exactly piecewise linear; the
  // smoothed value is still returned for the floor clamp below.
  const lift = (footMaxY + jumpY) * TORSO_TO_METERS;

  for (let i = 0; i < 33; i++) {
    const p = raw[i];
    const tx = p[0] * TORSO_TO_METERS;
    const ty = Math.max(0.018, -p[1] * TORSO_TO_METERS + lift);
    const tz = clamp(-p[2], -1.6, 1.6) * TORSO_TO_METERS;
    const prev = prevPointTargets[i];
    if (first) {
      smoothedPoints[i].set(tx, ty, tz);
    } else {
      smoothedPoints[i].set(
        smoothLinearStep(smoothedPoints[i].x, prev.x, tx, dtS, POSE_SMOOTH_TAU_S),
        smoothLinearStep(smoothedPoints[i].y, prev.y, ty, dtS, POSE_SMOOTH_TAU_S),
        smoothLinearStep(smoothedPoints[i].z, prev.z, tz, dtS, POSE_SMOOTH_TAU_S),
      );
    }
    prev.set(tx, ty, tz);
  }

  const pts = smoothedPoints;
  const hipCenter = pts[23].clone().add(pts[24]).multiplyScalar(0.5);
  const chest = pts[11].clone().add(pts[12]).multiplyScalar(0.5);
  const kneeCenter = pts[25].clone().add(pts[26]).multiplyScalar(0.5);
  const neckTop = chest.clone().lerp(pts[0], 0.56);

  return {
    pts,
    hipCenter,
    chest,
    kneeCenter,
    neckTop,
    rootX: smoothedTravelX * TORSO_TO_METERS,
    jumpY: smoothedJumpY,
  };
}

function updateHandRigBones(bones, sideTag, wristPos, indexPos, pinkyPos, relLandmarks, handDepthScale) {
  const handBone = bones[`hand_${sideTag}`];
  const forearmBone = bones[`forearm_${sideTag}`];
  if (!handBone || !forearmBone) return;

  const restHandDir = REST_BASIS[`forearm${sideTag}`].axis;

  if (Array.isArray(relLandmarks) && relLandmarks.length >= 21) {
    const jobScale = Number(handDepthScale);
    const depthScale = Number.isFinite(jobScale) && jobScale > 0
      ? clamp(jobScale, HAND_DEPTH_SCALE_MIN, HAND_DEPTH_SCALE_MAX)
      : fallbackHandDepthScale(relLandmarks);
    const worldPts = relLandmarks.map((p) => new THREE.Vector3(
      (Number(p[0]) || 0) * TORSO_TO_METERS,
      -(Number(p[1]) || 0) * TORSO_TO_METERS,
      -clamp((Number(p[2]) || 0) * depthScale, -HAND_DEPTH_LIMIT, HAND_DEPTH_LIMIT) * TORSO_TO_METERS
    ));
    const palmFwd = worldPts[9].clone().sub(worldPts[0]);
    const palmLat = sideTag === 'L'
      ? worldPts[5].clone().sub(worldPts[17])
      : worldPts[17].clone().sub(worldPts[5]);
    if (palmFwd.lengthSq() > 1e-6 && palmLat.lengthSq() > 1e-6) {
      palmFwd.normalize();
      const palmNorm = new THREE.Vector3().crossVectors(palmFwd, palmLat).normalize();
      if (prevHandNormValid[sideTag] && palmNorm.dot(prevHandNorm[sideTag]) < 0) palmNorm.negate();
      prevHandNorm[sideTag].copy(palmNorm);
      prevHandNormValid[sideTag] = true;
      const orthoLat = new THREE.Vector3().crossVectors(palmNorm, palmFwd).normalize();

      // Rest hand frame in A-pose (strictly right-handed det=+1 on BOTH L & R)
      const rFwd = restHandDir.clone();
      const rNorm = Z_AXIS.clone();
      const rLat = new THREE.Vector3().crossVectors(rNorm, rFwd).normalize();

      const tgtMat = new THREE.Matrix4().makeBasis(palmFwd, orthoLat, palmNorm);
      const restMat = new THREE.Matrix4().makeBasis(rFwd, rLat, rNorm);
      tmpMatB.multiplyMatrices(tgtMat, restMat.transpose());
      setBoneWorldQuaternion(handBone, tmpQuatB.setFromRotationMatrix(tmpMatB));
    }

    // Drive all 15 genuine finger bones from recorded 21-point landmarks
    for (const [fname, chain] of FINGER_CHAINS) {
      for (let seg = 0; seg < 3; seg++) {
        const bone = bones[`${fname}${seg + 1}_${sideTag}`];
        if (!bone) continue;
        const a = worldPts[chain[seg]];
        const b = worldPts[chain[seg + 1]];
        const dir = tmpDir.subVectors(b, a);
        if (dir.lengthSq() < 1e-7) continue;
        dir.normalize();
        const childBone = seg < 2 ? bones[`${fname}${seg + 2}_${sideTag}`] : null;
        let restSegDir;
        if (childBone) {
          restSegDir = childBone.position.clone().normalize();
        } else {
          restSegDir = bone.position.clone().normalize();
        }
        bone.parent.updateWorldMatrix(true, false);
        bone.parent.getWorldQuaternion(tmpQuatA);
        const worldRestDir = restSegDir.clone().applyQuaternion(tmpQuatA);
        tmpQuatB.setFromUnitVectors(worldRestDir, dir).multiply(tmpQuatA);
        setBoneWorldQuaternion(bone, tmpQuatB);
      }
    }
  } else {
    // Undetected hands remain in clean relaxed rest pose (never synthesize mudras)
    if (indexPos) {
      const palmDir = indexPos.clone().sub(wristPos);
      if (palmDir.lengthSq() > 1e-5) {
        palmDir.normalize();
        let palmNorm = Z_AXIS.clone();
        if (pinkyPos) {
          const pinkyDir = pinkyPos.clone().sub(wristPos).normalize();
          const crossN = new THREE.Vector3().crossVectors(palmDir, pinkyDir);
          if (crossN.lengthSq() > 1e-4) palmNorm = crossN.normalize();
          if (sideTag === 'R') palmNorm.negate();
        }
        const sideAxis = new THREE.Vector3().crossVectors(palmNorm, palmDir).normalize();
        const orthoNorm = new THREE.Vector3().crossVectors(palmDir, sideAxis).normalize();
        const tgtMat = new THREE.Matrix4().makeBasis(palmDir, sideAxis, orthoNorm);
        const rFwd = restHandDir.clone();
        const rLat = new THREE.Vector3().crossVectors(Z_AXIS, rFwd).normalize();
        const restMat = new THREE.Matrix4().makeBasis(rFwd, rLat, Z_AXIS);
        tmpMatB.multiplyMatrices(tgtMat, restMat.transpose());
        setBoneWorldQuaternion(handBone, tmpQuatB.setFromRotationMatrix(tmpMatB));
      }
    } else {
      handBone.quaternion.identity();
    }
    for (const [fname] of FINGER_CHAINS) {
      for (let seg = 1; seg <= 3; seg++) {
        const b = bones[`${fname}${seg}_${sideTag}`];
        if (b) b.quaternion.identity();
      }
    }
  }
}

function stepSpring2D(state, targetX, targetZ, stiff, damp, dt, maxRad) {
  const stepDt = clamp(dt, 0.002, 0.04);
  const ax = stiff * (targetX - state.rx) - damp * state.vx;
  const az = stiff * (targetZ - state.rz) - damp * state.vz;
  state.vx += ax * stepDt;
  state.vz += az * stepDt;
  state.rx = clamp(state.rx + state.vx * stepDt, -maxRad, maxRad);
  state.rz = clamp(state.rz + state.vz * stepDt, -maxRad, maxRad);
  return state;
}

function updateFaceAndDrishti(rig, pts, headRight, headUp, headFwd, opts, faceExpr, faceArkit) {
  const clockS = Number(opts.clockS) || Number(opts.idlePhase) || 0;
  const beatPulse = clamp(Number(opts.beatPulse) || 0, 0, 1);
  const onsetPulse = clamp(Number(opts.onsetPulse) || 0, 0, 1);
  const beatEnergy = clamp(Number(opts.beatEnergy) || 0.35, 0, 1);
  const affectLabel = String(opts.affectLabel || 'flowing').toLowerCase();
  const isSam = Boolean(opts.isSam);
  const hasFace = Array.isArray(faceExpr) && faceExpr.length >= 7;
  const hasArkit = Array.isArray(faceArkit) && faceArkit.length === ARKIT_52_NAMES.length;
  // Face/gaze smoothing on the same time base as the body; snap on seek.
  const faceDt = clamp(Number(opts.dtS) || 0.033, 0.001, 0.1);
  const faceAlpha = opts.snap ? 1 : smoothingAlpha(faceDt, FACE_SMOOTH_TAU_S);

  // Drishti: subtle poised eyeball tracking (keeps dark irises warmly centered in eyelids)
  const handFocus = pts[15].y >= pts[16].y ? pts[15] : pts[16];
  const relHand = tmpVecC.subVectors(handFocus, pts[0]);
  const handGazeX = clamp(relHand.dot(headRight) * 0.14, -0.07, 0.07);
  const handGazeY = clamp(relHand.dot(headUp) * 0.04, -0.025, 0.025);
  const targetGazeX = hasFace ? clamp(handGazeX * 0.65 + Number(faceExpr[5]) * 0.05, -0.08, 0.08) : handGazeX;
  const targetGazeY = hasFace ? clamp(handGazeY * 0.65 + Number(faceExpr[6]) * 0.02, -0.025, 0.025) : handGazeY;
  smoothedGazeX += (targetGazeX - smoothedGazeX) * faceAlpha;
  smoothedGazeY += (targetGazeY - smoothedGazeY) * faceAlpha;

  const eyePitchOffset = 0.03 + Math.max(0, headFwd.y) * 0.72;
  for (const side of ['L', 'R']) {
    const eb = rig.bones[`eye_${side}`];
    if (eb) {
      eb.rotation.set(-smoothedGazeY + eyePitchOffset, smoothedGazeX, 0);
    }
  }

  const blinkCycle = (clockS * 0.28) % 1;
  const synthBlink = blinkCycle > 0.95 ? Math.sin(((blinkCycle - 0.95) / 0.05) * Math.PI) : 0;
  const blink = hasFace ? Math.max(clamp(Number(faceExpr[3]) || 0, 0, 1), synthBlink * 0.85) : synthBlink;

  let musicSmile = 0.44;
  let musicRaise = 0.16;
  let musicFocus = 0.0;
  if (affectLabel === 'calm') {
    musicSmile = 0.36;
    musicRaise = 0.10;
  } else if (affectLabel === 'flowing') {
    musicSmile = 0.56 + beatEnergy * 0.20;
    musicRaise = 0.24 + beatPulse * 0.20;
  } else if (affectLabel === 'bright') {
    musicSmile = 0.78 + Math.max(beatPulse, onsetPulse) * 0.20;
    musicRaise = 0.44 + beatPulse * 0.34;
  } else if (affectLabel === 'driving') {
    musicSmile = 0.30 + (isSam ? 0.16 : 0);
    musicRaise = beatPulse * 0.20;
    musicFocus = 0.48 + onsetPulse * 0.32;
  }

  const targetSmile = hasFace ? clamp(Number(faceExpr[0]) * 0.65 + musicSmile * 0.35, 0, 1) : musicSmile;
  const targetRaise = hasFace ? clamp(Number(faceExpr[1]) * 0.65 + musicRaise * 0.35, 0, 1) : musicRaise;
  const targetFocus = hasFace ? clamp(Number(faceExpr[2]) * 0.60 + musicFocus * 0.40, 0, 1) : musicFocus;
  const targetMouth = hasFace
    ? clamp(Number(faceExpr[4]) * 0.75 + (isSam && beatPulse > 0.72 ? 0.18 : 0.02), 0, 0.75)
    : clamp((isSam && beatPulse > 0.70 ? 0.26 : 0.04) + onsetPulse * 0.08, 0, 0.55);

  smoothedSmile += (targetSmile - smoothedSmile) * faceAlpha;
  smoothedBrowRaise += (targetRaise - smoothedBrowRaise) * faceAlpha;
  smoothedBrowFocus += (targetFocus - smoothedBrowFocus) * faceAlpha;

  // Populate 52-channel ARKit target vector cleanly (1:1 FaceLandmarker when available, else synthesized Abhinaya)
  const target52 = new Float32Array(ARKIT_52_NAMES.length);
  if (hasArkit) {
    for (let i = 0; i < ARKIT_52_NAMES.length; i++) {
      target52[i] = clamp(Number(faceArkit[i]) || 0, 0, 1);
    }
    target52[ARKIT_INDEX.mouthSmileLeft] = clamp(target52[ARKIT_INDEX.mouthSmileLeft] * 0.70 + musicSmile * 0.30, 0, 1);
    target52[ARKIT_INDEX.mouthSmileRight] = clamp(target52[ARKIT_INDEX.mouthSmileRight] * 0.70 + musicSmile * 0.30, 0, 1);
    target52[ARKIT_INDEX.eyeBlinkLeft] = Math.max(target52[ARKIT_INDEX.eyeBlinkLeft], synthBlink * 0.80);
    target52[ARKIT_INDEX.eyeBlinkRight] = Math.max(target52[ARKIT_INDEX.eyeBlinkRight], synthBlink * 0.80);
    target52[ARKIT_INDEX.jawOpen] *= 0.35;
    target52[ARKIT_INDEX.mouthUpperUpLeft] *= 0.40;
    target52[ARKIT_INDEX.mouthUpperUpRight] *= 0.40;
    target52[ARKIT_INDEX.mouthLowerDownLeft] *= 0.40;
    target52[ARKIT_INDEX.mouthLowerDownRight] *= 0.40;
    target52[ARKIT_INDEX.eyeWideLeft] *= 0.45;
    target52[ARKIT_INDEX.eyeWideRight] *= 0.45;
  } else {
    target52[ARKIT_INDEX.mouthSmileLeft] = smoothedSmile;
    target52[ARKIT_INDEX.mouthSmileRight] = smoothedSmile;
    target52[ARKIT_INDEX.cheekSquintLeft] = smoothedSmile * 0.45;
    target52[ARKIT_INDEX.cheekSquintRight] = smoothedSmile * 0.45;
    target52[ARKIT_INDEX.mouthDimpleLeft] = smoothedSmile * 0.28;
    target52[ARKIT_INDEX.mouthDimpleRight] = smoothedSmile * 0.28;
    target52[ARKIT_INDEX.browInnerUp] = smoothedBrowRaise;
    target52[ARKIT_INDEX.browOuterUpLeft] = smoothedBrowRaise * 0.82;
    target52[ARKIT_INDEX.browOuterUpRight] = smoothedBrowRaise * 0.82;
    target52[ARKIT_INDEX.browDownLeft] = smoothedBrowFocus;
    target52[ARKIT_INDEX.browDownRight] = smoothedBrowFocus;
    target52[ARKIT_INDEX.noseSneerLeft] = smoothedBrowFocus * 0.28;
    target52[ARKIT_INDEX.noseSneerRight] = smoothedBrowFocus * 0.28;
    target52[ARKIT_INDEX.eyeBlinkLeft] = blink;
    target52[ARKIT_INDEX.eyeBlinkRight] = blink;
    target52[ARKIT_INDEX.eyeWideLeft] = clamp(smoothedBrowRaise * 0.16 - blink * 0.6, 0, 1);
    target52[ARKIT_INDEX.eyeWideRight] = clamp(smoothedBrowRaise * 0.16 - blink * 0.6, 0, 1);
    target52[ARKIT_INDEX.eyeSquintLeft] = clamp(smoothedSmile * 0.35 + smoothedBrowFocus * 0.25, 0, 1);
    target52[ARKIT_INDEX.eyeSquintRight] = clamp(smoothedSmile * 0.35 + smoothedBrowFocus * 0.25, 0, 1);
    target52[ARKIT_INDEX.jawOpen] = targetMouth * 0.28;
    target52[ARKIT_INDEX.mouthUpperUpLeft] = clamp(smoothedSmile * 0.16 + targetMouth * 0.10, 0, 1);
    target52[ARKIT_INDEX.mouthUpperUpRight] = clamp(smoothedSmile * 0.16 + targetMouth * 0.10, 0, 1);
  }

  for (let i = 0; i < ARKIT_52_NAMES.length; i++) {
    smoothedArkit[i] += (target52[i] - smoothedArkit[i]) * faceAlpha;
  }

  if (Array.isArray(rig.faceMeshes)) {
    for (const fm of rig.faceMeshes) {
      if (!fm.morphTargetInfluences) continue;
      const dict = fm.morphTargetDictionary;
      if (dict) {
        for (let i = 0; i < ARKIT_52_NAMES.length; i++) {
          const mIdx = dict[ARKIT_52_NAMES[i]];
          if (mIdx !== undefined && mIdx < fm.morphTargetInfluences.length) {
            fm.morphTargetInfluences[mIdx] = clamp(smoothedArkit[i], 0, 1);
          }
        }
      } else {
        for (let i = 0; i < Math.min(fm.morphTargetInfluences.length, smoothedArkit.length); i++) {
          fm.morphTargetInfluences[i] = clamp(smoothedArkit[i], 0, 1);
        }
      }
    }
  }
}

function updateGlbSkeleton(rig, extracted, frame, opts) {
  const { pts, hipCenter, chest, jumpY } = extracted;
  const idlePhase = Number(opts.idlePhase) || 0;
  const beatPulse = clamp(Number(opts.beatPulse) || 0, 0, 1);
  const isSam = Boolean(opts.isSam);
  const breathe = idlePhase ? Math.sin(idlePhase * 1.4) * 0.005 : 0;

  const bones = rig.bones;
  const hipsBone = bones.hips;
  if (!hipsBone) return;

  // 1. Torso & Pelvis orientation
  const hipRight = pts[23].clone().sub(pts[24]).normalize();
  const spineUp = chest.clone().sub(hipCenter).normalize();
  const torsoRightRaw = pts[11].clone().sub(pts[12]).normalize();
  const torsoFwd = new THREE.Vector3().crossVectors(torsoRightRaw, spineUp).normalize();
  const pelvisFwd = new THREE.Vector3().crossVectors(hipRight, spineUp).normalize();
  const pelvisRight = new THREE.Vector3().crossVectors(spineUp, pelvisFwd).normalize();
  const torsoRight = new THREE.Vector3().crossVectors(spineUp, torsoFwd).normalize();

  hipsBone.position.set(hipCenter.x, hipCenter.y + breathe, hipCenter.z);
  tmpMatA.makeBasis(pelvisRight, spineUp, pelvisFwd);
  hipsBone.quaternion.setFromRotationMatrix(tmpMatA);
  hipsBone.updateWorldMatrix(false, true);

  // Subtle spine -> chest alignment
  if (bones.spine && bones.chest) {
    tmpMatA.makeBasis(torsoRight, spineUp, torsoFwd);
    tmpQuatB.setFromRotationMatrix(tmpMatA);
    setBoneWorldQuaternion(bones.chest, tmpQuatB);
  }

  // 2. Neck & Head (Griva Bheda + subtle Sundari glide; use eye midpoint so face stays level & poised)
  const earCenter = pts[7].clone().add(pts[8]).multiplyScalar(0.5);
  const eyeCenter = pts[2].clone().add(pts[5]).multiplyScalar(0.5);
  const rawHeadFwd = eyeCenter.clone().sub(earCenter);
  const headFwd = rawHeadFwd.lengthSq() > 1e-4
    ? rawHeadFwd.normalize().lerp(torsoFwd, 0.38).normalize()
    : torsoFwd.clone();
  headFwd.y = clamp(headFwd.y, -0.06, 0.08);
  headFwd.normalize();
  const rawEarR = pts[7].clone().sub(pts[8]);
  const headRight = rawEarR.lengthSq() > 1e-4
    ? rawEarR.normalize().lerp(torsoRight, 0.25).normalize()
    : torsoRight.clone();
  const headUp = new THREE.Vector3().crossVectors(headFwd, headRight).normalize();
  const headRightOrtho = new THREE.Vector3().crossVectors(headUp, headFwd).normalize();

  if (bones.neck) {
    const neckDir = earCenter.clone().sub(chest).normalize();
    const neckFwd = headFwd.clone().lerp(torsoFwd, 0.5).normalize();
    const neckRight = new THREE.Vector3().crossVectors(neckDir, neckFwd).normalize();
    const neckOrthoFwd = new THREE.Vector3().crossVectors(neckRight, neckDir).normalize();
    tmpMatA.makeBasis(neckRight, neckDir, neckOrthoFwd);
    setBoneWorldQuaternion(bones.neck, tmpQuatB.setFromRotationMatrix(tmpMatA));
  }
  if (bones.head) {
    const sundariRoll = beatPulse * (isSam ? 0.08 : 0.035) * Math.sin((opts.clockS || 0) * 3.1);
    tmpMatA.makeBasis(headRightOrtho, headUp, headFwd);
    tmpQuatB.setFromRotationMatrix(tmpMatA);
    tmpQuatA.setFromAxisAngle(headFwd, sundariRoll);
    tmpQuatB.premultiply(tmpQuatA);
    setBoneWorldQuaternion(bones.head, tmpQuatB);
  }

  // 3. Facial expressions (52 ARKit) + Drishti eye tracking + Spring Physics (Jadai braid, Jhumkas, Visiri pleats)
  updateFaceAndDrishti(rig, pts, headRightOrtho, headUp, headFwd, opts, frame.face_expr, frame.face_arkit);

  // Elapsed animation time, shared with the pose filter. Springs use the same
  // clock so accessory motion is identical at 30/60/120 FPS.
  const frameDt = clamp(Number(opts.dtS) || 0.033, 0.008, 0.04);
  // A seek is a discontinuity, not velocity: do not whip the accessories.
  if (opts.snap) {
    prevTravelX = smoothedTravelX;
    prevJumpY = smoothedJumpY;
  }
  const velX = (smoothedTravelX - prevTravelX) / frameDt;
  const velJump = (smoothedJumpY - prevJumpY) / frameDt;
  prevTravelX = smoothedTravelX;
  prevJumpY = smoothedJumpY;
  const stampBurst = Math.max(stampPulseL, stampPulseR);

  // Whip-chain spring simulation for Jadai braid segments
  const b0 = stepSpring2D(springStates.braid, 0.08 + beatPulse * 0.06 - velJump * 0.08, -velX * 0.18 + smoothedTravelX * 0.24, 92, 9.5, frameDt, 0.28);
  const b1 = stepSpring2D(springStates.braid_1, b0.rx * 0.85, b0.rz * 1.15 - velX * 0.12, 76, 8.2, frameDt, 0.30);
  const b2 = stepSpring2D(springStates.braid_2, b1.rx * 0.90, b1.rz * 1.25 - velX * 0.14, 64, 7.2, frameDt, 0.34);
  const b3 = stepSpring2D(springStates.braid_3, b2.rx * 0.95 + stampBurst * 0.08, b2.rz * 1.30, 56, 6.6, frameDt, 0.38);
  if (bones.braid) bones.braid.rotation.set(b0.rx, 0, b0.rz);
  if (bones.braid_1) bones.braid_1.rotation.set(b1.rx, 0, b1.rz);
  if (bones.braid_2) bones.braid_2.rotation.set(b2.rx, 0, b2.rz);
  if (bones.braid_3) bones.braid_3.rotation.set(b3.rx, 0, b3.rz);

  // Earring Jhumka pendulum springs driven by head motion & foot stamps
  const jhL = stepSpring2D(springStates.jhumka_L, stampBurst * 0.12 - velJump * 0.06, -velX * 0.20 + Math.sin((opts.clockS || 0) * 3.1) * beatPulse * 0.08, 138, 8.2, frameDt, 0.34);
  const jhR = stepSpring2D(springStates.jhumka_R, stampBurst * 0.12 - velJump * 0.06, -velX * 0.20 + Math.sin((opts.clockS || 0) * 3.1) * beatPulse * 0.08, 138, 8.2, frameDt, 0.34);
  if (bones.jhumka_L) bones.jhumka_L.rotation.set(jhL.rx, 0, jhL.rz);
  if (bones.jhumka_R) bones.jhumka_R.rotation.set(jhR.rx, 0, jhR.rz);

  // Lower Visiri silk pleats snap outward & ripple on foot stamps and hip swings
  const silkFlare = -(stampBurst * 0.22 + beatPulse * 0.08 + Math.max(0, -velJump) * 0.10);
  const vC = stepSpring2D(springStates.visiri_C, silkFlare, -velX * 0.24, 96, 10.5, frameDt, 0.36);
  const vL = stepSpring2D(springStates.visiri_L, silkFlare * 0.90 - stampPulseL * 0.12, -velX * 0.26 - stampPulseL * 0.10, 92, 10.0, frameDt, 0.36);
  const vR = stepSpring2D(springStates.visiri_R, silkFlare * 0.90 - stampPulseR * 0.12, -velX * 0.26 + stampPulseR * 0.10, 92, 10.0, frameDt, 0.36);
  if (bones.visiri_C) bones.visiri_C.rotation.set(vC.rx, 0, vC.rz);
  if (bones.visiri_L) bones.visiri_L.rotation.set(vL.rx, 0, vL.rz);
  if (bones.visiri_R) bones.visiri_R.rotation.set(vR.rx, 0, vR.rz);

  // 4. Arms (with elbow-plane pole-vector twist stabilization!)
  for (const [sideTag, sIdx, eIdx, wIdx, idxPt, pkPt, relKey] of [
    ['L', 11, 13, 15, 19, 17, 'left_hand_rel'],
    ['R', 12, 14, 16, 20, 18, 'right_hand_rel'],
  ]) {
    const uVec = pts[eIdx].clone().sub(pts[sIdx]);
    const fVec = pts[wIdx].clone().sub(pts[eIdx]);
    let armPole = new THREE.Vector3().crossVectors(fVec, uVec);
    if (sideTag === 'R') armPole.negate();
    if (armPole.lengthSq() < 1e-4) armPole.copy(torsoFwd);
    else armPole.lerp(torsoFwd, 0.35).normalize();

    aimLimbBone(bones[`upperArm_${sideTag}`], REST_BASIS[`upperArm${sideTag}`], pts[sIdx], pts[eIdx], armPole);
    aimLimbBone(bones[`forearm_${sideTag}`], REST_BASIS[`forearm${sideTag}`], pts[eIdx], pts[wIdx], armPole);
    updateHandRigBones(bones, sideTag, pts[wIdx], pts[idxPt], pts[pkPt], frame[relKey], opts.handDepthScale);
  }

  // 5. Legs (Two-Bone Analytic IK + Contact-Aware Foot Lock + Metatarsal Toe-Ball Flexion)
  const rootX = Number(extracted.rootX) || 0;
  const dtS = Number(opts.dtS) || 0.033;
  const snapContacts = Boolean(opts.snap);
  const flRaw = Number(frame.foot_l_y);
  const frRaw = Number(frame.foot_r_y);
  // `foot_l_y`/`foot_r_y` are the extractor's torso-unit lift signal. Older jobs
  // may omit them; fall back to the landmark-height comparison used before, mapped
  // to conservative heights (grounded / clearly lifted) so contact stays conservative.
  const footHeights = {
    L: Number.isFinite(flRaw) ? flRaw : (pts[27].y <= pts[28].y + 0.03 ? 0.02 : 0.2),
    R: Number.isFinite(frRaw) ? frRaw : (pts[28].y <= pts[27].y + 0.03 ? 0.02 : 0.2),
  };

  for (const [sideTag, hIdx, kIdx, aIdx, fIdx] of [
    ['L', 23, 25, 27, 31],
    ['R', 24, 26, 28, 32],
  ]) {
    const thighBone = bones[`thigh_${sideTag}`];
    const shinBone = bones[`shin_${sideTag}`];
    const footBone = bones[`foot_${sideTag}`];
    const toeBone = bones[`toe_${sideTag}`];

    let kneePole = new THREE.Vector3(pts[kIdx].x - pts[hIdx].x, 0, Math.max(0.18, pts[kIdx].z - pts[hIdx].z));
    if (kneePole.lengthSq() < 1e-4) kneePole.copy(pelvisFwd);
    else kneePole.normalize();

    const hipWorld = tmpWorldPos;
    if (thighBone) thighBone.getWorldPosition(hipWorld);
    else hipWorld.set(pts[hIdx].x + rootX, pts[hIdx].y, pts[hIdx].z);

    const ankleHeight = pts[aIdx].y;
    const rawPose = Array.isArray(frame.pose_world) ? frame.pose_world[aIdx] : null;
    const rawSpeedX = Array.isArray(rawPose) && Number.isFinite(Number(rawPose[0]))
      ? Number(rawPose[0]) * TORSO_TO_METERS
      : pts[aIdx].x;
    const rawSpeedZ = Array.isArray(rawPose) && Number.isFinite(Number(rawPose[2]))
      ? -Number(rawPose[2]) * TORSO_TO_METERS
      : pts[aIdx].z;
    const contact = footContact[sideTag].update({
      localX: pts[aIdx].x,
      localZ: pts[aIdx].z,
      speedLocalX: rawSpeedX,
      speedLocalZ: rawSpeedZ,
      rootX,
      heightTorso: footHeights[sideTag],
      hipX: hipWorld.x,
      hipY: hipWorld.y,
      hipZ: hipWorld.z,
      ankleY: ankleHeight,
      reachM: REST_THIGH_LEN + REST_SHIN_LEN,
      dtS,
      snap: snapContacts,
    });

    // Contact positions are world-space; the IK solves in character-local space so
    // the root transform can move the body while the pin holds the foot.
    const ankleTarget = new THREE.Vector3(contact.x - rootX, ankleHeight, contact.z);
    const hipLocal = new THREE.Vector3(hipWorld.x - rootX, hipWorld.y, hipWorld.z);
    const isPlanted = contact.locked;

    const reachM = REST_THIGH_LEN + REST_SHIN_LEN;
    const rawLen = hipLocal.distanceTo(ankleTarget);
    lastIk[sideTag] = {
      rawLen,
      reachM,
      clamped: rawLen > reachM - 0.004,
      targetX: ankleTarget.x + rootX,
      targetY: ankleTarget.y,
      targetZ: ankleTarget.z,
    };

    const ik = solveTwoBoneLegIK(hipLocal, ankleTarget, REST_THIGH_LEN, REST_SHIN_LEN, kneePole);
    aimLimbBone(thighBone, REST_BASIS[`thigh${sideTag}`], hipLocal, ik.kneePos, kneePole);
    aimLimbBone(shinBone, REST_BASIS[`shin${sideTag}`], ik.kneePos, ik.anklePos, kneePole);

    let footPitch = 0;
    if (footBone) {
      const footDir = pts[fIdx].clone().sub(pts[aIdx]);
      if (footDir.lengthSq() > 1e-5) {
        footDir.normalize();
        if (isPlanted) {
          footDir.y = clamp(footDir.y, -0.32, 0.35);
          footDir.normalize();
        }
        footPitch = Math.asin(clamp(footDir.y, -0.9, 0.9));
        const fSide = new THREE.Vector3().crossVectors(UP, footDir);
        if (fSide.lengthSq() < 1e-5) fSide.copy(pelvisRight);
        else fSide.normalize();
        const fUp = new THREE.Vector3().crossVectors(footDir, fSide).normalize();
        tmpMatA.makeBasis(fSide, fUp, footDir);
        setBoneWorldQuaternion(footBone, tmpQuatB.setFromRotationMatrix(tmpMatA));
      }
    }
    if (toeBone) {
      // Metatarsal counter-flexion keeps the ball of the foot planted flat during heel raises & Mettu
      const toeFlex = isPlanted ? clamp(footPitch * 0.72, -0.52, 0.52) : clamp(footPitch * 0.25, -0.35, 0.35);
      toeBone.rotation.set(toeFlex, 0, 0);
    }
  }

  // 6. Ground lowest foot cleanly onto stage floor + jumpY so dancer never floats or sinks
  hipsBone.updateWorldMatrix(true, true);
  let minAnkleY = Infinity;
  let ankleLX = hipCenter.x;
  let ankleLZ = hipCenter.z;
  let ankleRX = hipCenter.x;
  let ankleRZ = hipCenter.z;
  if (bones.foot_L) {
    bones.foot_L.getWorldPosition(tmpWorldPos);
    minAnkleY = Math.min(minAnkleY, tmpWorldPos.y);
    ankleLX = tmpWorldPos.x;
    ankleLZ = tmpWorldPos.z;
  }
  if (bones.foot_R) {
    bones.foot_R.getWorldPosition(tmpWorldPos2);
    minAnkleY = Math.min(minAnkleY, tmpWorldPos2.y);
    ankleRX = tmpWorldPos2.x;
    ankleRZ = tmpWorldPos2.z;
  }
  if (Number.isFinite(minAnkleY)) {
    const desiredAnkleFloor = 0.068 + clamp(jumpY, 0, 0.8) * TORSO_TO_METERS;
    hipsBone.position.y += desiredAnkleFloor - minAnkleY;
    hipsBone.updateWorldMatrix(true, true);
  }

  // Keep lightweight proxy joints updated for snapshot()
  if (dancer && dancer.joints) {
    const syncProxy = (proxy, boneName) => {
      if (bones[boneName]) {
        bones[boneName].getWorldPosition(proxy.position);
      }
    };
    hipsBone.getWorldPosition(dancer.torsoGroup.position);
    hipsBone.getWorldPosition(dancer.skirtGroup.position);
    syncProxy(dancer.headGroup, 'head');
    syncProxy(dancer.joints.wrL, 'hand_L');
    syncProxy(dancer.joints.wrR, 'hand_R');
    syncProxy(dancer.joints.anL, 'foot_L');
    syncProxy(dancer.joints.anR, 'foot_R');
  }

  return { ankleLX, ankleLZ, ankleRX, ankleRZ };
}

function updateFrame(frame, opts = {}) {
  if (!ready || !dancer) return;

  const frameT = Number(frame.t) || 0;
  const rawDelta = Math.abs(frameT - lastFrameTime);
  // A large forward/backward jump is a seek, a loop or a new job -- not motion.
  // Settle every filter in one step so the requested pose is shown immediately.
  const snap = !smoothedPoints || !Number.isFinite(rawDelta) || rawDelta > POSE_RESYNC_JUMP_S;
  const dt = snap ? 0 : clamp(rawDelta, 0.001, 0.1);
  lastFrameTime = frameT;

  const extracted = extractPoints(frame, dt, snap);
  if (!extracted) return;

  const { pts, hipCenter, kneeCenter, rootX } = extracted;
  const beatPulse = clamp(Number(opts.beatPulse) || 0, 0, 1);
  const onsetPulse = clamp(Number(opts.onsetPulse) || 0, 0, 1);
  const isSam = Boolean(opts.isSam);
  const rigOpts = {
    ...opts,
    dtS: dt || 1 / 60,
    snap,
  };

  // Root motion: one transform for the whole dancer. Recorded landmarks stay
  // character-local, so planted feet are not dragged by the body's lateral travel.
  if (glbRig) glbRig.root.position.x = rootX;

  let anklePos = { ankleLX: pts[31].x + rootX, ankleLZ: pts[31].z, ankleRX: pts[32].x + rootX, ankleRZ: pts[32].z };
  if (glbRig) {
    anklePos = updateGlbSkeleton(glbRig, extracted, frame, rigOpts);
  } else {
    // Fallback coordinate snapshot update when running in headless Node without GLB fetch
    dancer.torsoGroup.position.copy(hipCenter).lerp(extracted.chest, 0.5);
    dancer.skirtGroup.position.copy(hipCenter).lerp(kneeCenter, 0.15);
    dancer.headGroup.position.copy(pts[0]);
    dancer.torsoGroup.position.x += rootX;
    dancer.skirtGroup.position.x += rootX;
    dancer.headGroup.position.x += rootX;
    dancer.joints.wrL.position.copy(pts[15]);
    dancer.joints.wrR.position.copy(pts[16]);
    dancer.joints.anL.position.copy(pts[27]);
    dancer.joints.anR.position.copy(pts[28]);
    for (const p of [dancer.joints.wrL, dancer.joints.wrR, dancer.joints.anL, dancer.joints.anR]) {
      p.position.x += rootX;
    }
  }

  // Foot-strike & Tala beat pulse ripples on the stage floor
  const flY = Number(frame.foot_l_y) || 0;
  const frY = Number(frame.foot_r_y) || 0;
  if (snap) {
    prevFootLY = flY;
    prevFootRY = frY;
  }
  if (prevFootLY > 0.10 && flY <= 0.075) stampPulseL = 1.0;
  if (prevFootRY > 0.10 && frY <= 0.075) stampPulseR = 1.0;
  prevFootLY = flY;
  prevFootRY = frY;
  stampPulseL = Math.max(0, stampPulseL - dt * 3.0);
  stampPulseR = Math.max(0, stampPulseR - dt * 3.0);

  if (stageFloor) {
    const activePulse = Math.max(beatPulse, onsetPulse * 0.7);
    stageFloor.contactShadow.position.x = hipCenter.x + rootX;
    stageFloor.contactShadow.position.z = hipCenter.z;
    stageFloor.beatRing.position.x = hipCenter.x + rootX;
    stageFloor.beatRing.position.z = hipCenter.z;
    const pulseScale = 1 + (1 - activePulse) * (isSam ? 1.15 : 0.78);
    stageFloor.beatRing.scale.set(pulseScale, 1, pulseScale);
    stageFloor.pulseMat.opacity = activePulse * (isSam ? 0.75 : 0.45);

    const updateRipple = (ripple, ax, az, pulse) => {
      ripple.mesh.position.x = ax;
      ripple.mesh.position.z = az;
      const s = 1 + (1 - pulse) * 1.45;
      ripple.mesh.scale.set(s, 1, s);
      ripple.mat.opacity = pulse * 0.68;
    };
    updateRipple(stageFloor.stampL, anklePos.ankleLX, anklePos.ankleLZ, stampPulseL);
    updateRipple(stageFloor.stampR, anklePos.ankleRX, anklePos.ankleRZ, stampPulseR);
  }

  // Gentle cinematography camera tracking & subtle Abhinaya focus push-in
  if (camera) {
    const affect = String(opts.affectLabel || 'flowing').toLowerCase();
    const targetPush = currentFraming === 'wide' ? 0 : (affect === 'calm' ? -0.10 : affect === 'flowing' ? -0.05 : 0);
    const camAlpha = opts.snap ? 1 : smoothingAlpha(dt || 1 / 60, 0.45);
    smoothedCamX += (rootX * 0.28 - smoothedCamX) * camAlpha;
    smoothedCamZoom += (targetPush - smoothedCamZoom) * camAlpha;
    applyCameraFraming(smoothedCamX, smoothedCamZoom);
  }

  renderer.render(scene, camera);
}

function applyCameraFraming(offsetX = 0, zoomDelta = 0) {
  if (!camera) return;
  const aspectPad = Math.max(0, 1.08 - (camera.aspect || 1)) * 0.85;
  const target = new THREE.Vector3(offsetX, 0.79, 0);
  if (currentFraming === 'upper') {
    camera.position.set(offsetX, 1.12, 2.24 + aspectPad * 0.55 + zoomDelta);
    target.set(offsetX, 1.08, 0);
  } else if (currentFraming === 'wide') {
    camera.position.set(offsetX, 1.02, 3.55 + aspectPad + zoomDelta);
    target.set(offsetX, 0.82, 0);
  } else {
    camera.position.set(offsetX, 0.96, 3.05 + aspectPad + zoomDelta);
  }
  camera.lookAt(target);
}

function setFraming(mode) {
  currentFraming = mode === 'upper' || mode === 'wide' ? mode : 'full';
  if (!camera) return;
  applyCameraFraming(smoothedCamX, smoothedCamZoom);
  if (scene && renderer) renderer.render(scene, camera);
}

function resize(width, height) {
  if (!renderer || !camera) return;
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  applyCameraFraming(smoothedCamX, smoothedCamZoom);
  camera.updateProjectionMatrix();
  if (ready) renderer.render(scene, camera);
}

async function loadHumanGlb() {
  const loader = new GLTFLoader();
  const gltf = await loader.loadAsync(HUMAN_GLB_URL);
  const root = gltf.scene;
  const bones = {};
  const faceMeshes = [];
  root.traverse((obj) => {
    if (obj.isBone) bones[obj.name] = obj;
    if (obj.isMesh) {
      obj.frustumCulled = false;
      if (obj.morphTargetInfluences && obj.morphTargetInfluences.length > 0) {
        faceMeshes.push(obj);
      }
      const m = obj.material;
      if (m && m.isMeshStandardMaterial) {
        const isAlphaCard = m.name === 'HairCards' || m.name === 'EyelashCards';
        const pm = new THREE.MeshPhysicalMaterial({
          name: m.name,
          color: m.color ? m.color.clone() : new THREE.Color(0xffffff),
          map: m.map || null,
          normalMap: m.normalMap || null,
          normalScale: m.normalScale ? m.normalScale.clone() : new THREE.Vector2(1, 1),
          emissive: m.emissive ? m.emissive.clone() : new THREE.Color(0x000000),
          roughness: m.roughness,
          metalness: m.metalness,
          side: m.side,
          transparent: isAlphaCard ? true : Boolean(m.transparent),
          depthWrite: isAlphaCard ? false : Boolean(m.depthWrite !== false),
          alphaTest: isAlphaCard ? 0.02 : m.alphaTest,
        });
        if (m.name === 'CrimsonSilk') {
          pm.sheen = 0.78;
          pm.sheenRoughness = 0.42;
          pm.sheenColor = new THREE.Color(0xff9aa8);
        } else if (m.name === 'SkinFace' || m.name === 'SkinBody') {
          pm.sheen = 0.24;
          pm.sheenRoughness = 0.68;
          pm.sheenColor = new THREE.Color(0xffcfb4);
          pm.clearcoat = 0.04;
          pm.clearcoatRoughness = 0.65;
        } else if (m.name === 'Eye') {
          pm.clearcoat = 0.92;
          pm.clearcoatRoughness = 0.06;
        }
        obj.castShadow = !isAlphaCard;
        obj.receiveShadow = !isAlphaCard;
        obj.material = pm;
      }
    }
  });
  return { root, bones, faceMeshes };
}

async function load(options) {
  const { mount: mountEl } = options || {};
  if (!mountEl) throw new Error('Missing 3D stage mount');
  if (!window.WebGLRenderingContext) throw new Error('WebGL is not available');
  dispose();

  mount = mountEl;
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
  renderer.setClearColor(0x160c0f, 1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.10;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  mount.appendChild(renderer.domElement);

  scene = new THREE.Scene();
  scene.fog = new THREE.Fog(0x160c0f, 4.2, 8.5);

  camera = new THREE.PerspectiveCamera(34, 1, 0.05, 30);
  camera.position.set(0, 0.96, 3.05);
  camera.lookAt(0, 0.79, 0);

  // Warm theatrical Arangetram stage lighting + eye-level beauty fill matching Srija Ramakrishna video
  scene.add(new THREE.HemisphereLight(0xfff2e0, 0x381718, 1.70));
  const key = new THREE.DirectionalLight(0xffe6ca, 2.20);
  key.position.set(1.3, 2.3, 3.0);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  key.shadow.camera.near = 0.5;
  key.shadow.camera.far = 8.0;
  key.shadow.camera.left = -1.35;
  key.shadow.camera.right = 1.35;
  key.shadow.camera.top = 1.95;
  key.shadow.camera.bottom = -0.35;
  key.shadow.bias = -0.0006;
  scene.add(key);
  const beautyFill = new THREE.DirectionalLight(0xffe8d6, 1.40);
  beautyFill.position.set(0.0, 1.48, 2.5);
  scene.add(beautyFill);
  const fill = new THREE.DirectionalLight(0xf6cfb4, 0.90);
  fill.position.set(-1.3, 1.4, 2.3);
  scene.add(fill);
  const rim = new THREE.DirectionalLight(0xf4be58, 1.25);
  rim.position.set(-1.6, 2.0, -1.7);
  scene.add(rim);

  stageFloor = buildStageFloor();
  scene.add(stageFloor.floorGroup);

  dancer = buildDancer();
  scene.add(dancer.group);

  try {
    glbRig = await loadHumanGlb();
    scene.add(glbRig.root);
  } catch (err) {
    glbRig = null;
    if (typeof window.fetch === 'function') {
      throw err;
    }
  }

  ready = true;
  mount.classList.add('is-active');
  renderer.render(scene, camera);
  return { articulated: true, humanMesh: Boolean(glbRig) };
}

function snapshot() {
  if (!ready || !dancer) return null;
  const pos = (obj) => [obj.position.x, obj.position.y, obj.position.z].map((v) => Number(v.toFixed(4)));
  const worldPos = (name) => {
    const bone = glbRig && glbRig.bones ? glbRig.bones[name] : null;
    if (!bone) return null;
    const v = new THREE.Vector3();
    bone.getWorldPosition(v);
    return [v.x, v.y, v.z].map((n) => Number(n.toFixed(4)));
  };
  const worldQuat = (name) => {
    const bone = glbRig && glbRig.bones ? glbRig.bones[name] : null;
    if (!bone) return null;
    const q = new THREE.Quaternion();
    bone.getWorldQuaternion(q);
    return [q.x, q.y, q.z, q.w].map((n) => Number(n.toFixed(4)));
  };
  return {
    ready,
    torso: pos(dancer.torsoGroup),
    skirt: pos(dancer.skirtGroup),
    head: pos(dancer.headGroup),
    leftWrist: pos(dancer.joints.wrL),
    rightWrist: pos(dancer.joints.wrR),
    leftAnkle: pos(dancer.joints.anL),
    rightAnkle: pos(dancer.joints.anR),
    // Contact diagnostics: world-space pin state and IK reach for both legs.
    contacts: {
      L: footContact.L.snapshot(),
      R: footContact.R.snapshot(),
    },
    ik: {
      L: { ...lastIk.L },
      R: { ...lastIk.R },
    },
    root: glbRig ? pos(glbRig.root) : null,
    // Smoothing diagnostics: character-local landmark targets actually sent to
    // the rig. Comparing these across display rates separates filter error from
    // contact/IK error.
    pose: smoothedPoints
      ? smoothedPoints.map((v) => [v.x, v.y, v.z].map((n) => Number(n.toFixed(4))))
      : null,
    hands: {
      hand_L: { pos: worldPos('hand_L'), quat: worldQuat('hand_L') },
      hand_R: { pos: worldPos('hand_R'), quat: worldQuat('hand_R') },
      indexTip_L: { pos: worldPos('index3_L'), quat: worldQuat('index3_L') },
      indexTip_R: { pos: worldPos('index3_R'), quat: worldQuat('index3_R') },
      thumbTip_L: { pos: worldPos('thumb3_L'), quat: worldQuat('thumb3_L') },
      thumbTip_R: { pos: worldPos('thumb3_R'), quat: worldQuat('thumb3_R') },
    },
  };
}

function setVisible(active) {
  if (mount) mount.style.visibility = active ? 'visible' : 'hidden';
}

function dispose() {
  ready = false;
  currentFraming = 'full';
  smoothedCamX = 0;
  smoothedCamZoom = 0;
  if (glbRig) glbRig.root.position.x = 0;
  glbRig = null;
  smoothedPoints = null;
  prevPointTargets = null;
  smoothedTravelX = 0;
  prevTravelTarget = 0;
  smoothedJumpY = 0;
  prevJumpTarget = 0;
  prevTravelX = 0;
  prevJumpY = 0;
  smoothedGazeX = 0;
  smoothedGazeY = 0;
  smoothedSmile = 0.25;
  smoothedBrowRaise = 0.1;
  smoothedBrowFocus = 0.0;
  smoothedArkit.fill(0);
  for (const s of Object.values(springStates)) {
    s.rx = 0; s.rz = 0; s.vx = 0; s.vz = 0;
  }
  prevFootLY = 0;
  prevFootRY = 0;
  stampPulseL = 0;
  stampPulseR = 0;
  lastFrameTime = 0;
  prevHandNorm.L.set(0, 0, 1);
  prevHandNorm.R.set(0, 0, 1);
  resetHandContinuity();
  footContact.L.reset();
  footContact.R.reset();
  lastIk = { L: emptyIk(), R: emptyIk() };
  if (mount) {
    mount.classList.remove('is-active');
    mount.innerHTML = '';
  }
  if (renderer) {
    renderer.dispose();
    renderer.domElement.remove();
  }
  renderer = null;
  scene = null;
  camera = null;
  dancer = null;
  stageFloor = null;
  mount = null;
}

const api = {
  load,
  update: updateFrame,
  resize,
  setFraming,
  snapshot,
  setVisible,
  dispose,
  resetHandContinuity,
  getCanvas: () => (renderer ? renderer.domElement : null),
  get ready() { return ready; },
};

window.NatyaDancer3D = api;

export default api;
