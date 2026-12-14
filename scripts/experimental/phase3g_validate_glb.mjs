/**
 * Phase 3G.1 structural validation for the 75-bone Nritya GLB.
 *
 * Loads the production copy through the same Three.js 0.160.1 GLTFLoader used by
 * the frontend, then checks the skeleton contract, skin weights, inverse bind
 * matrices, PSD morph targets, and material inventory. Writes JSON evidence.
 *
 * Run: node scripts/experimental/phase3g_validate_glb.mjs
 */

import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../..');
const FRONTEND = path.join(ROOT, 'frontend');
const MODELS_DIR = path.join(FRONTEND, 'public', 'models');
const OUT_DIR = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3g');
const OUT_JSON = path.join(OUT_DIR, 'phase3g_glb_structure.json');
const THREE_MODULE = pathToFileURL(path.join(FRONTEND, 'node_modules', 'three', 'build', 'three.module.js')).href;
const GLTF_LOADER = pathToFileURL(path.join(FRONTEND, 'node_modules', 'three', 'examples', 'jsm', 'loaders', 'GLTFLoader.js')).href;
const EXPECTED_PSD = [
  'PSD_Axilla_Abduct_L',
  'PSD_Axilla_Abduct_R',
  'PSD_Axilla_Adduct_L',
  'PSD_Axilla_Adduct_R',
];

const MIME = { '.glb': 'model/gltf-binary', '.json': 'application/json' };

function startServer(dir) {
  const server = http.createServer((req, res) => {
    const clean = decodeURIComponent((req.url || '/').split('?')[0]).replace(/^\/+/, '');
    const file = path.resolve(dir, clean);
    if (!file.startsWith(dir + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) {
      res.writeHead(404);
      res.end('not found');
      return;
    }
    res.writeHead(200, {
      'Content-Type': MIME[path.extname(file).toLowerCase()] || 'application/octet-stream',
      'Content-Length': String(fs.statSync(file).size),
    });
    fs.createReadStream(file).pipe(res);
  });
  return new Promise((resolve, reject) => {
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => resolve(server));
  });
}

function round(value, digits = 6) {
  return Number(value.toFixed(digits));
}

async function main() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  if (typeof globalThis.ProgressEvent === 'undefined') {
    globalThis.ProgressEvent = class ProgressEvent {
      constructor(type, init = {}) {
        this.type = type;
        this.lengthComputable = Boolean(init.lengthComputable);
        this.loaded = init.loaded ?? 0;
        this.total = init.total ?? 0;
      }
    };
  }
  const THREE = await import(THREE_MODULE);
  const { GLTFLoader } = await import(GLTF_LOADER);

  const file = path.join(MODELS_DIR, 'nritya_dancer_v2.glb');
  const server = await startServer(MODELS_DIR);
  const port = server.address().port;
  const loader = new GLTFLoader();
  const t0 = performance.now();
  const gltf = await loader.loadAsync(`http://127.0.0.1:${port}/nritya_dancer_v2.glb`);
  const loadTimeMs = performance.now() - t0;
  server.close();

  const skinnedMeshes = [];
  const bones = new Set();
  const materials = new Set();
  const meshNames = [];
  gltf.scene.traverse((obj) => {
    if (obj instanceof THREE.Bone) bones.add(obj.name);
    if (obj instanceof THREE.Mesh) {
      meshNames.push(obj.name);
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const mat of mats) if (mat) materials.add(mat.name);
      if (obj instanceof THREE.SkinnedMesh) skinnedMeshes.push(obj);
    }
  });

  const skinJointCounts = skinnedMeshes.map((m) => m.skeleton.bones.length);
  const roots = [];
  for (const mesh of skinnedMeshes) {
    for (const bone of mesh.skeleton.bones) {
      if (!bone.parent || !(bone.parent instanceof THREE.Bone)) roots.push(bone.name);
    }
  }
  const uniqueRoots = [...new Set(roots)];

  let ibmNaNCount = 0;
  let weightSumMin = Infinity;
  let weightSumMax = -Infinity;
  let invalidWeightSums = 0;
  let maxInfluences = 0;
  let nanWeightCount = 0;
  let vertexCount = 0;
  for (const mesh of skinnedMeshes) {
    for (const ibm of mesh.skeleton.boneInverses) {
      for (const v of ibm.elements) if (!Number.isFinite(v)) ibmNaNCount += 1;
    }
    const weights = mesh.geometry.getAttribute('skinWeight');
    if (!weights) continue;
    vertexCount += weights.count;
    for (let i = 0; i < weights.count; i += 1) {
      let sum = 0;
      let influences = 0;
      for (let c = 0; c < weights.itemSize; c += 1) {
        const w = weights.getComponent(i, c);
        if (!Number.isFinite(w)) nanWeightCount += 1;
        else {
          sum += w;
          if (w > 1e-6) influences += 1;
        }
      }
      if (sum < weightSumMin) weightSumMin = sum;
      if (sum > weightSumMax) weightSumMax = sum;
      if (Math.abs(sum - 1) > 1e-3) invalidWeightSums += 1;
      if (influences > maxInfluences) maxInfluences = influences;
    }
  }

  const morphTargets = {};
  for (const mesh of skinnedMeshes) {
    if (mesh.morphTargetDictionary) {
      for (const [name, index] of Object.entries(mesh.morphTargetDictionary)) {
        morphTargets[name] = { mesh: mesh.name, index };
      }
    }
  }

  // Evaluate actual skinned rest-pose world vertex bounds rather than unskinned raw geometry bounds.
  for (const mesh of skinnedMeshes) {
    mesh.skeleton.pose();
  }
  gltf.scene.updateMatrixWorld(true);
  for (const mesh of skinnedMeshes) {
    mesh.skeleton.update();
  }

  let minY = Infinity;
  let maxY = -Infinity;
  const vTmp = new THREE.Vector3();
  for (const mesh of skinnedMeshes) {
    const posAttr = mesh.geometry.getAttribute('position');
    if (!posAttr) continue;
    for (let i = 0; i < posAttr.count; i += 1) {
      mesh.getVertexPosition(i, vTmp);
      vTmp.applyMatrix4(mesh.matrixWorld);
      if (vTmp.y < minY) minY = vTmp.y;
      if (vTmp.y > maxY) maxY = vTmp.y;
    }
  }

  // Verify embedded material textures (if any) have valid loaded image dimensions and zero external broken links.
  const textureSlots = [];
  let brokenTextures = 0;
  gltf.scene.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh)) return;
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const mat of mats) {
      if (!mat) continue;
      for (const slot of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'emissiveMap', 'aoMap', 'alphaMap']) {
        const tex = mat[slot];
        if (tex) {
          const w = tex.image?.width ?? 0;
          const h = tex.image?.height ?? 0;
          textureSlots.push({ material: mat.name, slot, width: w, height: h });
          if (w <= 0 || h <= 0) brokenTextures += 1;
        }
      }
    }
  });

  // Also compare Three.js GLB bone rest world positions against Phase 3D Blender reference snapshot.
  const parityRefPath = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3d', 'phase3d_blender_parity_ref.json');
  let blenderRestBoneParityMaxMm = null;
  if (fs.existsSync(parityRefPath)) {
    const parityRef = JSON.parse(fs.readFileSync(parityRefPath, 'utf-8'));
    const u01 = Array.isArray(parityRef?.embedded_12_poses)
      ? parityRef.embedded_12_poses.find((p) => p?.pose_id === 'U01_neutral_apose')
      : null;
    const expectedBones = u01?.bones_gltf_m;
    if (expectedBones && typeof expectedBones === 'object') {
      const mixer = new THREE.AnimationMixer(gltf.scene);
      for (const clip of gltf.animations) {
        const action = mixer.clipAction(clip);
        action.play();
        action.time = 0;
      }
      mixer.update(0);
      gltf.scene.updateMatrixWorld(true);
      const boneByName = new Map();
      gltf.scene.traverse((obj) => {
        if (obj instanceof THREE.Bone) boneByName.set(obj.name, obj);
      });
      const resolveBone = (name) =>
        boneByName.get(name) || boneByName.get(THREE.PropertyBinding.sanitizeNodeName(name));
      let worstM = 0;
      for (const [bName, coords] of Object.entries(expectedBones)) {
        const bone = resolveBone(bName);
        if (!bone || !Array.isArray(coords)) continue;
        bone.getWorldPosition(vTmp);
        const d = vTmp.distanceTo(new THREE.Vector3(coords[0], coords[1], coords[2]));
        if (d > worstM) worstM = d;
      }
      blenderRestBoneParityMaxMm = round(worstM * 1000, 4);
      mixer.stopAllAction();
    }
  }

  const structure = {
    generatedAt: new Date().toISOString(),
    source: 'frontend/public/models/nritya_dancer_v2.glb',
    threeVersion: THREE.REVISION,
    fileBytes: fs.statSync(file).size,
    loadTimeMs: round(loadTimeMs, 2),
    animationCount: gltf.animations.length,
    animationNames: gltf.animations.map((a) => a.name),
    animationDurations: gltf.animations.map((a) => round(a.duration, 4)),
    skinCount: skinnedMeshes.length,
    skinJointCounts,
    uniqueBoneCount: bones.size,
    roots: uniqueRoots,
    allBones: [...bones],
    ibmNaNCount,
    weightSumMin: round(weightSumMin, 6),
    weightSumMax: round(weightSumMax, 6),
    invalidWeightSums,
    maxInfluences,
    nanWeightCount,
    skinnedVertexCount: vertexCount,
    morphTargets,
    expectedPsdPresent: EXPECTED_PSD.every((name) => Boolean(morphTargets[name])),
    meshNames,
    materials: [...materials],
    textureSlotsCount: textureSlots.length,
    brokenTextures,
    restBoundingBoxY: [round(minY, 4), round(maxY, 4)],
    restHeightM: round(maxY - minY, 4),
    blenderRestBoneParityMaxMm,
  };

  fs.writeFileSync(OUT_JSON, `${JSON.stringify(structure, null, 2)}\n`);
  console.log(JSON.stringify(structure, null, 2));
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
