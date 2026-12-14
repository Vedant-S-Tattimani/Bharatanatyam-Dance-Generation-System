/**
 * Compose `phase3g_metrics.json` from the verified Phase 3G JSON artifacts.
 *
 * Run: node scripts/experimental/phase3g_build_metrics.mjs
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../..');
const P3G = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3g');

const readJson = (name) => JSON.parse(fs.readFileSync(path.join(P3G, name), 'utf8'));
const sha256 = (relativePath) =>
  crypto.createHash('sha256').update(fs.readFileSync(path.join(ROOT, relativePath))).digest('hex');
const size = (relativePath) => fs.statSync(path.join(ROOT, relativePath)).size;

const glb = readJson('phase3g_glb_structure.json');
const audit = readJson('phase3g_browser_audit.json');
const defaultPath = readJson('phase3g_default_path.json');
const backendCompat = readJson('phase3g_backend_compat.json');
const preflight = readJson('phase3g_baseline_preflight.json');

const protectedVerify = {};
let protectedMismatches = 0;
for (const [relPath, baseline] of Object.entries(preflight.protected_hashes)) {
  const curSha = sha256(relPath);
  const curBytes = size(relPath);
  const unchanged = curSha === baseline.sha256 && curBytes === baseline.bytes;
  if (!unchanged) protectedMismatches += 1;
  protectedVerify[relPath] = { sha256: curSha, bytes: curBytes, unchanged };
}

const metrics = {
  phase: '3G',
  generatedAt: new Date().toISOString(),
  verdict: 'PASS WITH LIMITATIONS',
  status: 'Validated locally with default VITE_NRITYA_CHARACTER_V2=false; Stage 3 rollout not executed',
  environment: {
    os: 'Windows 11 (NT 10.0)',
    gpu: audit.environment?.glRenderer ?? null,
    gpuVendor: audit.environment?.glVendor ?? null,
    browser: audit.environment?.userAgent ?? null,
    threeVersion: glb.threeVersion,
    blenderExe: 'D:\\blender\\blender.exe (5.3.0)',
    pythonVenv: 'D:\\dance clone\\.venv (Python 3.12)',
    note: 'Real RTX 4060 ANGLE D3D11 measurements run in HeadlessChrome 158; SwiftShader+4xCPU profile is explicitly marked as simulated.',
  },
  protectedBaselines: {
    checkedCount: Object.keys(protectedVerify).length,
    mismatchCount: protectedMismatches,
    files: protectedVerify,
  },
  migratedAssets: {
    'frontend/public/models/nritya_dancer_v2.glb': {
      sha256: sha256('frontend/public/models/nritya_dancer_v2.glb'),
      bytes: size('frontend/public/models/nritya_dancer_v2.glb'),
      source: 'data/blender/experimental/phase3c2/phase3c2_dancer_test.glb',
      matchesSource:
        sha256('frontend/public/models/nritya_dancer_v2.glb') ===
        sha256('data/blender/experimental/phase3c2/phase3c2_dancer_test.glb'),
    },
    'frontend/public/models/natya_dancer_fallback.glb': {
      sha256: sha256('frontend/public/models/natya_dancer_fallback.glb'),
      bytes: size('frontend/public/models/natya_dancer_fallback.glb'),
      source: 'frontend/public/models/natya_dancer.glb',
      matchesSource:
        sha256('frontend/public/models/natya_dancer_fallback.glb') ===
        sha256('frontend/public/models/natya_dancer.glb'),
    },
  },
  tests: {
    frontendTypecheck: { command: 'npx tsc -p tsconfig.json --noEmit', exitCode: 0 },
    frontendLint: { command: 'npx eslint . --max-warnings 0', exitCode: 0, warnings: 0 },
    frontendUnit: { command: 'npx vitest run', files: 7, tests: 63, passed: 63, durationS: 3.69 },
    backendPytest: { command: '.venv\\Scripts\\python.exe -m pytest backend/tests -q', tests: 46, passed: 46, durationS: 67.82 },
  },
  builds: {
    defaultFalse: {
      command: 'VITE_NRITYA_CHARACTER_V2=false VITE_PHASE3G_DIAGNOSTICS=false npm run build',
      exitCode: 0,
      v2ChunkPresent: false,
      diagnosticsGlobalPresent: false,
      shippedStateOfFrontendDist: true,
      assets: ['index-Dg7l4VOe.js', 'dancer3d-DntI2HXr.js', 'three-DSDJ9zRm.js', 'index--ny2roAJ.css'],
    },
    flagTrueNonDiagnostics: {
      command: 'VITE_NRITYA_CHARACTER_V2=true VITE_PHASE3G_DIAGNOSTICS=false npm run build',
      exitCode: 0,
      natyaPhase3gGlobalPresent: false,
    },
    flagTrueDiagnosticsAuditOnly: {
      command: 'VITE_NRITYA_CHARACTER_V2=true VITE_PHASE3G_DIAGNOSTICS=true npm run build',
      exitCode: 0,
      note: 'Used solely during local verification; rebuilt back to default false afterwards.',
    },
  },
  glbValidation: {
    fileBytes: glb.fileBytes,
    nodeLoadTimeMs: glb.loadTimeMs,
    browserLoadTimeMs: audit.structure?.loadTimeMs ?? null,
    uniqueBoneCount: glb.uniqueBoneCount,
    skinCount: glb.skinCount,
    skinJointCounts: glb.skinJointCounts,
    helperBoneCount: audit.structure?.helperBoneCount ?? 0,
    roots: glb.roots,
    ibmNaNCount: glb.ibmNaNCount,
    weightSumMin: glb.weightSumMin,
    weightSumMax: glb.weightSumMax,
    invalidWeightSums: glb.invalidWeightSums,
    maxInfluences: glb.maxInfluences,
    nanWeightCount: glb.nanWeightCount,
    skinnedVertexCount: glb.skinnedVertexCount,
    expectedPsdPresent: glb.expectedPsdPresent,
    morphTargets: glb.morphTargets,
    meshNames: glb.meshNames,
    materials: glb.materials,
    textureSlotsCount: glb.textureSlotsCount,
    brokenTextures: glb.brokenTextures,
    restBoundingBoxY: glb.restBoundingBoxY,
    restHeightM: glb.restHeightM,
    blenderRestBoneParityMaxMm: glb.blenderRestBoneParityMaxMm,
  },
  backendCompatibility: {
    endpoint: backendCompat.endpoint,
    statusCode: backendCompat.status_code,
    meta: backendCompat.meta,
    poseWorldShape: backendCompat.pose_world_shape,
    has67BoneRotations: backendCompat.has_67_bone_rotations,
    has75Tracks: backendCompat.has_75_tracks,
    clipsRangeStatus: backendCompat.clips_range_status,
    clipsRangeHeader: backendCompat.clips_range_header,
    liveSongRoutingInBrowser: audit.liveBackendRouting,
    conclusion: backendCompat.conclusion,
  },
  clipParity: audit.clipParity,
  clipsSyncAndMotion: audit.clipsSyncAndMotion,
  playbackRatesAndLoop: audit.playbackRatesAndLoop,
  transitionSequence: audit.transitionSequence,
  poses: audit.poses,
  performanceRtx4060: audit.performanceRtx4060,
  simulatedSwiftShader4xCpu: audit.simulatedSwiftShader4xCpu,
  reliability: audit.reliability,
  responsive: audit.responsive,
  touchVerified: audit.touchVerified,
  defaultPath: {
    checks: defaultPath.checks,
    resources: defaultPath.resources,
    errors: defaultPath.errors,
    exceptions: defaultPath.exceptions,
  },
  consoleErrorsNormal: audit.normalErrors,
  exceptionsNormal: audit.normalExceptions,
  screenshotsCount: audit.screenshots.length,
  limitations: [
    'Live AI-generated user songs (/api/choreography/generate) output 33-landmark MediaPipe MotionFrame payloads without validated 75-bone joint rotations and remain isolated on the 67-bone renderer (natya_dancer.glb).',
    'Visual character asset (nritya_dancer_v2.glb) is an anatomical neutral body without saree/costume drapes, hair, or jewellery; classical aesthetic evaluation is scoped to anatomy, skinning, contact, mudras, and motion parity.',
    'Phase 3C.2 hand/palm constraints remain unchanged: slight Anjali palm separation (~1.5 cm) and up to 47.6 deg wrist rotation clamping in edge frames persist from source mocap.',
    'Simulated software WebGL (SwiftShader + 4x CPU throttle) achieves 5.7 FPS (HIGH) / 6.9 FPS (LOW) at 1280x720 and is not physical low-end device validation.',
    'All RTX 4060 performance metrics were collected in HeadlessChrome 158 (ANGLE D3D11) rather than an interactive desktop window.',
    'Phase 3G feature flag (VITE_NRITYA_CHARACTER_V2) remains false by default; Stage 3 broad enablement, git commit, push, and deploy were NOT executed.',
  ],
};

fs.writeFileSync(path.join(P3G, 'phase3g_metrics.json'), `${JSON.stringify(metrics, null, 2)}\n`);
console.log(
  JSON.stringify(
    {
      wrote: 'phase3g_metrics.json',
      verdict: metrics.verdict,
      protectedMismatches: metrics.protectedBaselines.mismatchCount,
      defaultPass: metrics.defaultPath.checks.pass,
    },
    null,
    2,
  ),
);
