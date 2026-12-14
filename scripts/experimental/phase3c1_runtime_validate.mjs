/**
 * Part F — Phase 3C.1 Three.js Runtime Regression Runner (Node + Chrome CDP).
 * Loads `data/blender/experimental/phase3c1/phase3c1_dancer_test.glb` in isolated viewer,
 * verifies 75 DEF joints, valid IBMs, skin weights, all 4 `PSD_Axilla_*` morph targets,
 * live `morphTargetInfluences` + `getVertexPosition()` 9-pose parity vs Blender (`<= 0.5mm`),
 * 0 NaN transforms, and 0 console errors, without modifying `frontend/` or `phase3/`.
 *
 * Usage:
 *   node "scripts/experimental/phase3c1_runtime_validate.mjs"
 */

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../..');
const PHASE3C1_DIR = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3c1');
const LAB_DIR = path.join(PHASE3C1_DIR, 'runtime_test');
const TMP_DIR = path.join(ROOT, 'data', 'tmp', 'experimental', 'phase3c1');
const SHOTS_DIR = path.join(TMP_DIR, 'runtime_shots');
const CHROME_PROF = path.join(TMP_DIR, 'chrome_lab_profile');

const CHROME_CANDIDATES = [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
];

const LAB_PORT = 4201;
const CDP_PORT = 9231;

function findBrowser() {
  for (const p of CHROME_CANDIDATES) {
    if (fs.existsSync(p)) return p;
  }
  throw new Error('Neither Chrome nor Edge found on system.');
}

async function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function cdpClient(wsUrl) {
  const ws = new globalThis.WebSocket(wsUrl);
  await new Promise((res, rej) => {
    ws.addEventListener('open', res, { once: true });
    ws.addEventListener('error', rej, { once: true });
  });
  let msgId = 0;
  const pending = new Map();
  const consoleErrors = [];

  ws.addEventListener('message', (ev) => {
    const msg = JSON.parse(String(ev.data));
    if (msg.id && pending.has(msg.id)) {
      const { res, rej } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) rej(new Error(msg.error.message));
      else res(msg.result);
    } else if (msg.method === 'Runtime.exceptionThrown') {
      consoleErrors.push(`Runtime.exception: ${JSON.stringify(msg.params.exceptionDetails?.text)}`);
    } else if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
      consoleErrors.push(`console.error: ${msg.params.args.map((a) => a.value ?? a.description).join(' ')}`);
    }
  });

  function send(method, params = {}) {
    return new Promise((res, rej) => {
      const id = ++msgId;
      pending.set(id, { res, rej });
      ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async function evaluate(expression) {
    const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) {
      throw new Error(`Eval exception: ${JSON.stringify(r.exceptionDetails)}`);
    }
    return r.result?.value;
  }

  await send('Runtime.enable');
  await send('Page.enable');
  return { ws, send, evaluate, consoleErrors };
}

async function main() {
  fs.mkdirSync(SHOTS_DIR, { recursive: true });
  fs.mkdirSync(CHROME_PROF, { recursive: true });

  const browserExe = findBrowser();
  const serverProc = spawn('node', [path.join(LAB_DIR, 'server.mjs')], {
    env: { ...process.env, NRITYA_C1_LAB_PORT: String(LAB_PORT) },
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  await new Promise((res, rej) => {
    const timer = setTimeout(() => rej(new Error('Server listen timeout')), 10000);
    serverProc.stdout.on('data', (chunk) => {
      if (String(chunk).includes('NRITYA_C1_RUNTIME_LAB_LISTENING')) {
        clearTimeout(timer);
        res();
      }
    });
    serverProc.stderr.on('data', (d) => process.stderr.write(d));
  });

  const chromeArgs = [
    '--headless=new',
    '--disable-gpu-sandbox',
    '--enable-webgl',
    '--use-gl=angle',
    '--use-angle=d3d11',
    '--enable-unsafe-swiftshader',
    '--ignore-gpu-blocklist',
    `--remote-debugging-port=${CDP_PORT}`,
    `--user-data-dir=${CHROME_PROF}`,
    '--window-size=1440,900',
    '--no-first-run',
    '--no-default-browser-check',
    `http://127.0.0.1:${LAB_PORT}/`,
  ];
  const chromeProc = spawn(browserExe, chromeArgs, { stdio: 'ignore' });

  let cdp = null;
  try {
    let targetWs = null;
    for (let i = 0; i < 40; i++) {
      try {
        const res = await fetch(`http://127.0.0.1:${CDP_PORT}/json/list`);
        const tabs = await res.json();
        const pageTab = tabs.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
        if (pageTab) {
          targetWs = pageTab.webSocketDebuggerUrl;
          break;
        }
      } catch {}
      await sleep(250);
    }
    if (!targetWs) throw new Error('Timed out waiting for Chrome CDP endpoint');

    cdp = await cdpClient(targetWs);
    let ready = false;
    for (let i = 0; i < 60; i++) {
      ready = await cdp.evaluate('Boolean(window.__RUNTIME_LAB__ && window.__RUNTIME_LAB__.ready)');
      if (ready) break;
      await sleep(250);
    }
    if (!ready) throw new Error('Viewer window.__RUNTIME_LAB__.ready stayed false');

    const structure = await cdp.evaluate('window.__RUNTIME_LAB__.inspectStructure()');
    const parity = await cdp.evaluate('window.__RUNTIME_LAB__.evaluateParity()');
    const perf = await cdp.evaluate('window.__RUNTIME_LAB__.runPerfBenchmark(90)');
    const viewerErrors = await cdp.evaluate('window.__RUNTIME_LAB__.getErrors()');

    await cdp.evaluate(`(() => {
      document.getElementById('btn-wire').click();
      document.getElementById('btn-wire').click();
      document.getElementById('btn-skel').click();
      document.getElementById('btn-skel').click();
    })()`);

    await cdp.evaluate('window.__RUNTIME_LAB__.setSkeletonVisible(false); window.__RUNTIME_LAB__.setHudVisible(false);');
    const shotSpecs = [
      { frame: 0, file: 'c1_three_00_neutral.png', cam: [1.10, 1.05, 2.55, 0.0, 0.85, 0.0] },
      { frame: 2, file: 'c1_three_02_deep_araimandi.png', cam: [1.05, 0.82, 2.50, 0.0, 0.68, 0.0] },
      { frame: 3, file: 'c1_three_03_shoulder_140_psd.png', cam: [0.32, 1.28, 1.05, 0.14, 1.24, 0.0] },
      { frame: 6, file: 'c1_three_06_demi_pointe.png', cam: [1.10, 0.85, 2.45, 0.0, 0.72, 0.0] },
    ];
    const capturedShots = {};
    for (const s of shotSpecs) {
      await cdp.evaluate(`window.__RUNTIME_LAB__.setCameraPose(${s.cam.join(',')})`);
      await cdp.evaluate(`window.__RUNTIME_LAB__.setPoseFrame(${s.frame})`);
      await sleep(100);
      const { data } = await cdp.send('Page.captureScreenshot', { format: 'png' });
      const outP = path.join(SHOTS_DIR, s.file);
      fs.writeFileSync(outP, Buffer.from(data, 'base64'));
      capturedShots[s.file] = path.relative(ROOT, outP);
    }

    const totalErrors = [...viewerErrors, ...cdp.consoleErrors];
    const checks = {
      viewer_loaded_zero_console_errors: totalErrors.length === 0 ? 'PASS' : 'FAIL',
      glb_75_joints_single_root_no_helpers: (
        structure.skinJointCount === 75
        && structure.roots.length === 1
        && structure.roots[0] === 'DEF-spine'
      ) ? 'PASS' : 'FAIL',
      weight_and_ibm_attributes_valid: (
        structure.ibmNaNCount === 0
        && structure.attributes.skinIndexItemSize === 4
        && structure.attributes.skinWeightItemSize === 4
        && structure.attributes.invalidWeightSums === 0
      ) ? 'PASS' : 'FAIL',
      psd_morph_targets_present_and_animated: (
        structure.morphTargetsCount === 4
        && parity.globalMaxMorphInfluenceErr < 0.01
      ) ? 'PASS' : 'FAIL',
      nine_pose_bone_parity_under_0_5mm: parity.globalMaxBoneErrMm < 0.5 ? 'PASS' : 'FAIL',
      nine_pose_vertex_and_morph_parity_under_0_5mm: parity.globalMaxProbeVertErrMm < 0.5 ? 'PASS' : 'FAIL',
      zero_nan_transforms: parity.nanTransformOrVertexCount === 0 ? 'PASS' : 'FAIL',
      performance_benchmarked: perf.measuredFps > 0 ? 'PASS' : 'FAIL',
    };

    const validationJson = {
      schema_version: '1.0',
      phase: 'Phase 3C.1 Part F — Three.js 0.160.1 Runtime Regression',
      browser_executable: browserExe,
      viewer_url: `http://127.0.0.1:${LAB_PORT}/`,
      checks,
      console_errors: totalErrors,
      structure,
      parity,
      performance: perf,
      screenshots: capturedShots,
    };

    const outJson = path.join(PHASE3C1_DIR, 'phase3c1_threejs_validation.json');
    const outMd = path.join(PHASE3C1_DIR, 'phase3c1_threejs_validation_report.md');
    fs.writeFileSync(outJson, JSON.stringify(validationJson, null, 2), 'utf-8');

    const mdLines = [
      '# NRITYA — PHASE 3C.1 PART F: THREE.JS RUNTIME REGRESSION REPORT',
      '',
      `- **Three.js Version:** \`0.160.1\` (revision \`${structure.threeVersion}\`, isolated lab from \`frontend/node_modules/three\`)`,
      `- **Browser Engine:** \`${browserExe}\` (\`${perf.glRenderer}\`)`,
      `- **Refined Test GLB:** \`data/blender/experimental/phase3c1/phase3c1_dancer_test.glb\` (\`${structure.fileSizeBytes}\` bytes)`,
      '',
      '## 1. Validation Gates',
      '',
      '| Check | Status |',
      '|---|---|',
      ...Object.entries(checks).map(([k, v]) => `| \`${k}\` | **${v}** |`),
      '',
      '## 2. GLB Skeleton, Weights & Morph Targets',
      '',
      `- **Skin Joints:** \`${structure.skinJointCount}\` | **Root:** \`${structure.roots.join(', ')}\` | **IBM NaNs:** \`${structure.ibmNaNCount}\``,
      `- **Morph Targets (\`${structure.morphTargetsCount}\`):** \`${Object.keys(structure.morphTargetDictionary).join(', ')}\``,
      `- **Skin Weight Bounds:** \`${structure.attributes.skinWeightSumMin} .. ${structure.attributes.skinWeightSumMax}\` (\`${structure.attributes.invalidWeightSums}\` invalid) | **Animation Clips:** \`${structure.animationClipCount}\``,
      '',
      '## 3. Blender-vs-Three.js 9-Pose Runtime Parity (Skeleton + Morph PSD)',
      '',
      `- **Max Bone Position Delta:** \`${parity.globalMaxBoneErrMm} mm\``,
      `- **Max Probe Vertex + Morph PSD Delta (\`getVertexPosition\`):** \`${parity.globalMaxProbeVertErrMm} mm\``,
      `- **Max Morph Influence Delta:** \`${parity.globalMaxMorphInfluenceErr}\` | **NaN Count:** \`${parity.nanTransformOrVertexCount}\``,
      '',
      '| Frame | Pose ID | Max Bone Delta (mm) | Max Vert Delta (mm) | Max Morph Err | PSD Abduct L/R |',
      '|---:|---|---:|---:|---:|---|',
      ...parity.poses.map(
        (p) => `| ${p.frame} | \`${p.poseId}\` | ${p.maxBoneErrMm} | ${p.maxProbeVertErrMm} | ${p.maxMorphInfluenceErr} | \`${p.activeMorphs.PSD_Axilla_Abduct_L ?? 0} / ${p.activeMorphs.PSD_Axilla_Abduct_R ?? 0}\` |`
      ),
      '',
      '## 4. Runtime Performance Telemetry',
      '',
      `- **GLB Load Time:** \`${structure.loadTimeMs} ms\` | **Draw Calls / Frame:** \`${perf.drawCallsPerFrame}\` | **Triangles:** \`${perf.trianglesPerFrame}\``,
      `- **Benchmarked Seek+Render FPS (${perf.benchmarkedFrames} poses):** \`${perf.measuredFps} FPS\``,
      `- **Console Errors:** \`${totalErrors.length}\``,
      '',
      '> Note: Runtime parity verifies faithful WebGL 0.160.1 reproduction of Blender transforms and PSD morph weights; visual/anatomical quality is audited separately in Parts A–E.',
    ];
    fs.writeFileSync(outMd, mdLines.join('\n'), 'utf-8');

    console.log('PHASE3C1_THREEJS_OK:', JSON.stringify({
      checks,
      morphs: Object.keys(structure.morphTargetDictionary),
      maxBoneErrMm: parity.globalMaxBoneErrMm,
      maxVertErrMm: parity.globalMaxProbeVertErrMm,
      maxMorphErr: parity.globalMaxMorphInfluenceErr,
      fps: perf.measuredFps,
      drawCalls: perf.drawCallsPerFrame,
      errors: totalErrors.length,
    }, null, 2));
  } finally {
    if (cdp) {
      try { cdp.ws.close(); } catch {}
    }
    try { chromeProc.kill(); } catch {}
    try { serverProc.kill(); } catch {}
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

