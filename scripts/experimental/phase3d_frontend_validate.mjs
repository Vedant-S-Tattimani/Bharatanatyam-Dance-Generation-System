/**
 * Phase 3D End-to-End Frontend Validation, Blender Parity & Dual-Profile Performance Suite.
 *
 * Serves the built `frontend_exp/dist/` app, verifies Part B GLB integrity, checks all Part F
 * validation poses and all 4 Part C Bharatanatyam clips against Blender ground truth, verifies
 * UI playback/framing/skeleton/mobile controls, captures visual evidence PNGs, and benchmarks
 * both Hardware GPU (RTX 4060 D3D11) and Low-End Software (SwiftShader + 4x CPU throttle) profiles.
 *
 * Usage:
 *   node "scripts/experimental/phase3d_frontend_validate.mjs"
 */

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../..');
const P3D_DIR = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3d');
const FE_DIR = path.join(P3D_DIR, 'frontend_exp');
const DIST_DIR = path.join(FE_DIR, 'dist');
const PARITY_REF_PATH = path.join(P3D_DIR, 'phase3d_blender_parity_ref.json');
const OUT_RESULTS = path.join(P3D_DIR, 'phase3d_validation_results.json');
const TMP_DIR = path.join(ROOT, 'data', 'tmp', 'experimental', 'phase3d');
const SHOTS_DIR = path.join(TMP_DIR, 'shots');
const CHROME_PROF_HI = path.join(TMP_DIR, 'chrome_prof_hi');
const CHROME_PROF_LO = path.join(TMP_DIR, 'chrome_prof_lo');

const PREVIEW_PORT = 4174;
const CDP_PORT_HI = 9244;
const CDP_PORT_LO = 9245;

const MIME_MAP = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.glb': 'model/gltf-binary',
  '.m4a': 'audio/mp4',
  '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
};

const CHROME_CANDIDATES = [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
];

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function findBrowser() {
  for (const p of CHROME_CANDIDATES) {
    if (fs.existsSync(p)) return p;
  }
  throw new Error('Chrome/Edge executable not found.');
}

function startStaticDistServer(port) {
  const indexHtml = fs.readFileSync(path.join(DIST_DIR, 'index.html'));
  const server = http.createServer((req, res) => {
    const rawUrl = (req.url || '/').split('?')[0];
    const cleanPath = decodeURIComponent(rawUrl);

    if (cleanPath.startsWith('/api/')) {
      res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
      res.end(JSON.stringify({ status: 'offline-standalone', available: false }));
      return;
    }

    const rel = cleanPath === '/' ? 'index.html' : cleanPath.replace(/^\/+/, '');
    const candidate = path.resolve(DIST_DIR, rel);
    const inside = candidate === DIST_DIR || candidate.startsWith(DIST_DIR + path.sep);
    if (inside && fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
      const ext = path.extname(candidate).toLowerCase();
      res.writeHead(200, { 'Content-Type': MIME_MAP[ext] || 'application/octet-stream' });
      fs.createReadStream(candidate).pipe(res);
      return;
    }

    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(indexHtml);
  });

  return new Promise((resolve, reject) => {
    server.on('error', reject);
    server.listen(port, '127.0.0.1', () => resolve(server));
  });
}

async function connectCdp(wsUrl) {
  const ws = new globalThis.WebSocket(wsUrl);
  await new Promise((res, rej) => {
    ws.addEventListener('open', res, { once: true });
    ws.addEventListener('error', rej, { once: true });
  });
  let msgId = 0;
  const pending = new Map();
  const appErrors = [];
  const failedAssets = [];

  ws.addEventListener('message', (ev) => {
    const msg = JSON.parse(String(ev.data));
    if (msg.id && pending.has(msg.id)) {
      const { res, rej } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) rej(new Error(msg.error.message));
      else res(msg.result);
    } else if (msg.method === 'Runtime.exceptionThrown') {
      appErrors.push(`Runtime.exception: ${JSON.stringify(msg.params.exceptionDetails?.text)}`);
    } else if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
      appErrors.push(`console.error: ${msg.params.args.map((a) => a.value ?? a.description).join(' ')}`);
    } else if (msg.method === 'Network.responseReceived') {
      const resp = msg.params.response;
      if (resp.status >= 400 && !String(resp.url).includes('/api/')) {
        failedAssets.push({ url: resp.url, status: resp.status });
      }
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
    if (r.exceptionDetails) throw new Error(`Eval exception: ${JSON.stringify(r.exceptionDetails)}`);
    return r.result?.value;
  }

  await send('Runtime.enable');
  await send('Page.enable');
  await send('Network.enable');
  return { ws, send, evaluate, appErrors, failedAssets };
}

async function launchChromeAndConnect({ browserExe, port, cdpPort, profDir, glFlags, url, cpuThrottle }) {
  fs.mkdirSync(profDir, { recursive: true });
  const args = [
    '--headless=new',
    '--disable-gpu-sandbox',
    '--enable-webgl',
    '--ignore-gpu-blocklist',
    ...glFlags,
    `--remote-debugging-port=${cdpPort}`,
    `--user-data-dir=${profDir}`,
    '--window-size=1440,900',
    '--no-first-run',
    '--no-default-browser-check',
    url,
  ];
  const proc = spawn(browserExe, args, { stdio: 'ignore' });

  let wsUrl = null;
  for (let i = 0; i < 45; i += 1) {
    try {
      const res = await fetch(`http://127.0.0.1:${cdpPort}/json/list`);
      const tabs = await res.json();
      const page = tabs.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
      if (page) {
        wsUrl = page.webSocketDebuggerUrl;
        break;
      }
    } catch {
      // Wait for Chrome CDP socket.
    }
    await sleep(250);
  }
  if (!wsUrl) {
    try { proc.kill('SIGKILL'); } catch {}
    throw new Error(`Chrome CDP timeout on port ${cdpPort}`);
  }

  const cdp = await connectCdp(wsUrl);
  if (cpuThrottle && cpuThrottle > 1) {
    await cdp.send('Emulation.setCPUThrottlingRate', { rate: cpuThrottle });
  }

  let labReady = false;
  for (let i = 0; i < 80; i += 1) {
    labReady = await cdp.evaluate('Boolean(window.__PHASE3D_LAB__ && window.__PHASE3D_LAB__.ready)');
    if (labReady) break;
    await sleep(250);
  }
  if (!labReady) {
    try { proc.kill('SIGKILL'); } catch {}
    throw new Error('Studio 3D stage did not reach ready state');
  }
  return { proc, cdp };
}

async function measureRafBenchmark(cdp, clipId, framesTarget = 120) {
  await cdp.evaluate(`window.__PHASE3D_LAB__.selectClipById(${JSON.stringify(clipId)})`);
  await sleep(300);
  return await cdp.evaluate(`(async () => {
    const lab = window.__PHASE3D_LAB__;
    const dts = [];
    const fpsSamples = [];
    let t = 0;
    let last = performance.now();
    await new Promise((resolve) => {
      let count = 0;
      function step(now) {
        const dt = now - last;
        last = now;
        if (count > 3) dts.push(dt);
        t = (t + Math.min(dt, 50) / 1000) % 4.96;
        lab.setClipTime(t, { beatPulse: 0.35, clockS: t });
        if (count % 15 === 0) fpsSamples.push(lab.getPerfSnapshot().fpsEstimate);
        count += 1;
        if (count >= ${framesTarget + 4}) {
          resolve();
          return;
        }
        requestAnimationFrame(step);
      }
      requestAnimationFrame(step);
    });
    const sorted = [...dts].sort((a, b) => a - b);
    const meanMs = dts.reduce((a, b) => a + b, 0) / dts.length;
    const p95Ms = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))];
    const maxMs = sorted[sorted.length - 1];
    const perf = lab.getPerfSnapshot();
    const glCanvas = document.querySelector('.stage__scene canvas');
    const gl = glCanvas ? glCanvas.getContext('webgl2') || glCanvas.getContext('webgl') : null;
    const dbg = gl ? gl.getExtension('WEBGL_debug_renderer_info') : null;
    return {
      framesMeasured: dts.length,
      meanFrameMs: Number(meanMs.toFixed(2)),
      p95FrameMs: Number(p95Ms.toFixed(2)),
      maxFrameMs: Number(maxMs.toFixed(2)),
      avgFps: Number((1000 / Math.max(meanMs, 0.01)).toFixed(1)),
      minFpsFromMaxFrame: Number((1000 / Math.max(maxMs, 0.01)).toFixed(1)),
      minFpsFromP95: Number((1000 / Math.max(p95Ms, 0.01)).toFixed(1)),
      drawCalls: perf.drawCalls,
      triangles: perf.triangles,
      jsHeapMB: perf.jsHeapMB,
      nanTransformCount: perf.nanTransformCount,
      qualityProfile: perf.qualityProfile,
      glVendor: dbg && gl ? gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) : 'unknown',
      glRenderer: dbg && gl ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : 'unknown',
    };
  })()`);
}

async function captureShot(cdp, fileName) {
  await sleep(140);
  const { data } = await cdp.send('Page.captureScreenshot', { format: 'png' });
  const outPath = path.join(SHOTS_DIR, fileName);
  fs.writeFileSync(outPath, Buffer.from(data, 'base64'));
  return path.relative(ROOT, outPath);
}

async function main() {
  fs.mkdirSync(SHOTS_DIR, { recursive: true });
  const parityRef = JSON.parse(fs.readFileSync(PARITY_REF_PATH, 'utf-8'));
  const browserExe = findBrowser();
  const server = await startStaticDistServer(PREVIEW_PORT);
  const studioUrl = `http://127.0.0.1:${PREVIEW_PORT}/studio`;

  let hiSess = null;
  let loSess = null;
  try {
    // 1. Hardware GPU Profile (RTX 4060 ANGLE D3D11)
    hiSess = await launchChromeAndConnect({
      browserExe,
      port: PREVIEW_PORT,
      cdpPort: CDP_PORT_HI,
      profDir: CHROME_PROF_HI,
      glFlags: ['--use-angle=d3d11'],
      url: studioUrl,
      cpuThrottle: 1,
    });
    const { cdp } = hiSess;

    const structure = await cdp.evaluate('window.__PHASE3D_LAB__.inspectStructure()');
    const restMap = await cdp.evaluate(
      `window.__PHASE3D_LAB__.registerRestProbes(${JSON.stringify(parityRef.embedded_12_poses[0].probe_verts_gltf_m)})`,
    );

    // Part F Validation Poses Parity & Screenshots (Embedded + L01 + L09)
    const poseChecks = [
      { source: 'extra', frame: 0, ref: parityRef.poses[0], framing: 'full', shot: 'pose_L01_neutral_stand.png' },
      { source: 'embedded', frame: 0, ref: parityRef.embedded_12_poses[0], framing: 'full', shot: 'pose_U01_neutral_apose.png' },
      { source: 'embedded', frame: 1, ref: parityRef.embedded_12_poses[1], framing: 'shoulder', shot: 'pose_U04_shoulder_140.png' },
      { source: 'embedded', frame: 2, ref: parityRef.embedded_12_poses[2], framing: 'upper', shot: 'pose_U09_pataka.png' },
      { source: 'embedded', frame: 3, ref: parityRef.embedded_12_poses[3], framing: 'upper', shot: 'pose_U10_tripataka.png' },
      { source: 'embedded', frame: 4, ref: parityRef.embedded_12_poses[4], framing: 'hands', shot: 'pose_U11_anjali.png' },
      { source: 'embedded', frame: 5, ref: parityRef.embedded_12_poses[5], framing: 'full', shot: 'pose_L02_araimandi.png' },
      { source: 'embedded', frame: 6, ref: parityRef.embedded_12_poses[6], framing: 'feet', shot: 'pose_L05_demipointe.png' },
      { source: 'embedded', frame: 7, ref: parityRef.embedded_12_poses[7], framing: 'full', shot: 'pose_L07_singleleg.png' },
      { source: 'extra', frame: 1, ref: parityRef.poses[1], framing: 'full', shot: 'pose_L09_jumptakeoff.png' },
      { source: 'embedded', frame: 11, ref: parityRef.embedded_12_poses[11], framing: 'full', shot: 'pose_L10_jumplanding.png' },
    ];

    const poseParityResults = [];
    for (const pc of poseChecks) {
      await cdp.evaluate(`window.__PHASE3D_LAB__.selectValidationPose(${JSON.stringify({
        source: pc.source,
        frame: pc.frame,
        label: pc.ref.pose_id,
      })}); window.__PHASE3D_LAB__.setFraming(${JSON.stringify(pc.framing)});`);
      await sleep(120);
      const res = await cdp.evaluate(`window.__PHASE3D_LAB__.evaluateBlenderParity(${JSON.stringify(
        pc.ref.bones_gltf_m,
      )}, ${JSON.stringify(pc.ref.probe_verts_gltf_m)}, ${JSON.stringify(pc.ref.psd_weights)})`);
      const morphs = await cdp.evaluate('window.__PHASE3D_LAB__.getMorphInfluences()');
      const shotPath = await captureShot(cdp, pc.shot);
      poseParityResults.push({
        pose_id: pc.ref.pose_id,
        source: pc.source,
        frame: pc.frame,
        ...res,
        morphs,
        screenshot: shotPath,
      });
    }

    // Clear pose override back to clip playback & test all 4 Phase 3C.2 sequences
    await cdp.evaluate('window.__PHASE3D_LAB__.selectValidationPose(null); window.__PHASE3D_LAB__.setFraming("full");');

    const clipParityResults = {};
    const clipPlaybackChecks = {};
    const clipShotPlan = {
      '01_nattadavu_araimandi': [{ frame: 74, framing: 'full', file: 'clip_01_nattadavu_f074.png' }],
      '02_kudithu_mettu': [
        { frame: 22, framing: 'feet', file: 'clip_02_kudithu_f022_feet.png' },
        { frame: 148, framing: 'hands', file: 'clip_02_kudithu_f148_hands.png' },
      ],
      '03_thaiyathaihi_combined': [{ frame: 75, framing: 'full', file: 'clip_03_thaiyathaihi_f075.png' }],
      '04_srija_jathi_sequence': [
        { frame: 86, framing: 'full', file: 'clip_04_srija_f086_full.png' },
        { frame: 86, framing: 'shoulder', file: 'clip_04_srija_f086_shoulder.png' },
      ],
    };

    for (const [cid, cinfo] of Object.entries(parityRef.clips)) {
      await cdp.evaluate(`window.__PHASE3D_LAB__.selectClipById(${JSON.stringify(cid)})`);
      await sleep(300);

      // Verify UI real-time play button advances stage clock
      const tBefore = await cdp.evaluate('document.querySelector(".stage__time")?.textContent || ""');
      await cdp.evaluate('document.querySelector(".transport__play")?.click()');
      await sleep(850);
      await cdp.evaluate('document.querySelector(".transport__play")?.click()');
      await sleep(100);
      const tAfter = await cdp.evaluate('document.querySelector(".stage__time")?.textContent || ""');
      clipPlaybackChecks[cid] = {
        timeBeforePlay: tBefore,
        timeAfterPlay: tAfter,
        advanced: tAfter !== tBefore && tAfter !== '0:00.00',
      };

      const sampleResults = [];
      for (const samp of cinfo.samples) {
        await cdp.evaluate(`window.__PHASE3D_LAB__.setFraming("full"); window.__PHASE3D_LAB__.setClipTime(${samp.time_s}, {});`);
        await sleep(80);
        const res = await cdp.evaluate(`window.__PHASE3D_LAB__.evaluateBlenderParity(${JSON.stringify(
          samp.bones_gltf_m,
        )}, ${JSON.stringify(samp.probe_verts_gltf_m)}, ${JSON.stringify(samp.psd_weights)})`);
        sampleResults.push({
          frame: samp.frame,
          time_s: samp.time_s,
          expected_psd: samp.psd_weights,
          expected_min_z_m: samp.min_vertex_z_m,
          ...res,
        });
      }

      const shotPaths = [];
      for (const sp of clipShotPlan[cid] || []) {
        await cdp.evaluate(
          `window.__PHASE3D_LAB__.setFraming(${JSON.stringify(sp.framing)}); window.__PHASE3D_LAB__.setClipTime(${sp.frame / 30}, {});`,
        );
        shotPaths.push(await captureShot(cdp, sp.file));
      }
      clipParityResults[cid] = { samples: sampleResults, screenshots: shotPaths };
    }

    // Skeleton helper overlay + Responsive 390x844 screenshot checks
    await cdp.evaluate(
      'window.__PHASE3D_LAB__.setFraming("full"); window.__PHASE3D_LAB__.setClipTime(74 / 30, {}); window.__PHASE3D_LAB__.setSkeletonVisible(true);',
    );
    const skeletonShot = await captureShot(cdp, 'stage_skeleton_helper.png');
    await cdp.evaluate('window.__PHASE3D_LAB__.setSkeletonVisible(false);');

    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 390,
      height: 844,
      deviceScaleFactor: 2,
      mobile: true,
    });
    await sleep(300);
    const mobileShot = await captureShot(cdp, 'stage_mobile_390x844.png');
    await cdp.send('Emulation.clearDeviceMetricsOverride');
    await sleep(250);

    // Measure RTX 4060 performance profile
    const perfHigh = await measureRafBenchmark(cdp, '04_srija_jathi_sequence', 120);
    const hiErrors = [...cdp.appErrors];
    const hiAssetFails = [...cdp.failedAssets];

    try { hiSess.proc.kill('SIGKILL'); } catch {}
    hiSess = null;

    // 2. Low-Performance Device Profile (SwiftShader Software GL + 4x CPU Throttle + Low Quality 1024px / 1x DPR)
    loSess = await launchChromeAndConnect({
      browserExe,
      port: PREVIEW_PORT,
      cdpPort: CDP_PORT_LO,
      profDir: CHROME_PROF_LO,
      glFlags: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
      url: studioUrl,
      cpuThrottle: 4,
    });
    await loSess.cdp.evaluate('window.__PHASE3D_LAB__.setQualityProfile("low")');
    const loStruct = await loSess.cdp.evaluate('window.__PHASE3D_LAB__.inspectStructure()');
    const perfLow = await measureRafBenchmark(loSess.cdp, '04_srija_jathi_sequence', 60);
    perfLow.loadTimeMs = loStruct.loadTimeMs;
    const loErrors = [...loSess.cdp.appErrors];
    const loAssetFails = [...loSess.cdp.failedAssets];

    const summary = {
      schema_version: '1.0',
      phase: 'Phase 3D Isolated Frontend Integration Validation',
      structure,
      restProbeMatchMm: restMap,
      poseParity: poseParityResults,
      maxPoseBoneErrMm: Math.max(...poseParityResults.map((r) => r.maxBoneErrMm)),
      maxPoseVertErrMm: Math.max(...poseParityResults.map((r) => r.maxProbeVertErrMm)),
      maxPoseMorphErr: Math.max(...poseParityResults.map((r) => r.maxMorphErr)),
      clipPlaybackChecks,
      clipParity: clipParityResults,
      maxClipBoneErrMm: Math.max(
        ...Object.values(clipParityResults).flatMap((c) => c.samples.map((s) => s.maxBoneErrMm)),
      ),
      maxClipVertErrMm: Math.max(
        ...Object.values(clipParityResults).flatMap((c) => c.samples.map((s) => s.maxProbeVertErrMm)),
      ),
      maxClipMorphErr: Math.max(
        ...Object.values(clipParityResults).flatMap((c) => c.samples.map((s) => s.maxMorphErr)),
      ),
      extraScreenshots: { skeletonShot, mobileShot },
      performance: {
        highProfileRtx4060: perfHigh,
        lowProfileSwiftShaderCpu4x: perfLow,
      },
      errors: {
        highConsoleErrors: hiErrors,
        highFailedAssets: hiAssetFails,
        lowConsoleErrors: loErrors,
        lowFailedAssets: loAssetFails,
      },
    };

    fs.writeFileSync(OUT_RESULTS, JSON.stringify(summary, null, 2), 'utf-8');
    console.log(
      'PHASE3D_VALIDATE_OK:',
      JSON.stringify({
        loadTimeMs: structure.loadTimeMs,
        joints: structure.skinJointCount,
        maxPoseBoneErrMm: summary.maxPoseBoneErrMm,
        maxPoseVertErrMm: summary.maxPoseVertErrMm,
        maxPoseMorphErr: summary.maxPoseMorphErr,
        maxClipBoneErrMm: summary.maxClipBoneErrMm,
        maxClipVertErrMm: summary.maxClipVertErrMm,
        maxClipMorphErr: summary.maxClipMorphErr,
        clipPlaybackChecks,
        perfHigh,
        perfLow,
        totalErrors: hiErrors.length + hiAssetFails.length + loErrors.length + loAssetFails.length,
      }),
    );

    const playbackOk = Object.values(clipPlaybackChecks).every((c) => c.advanced && c.timeBeforePlay === '0:00.00');
    const parityOk =
      summary.maxPoseBoneErrMm <= 0.5 &&
      summary.maxPoseVertErrMm <= 0.5 &&
      summary.maxPoseMorphErr <= 0.005 &&
      summary.maxClipBoneErrMm <= 0.5 &&
      summary.maxClipVertErrMm <= 0.5 &&
      summary.maxClipMorphErr <= 0.005 &&
      perfHigh.nanTransformCount === 0 &&
      perfLow.nanTransformCount === 0;

    if (hiErrors.length + hiAssetFails.length + loErrors.length + loAssetFails.length > 0 || !playbackOk || !parityOk) {
      process.exitCode = 1;
    }
  } finally {
    if (hiSess?.proc) { try { hiSess.proc.kill('SIGKILL'); } catch {} }
    if (loSess?.proc) { try { loSess.proc.kill('SIGKILL'); } catch {} }
    await new Promise((res) => server.close(res));
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

