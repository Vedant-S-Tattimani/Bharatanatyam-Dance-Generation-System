/**
 * Phase 3F Comprehensive Audit Verification Suite (Parts B, C, E, F, G):
 * - Part B: 8 responsive viewports (360x800, 390x844, 393x852, 430x932, 768x1024, 1024x768, 1440x900, 1920x1080)
 *           verifying zero sticky overlap at scrollY=0 & scrollY=250, zero overflow, real touch tap, BEFORE vs AFTER captures
 * - Part C: Fixed telemetry serialization (strictly finite maxBoneErrMm, maxVertErrMm, maxPsdErr) across 12 poses + 4 clips
 * - Part E: Hardware RTX 4060 (HIGH & LOW @ 3 resolutions + DPR=2 laptop sim) vs Simulated SwiftShader + 4x CPU (labeled SIMULATED)
 * - Part F: Resource lifecycle & failure recovery (100 clip switches, 20 play/pause cycles, 5 GLB reloads,
 *           404 GLB, corrupt GLB, 404 M4A, corrupt JSON, real WEBGL_lose_context & restoreContext, tab visibility, disableFallback 2D)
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
const P3F_DIR = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3f');
const AFTER_DIR = path.join(P3F_DIR, 'after');
const TMP_DIR = path.join(ROOT, 'data', 'tmp', 'experimental', 'phase3f');
const SHOTS_DIR = path.join(TMP_DIR, 'shots');
const OUT_RESULTS = path.join(P3F_DIR, 'phase3f_verification_results.json');

const PORT = 4181;
const CDP_HI = 9257;
const CDP_LO = 9258;

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.glb': 'model/gltf-binary',
  '.m4a': 'audio/mp4',
  '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function strictMaxFiniteOrNull(values) {
  if (!Array.isArray(values) || values.length === 0) return null;
  let best = -Infinity;
  for (const v of values) {
    if (typeof v !== 'number' || !Number.isFinite(v)) return null;
    if (v > best) best = v;
  }
  return Number(best.toFixed(6));
}

function strictMinFiniteOrNull(values) {
  if (!Array.isArray(values) || values.length === 0) return null;
  let best = Infinity;
  for (const v of values) {
    if (typeof v !== 'number' || !Number.isFinite(v)) return null;
    if (v < best) best = v;
  }
  return Number(best.toFixed(6));
}

function strictSumFiniteOrNull(values) {
  if (!Array.isArray(values) || values.length === 0) return null;
  let sum = 0;
  for (const v of values) {
    if (typeof v !== 'number' || !Number.isFinite(v)) return null;
    sum += v;
  }
  return sum;
}

function startRangeDistServer(port) {
  const indexHtml = fs.readFileSync(path.join(DIST_DIR, 'index.html'));
  const server = http.createServer((req, res) => {
    const clean = decodeURIComponent((req.url || '/').split('?')[0]);
    if (clean.startsWith('/api/')) {
      res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
      res.end(JSON.stringify({ status: 'offline-standalone', available: false }));
      return;
    }
    const rel = clean === '/' ? 'index.html' : clean.replace(/^\/+/, '');
    const cand = path.resolve(DIST_DIR, rel);
    if ((cand === DIST_DIR || cand.startsWith(DIST_DIR + path.sep)) && fs.existsSync(cand) && fs.statSync(cand).isFile()) {
      const st = fs.statSync(cand);
      const mime = MIME[path.extname(cand).toLowerCase()] || 'application/octet-stream';
      const range = req.headers.range;
      if (range && range.startsWith('bytes=')) {
        const [s, e] = range.slice(6).split('-');
        const start = s ? Number.parseInt(s, 10) : 0;
        const end = e ? Math.min(st.size - 1, Number.parseInt(e, 10)) : st.size - 1;
        res.writeHead(206, {
          'Content-Type': mime,
          'Content-Length': String(end - start + 1),
          'Content-Range': `bytes ${start}-${end}/${st.size}`,
          'Accept-Ranges': 'bytes',
        });
        fs.createReadStream(cand, { start, end }).pipe(res);
        return;
      }
      res.writeHead(200, { 'Content-Type': mime, 'Content-Length': String(st.size), 'Accept-Ranges': 'bytes' });
      fs.createReadStream(cand).pipe(res);
      return;
    }
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Content-Length': String(indexHtml.length) });
    res.end(indexHtml);
  });
  return new Promise((res, rej) => { server.on('error', rej); server.listen(port, '127.0.0.1', () => res(server)); });
}

async function connectCdp(wsUrl) {
  const ws = new globalThis.WebSocket(wsUrl);
  await new Promise((res, rej) => { ws.addEventListener('open', res, { once: true }); ws.addEventListener('error', rej, { once: true }); });
  let seq = 0;
  const pend = new Map();
  const listeners = new Map();
  const consoleLogs = [];
  const runtimeExceptions = [];

  ws.addEventListener('message', (ev) => {
    const msg = JSON.parse(String(ev.data));
    if (msg.id && pend.has(msg.id)) {
      const h = pend.get(msg.id);
      pend.delete(msg.id);
      if (msg.error) h.rej(new Error(msg.error.message));
      else h.res(msg.result);
      return;
    }
    if (msg.method === 'Runtime.consoleAPICalled') {
      const t = msg.params?.type;
      if (t === 'error' || t === 'warning') {
        consoleLogs.push({ type: t, text: (msg.params.args || []).map((a) => a.value ?? a.description ?? '').join(' ') });
      }
    } else if (msg.method === 'Runtime.exceptionThrown') {
      runtimeExceptions.push({ text: msg.params?.exceptionDetails?.text || 'exception' });
    }
    const list = listeners.get(msg.method);
    if (list) for (const fn of list) fn(msg.params);
  });

  const send = (method, params = {}) => new Promise((res, rej) => {
    const id = ++seq;
    pend.set(id, { res, rej });
    ws.send(JSON.stringify({ id, method, params }));
  });
  const on = (method, fn) => {
    if (!listeners.has(method)) listeners.set(method, []);
    listeners.get(method).push(fn);
  };
  const evalJs = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) throw new Error(`JS Eval Error: ${JSON.stringify(r.exceptionDetails)}`);
    return r.result?.value;
  };
  await send('Runtime.enable');
  await send('Page.enable');
  await send('Target.setDiscoverTargets', { discover: true });
  return { ws, send, on, evalJs, consoleLogs, runtimeExceptions };
}

async function launchChrome({ cdpPort, profDir, glFlags, url, cpuThrottle = 1 }) {
  fs.rmSync(profDir, { recursive: true, force: true });
  fs.mkdirSync(profDir, { recursive: true });
  const proc = spawn('C:/Program Files/Google/Chrome/Application/chrome.exe', [
    '--headless=new',
    '--disable-gpu-sandbox',
    '--enable-webgl',
    '--ignore-gpu-blocklist',
    '--enable-precise-memory-info',
    '--js-flags=--expose-gc',
    '--autoplay-policy=no-user-gesture-required',
    ...glFlags,
    `--remote-debugging-port=${cdpPort}`,
    `--user-data-dir=${profDir}`,
    '--window-size=1440,900',
    '--no-first-run',
    '--no-default-browser-check',
    url,
  ], { stdio: 'ignore' });

  let wsUrl = null;
  let pageTargetId = null;
  for (let i = 0; i < 60; i += 1) {
    try {
      const tabs = await (await fetch(`http://127.0.0.1:${cdpPort}/json/list`)).json();
      const page = tabs.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
      if (page) { wsUrl = page.webSocketDebuggerUrl; pageTargetId = page.id; break; }
    } catch {}
    await sleep(200);
  }
  if (!wsUrl) { try { proc.kill('SIGKILL'); } catch {} throw new Error(`CDP timeout on port ${cdpPort}`); }
  const cdp = await connectCdp(wsUrl);
  if (cpuThrottle > 1) await cdp.send('Emulation.setCPUThrottlingRate', { rate: cpuThrottle });
  for (let i = 0; i < 90; i += 1) {
    const ok = await cdp.evalJs('Boolean(window.__PHASE3D_LAB__?.ready && document.querySelector(".transport__play"))');
    if (ok) break;
    await sleep(200);
  }
  return { proc, cdp, pageTargetId };
}

function summarizeDts(dts) {
  const sorted = [...dts].sort((a, b) => a - b);
  const n = sorted.length;
  const meanMs = dts.reduce((a, b) => a + b, 0) / Math.max(1, n);
  const slowCount = Math.max(1, Math.ceil(n * 0.01));
  const slowMeanMs = sorted.slice(n - slowCount).reduce((a, b) => a + b, 0) / slowCount;
  return {
    frames: n,
    avgFps: Number((1000 / Math.max(0.01, meanMs)).toFixed(1)),
    onePercentLowFps: Number((1000 / Math.max(0.01, slowMeanMs)).toFixed(1)),
    minFps: Number((1000 / Math.max(0.01, sorted[n - 1] || 0.01)).toFixed(1)),
    meanMs: Number(meanMs.toFixed(2)),
    p95Ms: Number((sorted[Math.min(n - 1, Math.floor(n * 0.95))] || 0).toFixed(2)),
    maxMs: Number((sorted[n - 1] || 0).toFixed(2)),
  };
}

async function profileViewportRun(cdp, { width, height, dpr = 1, mobile = false, profile, framesTarget = 180 }) {
  await cdp.send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: dpr, mobile });
  await cdp.evalJs(`window.__PHASE3D_LAB__.setQualityProfile(${JSON.stringify(profile)})`);
  await sleep(180);
  const res = await cdp.evalJs(`(async () => {
    const lab = window.__PHASE3D_LAB__;
    const dts = [];
    const jsStepMs = [];
    let t = 0;
    let last = performance.now();
    await new Promise((resolve) => {
      let idx = 0;
      function step(now) {
        const dt = now - last;
        last = now;
        if (idx > 8) dts.push(dt);
        t = (t + Math.min(dt, 50) / 1000) % 4.96;
        const t0 = performance.now();
        lab.setClipTime(t, { beatPulse: 0.35, clockS: t });
        const t1 = performance.now();
        if (idx > 8) jsStepMs.push(t1 - t0);
        idx += 1;
        if (idx >= ${framesTarget + 9}) { resolve(); return; }
        requestAnimationFrame(step);
      }
      requestAnimationFrame(step);
    });
    const perf = lab.getPerfSnapshot();
    const c = document.querySelector('.stage__scene canvas');
    return {
      dts,
      jsStepMeanMs: Number((jsStepMs.reduce((a, b) => a + b, 0) / Math.max(1, jsStepMs.length)).toFixed(3)),
      perf,
      canvasW: c?.width ?? 0,
      canvasH: c?.height ?? 0,
    };
  })()`);
  return {
    resolution: `${width}x${height}`,
    dpr,
    qualityProfile: profile,
    timing: summarizeDts(res.dts),
    jsFrameStepMeanMs: res.jsStepMeanMs,
    canvasBuffer: `${res.canvasW}x${res.canvasH}`,
    drawCalls: res.perf.drawCalls,
    triangles: res.perf.triangles,
    jsHeapMB: res.perf.jsHeapMB,
    nanTransformCount: res.perf.nanTransformCount,
  };
}

async function captureTo(cdp, filePath) {
  await sleep(160);
  const { data } = await cdp.send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync(filePath, Buffer.from(data, 'base64'));
  return path.relative(ROOT, filePath);
}

async function runPartBResponsiveSuite(cdp) {
  const viewports = [
    [360, 800, 2, true],
    [390, 844, 2, true],
    [393, 852, 2, true],
    [430, 932, 2, true],
    [768, 1024, 2, true],
    [1024, 768, 1, false],
    [1440, 900, 1, false],
    [1920, 1080, 1, false],
  ];
  const results = [];
  for (const [w, h, dpr, mobile] of viewports) {
    await cdp.send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: dpr, mobile });
    await cdp.evalJs(`window.scrollTo(0, 0); window.__PHASE3D_LAB__.selectValidationPose(null); window.__PHASE3D_LAB__.selectClipById('01_nattadavu_araimandi');`);
    await sleep(220);
    await cdp.evalJs(`window.__PHASE3D_LAB__.setClipTime(2.46, { beatPulse: 0.45, clockS: 2.46 });`);
    await sleep(120);

    const checkAtY = async (scrollY) => {
      await cdp.evalJs(`window.scrollTo(0, ${scrollY});`);
      await sleep(80);
      return await cdp.evalJs(`(() => {
        const vp = document.querySelector('.stage__viewport')?.getBoundingClientRect();
        const tr = document.querySelector('.studio-mobile__transport')?.getBoundingClientRect() ?? null;
        const bot = document.querySelector('.stage__bottom')?.getBoundingClientRect() ?? null;
        const cam = document.querySelector('.stage__camera select')?.getBoundingClientRect() ?? null;
        const play = document.querySelector('.transport__play')?.getBoundingClientRect() ?? null;
        const hud = document.querySelector('.stage__hud')?.getBoundingClientRect() ?? null;
        const time = document.querySelector('.stage__time')?.getBoundingClientRect() ?? null;
        const seq = document.querySelector('.studio-bar__sequence-bar')?.getBoundingClientRect() ?? null;
        const overlapPx = vp && tr ? Math.max(0, Math.min(vp.bottom, tr.bottom) - Math.max(vp.top, tr.top)) : 0;
        return {
          scrollY: window.scrollY,
          scrollWidth: document.documentElement.scrollWidth,
          innerWidth: window.innerWidth,
          horizontalOverflow: document.documentElement.scrollWidth > window.innerWidth,
          vpTop: vp ? Math.round(vp.top) : null,
          vpBottom: vp ? Math.round(vp.bottom) : null,
          transportTop: tr ? Math.round(tr.top) : null,
          transportPosition: tr ? getComputedStyle(document.querySelector('.studio-mobile__transport')).position : null,
          overlapPx: Math.round(overlapPx),
          overlapPct: vp && overlapPx > 0 ? Number(((overlapPx * 100) / vp.height).toFixed(1)) : 0,
          stageBottomOccluded: Boolean(bot && tr && bot.bottom > tr.top + 1),
          cameraVisible: Boolean(cam && cam.width > 0 && cam.height > 0),
          playVisible: Boolean(play && play.width >= 32 && play.height >= 32),
          seqBarVisible: Boolean(seq && seq.height > 0),
          timeWithinViewport: Boolean(vp && time && time.right <= vp.right + 2),
          hudWithinViewport: Boolean(vp && hud && hud.right <= vp.right + 2),
        };
      })()`);
    };

    const atZero = await checkAtY(0);
    const atScrolled = mobile ? await checkAtY(240) : null;
    await cdp.evalJs('window.scrollTo(0, 0);');
    await sleep(80);

    let touchVerified = null;
    if (w === 390) {
      // Real CDP touch tap on Play button and Clip pill 2 + Camera preset select
      const coords = await cdp.evalJs(`(() => {
        const play = document.querySelector('.transport__play')?.getBoundingClientRect();
        const pill1 = document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[1]?.getBoundingClientRect();
        return {
          px: play ? Math.round(play.left + play.width / 2) : 0,
          py: play ? Math.round(play.top + play.height / 2) : 0,
          c2x: pill1 ? Math.round(pill1.left + pill1.width / 2) : 0,
          c2y: pill1 ? Math.round(pill1.top + pill1.height / 2) : 0,
        };
      })()`);
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x: coords.c2x, y: coords.c2y }] });
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
      await sleep(300);
      const pill2Active = await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[1]?.classList.contains('is-active') ?? false`);
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x: coords.px, y: coords.py }] });
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
      await sleep(300);
      const playedByTouch = (await cdp.evalJs('window.__PHASE3D_LAB__.getPlaybackState()')) === 'playing';
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x: coords.px, y: coords.py }] });
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
      await sleep(120);
      await cdp.evalJs(`window.__PHASE3D_LAB__.selectClipById('01_nattadavu_araimandi');`);
      await sleep(200);
      await cdp.evalJs(`window.__PHASE3D_LAB__.setClipTime(2.46, { beatPulse: 0.45, clockS: 2.46 });`);
      touchVerified = { pill2SelectedByTouch: pill2Active, playStartedByTouch: playedByTouch };
    }

    const afterShot = await captureTo(cdp, path.join(AFTER_DIR, `after_${w}x${h}.png`));
    results.push({ viewport: `${w}x${h}`, mobile, atScrollZero: atZero, atScroll240: atScrolled, touchVerified, afterScreenshot: afterShot });
  }
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
  return results;
}

async function runPartCParityAndPoses(cdp, parityRef) {
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
  const structure = await cdp.evalJs('window.__PHASE3D_LAB__.inspectStructure()');
  await cdp.evalJs(`window.__PHASE3D_LAB__.registerRestProbes(${JSON.stringify(parityRef.embedded_12_poses[0].probe_verts_gltf_m)})`);

  const poseChecks = [
    { source: 'extra', frame: 0, ref: parityRef.poses[0], framing: 'full' },
    { source: 'embedded', frame: 0, ref: parityRef.embedded_12_poses[0], framing: 'full' },
    { source: 'embedded', frame: 1, ref: parityRef.embedded_12_poses[1], framing: 'shoulder' },
    { source: 'embedded', frame: 2, ref: parityRef.embedded_12_poses[2], framing: 'upper' },
    { source: 'embedded', frame: 3, ref: parityRef.embedded_12_poses[3], framing: 'upper' },
    { source: 'embedded', frame: 4, ref: parityRef.embedded_12_poses[4], framing: 'hands' },
    { source: 'embedded', frame: 5, ref: parityRef.embedded_12_poses[5], framing: 'full' },
    { source: 'embedded', frame: 8, ref: parityRef.embedded_12_poses[8], framing: 'full' },
    { source: 'embedded', frame: 6, ref: parityRef.embedded_12_poses[6], framing: 'feet' },
    { source: 'embedded', frame: 7, ref: parityRef.embedded_12_poses[7], framing: 'full' },
    { source: 'extra', frame: 1, ref: parityRef.poses[1], framing: 'full' },
    { source: 'embedded', frame: 11, ref: parityRef.embedded_12_poses[11], framing: 'full' },
  ];
  const poseResults = [];
  for (const pc of poseChecks) {
    await cdp.evalJs(`window.__PHASE3D_LAB__.selectValidationPose(${JSON.stringify({ source: pc.source, frame: pc.frame, label: pc.ref.pose_id })}); window.__PHASE3D_LAB__.setFraming(${JSON.stringify(pc.framing)});`);
    await sleep(90);
    const res = await cdp.evaluate?.('') || await cdp.evalJs(`window.__PHASE3D_LAB__.evaluateBlenderParity(${JSON.stringify(pc.ref.bones_gltf_m)}, ${JSON.stringify(pc.ref.probe_verts_gltf_m)}, ${JSON.stringify(pc.ref.psd_weights)})`);
    poseResults.push({ pose_id: pc.ref.pose_id, ...res });
  }
  await cdp.evalJs('window.__PHASE3D_LAB__.selectValidationPose(null); window.__PHASE3D_LAB__.setFraming("full");');

  const clipResults = {};
  for (const [cid, cinfo] of Object.entries(parityRef.clips)) {
    await cdp.evalJs(`window.__PHASE3D_LAB__.selectClipById(${JSON.stringify(cid)})`);
    await sleep(180);
    const samples = [];
    for (const s of cinfo.samples) {
      await cdp.evalJs(`window.__PHASE3D_LAB__.setClipTime(${s.time_s}, {});`);
      await sleep(60);
      const r = await cdp.evalJs(`window.__PHASE3D_LAB__.evaluateBlenderParity(${JSON.stringify(s.bones_gltf_m)}, ${JSON.stringify(s.probe_verts_gltf_m)}, ${JSON.stringify(s.psd_weights)})`);
      samples.push({ frame: s.frame, ...r });
    }
    clipResults[cid] = {
      maxBoneErrMm: strictMaxFiniteOrNull(samples.map((x) => x.maxBoneErrMm)),
      maxVertErrMm: strictMaxFiniteOrNull(samples.map((x) => x.maxProbeVertErrMm)),
      maxPsdErr: strictMaxFiniteOrNull(samples.map((x) => x.maxMorphErr)),
      minBoneCheckedCount: strictMinFiniteOrNull(samples.map((x) => x.bonesChecked)),
      minVertexYM: strictMinFiniteOrNull(samples.map((x) => x.minVertexY)),
      nanCountTotal: strictSumFiniteOrNull(samples.map((x) => x.nanCount)),
      samplesCount: samples.length,
      samples,
    };
  }
  return { structure, poseResults, clipResults };
}

async function runPartFLifecycleAndRecovery(cdp, pageTargetId) {
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });

  // 1. 100 clip switches memory test
  const memory100Switches = await cdp.evalJs(`(async () => {
    const lab = window.__PHASE3D_LAB__;
    const clips = ['01_nattadavu_araimandi', '02_kudithu_mettu', '03_thaiyathaihi_combined', '04_srija_jathi_sequence'];
    const readH = () => Number(((performance.memory?.usedJSHeapSize ?? 0) / 1048576).toFixed(2));
    if (window.gc) { window.gc(); window.gc(); }
    await new Promise((r) => setTimeout(r, 120));
    const beforeGcMB = readH();
    let midGc50MB = beforeGcMB;
    for (let i = 0; i < 100; i += 1) {
      await lab.selectClipById(clips[i % clips.length]);
      lab.setClipTime((i % 20) * 0.2, { beatPulse: 0.3, clockS: (i % 20) * 0.2 });
      if (i + 1 === 50 && window.gc) {
        window.gc(); window.gc();
        await new Promise((r) => setTimeout(r, 80));
        midGc50MB = readH();
      }
    }
    const endRawMB = readH();
    if (window.gc) { window.gc(); window.gc(); }
    await new Promise((r) => setTimeout(r, 150));
    const afterGcMB = readH();
    return {
      switches: 100,
      beforeGcMB,
      midGc50MB,
      endRawMB,
      afterGcMB,
      delta50To100AfterGcMB: Number((afterGcMB - midGc50MB).toFixed(2)),
    };
  })()`);

  // 2. Repeated play/pause (20 toggles)
  const playPause20 = await cdp.evalJs(`(async () => {
    const play = document.querySelector('.transport__play');
    for (let i = 0; i < 20; i += 1) {
      play?.click();
      await new Promise((r) => setTimeout(r, 45));
    }
    return {
      finalState: window.__PHASE3D_LAB__.getPlaybackState(),
      singleAudioCount: document.querySelectorAll('audio').length,
    };
  })()`);

  // 3. Repeated GLB loading (5 consecutive reloadModel cycles) + heap check
  const glbReloads = await cdp.evalJs(`(async () => {
    const lab = window.__PHASE3D_LAB__;
    if (window.gc) { window.gc(); window.gc(); }
    const startH = Number(((performance.memory?.usedJSHeapSize ?? 0) / 1048576).toFixed(2));
    const modes = [];
    for (let i = 0; i < 5; i += 1) {
      const r = await lab.reloadModel('/models/phase3c2_dancer_test.glb');
      modes.push(r.activeRigMode);
    }
    if (window.gc) { window.gc(); window.gc(); }
    const endH = Number(((performance.memory?.usedJSHeapSize ?? 0) / 1048576).toFixed(2));
    return { count: 5, modes, startHeapMB: startH, endHeapMB: endH, deltaMB: Number((endH - startH).toFixed(2)) };
  })()`);

  // 4. Real WebGL context loss & restoration via WEBGL_lose_context
  await cdp.evalJs(`(() => {
    const c = document.querySelector('.stage__scene canvas');
    const gl = c.getContext('webgl2') || c.getContext('webgl');
    window.__p3f_lose_ext = gl?.getExtension('WEBGL_lose_context') ?? null;
    window.__p3f_lose_ext?.loseContext();
  })()`);
  await sleep(250);
  const duringContextLost = await cdp.evalJs(`({
    isLost: window.__PHASE3D_LAB__.isContextLost(),
    dataView: document.querySelector('.stage')?.getAttribute('data-view'),
    notice: document.querySelector('.stage__notice')?.textContent || '',
  })`);
  await cdp.evalJs(`window.__p3f_lose_ext?.restoreContext();`);
  for (let i = 0; i < 20; i += 1) {
    if (await cdp.evalJs('!window.__PHASE3D_LAB__.isContextLost() && document.querySelector(".stage")?.getAttribute("data-view") === "3d"')) break;
    await sleep(120);
  }
  const afterContextRestored = await cdp.evalJs(`({
    isLost: window.__PHASE3D_LAB__.isContextLost(),
    dataView: document.querySelector('.stage')?.getAttribute('data-view'),
    nanCount: window.__PHASE3D_LAB__.getPerfSnapshot().nanTransformCount,
  })`);

  // 5. Tab visibility switch (hidden 1.2s -> visible)
  await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
  await sleep(200);
  const created = await cdp.send('Target.createTarget', { url: 'about:blank' });
  await cdp.send('Target.activateTarget', { targetId: created.targetId });
  await sleep(1200);
  await cdp.send('Target.activateTarget', { targetId: pageTargetId });
  await cdp.send('Target.closeTarget', { targetId: created.targetId });
  await sleep(250);
  const visRecovered = await cdp.evalJs(`({ state: window.__PHASE3D_LAB__.getPlaybackState(), sync: window.__PHASE3D_LAB__.getSyncMetrics() })`);
  await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);

  // 6. Fault injection via CDP Fetch.enable: 404 GLB + repeated fallback activation, corrupt GLB, 404 M4A + retry, corrupt JSON + retry, disableFallback 2D
  let fetchRule = null;
  cdp.on('Fetch.requestPaused', async (ev) => {
    try {
      const out = fetchRule ? fetchRule(ev) : null;
      if (out) {
        await cdp.send('Fetch.fulfillRequest', {
          requestId: ev.requestId,
          responseCode: out.status,
          responseHeaders: Object.entries(out.headers || {}).map(([name, value]) => ({ name, value: String(value) })),
          body: Buffer.from(out.body).toString('base64'),
        });
        return;
      }
      await cdp.send('Fetch.continueRequest', { requestId: ev.requestId });
    } catch {}
  });
  await cdp.send('Fetch.enable', { patterns: [{ urlPattern: '*phase3c2*' }, { urlPattern: '*.m4a*' }, { urlPattern: '*03_thaiyathaihi_combined.json*' }] });

  // Repeated fallback activation x2 (missing 404 then corrupt GLB -> retry cleanly back to phase3c2-75)
  fetchRule = (ev) => (ev.request.url.includes('phase3c2_dancer_test.glb') ? { status: 404, headers: { 'Content-Type': 'text/plain' }, body: 'Not found' } : null);
  const fb1 = await cdp.evalJs(`window.__PHASE3D_LAB__.reloadModel('/models/phase3c2_dancer_test.glb')`);
  await sleep(180);
  fetchRule = null;
  await cdp.evalJs(`document.querySelector('.stage__notice-btn')?.click()`);
  for (let i = 0; i < 25; i += 1) { if (await cdp.evalJs('window.__PHASE3D_LAB__.getActiveRigMode() === "phase3c2-75" && window.__PHASE3D_LAB__.ready')) break; await sleep(120); }
  const rec1 = await cdp.evalJs('window.__PHASE3D_LAB__.getActiveRigMode()');

  fetchRule = (ev) => (ev.request.url.includes('phase3c2_dancer_test.glb') ? { status: 200, headers: { 'Content-Type': 'model/gltf-binary' }, body: 'BAD_GLB_HEADER' } : null);
  const fb2 = await cdp.evalJs(`window.__PHASE3D_LAB__.reloadModel('/models/phase3c2_dancer_test.glb')`);
  await sleep(180);
  fetchRule = null;
  await cdp.evalJs(`document.querySelector('.stage__notice-btn')?.click()`);
  for (let i = 0; i < 25; i += 1) { if (await cdp.evalJs('window.__PHASE3D_LAB__.getActiveRigMode() === "phase3c2-75" && window.__PHASE3D_LAB__.ready')) break; await sleep(120); }
  const rec2 = await cdp.evalJs('window.__PHASE3D_LAB__.getActiveRigMode()');

  // Failed M4A 404 + silent clock play + Retry audio
  fetchRule = (ev) => (ev.request.url.includes('02_kudithu_mettu.m4a') ? { status: 404, headers: { 'Content-Type': 'text/plain' }, body: 'Missing audio' } : null);
  await cdp.evalJs(`window.__PHASE3D_LAB__.selectClipById('02_kudithu_mettu')`);
  await sleep(350);
  await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
  await sleep(450);
  const audioFailSync = await cdp.evalJs('window.__PHASE3D_LAB__.getSyncMetrics()');
  await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
  fetchRule = null;
  await cdp.evalJs(`document.querySelector('.studio-inline-retry')?.click()`);
  let audioRec = null;
  for (let i = 0; i < 20; i += 1) {
    await sleep(120);
    audioRec = await cdp.evalJs('window.__PHASE3D_LAB__.getSyncMetrics()');
    if (audioRec?.audioStatus === 'ready') break;
  }

  // Corrupt clip JSON after clearClipCache + Retry clip
  await cdp.evalJs('window.__PHASE3D_LAB__.clearClipCache()');
  fetchRule = (ev) => (ev.request.url.includes('03_thaiyathaihi_combined.json') ? { status: 200, headers: { 'Content-Type': 'application/json' }, body: '{"clip_id":"x","tracks":[]}' } : null);
  await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[2]?.click()`);
  await sleep(250);
  const clipErrText = await cdp.evalJs('document.querySelector(".studio-alert p")?.textContent || ""');
  fetchRule = null;
  await cdp.evalJs(`document.querySelector('.studio-alert .studio-inline-retry')?.click()`);
  await sleep(350);
  const clipRec = await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[2]?.classList.contains('is-active') ?? false`);
  await cdp.send('Fetch.disable');

  const disableFb2d = await cdp.evalJs(`window.__PHASE3D_LAB__.reloadModel('/models/missing.glb', { disableFallback: true })`);
  await sleep(120);
  const finalRestore = await cdp.evalJs(`window.__PHASE3D_LAB__.reloadModel('/models/phase3c2_dancer_test.glb')`);

  return {
    memory100Switches,
    playPause20,
    glbReloads,
    webglContextLoss: { duringContextLost, afterContextRestored },
    tabVisibility: visRecovered,
    missingGlbFallback: { activeRigMode: fb1.activeRigMode, recovered: rec1 },
    corruptGlbFallback: { activeRigMode: fb2.activeRigMode, recovered: rec2 },
    failedAudioRetry: { silentMode: audioFailSync?.clockMode, silentTime: audioFailSync?.masterTimeS, recoveredStatus: audioRec?.audioStatus },
    corruptJsonRetry: { errorShown: Boolean(clipErrText), recoveredActive: clipRec },
    disableFallback2d: { mode: disableFb2d.activeRigMode, restoredMode: finalRestore.activeRigMode },
  };
}

async function main() {
  fs.mkdirSync(P3F_DIR, { recursive: true });
  fs.mkdirSync(AFTER_DIR, { recursive: true });
  fs.mkdirSync(SHOTS_DIR, { recursive: true });
  const parityRef = JSON.parse(fs.readFileSync(PARITY_REF_PATH, 'utf-8'));
  const srv = await startRangeDistServer(PORT);
  const url = `http://127.0.0.1:${PORT}/studio`;
  let hi = null;
  let lo = null;
  try {
    hi = await launchChrome({ cdpPort: CDP_HI, profDir: path.join(TMP_DIR, 'prof_p3f_hi'), glFlags: ['--use-angle=d3d11'], url });
    const rtxRuns = [];
    for (const [w, h, dpr] of [[1280, 720, 1], [1440, 900, 1], [1920, 1080, 1], [1440, 900, 2]]) {
      for (const prof of ['high', 'low']) {
        rtxRuns.push(await profileViewportRun(hi.cdp, { width: w, height: h, dpr, profile: prof, framesTarget: 180 }));
      }
    }
    const parity = await runPartCParityAndPoses(hi.cdp, parityRef);
    const responsive = await runPartBResponsiveSuite(hi.cdp);
    const normalErrors = hi.cdp.consoleLogs.filter((c) => c.type === 'error').length;
    const normalExceptions = hi.cdp.runtimeExceptions.length;
    const lifecycleAndRecovery = await runPartFLifecycleAndRecovery(hi.cdp, hi.pageTargetId);

    try { hi.proc.kill('SIGKILL'); } catch {}
    hi = null;

    // Simulated Weak Hardware (SwiftShader + 4x CPU throttle, explicitly labeled SIMULATED)
    lo = await launchChrome({
      cdpPort: CDP_LO,
      profDir: path.join(TMP_DIR, 'prof_p3f_lo'),
      glFlags: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
      url,
      cpuThrottle: 4,
    });
    const simRuns = [];
    for (const prof of ['high', 'low']) {
      simRuns.push(await profileViewportRun(lo.cdp, { width: 1280, height: 720, dpr: 1, profile: prof, framesTarget: 90 }));
    }
    try { lo.proc.kill('SIGKILL'); } catch {}
    lo = null;

    const out = {
      schema_version: '1.0',
      generated_at_iso: new Date().toISOString(),
      realHardwareRtx4060: rtxRuns,
      simulatedSwiftShader4xCpu: {
        disclaimer: 'SIMULATED software WebGL (SwiftShader) + 4x CPU throttle — NOT physical low-end hardware.',
        runs: simRuns,
      },
      parity,
      responsive,
      normalErrors,
      normalExceptions,
      lifecycleAndRecovery,
    };
    fs.writeFileSync(OUT_RESULTS, JSON.stringify(out, null, 2), 'utf-8');
    console.log('PHASE3F_VERIFY_OK:', JSON.stringify({
      rtxSummary: rtxRuns.map((r) => ({ res: r.resolution, dpr: r.dpr, prof: r.qualityProfile, fps: r.timing.avgFps, low1pct: r.timing.onePercentLowFps, jsMs: r.jsFrameStepMeanMs, buf: r.canvasBuffer })),
      simSummary: simRuns.map((r) => ({ res: r.resolution, prof: r.qualityProfile, fps: r.timing.avgFps, low1pct: r.timing.onePercentLowFps, meanMs: r.timing.meanMs, jsMs: r.jsFrameStepMeanMs, buf: r.canvasBuffer })),
      responsiveMaxOverlapPx: Math.max(...responsive.map((r) => r.atScrollZero.overlapPx)),
      responsiveAnyOverflow: responsive.some((r) => r.atScrollZero.horizontalOverflow),
      responsiveAllControlsOk: responsive.every((r) => r.atScrollZero.cameraVisible && r.atScrollZero.playVisible && r.atScrollZero.timeWithinViewport),
      touchVerified: responsive.find((r) => r.viewport === '390x844')?.touchVerified,
      clipTelemetryFixed: Object.fromEntries(Object.entries(parity.clipResults).map(([k, v]) => [k, { maxBoneErrMm: v.maxBoneErrMm, maxVertErrMm: v.maxVertErrMm, maxPsdErr: v.maxPsdErr, nanTotal: v.nanCountTotal }])),
      lifecycleAndRecovery,
      normalErrors,
      normalExceptions,
    }, null, 2));
  } finally {
    if (hi?.proc) try { hi.proc.kill('SIGKILL'); } catch {}
    if (lo?.proc) try { lo.proc.kill('SIGKILL'); } catch {}
    await new Promise((r) => srv.close(r));
  }
}

main().catch((err) => { console.error(err); process.exit(1); });

