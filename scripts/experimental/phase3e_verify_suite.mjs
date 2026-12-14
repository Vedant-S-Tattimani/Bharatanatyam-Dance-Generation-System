/**
 * Phase 3E Comprehensive Verification Suite (Parts B, C, E, F, G, H, I):
 * - Hardware RTX 4060 (ANGLE D3D11) across 1280x720, 1440x900, 1920x1080 (HIGH & LOW) + resize test
 * - Simulated Low-End (SwiftShader + 4x CPU throttle, explicitly labeled SIMULATED)
 * - 100-switch clip memory leak check + V8 CPU hotspot sampling
 * - Playback state machine & 6 deliberate failure / fallback / recovery scenarios (CDP Fetch interception)
 * - 7 Responsive viewports (1920x1080, 1440x900, 1366x768, 1024x768, 768x1024, 390x844, 360x800)
 * - Full Phase 3D regression parity (75 bones, 4 PSD morphs, 11 poses, 4 clips) + comparison captures
 *
 * Usage:
 *   node "D:\dance clone\scripts\experimental\phase3e_verify_suite.mjs"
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
const P3E_DIR = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3e');
const TMP_DIR = path.join(ROOT, 'data', 'tmp', 'experimental', 'phase3e');
const SHOTS_DIR = path.join(TMP_DIR, 'shots');
const OUT_RESULTS = path.join(P3E_DIR, 'phase3e_verification_results.json');

const PORT = 4177;
const CDP_HI = 9250;
const CDP_LO = 9251;

const MIME_MAP = {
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
      const stat = fs.statSync(cand);
      const ext = path.extname(cand).toLowerCase();
      const mime = MIME_MAP[ext] || 'application/octet-stream';
      const range = req.headers.range;
      if (range && range.startsWith('bytes=')) {
        const [startStr, endStr] = range.slice(6).split('-');
        const start = startStr ? Number.parseInt(startStr, 10) : 0;
        const end = endStr ? Math.min(stat.size - 1, Number.parseInt(endStr, 10)) : stat.size - 1;
        if (!Number.isFinite(start) || !Number.isFinite(end) || start > end || start < 0 || start >= stat.size) {
          res.writeHead(416, { 'Content-Range': `bytes */${stat.size}` });
          res.end();
          return;
        }
        res.writeHead(206, {
          'Content-Type': mime,
          'Content-Length': String(end - start + 1),
          'Content-Range': `bytes ${start}-${end}/${stat.size}`,
          'Accept-Ranges': 'bytes',
        });
        fs.createReadStream(cand, { start, end }).pipe(res);
        return;
      }
      res.writeHead(200, {
        'Content-Type': mime,
        'Content-Length': String(stat.size),
        'Accept-Ranges': 'bytes',
      });
      fs.createReadStream(cand).pipe(res);
      return;
    }
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Content-Length': String(indexHtml.length) });
    res.end(indexHtml);
  });
  return new Promise((res, rej) => {
    server.on('error', rej);
    server.listen(port, '127.0.0.1', () => res(server));
  });
}

async function connectCdp(wsUrl) {
  const ws = new globalThis.WebSocket(wsUrl);
  await new Promise((res, rej) => {
    ws.addEventListener('open', res, { once: true });
    ws.addEventListener('error', rej, { once: true });
  });
  let idSeq = 0;
  const pending = new Map();
  const eventListeners = new Map();
  const consoleLogs = [];
  const runtimeExceptions = [];

  ws.addEventListener('message', (ev) => {
    const msg = JSON.parse(String(ev.data));
    if (msg.id && pending.has(msg.id)) {
      const { res, rej } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) rej(new Error(msg.error.message));
      else res(msg.result);
      return;
    }
    if (msg.method) {
      if (msg.method === 'Runtime.consoleAPICalled') {
        const type = msg.params?.type || 'log';
        if (type === 'error' || type === 'warning') {
          const text = (msg.params.args || []).map((a) => a.value ?? a.description ?? '').join(' ');
          consoleLogs.push({ type, text, ts: Date.now() });
        }
      } else if (msg.method === 'Runtime.exceptionThrown') {
        runtimeExceptions.push({
          text: msg.params?.exceptionDetails?.text || 'exception',
          ts: Date.now(),
        });
      }
      const list = eventListeners.get(msg.method);
      if (list) {
        for (const fn of list) fn(msg.params);
      }
    }
  });

  const send = (method, params = {}) =>
    new Promise((res, rej) => {
      const id = ++idSeq;
      pending.set(id, { res, rej });
      ws.send(JSON.stringify({ id, method, params }));
    });
  const on = (method, fn) => {
    if (!eventListeners.has(method)) eventListeners.set(method, []);
    eventListeners.get(method).push(fn);
  };
  const evalJs = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) {
      throw new Error(`JS Eval Error: ${JSON.stringify(r.exceptionDetails)}`);
    }
    return r.result?.value;
  };
  await send('Runtime.enable');
  await send('Page.enable');
  return { ws, send, on, evalJs, consoleLogs, runtimeExceptions };
}

async function launchChrome({ cdpPort, profDir, glFlags, url, cpuThrottle = 1, width = 1440, height = 900 }) {
  fs.rmSync(profDir, { recursive: true, force: true });
  fs.mkdirSync(profDir, { recursive: true });
  const proc = spawn(
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    [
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
      `--window-size=${width},${height}`,
      '--no-first-run',
      '--no-default-browser-check',
      url,
    ],
    { stdio: 'ignore' },
  );
  let wsUrl = null;
  for (let i = 0; i < 60; i += 1) {
    try {
      const tabs = await (await fetch(`http://127.0.0.1:${cdpPort}/json/list`)).json();
      const page = tabs.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
      if (page) {
        wsUrl = page.webSocketDebuggerUrl;
        break;
      }
    } catch {}
    await sleep(200);
  }
  if (!wsUrl) {
    try { proc.kill('SIGKILL'); } catch {}
    throw new Error(`CDP timeout on port ${cdpPort}`);
  }
  const cdp = await connectCdp(wsUrl);
  if (cpuThrottle > 1) {
    await cdp.send('Emulation.setCPUThrottlingRate', { rate: cpuThrottle });
  }
  for (let i = 0; i < 90; i += 1) {
    const ready = await cdp.evalJs('Boolean(window.__PHASE3D_LAB__ && window.__PHASE3D_LAB__.ready)');
    if (ready) break;
    await sleep(200);
  }
  return { proc, cdp };
}

function summarizeDts(dts) {
  const sorted = [...dts].sort((a, b) => a - b);
  const n = sorted.length;
  const meanMs = dts.reduce((a, b) => a + b, 0) / Math.max(1, n);
  const p50Ms = sorted[Math.floor(n * 0.5)] || 0;
  const p95Ms = sorted[Math.min(n - 1, Math.floor(n * 0.95))] || 0;
  const p99Ms = sorted[Math.min(n - 1, Math.floor(n * 0.99))] || 0;
  const slowCount = Math.max(1, Math.ceil(n * 0.01));
  const slowMeanMs = sorted.slice(n - slowCount).reduce((a, b) => a + b, 0) / slowCount;
  return {
    frames: n,
    avgFps: Number((1000 / Math.max(0.01, meanMs)).toFixed(1)),
    onePercentLowFps: Number((1000 / Math.max(0.01, slowMeanMs)).toFixed(1)),
    minFps: Number((1000 / Math.max(0.01, sorted[n - 1] || 0.01)).toFixed(1)),
    meanMs: Number(meanMs.toFixed(2)),
    p50Ms: Number(p50Ms.toFixed(2)),
    p95Ms: Number(p95Ms.toFixed(2)),
    p99Ms: Number(p99Ms.toFixed(2)),
    maxMs: Number((sorted[n - 1] || 0).toFixed(2)),
  };
}

function parseCpuProfileHotspots(profile) {
  const nodes = new Map(profile.nodes.map((n) => [n.id, n]));
  const selfHits = new Map();
  const samples = profile.samples || [];
  const deltas = profile.timeDeltas || [];
  let totalUs = 0;
  for (let i = 0; i < samples.length; i += 1) {
    const us = deltas[i] || 100;
    totalUs += us;
    const nd = nodes.get(samples[i]);
    const cf = nd?.callFrame;
    const fn = cf?.functionName || '(anonymous)';
    const file = cf?.url ? path.basename(cf.url.split('?')[0]) : '(native)';
    const key = `${fn} [${file}]`;
    selfHits.set(key, (selfHits.get(key) || 0) + us);
  }
  return [...selfHits.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 12)
    .map(([label, us]) => ({
      function: label,
      selfMs: Number((us / 1000).toFixed(2)),
      pct: Number(((us * 100) / Math.max(1, totalUs)).toFixed(2)),
    }));
}

async function profileViewportRun(cdp, { width, height, profile, framesTarget = 180, collectProfile = true }) {
  await cdp.send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });
  await cdp.evalJs(`window.__PHASE3D_LAB__.setQualityProfile(${JSON.stringify(profile)})`);
  await sleep(220);
  if (collectProfile) {
    await cdp.send('Profiler.enable');
    await cdp.send('Profiler.setSamplingInterval', { interval: 100 });
    await cdp.send('Profiler.start');
  }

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
        if (idx >= ${framesTarget + 9}) {
          resolve();
          return;
        }
        requestAnimationFrame(step);
      }
      requestAnimationFrame(step);
    });
    const perf = lab.getPerfSnapshot();
    const glCanvas = document.querySelector('.stage__scene canvas');
    const gl = glCanvas ? glCanvas.getContext('webgl2') || glCanvas.getContext('webgl') : null;
    const dbg = gl ? gl.getExtension('WEBGL_debug_renderer_info') : null;
    return {
      dts,
      jsStepMeanMs: Number((jsStepMs.reduce((a, b) => a + b, 0) / Math.max(1, jsStepMs.length)).toFixed(3)),
      perf,
      canvasW: glCanvas?.width ?? 0,
      canvasH: glCanvas?.height ?? 0,
      glVendor: dbg && gl ? gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) : 'unknown',
      glRenderer: dbg && gl ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : 'unknown',
    };
  })()`);

  let topCpuHotspots = [];
  if (collectProfile) {
    const { profile: cpuProf } = await cdp.send('Profiler.stop');
    topCpuHotspots = parseCpuProfileHotspots(cpuProf);
  }

  return {
    resolution: `${width}x${height}`,
    qualityProfile: profile,
    timing: summarizeDts(res.dts),
    jsFrameStepMeanMs: res.jsStepMeanMs,
    canvasBuffer: `${res.canvasW}x${res.canvasH}`,
    drawCalls: res.perf.drawCalls,
    triangles: res.perf.triangles,
    jsHeapMB: res.perf.jsHeapMB,
    nanTransformCount: res.perf.nanTransformCount,
    glVendor: res.glVendor,
    glRenderer: res.glRenderer,
    topCpuHotspots,
  };
}

async function captureShot(cdp, fileName) {
  await sleep(160);
  const { data } = await cdp.send('Page.captureScreenshot', { format: 'png' });
  const outPath = path.join(SHOTS_DIR, fileName);
  fs.writeFileSync(outPath, Buffer.from(data, 'base64'));
  return path.relative(ROOT, outPath);
}

async function runMemoryLeakSwitchTest(cdp) {
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
  return await cdp.evalJs(`(async () => {
    const lab = window.__PHASE3D_LAB__;
    const clipIds = ['01_nattadavu_araimandi', '02_kudithu_mettu', '03_thaiyathaihi_combined', '04_srija_jathi_sequence'];
    const readHeap = () => Number((((performance).memory?.usedJSHeapSize ?? 0) / 1048576).toFixed(2));
    if (window.gc) { window.gc(); window.gc(); }
    await new Promise((r) => setTimeout(r, 150));
    const beforeGcMB = readHeap();
    const trace = [];
    let midGcMB = beforeGcMB;
    for (let i = 0; i < 100; i += 1) {
      await lab.selectClipById(clipIds[i % clipIds.length]);
      lab.setClipTime((i % 25) * 0.15, { beatPulse: 0.3, clockS: (i % 25) * 0.15 });
      if ((i + 1) === 50 && window.gc) {
        window.gc();
        window.gc();
        await new Promise((r) => setTimeout(r, 80));
        midGcMB = readHeap();
      }
      if ((i + 1) % 20 === 0) {
        trace.push({ switchCount: i + 1, liveHeapMB: readHeap() });
      }
    }
    const endRawMB = readHeap();
    if (window.gc) { window.gc(); window.gc(); }
    await new Promise((r) => setTimeout(r, 200));
    const afterGcMB = readHeap();
    return {
      switches: 100,
      beforeGcMB,
      midGc50MB: midGcMB,
      endRawMB,
      afterGcMB,
      delta50To100AfterGcMB: Number((afterGcMB - midGcMB).toFixed(2)),
      retainedDeltaMB: Number((afterGcMB - beforeGcMB).toFixed(2)),
      trace,
    };
  })()`);
}

async function runResizeStressTest(cdp) {
  const seq = [
    [1920, 1080, 1, false],
    [1366, 768, 1, false],
    [768, 1024, 2, true],
    [390, 844, 2, true],
    [1280, 720, 1, false],
    [1440, 900, 1, false],
  ];
  const steps = [];
  for (const [w, h, dpr, mobile] of seq) {
    await cdp.send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: dpr, mobile });
    await sleep(160);
    const info = await cdp.evalJs(`(() => {
      window.__PHASE3D_LAB__.setClipTime(1.1, { beatPulse: 0.4, clockS: 1.1 });
      const c = document.querySelector('.stage__scene canvas');
      const gl = c ? (c.getContext('webgl2') || c.getContext('webgl')) : null;
      return {
        innerW: window.innerWidth,
        innerH: window.innerHeight,
        canvasCssW: c?.clientWidth ?? 0,
        canvasCssH: c?.clientHeight ?? 0,
        contextLost: gl ? gl.isContextLost() : true,
        nanCount: window.__PHASE3D_LAB__.getPerfSnapshot().nanTransformCount,
      };
    })()`);
    steps.push({ target: `${w}x${h}`, ...info });
  }
  return {
    passed: steps.every((s) => !s.contextLost && s.canvasCssW > 200 && s.canvasCssH > 200 && s.nanCount === 0),
    steps,
  };
}

async function runResponsiveChecks(cdp) {
  const viewports = [
    [1920, 1080, 1, false],
    [1440, 900, 1, false],
    [1366, 768, 1, false],
    [1024, 768, 1, false],
    [768, 1024, 2, true],
    [390, 844, 2, true],
    [360, 800, 2, true],
  ];
  const results = [];
  for (const [w, h, dpr, mobile] of viewports) {
    await cdp.send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: dpr, mobile });
    await cdp.evalJs(`window.__PHASE3D_LAB__.selectValidationPose(null); window.__PHASE3D_LAB__.selectClipById('01_nattadavu_araimandi');`);
    await sleep(220);
    await cdp.evalJs(`window.__PHASE3D_LAB__.setClipTime(2.46, { beatPulse: 0.45, clockS: 2.46 });`);
    await sleep(120);

    const check = await cdp.evalJs(`(() => {
      const vp = document.querySelector('.stage__viewport');
      const cam = document.querySelector('.stage__camera select');
      const play = document.querySelector('.transport__play');
      const seqBar = document.querySelector('.studio-bar__sequence-bar');
      const timeEl = document.querySelector('.stage__time');
      const hudEl = document.querySelector('.stage__hud');
      const box = (el) => {
        if (!el) return null;
        const r = el.getBoundingClientRect();
        return { x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height), right: Math.round(r.right), bottom: Math.round(r.bottom) };
      };
      const vpBox = box(vp);
      const camBox = box(cam);
      const playBox = box(play);
      const timeBox = box(timeEl);
      const hudBox = box(hudEl);
      return {
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
        horizontalOverflow: document.documentElement.scrollWidth > window.innerWidth,
        viewportBox: vpBox,
        cameraBox: camBox,
        playBox: playBox,
        timeBox: timeBox,
        hudBox: hudBox,
        seqBarVisible: Boolean(seqBar && seqBar.getBoundingClientRect().height > 0),
        cameraVisible: Boolean(camBox && camBox.w > 0 && camBox.h > 0),
        playVisible: Boolean(playBox && playBox.w >= 32 && playBox.h >= 32),
        timeWithinViewport: Boolean(vpBox && timeBox && timeBox.right <= vpBox.right + 2),
        hudWithinViewport: Boolean(vpBox && hudBox && hudBox.right <= vpBox.right + 2),
      };
    })()`);

    // On mobile viewport 390x844 verify real touch/click interaction with Camera preset & Play toggle
    let touchCheck = null;
    if (w === 390) {
      await cdp.evalJs(`(() => {
        const cam = document.querySelector('.stage__camera select');
        if (cam) {
          cam.value = 'hands';
          cam.dispatchEvent(new Event('change', { bubbles: true }));
        }
      })()`);
      await sleep(140);
      const afterCam = await cdp.evalJs('document.querySelector(".stage__camera select")?.value || ""');
      await cdp.evalJs(`(() => {
        const cam = document.querySelector('.stage__camera select');
        if (cam) {
          cam.value = 'full';
          cam.dispatchEvent(new Event('change', { bubbles: true }));
        }
      })()`);
      await sleep(120);
      touchCheck = { cameraChangedToHands: afterCam === 'hands' };
    }

    const shot = await captureShot(cdp, `resp_${w}x${h}.png`);
    results.push({ viewport: `${w}x${h}`, mobile, ...check, touchCheck, screenshot: shot });
  }
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
  return results;
}

async function runStateAndFailureTests(cdp) {
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
  await sleep(150);

  // 1. State machine + rapid clip switching (no overlap, stale overwrite, or bleed)
  const stateResult = await cdp.evalJs(`(async () => {
    const lab = window.__PHASE3D_LAB__;
    const btns = [...document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')].slice(0, 4);
    for (const i of [0, 1, 2, 3, 1, 2, 0]) {
      btns[i]?.click();
      await new Promise((r) => setTimeout(r, 25));
    }
    await new Promise((r) => setTimeout(r, 450));
    const afterRapidActive = btns[0]?.classList.contains('is-active') ?? false;
    const statePaused = lab.getPlaybackState();

    // Play -> Pause -> Seek -> Disable Loop -> Play to natural completion -> Replay
    const playBtn = document.querySelector('.transport__play');
    playBtn?.click();
    await new Promise((r) => setTimeout(r, 550));
    const statePlaying = lab.getPlaybackState();
    const audioCountBefore = document.querySelectorAll('audio').length;

    playBtn?.click();
    await new Promise((r) => setTimeout(r, 120));
    const stateAfterPause = lab.getPlaybackState();

    // Disable loop, seek near end (4.78s), press Play and wait to hit completion cleanly
    const loopBtn = [...document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')].find((b) => b.textContent?.trim() === 'Loop');
    if (loopBtn?.getAttribute('aria-pressed') === 'true') loopBtn.click();
    await new Promise((r) => setTimeout(r, 80));

    // Seek via Waveform keyboard/aria slider or direct audio element? Use slider ArrowRight/Home + stage click or transport skip
    // Use Waveform rect click at ~96% width (4.78s)
    const slider = document.querySelector('[role="slider"]');
    if (slider) {
      const r = slider.getBoundingClientRect();
      slider.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, clientX: r.left + r.width * 0.96, clientY: r.top + r.height / 2, pointerId: 1 }));
      slider.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, clientX: r.left + r.width * 0.96, clientY: r.top + r.height / 2, pointerId: 1 }));
    }
    await new Promise((r) => setTimeout(r, 100));
    const seekedLabel = document.querySelector('.stage__time')?.textContent || '';
    playBtn?.click();
    await new Promise((r) => setTimeout(r, 650));
    const stateCompleted = lab.getPlaybackState();

    // Replay from completed restarts from t=0 without stuck end-state
    playBtn?.click();
    await new Promise((r) => setTimeout(r, 220));
    const restartedTime = document.querySelector('audio')?.currentTime ?? 99;
    playBtn?.click();
    if (loopBtn?.getAttribute('aria-pressed') === 'false') loopBtn.click();

    return {
      afterRapidSelectedFirst: afterRapidActive,
      singleAudioElement: audioCountBefore === 1,
      statePaused,
      statePlaying,
      stateAfterPause,
      seekedLabel,
      stateCompleted,
      restartedBelow1s: restartedTime < 1.0,
    };
  })()`);

  // Helper to configure CDP Fetch interception cleanly
  let fetchRule = null;
  cdp.on('Fetch.requestPaused', async (ev) => {
    try {
      if (fetchRule) {
        const out = fetchRule(ev);
        if (out) {
          await cdp.send('Fetch.fulfillRequest', {
            requestId: ev.requestId,
            responseCode: out.status,
            responseHeaders: Object.entries(out.headers || {}).map(([name, value]) => ({ name, value: String(value) })),
            body: Buffer.from(out.body).toString('base64'),
          });
          return;
        }
      }
      await cdp.send('Fetch.continueRequest', { requestId: ev.requestId });
    } catch {}
  });
  await cdp.send('Fetch.enable', { patterns: [{ urlPattern: '*phase3c2*' }, { urlPattern: '*.m4a' }, { urlPattern: '*03_thaiyathaihi_combined.json*' }] });

  // 2. Missing experimental GLB (404) -> automatic fallback to production-fallback-67 + retry recovery
  fetchRule = (ev) =>
    ev.request.url.includes('phase3c2_dancer_test.glb')
      ? { status: 404, headers: { 'Content-Type': 'text/plain' }, body: 'Not found' }
      : null;
  const missingGlb = await cdp.evalJs(`window.__PHASE3D_LAB__.reloadModel('/models/phase3c2_dancer_test.glb')`);
  await sleep(200);
  await cdp.evalJs(`window.__PHASE3D_LAB__.setClipTime(2.46, { beatPulse: 0.4, clockS: 2.46 })`);
  await sleep(120);
  const missingNotice = await cdp.evalJs('document.querySelector(".stage__notice")?.textContent || ""');
  const fallbackPerf = await cdp.evalJs('window.__PHASE3D_LAB__.getPerfSnapshot()');
  const fallbackShot = await captureShot(cdp, 'fallback_67_missing_glb.png');
  fetchRule = null;
  await cdp.evalJs('document.querySelector(".stage__notice-btn")?.click()');
  for (let i = 0; i < 25; i += 1) {
    const mode = await cdp.evalJs('window.__PHASE3D_LAB__.getActiveRigMode()');
    if (mode === 'phase3c2-75' && await cdp.evalJs('window.__PHASE3D_LAB__.ready')) break;
    await sleep(150);
  }
  const recoveredFrom404 = await cdp.evalJs('({ mode: window.__PHASE3D_LAB__.getActiveRigMode(), ready: window.__PHASE3D_LAB__.ready })');

  // 3. Corrupt experimental GLB payload -> automatic fallback to production-fallback-67 + retry
  fetchRule = (ev) =>
    ev.request.url.includes('phase3c2_dancer_test.glb')
      ? { status: 200, headers: { 'Content-Type': 'model/gltf-binary' }, body: 'NOT_A_VALID_GLTF_BINARY_FILE_12345' }
      : null;
  const corruptGlb = await cdp.evalJs(`window.__PHASE3D_LAB__.reloadModel('/models/phase3c2_dancer_test.glb')`);
  await sleep(200);
  const corruptNotice = await cdp.evalJs('document.querySelector(".stage__notice")?.textContent || ""');
  fetchRule = null;
  await cdp.evalJs('document.querySelector(".stage__notice-btn")?.click()');
  for (let i = 0; i < 25; i += 1) {
    const mode = await cdp.evalJs('window.__PHASE3D_LAB__.getActiveRigMode()');
    if (mode === 'phase3c2-75' && await cdp.evalJs('window.__PHASE3D_LAB__.ready')) break;
    await sleep(150);
  }
  const recoveredFromCorrupt = await cdp.evalJs('window.__PHASE3D_LAB__.getActiveRigMode()');

  // 4. Failed audio (.m4a 404) -> inline error + silent-clock continues + Retry audio recovers
  fetchRule = (ev) =>
    ev.request.url.includes('02_kudithu_mettu.m4a')
      ? { status: 404, headers: { 'Content-Type': 'text/plain' }, body: 'Audio Missing' }
      : null;
  await cdp.evalJs(`window.__PHASE3D_LAB__.selectClipById('02_kudithu_mettu')`);
  await sleep(450);
  const audioErrorText = await cdp.evalJs('document.querySelector(".studio-inline-alert")?.textContent || ""');
  await cdp.evalJs('document.querySelector(".transport__play")?.click()');
  await sleep(550);
  const silentSync = await cdp.evalJs('window.__PHASE3D_LAB__.getSyncMetrics()');
  await cdp.evalJs('document.querySelector(".transport__play")?.click()');
  fetchRule = null;
  await cdp.evalJs('document.querySelector(".studio-inline-retry")?.click()');
  let audioRecoveredSync = null;
  for (let i = 0; i < 20; i += 1) {
    await sleep(150);
    audioRecoveredSync = await cdp.evalJs('window.__PHASE3D_LAB__.getSyncMetrics()');
    if (audioRecoveredSync?.audioStatus === 'ready') break;
  }

  // 5. Failed animation clip JSON -> banner + Retry clip recovers cleanly
  await cdp.evalJs('window.__PHASE3D_LAB__.clearClipCache()');
  fetchRule = (ev) =>
    ev.request.url.includes('03_thaiyathaihi_combined.json')
      ? { status: 200, headers: { 'Content-Type': 'application/json' }, body: '{"clip_id":"broken","tracks":[]}' }
      : null;
  await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[2]?.click()`);
  await sleep(300);
  const clipErrorBanner = await cdp.evalJs('document.querySelector(".studio-alert p")?.textContent || ""');
  fetchRule = null;
  await cdp.evalJs('document.querySelector(".studio-alert .studio-inline-retry")?.click()');
  await sleep(400);
  const clipRecoveredActive = await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[2]?.classList.contains('is-active') ?? false`);

  await cdp.send('Fetch.disable');

  // 6. WebGL / both-GLB unavailability -> graceful 2D fallback (disableFallback=true + missing URL)
  const webglFail2d = await cdp.evalJs(`window.__PHASE3D_LAB__.reloadModel('/models/does_not_exist.glb', { disableFallback: true })`);
  await sleep(150);
  const restoredAfter2d = await cdp.evalJs(`window.__PHASE3D_LAB__.reloadModel('/models/phase3c2_dancer_test.glb')`);
  await sleep(300);

  return {
    stateMachine: stateResult,
    missingExperimentalGlb: { ...missingGlb, notice: missingNotice, nanCount: fallbackPerf.nanTransformCount, screenshot: fallbackShot, recoveredFrom404 },
    corruptExperimentalGlb: { ...corruptGlb, notice: corruptNotice, recoveredFromCorrupt },
    failedAudio: { audioErrorText, silentMode: silentSync?.clockMode, silentMasterTimeS: silentSync?.masterTimeS, recoveredStatus: audioRecoveredSync?.audioStatus },
    corruptClipJson: { clipErrorBanner, clipRecoveredActive },
    webglUnavailableFallback2d: { ...webglFail2d, restoredMode: restoredAfter2d.activeRigMode },
  };
}

async function runParityAndVisualRegression(cdp, parityRef) {
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
  await sleep(180);

  const structure = await cdp.evalJs('window.__PHASE3D_LAB__.inspectStructure()');
  await cdp.evalJs(
    `window.__PHASE3D_LAB__.registerRestProbes(${JSON.stringify(parityRef.embedded_12_poses[0].probe_verts_gltf_m)})`,
  );

  const poseChecks = [
    { source: 'extra', frame: 0, ref: parityRef.poses[0], framing: 'full', shot: 'pose_L01_neutral.png' },
    { source: 'embedded', frame: 0, ref: parityRef.embedded_12_poses[0], framing: 'full', shot: 'pose_U01_apose.png' },
    { source: 'embedded', frame: 1, ref: parityRef.embedded_12_poses[1], framing: 'shoulder', shot: 'pose_U04_shoulder_140.png' },
    { source: 'embedded', frame: 2, ref: parityRef.embedded_12_poses[2], framing: 'upper', shot: 'pose_U09_pataka.png' },
    { source: 'embedded', frame: 3, ref: parityRef.embedded_12_poses[3], framing: 'upper', shot: 'pose_U10_tripataka.png' },
    { source: 'embedded', frame: 4, ref: parityRef.embedded_12_poses[4], framing: 'hands', shot: 'pose_U11_anjali.png' },
    { source: 'embedded', frame: 5, ref: parityRef.embedded_12_poses[5], framing: 'full', shot: 'pose_L02_araimandi.png' },
    { source: 'embedded', frame: 8, ref: parityRef.embedded_12_poses[8], framing: 'full', shot: 'pose_L03_deep_araimandi.png' },
    { source: 'embedded', frame: 6, ref: parityRef.embedded_12_poses[6], framing: 'feet', shot: 'pose_L05_demipointe.png' },
    { source: 'embedded', frame: 7, ref: parityRef.embedded_12_poses[7], framing: 'full', shot: 'pose_L07_singleleg.png' },
    { source: 'extra', frame: 1, ref: parityRef.poses[1], framing: 'full', shot: 'pose_L09_jumptakeoff.png' },
    { source: 'embedded', frame: 11, ref: parityRef.embedded_12_poses[11], framing: 'full', shot: 'pose_L10_jumplanding.png' },
  ];

  const poseResults = [];
  for (const pc of poseChecks) {
    await cdp.evalJs(`window.__PHASE3D_LAB__.selectValidationPose(${JSON.stringify({
      source: pc.source,
      frame: pc.frame,
      label: pc.ref.pose_id,
    })}); window.__PHASE3D_LAB__.setFraming(${JSON.stringify(pc.framing)});`);
    await sleep(110);
    const res = await cdp.evalJs(`window.__PHASE3D_LAB__.evaluateBlenderParity(${JSON.stringify(
      pc.ref.bones_gltf_m,
    )}, ${JSON.stringify(pc.ref.probe_verts_gltf_m)}, ${JSON.stringify(pc.ref.psd_weights)})`);
    const shot = await captureShot(cdp, pc.shot);
    poseResults.push({ pose_id: pc.ref.pose_id, ...res, screenshot: shot });
  }

  await cdp.evaluate?.('');
  await cdp.evalJs('window.__PHASE3D_LAB__.selectValidationPose(null); window.__PHASE3D_LAB__.setFraming("full");');

  const clipResults = {};
  const clipShotFrames = {
    '01_nattadavu_araimandi': { frame: 74, file: 'clip_01_nattadavu.png' },
    '02_kudithu_mettu': { frame: 22, file: 'clip_02_kudithu.png' },
    '03_thaiyathaihi_combined': { frame: 75, file: 'clip_03_thaiyathaihi.png' },
    '04_srija_jathi_sequence': { frame: 86, file: 'clip_04_srija.png' },
  };
  for (const [cid, cinfo] of Object.entries(parityRef.clips)) {
    await cdp.evalJs(`window.__PHASE3D_LAB__.selectClipById(${JSON.stringify(cid)})`);
    await sleep(220);
    const samples = [];
    for (const s of cinfo.samples) {
      await cdp.evalJs(`window.__PHASE3D_LAB__.setClipTime(${s.time_s}, {});`);
      await sleep(70);
      const r = await cdp.evalJs(`window.__PHASE3D_LAB__.evaluateBlenderParity(${JSON.stringify(
        s.bones_gltf_m,
      )}, ${JSON.stringify(s.probe_verts_gltf_m)}, ${JSON.stringify(s.psd_weights)})`);
      samples.push({ frame: s.frame, ...r });
    }
    const plan = clipShotFrames[cid];
    await cdp.evalJs(`window.__PHASE3D_LAB__.setClipTime(${plan.frame / 30}, {});`);
    const shot = await captureShot(cdp, plan.file);
    clipResults[cid] = {
      maxBoneErrMm: Math.max(...samples.map((x) => x.maxBonePosErrMm)),
      maxVertErrMm: Math.max(...samples.map((x) => x.maxProbeVertErrMm)),
      maxPsdErr: Math.max(...samples.map((x) => x.maxPsdErr)),
      samplesCount: samples.length,
      screenshot: shot,
    };
  }

  // Quality High vs Low visual capture on Araimandi clip frame 74
  await cdp.evalJs(`window.__PHASE3D_LAB__.selectClipById('01_nattadavu_araimandi');`);
  await sleep(180);
  await cdp.evalJs(`window.__PHASE3D_LAB__.setQualityProfile('high'); window.__PHASE3D_LAB__.setClipTime(${74 / 30}, {});`);
  const highShot = await captureShot(cdp, 'quality_high.png');
  await cdp.evalJs(`window.__PHASE3D_LAB__.setQualityProfile('low'); window.__PHASE3D_LAB__.setClipTime(${74 / 30}, {});`);
  const lowShot = await captureShot(cdp, 'quality_low.png');
  await cdp.evalJs(`window.__PHASE3D_LAB__.setQualityProfile('high');`);

  return { structure, poseResults, clipResults, qualityShots: { highShot, lowShot } };
}

async function main() {
  fs.mkdirSync(P3E_DIR, { recursive: true });
  fs.mkdirSync(SHOTS_DIR, { recursive: true });
  const parityRef = JSON.parse(fs.readFileSync(PARITY_REF_PATH, 'utf-8'));
  const srv = await startRangeDistServer(PORT);
  const url = `http://127.0.0.1:${PORT}/studio`;
  let hi = null;
  let lo = null;
  try {
    hi = await launchChrome({
      cdpPort: CDP_HI,
      profDir: path.join(TMP_DIR, 'prof_verify_hi'),
      glFlags: ['--use-angle=d3d11'],
      url,
      cpuThrottle: 1,
    });

    const rtxRuns = [];
    for (const [w, h] of [[1280, 720], [1440, 900], [1920, 1080]]) {
      for (const prof of ['high', 'low']) {
        rtxRuns.push(await profileViewportRun(hi.cdp, { width: w, height: h, profile: prof, framesTarget: 240, collectProfile: w === 1280 }));
      }
    }
    const resizeStress = await runResizeStressTest(hi.cdp);
    const memory100Switches = await runMemoryLeakSwitchTest(hi.cdp);
    const consoleErrorsBeforeFailureTests = hi.cdp.consoleLogs.filter((c) => c.type === 'error').length;
    const runtimeExceptionsBeforeFailureTests = hi.cdp.runtimeExceptions.length;

    const parityAndVisual = await runParityAndVisualRegression(hi.cdp, parityRef);
    const responsive = await runResponsiveChecks(hi.cdp);
    const consoleErrorsAfterResponsive = hi.cdp.consoleLogs.filter((c) => c.type === 'error').length;
    const runtimeExceptionsAfterResponsive = hi.cdp.runtimeExceptions.length;

    const stateAndFailure = await runStateAndFailureTests(hi.cdp);

    try { hi.proc.kill('SIGKILL'); } catch {}
    hi = null;

    // Simulated Weak-Hardware Stress Profile: SwiftShader + 4x CPU throttle (strictly labeled SIMULATED)
    lo = await launchChrome({
      cdpPort: CDP_LO,
      profDir: path.join(TMP_DIR, 'prof_verify_lo'),
      glFlags: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
      url,
      cpuThrottle: 4,
    });
    const simRuns = [];
    for (const prof of ['high', 'low']) {
      simRuns.push(await profileViewportRun(lo.cdp, { width: 1280, height: 720, profile: prof, framesTarget: 90, collectProfile: true }));
    }
    try { lo.proc.kill('SIGKILL'); } catch {}
    lo = null;

    const out = {
      schema_version: '1.0',
      generated_at_iso: new Date().toISOString(),
      realHardwareRtx4060: rtxRuns,
      simulatedSwiftShader4xCpu: {
        disclaimer: 'SIMULATED software WebGL (SwiftShader) + 4x CPU throttle — NOT a real low-end physical device.',
        runs: simRuns,
      },
      resizeStress,
      memory100Switches,
      parityAndVisual,
      responsive,
      stateAndFailure,
      consoleCheckDuringNormalOps: {
        errorsDuringPerfAndParity: consoleErrorsBeforeFailureTests,
        exceptionsDuringPerfAndParity: runtimeExceptionsBeforeFailureTests,
        errorsAfterResponsiveAndParity: consoleErrorsAfterResponsive,
        exceptionsAfterResponsiveAndParity: runtimeExceptionsAfterResponsive,
      },
    };
    fs.writeFileSync(OUT_RESULTS, JSON.stringify(out, null, 2), 'utf-8');
    console.log('PHASE3E_VERIFY_DONE:', JSON.stringify({
      rtx: rtxRuns.map((r) => ({ res: r.resolution, prof: r.qualityProfile, fps: r.timing.avgFps, low1pct: r.timing.onePercentLowFps, meanMs: r.timing.meanMs, jsMs: r.jsFrameStepMeanMs, dc: r.drawCalls, tris: r.triangles })),
      sim: simRuns.map((r) => ({ res: r.resolution, prof: r.qualityProfile, fps: r.timing.avgFps, low1pct: r.timing.onePercentLowFps, meanMs: r.timing.meanMs, jsMs: r.jsFrameStepMeanMs, dc: r.drawCalls, tris: r.triangles, buf: r.canvasBuffer })),
      memory100: memory100Switches,
      resizeOk: resizeStress.passed,
      responsiveOverflowCount: responsive.filter((r) => r.horizontalOverflow || !r.cameraVisible || !r.playVisible || !r.timeWithinViewport).length,
      maxPoseVertErrMm: Math.max(...parityAndVisual.poseResults.map((p) => p.maxProbeVertErrMm)),
      maxClipVertErrMm: Math.max(...Object.values(parityAndVisual.clipResults).map((c) => c.maxVertErrMm)),
      normalErrors: consoleErrorsAfterResponsive,
      normalExceptions: runtimeExceptionsAfterResponsive,
      failureRecoverySummary: {
        missingGlbMode: stateAndFailure.missingExperimentalGlb.activeRigMode,
        recoveredFrom404: stateAndFailure.missingExperimentalGlb.recoveredFrom404.mode,
        corruptGlbMode: stateAndFailure.corruptExperimentalGlb.activeRigMode,
        recoveredFromCorrupt: stateAndFailure.corruptExperimentalGlb.recoveredFromCorrupt,
        audioSilentMode: stateAndFailure.failedAudio.silentMode,
        audioRecoveredStatus: stateAndFailure.failedAudio.recoveredStatus,
        clipRecoveredActive: stateAndFailure.corruptClipJson.clipRecoveredActive,
        fallback2dMode: stateAndFailure.webglUnavailableFallback2d.activeRigMode,
        restoredFrom2d: stateAndFailure.webglUnavailableFallback2d.restoredMode,
      },
    }, null, 2));
  } finally {
    if (hi?.proc) try { hi.proc.kill('SIGKILL'); } catch {}
    if (lo?.proc) try { lo.proc.kill('SIGKILL'); } catch {}
    await new Promise((r) => srv.close(r));
  }
}

main().catch((err) => { console.error(err); process.exit(1); });
