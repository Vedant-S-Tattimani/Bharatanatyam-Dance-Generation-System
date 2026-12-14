/**
 * Phase 3E Part A: Comprehensive Baseline Performance, Memory, React Commit & Audio-Sync Profiler
 * against UNMODIFIED Phase 3D (`data/blender/experimental/phase3d/frontend_exp/dist`).
 *
 * Usage:
 *   node "D:\dance clone\scripts\experimental\phase3e_profile_baseline.mjs"
 */

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../..');
const FE_DIR = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3d', 'frontend_exp');
const DIST_DIR = path.join(FE_DIR, 'dist');
const P3E_DIR = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3e');
const TMP_DIR = path.join(ROOT, 'data', 'tmp', 'experimental', 'phase3e');
const OUT_PROFILE = path.join(P3E_DIR, 'phase3e_baseline_profile.json');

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
};

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function startDistServer(port) {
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
      const ext = path.extname(cand).toLowerCase();
      res.writeHead(200, { 'Content-Type': MIME_MAP[ext] || 'application/octet-stream' });
      fs.createReadStream(cand).pipe(res);
      return;
    }
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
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
  ws.addEventListener('message', (ev) => {
    const msg = JSON.parse(String(ev.data));
    if (msg.id && pending.has(msg.id)) {
      const { res, rej } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) rej(new Error(msg.error.message));
      else res(msg.result);
    }
  });
  const send = (method, params = {}) =>
    new Promise((res, rej) => {
      const id = ++idSeq;
      pending.set(id, { res, rej });
      ws.send(JSON.stringify({ id, method, params }));
    });
  const evalJs = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
    return r.result?.value;
  };
  await send('Runtime.enable');
  await send('Performance.enable');
  return { ws, send, evalJs };
}

async function launchChrome({ cdpPort, profDir, glFlags, url, cpuThrottle = 1, width = 1440, height = 900 }) {
  fs.mkdirSync(profDir, { recursive: true });
  const proc = spawn(
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    [
      '--headless=new',
      '--disable-gpu-sandbox',
      '--enable-webgl',
      '--ignore-gpu-blocklist',
      '--enable-precise-memory-info',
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
  for (let i = 0; i < 45; i += 1) {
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
  for (let i = 0; i < 80; i += 1) {
    const ok = await cdp.evalJs('Boolean(window.__PHASE3D_LAB__ && window.__PHASE3D_LAB__.ready)');
    if (ok) break;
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
  // 1% low FPS = average of slowest 1% frames (or slowest 1 frame if <100)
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
    .slice(0, 20)
    .map(([label, us]) => ({
      function: label,
      selfMs: Number((us / 1000).toFixed(2)),
      pct: Number(((us * 100) / Math.max(1, totalUs)).toFixed(2)),
    }));
}

async function profileViewportRun(cdp, { width, height, profile, framesTarget = 180 }) {
  await cdp.send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });
  await cdp.evalJs(`window.__PHASE3D_LAB__.setQualityProfile(${JSON.stringify(profile)})`);
  await sleep(200);
  await cdp.send('Profiler.enable');
  await cdp.send('Profiler.setSamplingInterval', { interval: 100 });
  await cdp.send('Profiler.start');

  const raw = await cdp.evalJs(`(async () => {
    const lab = window.__PHASE3D_LAB__;
    const dts = [];
    const jsStepMs = [];
    let t = 0;
    let last = performance.now();
    await new Promise((resolve) => {
      let c = 0;
      function tick(now) {
        const dt = now - last;
        last = now;
        t = (t + Math.min(dt, 50) / 1000) % 4.96;
        const t0 = performance.now();
        lab.setClipTime(t, { beatPulse: 0.4, clockS: t });
        const t1 = performance.now();
        if (c > 8) {
          dts.push(dt);
          jsStepMs.push(t1 - t0);
        }
        c += 1;
        if (c >= ${framesTarget + 9}) {
          resolve();
          return;
        }
        requestAnimationFrame(tick);
      }
      requestAnimationFrame(tick);
    });
    const perf = lab.getPerfSnapshot();
    const glCanvas = document.querySelector('.stage__scene canvas');
    const gl = glCanvas ? glCanvas.getContext('webgl2') || glCanvas.getContext('webgl') : null;
    const dbg = gl ? gl.getExtension('WEBGL_debug_renderer_info') : null;
    return {
      dts,
      jsStepMs,
      perf,
      canvasW: glCanvas?.width || 0,
      canvasH: glCanvas?.height || 0,
      hasDisjointTimerWebGL2: Boolean(gl && gl.getExtension('EXT_disjoint_timer_query_webgl2')),
      glRenderer: dbg && gl ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : 'unknown',
    };
  })()`);

  const profRes = await cdp.send('Profiler.stop');
  await cdp.send('Profiler.disable');
  const timing = summarizeDts(raw.dts);
  const jsMeanMs = raw.jsStepMs.reduce((a, b) => a + b, 0) / Math.max(1, raw.jsStepMs.length);
  const jsSorted = [...raw.jsStepMs].sort((a, b) => a - b);
  return {
    resolution: `${width}x${height}`,
    canvasPixels: [raw.canvasW, raw.canvasH],
    qualityProfile: profile,
    glRenderer: raw.glRenderer,
    hasDisjointTimerWebGL2: raw.hasDisjointTimerWebGL2,
    timing,
    jsFrameStepMeanMs: Number(jsMeanMs.toFixed(3)),
    jsFrameStepP95Ms: Number((jsSorted[Math.floor(jsSorted.length * 0.95)] || 0).toFixed(3)),
    drawCalls: raw.perf.drawCalls,
    triangles: raw.perf.triangles,
    jsHeapMB: raw.perf.jsHeapMB,
    topCpuHotspots: parseCpuProfileHotspots(profRes.profile),
  };
}

async function profileClipSwitchMemoryAndReact(cdp) {
  const beforeMem = await cdp.evalJs('performance.memory ? performance.memory.usedJSHeapSize : 0');
  const clips = ['01_nattadavu_araimandi', '02_kudithu_mettu', '03_thaiyathaihi_combined', '04_srija_jathi_sequence'];
  // Measure React UI playback state updates + clip switching memory delta
  const heapSamples = [];
  for (let round = 0; round < 10; round += 1) {
    for (const cid of clips) {
      await cdp.evalJs(`window.__PHASE3D_LAB__.selectClipById(${JSON.stringify(cid)})`);
    }
    const h = await cdp.evalJs('performance.memory ? Math.round(performance.memory.usedJSHeapSize / 1048576 * 100) / 100 : 0');
    heapSamples.push(h);
  }
  const afterMem = await cdp.evalJs('performance.memory ? performance.memory.usedJSHeapSize : 0');

  // Measure real HTML5 <audio> playback + React UI tick sync over 12s (including loop wrap at 4.96s & 9.93s)
  await cdp.evalJs('window.__PHASE3D_LAB__.selectClipById("04_srija_jathi_sequence")');
  await sleep(300);
  const syncSamples = await cdp.evalJs(`(async () => {
    const audio = document.querySelector('audio');
    const playBtn = document.querySelector('.transport__play');
    const rows = [];
    playBtn?.click();
    const startWall = performance.now();
    for (let i = 0; i < 60; i += 1) {
      await new Promise((r) => setTimeout(r, 200));
      const tLabel = document.querySelector('.stage__time')?.textContent || '';
      const waveAria = document.querySelector('[role="slider"]')?.getAttribute('aria-valuenow') || '0';
      rows.push({
        wallMs: Math.round(performance.now() - startWall),
        paused: audio ? audio.paused : null,
        readyState: audio ? audio.readyState : null,
        audioCurrentTime: audio ? Number(audio.currentTime.toFixed(4)) : null,
        audioDuration: audio && Number.isFinite(audio.duration) ? Number(audio.duration.toFixed(4)) : null,
        stageTimeLabel: tLabel,
        waveformTime: Number(waveAria),
      });
    }
    playBtn?.click();
    return rows;
  })()`);

  return {
    switches: 40,
    heapBeforeMB: Number((beforeMem / 1048576).toFixed(2)),
    heapAfterMB: Number((afterMem / 1048576).toFixed(2)),
    heapDeltaMB: Number(((afterMem - beforeMem) / 1048576).toFixed(2)),
    heapSamplesMB: heapSamples,
    syncSamples12s: syncSamples,
  };
}

async function main() {
  fs.mkdirSync(P3E_DIR, { recursive: true });
  fs.mkdirSync(TMP_DIR, { recursive: true });
  const srv = await startDistServer(4176);
  const url = 'http://127.0.0.1:4176/studio';
  let hi = null;
  let lo = null;
  try {
    hi = await launchChrome({
      cdpPort: 9246,
      profDir: path.join(TMP_DIR, 'prof_base_hi'),
      glFlags: ['--use-angle=d3d11'],
      url,
      cpuThrottle: 1,
    });
    const hiRuns = [];
    for (const [w, h] of [[1280, 720], [1440, 900], [1920, 1080]]) {
      for (const prof of ['high', 'low']) {
        hiRuns.push(await profileViewportRun(hi.cdp, { width: w, height: h, profile: prof, framesTarget: 180 }));
      }
    }
    await hi.cdp.send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
    const clipAndSync = await profileClipSwitchMemoryAndReact(hi.cdp);
    try { hi.proc.kill('SIGKILL'); } catch {}
    hi = null;

    // Simulated weak-hardware stress profile: SwiftShader + 4x CPU throttle (clearly labeled simulated)
    lo = await launchChrome({
      cdpPort: 9247,
      profDir: path.join(TMP_DIR, 'prof_base_lo'),
      glFlags: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
      url,
      cpuThrottle: 4,
    });
    const simRuns = [];
    for (const prof of ['high', 'low']) {
      simRuns.push(await profileViewportRun(lo.cdp, { width: 1280, height: 720, profile: prof, framesTarget: 60 }));
    }
    try { lo.proc.kill('SIGKILL'); } catch {}
    lo = null;

    const report = {
      schema_version: '1.0',
      note: 'Phase 3D unmodified baseline performance & audio-sync profile. SwiftShader runs are strictly labeled SIMULATED software WebGL.',
      realHardwareRtx4060: hiRuns,
      simulatedSwiftShader4xCpu: simRuns,
      clipSwitchMemory40: {
        switches: clipAndSync.switches,
        heapBeforeMB: clipAndSync.heapBeforeMB,
        heapAfterMB: clipAndSync.heapAfterMB,
        heapDeltaMB: clipAndSync.heapDeltaMB,
        heapSamplesMB: clipAndSync.heapSamplesMB,
      },
      baselineAudioSync12s: clipAndSync.syncSamples12s,
    };
    fs.writeFileSync(OUT_PROFILE, JSON.stringify(report, null, 2), 'utf-8');
    console.log('BASELINE_PROFILE_OK:', JSON.stringify({
      rtx: hiRuns.map((r) => ({ res: r.resolution, prof: r.qualityProfile, fps: r.timing.avgFps, low1pct: r.timing.onePercentLowFps, meanMs: r.timing.meanMs, jsMs: r.jsFrameStepMeanMs, top3: r.topCpuHotspots.slice(0, 3) })),
      sim: simRuns.map((r) => ({ res: r.resolution, prof: r.qualityProfile, fps: r.timing.avgFps, low1pct: r.timing.onePercentLowFps, meanMs: r.timing.meanMs, jsMs: r.jsFrameStepMeanMs, top5: r.topCpuHotspots.slice(0, 5) })),
      heapDeltaMB: clipAndSync.heapDeltaMB,
      syncTail: clipAndSync.syncSamples12s.slice(-6),
    }, null, 2));
  } finally {
    if (hi?.proc) try { hi.proc.kill('SIGKILL'); } catch {}
    if (lo?.proc) try { lo.proc.kill('SIGKILL'); } catch {}
    await new Promise((r) => srv.close(r));
  }
}

main().catch((err) => { console.error(err); process.exit(1); });

