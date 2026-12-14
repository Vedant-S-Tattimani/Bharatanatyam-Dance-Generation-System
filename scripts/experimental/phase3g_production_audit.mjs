/**
 * Phase 3G production-integration audit.
 *
 * Serves the real `frontend/dist` build, launches headless Chrome with hardware
 * ANGLE/D3D11 WebGL, then drives the production Studio UI through CDP:
 *   - 75-bone structure inspection via window.__NATYA_PHASE3G__
 *   - four baked clips: audio/clip sync, foot/hand probes, performance
 *   - validation-pose captures (hands, araimandi, landing)
 *   - front / three-quarter / side / mobile screenshots
 *   - missing-GLB 67-bone fallback and WebGL context loss/restore
 *
 * Writes screenshots + phase3g_browser_audit.json under
 * data/blender/experimental/phase3g/.
 *
 * Run: node scripts/experimental/phase3g_production_audit.mjs
 */

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../..');
const DIST_DIR = path.join(ROOT, 'frontend', 'dist');
const OUT_DIR = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3g');
const SHOT_DIR = path.join(OUT_DIR, 'screenshots');
const TMP_DIR = path.join(ROOT, 'data', 'tmp', 'experimental', 'phase3g');
const OUT_JSON = path.join(OUT_DIR, 'phase3g_browser_audit.json');
const PORT = 8041;
const CDP_PORT = 9261;
const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';

const CLIPS = [
  { id: '01_nattadavu_araimandi', title: 'Nattadavu Araimandi' },
  { id: '02_kudithu_mettu', title: 'Kudithu Mettu' },
  { id: '03_thaiyathaihi_combined', title: 'Thaiyathaihi Combined' },
  { id: '04_srija_jathi_sequence', title: 'Srija Jathi Sequence' },
];

const POSES = [
  { label: 'Pataka Mudra (U09)', match: 'Pataka', file: '09_pose_pataka.png' },
  { label: 'Anjali Clasp PSD (U11)', match: 'Anjali', file: '10_pose_anjali.png' },
  { label: 'Araimandi (L02)', match: 'Araimandi (L02)', file: '11_pose_araimandi.png' },
  { label: 'Deep Araimandi (L03)', match: 'Deep Araimandi', file: '12_pose_deep_araimandi.png' },
  { label: 'Jump Landing (L10)', match: 'Jump Landing', file: '13_pose_jump_landing.png' },
];

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.glb': 'model/gltf-binary',
  '.m4a': 'audio/mp4',
  '.mp3': 'audio/mpeg',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.woff2': 'font/woff2',
};

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const round = (value, digits = 3) => (Number.isFinite(value) ? Number(value.toFixed(digits)) : null);

function startServer(port) {
  const indexHtml = fs.readFileSync(path.join(DIST_DIR, 'index.html'));
  const server = http.createServer((req, res) => {
    const clean = decodeURIComponent((req.url || '/').split('?')[0]);
    if (clean.startsWith('/api/')) {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end('{"status":"offline-standalone","available":false}');
      return;
    }
    const candidate = path.resolve(DIST_DIR, clean === '/' ? 'index.html' : clean.replace(/^\/+/, ''));
    if (candidate.startsWith(DIST_DIR + path.sep) && fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
      const stat = fs.statSync(candidate);
      const mime = MIME[path.extname(candidate).toLowerCase()] || 'application/octet-stream';
      const range = req.headers.range;
      if (range && range.startsWith('bytes=')) {
        const [startRaw, endRaw] = range.slice(6).split('-');
        const start = startRaw ? Number.parseInt(startRaw, 10) : 0;
        const end = endRaw ? Math.min(stat.size - 1, Number.parseInt(endRaw, 10)) : stat.size - 1;
        res.writeHead(206, {
          'Content-Type': mime,
          'Content-Length': String(end - start + 1),
          'Content-Range': `bytes ${start}-${end}/${stat.size}`,
          'Accept-Ranges': 'bytes',
        });
        fs.createReadStream(candidate, { start, end }).pipe(res);
        return;
      }
      res.writeHead(200, {
        'Content-Type': mime,
        'Content-Length': String(stat.size),
        'Accept-Ranges': 'bytes',
      });
      fs.createReadStream(candidate).pipe(res);
      return;
    }
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Content-Length': String(indexHtml.length) });
    res.end(indexHtml);
  });
  return new Promise((resolve, reject) => {
    server.on('error', reject);
    server.listen(port, '127.0.0.1', () => resolve(server));
  });
}

async function connectCdp(wsUrl) {
  const ws = new globalThis.WebSocket(wsUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener('open', resolve, { once: true });
    ws.addEventListener('error', reject, { once: true });
  });
  let seq = 0;
  const pending = new Map();
  const listeners = new Map();
  ws.addEventListener('message', (event) => {
    const message = JSON.parse(String(event.data));
    if (message.id && pending.has(message.id)) {
      const handler = pending.get(message.id);
      pending.delete(message.id);
      if (message.error) handler.reject(message.error);
      else handler.resolve(message.result);
      return;
    }
    const list = listeners.get(message.method);
    if (list) for (const fn of list) fn(message.params);
  });
  const send = (method, params = {}) =>
    new Promise((resolve, reject) => {
      const id = ++seq;
      pending.set(id, { resolve, reject });
      ws.send(JSON.stringify({ id, method, params }));
    });
  const on = (method, fn) => {
    if (!listeners.has(method)) listeners.set(method, []);
    listeners.get(method).push(fn);
  };
  const evalJs = async (expression) => {
    const result = await send('Runtime.evaluate', {
      expression,
      returnByValue: true,
      awaitPromise: true,
      userGesture: true,
    });
    if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
    return result.result?.value;
  };
  await send('Runtime.enable');
  await send('Page.enable');
  await send('Log.enable');
  await send('Network.setCacheDisabled', { cacheDisabled: true });
  return { send, on, evalJs, close: () => ws.close() };
}

async function waitFor(cdp, expression, timeoutMs = 30000, label = expression) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      if (await cdp.evalJs(expression)) return true;
    } catch {
      // Page may be mid-navigation.
    }
    await sleep(150);
  }
  throw new Error(`Timed out waiting for ${label}`);
}

async function stageClip(cdp) {
  return cdp.evalJs(`(() => {
    const el = document.querySelector('.stage__viewport');
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return { x: Math.max(0, r.x), y: Math.max(0, r.y), width: r.width, height: r.height };
  })()`);
}

async function capture(cdp, name, { stageOnly = false } = {}) {
  const params = { format: 'png', fromSurface: true, captureBeyondViewport: false };
  if (stageOnly) {
    const clip = await stageClip(cdp);
    if (clip) params.clip = { ...clip, scale: 1 };
  }
  const { data } = await cdp.send('Page.captureScreenshot', params);
  fs.writeFileSync(path.join(SHOT_DIR, name), Buffer.from(data, 'base64'));
  return name;
}

async function playState(cdp) {
  return cdp.evalJs(`(() => {
    const audio = document.querySelector('audio');
    const api = window.__NATYA_PHASE3G__;
    return {
      paused: audio?.paused ?? true,
      audioTimeS: audio?.currentTime ?? null,
      audioDurationS: Number.isFinite(audio?.duration) ? audio.duration : null,
      snap: api?.snapshot?.() ?? null,
      probe: api?.probeRig?.() ?? null,
    };
  })()`);
}

async function samplePlayback(cdp, durationMs, intervalMs = 100) {
  const rows = [];
  const start = Date.now();
  while (Date.now() - start < durationMs) {
    const row = await playState(cdp);
    if (row.snap) rows.push({ wallMs: Date.now() - start, ...row });
    await sleep(intervalMs);
  }
  return rows;
}

async function seekFraction(cdp, fraction) {
  await cdp.evalJs(`(() => {
    const slider = document.querySelector('[role="slider"]');
    if (!slider) return false;
    const r = slider.getBoundingClientRect();
    const x = r.left + r.width * ${fraction};
    const y = r.top + r.height / 2;
    slider.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, clientX: x, clientY: y, pointerId: 1 }));
    slider.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, clientX: x, clientY: y, pointerId: 1 }));
    return true;
  })()`);
  await sleep(250);
}

async function orbitDegrees(cdp, deltaDeg) {
  const ok = await cdp.evalJs(`window.__NATYA_PHASE3G_AUDIT__?.rotateOrbitByDegrees(${deltaDeg}) ?? false`);
  await sleep(700);
  return ok;
}

async function selectPose(cdp, match) {
  const result = await cdp.evalJs(`(() => {
    const select = document.querySelector('.studio-pose-select');
    if (!select) return { ok: false, reason: 'no select' };
    const option = [...select.options].find((o) => o.textContent.includes(${JSON.stringify(match)}));
    if (!option) return { ok: false, reason: 'no option', options: [...select.options].map((o) => o.textContent) };
    select.value = option.value;
    select.dispatchEvent(new Event('change', { bubbles: true }));
    return { ok: true, value: option.value, label: option.textContent };
  })()`);
  await sleep(500);
  if (result.ok) {
    try {
      await waitFor(
        cdp,
        `window.__NATYA_PHASE3G__.snapshot()?.validationModeActive === true`,
        8000,
        `pose ${match}`,
      );
    } catch (cause) {
      result.validationModeError = String(cause);
    }
  }
  return result;
}

async function selectClipPill(cdp, index) {
  const result = await cdp.evalJs(`(() => {
    const pills = [...document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')];
    if (!pills[${index}]) return { ok: false, count: pills.length };
    pills[${index}].click();
    return { ok: true, label: pills[${index}].textContent };
  })()`);
  return result;
}

async function main() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  fs.mkdirSync(SHOT_DIR, { recursive: true });
  const profileDir = path.join(TMP_DIR, 'profile');
  fs.rmSync(profileDir, { recursive: true, force: true });
  fs.mkdirSync(profileDir, { recursive: true });

  const server = await startServer(PORT);
  const chrome = spawn(CHROME, [
    '--headless=new',
    '--disable-gpu-sandbox',
    '--enable-webgl',
    '--ignore-gpu-blocklist',
    '--use-angle=d3d11',
    '--autoplay-policy=no-user-gesture-required',
    `--remote-debugging-port=${CDP_PORT}`,
    `--user-data-dir=${profileDir}`,
    '--window-size=1440,900',
    '--no-first-run',
    '--no-default-browser-check',
    `http://127.0.0.1:${PORT}/studio`,
  ], { stdio: 'ignore' });

  const consoleErrors = [];
  const consoleWarnings = [];
  const exceptions = [];
  let cdp = null;
  const result = {
    generatedAt: new Date().toISOString(),
    build: {
      characterFlag: true,
      diagnosticsFlag: true,
      dist: 'frontend/dist',
    },
    gpu: null,
    structure: null,
    load: null,
    orbit: null,
    clips: [],
    poses: [],
    responsive: {},
    fallback: {},
    contextLoss: {},
    performance: {},
    console: { errors: consoleErrors, warnings: consoleWarnings, exceptions },
    pass: {},
  };

  try {
    let wsUrl = null;
    for (let attempt = 0; attempt < 80; attempt += 1) {
      try {
        const tabs = await (await fetch(`http://127.0.0.1:${CDP_PORT}/json/list`)).json();
        const page = tabs.find((tab) => tab.type === 'page' && tab.webSocketDebuggerUrl);
        if (page) {
          wsUrl = page.webSocketDebuggerUrl;
          break;
        }
      } catch {
        // Chrome not up yet.
      }
      await sleep(200);
    }
    if (!wsUrl) throw new Error('Chrome CDP endpoint did not appear');

    cdp = await connectCdp(wsUrl);
    cdp.on('Runtime.consoleAPICalled', (event) => {
      const text = (event.args || []).map((arg) => arg.value ?? arg.description ?? '').join(' ');
      if (event.type === 'error') consoleErrors.push({ text, at: new Date().toISOString() });
      else if (event.type === 'warning') consoleWarnings.push({ text, at: new Date().toISOString() });
    });
    cdp.on('Runtime.exceptionThrown', (event) => {
      exceptions.push({
        text: event.exceptionDetails?.exception?.description ?? event.exceptionDetails?.text ?? 'unknown',
        at: new Date().toISOString(),
      });
    });

    await waitFor(
      cdp,
      `Boolean(window.__NATYA_PHASE3G__?.ready && document.querySelector('.transport__play') && document.querySelector('.studio-pose-select'))`,
      60000,
      '75-bone engine + UI',
    );
    await waitFor(
      cdp,
      `(() => { const s = window.__NATYA_PHASE3G__.snapshot(); return Boolean(s?.activeClipId && document.querySelector('audio')?.readyState >= 1); })()`,
      30000,
      'first clip bundle',
    );
    await sleep(1200);

    result.gpu = await cdp.evalJs(`(() => {
      const canvas = document.querySelector('.stage__scene canvas');
      const gl = canvas?.getContext('webgl2') || canvas?.getContext('webgl');
      if (!gl) return null;
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      return {
        vendor: ext ? gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR),
        renderer: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
        version: gl.getParameter(gl.VERSION),
      };
    })()`);
    result.structure = await cdp.evalJs('window.__NATYA_PHASE3G__.inspectStructure()');
    try {
      result.systemInfo = await cdp.send('SystemInfo.getInfo');
    } catch (cause) {
      result.systemInfo = { error: String(cause) };
    }
    result.load = await cdp.evalJs(`(() => {
      const s = window.__NATYA_PHASE3G__.snapshot();
      return { activeRigMode: s.activeRigMode, fallbackReason: s.fallbackReason, root: s.root, perf: s.perf };
    })()`);

    // Desktop front capture with clip 01 playing at a deterministic time.
    await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
    await sleep(1400);
    await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
    await seekFraction(cdp, 0.28);
    await capture(cdp, '01_desktop_front_clip01.png', { stageOnly: false });
    const orbitThreeQuarter = await orbitDegrees(cdp, 35);
    await capture(cdp, '02_desktop_threequarter_clip01.png', { stageOnly: false });
    const orbitSide = await orbitDegrees(cdp, 55);
    await capture(cdp, '03_desktop_side_clip01.png', { stageOnly: false });
    result.orbit = { orbitThreeQuarter, orbitSide };
    await cdp.evalJs('window.__NATYA_PHASE3G__.resetOrbit()');
    await sleep(400);

    // Four clips: click, play 5 s, sample sync/foot/hand, capture front frame.
    for (let index = 0; index < CLIPS.length; index += 1) {
      const clip = CLIPS[index];
      const pill = await selectClipPill(cdp, index);
      if (!pill.ok) throw new Error(`Clip pill ${index} not found`);
      await waitFor(
        cdp,
        `window.__NATYA_PHASE3G__.snapshot()?.activeClipId === ${JSON.stringify(clip.id)}`,
        15000,
        `clip ${clip.id}`,
      );
      await waitFor(cdp, `document.querySelector('audio')?.readyState >= 1`, 15000, 'audio metadata');
      await sleep(300);
      const before = await playState(cdp);
      await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
      const rows = await samplePlayback(cdp, 5100, 100);
      await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
      await sleep(200);
      await seekFraction(cdp, 0.3);
      const shot = await capture(cdp, `0${4 + index}_clip_${String(index + 1).padStart(2, '0')}_front.png`, { stageOnly: true });

      const synced = rows
        .filter((row) => row.snap?.clipTimeS !== null && row.audioTimeS !== null && row.audioTimeS < 4.9)
        .map((row) => Math.abs((row.snap.clipTimeS ?? 0) - row.audioTimeS) * 1000);
      const footYs = rows.map((row) => row.probe?.minFootY).filter((value) => Number.isFinite(value));
      const handYs = rows
        .map((row) => row.probe?.bones?.['DEF-hand.L']?.[1])
        .filter((value) => Number.isFinite(value));
      const handXs = rows
        .map((row) => row.probe?.bones?.['DEF-hand.L']?.[0])
        .filter((value) => Number.isFinite(value));
      const morphKeys = Object.keys(rows[0]?.probe?.morphs ?? {});
      const activeMorphs = rows.map((row) =>
        morphKeys.reduce((sum, key) => sum + Math.abs(Number(row.probe?.morphs?.[key]) || 0), 0),
      );

      result.clips.push({
        clipId: clip.id,
        title: clip.title,
        screenshot: shot,
        audioDurationS: before.audioDurationS,
        clipDurationS: before.snap?.clipDurationS ?? null,
        samples: rows.length,
        sync: {
          samples: synced.length,
          meanAbsOffsetMs: synced.length ? round(synced.reduce((a, b) => a + b, 0) / synced.length, 2) : null,
          maxAbsOffsetMs: synced.length ? round(Math.max(...synced), 2) : null,
        },
        foot: footYs.length
          ? { minY: round(Math.min(...footYs), 4), maxY: round(Math.max(...footYs), 4) }
          : null,
        hand: handYs.length
          ? {
              yRange: round(Math.max(...handYs) - Math.min(...handYs), 4),
              xRange: round(Math.max(...handXs) - Math.min(...handXs), 4),
            }
          : null,
        morphActivity: activeMorphs.length ? round(Math.max(...activeMorphs), 5) : null,
        nanTransformCountMax: Math.max(...rows.map((row) => row.snap?.perf?.nanTransformCount ?? 0)),
      });
    }

    // Performance: clip 01 playing, 30 samples over 6 s.
    await selectClipPill(cdp, 0);
    await sleep(500);
    await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
    const perfRows = [];
    for (let i = 0; i < 30; i += 1) {
      const snap = await cdp.evalJs('window.__NATYA_PHASE3G__.getPerfSnapshot()');
      if (snap) perfRows.push(snap);
      await sleep(200);
    }
    await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
    const fpsValues = perfRows.map((row) => row.fpsEstimate).filter(Number.isFinite);
    const frameMs = perfRows.map((row) => row.lastFrameMs).filter(Number.isFinite);
    const heapValues = perfRows.map((row) => row.jsHeapMB).filter((value) => Number.isFinite(value));
    result.performance = {
      samples: perfRows.length,
      fpsMedian: fpsValues.length ? round([...fpsValues].sort((a, b) => a - b)[Math.floor(fpsValues.length / 2)], 1) : null,
      fpsMin: fpsValues.length ? round(Math.min(...fpsValues), 1) : null,
      fpsMax: fpsValues.length ? round(Math.max(...fpsValues), 1) : null,
      frameMsMedian: frameMs.length ? round([...frameMs].sort((a, b) => a - b)[Math.floor(frameMs.length / 2)], 3) : null,
      frameMsMax: frameMs.length ? round(Math.max(...frameMs), 3) : null,
      drawCalls: perfRows[perfRows.length - 1]?.drawCalls ?? null,
      triangles: perfRows[perfRows.length - 1]?.triangles ?? null,
      jsHeapMBMedian: heapValues.length ? round([...heapValues].sort((a, b) => a - b)[Math.floor(heapValues.length / 2)], 2) : null,
      nanTransformCountMax: Math.max(...perfRows.map((row) => row.nanTransformCount ?? 0)),
    };

    // Validation poses.
    for (const pose of POSES) {
      const selected = await selectPose(cdp, pose.match);
      const state = await playState(cdp);
      const file = await capture(cdp, pose.file, { stageOnly: true });
      result.poses.push({
        label: pose.label,
        selected,
        validationModeActive: state.snap?.validationModeActive ?? null,
        morphs: state.probe?.morphs ?? null,
        minFootY: state.probe?.minFootY ?? null,
        screenshot: file,
      });
    }

    // Leave pose mode and return to clip playback.
    await selectClipPill(cdp, 0);
    await sleep(800);

    // Desktop responsiveness.
    result.responsive.desktop = await cdp.evalJs(`(() => ({
      innerWidth: window.innerWidth,
      innerHeight: window.innerHeight,
      scrollWidth: document.documentElement.scrollWidth,
      overflowX: document.documentElement.scrollWidth > window.innerWidth + 1,
      stage: document.querySelector('.stage__viewport')?.getBoundingClientRect().toJSON() ?? null,
      sequenceBar: document.querySelector('.studio-bar__sequence-bar')?.getBoundingClientRect().toJSON() ?? null,
    }))()`);

    // Mobile viewport.
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 390,
      height: 844,
      deviceScaleFactor: 2,
      mobile: true,
    });
    await cdp.send('Page.reload', { ignoreCache: true });
    await waitFor(
      cdp,
      `Boolean(window.__NATYA_PHASE3G__?.ready && document.querySelector('.studio-pose-select'))`,
      60000,
      'mobile engine',
    );
    await sleep(1500);
    result.responsive.mobile = await cdp.evalJs(`(() => ({
      innerWidth: window.innerWidth,
      innerHeight: window.innerHeight,
      scrollWidth: document.documentElement.scrollWidth,
      overflowX: document.documentElement.scrollWidth > window.innerWidth + 1,
      stage: document.querySelector('.stage__viewport')?.getBoundingClientRect().toJSON() ?? null,
      sequenceBar: document.querySelector('.studio-bar__sequence-bar')?.getBoundingClientRect().toJSON() ?? null,
      pillCount: document.querySelectorAll('.studio-seq-pill').length,
    }))()`);
    await capture(cdp, '14_mobile_portrait.png');    await cdp.send('Emulation.clearDeviceMetricsOverride');
    await sleep(500);

    // Missing GLB -> 67-bone fallback.
    const interceptedModelRequests = [];
    cdp.on('Fetch.requestPaused', async (event) => {
      interceptedModelRequests.push(event.request.url);
      try {
        await cdp.send('Fetch.failRequest', { requestId: event.requestId, errorReason: 'Failed' });
      } catch {
        // Already handled.
      }
    });
    await cdp.send('Fetch.enable', { patterns: [{ urlPattern: '*nritya_dancer_v2.glb*' }] });
    await cdp.send('Page.reload', { ignoreCache: true });
    const fallbackDeadline = Date.now() + 90000;
    let fallbackMode = null;
    while (Date.now() < fallbackDeadline) {
      try {
        fallbackMode = await cdp.evalJs(`(() => ({
          hasApi: Boolean(window.__NATYA_PHASE3G__),
          ready: window.__NATYA_PHASE3G__?.ready ?? null,
          mode: window.__NATYA_PHASE3G__?.getActiveRigMode?.() ?? null,
          reason: window.__NATYA_PHASE3G__?.getFallbackReason?.() ?? null,
          loadingText: document.querySelector('.stage__loading')?.textContent ?? null,
          noticeText: document.querySelector('.stage__notice')?.textContent ?? null,
          noticeTitle: document.querySelector('.stage__notice')?.getAttribute('title') ?? null,
        }))()`);
      } catch (cause) {
        fallbackMode = { probeError: String(cause) };
      }
      if (fallbackMode?.mode === 'production-fallback-67' && fallbackMode?.ready) break;
      await sleep(1000);
    }
    if (!(fallbackMode?.mode === 'production-fallback-67' && fallbackMode?.ready)) {
      result.fallback.timeoutState = fallbackMode;
      throw new Error(`67-bone fallback did not become ready: ${JSON.stringify(fallbackMode)}`);
    }
    await sleep(1200);
    result.fallback = await cdp.evalJs(`(() => {
      const s = window.__NATYA_PHASE3G__.snapshot();
      return {
        activeRigMode: s.activeRigMode,
        fallbackReason: s.fallbackReason,
        nanTransformCount: s.perf.nanTransformCount,
        structureIsNull: s.structure === null,
      };
    })()`);
    result.fallback.interceptedModelRequests = interceptedModelRequests;
    await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
    await sleep(1500);
    await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
    await sleep(300);
    result.fallback.screenshot = await capture(cdp, '15_fallback_67_clip.png', { stageOnly: true });
    result.fallback.probe = await cdp.evalJs('window.__NATYA_PHASE3G__.probeRig()');
    await cdp.send('Fetch.disable');

    // Recover 75-bone and test context loss/restore.
    await cdp.send('Page.reload', { ignoreCache: true });
    await waitFor(
      cdp,
      `Boolean(window.__NATYA_PHASE3G__?.ready && window.__NATYA_PHASE3G__.getActiveRigMode() === 'phase3c2-75')`,
      60000,
      '75-bone recovery',
    );
    await sleep(1000);
    const lost = await cdp.evalJs(`(() => {
      const canvas = document.querySelector('.stage__scene canvas');
      const gl = canvas?.getContext('webgl2') || canvas?.getContext('webgl');
      const ext = gl?.getExtension('WEBGL_lose_context');
      if (!ext) return { ok: false, reason: 'extension unavailable' };
      window.__PHASE3G_LOSE__ = ext;
      ext.loseContext();
      return { ok: true };
    })()`);
    await sleep(800);
    const lostState = await cdp.evalJs(`(() => ({
      isContextLost: window.__NATYA_PHASE3G__.isContextLost(),
      ready: window.__NATYA_PHASE3G__.ready,
      mode: window.__NATYA_PHASE3G__.getActiveRigMode(),
    }))()`);
    const restored = await cdp.evalJs(`(() => {
      try { window.__PHASE3G_LOSE__?.restoreContext(); return { ok: true }; }
      catch (cause) { return { ok: false, reason: String(cause) }; }
    })()`);
    await sleep(1500);
    const restoredState = await cdp.evalJs(`(() => {
      const s = window.__NATYA_PHASE3G__.snapshot();
      return {
        isContextLost: window.__NATYA_PHASE3G__.isContextLost(),
        ready: window.__NATYA_PHASE3G__.ready,
        mode: s.activeRigMode,
        nanTransformCount: s.perf.nanTransformCount,
      };
    })()`);
    result.contextLoss = { lost, lostState, restored, restoredState };
    await capture(cdp, '16_webgl_restored.png', { stageOnly: true });

    const structure = result.structure ?? {};
    result.pass = {
      seventyFiveBones: structure.skinJointCount === 75,
      singleDefSpineRoot: Array.isArray(structure.roots) && structure.roots.length === 1 && structure.roots[0] === 'DEF-spine',
      noIbmNan: structure.ibmNaNCount === 0,
      weightsValid: structure.invalidWeightSums === 0 && structure.skinWeightSumMin === 1 && structure.skinWeightSumMax === 1,
      maxFourInfluences: structure.maxInfluences === 4,
      fourPsdMorphs: structure.morphTargetsCount === 4 && structure.morphTargetDictionary && Object.keys(structure.morphTargetDictionary).length === 4,
      noHelperBones: structure.helperBoneCount === 0,
      clipsLoaded: result.clips.length === 4,
      syncWithin20ms: result.clips.every((clip) => clip.sync.maxAbsOffsetMs !== null && clip.sync.maxAbsOffsetMs <= 20),
      noNanDuringClips: result.clips.every((clip) => clip.nanTransformCountMax === 0),
      posesCaptured: result.poses.length === POSES.length,
      desktopNoOverflow: result.responsive.desktop?.overflowX === false,
      mobileNoOverflow: result.responsive.mobile?.overflowX === false,
      fallback67Recovered: result.fallback?.activeRigMode === 'production-fallback-67' && Boolean(result.fallback?.fallbackReason),
      contextRestored: result.contextLoss?.restoredState?.isContextLost === false,
      noPageExceptions: exceptions.length === 0,
    };

    fs.writeFileSync(OUT_JSON, `${JSON.stringify(result, null, 2)}\n`);
    console.log(JSON.stringify({ pass: result.pass, performance: result.performance, clips: result.clips }, null, 2));
  } catch (error) {
    result.error = String(error?.stack ?? error);
    fs.writeFileSync(OUT_JSON, `${JSON.stringify(result, null, 2)}\n`);
    throw error;
  } finally {
    try {
      cdp?.close();
    } catch {
      // Ignore close failures.
    }
    chrome.kill();
    server.close();
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
