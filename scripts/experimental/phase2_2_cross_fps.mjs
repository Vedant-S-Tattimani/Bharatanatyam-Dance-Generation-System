/**
 * Phase 2.2 cross-FPS browser measurement.
 *
 * Loads the real production 67-bone renderer chunk from the shipped default
 * build, then replays one recorded clip through `update(frame)` at simulated
 * 30, 60 and 120 Hz animation steps. Snapshots are compared only at common
 * 30 Hz animation timestamps, so a 30 Hz pass is not penalised for simply not
 * rendering between its own frames.
 *
 * What this measures:
 *   - ankle world-position difference between refresh rates at the same
 *     animation time (contact pin + IK output),
 *   - smoothed landmark pose difference (the POSE_SMOOTH filter state),
 *   - foot contact lock-state disagreements,
 *   - per-clip foot minimum Y and NaN checks.
 *
 * Run (after `VITE_NRITYA_CHARACTER_V2=false npm run build`):
 *   node scripts/experimental/phase2_2_cross_fps.mjs
 */

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../..');
const DIST_DIR = path.join(ROOT, 'frontend', 'dist');
const OUT_DIR = path.join(ROOT, 'data', 'blender', 'experimental', 'phase2_2');
const OUT_JSON = path.join(OUT_DIR, 'phase2_2_cross_fps.json');
const TMP_DIR = path.join(ROOT, 'data', 'tmp', 'experimental', 'phase2_2', 'chrome-profile');
const PORT = 8046;
const CDP_PORT = 9266;
const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const RATES = [30, 60, 120];
const CLIPS = [
  '01_nattadavu_araimandi',
  '02_kudithu_mettu',
  '03_thaiyathaihi_combined',
  '04_srija_jathi_sequence',
];
const SAMPLE_END_S = 4.9;
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.glb': 'model/gltf-binary',
  '.m4a': 'audio/mp4',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.woff2': 'font/woff2',
};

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
      res.writeHead(200, {
        'Content-Type': MIME[path.extname(candidate).toLowerCase()] || 'application/octet-stream',
        'Content-Length': String(stat.size),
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
      timeout: 180000,
    });
    if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
    return result.result?.value;
  };
  await send('Runtime.enable');
  await send('Page.enable');
  await send('Network.setCacheDisabled', { cacheDisabled: true });
  return { send, on, evalJs, close: () => ws.close() };
}

function findChunk(prefix) {
  const assets = path.join(DIST_DIR, 'assets');
  const file = fs.readdirSync(assets).find((name) => name.startsWith(prefix) && name.endsWith('.js'));
  if (!file) throw new Error(`Missing ${prefix}*.js in ${assets}`);
  return `/assets/${file}`;
}

/**
 * In-page replay. Kept as a template string so the harness drives the exact
 * shipped chunk with no source edits.
 */
function replayExpression({ chunkUrl, clipUrl, rates, sampleEndS }) {
  return `(async () => {
    const api = (await import(${JSON.stringify(chunkUrl)})).default;
    const clip = await (await fetch(${JSON.stringify(clipUrl)})).json();
    const frames = clip.fallback_frames;
    if (!Array.isArray(frames) || frames.length < 2) throw new Error('clip has no fallback_frames');

    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    const lerpList = (a, b, k) => {
      if (!Array.isArray(a) || !Array.isArray(b)) return null;
      const n = Math.min(a.length, b.length);
      const out = new Array(n);
      for (let i = 0; i < n; i += 1) {
        const pa = a[i]; const pb = b[i];
        out[i] = Array.isArray(pa) && Array.isArray(pb)
          ? pa.map((v, j) => v + ((pb[j] ?? v) - v) * k)
          : pa;
      }
      return out;
    };
    const lerpNums = (a, b, k) => {
      if (!Array.isArray(a) || !Array.isArray(b)) return null;
      return a.map((v, i) => v + ((b[i] ?? v) - v) * k);
    };

    // Mirror of the production findFrameAtTime() in src/studio/job.ts.
    function frameAt(time) {
      const first = frames[0];
      if (time <= first.t) return { ...first, t: Math.max(0, time) };
      const last = frames[frames.length - 1];
      if (time >= last.t) return { ...last, t: time };
      let lo = 0; let hi = frames.length - 1;
      while (lo < hi) {
        const mid = Math.ceil((lo + hi) / 2);
        if (frames[mid].t <= time) lo = mid; else hi = mid - 1;
      }
      const a = frames[lo];
      const b = frames[Math.min(frames.length - 1, lo + 1)];
      const span = b.t - a.t;
      const alpha = span > 1e-6 ? clamp((time - a.t) / span, 0, 1) : 0;
      if (alpha < 0.02) return { ...a, t: time };
      return {
        ...a,
        t: time,
        pose_world: lerpList(a.pose_world, b.pose_world, alpha) ?? a.pose_world,
        left_hand_rel: lerpList(a.left_hand_rel, b.left_hand_rel, alpha),
        right_hand_rel: lerpList(a.right_hand_rel, b.right_hand_rel, alpha),
        face_expr: lerpNums(a.face_expr, b.face_expr, alpha),
        face_arkit: lerpNums(a.face_arkit, b.face_arkit, alpha),
        travel_x: a.travel_x + (b.travel_x - a.travel_x) * alpha,
        jump_y: a.jump_y + (b.jump_y - a.jump_y) * alpha,
        foot_l_y: a.foot_l_y + (b.foot_l_y - a.foot_l_y) * alpha,
        foot_r_y: a.foot_r_y + (b.foot_r_y - a.foot_r_y) * alpha,
        f: Math.round(a.f + (b.f - a.f) * alpha),
      };
    }

    const mountId = 'phase22-cross-fps-mount';
    const ensureMount = () => {
      let el = document.getElementById(mountId);
      if (!el) {
        el = document.createElement('div');
        el.id = mountId;
        el.style.cssText = 'position:fixed;left:0;top:0;width:900px;height:600px;z-index:2147483647;background:#160c0f;';
        document.body.appendChild(el);
      }
      return el;
    };

    const distance = (a, b) => (Array.isArray(a) && Array.isArray(b)
      ? Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])
      : null);

    async function runRate(fps) {
      const mount = ensureMount();
      await api.load({ mount });
      api.resize(900, 600);
      api.setFraming('full');

      const dt = 1 / fps;
      const steps = Math.floor(${sampleEndS} * fps);
      const samples = [];
      let nanCount = 0;
      let maxAbsRoot = 0;

      // First update satisfies the seek/snap path and establishes lastFrameTime.
      api.update(frameAt(0), {
        beatPulse: 0, onsetPulse: 0, isSam: false, beatEnergy: 0.35,
        affectLabel: 'flowing', handDepthScale: 1, clockS: 0, idlePhase: 0,
      });

      for (let step = 1; step <= steps; step += 1) {
        const time = step / fps;
        api.update(frameAt(time), {
          beatPulse: 0, onsetPulse: 0, isSam: false, beatEnergy: 0.35,
          affectLabel: 'flowing', handDepthScale: 1, clockS: time, idlePhase: time,
        });

        const grid = step * 30;
        if (grid % fps !== 0) continue;
        const snap = api.snapshot();
        if (!snap) throw new Error('snapshot() returned null at ' + time);
        const nums = [
          ...(snap.leftAnkle ?? []), ...(snap.rightAnkle ?? []),
          ...(snap.contacts?.L ? [snap.contacts.L.x, snap.contacts.L.z] : []),
          ...(snap.contacts?.R ? [snap.contacts.R.x, snap.contacts.R.z] : []),
        ];
        if (nums.some((v) => !Number.isFinite(v))) nanCount += 1;
        maxAbsRoot = Math.max(maxAbsRoot, Math.abs(snap.root?.[0] ?? 0));
        samples.push({
          t: Math.round(time * 1e6) / 1e6,
          L: snap.leftAnkle,
          R: snap.rightAnkle,
          pose: snap.pose,
          contacts: snap.contacts,
          root: snap.root,
          ik: snap.ik,
        });
      }

      const result = { fps, steps, sampleCount: samples.length, nanCount, maxAbsRoot, samples };
      api.dispose();
      return result;
    }

    const ratesOut = {};
    for (const fps of ${JSON.stringify(rates)}) ratesOut[fps] = await runRate(fps);

    const gpu = (() => {
      const c = document.createElement('canvas');
      const gl = c.getContext('webgl2') || c.getContext('webgl');
      if (!gl) return null;
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      return {
        vendor: ext ? gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR),
        renderer: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
        version: gl.getParameter(gl.VERSION),
      };
    })();

    return { clipId: clip.clip_id, fpsSource: clip.fps, durationS: clip.duration_s, gpu, rates: ratesOut };
  })()`;
}

function summarize(base, other) {
  const series = [];
  let lockMismatchL = 0;
  let lockMismatchR = 0;
  let bothLockedL = 0;
  let bothLockedR = 0;
  let pinDiffMaxL = 0;
  let pinDiffMaxR = 0;
  for (let i = 0; i < Math.min(base.samples.length, other.samples.length); i += 1) {
    const a = base.samples[i];
    const b = other.samples[i];
    const dL = Math.hypot(a.L[0] - b.L[0], a.L[1] - b.L[1], a.L[2] - b.L[2]);
    const dR = Math.hypot(a.R[0] - b.R[0], a.R[1] - b.R[1], a.R[2] - b.R[2]);
    let poseMax = 0;
    if (Array.isArray(a.pose) && Array.isArray(b.pose)) {
      for (let k = 0; k < Math.min(a.pose.length, b.pose.length); k += 1) {
        poseMax = Math.max(poseMax, Math.hypot(
          a.pose[k][0] - b.pose[k][0],
          a.pose[k][1] - b.pose[k][1],
          a.pose[k][2] - b.pose[k][2],
        ));
      }
    }
    const lockL = Boolean(a.contacts?.L?.locked);
    const lockR = Boolean(a.contacts?.R?.locked);
    if (lockL !== Boolean(b.contacts?.L?.locked)) lockMismatchL += 1;
    if (lockR !== Boolean(b.contacts?.R?.locked)) lockMismatchR += 1;
    if (lockL && b.contacts?.L?.locked) {
      bothLockedL += 1;
      pinDiffMaxL = Math.max(pinDiffMaxL, Math.hypot(a.contacts.L.x - b.contacts.L.x, a.contacts.L.z - b.contacts.L.z));
    }
    if (lockR && b.contacts?.R?.locked) {
      bothLockedR += 1;
      pinDiffMaxR = Math.max(pinDiffMaxR, Math.hypot(a.contacts.R.x - b.contacts.R.x, a.contacts.R.z - b.contacts.R.z));
    }
    series.push({ t: a.t, dL, dR, poseMax, lockL: [lockL, Boolean(b.contacts?.L?.locked)], lockR: [lockR, Boolean(b.contacts?.R?.locked)] });
  }
  const values = (key) => series.map((s) => s[key]).sort((x, y) => x - y);
  const stat = (arr) => {
    if (arr.length === 0) return null;
    const at = (q) => arr[Math.min(arr.length - 1, Math.floor(q * (arr.length - 1)))];
    return {
      mean: arr.reduce((s, v) => s + v, 0) / arr.length,
      median: at(0.5),
      p95: at(0.95),
      max: arr[arr.length - 1],
    };
  };
  return {
    comparedSamples: series.length,
    ankleL: stat(values('dL')),
    ankleR: stat(values('dR')),
    poseMax: stat(values('poseMax')),
    lockMismatchL,
    lockMismatchR,
    bothLockedL,
    bothLockedR,
    pinDiffMaxL,
    pinDiffMaxR,
    series,
  };
}

async function main() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  fs.rmSync(TMP_DIR, { recursive: true, force: true });
  fs.mkdirSync(TMP_DIR, { recursive: true });

  const chunkUrl = findChunk('dancer3d-');
  const server = await startServer(PORT);
  const chrome = spawn(CHROME, [
    '--headless=new',
    '--disable-gpu-sandbox',
    '--enable-webgl',
    '--ignore-gpu-blocklist',
    '--use-angle=d3d11',
    `--remote-debugging-port=${CDP_PORT}`,
    `--user-data-dir=${TMP_DIR}`,
    '--window-size=1440,900',
    '--no-first-run',
    '--no-default-browser-check',
    `http://127.0.0.1:${PORT}/about`,
  ], { stdio: 'ignore' });

  const consoleErrors = [];
  const consoleWarnings = [];
  const exceptions = [];
  let cdp = null;
  const report = {
    generatedAt: new Date().toISOString(),
    chunkUrl,
    rates: RATES,
    sampleEndS: SAMPLE_END_S,
    clips: {},
    console: { errors: consoleErrors, warnings: consoleWarnings, exceptions },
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
    if (!wsUrl) throw new Error('No CDP page');

    cdp = await connectCdp(wsUrl);
    cdp.on('Runtime.consoleAPICalled', (event) => {
      const text = (event.args || []).map((arg) => arg.value ?? arg.description ?? '').join(' ');
      if (event.type === 'error') consoleErrors.push(text);
      else if (event.type === 'warning') consoleWarnings.push(text);
    });
    cdp.on('Runtime.exceptionThrown', (event) => {
      exceptions.push(String(event.exceptionDetails?.exception?.description ?? event.exceptionDetails?.text ?? ''));
    });

    for (let i = 0; i < 100; i += 1) {
      try {
        if (await cdp.evalJs("document.querySelector('.layout, main, #root') !== null")) break;
      } catch {
        // Navigation in progress.
      }
      await sleep(100);
    }

    for (const clipId of CLIPS) {
      const clipUrl = `/clips/${clipId}.json`;
      process.stdout.write(`Replaying ${clipId} at ${RATES.join('/')} Hz... `);
      const run = await cdp.evalJs(replayExpression({ chunkUrl, clipUrl, rates: RATES, sampleEndS: SAMPLE_END_S }));
      const comparisons = {};
      for (const fps of RATES.filter((r) => r !== 30)) {
        comparisons[`30_vs_${fps}`] = summarize(run.rates['30'], run.rates[String(fps)]);
      }
      const rateSummary = {};
      for (const fps of RATES) {
        const rate = run.rates[String(fps)];
        rateSummary[fps] = {
          steps: rate.steps,
          sampleCount: rate.sampleCount,
          nanCount: rate.nanCount,
          maxAbsRoot: rate.maxAbsRoot,
          finalContacts: rate.samples.at(-1)?.contacts ?? null,
        };
      }
      report.clips[clipId] = {
        fpsSource: run.fpsSource,
        durationS: run.durationS,
        gpu: run.gpu,
        rates: rateSummary,
        comparisons,
      };
      const c60120 = comparisons['30_vs_60'];
      const c120 = comparisons['30_vs_120'];
      console.log(
        `max ankle ${(Math.max(c60120.ankleL.max, c60120.ankleR.max) * 1000).toFixed(2)} / `
        + `${(Math.max(c120.ankleL.max, c120.ankleR.max) * 1000).toFixed(2)} mm; `
        + `lock mismatches ${c60120.lockMismatchL + c60120.lockMismatchR} / ${c120.lockMismatchL + c120.lockMismatchR}`,
      );
    }

    fs.writeFileSync(OUT_JSON, `${JSON.stringify(report, null, 2)}\n`);
    console.log(JSON.stringify({
      wrote: path.relative(ROOT, OUT_JSON),
      consoleErrors: consoleErrors.length,
      exceptions: exceptions.length,
    }, null, 2));
  } finally {
    try {
      cdp?.close();
    } catch {
      // Ignore.
    }
    chrome.kill();
    server.close();
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
