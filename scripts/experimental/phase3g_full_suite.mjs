/**
 * Phase 3G Complete Production Migration Browser Verification & Regression Suite.
 *
 * Tests `frontend/dist` built with `VITE_NRITYA_CHARACTER_V2=true VITE_PHASE3G_DIAGNOSTICS=true`
 * against real Chromium WebGL (RTX 4060 ANGLE D3D11) plus an explicitly labeled
 * SwiftShader + 4x CPU stress pass, writing screenshots + full metrics JSON under
 * `data/blender/experimental/phase3g/`.
 */

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../..');
const DIST_DIR = path.join(ROOT, 'frontend', 'dist');
const PARITY_REF_PATH = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3d', 'phase3d_blender_parity_ref.json');
const OUT_DIR = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3g');
const SHOT_DIR = path.join(OUT_DIR, 'screenshots');
const TMP_DIR = path.join(ROOT, 'data', 'tmp', 'experimental', 'phase3g');
const OUT_JSON = path.join(OUT_DIR, 'phase3g_browser_audit.json');
const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';

const CLIPS = [
  { id: '01_nattadavu_araimandi', title: 'Nattadavu Araimandi', shot: '04_clip_01_front.png' },
  { id: '02_kudithu_mettu', title: 'Kudithu Mettu', shot: '05_clip_02_front.png' },
  { id: '03_thaiyathaihi_combined', title: 'Thaiyathaihi Combined', shot: '06_clip_03_front.png' },
  { id: '04_srija_jathi_sequence', title: 'Srija Jathi Sequence', shot: '07_clip_04_front.png' },
];

const POSES = [
  { label: 'Pataka Mudra (U09)', value: 'embedded:2', file: '09_pose_pataka.png' },
  { label: 'Anjali Clasp PSD (U11)', value: 'embedded:4', file: '10_pose_anjali.png' },
  { label: 'Araimandi (L02)', value: 'embedded:5', file: '11_pose_araimandi.png' },
  { label: 'Deep Araimandi (L03)', value: 'embedded:8', file: '12_pose_deep_araimandi.png' },
  { label: 'Jump Landing (L10)', value: 'embedded:11', file: '13_pose_jump_landing.png' },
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

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const round = (v, d = 3) => (Number.isFinite(v) ? Number(v.toFixed(d)) : null);

function buildSyntheticLiveJob() {
  const idle = JSON.parse(fs.readFileSync(path.join(ROOT, 'frontend', 'src', 'studio', 'idle-frame.json'), 'utf8'));
  const affect = {
    label: 'flowing',
    rasa_hint: 'shringara',
    intensity_score: 0.48,
    energy_mean: 0.39,
    energy_peak: 0.74,
    dynamic_range: 0.35,
    brightness_mean: 1840,
    onset_density_per_10s: 8.5,
    basis: 'Synthetic live-song backend response for Phase 3G routing test.',
  };
  const frames = [];
  for (let i = 0; i < 150; i += 1) {
    frames.push({
      f: i,
      t: Number((i / 30).toFixed(4)),
      valid: true,
      interpolated: false,
      travel_x: 0.03 * Math.sin(i * 0.1),
      jump_y: 0,
      foot_l_y: 0,
      foot_r_y: 0,
      pose_world: idle.pose_world,
      pose_img: null,
      left_hand_img: null,
      right_hand_img: null,
      left_hand_rel: idle.left_hand_rel ?? null,
      right_hand_rel: idle.right_hand_rel ?? null,
      adavu: 'Nattadavu',
      source_stem: 'Nattadavu',
      confirmed: true,
    });
  }
  return {
    job_id: 'phase3g-live-test',
    song_bpm: 100,
    tala: 'adi',
    separation_backend: 'test-stub',
    beat_source: 'librosa',
    affect,
    affect_timeline: [{ time_s: 0, target_energy: 0.39, adavu: 'Nattadavu' }],
    include_unconfirmed: false,
    excluded_stems: [],
    fps: 30,
    duration_s: 4.9667,
    n_frames: 150,
    phrase_count: 1,
    adavus_used: ['Nattadavu'],
    source_available: false,
    source_stems_used: [],
    audio_analysis: {
      source_file: 'live-song-test.mp3',
      duration_s: 4.9667,
      sample_rate: 22050,
      bpm_median: 100,
      tala: 'adi',
      tala_beats: 8,
      separation_backend: 'test-stub',
      separation_detail: 'test-stub',
      tempo_octave_check: 'ok',
      tempo_scale: 1,
      offset_ms: 0,
      first_sam_index: 0,
      sam_source: 'downbeat',
      beat_count: 8,
      onset_count: 4,
      energy_curve: [0.39],
      brightness_curve: [1840],
      musical_patterns: {
        tempo_stability: 0.95,
        brightness_mean: 1840,
        dynamic_range: 0.35,
        rhythmic_density_per_10s: 8.5,
        tala_cycles_estimated: 1,
      },
      affect,
      beats: Array.from({ length: 8 }, (_, k) => ({
        index: k,
        time_s: Number((k * 0.6).toFixed(3)),
        tala_pos: (k % 8) + 1,
        is_sam: k === 0,
        local_bpm: 100,
        energy: 0.6,
      })),
      perc_onsets_s: [0, 1.2, 2.4, 3.6],
    },
    frame_quantization_check_ms: { count: 150, median_ms: 0, mean_ms: 0, p95_ms: 0, max_ms: 0 },
    planned_foot_strikes_vs_beats: {
      strike_count: 8,
      beat_count: 8,
      median_ms: 0,
      mean_ms: 0,
      max_ms: 0,
      median_frames: 0,
      max_frames: 0,
      beat_source: 'librosa',
      beat_period_ms: 600,
      err_frac_of_period: 0,
      same_tempo_random_baseline_ms: 150,
    },
    transition_metrics: {
      transition_count: 0,
      body: { count: 0, median_torso: 0, max_torso: 0 },
      hands: { count: 0, median_torso: 0, max_torso: 0 },
      foot_sliding: { count: 0, median_torso: 0, max_torso: 0 },
    },
    mudra_planning: { enabled: false, weight: 0, annotated_units: 0, selected_labels: [], basis: 'test' },
    transition_planning: { enabled: false, weight: 0, model: 'none', scored_joins: 0, mean_score: 0, basis: 'test', scope: 'test' },
    timeline_events: [
      {
        time_s: 0,
        adavu: 'Nattadavu',
        unit_id: 'Nattadavu_01',
        source_stem: 'Nattadavu',
        confirmed: true,
        is_phrase_start: true,
        song_beat_index: 0,
        mudra_labels: ['Pataka'],
        mudra_confidence: 1,
        transition_score: 0,
      },
    ],
    frames,
  };
}

function startServer(port) {
  const indexHtml = fs.readFileSync(path.join(DIST_DIR, 'index.html'));
  const liveJobJson = JSON.stringify(buildSyntheticLiveJob());
  const srv = http.createServer((req, res) => {
    const clean = decodeURIComponent((req.url || '/').split('?')[0]);
    if (clean === '/api/choreography/phase3g-live-test') {
      res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
      res.end(liveJobJson);
      return;
    }
    if (clean.startsWith('/api/')) {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end('{"status":"offline-standalone","available":false}');
      return;
    }
    const cand = path.resolve(DIST_DIR, clean === '/' ? 'index.html' : clean.replace(/^\/+/, ''));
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
  return new Promise((res, rej) => {
    srv.on('error', rej);
    srv.listen(port, '127.0.0.1', () => res(srv));
  });
}

async function launchChrome(port, cdpPort, profileName, extraArgs) {
  const profileDir = path.join(TMP_DIR, profileName);
  fs.rmSync(profileDir, { recursive: true, force: true });
  fs.mkdirSync(profileDir, { recursive: true });
  const proc = spawn(
    CHROME,
    [
      '--headless=new',
      '--disable-gpu-sandbox',
      '--enable-webgl',
      '--ignore-gpu-blocklist',
      '--autoplay-policy=no-user-gesture-required',
      '--js-flags=--expose-gc',
      `--remote-debugging-port=${cdpPort}`,
      `--user-data-dir=${profileDir}`,
      '--no-first-run',
      '--no-default-browser-check',
      '--window-size=1440,900',
      ...extraArgs,
      `http://127.0.0.1:${port}/studio`,
    ],
    { stdio: 'ignore' },
  );

  let wsUrl = null;
  for (let i = 0; i < 80; i += 1) {
    try {
      const tabs = await (await fetch(`http://127.0.0.1:${cdpPort}/json/list`)).json();
      const page = tabs.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
      if (page) {
        wsUrl = page.webSocketDebuggerUrl;
        break;
      }
    } catch {
      // Wait for Chrome CDP socket.
    }
    await sleep(200);
  }
  if (!wsUrl) {
    proc.kill();
    throw new Error(`CDP target failed on ${cdpPort}`);
  }

  const ws = new globalThis.WebSocket(wsUrl);
  await new Promise((res, rej) => {
    ws.addEventListener('open', res, { once: true });
    ws.addEventListener('error', rej, { once: true });
  });
  let seq = 0;
  const pend = new Map();
  const listeners = new Map();
  ws.addEventListener('message', (ev) => {
    const m = JSON.parse(String(ev.data));
    if (m.id && pend.has(m.id)) {
      const h = pend.get(m.id);
      pend.delete(m.id);
      if (m.error) h.rej(m.error);
      else h.res(m.result);
      return;
    }
    const list = listeners.get(m.method);
    if (list) for (const fn of list) fn(m.params);
  });
  const send = (m, p = {}) =>
    new Promise((res, rej) => {
      const id = ++seq;
      pend.set(id, { res, rej });
      ws.send(JSON.stringify({ id, method: m, params: p }));
    });
  const on = (m, fn) => {
    if (!listeners.has(m)) listeners.set(m, []);
    listeners.get(m).push(fn);
  };
  const evalJs = async (e) => {
    const r = await send('Runtime.evaluate', {
      expression: e,
      returnByValue: true,
      awaitPromise: true,
      userGesture: true,
    });
    if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
    return r.result?.value;
  };

  await send('Runtime.enable');
  await send('Page.enable');
  await send('Emulation.setFocusEmulationEnabled', { enabled: true });

  for (let i = 0; i < 400; i += 1) {
    const ok = await evalJs(`Boolean(window.__NATYA_PHASE3G_LAB__?.ready && document.querySelector('.studio-seq-pill'))`).catch(() => false);
    if (ok) break;
    await sleep(100);
  }
  await sleep(600);
  return { proc, ws, send, on, evalJs, close: async () => { try { ws.close(); } catch { } proc.kill(); } };
}

async function captureViewport(send, outPath) {
  const { data } = await send('Page.captureScreenshot', { format: 'png', fromSurface: true });
  fs.writeFileSync(outPath, Buffer.from(data, 'base64'));
}

async function captureStageRect(send, evalJs, outPath) {
  const rect = await evalJs(`document.querySelector('.stage__viewport')?.getBoundingClientRect().toJSON()`);
  if (!rect || rect.width < 10) return captureViewport(send, outPath);
  const { data } = await send('Page.captureScreenshot', {
    format: 'png',
    fromSurface: true,
    clip: { x: Math.max(0, rect.x), y: Math.max(0, rect.y), width: rect.width, height: rect.height, scale: 1 },
  });
  fs.writeFileSync(outPath, Buffer.from(data, 'base64'));
}

async function measureRafFps(evalJs, frames = 150) {
  return evalJs(`new Promise((res) => {
    const dts = [];
    const js = [];
    let last = 0;
    const step = (now) => {
      if (last > 0) dts.push(now - last);
      last = now;
      const t0 = performance.now();
      const lab = window.__NATYA_PHASE3G_LAB__;
      if (lab && typeof lab.setClipTime === 'function') lab.setClipTime((dts.length * 0.0167) % 4.9);
      js.push(performance.now() - t0);
      if (dts.length >= ${frames}) {
        const sorted = [...dts].sort((a, b) => a - b);
        const mean = dts.reduce((a, b) => a + b, 0) / dts.length;
        const p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))];
        const p99 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.99))];
        const max = sorted[sorted.length - 1];
        const snap = lab.getPerfSnapshot();
        const canvas = document.querySelector('.stage__scene canvas');
        res({
          frames: dts.length,
          avgFps: Number((1000 / mean).toFixed(1)),
          onePercentLowFps: Number((1000 / p99).toFixed(1)),
          minFps: Number((1000 / max).toFixed(1)),
          meanMs: Number(mean.toFixed(2)),
          p95Ms: Number(p95.toFixed(2)),
          maxMs: Number(max.toFixed(2)),
          jsMeanMs: Number((js.reduce((a, b) => a + b, 0) / js.length).toFixed(3)),
          drawCalls: snap?.drawCalls ?? null,
          triangles: snap?.triangles ?? null,
          buf: canvas ? (canvas.width + 'x' + canvas.height) : null,
          jsHeapMB: performance.memory ? Number((performance.memory.usedJSHeapSize / 1048576).toFixed(2)) : null,
          nanCount: snap?.nanTransformCount ?? null,
        });
        return;
      }
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  })`);
}

async function run() {
  fs.mkdirSync(SHOT_DIR, { recursive: true });
  fs.mkdirSync(TMP_DIR, { recursive: true });
  const srv = await startServer(8045);
  const parityRef = JSON.parse(fs.readFileSync(PARITY_REF_PATH, 'utf8'));

  const out = {
    schema_version: '1.0',
    generatedAt: new Date().toISOString(),
    environment: {},
    structure: null,
    clipParity: {},
    clipsSyncAndMotion: [],
    playbackRatesAndLoop: {},
    transitionSequence: {},
    poses: {},
    liveBackendRouting: {},
    performanceRtx4060: [],
    simulatedSwiftShader4xCpu: {
      disclaimer: 'SIMULATED software WebGL (SwiftShader) + 4x CPU throttle -- NOT physical low-end hardware.',
      runs: [],
    },
    reliability: {},
    responsive: [],
    touchVerified: {},
    screenshots: [],
    normalErrors: 0,
    normalExceptions: 0,
  };

  let cdp = null;
  try {
    cdp = await launchChrome(8045, 9265, 'full-rtx-profile', ['--use-angle=d3d11']);
    const errors = [];
    const exceptions = [];
    cdp.on('Runtime.consoleAPICalled', (ev) => {
      if (ev.type === 'error') errors.push((ev.args || []).map((a) => a.value ?? a.description ?? '').join(' '));
    });
    cdp.on('Runtime.exceptionThrown', (ev) => {
      exceptions.push(String(ev.exceptionDetails?.exception?.description ?? ev.exceptionDetails?.text ?? ''));
    });

    out.environment = await cdp.evalJs(`(() => {
      const c = document.createElement('canvas');
      const gl = c.getContext('webgl2') || c.getContext('webgl');
      const dbg = gl ? gl.getExtension('WEBGL_debug_renderer_info') : null;
      return {
        userAgent: navigator.userAgent,
        glVendor: gl && dbg ? gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) : null,
        glRenderer: gl && dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : null,
      };
    })()`);

    // 1. Live structure + rest probes parity
    out.structure = await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.inspectStructure()`);
    const u01Probes = parityRef?.embedded_12_poses?.find((p) => p.pose_id === 'U01_neutral_apose')?.probe_verts_gltf_m ?? {};
    await cdp.evalJs(`window.__NATYA_PHASE3G__.registerRestProbes(${JSON.stringify(u01Probes)})`);

    // Desktop front / 3/4 / side orbit captures on clip 01
    await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.setClipTime(1.21, true)`);
    await sleep(250);
    await captureViewport(cdp.send, path.join(SHOT_DIR, '01_desktop_front_clip01.png'));
    await cdp.evalJs(`window.__NATYA_PHASE3G_AUDIT__.rotateOrbitByDegrees(35)`);
    await sleep(200);
    await captureViewport(cdp.send, path.join(SHOT_DIR, '02_desktop_threequarter_clip01.png'));
    await cdp.evalJs(`window.__NATYA_PHASE3G_AUDIT__.rotateOrbitByDegrees(55)`);
    await sleep(200);
    await captureViewport(cdp.send, path.join(SHOT_DIR, '03_desktop_side_clip01.png'));
    await cdp.evalJs(`window.__NATYA_PHASE3G__.resetOrbit()`);
    out.screenshots.push('01_desktop_front_clip01.png', '02_desktop_threequarter_clip01.png', '03_desktop_side_clip01.png');

    // 2. Per-clip Blender parity + live audio clock sync + full loop wrap across 4 clips
    for (const clip of CLIPS) {
      await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.selectClipById('${clip.id}')`);
      await sleep(300);

      // Sampler parity vs Blender ground truth
      const refClip = parityRef?.clips?.[clip.id];
      const clipSamples = [];
      for (const s of refClip?.samples ?? []) {
        await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.setClipTime(${s.time_s}, true)`);
        await sleep(50);
        const r = await cdp.evalJs(`window.__NATYA_PHASE3G__.evaluateBlenderParity(${JSON.stringify(s.bones_gltf_m)}, ${JSON.stringify(s.probe_verts_gltf_m)}, ${JSON.stringify(s.psd_weights)})`);
        clipSamples.push({ frame: s.frame, ...r });
      }
      out.clipParity[clip.id] = {
        samplesCount: clipSamples.length,
        maxBoneErrMm: Math.max(...clipSamples.map((x) => x.maxBoneErrMm)),
        maxVertErrMm: Math.max(...clipSamples.map((x) => x.maxProbeVertErrMm)),
        maxPsdErr: Math.max(...clipSamples.map((x) => x.maxMorphErr)),
        minVertexY: Math.min(...clipSamples.map((x) => x.minVertexY)),
        nanTotal: clipSamples.reduce((acc, x) => acc + x.nanCount, 0),
      };

      // Seek + Play + Pause/Resume + Loop-Wrap continuous clock test (~6.4s so 4.9667s -> 0 wrap happens)
      await cdp.evalJs(`(() => { const a = document.querySelector('audio'); if (a) a.currentTime = 0; })()`);
      await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
      const samples = [];
      for (let k = 0; k < 44; k += 1) {
        await sleep(150);
        const m = await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.getSyncMetrics()`);
        const probe = await cdp.evalJs(`window.__NATYA_PHASE3G__.probeRig()`);
        if (m) {
          samples.push({
            masterTimeS: m.masterTimeS,
            audioTimeS: m.audioTimeS,
            loopCount: m.loopCount,
            clockMode: m.clockMode,
            lastDriftMs: m.lastDriftMs,
            absOffsetMs: round(Math.abs(m.masterTimeS - m.audioTimeS) * 1000, 2),
            minFootY: probe?.minFootY ?? null,
            morphActivity: round(Object.values(probe?.morphs ?? {}).reduce((a, b) => a + Math.abs(b), 0), 4),
          });
        }
        if (k === 10) await captureStageRect(cdp.send, cdp.evalJs, path.join(SHOT_DIR, clip.shot));
      }
      // Test Pause -> Seek(2.4s) -> Resume inside this clip
      await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
      await sleep(120);
      const pausedState = await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.getPlaybackState()`);
      await cdp.evalJs(`(() => {
        const sl = document.querySelector('.waveform__surface');
        if (!sl) return;
        const r = sl.getBoundingClientRect();
        sl.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, clientX: r.left + r.width * 0.48, clientY: r.top + r.height * 0.5, pointerId: 1 }));
        sl.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, clientX: r.left + r.width * 0.48, clientY: r.top + r.height * 0.5, pointerId: 1 }));
      })()`);
      await sleep(120);
      const postSeekM = await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.getSyncMetrics()`);
      await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
      await sleep(120);
      await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);

      // Steady audio-pll offsets exclude 160ms loop edge & initial sample 0 WASAPI wake latency
      const steady = samples.filter((s) => s.clockMode === 'audio-pll' && s.masterTimeS > 0.25 && s.masterTimeS < 4.78);
      out.clipsSyncAndMotion.push({
        clipId: clip.id,
        totalSamples: samples.length,
        steadySamples: steady.length,
        loopCountReached: Math.max(...samples.map((s) => s.loopCount)),
        meanSteadyAbsOffsetMs: steady.length ? round(steady.reduce((a, b) => a + b.absOffsetMs, 0) / steady.length, 2) : null,
        maxSteadyAbsOffsetMs: steady.length ? Math.max(...steady.map((s) => s.absOffsetMs)) : null,
        maxDriftMsSampled: Math.max(...samples.map((s) => s.lastDriftMs)),
        pausedStateVerified: pausedState === 'ready' || pausedState === 'completed' || !postSeekM?.playing,
        seekedTimeS: postSeekM?.masterTimeS ?? null,
        minFootY: Math.min(...samples.map((s) => s.minFootY ?? 9)),
        maxMorphActivity: Math.max(...samples.map((s) => s.morphActivity)),
        screenshot: clip.shot,
      });
      out.screenshots.push(clip.shot);
    }

    // 3. Playback rates (0.5x, 1.5x, 1x) + tab visibility recovery + transition crossfade sequence
    await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.selectClipById('02_kudithu_mettu')`);
    await sleep(250);
    await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
    const rateStats = {};
    for (const label of ['0.5x', '1.5x', '1x']) {
      for (let t = 0; t < 4; t += 1) {
        const curLabel = await cdp.evalJs(`([...document.querySelectorAll('.studio-seq-pill')].find(el => /^0\\.5x$|^1x$|^1\\.5x$/.test(el.textContent.trim()))?.textContent.trim() ?? null)`);
        if (curLabel === label) break;
        await cdp.evalJs(`(() => { const b = [...document.querySelectorAll('.studio-seq-pill')].find(el => /^0\\.5x$|^1x$|^1\\.5x$/.test(el.textContent.trim())); b?.click(); })()`);
        await sleep(60);
      }
      await sleep(1600);
      const m = await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.getSyncMetrics()`);
      rateStats[label] = { clockMode: m?.clockMode, lastDriftMs: m?.lastDriftMs, absOffsetMs: m ? round(Math.abs(m.masterTimeS - m.audioTimeS) * 1000, 2) : null };
    }
    await cdp.send('Page.setWebLifecycleState', { state: 'frozen' }).catch(() => { });
    await sleep(600);
    await cdp.send('Page.setWebLifecycleState', { state: 'active' }).catch(() => { });
    await sleep(500);
    const visAfter = await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.getSyncMetrics()`);
    await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
    out.playbackRatesAndLoop = { rates: rateStats, postVisibilityState: visAfter };

    // Animation transition sequence capture (01 -> 02 crossfade pre/mid/post)
    await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.selectClipById('01_nattadavu_araimandi')`);
    await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.setClipTime(2.2, true)`);
    await sleep(120);
    await captureStageRect(cdp.send, cdp.evalJs, path.join(SHOT_DIR, '08f_transition_before.png'));
    await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.selectClipById('02_kudithu_mettu')`);
    await sleep(90);
    await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.setClipTime(0.09, false)`);
    await captureStageRect(cdp.send, cdp.evalJs, path.join(SHOT_DIR, '08g_transition_mid.png'));
    await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.setClipTime(0.35, false)`);
    await captureStageRect(cdp.send, cdp.evalJs, path.join(SHOT_DIR, '08h_transition_after.png'));
    out.transitionSequence = { captured: ['08f_transition_before.png', '08g_transition_mid.png', '08h_transition_after.png'] };
    out.screenshots.push('08f_transition_before.png', '08g_transition_mid.png', '08h_transition_after.png');

    // 4. Macro mudra & foot close-ups + Part F validation poses
    const macroSpecs = [
      { pose: { source: 'embedded', frame: 2, label: 'Pataka Mudra (U09)' }, framing: 'hands', file: '08a_mudra_pataka_closeup.png' },
      { pose: { source: 'embedded', frame: 3, label: 'Tripataka Mudra (U10)' }, framing: 'hands', file: '08b_mudra_tripataka_closeup.png' },
      { pose: { source: 'embedded', frame: 4, label: 'Anjali Clasp PSD (U11)' }, framing: 'hands', file: '08c_mudra_anjali_closeup.png' },
      { pose: { source: 'embedded', frame: 5, label: 'Araimandi (L02)' }, framing: 'feet', file: '08d_foot_araimandi_closeup.png' },
      { pose: { source: 'embedded', frame: 6, label: 'Demi-Pointe (L05)' }, framing: 'feet', file: '08e_foot_demipointe_closeup.png' },
    ];
    for (const ms of macroSpecs) {
      await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.selectValidationPose(${JSON.stringify(ms.pose)})`);
      await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.setFraming('${ms.framing}')`);
      await sleep(160);
      await captureStageRect(cdp.send, cdp.evalJs, path.join(SHOT_DIR, ms.file));
      out.screenshots.push(ms.file);
    }
    await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.setFraming('full')`);

    for (const pose of POSES) {
      await cdp.evalJs(`(() => {
        const s = document.querySelector('.studio-pose-select');
        s.value = '${pose.value}';
        s.dispatchEvent(new Event('change', { bubbles: true }));
      })()`);
      await sleep(180);
      const pr = await cdp.evalJs(`window.__NATYA_PHASE3G__.probeRig()`);
      const sn = await cdp.evalJs(`window.__NATYA_PHASE3G__.snapshot()`);
      out.poses[pose.label] = { validationModeActive: sn?.validationModeActive, minFootY: pr?.minFootY, morphs: pr?.morphs, screenshot: pose.file };
      await captureStageRect(cdp.send, cdp.evalJs, path.join(SHOT_DIR, pose.file));
      out.screenshots.push(pose.file);
    }
    // Clear pose select back to Clip playback
    await cdp.evalJs(`(() => { const s = document.querySelector('.studio-pose-select'); s.value = ''; s.dispatchEvent(new Event('change', { bubbles: true })); })()`);

    // 5. Real RTX 4060 performance across 3 resolutions + HIGH/LOW
    for (const [w, h] of [[1280, 720], [1440, 900], [1920, 1080]]) {
      await cdp.send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 1, mobile: false });
      await sleep(200);
      for (const prof of ['high', 'low']) {
        await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.setQualityProfile('${prof}')`);
        await sleep(150);
        const perf = await measureRafFps(cdp.evalJs, 120);
        out.performanceRtx4060.push({ resolution: `${w}x${h}`, profile: prof, ...perf });
      }
    }
    await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.setQualityProfile('high')`);
    await cdp.send('Emulation.clearDeviceMetricsOverride');

    // 6. Responsive viewports (Desktop 1440, 1920, Tablet Landscape 1024, Tablet Portrait 768, Mobile 430, 390, 360) + Real Touch
    const viewports = [
      { name: '1920x1080', w: 1920, h: 1080, dpr: 1, mobile: false, shot: null },
      { name: '1440x900', w: 1440, h: 900, dpr: 1, mobile: false, shot: null },
      { name: '1024x768', w: 1024, h: 768, dpr: 1, mobile: false, shot: null },
      { name: '768x1024', w: 768, h: 1024, dpr: 2, mobile: true, shot: '14c_tablet_768x1024.png' },
      { name: '430x932', w: 430, h: 932, dpr: 2, mobile: true, shot: null },
      { name: '390x844', w: 390, h: 844, dpr: 2, mobile: true, shot: '14_mobile_390x844.png' },
      { name: '360x800', w: 360, h: 800, dpr: 2, mobile: true, shot: '14b_mobile_360x800.png' },
    ];
    for (const vp of viewports) {
      await cdp.send('Emulation.setDeviceMetricsOverride', { width: vp.w, height: vp.h, deviceScaleFactor: vp.dpr, mobile: vp.mobile, hasTouch: vp.mobile });
      await sleep(300);
      await cdp.evalJs(`window.scrollTo(0, 0)`);
      await sleep(150);
      const m = await cdp.evalJs(`(() => {
        const vpEl = document.querySelector('.stage__viewport')?.getBoundingClientRect();
        const trEl = document.querySelector('.studio-mobile__transport')?.getBoundingClientRect();
        const dockEl = document.querySelector('.studio-mobile__dock')?.getBoundingClientRect();
        const overlapStage = (vpEl && trEl) ? Math.max(0, Math.round(Math.min(vpEl.bottom, trEl.bottom) - Math.max(vpEl.top, trEl.top))) : 0;
        const overlapDock = (dockEl && trEl) ? Math.max(0, Math.round(Math.min(dockEl.bottom, trEl.bottom) - Math.max(dockEl.top, trEl.top))) : 0;
        return {
          viewport: '${vp.name}',
          scrollWidth: document.documentElement.scrollWidth,
          innerWidth: window.innerWidth,
          horizontalOverflow: document.documentElement.scrollWidth > window.innerWidth + 1,
          overlapStagePx: overlapStage,
          overlapDockPx: overlapDock,
          playVisible: Boolean(document.querySelector('.transport__play')),
          cameraVisible: Boolean(document.querySelector('.stage__camera select')),
        };
      })()`);
      if (vp.name === '390x844') {
        // Test real touch tap on Clip 02 pill and Play button
        const pBox = await cdp.evalJs(`(() => { const el = document.querySelectorAll('.studio-seq-pill')[1]; if (!el) return null; el.scrollIntoView({block:'center', inline:'center'}); const r = el.getBoundingClientRect(); return { x: r.left + r.width/2, y: r.top + r.height/2 }; })()`);
        if (pBox) {
          await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x: pBox.x, y: pBox.y }] });
          await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
          await sleep(400);
        }
        const playBox = await cdp.evalJs(`(() => { const el = document.querySelector('.transport__play'); if (!el) return null; el.scrollIntoView({block:'center'}); const r = el.getBoundingClientRect(); return { x: r.left + r.width/2, y: r.top + r.height/2 }; })()`);
        if (playBox) {
          await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x: playBox.x, y: playBox.y }] });
          await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
          await sleep(300);
        }
        out.touchVerified = await cdp.evalJs(`(() => ({
          clip2ActiveByTouch: document.querySelectorAll('.studio-seq-pill')[1]?.classList.contains('is-active') ?? false,
          playingByTouch: window.__NATYA_PHASE3G_LAB__?.getSyncMetrics()?.playing ?? false,
        }))()`);
        if (out.touchVerified.playingByTouch) {
          await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
        }
        await cdp.evalJs(`window.scrollTo(0, 0)`);
        await sleep(150);
      }
      if (vp.shot) {
        await captureViewport(cdp.send, path.join(SHOT_DIR, vp.shot));
        out.screenshots.push(vp.shot);
      }
      out.responsive.push(m);
    }
    await cdp.send('Emulation.clearDeviceMetricsOverride');

    // 7. Reliability: 150 clip switches (50 warmup + 100 measured), 20 play/pause, 5 GLB reloads, WebGL lose/restore, 4 failures, Live Song 67 routing
    await cdp.send('HeapProfiler.enable');
    const measureGcHeap = async () => {
      await cdp.send('HeapProfiler.collectGarbage');
      await sleep(250);
      return cdp.evalJs(`performance.memory ? Number((performance.memory.usedJSHeapSize / 1048576).toFixed(2)) : null`);
    };
    const heapBefore = await measureGcHeap();
    let heap50 = null;
    let heapAfter100 = null;
    for (let i = 0; i < 150; i += 1) {
      const id = CLIPS[i % CLIPS.length].id;
      await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.selectClipById('${id}')`);
      if (i === 49) heap50 = await measureGcHeap();
      if (i === 99) heapAfter100 = await measureGcHeap();
    }
    const heapAfter150 = await measureGcHeap();

    for (let i = 0; i < 20; i += 1) {
      await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
    }
    await sleep(120);
    const playPauseCheck = await cdp.evalJs(`({ state: window.__NATYA_PHASE3G_LAB__.getPlaybackState(), singleAudioCount: document.querySelectorAll('audio').length })`);

    const reloadModes = [];
    for (let i = 0; i < 5; i += 1) {
      const r = await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.reloadModel('/models/nritya_dancer_v2.glb')`);
      reloadModes.push(r?.activeRigMode);
    }

    // WebGL lose & restore -> verify 2D fallback notice + 3D recovery
    await cdp.evalJs(`(() => {
      const c = document.querySelector('.stage__scene canvas');
      const gl = c.getContext('webgl2') || c.getContext('webgl');
      window.__P3G_EXT__ = gl.getExtension('WEBGL_lose_context');
      window.__P3G_EXT__?.loseContext();
    })()`);
    await sleep(350);
    const lostState = await cdp.evalJs(`({
      isLost: window.__NATYA_PHASE3G_LAB__.isContextLost(),
      dataView: document.querySelector('.stage')?.getAttribute('data-view'),
      notice: document.querySelector('.stage__notice')?.textContent?.trim(),
    })`);
    await captureStageRect(cdp.send, cdp.evalJs, path.join(SHOT_DIR, '16a_webgl_lost_2d.png'));
    await cdp.evalJs(`window.__P3G_EXT__?.restoreContext()`);
    await sleep(350);
    const restoredState = await cdp.evalJs(`({
      isLost: window.__NATYA_PHASE3G_LAB__.isContextLost(),
      dataView: document.querySelector('.stage')?.getAttribute('data-view'),
      nanCount: window.__NATYA_PHASE3G_LAB__.getPerfSnapshot()?.nanTransformCount,
    })`);
    await captureStageRect(cdp.send, cdp.evalJs, path.join(SHOT_DIR, '16b_webgl_restored_3d.png'));
    out.screenshots.push('16a_webgl_lost_2d.png', '16b_webgl_restored_3d.png');

    out.normalErrors = errors.length;
    out.normalExceptions = exceptions.length;

    // Fault injections via Fetch (disable browser cache + ensure source switch triggers fresh network fetch)
    await cdp.send('Network.enable').catch(() => {});
    await cdp.send('Network.clearBrowserCache').catch(() => {});
    await cdp.send('Network.setCacheDisabled', { cacheDisabled: true });
    await cdp.send('Fetch.enable', { patterns: [{ urlPattern: '*nritya_dancer_v2.glb*', requestStage: 'Request' }, { urlPattern: '*02_kudithu_mettu.m4a*', requestStage: 'Request' }, { urlPattern: '*03_thaiyathaihi_combined.json*', requestStage: 'Request' }] });
    let injectMode = 'missing_glb';
    cdp.on('Fetch.requestPaused', async (ev) => {
      try {
        if (ev.request.url.includes('nritya_dancer_v2.glb')) {
          if (injectMode === 'missing_glb') {
            await cdp.send('Fetch.failRequest', { requestId: ev.requestId, errorReason: 'Failed' });
            return;
          }
          if (injectMode === 'corrupt_glb') {
            await cdp.send('Fetch.fulfillRequest', { requestId: ev.requestId, responseCode: 200, responseHeaders: [{ name: 'Content-Type', value: 'model/gltf-binary' }], body: Buffer.from('NOT_A_VALID_GLB_FILE').toString('base64') });
            return;
          }
        }
        if (ev.request.url.includes('02_kudithu_mettu.m4a') && injectMode === 'missing_audio') {
          await cdp.send('Fetch.fulfillRequest', { requestId: ev.requestId, responseCode: 404, responseHeaders: [], body: '' });
          return;
        }
        if (ev.request.url.includes('03_thaiyathaihi_combined.json') && injectMode === 'corrupt_json') {
          await cdp.send('Fetch.fulfillRequest', { requestId: ev.requestId, responseCode: 200, responseHeaders: [{ name: 'Content-Type', value: 'application/json' }], body: Buffer.from('{bad json').toString('base64') });
          return;
        }
        await cdp.send('Fetch.continueRequest', { requestId: ev.requestId });
      } catch {
        // Ignore if request closed.
      }
    });

    const missingGlb = await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.reloadModel('/models/nritya_dancer_v2.glb')`);
    await sleep(350);
    await captureStageRect(cdp.send, cdp.evalJs, path.join(SHOT_DIR, '15_fallback_67_clip.png'));
    out.screenshots.push('15_fallback_67_clip.png');

    injectMode = 'corrupt_glb';
    const corruptGlb = await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.reloadModel('/models/nritya_dancer_v2.glb')`);
    injectMode = 'none';
    await cdp.evalJs(`document.querySelector('.stage__notice-btn')?.click()`);
    await sleep(500);
    const glbRecoveredMode = await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.getActiveRigMode()`);

    await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.selectClipById('01_nattadavu_araimandi')`);
    await sleep(200);
    injectMode = 'missing_audio';
    await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.selectClipById('02_kudithu_mettu')`);
    await sleep(450);
    await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
    await sleep(600);
    const audioErrState = await cdp.evalJs(`({
      sync: window.__NATYA_PHASE3G_LAB__.getSyncMetrics(),
      retryShown: Boolean([...document.querySelectorAll('.studio-inline-retry')].find(b => b.textContent.includes('Retry audio'))),
    })`);
    injectMode = 'none';
    await cdp.evalJs(`([...document.querySelectorAll('.studio-inline-retry')].find(b => b.textContent.includes('Retry audio')))?.click()`);
    await sleep(650);
    const audioRecoveredStatus = await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.getSyncMetrics()?.audioStatus`);
    await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);

    injectMode = 'corrupt_json';
    await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.clearClipCache()`);
    await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.selectClipById('03_thaiyathaihi_combined')`);
    await sleep(300);
    const corruptJsonErr = await cdp.evalJs(`Boolean(document.querySelector('.studio-alert'))`);
    injectMode = 'none';
    await cdp.evalJs(`([...document.querySelectorAll('.studio-inline-retry')].find(b => b.textContent.includes('Retry clip')))?.click()`);
    await sleep(400);
    const jsonRecovered = await cdp.evalJs(`Boolean(document.querySelectorAll('.studio-seq-pill')[2]?.classList.contains('is-active'))`);
    await cdp.send('Fetch.disable');
    await cdp.send('Network.setCacheDisabled', { cacheDisabled: false });

    // Check live song 67-bone routing by loading ?job=phase3g-live-test while flag=true
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:8045/studio?job=phase3g-live-test` });
    for (let i = 0; i < 120; i += 1) {
      const ok = await cdp.evalJs(`Boolean(document.querySelector('.stage__chip')?.textContent?.includes('Live song') && window.__NATYA_PHASE3G_LAB__?.ready)`).catch(() => false);
      if (ok) break;
      await sleep(100);
    }
    await sleep(600);
    out.liveBackendRouting = await cdp.evalJs(`({
      chip: document.querySelector('.stage__chip')?.textContent?.trim(),
      notice: document.querySelector('.stage__notice')?.textContent?.trim(),
      activeRigMode: window.__NATYA_PHASE3G_LAB__?.getActiveRigMode(),
      ready: window.__NATYA_PHASE3G_LAB__?.ready ?? false,
    })`);
    await captureStageRect(cdp.send, cdp.evalJs, path.join(SHOT_DIR, '15b_live_song_67_route.png'));
    out.screenshots.push('15b_live_song_67_route.png');

    out.reliability = {
      switches100: {
        heapBefore,
        heap50,
        heapAfter100,
        heapAfter150,
        delta50To100MB: (heap50 !== null && heapAfter100 !== null) ? round(heapAfter100 - heap50, 2) : null,
        delta100To150MB: (heapAfter100 !== null && heapAfter150 !== null) ? round(heapAfter150 - heapAfter100, 2) : null,
        delta50To150MB: (heap50 !== null && heapAfter150 !== null) ? round(heapAfter150 - heap50, 2) : null,
      },
      playPause20: playPauseCheck,
      glbReloads5: reloadModes,
      webglContextLoss: { lostState, restoredState },
      missingGlbFallback: missingGlb?.activeRigMode,
      corruptGlbFallback: corruptGlb?.activeRigMode,
      glbRecoveredMode,
      missingAudioFallback: audioErrState,
      audioRecoveredStatus,
      corruptJsonErr,
      jsonRecovered,
    };

    await cdp.close();
    cdp = null;

    // 8. Explicitly labeled simulated SwiftShader + 4x CPU run
    cdp = await launchChrome(8045, 9266, 'sim-swift-profile', ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']);
    await cdp.send('Emulation.setCPUThrottlingRate', { rate: 4 });
    await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 720, deviceScaleFactor: 1, mobile: false });
    for (const prof of ['high', 'low']) {
      await cdp.evalJs(`window.__NATYA_PHASE3G_LAB__.setQualityProfile('${prof}')`);
      await sleep(250);
      const simPerf = await measureRafFps(cdp.evalJs, 60);
      out.simulatedSwiftShader4xCpu.runs.push({ resolution: '1280x720', profile: prof, ...simPerf });
    }
    await cdp.close();
    cdp = null;

    fs.writeFileSync(OUT_JSON, `${JSON.stringify(out, null, 2)}\n`, 'utf8');
    console.log('PHASE3G_FULL_SUITE_OK', JSON.stringify({
      clipsParity: out.clipParity,
      clipsSync: out.clipsSyncAndMotion.map((c) => ({ id: c.clipId, meanMs: c.meanSteadyAbsOffsetMs, maxMs: c.maxSteadyAbsOffsetMs, loops: c.loopCountReached })),
      touch: out.touchVerified,
      respOverlapMax: Math.max(...out.responsive.map((r) => Math.max(r.overlapStagePx, r.overlapDockPx))),
      liveRoute: out.liveBackendRouting,
      reliability: {
        delta50To100MB: out.reliability.switches100.delta50To100MB,
        lostView: out.reliability.webglContextLoss.lostState.dataView,
        restoredView: out.reliability.webglContextLoss.restoredState.dataView,
        corruptGlb: out.reliability.corruptGlbFallback,
        glbRecovered: out.reliability.glbRecoveredMode,
        audioRec: out.reliability.audioRecoveredStatus,
        jsonRec: out.reliability.jsonRecovered,
      },
      normalErrors: out.normalErrors,
      normalExceptions: out.normalExceptions,
    }, null, 2));
  } finally {
    if (cdp) await cdp.close();
    srv.close();
  }
}

run().catch((e) => {
  console.error(e);
  process.exit(1);
});