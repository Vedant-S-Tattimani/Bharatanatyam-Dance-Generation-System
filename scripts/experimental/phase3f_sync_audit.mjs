/**
 * Phase 3F Part D: High-Resolution 10-Condition Audio Synchronization Audit.
 *
 * Samples live Chrome HTMLAudioElement + shared master clock at ~100 ms intervals across:
 * 1. Cold startup (0..5s)
 * 2. Pause & resume
 * 3. Timeline seeks
 * 4. Multi-loop wrap boundaries (1x across 4.9667s -> 0.0s wraps)
 * 5. 0.5x playback rate
 * 6. 1.0x playback rate
 * 7. 1.5x playback rate
 * 8. Clip switching (48 kHz -> 44.1 kHz -> 48 kHz)
 * 9. Delayed audio arrival (1200 ms Fetch throttle on M4A)
 * 10. Real browser tab visibility switch (hidden -> visible)
 *
 * Writes `data/blender/experimental/phase3f/phase3f_sync_audit.json`.
 */

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../..');
const DIST_DIR = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3d', 'frontend_exp', 'dist');
const P3F_DIR = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3f');
const TMP_DIR = path.join(ROOT, 'data', 'tmp', 'experimental', 'phase3f');
const OUT_JSON = path.join(P3F_DIR, 'phase3f_sync_audit.json');

const PORT = 4182;
const CDP_PORT = 9259;

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.glb': 'model/gltf-binary',
  '.m4a': 'audio/mp4',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function startServer(port) {
  const idx = fs.readFileSync(path.join(DIST_DIR, 'index.html'));
  const srv = http.createServer((req, res) => {
    const clean = decodeURIComponent((req.url || '/').split('?')[0]);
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
        res.writeHead(206, { 'Content-Type': mime, 'Content-Length': String(end - start + 1), 'Content-Range': `bytes ${start}-${end}/${st.size}`, 'Accept-Ranges': 'bytes' });
        fs.createReadStream(cand, { start, end }).pipe(res);
        return;
      }
      res.writeHead(200, { 'Content-Type': mime, 'Content-Length': String(st.size), 'Accept-Ranges': 'bytes' });
      fs.createReadStream(cand).pipe(res);
      return;
    }
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Content-Length': String(idx.length) });
    res.end(idx);
  });
  return new Promise((res, rej) => { srv.on('error', rej); srv.listen(port, '127.0.0.1', () => res(srv)); });
}

async function connectCdp(wsUrl) {
  const ws = new globalThis.WebSocket(wsUrl);
  await new Promise((res, rej) => { ws.addEventListener('open', res, { once: true }); ws.addEventListener('error', rej, { once: true }); });
  let seq = 0; const pend = new Map(); const listeners = new Map();
  ws.addEventListener('message', (ev) => {
    const m = JSON.parse(String(ev.data));
    if (m.id && pend.has(m.id)) { const h = pend.get(m.id); pend.delete(m.id); if (m.error) h.rej(m.error); else h.res(m.result); return; }
    const list = listeners.get(m.method);
    if (list) for (const fn of list) fn(m.params);
  });
  const send = (m, p = {}) => new Promise((res, rej) => { const id = ++seq; pend.set(id, { res, rej }); ws.send(JSON.stringify({ id, method: m, params: p })); });
  const on = (m, f) => { if (!listeners.has(m)) listeners.set(m, []); listeners.get(m).push(f); };
  const evalJs = async (e) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true }); if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails)); return r.result?.value; };
  await send('Runtime.enable');
  await send('Target.setDiscoverTargets', { discover: true });
  return { send, on, evalJs };
}

async function sampleWindow(cdp, phaseName, durationMs, wallStartMs, intervalMs = 100) {
  const rows = [];
  const start = Date.now();
  while (Date.now() - start < durationMs) {
    const snap = await cdp.evalJs(`(() => {
      const s = window.__PHASE3D_LAB__.getSyncMetrics();
      const st = window.__PHASE3D_LAB__.getPlaybackState();
      const a = document.querySelector('audio');
      return { s, st, rate: a?.playbackRate ?? 1, paused: a?.paused ?? true };
    })()`);
    if (snap?.s) {
      const s = snap.s;
      rows.push({
        wallS: Number(((Date.now() - wallStartMs) / 1000).toFixed(2)),
        phase: phaseName,
        state: snap.st,
        clockMode: s.clockMode,
        rate: snap.rate,
        loopCount: s.loopCount,
        masterTimeS: Number(s.masterTimeS.toFixed(4)),
        audioTimeS: Number(s.audioTimeS.toFixed(4)),
        absOffsetMs: Number((Math.abs(s.masterTimeS - s.audioTimeS) * 1000).toFixed(2)),
        lastDriftMs: s.lastDriftMs,
        meanDriftMs: s.meanDriftMs,
        maxInternalDriftMs: s.maxDriftMs,
        missedFrames: s.missedFrames,
        interruptions: s.interruptions,
      });
    }
    await sleep(intervalMs);
  }
  const activeOffsets = rows.filter((r) => r.clockMode === 'audio-pll' && !r.state.includes('paused')).map((r) => r.absOffsetMs);
  const pllDrifts = rows.filter((r) => r.clockMode === 'audio-pll').map((r) => r.lastDriftMs);
  return {
    phase: phaseName,
    samplesCount: rows.length,
    meanOffsetMs: activeOffsets.length ? Number((activeOffsets.reduce((a, b) => a + b, 0) / activeOffsets.length).toFixed(2)) : null,
    maxOffsetMs: activeOffsets.length ? Math.max(...activeOffsets) : null,
    meanPllDriftMs: pllDrifts.length ? Number((pllDrifts.reduce((a, b) => a + b, 0) / pllDrifts.length).toFixed(2)) : null,
    maxPllDriftMs: pllDrifts.length ? Math.max(...pllDrifts) : null,
    endInternalMaxMs: rows.length ? rows[rows.length - 1].maxInternalDriftMs : null,
    rows,
  };
}

async function main() {
  fs.mkdirSync(P3F_DIR, { recursive: true });
  const profDir = path.join(TMP_DIR, 'prof_sync_audit');
  fs.rmSync(profDir, { recursive: true, force: true });
  fs.mkdirSync(profDir, { recursive: true });
  const srv = await startServer(PORT);
  const proc = spawn('C:/Program Files/Google/Chrome/Application/chrome.exe', [
    '--headless=new', '--disable-gpu-sandbox', '--enable-webgl', '--ignore-gpu-blocklist',
    '--autoplay-policy=no-user-gesture-required', '--use-angle=d3d11',
    `--remote-debugging-port=${CDP_PORT}`, `--user-data-dir=${profDir}`, '--window-size=1280,720',
    '--no-first-run', '--no-default-browser-check', `http://127.0.0.1:${PORT}/studio`,
  ], { stdio: 'ignore' });

  try {
    let wsUrl = null; let pageTargetId = null;
    for (let i = 0; i < 60; i += 1) {
      try {
        const tabs = await (await fetch(`http://127.0.0.1:${CDP_PORT}/json/list`)).json();
        const p = tabs.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
        if (p) { wsUrl = p.webSocketDebuggerUrl; pageTargetId = p.id; break; }
      } catch {}
      await sleep(200);
    }
    const cdp = await connectCdp(wsUrl);
    for (let i = 0; i < 90; i += 1) {
      if (await cdp.evalJs('Boolean(window.__PHASE3D_LAB__?.ready && document.querySelector(".transport__play") && (document.querySelector("audio")?.readyState ?? 0) >= 2)')) break;
      await sleep(200);
    }

    let delayM4aMs = 0;
    cdp.on('Fetch.requestPaused', async (ev) => {
      if (delayM4aMs > 0 && ev.request.url.includes('04_srija_jathi_sequence.m4a')) await sleep(delayM4aMs);
      try { await cdp.send('Fetch.continueRequest', { requestId: ev.requestId }); } catch {}
    });
    await cdp.send('Fetch.enable', { patterns: [{ urlPattern: '*04_srija_jathi_sequence.m4a*' }] });

    const wallStart = Date.now();
    const phases = [];

    // 1. Cold Startup (0 -> 4s)
    await cdp.evalJs('document.querySelector(".transport__play")?.click()');
    phases.push(await sampleWindow(cdp, '1_startup', 4000, wallStart));

    // 2. Multi-loop wrap boundaries (14s -> covers ~3 wraps of 4.9667s)
    phases.push(await sampleWindow(cdp, '2_loop_1x', 14000, wallStart));

    // 3. Pause & Resume
    await cdp.evalJs('document.querySelector(".transport__play")?.click()');
    const pausedPhase = await sampleWindow(cdp, '3_pause_hold', 1500, wallStart);
    await cdp.evalJs('document.querySelector(".transport__play")?.click()');
    const resumedPhase = await sampleWindow(cdp, '3_resume_1x', 3500, wallStart);
    phases.push(pausedPhase, resumedPhase);

    // 4. Timeline Seeks (0.5s, 3.9s, 1.4s)
    for (const frac of [0.1, 0.78, 0.28]) {
      await cdp.evalJs(`(() => {
        const s = document.querySelector('[role="slider"]');
        const r = s.getBoundingClientRect();
        const x = r.left + r.width * ${frac};
        const y = r.top + r.height / 2;
        s.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, clientX: x, clientY: y, pointerId: 1 }));
        s.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, clientX: x, clientY: y, pointerId: 1 }));
      })()`);
      await sleep(150);
    }
    phases.push(await sampleWindow(cdp, '4_post_seek', 4000, wallStart));

    // 5. 0.5x playback rate
    await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[4]?.click()`);
    phases.push(await sampleWindow(cdp, '5_rate_0_5x', 6000, wallStart));

    // 6. 1.5x playback rate
    await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[4]?.click()`);
    phases.push(await sampleWindow(cdp, '6_rate_1_5x', 7000, wallStart));

    // Back to 1.0x
    await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[4]?.click()`);
    phases.push(await sampleWindow(cdp, '7_rate_1_0x', 5000, wallStart));

    // 8. Clip switching (02 -> 03 -> 04 with 1200ms delay)
    await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[1]?.click()`);
    await sleep(400);
    await cdp.evalJs('document.querySelector(".transport__play")?.click()');
    phases.push(await sampleWindow(cdp, '8_clip_02_switch', 6000, wallStart));

    await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[2]?.click()`);
    await sleep(400);
    await cdp.evalJs('document.querySelector(".transport__play")?.click()');
    phases.push(await sampleWindow(cdp, '8_clip_03_switch', 6000, wallStart));

    // 9. Delayed audio arrival on 44.1 kHz clip 04
    delayM4aMs = 1200;
    await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[3]?.click()`);
    await sleep(300);
    await cdp.evalJs('document.querySelector(".transport__play")?.click()');
    const delayedWin = await sampleWindow(cdp, '9_delayed_audio_clip04', 6000, wallStart);
    delayM4aMs = 0;
    phases.push(delayedWin);

    // 10. Real tab visibility change
    const created = await cdp.send('Target.createTarget', { url: 'about:blank' });
    await cdp.send('Target.activateTarget', { targetId: created.targetId });
    await sleep(3200);
    await cdp.send('Target.activateTarget', { targetId: pageTargetId });
    await cdp.send('Target.closeTarget', { targetId: created.targetId });
    phases.push(await sampleWindow(cdp, '10_visibility_recovery', 5000, wallStart));

    const summary = phases.map(({ rows, ...rest }) => rest);
    fs.writeFileSync(OUT_JSON, JSON.stringify({ schema_version: '1.0', generated_at_iso: new Date().toISOString(), summary, phases }, null, 2));
    console.log('SYNC_AUDIT_OK:', JSON.stringify(summary, null, 2));
  } finally {
    try { proc.kill('SIGKILL'); } catch {}
    await new Promise((r) => srv.close(r));
  }
}

main().catch((err) => { console.error(err); process.exit(1); });

