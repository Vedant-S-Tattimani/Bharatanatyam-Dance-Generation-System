/**
 * Phase 3E Part D: Continuous >= 10-Minute (615s) Live Chrome Audio-Video Synchronization Soak Test.
 *
 * Tests all 4 Phase 3C.2 Bharatanatyam clips under real Chromium HTMLAudioElement playback with:
 * - HTTP Byte-Range streaming + --autoplay-policy=no-user-gesture-required
 * - Continuous multi-loop playback (>120 loops across all 4 sequences)
 * - Pause & resume, timeline seeks, playback-rate shifts (0.5x / 1.0x / 1.5x)
 * - Clip switching across 48kHz (clips 01-03) and 44.1kHz (clip 04) streams
 * - Real browser tab visibility change (hidden -> visible via CDP Target switching)
 * - Delayed audio arrival (1200ms Fetch throttle on .m4a load)
 *
 * Usage:
 *   node "D:\dance clone\scripts\experimental\phase3e_long_sync_test.mjs"
 */

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../..');
const DIST_DIR = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3d', 'frontend_exp', 'dist');
const P3E_DIR = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3e');
const TMP_DIR = path.join(ROOT, 'data', 'tmp', 'experimental', 'phase3e');
const OUT_SYNC = path.join(P3E_DIR, 'phase3e_long_sync_10min.json');

const PORT = 4178;
const CDP_PORT = 9252;
const TARGET_DURATION_MS = 615_000; // > 10 minutes continuous run
const SAMPLE_INTERVAL_MS = 500;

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
        const [s, e] = range.slice(6).split('-');
        const start = s ? Number.parseInt(s, 10) : 0;
        const end = e ? Math.min(stat.size - 1, Number.parseInt(e, 10)) : stat.size - 1;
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
  const listeners = new Map();
  const consoleErrors = [];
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
      if (msg.method === 'Runtime.consoleAPICalled' && msg.params?.type === 'error') {
        consoleErrors.push((msg.params.args || []).map((a) => a.value ?? a.description ?? '').join(' '));
      }
      const list = listeners.get(msg.method);
      if (list) for (const fn of list) fn(msg.params);
    }
  });
  const send = (method, params = {}) =>
    new Promise((res, rej) => {
      const id = ++idSeq;
      pending.set(id, { res, rej });
      ws.send(JSON.stringify({ id, method, params }));
    });
  const on = (method, fn) => {
    if (!listeners.has(method)) listeners.set(method, []);
    listeners.get(method).push(fn);
  };
  const evalJs = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
    return r.result?.value;
  };
  await send('Runtime.enable');
  await send('Target.setDiscoverTargets', { discover: true });
  return { ws, send, on, evalJs, consoleErrors };
}

function parseLabelSeconds(label) {
  const m = String(label || '').match(/^(\d+):(\d+(?:\.\d+)?)$/);
  if (!m) return null;
  return Number.parseInt(m[1], 10) * 60 + Number.parseFloat(m[2]);
}

async function main() {
  fs.mkdirSync(P3E_DIR, { recursive: true });
  const profDir = path.join(TMP_DIR, 'prof_long_sync');
  fs.rmSync(profDir, { recursive: true, force: true });
  fs.mkdirSync(profDir, { recursive: true });

  const srv = await startRangeDistServer(PORT);
  const url = `http://127.0.0.1:${PORT}/studio`;

  const proc = spawn(
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    [
      '--headless=new',
      '--disable-gpu-sandbox',
      '--enable-webgl',
      '--ignore-gpu-blocklist',
      '--enable-precise-memory-info',
      '--autoplay-policy=no-user-gesture-required',
      '--use-angle=d3d11',
      `--remote-debugging-port=${CDP_PORT}`,
      `--user-data-dir=${profDir}`,
      '--window-size=1280,720',
      '--no-first-run',
      '--no-default-browser-check',
      url,
    ],
    { stdio: 'ignore' },
  );

  try {
    let pageTargetId = null;
    let wsUrl = null;
    for (let i = 0; i < 60; i += 1) {
      try {
        const tabs = await (await fetch(`http://127.0.0.1:${CDP_PORT}/json/list`)).json();
        const page = tabs.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
        if (page) {
          pageTargetId = page.id;
          wsUrl = page.webSocketDebuggerUrl;
          break;
        }
      } catch {}
      await sleep(200);
    }
    if (!wsUrl) throw new Error('Chrome CDP timeout in long sync test');
    const cdp = await connectCdp(wsUrl);

    for (let i = 0; i < 120; i += 1) {
      const ok = await cdp.evalJs(`Boolean(
        window.__PHASE3D_LAB__ &&
        window.__PHASE3D_LAB__.ready &&
        document.querySelector('.transport__play') &&
        (document.querySelector('audio')?.readyState ?? 0) >= 2
      )`);
      if (ok) break;
      await sleep(200);
    }

    // Configure CDP Fetch delay hook for clip 04 delayed audio scenario
    let delayAudioMs = 0;
    cdp.on('Fetch.requestPaused', async (ev) => {
      if (delayAudioMs > 0 && ev.request.url.includes('04_srija_jathi_sequence.m4a')) {
        await sleep(delayAudioMs);
      }
      try {
        await cdp.send('Fetch.continueRequest', { requestId: ev.requestId });
      } catch {}
    });
    await cdp.send('Fetch.enable', { patterns: [{ urlPattern: '*04_srija_jathi_sequence.m4a*' }] });

    // Start playing Clip 01 and verify it enters active playback
    await cdp.evalJs(`(() => {
      document.querySelector('.transport__play')?.click();
    })()`);
    await sleep(300);
    const bootState = await cdp.evalJs('window.__PHASE3D_LAB__.getPlaybackState()');
    if (bootState !== 'playing') {
      await cdp.evalJs(`document.querySelector('.transport__play')?.click()`);
      await sleep(250);
    }

    const events = [];
    const perClip = {
      '01_nattadavu_araimandi': { samples: 0, driftSumMs: 0, maxDriftMs: 0, loops: 0, pausesResumes: 0, seeks: 0, lastMissed: 0, interruptions: 0, audioErrors: 0 },
      '02_kudithu_mettu': { samples: 0, driftSumMs: 0, maxDriftMs: 0, loops: 0, rateChanges: 0, lastMissed: 0, interruptions: 0, audioErrors: 0 },
      '03_thaiyathaihi_combined': { samples: 0, driftSumMs: 0, maxDriftMs: 0, loops: 0, tabSwitches: 0, lastMissed: 0, interruptions: 0, audioErrors: 0 },
      '04_srija_jathi_sequence': { samples: 0, driftSumMs: 0, maxDriftMs: 0, loops: 0, delayedAudioLoadMs: 1200, lastMissed: 0, interruptions: 0, audioErrors: 0 },
    };
    const perMinuteTrace = [];

    let currentClip = '01_nattadavu_araimandi';
    const wallStart = Date.now();
    let stepPauseDone = false;
    let stepSeekDone = false;
    let stepSwitch2Done = false;
    let stepRateHalfDone = false;
    let stepRateFastDone = false;
    let stepRateNormDone = false;
    let stepSwitch3Done = false;
    let stepVisDone = false;
    let stepSwitch4DelayedDone = false;
    let blankTargetId = null;
    let lastMinuteMark = -1;

    while (Date.now() - wallStart < TARGET_DURATION_MS) {
      const elapsedS = (Date.now() - wallStart) / 1000;

      // Scheduled realistic operator actions over the 10m 15s test
      if (!stepPauseDone && elapsedS >= 45) {
        stepPauseDone = true;
        await cdp.evalJs('document.querySelector(".transport__play")?.click()');
        await sleep(1500);
        const pausedState = await cdp.evalJs('window.__PHASE3D_LAB__.getPlaybackState()');
        await cdp.evalJs('document.querySelector(".transport__play")?.click()');
        await sleep(250);
        const resumedState = await cdp.evalJs('window.__PHASE3D_LAB__.getPlaybackState()');
        perClip[currentClip].pausesResumes += 1;
        events.push({ atS: Number(elapsedS.toFixed(1)), type: 'pause_resume', pausedState, resumedState });
      }

      if (!stepSeekDone && elapsedS >= 90) {
        stepSeekDone = true;
        for (const frac of [0.25, 0.78, 0.12]) {
          await cdp.evalJs(`(() => {
            const s = document.querySelector('[role="slider"]');
            if (!s) return;
            const r = s.getBoundingClientRect();
            const x = r.left + r.width * ${frac};
            const y = r.top + r.height / 2;
            s.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, clientX: x, clientY: y, pointerId: 1 }));
            s.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, clientX: x, clientY: y, pointerId: 1 }));
          })()`);
          await sleep(600);
        }
        const postSeek = await cdp.evalJs('window.__PHASE3D_LAB__.getSyncMetrics()');
        perClip[currentClip].seeks += 3;
        events.push({ atS: Number(elapsedS.toFixed(1)), type: 'seek_sequence', masterTimeS: postSeek?.masterTimeS, audioTimeS: postSeek?.audioTimeS });
      }

      if (!stepSwitch2Done && elapsedS >= 130) {
        stepSwitch2Done = true;
        currentClip = '02_kudithu_mettu';
        await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[1]?.click()`);
        await sleep(450);
        await cdp.evalJs('document.querySelector(".transport__play")?.click()');
        events.push({ atS: Number(elapsedS.toFixed(1)), type: 'switch_clip', clip: currentClip });
      }

      if (!stepRateHalfDone && elapsedS >= 165) {
        stepRateHalfDone = true;
        await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[4]?.click()`);
        perClip[currentClip].rateChanges += 1;
        const rateLabel = await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[4]?.textContent`);
        events.push({ atS: Number(elapsedS.toFixed(1)), type: 'rate_change', rateLabel });
      }

      if (!stepRateFastDone && elapsedS >= 185) {
        stepRateFastDone = true;
        await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[4]?.click()`);
        perClip[currentClip].rateChanges += 1;
        const rateLabel = await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[4]?.textContent`);
        events.push({ atS: Number(elapsedS.toFixed(1)), type: 'rate_change', rateLabel });
      }

      if (!stepRateNormDone && elapsedS >= 205) {
        stepRateNormDone = true;
        await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[4]?.click()`);
        perClip[currentClip].rateChanges += 1;
        const rateLabel = await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[4]?.textContent`);
        events.push({ atS: Number(elapsedS.toFixed(1)), type: 'rate_change', rateLabel });
      }

      if (!stepSwitch3Done && elapsedS >= 260) {
        stepSwitch3Done = true;
        currentClip = '03_thaiyathaihi_combined';
        await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[2]?.click()`);
        await sleep(450);
        await cdp.evalJs('document.querySelector(".transport__play")?.click()');
        events.push({ atS: Number(elapsedS.toFixed(1)), type: 'switch_clip', clip: currentClip });
      }

      if (!stepVisDone && elapsedS >= 305) {
        stepVisDone = true;
        const created = await cdp.send('Target.createTarget', { url: 'about:blank' });
        blankTargetId = created.targetId;
        await cdp.send('Target.activateTarget', { targetId: blankTargetId });
        await sleep(3200);
        await cdp.send('Target.activateTarget', { targetId: pageTargetId });
        await cdp.send('Target.closeTarget', { targetId: blankTargetId });
        blankTargetId = null;
        await sleep(400);
        const visPost = await cdp.evalJs('window.__PHASE3D_LAB__.getSyncMetrics()');
        perClip[currentClip].tabSwitches += 1;
        events.push({ atS: Number(elapsedS.toFixed(1)), type: 'visibility_hidden_visible_3s', syncAfter: visPost });
      }

      if (!stepSwitch4DelayedDone && elapsedS >= 390) {
        stepSwitch4DelayedDone = true;
        currentClip = '04_srija_jathi_sequence';
        delayAudioMs = 1200;
        await cdp.evalJs(`document.querySelectorAll('.studio-bar__sequence-bar .studio-seq-pill')[3]?.click()`);
        await sleep(450);
        await cdp.evalJs('document.querySelector(".transport__play")?.click()');
        const duringDelay = await cdp.evalJs('window.__PHASE3D_LAB__.getSyncMetrics()');
        await sleep(1400);
        delayAudioMs = 0;
        const afterDelay = await cdp.evalJs('window.__PHASE3D_LAB__.getSyncMetrics()');
        events.push({ atS: Number(elapsedS.toFixed(1)), type: 'delayed_audio_switch_clip4', duringDelay, afterDelay });
      }

      // Sample live sync telemetry
      const snap = await cdp.evalJs(`(() => {
        const lab = window.__PHASE3D_LAB__;
        const sync = lab.getSyncMetrics();
        const perf = lab.getPerfSnapshot();
        const audio = document.querySelector('audio');
        const timeLabel = document.querySelector('.stage__time')?.textContent || '';
        return {
          sync,
          state: lab.getPlaybackState(),
          perf,
          audioPaused: audio?.paused ?? null,
          audioReadyState: audio?.readyState ?? null,
          audioRate: audio?.playbackRate ?? null,
          timeLabel,
        };
      })()`);

      if (snap?.sync) {
        const s = snap.sync;
        const st = perClip[currentClip];
        st.samples += 1;
        st.loops = Math.max(st.loops, s.loopCount);
        st.lastMissed = Math.max(st.lastMissed, s.missedFrames);
        st.interruptions = Math.max(st.interruptions, s.interruptions);
        st.audioErrors = Math.max(st.audioErrors, s.audioErrors);
        if (s.clockMode === 'audio-pll') {
          st.driftSumMs += s.lastDriftMs;
          st.maxDriftMs = Math.max(st.maxDriftMs, s.lastDriftMs);
        }

        const minBucket = Math.floor(elapsedS / 60);
        if (minBucket > lastMinuteMark) {
          lastMinuteMark = minBucket;
          const labelS = parseLabelSeconds(snap.timeLabel);
          perMinuteTrace.push({
            minute: minBucket,
            elapsedS: Number(elapsedS.toFixed(1)),
            clip: currentClip,
            state: snap.state,
            clockMode: s.clockMode,
            loopCount: s.loopCount,
            masterTimeS: Number(s.masterTimeS.toFixed(3)),
            audioTimeS: Number(s.audioTimeS.toFixed(3)),
            stageLabelS: labelS,
            lastDriftMs: Number(s.lastDriftMs.toFixed(2)),
            meanDriftMs: Number(s.meanDriftMs.toFixed(2)),
            maxDriftMs: Number(s.maxDriftMs.toFixed(2)),
            missedFrames: s.missedFrames,
            interruptions: s.interruptions,
            audioErrors: s.audioErrors,
            jsHeapMB: snap.perf.jsHeapMB,
            nanTransforms: snap.perf.nanTransformCount,
          });
          console.log(`[sync soak t=${Math.round(elapsedS)}s/${TARGET_DURATION_MS / 1000}s clip=${currentClip}] mode=${s.clockMode} drift=${s.lastDriftMs.toFixed(2)}ms max=${s.maxDriftMs.toFixed(2)}ms loops=${s.loopCount} heap=${snap.perf.jsHeapMB}MB`);
        }
      }

      await sleep(SAMPLE_INTERVAL_MS);
    }

    const totalWallS = Number(((Date.now() - wallStart) / 1000).toFixed(2));
    const clipSummary = {};
    let overallSamples = 0;
    let overallDriftSum = 0;
    let overallMaxDrift = 0;
    let totalMissed = 0;
    let totalInterruptions = 0;
    let totalAudioErrors = 0;
    let totalLoops = 0;

    for (const [cid, st] of Object.entries(perClip)) {
      const meanDriftMs = st.samples > 0 ? Number((st.driftSumMs / st.samples).toFixed(3)) : 0;
      clipSummary[cid] = {
        ...st,
        meanDriftMs,
        maxDriftMs: Number(st.maxDriftMs.toFixed(3)),
      };
      overallSamples += st.samples;
      overallDriftSum += st.driftSumMs;
      overallMaxDrift = Math.max(overallMaxDrift, st.maxDriftMs);
      totalMissed += st.lastMissed;
      totalInterruptions += st.interruptions;
      totalAudioErrors += st.audioErrors;
      totalLoops += st.loops;
    }

    const report = {
      schema_version: '1.0',
      generated_at_iso: new Date().toISOString(),
      totalDurationS: totalWallS,
      totalLoopsAcrossClips: totalLoops,
      overallSamples,
      overallMeanDriftMs: overallSamples > 0 ? Number((overallDriftSum / overallSamples).toFixed(3)) : 0,
      overallMaxDriftMs: Number(overallMaxDrift.toFixed(3)),
      totalMissedFrames: totalMissed,
      totalInterruptions,
      totalAudioLoadingFailures: totalAudioErrors,
      consoleErrorCount: cdp.consoleErrors.length,
      perClipSummary: clipSummary,
      events,
      perMinuteTrace,
    };

    fs.writeFileSync(OUT_SYNC, JSON.stringify(report, null, 2), 'utf-8');
    console.log('LONG_SYNC_DONE:', JSON.stringify({
      totalDurationS: report.totalDurationS,
      totalLoops: report.totalLoopsAcrossClips,
      overallMeanDriftMs: report.overallMeanDriftMs,
      overallMaxDriftMs: report.overallMaxDriftMs,
      totalMissedFrames: report.totalMissedFrames,
      totalInterruptions: report.totalInterruptions,
      totalAudioLoadingFailures: report.totalAudioLoadingFailures,
      consoleErrorCount: report.consoleErrorCount,
    }, null, 2));
  } finally {
    try { proc.kill('SIGKILL'); } catch {}
    await new Promise((r) => srv.close(r));
  }
}

main().catch((err) => { console.error(err); process.exit(1); });

