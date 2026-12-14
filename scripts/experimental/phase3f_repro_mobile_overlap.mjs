/**
 * Phase 3F Part B Step 1: Reproduce sticky mobile transport overlap on baseline Phase 3E dist/.
 * Measures bounding-box overlap between .stage__viewport and .studio-mobile__transport
 * at initial scrollY=0 and captures BEFORE screenshots into data/blender/experimental/phase3f/before/.
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../..');
const DIST_DIR = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3d', 'frontend_exp', 'dist');
const OUT_DIR = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3f', 'before');
const TMP_PROF = path.join(ROOT, 'data', 'tmp', 'experimental', 'phase3f', 'prof_repro');

const PORT = 4180;
const CDP_PORT = 9256;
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

function startServer() {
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
      res.writeHead(200, { 'Content-Type': MIME[path.extname(cand).toLowerCase()] || 'application/octet-stream', 'Content-Length': st.size, 'Accept-Ranges': 'bytes' });
      fs.createReadStream(cand).pipe(res);
      return;
    }
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Content-Length': idx.length });
    res.end(idx);
  });
  return new Promise((r, j) => { srv.on('error', j); srv.listen(PORT, '127.0.0.1', () => r(srv)); });
}

async function main() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  fs.rmSync(TMP_PROF, { recursive: true, force: true });
  fs.mkdirSync(TMP_PROF, { recursive: true });
  const srv = await startServer();
  const proc = spawn('C:/Program Files/Google/Chrome/Application/chrome.exe', [
    '--headless=new', '--disable-gpu-sandbox', '--enable-webgl', '--ignore-gpu-blocklist',
    '--use-angle=d3d11', `--remote-debugging-port=${CDP_PORT}`, `--user-data-dir=${TMP_PROF}`,
    '--window-size=390,844', '--no-first-run', '--no-default-browser-check', `http://127.0.0.1:${PORT}/studio`,
  ], { stdio: 'ignore' });
  try {
    let wsUrl = null;
    for (let i = 0; i < 45; i += 1) {
      try {
        const tabs = await (await fetch(`http://127.0.0.1:${CDP_PORT}/json/list`)).json();
        const p = tabs.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
        if (p) { wsUrl = p.webSocketDebuggerUrl; break; }
      } catch {}
      await sleep(200);
    }
    const ws = new globalThis.WebSocket(wsUrl);
    await new Promise((res, rej) => { ws.addEventListener('open', res, { once: true }); ws.addEventListener('error', rej, { once: true }); });
    let seq = 0; const pend = new Map();
    const send = (m, p = {}) => new Promise((res, rej) => { const id = ++seq; pend.set(id, { res, rej }); ws.send(JSON.stringify({ id, method: m, params: p })); });
    ws.addEventListener('message', (ev) => { const m = JSON.parse(ev.data); if (m.id && pend.has(m.id)) { const h = pend.get(m.id); pend.delete(m.id); if (m.error) h.rej(m.error); else h.res(m.result); } });
    const ev = (e) => send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true }).then((r) => r.result?.value);
    await send('Runtime.enable');
    await send('Page.enable');
    for (let i = 0; i < 60; i += 1) {
      if (await ev('Boolean(window.__PHASE3D_LAB__?.ready && document.querySelector(".transport__play"))')) break;
      await sleep(200);
    }
    await ev('window.__PHASE3D_LAB__.setClipTime(2.46, { beatPulse: 0.45, clockS: 2.46 })');
    const report = [];
    for (const [w, h, mobile] of [[360, 800, true], [390, 844, true], [393, 852, true], [430, 932, true]]) {
      await send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 2, mobile });
      await sleep(260);
      await ev('window.scrollTo(0, 0); window.__PHASE3D_LAB__.setClipTime(2.46, { beatPulse: 0.45, clockS: 2.46 });');
      await sleep(160);
      const metrics = await ev(`(() => {
        const vp = document.querySelector('.stage__viewport')?.getBoundingClientRect();
        const tr = document.querySelector('.studio-mobile__transport')?.getBoundingClientRect();
        const bot = document.querySelector('.stage__bottom')?.getBoundingClientRect();
        const overlapPx = vp && tr ? Math.max(0, Math.min(vp.bottom, tr.bottom) - Math.max(vp.top, tr.top)) : 0;
        const overlapPct = vp && overlapPx > 0 ? Number(((overlapPx * 100) / vp.height).toFixed(1)) : 0;
        return {
          viewport: '${w}x${h}',
          scrollWidth: document.documentElement.scrollWidth,
          innerWidth: window.innerWidth,
          vpBox: vp ? { top: Math.round(vp.top), bottom: Math.round(vp.bottom), height: Math.round(vp.height) } : null,
          transportBox: tr ? { top: Math.round(tr.top), bottom: Math.round(tr.bottom), height: Math.round(tr.height), position: getComputedStyle(document.querySelector('.studio-mobile__transport')).position } : null,
          stageBottomOccluded: Boolean(bot && tr && bot.bottom > tr.top + 1),
          overlapPx: Math.round(overlapPx),
          overlapPct,
        };
      })()`);
      const { data } = await send('Page.captureScreenshot', { format: 'png' });
      const shot = path.join(OUT_DIR, `before_${w}x${h}.png`);
      fs.writeFileSync(shot, Buffer.from(data, 'base64'));
      report.push({ ...metrics, screenshot: path.relative(ROOT, shot) });
    }
    fs.writeFileSync(path.join(OUT_DIR, 'before_overlap_metrics.json'), JSON.stringify(report, null, 2));
    console.log('MOBILE_BEFORE_REPRO:', JSON.stringify(report, null, 2));
  } finally {
    try { proc.kill('SIGKILL'); } catch {}
    await new Promise((r) => srv.close(r));
  }
}

main().catch((err) => { console.error(err); process.exit(1); });

