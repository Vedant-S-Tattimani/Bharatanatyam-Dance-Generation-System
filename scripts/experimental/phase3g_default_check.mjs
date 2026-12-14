/**
 * Phase 3G default-path check (`VITE_NRITYA_CHARACTER_V2=false` build).
 *
 * Verifies the shipped default build is byte-for-byte the legacy behavior:
 * no V2 chunk, no diagnostics global, no clip/pose controls, legacy 3D canvas
 * ready, no console errors/exceptions. Captures one desktop screenshot.
 *
 * Run: node scripts/experimental/phase3g_default_check.mjs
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
const OUT_JSON = path.join(OUT_DIR, 'phase3g_default_path.json');
const SHOT = path.join(OUT_DIR, 'screenshots', '17_default_flag_false.png');
const TMP_DIR = path.join(ROOT, 'data', 'tmp', 'experimental', 'phase3g', 'default-profile');
const PORT = 8043;
const CDP_PORT = 9263;
const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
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
    const result = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
    return result.result?.value;
  };
  await send('Runtime.enable');
  await send('Page.enable');
  await send('Network.setCacheDisabled', { cacheDisabled: true });
  return { send, on, evalJs, close: () => ws.close() };
}

async function main() {
  fs.mkdirSync(path.dirname(SHOT), { recursive: true });
  fs.rmSync(TMP_DIR, { recursive: true, force: true });
  fs.mkdirSync(TMP_DIR, { recursive: true });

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
    `http://127.0.0.1:${PORT}/studio`,
  ], { stdio: 'ignore' });

  const errors = [];
  const warnings = [];
  const exceptions = [];
  let cdp = null;
  const result = { generatedAt: new Date().toISOString(), checks: {}, resources: [], errors, warnings, exceptions };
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
      if (event.type === 'error') errors.push(text);
      else if (event.type === 'warning') warnings.push(text);
    });
    cdp.on('Runtime.exceptionThrown', (event) => {
      exceptions.push(String(event.exceptionDetails?.exception?.description ?? event.exceptionDetails?.text ?? ''));
    });

    let ready = false;
    for (let i = 0; i < 400; i += 1) {
      try {
        ready = await cdp.evalJs(`Boolean(document.querySelector('.stage__scene canvas') && !document.querySelector('.stage__loading'))`);
        if (ready) break;
      } catch {
        // Navigation in progress.
      }
      await sleep(100);
    }
    await sleep(1200);

    result.checks = await cdp.evalJs(`(() => ({
      ready: ${ready},
      canvasCount: document.querySelectorAll('.stage__scene canvas').length,
      sequenceBar: Boolean(document.querySelector('.studio-bar__sequence-bar')),
      sequencePills: document.querySelectorAll('.studio-seq-pill').length,
      poseSelect: Boolean(document.querySelector('.studio-pose-select')),
      stageNotice: document.querySelector('.stage__notice')?.textContent?.trim() ?? null,
      diagnosticsGlobal: Boolean(window.__NATYA_PHASE3G__),
      auditGlobal: Boolean(window.__NATYA_PHASE3G_AUDIT__),
      viewport: document.querySelector('.stage__viewport')?.getBoundingClientRect().toJSON() ?? null,
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
    }))()`);
    result.resources = await cdp.evalJs(`performance.getEntriesByType('resource')
      .map((entry) => entry.name.split('/').pop())
      .filter((name) => name.endsWith('.js') || name.endsWith('.glb'))`);
    result.checks.pass = {
      legacyReady: result.checks.ready === true && result.checks.canvasCount === 1,
      noV2Controls: result.checks.sequenceBar === false && result.checks.sequencePills === 0 && result.checks.poseSelect === false,
      noV2Diagnostics: result.checks.diagnosticsGlobal === false && result.checks.auditGlobal === false,
      loadedLegacyChunk: result.resources.some((name) => name.startsWith('dancer3d-')),
      noV2Chunk: result.resources.every((name) => !name.startsWith('dancer3dV2-')),
      noHorizontalOverflow: result.checks.scrollWidth <= result.checks.innerWidth + 1,
      noConsoleErrors: errors.length === 0,
      noExceptions: exceptions.length === 0,
    };

    const { data } = await cdp.send('Page.captureScreenshot', { format: 'png', fromSurface: true });
    fs.writeFileSync(SHOT, Buffer.from(data, 'base64'));
    fs.writeFileSync(OUT_JSON, `${JSON.stringify(result, null, 2)}\n`);
    console.log(JSON.stringify(result, null, 2));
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
