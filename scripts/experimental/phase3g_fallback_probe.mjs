/**
 * Focused Phase 3G fallback probe.
 *
 * Reproduces only the "V2 GLB unavailable" path: serves `frontend/dist`,
 * fails every `nritya_dancer_v2.glb` request through CDP Fetch, reloads once,
 * and records console trace + resource timings + engine state for 25 s.
 *
 * Run: node scripts/experimental/phase3g_fallback_probe.mjs
 */

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../..');
const DIST_DIR = path.join(ROOT, 'frontend', 'dist');
const TMP_DIR = path.join(ROOT, 'data', 'tmp', 'experimental', 'phase3g');
const OUT_JSON = path.join(ROOT, 'data', 'blender', 'experimental', 'phase3g', 'phase3g_fallback_probe.json');
const PORT = 8042;
const CDP_PORT = 9262;
const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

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
    const result = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true, userGesture: true });
    if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
    return result.result?.value;
  };
  await send('Runtime.enable');
  await send('Page.enable');
  await send('Network.setCacheDisabled', { cacheDisabled: true });
  return { send, on, evalJs, close: () => ws.close() };
}

async function main() {
  fs.mkdirSync(path.dirname(OUT_JSON), { recursive: true });
  const profileDir = path.join(TMP_DIR, 'fallback-probe-profile');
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

  const log = [];
  const state = [];
  let cdp = null;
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
    const startedAt = Date.now();
    cdp.on('Runtime.consoleAPICalled', (event) => {
      const text = (event.args || [])
        .map((arg) => (arg.value !== undefined ? arg.value : arg.description ?? ''))
        .join(' ');
      if (text.includes('[Phase3G-TRACE]') || text.includes('[Phase3E Fallback]')) {
        log.push({ ms: Date.now() - startedAt, type: event.type, text: String(text).slice(0, 400) });
      }
    });
    cdp.on('Runtime.exceptionThrown', (event) => {
      log.push({
        ms: Date.now() - startedAt,
        type: 'exception',
        text: String(event.exceptionDetails?.exception?.description ?? event.exceptionDetails?.text ?? '').slice(0, 600),
      });
    });

    const waitReady = async () => {
      for (let i = 0; i < 400; i += 1) {
        try {
          if (await cdp.evalJs('Boolean(window.__NATYA_PHASE3G__?.ready)')) return true;
        } catch {
          // Navigation in progress.
        }
        await sleep(100);
      }
      return false;
    };
    if (!(await waitReady())) throw new Error('Initial engine never became ready');
    log.push({ ms: Date.now() - startedAt, type: 'probe', text: 'initial ready' });

    const pausedRequests = [];
    cdp.on('Fetch.requestPaused', async (event) => {
      pausedRequests.push(event.request.url);
      try {
        await cdp.send('Fetch.failRequest', { requestId: event.requestId, errorReason: 'Failed' });
      } catch {
        // Ignore.
      }
    });
    await cdp.send('Fetch.enable', { patterns: [{ urlPattern: '*nritya_dancer_v2.glb*' }] });
    log.push({ ms: Date.now() - startedAt, type: 'probe', text: 'fetch interception enabled' });
    await cdp.send('Page.reload', { ignoreCache: true });

    for (let i = 0; i < 25; i += 1) {
      await sleep(1000);
      try {
        state.push(
          await cdp.evalJs(`(() => ({
            t: Math.round(performance.now()),
            hasApi: Boolean(window.__NATYA_PHASE3G__),
            ready: window.__NATYA_PHASE3G__?.ready ?? null,
            mode: window.__NATYA_PHASE3G__?.getActiveRigMode?.() ?? null,
            reason: window.__NATYA_PHASE3G__?.getFallbackReason?.() ?? null,
            notice: document.querySelector('.stage__notice')?.textContent?.trim() ?? null,
          }))()`),
        );
      } catch {
        state.push({ error: true });
      }
    }

    const resources = await cdp.evalJs(`performance.getEntriesByType('resource')
      .filter((entry) => entry.name.includes('.glb'))
      .map((entry) => ({
        name: entry.name,
        startTime: Math.round(entry.startTime),
        duration: Math.round(entry.duration),
        transferSize: entry.transferSize,
        decodedBodySize: entry.decodedBodySize,
        initiatorType: entry.initiatorType,
      }))`);

    fs.writeFileSync(
      OUT_JSON,
      `${JSON.stringify({ generatedAt: new Date().toISOString(), pausedRequests, log, state, resources }, null, 2)}\n`,
    );
    console.log(JSON.stringify({ pausedRequests, log, lastStates: state.slice(-3), resources }, null, 2));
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
