// Local preview of the web build (127.0.0.1 only, no password): serves
// web/public and mirrors the two middleware.js proxies (/flight -> presign
// broker JSON, /s3 -> presigned bucket reads with Range passthrough) so the
// same service worker runs against real S3 without deploying.
//   node web/build.mjs && node web/dev-server.mjs [port]
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import {Readable} from 'node:stream';
import {fileURLToPath} from 'node:url';

const PUBLIC = path.join(path.dirname(fileURLToPath(import.meta.url)), 'public');
const PORT = Number(process.argv[2] || process.env.PORT || 8811);
const BROKER = 'https://arachnid-flight.vercel.app', BUCKET = 'https://arachnid-flight-bags.s3.us-east-1.amazonaws.com';
const BROKER_ROUTES = new Set(['/flight/api/aws/site/list', '/flight/api/aws/bag/list', '/flight/api/aws/bag/get-url']);
const TYPES = {'.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.map': 'application/json', '.ttf': 'font/ttf', '.png': 'image/png', '.svg': 'image/svg+xml'};

async function proxy(req, res, target) {
  const headers = {};
  for (const name of ['range', 'accept', 'if-none-match']) if (req.headers[name]) headers[name] = req.headers[name];
  const upstream = await fetch(target, {method: req.method, headers});
  const out = {};
  for (const name of ['content-type', 'content-length', 'content-range', 'accept-ranges', 'etag', 'last-modified']) { const v = upstream.headers.get(name); if (v) out[name] = v; }
  res.writeHead(upstream.status, out);
  if (!upstream.body || req.method === 'HEAD') return res.end();
  Readable.fromWeb(upstream.body).on('error', () => res.destroy()).pipe(res);
}

http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, 'http://127.0.0.1');
    if (url.pathname.startsWith('/flight/')) {
      if (!BROKER_ROUTES.has(url.pathname)) { res.writeHead(404); return res.end(); }
      return await proxy(req, res, BROKER + url.pathname.slice(7) + url.search);
    }
    if (url.pathname.startsWith('/s3/')) {
      if (!url.pathname.startsWith('/s3/sites/') || !url.searchParams.has('X-Amz-Signature')) { res.writeHead(403); return res.end(); }
      return await proxy(req, res, BUCKET + url.pathname.slice(3) + url.search);
    }
    // /models/* mirrors the private Blob route from a local folder (never deployed; 127.0.0.1 only).
    if (url.pathname.startsWith('/models/')) {
      const name = url.pathname.slice(8), file = path.join(process.env.MODELS_DIR || '/Users/ben/work/studio-webgpu-models', name);
      if (!/^[A-Za-z0-9][A-Za-z0-9._-]*\.onnx$/.test(name) || !fs.existsSync(file)) { res.writeHead(404); return res.end(); }
      res.writeHead(200, {'Content-Type': 'application/octet-stream', 'Content-Length': fs.statSync(file).size});
      return fs.createReadStream(file).pipe(res);
    }
    const rel = decodeURIComponent(url.pathname === '/' ? 'index.html' : url.pathname.slice(1));
    const full = path.resolve(PUBLIC, rel);
    if (!full.startsWith(PUBLIC + path.sep) || !fs.existsSync(full) || !fs.statSync(full).isFile()) { res.writeHead(404, {'Content-Type': 'application/json'}); return res.end('{"error":"File not found"}'); }
    res.writeHead(200, {'Content-Type': TYPES[path.extname(full)] || 'application/octet-stream', 'Cache-Control': 'no-cache'});
    fs.createReadStream(full).pipe(res);
  } catch (error) { if (!res.headersSent) res.writeHead(502, {'Content-Type': 'application/json'}); res.end(JSON.stringify({error: error.message})); }
}).listen(PORT, '127.0.0.1', () => console.log(`web build preview: http://127.0.0.1:${PORT} (pid ${process.pid})`));
