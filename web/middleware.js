// Vercel Routing Middleware (works on any plan, no framework needed).
//
// 1. HTTP Basic Auth gate for the whole deployment: user `admin`, password
//    from the STUDIO_PASS environment variable. With no STUDIO_PASS set the
//    deployment refuses every request rather than serving unprotected.
// 2. Two narrow same-origin proxies the browser needs because neither upstream
//    sends CORS headers for this origin today:
//      /flight/api/aws/{site/list,bag/list,bag/get-url}  -> presign broker (JSON only)
//      /s3/<key>?X-Amz-...                               -> arachnid-flight-bags (presigned GET/HEAD)
//    Both are edge rewrites, not functions: Vercel streams the upstream body.
//    The Basic-auth header is stripped first (S3 refuses a request that
//    carries two auth mechanisms, and the broker has no use for it).
// 3. /models/<file>.onnx -> the PRIVATE Vercel Blob store holding the WebGPU
//    model weights (proprietary). Only reachable behind the gate above; the
//    rewrite adds `Authorization: Bearer $BLOB_READ_WRITE_TOKEN` server-side, so
//    neither the token nor the store URL ever reaches the browser, and the
//    store itself answers 403 to any unauthenticated request.
// 4. Mac relay: while the Mac's supervisor keeps a fresh heartbeat in the
//    private blob mac/link.json (POST /api/web/mac/link), every other request
//    is forwarded to the Mac's tunnel, so this one address serves the full
//    desktop Studio (files, LichtFeld, Run on max). The Mac gateway checks the
//    same Basic credentials, so Authorization is passed through. When the
//    heartbeat goes stale the browser-only build is served again.
//    ?mode=web / ?mode=auto pins or releases the browser-only build (cookie).

const USER = 'admin';
const BROKER = 'https://arachnid-flight.vercel.app';
const BUCKET = 'https://arachnid-flight-bags.s3.us-east-1.amazonaws.com';
const MODEL_FILE = /^\/models\/[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.onnx$/;
const BROKER_ROUTES = new Set(['/flight/api/aws/site/list', '/flight/api/aws/bag/list', '/flight/api/aws/bag/get-url']);

export const config = {matcher: '/:path*'};

function equal(a, b) {
  const x = new TextEncoder().encode(a), y = new TextEncoder().encode(b);
  let diff = x.length ^ y.length;
  for (let i = 0; i < Math.max(x.length, y.length); i++) diff |= (x[i % (x.length || 1)] || 0) ^ (y[i % (y.length || 1)] || 0);
  return diff === 0;
}

function authorized(request) {
  const pass = process.env.STUDIO_PASS;
  if (!pass) return false;
  const header = request.headers.get('authorization') || '';
  const match = /^Basic\s+([A-Za-z0-9+/=]+)$/i.exec(header);
  if (!match) return false;
  let decoded;
  try { decoded = atob(match[1]); } catch { return false; }
  const colon = decoded.indexOf(':');
  if (colon < 0) return false;
  return Boolean(equal(decoded.slice(0, colon), USER) & equal(decoded.slice(colon + 1), pass));
}

// Store host from the read-write token (vercel_blob_rw_<storeId>_<secret>) unless MODELS_BLOB_BASE is set.
function modelsBase() {
  if (process.env.MODELS_BLOB_BASE) return process.env.MODELS_BLOB_BASE.replace(/\/$/, '');
  const store = /^vercel_blob_rw_([A-Za-z0-9]+)_/.exec(process.env.BLOB_READ_WRITE_TOKEN || '')?.[1];
  return store ? `https://${store.toLowerCase()}.private.blob.vercel-storage.com` : null;
}

function rewrite(destination, request, extra = {}) {
  const headers = new Headers();
  headers.set('x-middleware-rewrite', String(destination));
  const forwarded = new Headers(request.headers);
  forwarded.delete('authorization');
  forwarded.delete('cookie');
  const keys = [];
  for (const [key, value] of forwarded) { headers.set('x-middleware-request-' + key, value); keys.push(key); }
  for (const [key, value] of Object.entries(extra)) { headers.set('x-middleware-request-' + key, value); if (!keys.includes(key)) keys.push(key); }
  headers.set('x-middleware-override-headers', keys.join(','));
  return new Response(null, {headers});
}

const LINK_FRESH_MS = 150_000;
let linkCache = {at: 0, link: null};
async function macLink() {
  if (Date.now() - linkCache.at < 10_000) return linkCache.link;
  let link = null;
  const base = modelsBase(), token = process.env.BLOB_READ_WRITE_TOKEN;
  if (base && token) {
    try {
      const r = await fetch(`${base}/mac/link.json`, {headers: {authorization: `Bearer ${token}`}, cache: 'no-store', signal: AbortSignal.timeout(2500)});
      if (r.ok) link = await r.json();
    } catch {}
  }
  linkCache = {at: Date.now(), link};
  return link;
}

// Served at /sw.js while relaying to the Mac: removes the browser-only API shim so
// the Mac page talks to the real backend, then reloads its tabs once.
const RETIRE_SW = `self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', event => event.waitUntil((async () => {
  await self.registration.unregister();
  for (const client of await self.clients.matchAll({type: 'window'})) client.navigate(client.url);
})()));`;

const refuse = (status, error) => new Response(JSON.stringify({error}), {status, headers: {'content-type': 'application/json', 'cache-control': 'no-store'}});

export default async function middleware(request) {
  if (!authorized(request)) {
    return new Response('Authentication required', {
      status: 401,
      headers: {'WWW-Authenticate': 'Basic realm="ARACHNID Splat Studio", charset="UTF-8"', 'cache-control': 'no-store'},
    });
  }
  const url = new URL(request.url);
  const mode = url.searchParams.get('mode');
  if (url.pathname === '/' && (mode === 'web' || mode === 'auto')) {
    const cookie = mode === 'web' ? 'studio_mode=web; Path=/; Max-Age=2592000; Secure; SameSite=Lax' : 'studio_mode=; Path=/; Max-Age=0; Secure; SameSite=Lax';
    return new Response(null, {status: 302, headers: {location: '/', 'set-cookie': cookie, 'cache-control': 'no-store'}});
  }
  if (url.pathname.startsWith('/flight/')) {
    if (request.method !== 'GET' || !BROKER_ROUTES.has(url.pathname)) return refuse(404, 'Unknown broker route');
    return rewrite(BROKER + url.pathname.slice('/flight'.length) + url.search, request);
  }
  if (url.pathname.startsWith('/s3/')) {
    if (!['GET', 'HEAD'].includes(request.method)) return refuse(405, 'Read-only');
    // Only presigned object reads under sites/: no signature, no proxy.
    if (!url.pathname.startsWith('/s3/sites/') || !url.searchParams.has('X-Amz-Signature') || url.pathname.includes('..')) {
      return refuse(403, 'Presigned capture reads only');
    }
    return rewrite(BUCKET + url.pathname.slice('/s3'.length) + url.search, request);
  }
  if (url.pathname.startsWith('/models/')) {
    if (!['GET', 'HEAD'].includes(request.method)) return refuse(405, 'Read-only');
    if (!MODEL_FILE.test(url.pathname) || url.search) return refuse(404, 'Unknown model file');
    const base = modelsBase(), token = process.env.BLOB_READ_WRITE_TOKEN;
    if (!base || !token) return refuse(503, 'Model store is not configured for this deployment');
    return rewrite(base + url.pathname, request, {authorization: `Bearer ${token}`});
  }
  const pinnedWeb = /(?:^|;\s*)studio_mode=web(?:;|$)/.test(request.headers.get('cookie') || '');
  if (!pinnedWeb && !url.pathname.startsWith('/api/web/')) {
    const link = await macLink();
    if (link?.url && Date.now() - link.ts < LINK_FRESH_MS) {
      if (url.pathname === '/sw.js') return new Response(RETIRE_SW, {headers: {'content-type': 'text/javascript', 'cache-control': 'no-cache', 'service-worker-allowed': '/'}});
      return rewrite(link.url + url.pathname + url.search, request, {authorization: request.headers.get('authorization')});
    }
  }
  // Fall through to the static site (x-middleware-next).
  return new Response(null, {headers: {'x-middleware-next': '1'}});
}
