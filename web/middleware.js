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

const USER = 'admin';
const BROKER = 'https://arachnid-flight.vercel.app';
const BUCKET = 'https://arachnid-flight-bags.s3.us-east-1.amazonaws.com';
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

function rewrite(destination, request) {
  const headers = new Headers();
  headers.set('x-middleware-rewrite', String(destination));
  const forwarded = new Headers(request.headers);
  forwarded.delete('authorization');
  forwarded.delete('cookie');
  const keys = [];
  for (const [key, value] of forwarded) { headers.set('x-middleware-request-' + key, value); keys.push(key); }
  headers.set('x-middleware-override-headers', keys.join(','));
  return new Response(null, {headers});
}

const refuse = (status, error) => new Response(JSON.stringify({error}), {status, headers: {'content-type': 'application/json', 'cache-control': 'no-store'}});

export default function middleware(request) {
  if (!authorized(request)) {
    return new Response('Authentication required', {
      status: 401,
      headers: {'WWW-Authenticate': 'Basic realm="ARACHNID Splat Studio", charset="UTF-8"', 'cache-control': 'no-store'},
    });
  }
  const url = new URL(request.url);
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
  // Fall through to the static site (x-middleware-next).
  return new Response(null, {headers: {'x-middleware-next': '1'}});
}
