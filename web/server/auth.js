// Same HTTP Basic check as middleware.js, repeated inside every model-upload function (defence in depth: the
// middleware gates the whole deployment, but these routes write to the private model store).
import {timingSafeEqual} from 'node:crypto';

const same = (a, b) => { const x = Buffer.from(a), y = Buffer.from(b); return x.length === y.length && timingSafeEqual(x, y); };
export function authorized(request, pass = process.env.STUDIO_PASS) {
  if (!pass) return false;
  const match = /^Basic\s+([A-Za-z0-9+/=]+)$/i.exec(request.headers.get('authorization') || '');
  if (!match) return false;
  const decoded = Buffer.from(match[1], 'base64').toString('utf8'), colon = decoded.indexOf(':');
  return colon > 0 && same(decoded.slice(0, colon), 'admin') & same(decoded.slice(colon + 1), pass) ? true : false;
}
export const unauthorized = () => new Response('Authentication required', {status: 401,
  headers: {'WWW-Authenticate': 'Basic realm="ARACHNID Splat Studio", charset="UTF-8"', 'cache-control': 'no-store'}});
