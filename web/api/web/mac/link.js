// GET  /api/web/mac/link -> {url, ts, fresh}: where the Mac Studio is reachable right now, if anywhere.
// POST /api/web/mac/link {url} -> the Mac's supervisor reports its current tunnel address (heartbeat).
// middleware.js reads the same blob and forwards the whole site to the Mac while the heartbeat is fresh.
import {route, json, body, blob} from '../../../server/context.js';
import {HttpError} from '../../../server/registry.js';

export const LINK_PATH = 'mac/link.json';
const TUNNEL = /^https:\/\/[a-z0-9-]{1,80}\.trycloudflare\.com$/;
const FRESH_MS = 150_000;

export const GET = route(async () => {
  try {
    const r = await blob.get(LINK_PATH, {access: 'private', useCache: false});
    const link = JSON.parse(await new Response(r.stream).text());
    return json(200, {...link, fresh: Date.now() - link.ts < FRESH_MS});
  } catch { return json(200, {url: null, ts: 0, fresh: false}); }
});

export const POST = route(async request => {
  const {url} = await body(request, 2048);
  if (url !== null && !TUNNEL.test(String(url))) throw new HttpError(400, 'Not a tunnel address');
  const link = {url, ts: url ? Date.now() : 0};
  await blob.put(LINK_PATH, JSON.stringify(link), {access: 'private', contentType: 'application/json', addRandomSuffix: false, allowOverwrite: true});
  return json(200, link);
});
