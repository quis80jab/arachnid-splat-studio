// S3 data path for the web build. No bytes are copied to disk: every read is
// an HTTP Range request against a presigned URL from the flight presign broker.
//
// The browser cannot reach either upstream directly today:
//   - the broker (arachnid-flight.vercel.app/api/aws/*) sends no CORS headers;
//   - the bucket's CORS rule only allows https://arachnid-flight.vercel.app and
//     exposes only ETag (Range reads need Content-Range exposed).
// So both go through same-origin edge rewrites defined in middleware.js:
//   /flight/api/aws/...  -> broker        /s3/<key>?X-Amz-...  -> bucket
// If the bucket CORS rule is later extended to this origin (with Range allowed
// and Content-Range exposed), `transport()` detects it and reads S3 directly.

export const BROKER_BASE = `${self.location.origin}/flight`;
const BUCKET_ORIGIN = 'https://arachnid-flight-bags.s3.us-east-1.amazonaws.com';
const signed = new Map();
let direct = null; // null = unknown, true/false after the first probe

export function parseS3Id(id) {
  const parts = String(id || '').split('/');
  if (parts.length !== 3 || !parts.every(p => /^[A-Za-z0-9_.-]+$/.test(p) && p !== '..')) throw Object.assign(new Error('Invalid S3 capture id'), {statusCode: 400});
  const [siteId, scanId, part] = parts;
  return {siteId, scanId, part};
}

export async function presign(s3Id, {fresh = false} = {}) {
  const cached = signed.get(s3Id);
  if (!fresh && cached && cached.expiresAt > Date.now()) return cached.url;
  const {siteId, scanId, part} = parseS3Id(s3Id);
  const query = new URLSearchParams({site_id: siteId, scan_id: scanId, part});
  const response = await fetch(`${BROKER_BASE}/api/aws/bag/get-url?${query}`, {headers: {Accept: 'application/json'}});
  let body = null;
  try { body = await response.json(); } catch {}
  if (!response.ok || !body?.ok || typeof body.url !== 'string') {
    throw Object.assign(new Error(`S3 presign broker refused ${s3Id}: ${body?.error || 'HTTP ' + response.status}`), {statusCode: 502});
  }
  if (!body.url.startsWith(BUCKET_ORIGIN + '/')) throw Object.assign(new Error('Presigned URL is not on the capture bucket'), {statusCode: 502});
  const ttl = Math.max(60, Math.min(Number(body.expires_in_s) || 600, 3600) - 60) * 1000;
  signed.set(s3Id, {url: body.url, expiresAt: Date.now() + ttl});
  return body.url;
}

const proxied = url => '/s3' + url.slice(BUCKET_ORIGIN.length);

async function transport(url) {
  if (direct !== null) return direct;
  try {
    const r = await fetch(url, {headers: {Range: 'bytes=0-0'}, mode: 'cors', credentials: 'omit', cache: 'no-store'});
    direct = r.status === 206 && !!r.headers.get('content-range');
    try { r.body?.cancel(); } catch {}
  } catch { direct = false; }
  return direct;
}

/** Raw ranged fetch (Range header passed through verbatim, or none). Retries
 * once with a fresh signature when S3 answers 403 (an expired presign).
 * cache: 'no-store' matters: every Range read of one capture shares one URL, and
 * Chrome's HTTP-cache lock serialises concurrent requests for the same URL
 * (measured: 24 parallel 5 KiB reads took 9.6 s in series vs 0.9 s with no-store). */
export async function rangeFetch(s3Id, range, {signal, method = 'GET'} = {}) {
  for (let attempt = 0; attempt < 2; attempt++) {
    const url = await presign(s3Id, {fresh: attempt > 0});
    const viaDirect = await transport(url);
    const headers = range ? {Range: range} : {};
    const response = viaDirect
      ? await fetch(url, {method, headers, signal, mode: 'cors', credentials: 'omit', cache: 'no-store'})
      : await fetch(proxied(url), {method, headers, signal, cache: 'no-store'});
    if (response.status === 403 && attempt === 0) { try { response.body?.cancel(); } catch {} continue; }
    return response;
  }
}

export async function readRange(s3Id, start, end, {signal} = {}) {
  const response = await rangeFetch(s3Id, `bytes=${start}-${end}`, {signal});
  if (response.status !== 206) throw Object.assign(new Error(`S3 range read returned HTTP ${response.status}`), {statusCode: 502});
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (bytes.length !== end - start + 1) throw Object.assign(new Error('S3 range read was truncated'), {statusCode: 502});
  return {bytes, total: Number(/\/(\d+)$/.exec(response.headers.get('content-range') || '')?.[1]) || null};
}

/** Random-access byte source ({size, read(offset,length)} returning Buffer).
 * A sparse range cache lets the bag index's many small header reads coalesce:
 * `prefetch(windows)` warms exact windows with bounded concurrency; any read
 * the cache cannot answer fetches one aligned 64 KiB block (also cached).
 * Payload-sized reads bypass the cache. Cached bytes are capped. */
export function byteSource(s3Id, size, {label = s3Id, blockBytes = 64 * 1024, maxCachedBytes = 96 * 1024 * 1024} = {}) {
  const ranges = []; // sorted by start: {start, end (exclusive), bytes: Promise<Uint8Array>|Uint8Array, settled}
  const order = [];  // insertion order, for eviction
  let cachedBytes = 0, requests = 0, bytesRead = 0;
  const locate = start => { let lo = 0, hi = ranges.length; while (lo < hi) { const mid = (lo + hi) >> 1; if (ranges[mid].start <= start) lo = mid + 1; else hi = mid; } return lo - 1; };
  function covering(offset, end) {
    const at = locate(offset);
    for (let i = at; i >= 0 && i > at - 4; i--) { const r = ranges[i]; if (r.start <= offset && r.end >= end) return r; }
    return null;
  }
  function insert(start, end) {
    const entry = {start, end};
    entry.bytes = (async () => { requests++; const {bytes} = await readRange(s3Id, start, end - 1); bytesRead += bytes.length; return bytes; })();
    entry.bytes.catch(() => { const at = ranges.indexOf(entry); if (at >= 0) ranges.splice(at, 1); cachedBytes -= end - start; });
    ranges.splice(locate(start) + 1, 0, entry); order.push(entry); cachedBytes += end - start;
    while (cachedBytes > maxCachedBytes && order.length > 1) {
      const old = order.shift(), at = ranges.indexOf(old);
      if (at >= 0) { ranges.splice(at, 1); cachedBytes -= old.end - old.start; }
    }
    return entry;
  }
  return {
    size, label,
    get stats() { return {requests, bytesRead, cachedRanges: ranges.length, cachedBytes}; },
    async read(offset, length) {
      if (offset < 0 || length < 0 || offset + length > size) throw new Error('Read past the end of the capture');
      if (length === 0) return Buffer.alloc(0);
      if (length > 2 * blockBytes) { // payload-sized reads bypass the cache
        requests++;
        const {bytes} = await readRange(s3Id, offset, offset + length - 1);
        bytesRead += bytes.length;
        return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.length);
      }
      let hit = covering(offset, offset + length);
      if (!hit) {
        const start = Math.floor(offset / blockBytes) * blockBytes;
        hit = insert(start, Math.min(size, Math.max(start + blockBytes, Math.ceil((offset + length) / blockBytes) * blockBytes)));
      }
      const bytes = await hit.bytes;
      return Buffer.from(bytes.buffer, bytes.byteOffset + (offset - hit.start), length);
    },
    /** Warm the cache for [start, end) windows, `concurrency` requests at a time. */
    async prefetch(windows, {concurrency = 64} = {}) {
      const todo = windows.map(([s, e]) => [Math.max(0, s), Math.min(size, e)]).filter(([s, e]) => e > s).sort((a, b) => a[0] - b[0]);
      const merged = [];
      for (const w of todo) { const last = merged.at(-1); if (last && w[0] <= last[1]) last[1] = Math.max(last[1], w[1]); else merged.push([...w]); }
      let next = 0;
      const worker = async () => { while (next < merged.length) { const [s, e] = merged[next++]; if (!covering(s, e)) await insert(s, e).bytes.catch(() => {}); } };
      await Promise.all(Array.from({length: Math.min(concurrency, merged.length)}, worker));
    },
  };
}
