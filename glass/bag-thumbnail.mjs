import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash, randomUUID} from 'node:crypto';
import {execFile} from 'node:child_process';
import {pathToFileURL} from 'node:url';
import {PNG} from 'pngjs';
import {APP} from './weave.mjs';
import {fileSignature, legacyFileSignature} from './server-history.mjs';

const {OP, fileSource, indexBag, readRecordFrame, readChunkMessages, decodeRosImage, previewFromMessage} =
  await import(pathToFileURL(path.join(APP, 'lib/rosbag.mjs')));

// Every number here bounds ONE thumbnail. Nothing downloads a whole bag: S3
// bytes arrive through ranged GETs on the presign broker's signed URL, and the
// reader stops at the first decodable colour frame (bag index → one message,
// or one inflated chunk when the chunk is compressed).
export const THUMBNAIL_LIMITS = Object.freeze({
  width: 320,
  blockBytes: 256 * 1024,      // ranged-read granularity for small index reads
  cachedBlocks: 48,            // ≤ 12 MiB of block cache per open source
  maxBytes: 32 * 1024 * 1024,  // total bytes fetched for one thumbnail
  maxRequests: 48,             // ranged GETs for one thumbnail
  timeMs: 30_000,              // wall clock for one thumbnail
  chunks: 20_000,              // bag chunk-info records we are willing to index
  indexRecords: 4_096,         // INDEX_DATA records walked after one chunk
  chunkBytes: 32 * 1024 * 1024,// one compressed chunk we are willing to inflate
  messageBytes: 16 * 1024 * 1024, // one raw image message
  indexEntryBytes: 64 * 1024,  // per-connection INDEX_DATA entries read per chunk (5461 frames)
  chunksTried: 3,              // chunks sampled per colour connection (first, last, middle)
  framesPerChunk: 4,           // frames sampled per chunk while skipping blank warm-up frames
  attempts: 6,                 // chunk visits across all colour connections
  blankStd: 4,                 // luma std-dev below which a raw frame counts as blank
  concurrency: 2,              // simultaneous generations
  prefetch: 6,                 // listing items warmed in the background
  folderBags: 2,               // bags tried for a scan-folder thumbnail
  failureTtlMs: 15 * 60 * 1000,
  transientTtlMs: 60 * 1000,
  indexEntries: 4_000,
});

const SAFE_SEGMENT = /^[A-Za-z0-9_.-]+$/;

export function thumbnailError(message, code = 'THUMBNAIL_UNAVAILABLE', statusCode = 404) {
  return Object.assign(new Error(message), {code, statusCode});
}
const limited = message => thumbnailError(message, 'THUMBNAIL_LIMIT', 404);
const unsupported = message => thumbnailError(message, 'THUMBNAIL_UNSUPPORTED', 404);
const u32 = (bytes, label) => {
  if (bytes?.length !== 4) throw thumbnailError(`Missing or invalid ${label}`, 'BAG_INVALID');
  return bytes.readUInt32LE(0);
};

/** Byte/request/time accounting shared by every read of one thumbnail. */
export function createBudget({maxBytes, maxRequests, timeMs, now = Date.now} = THUMBNAIL_LIMITS) {
  const started = now();
  const budget = {bytes: 0, requests: 0, started,
    tick() {
      if (now() - started > timeMs) throw limited(`Thumbnail exceeded its ${Math.round(timeMs / 1000)} s time budget`);
    },
    request(count = 1) {
      budget.tick();
      budget.requests += count;
      if (budget.requests > maxRequests) throw limited(`Thumbnail exceeded its ${maxRequests}-request budget`);
    },
    charge(bytes) {
      budget.bytes += bytes;
      if (budget.bytes > maxBytes) throw limited(`Thumbnail exceeded its ${Math.round(maxBytes / 1048576)} MiB read budget`);
    },
    elapsed: () => now() - started,
  };
  return budget;
}

/**
 * Random-access source over HTTP range requests. Small reads (record headers,
 * the trailing index) are coalesced into fixed blocks kept in a tiny LRU; a
 * read at least one block long (an image message, a chunk) goes straight to
 * one ranged GET. `fetchRange(start, end)` returns the inclusive byte range.
 */
export function createRangeSource({size, label, fetchRange, budget, blockBytes = THUMBNAIL_LIMITS.blockBytes, cachedBlocks = THUMBNAIL_LIMITS.cachedBlocks, seed = null}) {
  if (!Number.isSafeInteger(size) || size < 0) throw thumbnailError('Range source needs a byte length', 'BAG_INVALID');
  const blocks = new Map();
  let requests = 0, bytes = 0;
  const remember = (index, block) => {
    blocks.delete(index);
    blocks.set(index, block);
    while (blocks.size > cachedBlocks) blocks.delete(blocks.keys().next().value);
  };
  if (seed) remember(0, seed.subarray(0, blockBytes));
  async function fetchExact(start, end) {
    budget?.request();
    requests++;
    const buffer = await fetchRange(start, end);
    if (!Buffer.isBuffer(buffer)) throw thumbnailError('Range read returned no bytes', 'SOURCE_UNAVAILABLE', 503);
    if (buffer.length !== end - start + 1) throw thumbnailError(`Range read returned ${buffer.length} of ${end - start + 1} bytes`, 'SOURCE_UNAVAILABLE', 503);
    bytes += buffer.length;
    budget?.charge(buffer.length);
    return buffer;
  }
  return {
    size, label,
    get requests() { return requests; },
    get bytes() { return bytes; },
    async read(offset, length) {
      if (length <= 0) return Buffer.alloc(0);
      if (offset < 0 || offset + length > size) throw thumbnailError(`bag read out of range: ${offset}+${length} of ${size}`, 'BAG_INVALID');
      budget?.tick();
      if (length >= blockBytes) return fetchExact(offset, offset + length - 1);
      const out = Buffer.alloc(length);
      let got = 0;
      while (got < length) {
        const at = offset + got, index = Math.floor(at / blockBytes);
        let block = blocks.get(index);
        if (!block) {
          block = await fetchExact(index * blockBytes, Math.min(size - 1, (index + 1) * blockBytes - 1));
          remember(index, block);
        } else remember(index, block);
        const start = at - index * blockBytes, n = Math.min(length - got, block.length - start);
        if (n <= 0) throw thumbnailError('Short range block', 'SOURCE_UNAVAILABLE', 503);
        block.copy(out, got, start, start + n);
        got += n;
      }
      return out;
    },
    close() { blocks.clear(); },
  };
}

/** A local file behind the same accounting so cached bags obey the budget too. */
export function createBudgetedFileSource(file, budget) {
  const inner = fileSource(file);
  return {size: inner.size, label: inner.label,
    async read(offset, length) { budget?.tick(); budget?.request(); const out = await inner.read(offset, length); budget?.charge(out.length); return out; },
    close: () => inner.close(),
  };
}

/** Sample order over `n` frames: first, last, middle, quarters, then in order. */
export function sampleOrder(n, max) {
  const out = [];
  const push = i => { if (i >= 0 && i < n && !out.includes(i)) out.push(i); };
  push(0); push(n - 1); push(Math.floor(n / 2)); push(Math.floor(n / 4)); push(Math.floor(3 * n / 4));
  for (let i = 1; out.length < Math.min(n, max) && i < n; i++) push(i);
  return out.slice(0, max);
}

/** A raw frame with (almost) no luma variation: exposure warm-up, lens cap, black. */
export function previewIsBlank(preview, blankStd = THUMBNAIL_LIMITS.blankStd) {
  if (preview?.kind !== 'rgb' || !preview.rgb?.length) return false;
  let sum = 0, squares = 0;
  const n = preview.rgb.length / 3;
  for (let i = 0; i < preview.rgb.length; i += 3) {
    const luma = (preview.rgb[i] * 299 + preview.rgb[i + 1] * 587 + preview.rgb[i + 2] * 114) / 1000;
    sum += luma; squares += luma * luma;
  }
  const mean = sum / n;
  return Math.sqrt(Math.max(0, squares / n - mean * mean)) < blankStd;
}

async function readMessageAt(src, chunkFrame, offset, limits) {
  const inner = {size: chunkFrame.dataLength, read: (o, n) => src.read(chunkFrame.dataOffset + o, n)};
  const record = await readRecordFrame(inner, offset);
  if (!record || record.op !== OP.MESSAGE_DATA) throw thumbnailError('Indexed bag message is missing', 'BAG_INVALID');
  if (record.dataLength > limits.messageBytes) throw limited(`Colour frame of ${record.dataLength} bytes exceeds the thumbnail message limit`);
  const data = await inner.read(record.dataOffset, record.dataLength);
  if (data.length !== record.dataLength) throw thumbnailError('Truncated bag message', 'BAG_INVALID');
  const time = record.fields.time;
  const timeNs = time?.length === 8 ? BigInt(time.readUInt32LE(0)) * 1_000_000_000n + BigInt(time.readUInt32LE(4)) : null;
  return {data, timeNs, via: 'message'};
}

/**
 * The frames of connection `conn` inside the chunk at `chunkPos`, as lazily
 * readable candidates. Uncompressed chunk: the INDEX_DATA record after the
 * chunk gives every in-chunk offset, so each candidate costs one record read.
 * Compressed chunk: inflate the chunk once (bounded by `chunkBytes`).
 */
export async function chunkCandidates(src, chunkPos, conn, limits = THUMBNAIL_LIMITS) {
  const frame = await readRecordFrame(src, chunkPos);
  if (!frame || frame.op !== OP.CHUNK) throw thumbnailError(`Missing bag chunk at ${chunkPos}`, 'BAG_INVALID');
  const compression = frame.fields.compression?.toString('ascii') || 'none';
  if (compression === 'none') {
    let offset = frame.next, records = 0;
    while (offset < src.size && records++ < limits.indexRecords) {
      const next = await readRecordFrame(src, offset);
      if (!next || next.op !== OP.INDEX_DATA) break;
      if (u32(next.fields.conn, 'INDEX_DATA connection') === conn) {
        const count = u32(next.fields.count, 'INDEX_DATA count');
        if (count > 0 && next.dataLength >= 12) {
          // Entries are `u32 sec | u32 nsec | u32 offset`, time-ordered.
          const n = Math.min(count, Math.floor(Math.min(next.dataLength, limits.indexEntryBytes) / 12));
          const data = await src.read(next.dataOffset, n * 12);
          const offsets = [];
          for (let i = 0; i < n; i++) offsets.push(data.readUInt32LE(i * 12 + 8));
          return {count: n, via: 'message', read: i => readMessageAt(src, frame, offsets[i], limits)};
        }
        break;
      }
      offset = next.next;
    }
  }
  if (frame.dataLength > limits.chunkBytes) throw limited(`Bag chunk of ${frame.dataLength} bytes exceeds the thumbnail chunk limit`);
  const messages = (await readChunkMessages(src, chunkPos)).messages.filter(m => m.conn === conn);
  return {count: messages.length, via: 'chunk', read: async i => ({data: messages[i].data, timeNs: BigInt(Math.round(messages[i].timeNs)), via: 'chunk'})};
}

/** Kept for callers that only want the earliest frame of one connection. */
export async function firstMessageInChunk(src, chunkPos, conn, limits = THUMBNAIL_LIMITS) {
  const candidates = await chunkCandidates(src, chunkPos, conn, limits);
  return candidates.count ? candidates.read(0) : null;
}

function encodingOf(type, data) {
  try {
    if (/CompressedImage/.test(type)) return 'compressed';
    return decodeRosImage(data).encoding || 'unknown';
  } catch { return 'unknown'; }
}

/** First decodable colour frame of a bag, reading as little as the index allows. */
export async function findFirstColorFrame(src, limits = THUMBNAIL_LIMITS) {
  let index;
  try { index = await indexBag(src); }
  catch (error) {
    const magic = /not a rosbag \(magic="([\s\S]*)"\)/.exec(error.message || '');
    if (magic) throw unsupported(`Not a rosbag (file starts with "${magic[1].replace(/[^\x20-\x7e]/g, '').trim() || '?'}")`);
    throw error;
  }
  if (index.chunkCount > limits.chunks) throw limited(`Bag index has ${index.chunkCount} chunks; thumbnails stop at ${limits.chunks}`);
  const colorTopics = index.topics.filter(t => t.kind === 'color' && (t.count > 0 || index.via !== 'trailing-index'));
  if (!colorTopics.length) throw unsupported('No colour image topic in this bag');
  const chunks = [...index.chunks].filter(c => c.pos != null).sort((a, b) => a.pos - b.pos);
  let attempts = 0, reason = 'No decodable colour frame', fallback = null;
  const summary = {via: index.via, chunkCount: index.chunkCount};
  try {
    for (const topic of colorTopics) for (const conn of topic.connIds) {
      const holders = chunks.filter(c => c.conns.includes(conn));
      if (!holders.length && index.via === 'sequential-walk' && chunks.length) holders.push(chunks[0]);
      for (const ci of sampleOrder(holders.length, limits.chunksTried)) {
        if (++attempts > limits.attempts) throw fallback ? limited('attempts') : unsupported(reason);
        const chunk = holders[ci];
        const candidates = await chunkCandidates(src, chunk.pos, conn, limits);
        for (const fi of sampleOrder(candidates.count, limits.framesPerChunk)) {
          const message = await candidates.read(fi);
          if (!message) continue;
          let preview = null;
          try { preview = previewFromMessage(topic.type, message.data, limits.width); }
          catch (error) { reason = `Colour frame could not be decoded (${error.message})`; continue; }
          if (!preview || (preview.kind !== 'jpeg' && preview.kind !== 'rgb')) { reason = `Unsupported colour encoding ${encodingOf(topic.type, message.data)}`; continue; }
          const found = {topic: topic.topic, type: topic.type, timeNs: message.timeNs == null ? null : String(message.timeNs), chunkPos: chunk.pos, frameOrdinal: fi, via: message.via, preview, blank: false, index: summary};
          if (previewIsBlank(preview, limits.blankStd)) { fallback ||= {...found, blank: true}; continue; }
          return found;
        }
      }
    }
  } catch (error) {
    // Ran out of read budget while hunting past blank warm-up frames: the
    // blank first frame is still an honest preview of this bag.
    if (error.code === 'THUMBNAIL_LIMIT' && fallback) return fallback;
    throw error;
  }
  if (fallback) return fallback;
  throw unsupported(reason);
}

/** Width/height from a JPEG SOF marker, or null when it is not a JPEG. */
export function jpegDimensions(bytes) {
  if (!bytes || bytes.length < 4 || bytes[0] !== 0xff || bytes[1] !== 0xd8) return null;
  let p = 2;
  while (p + 9 < bytes.length) {
    if (bytes[p] !== 0xff) { p++; continue; }
    const marker = bytes[p + 1];
    if (marker === 0xd8 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) { p += 2; continue; }
    if (marker === 0xd9 || marker === 0xda) return null;
    const length = bytes.readUInt16BE(p + 2);
    if ((marker >= 0xc0 && marker <= 0xcf) && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) {
      return {height: bytes.readUInt16BE(p + 5), width: bytes.readUInt16BE(p + 7)};
    }
    p += 2 + length;
  }
  return null;
}

export function pngDimensions(bytes) {
  if (!bytes || bytes.length < 24 || bytes.toString('ascii', 1, 4) !== 'PNG' || bytes.toString('ascii', 12, 16) !== 'IHDR') return null;
  return {width: bytes.readUInt32BE(16), height: bytes.readUInt32BE(20)};
}

/** macOS `sips` downscale; other platforms (or a failing sips) pass the frame through. */
export async function defaultResizeJpeg(bytes, width) {
  if (process.platform !== 'darwin') return null;
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'studio-thumb-'));
  const input = path.join(dir, 'in.jpg'), output = path.join(dir, 'out.jpg');
  try {
    fs.writeFileSync(input, bytes);
    await new Promise((resolve, reject) => execFile('sips', ['--resampleWidth', String(width), '--setProperty', 'format', 'jpeg', '--setProperty', 'formatOptions', '80', input, '--out', output], {timeout: 10_000}, error => error ? reject(error) : resolve()));
    return fs.readFileSync(output);
  } catch { return null; }
  finally { fs.rmSync(dir, {recursive: true, force: true}); }
}

/** A found frame → small image bytes. Raw frames are already decimated by the reader. */
export async function renderThumbnail(frame, {width = THUMBNAIL_LIMITS.width, resizeJpeg = defaultResizeJpeg} = {}) {
  const preview = frame.preview || frame;
  if (preview.kind === 'jpeg') {
    const png = pngDimensions(preview.jpeg);
    if (png) return {bytes: preview.jpeg, contentType: 'image/png', ext: 'png', ...png, sourceWidth: png.width, sourceHeight: png.height, encoding: preview.format};
    const dims = jpegDimensions(preview.jpeg);
    if (!dims) throw unsupported(`CompressedImage format "${preview.format}" is not a JPEG or PNG`);
    let bytes = preview.jpeg, out = dims;
    if (dims.width > width && resizeJpeg) {
      const resized = await resizeJpeg(preview.jpeg, width);
      const resizedDims = resized && jpegDimensions(resized);
      if (resizedDims) { bytes = resized; out = resizedDims; }
    }
    return {bytes, contentType: 'image/jpeg', ext: 'jpg', ...out, sourceWidth: dims.width, sourceHeight: dims.height, encoding: preview.format, resized: bytes !== preview.jpeg};
  }
  if (preview.kind === 'rgb') {
    const png = new PNG({width: preview.width, height: preview.height});
    for (let i = 0, o = 0; i < preview.rgb.length; i += 3, o += 4) {
      png.data[o] = preview.rgb[i]; png.data[o + 1] = preview.rgb[i + 1]; png.data[o + 2] = preview.rgb[i + 2]; png.data[o + 3] = 255;
    }
    return {bytes: PNG.sync.write(png), contentType: 'image/png', ext: 'png', width: preview.width, height: preview.height, sourceWidth: preview.sourceWidth, sourceHeight: preview.sourceHeight, encoding: preview.encoding};
  }
  throw unsupported('Frame is not a colour image');
}

/** Cache key: the bucket key plus the object's ETag (or size when the broker sends none). */
export function thumbnailCacheKey({provider, id, etag, size, signature}) {
  return createHash('sha256').update(`${provider}:${id}:${etag || signature || size || ''}`).digest('hex');
}

export function parseThumbnailId(id) {
  const value = String(id || '');
  const parts = value.split('/');
  if (!parts.every(p => SAFE_SEGMENT.test(p))) return null;
  if (parts.length === 3 && /\.bag$/i.test(parts[2])) return {kind: 's3-bag', id: value};
  if (parts.length === 2) return {kind: 's3-folder', id: value};
  return null;
}

export function thumbnailUrl(id, bytes) {
  const params = new URLSearchParams({id});
  if (Number.isSafeInteger(bytes) && bytes > 0) params.set('bytes', String(bytes));
  return `/api/thumbnail?${params}`;
}

/** Listing decoration only — never generates. */
export function decorateThumbnails(items) {
  return (items || []).map(item => {
    if (!item || item.provider !== 's3') return item;
    if (item.kind === 'file' && (item.sourceType === 'bag' || /\.bag$/i.test(item.name || ''))) return {...item, thumbnail: thumbnailUrl(item.id, item.bytes)};
    if (item.kind === 'folder' && /(^|[^a-z])bag([^a-z]|$)/i.test(String(item.detail || '')) && parseThumbnailId(item.id)?.kind === 's3-folder') return {...item, thumbnail: thumbnailUrl(item.id), previewable: true};
    return item;
  });
}

async function readRangeResponse(response) {
  if (response.status !== 206) {
    try { await response.body?.cancel(); } catch { /* already consumed */ }
    throw thumbnailError(`S3 object did not honour the range request (HTTP ${response.status})`, response.status === 404 ? 'SOURCE_MISSING' : 'SOURCE_UNAVAILABLE', response.status === 404 ? 404 : 503);
  }
  return Buffer.from(await response.arrayBuffer());
}

/**
 * Cached thumbnail generator. `registry.content('s3', id, 'bytes=a-b')` is the
 * only S3 read path (the presign broker + signed ranged GET the app already
 * uses); catalog captures use the local file reader.
 */
export function createThumbnailService({dir, registry, getCapture = () => null, limits = THUMBNAIL_LIMITS, now = Date.now, resizeJpeg = defaultResizeJpeg, log = () => {}}) {
  if (!dir) throw Error('Thumbnail cache directory is required');
  fs.mkdirSync(dir, {recursive: true});
  const indexFile = path.join(dir, 'index.json');
  let index = {};
  try { index = JSON.parse(fs.readFileSync(indexFile, 'utf8')); if (!index || typeof index !== 'object' || Array.isArray(index)) index = {}; } catch { index = {}; }
  const inflight = new Map();
  let active = 0;
  const waiters = [];
  let prefetchToken = 0;
  const stats = {generated: 0, failed: 0, served: 0, bytesRead: 0, requests: 0};

  function persist() {
    const entries = Object.entries(index).sort((a, b) => (b[1].at || 0) - (a[1].at || 0)).slice(0, limits.indexEntries);
    index = Object.fromEntries(entries);
    const tmp = `${indexFile}.${process.pid}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(index));
    fs.renameSync(tmp, indexFile);
  }
  const fileFor = (key, ext) => path.join(dir, `${key}.${ext}`);
  const sidecarFor = key => path.join(dir, `${key}.json`);

  function okResult(entry) {
    const file = fileFor(entry.key, entry.ext);
    if (!fs.existsSync(file)) return null;
    let meta = null;
    try { meta = JSON.parse(fs.readFileSync(sidecarFor(entry.key), 'utf8')); } catch { meta = null; }
    return {status: 'ok', file, key: entry.key, contentType: entry.contentType, meta: meta || entry, cached: true};
  }
  function failedResult(entry) {
    return {status: 'failed', reason: entry.reason, code: entry.code, statusCode: entry.statusCode || 404, expiresAt: entry.expiresAt, cached: true};
  }
  function lookup(id, bytesHint) {
    let entry = index[id];
    if (entry?.alias) entry = index[entry.alias];
    if (!entry) return null;
    if (entry.status === 'ok') {
      if (bytesHint != null && entry.size != null && Number(bytesHint) !== entry.size) return null;
      return okResult(entry);
    }
    if (entry.status === 'failed' && entry.expiresAt > now()) return failedResult(entry);
    return null;
  }

  async function acquire() {
    if (active < limits.concurrency) { active++; return; }
    await new Promise(resolve => waiters.push(resolve));
    active++;
  }
  function release() { active--; waiters.shift()?.(); }

  async function openS3(id, budget) {
    const first = Math.min(limits.blockBytes, 1 << 20) - 1;
    const fetchRange = async (start, end) => {
      const {response} = await registry.content('s3', id, `bytes=${start}-${end}`);
      return readRangeResponse(response);
    };
    budget.request();
    const {response} = await registry.content('s3', id, `bytes=0-${first}`);
    const seed = await readRangeResponse(response);
    budget.charge(seed.length);
    const range = /bytes \d+-\d+\/(\d+)/.exec(response.headers.get('content-range') || '');
    if (!range) throw thumbnailError('S3 range response lacks Content-Range', 'SOURCE_UNAVAILABLE', 503);
    const size = Number(range[1]);
    const etag = (response.headers.get('etag') || '').replace(/^W\//, '').replace(/"/g, '') || null;
    const src = createRangeSource({size, label: id, fetchRange, budget, blockBytes: limits.blockBytes, cachedBlocks: limits.cachedBlocks, seed});
    return {src, size, etag, key: thumbnailCacheKey({provider: 's3', id, etag, size})};
  }
  function openCatalog(capture, budget) {
    const signature = fileSignature(capture.path);
    const src = createBudgetedFileSource(capture.path, budget);
    // Thumbnails rendered before v2 signatures were keyed by the dev-prefixed
    // form; reuse one rendered this boot (same dev) instead of re-rendering.
    let key = thumbnailCacheKey({provider: 'catalog', id: capture.id, signature});
    if (!fs.existsSync(sidecarFor(key))) {
      const legacy = thumbnailCacheKey({provider: 'catalog', id: capture.id, signature: legacyFileSignature(capture.path)});
      if (fs.existsSync(sidecarFor(legacy))) key = legacy;
    }
    return {src, size: src.size, etag: null, signature, key};
  }

  function writeOutput(key, image, meta) {
    const file = fileFor(key, image.ext), tmp = `${file}.${randomUUID()}.tmp`;
    fs.writeFileSync(tmp, image.bytes); fs.renameSync(tmp, file);
    fs.writeFileSync(sidecarFor(key), JSON.stringify(meta, null, 2));
    return file;
  }

  async function generateBag(target, id) {
    const budget = createBudget({...limits, now});
    let opened = null;
    try {
      opened = target.kind === 'catalog' ? openCatalog(target.capture, budget) : await openS3(id, budget);
      const {src, key, size, etag, signature} = opened;
      const existing = fs.existsSync(sidecarFor(key)) && fs.existsSync(fileFor(key, 'png')) ? 'png' : fs.existsSync(sidecarFor(key)) && fs.existsSync(fileFor(key, 'jpg')) ? 'jpg' : null;
      if (existing) {
        const meta = JSON.parse(fs.readFileSync(sidecarFor(key), 'utf8'));
        index[id] = {status: 'ok', key, ext: existing, contentType: meta.contentType, size, etag, at: now()}; persist();
        return {status: 'ok', file: fileFor(key, existing), key, contentType: meta.contentType, meta, cached: true};
      }
      const frame = await findFirstColorFrame(src, limits);
      const image = await renderThumbnail(frame, {width: limits.width, resizeJpeg});
      const meta = {
        sourceId: id, provider: target.kind === 'catalog' ? 'catalog' : 's3', key, etag, size, signature: signature || null,
        topic: frame.topic, type: frame.type, timeNs: frame.timeNs, chunkPos: frame.chunkPos, frameOrdinal: frame.frameOrdinal, via: frame.via, blank: frame.blank, bagIndex: frame.index,
        width: image.width, height: image.height, sourceWidth: image.sourceWidth, sourceHeight: image.sourceHeight, encoding: image.encoding, resized: image.resized || false,
        contentType: image.contentType, bytesRead: budget.bytes, requests: budget.requests, ms: budget.elapsed(), createdAt: new Date(now()).toISOString(),
      };
      const file = writeOutput(key, image, meta);
      index[id] = {status: 'ok', key, ext: image.ext, contentType: image.contentType, size, etag, at: now()}; persist();
      stats.generated++; stats.bytesRead += budget.bytes; stats.requests += budget.requests;
      log(`thumbnail ${id}: ${meta.topic} ${meta.width}x${meta.height} · ${budget.bytes} bytes in ${budget.requests} reads · ${meta.ms} ms`);
      return {status: 'ok', file, key, contentType: image.contentType, meta, cached: false};
    } catch (error) {
      const transient = ['SOURCE_UNAVAILABLE', 'SOURCE_MISSING'].includes(error.code) || error.name === 'TimeoutError' || error.name === 'AbortError' || /fetch failed|ECONN|presign|HTTP \d/.test(error.message || '');
      const entry = {status: 'failed', reason: error.message || 'Thumbnail generation failed', code: error.code || (transient ? 'SOURCE_UNAVAILABLE' : 'THUMBNAIL_UNAVAILABLE'),
        statusCode: transient ? (error.statusCode === 404 ? 404 : 503) : 404, expiresAt: now() + (transient ? limits.transientTtlMs : limits.failureTtlMs), at: now(), key: opened?.key || null, bytesRead: budget.bytes, requests: budget.requests};
      index[id] = entry; persist();
      if (opened?.key) { try { fs.writeFileSync(sidecarFor(opened.key), JSON.stringify({sourceId: id, ...entry}, null, 2)); } catch { /* cache dir unwritable */ } }
      stats.failed++; stats.bytesRead += budget.bytes; stats.requests += budget.requests;
      log(`thumbnail ${id}: no preview — ${entry.reason} (${budget.bytes} bytes, ${budget.requests} reads)`);
      return failedResult(entry);
    } finally { opened?.src?.close?.(); }
  }

  async function generateFolder(id) {
    let listed;
    try { listed = await registry.list('s3', {prefix: id}); }
    catch (error) {
      const entry = {status: 'failed', reason: `Scan folder could not be listed (${error.message})`, code: 'SOURCE_UNAVAILABLE', statusCode: 503, expiresAt: now() + limits.transientTtlMs, at: now()};
      index[id] = entry; persist(); return failedResult(entry);
    }
    const bags = (listed || []).filter(item => item.kind === 'file' && (item.sourceType === 'bag' || /\.bag$/i.test(item.name || ''))).sort((a, b) => (a.bytes || Infinity) - (b.bytes || Infinity)).slice(0, limits.folderBags);
    if (!bags.length) {
      const entry = {status: 'failed', reason: 'Scan folder has no bag', code: 'THUMBNAIL_UNSUPPORTED', statusCode: 404, expiresAt: now() + limits.failureTtlMs, at: now()};
      index[id] = entry; persist(); return failedResult(entry);
    }
    let last = null;
    for (const bag of bags) {
      const result = await get(bag.id, {bytes: bag.bytes});
      if (result.status === 'ok') { index[id] = {alias: bag.id, at: now()}; persist(); return result; }
      last = result;
    }
    index[id] = {status: 'failed', reason: `${bags.map(b => b.name).join(', ')}: ${last.reason}`, code: last.code, statusCode: last.statusCode, expiresAt: last.expiresAt, at: now()}; persist();
    return failedResult(index[id]);
  }

  function resolve(id) {
    if (typeof id !== 'string' || !id) throw thumbnailError('A thumbnail id is required', 'THUMBNAIL_ARGUMENT', 400);
    const capture = getCapture(id);
    if (capture) {
      if (capture.kind !== 'bag') throw thumbnailError('Thumbnails are generated for rosbag recordings', 'THUMBNAIL_UNSUPPORTED', 404);
      return {kind: 'catalog', capture};
    }
    const parsed = parseThumbnailId(id);
    if (!parsed) throw thumbnailError('Unknown thumbnail source', 'THUMBNAIL_ARGUMENT', 400);
    return parsed;
  }

  async function get(id, {bytes = null} = {}) {
    const target = resolve(id);
    const cached = lookup(id, bytes);
    if (cached) { stats.served++; return cached; }
    if (inflight.has(id)) return inflight.get(id);
    const task = (async () => {
      if (target.kind === 's3-folder') return generateFolder(id);
      await acquire();
      try { return await generateBag(target, id); } finally { release(); }
    })().finally(() => inflight.delete(id));
    inflight.set(id, task);
    return task;
  }

  /** Warm the first few listed thumbnails; a newer listing cancels the rest of the queue. */
  function prefetch(items) {
    const token = ++prefetchToken;
    const ids = (items || []).filter(item => item?.thumbnail).slice(0, limits.prefetch);
    (async () => {
      for (const item of ids) {
        if (token !== prefetchToken) return;
        try { await get(item.id, {bytes: item.bytes}); } catch { /* reported on demand */ }
      }
    })();
    return ids.length;
  }
  function cancelPrefetch() { prefetchToken++; }

  return {get, prefetch, cancelPrefetch, decorate: decorateThumbnails, limits, dir, stats: () => ({...stats, active, queued: waiters.length, inflight: inflight.size}), _index: () => index};
}

/** HTTP seam shared by server.mjs and its tests. */
export async function handleThumbnailRequest(service, searchParams, req, res, {json, sendFile}) {
  const id = searchParams.get('id');
  const bytes = /^\d+$/.test(searchParams.get('bytes') || '') ? Number(searchParams.get('bytes')) : null;
  let result;
  try { result = await service.get(id, {bytes}); }
  catch (error) { return json(res, error.statusCode || 400, {error: error.message, code: error.code || 'THUMBNAIL_ARGUMENT'}); }
  if (result.status !== 'ok') {
    return json(res, result.statusCode || 404, {error: result.reason, code: result.code, preview: false, retryAt: result.expiresAt ? new Date(result.expiresAt).toISOString() : null});
  }
  if (searchParams.get('meta') === '1') return json(res, 200, {preview: true, ...result.meta});
  return sendFile(req, res, result.file);
}
