import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {PNG} from 'pngjs';
import {APP} from './weave.mjs';
import {
  THUMBNAIL_LIMITS, createBudget, createRangeSource, findFirstColorFrame, renderThumbnail, thumbnailCacheKey,
  jpegDimensions, sampleOrder, previewIsBlank, parseThumbnailId, decorateThumbnails, createThumbnailService,
  handleThumbnailRequest,
} from './bag-thumbnail.mjs';

const {buildBag: _unused, field, record, connectionRecord, imageMessage, u8, u32le, u64le, rosTime} =
  await import(pathToFileURL(path.join(APP, 'test/fixtures/make-bag.mjs')));
const {ROSBAG_MAGIC, OP, bufferSource} = await import(pathToFileURL(path.join(APP, 'lib/rosbag.mjs')));
void _unused;

const T0 = 1_700_000_000_000_000_123n;
const time = ns => rosTime(Number(ns / 1_000_000_000n), Number(ns % 1_000_000_000n));
const str = value => Buffer.concat([u32le(Buffer.byteLength(value)), Buffer.from(value)]);
const lz4Literal = bytes => Buffer.concat([
  Buffer.from([0x04, 0x22, 0x4d, 0x18, 0x60, 0x40, 0]),
  u32le((0x80000000 + bytes.length) >>> 0), bytes, u32le(0),
]);
const compressedImage = (format, bytes) => Buffer.concat([u32le(1), time(T0), str('camera'), str(format), u32le(bytes.length), bytes]);
const patterned = (w = 8, h = 4) => imageMessage({width: w, height: h, encoding: 'bgr8', channels: 3, pad: 3, fill: (x, y, c) => [20 + x * 25, 120 + y * 30, 200 - x * 10][c]});
const white = (w = 8, h = 4) => imageMessage({width: w, height: h, encoding: 'rgb8', channels: 3, fill: () => 255});
const float32 = () => imageMessage({width: 4, height: 2, encoding: '32FC1', channels: 4, fill: () => 1});

// Real rosbag 2.0 framing with populated per-message INDEX_DATA, so the
// thumbnail reader can locate one message without inflating the chunk.
function fixture({connections = [{id: 0, topic: '/cam/color/image_raw', type: 'sensor_msgs/Image'}], chunks = [[{conn: 0, t: T0, data: patterned()}]], codec = 'none', messageIndex = true} = {}) {
  const connRecords = connections.map(c => connectionRecord(c.id, c.topic, c.type));
  const header = index => record([
    field('op', u8(OP.BAG_HEADER)), field('index_pos', u64le(index)),
    field('conn_count', u32le(connections.length)), field('chunk_count', u32le(chunks.length)),
  ]);
  let pos = ROSBAG_MAGIC.length + header(0).length;
  const records = [], infos = [];
  for (const messages of chunks) {
    const inner = [...connRecords], entries = new Map();
    let off = Buffer.concat(inner).length;
    for (const message of messages) {
      const bytes = record([field('op', u8(OP.MESSAGE_DATA)), field('conn', u32le(message.conn)), field('time', time(message.t))], message.data);
      if (!entries.has(message.conn)) entries.set(message.conn, []);
      entries.get(message.conn).push({t: message.t, off});
      inner.push(bytes);
      off += bytes.length;
    }
    const raw = Buffer.concat(inner), stored = codec === 'lz4' ? lz4Literal(raw) : raw;
    const chunk = record([field('op', u8(OP.CHUNK)), field('compression', codec), field('size', u32le(raw.length))], stored);
    infos.push(record([
      field('op', u8(OP.CHUNK_INFO)), field('ver', u32le(1)), field('chunk_pos', u64le(pos)),
      field('start_time', time(messages[0].t)), field('end_time', time(messages.at(-1).t)), field('count', u32le(entries.size)),
    ], Buffer.concat([...entries].map(([id, list]) => Buffer.concat([u32le(id), u32le(list.length)])))));
    records.push(chunk);
    pos += chunk.length;
    if (messageIndex) for (const [conn, list] of entries) {
      const index = record([field('op', u8(OP.INDEX_DATA)), field('ver', u32le(1)), field('conn', u32le(conn)), field('count', u32le(list.length))],
        Buffer.concat(list.map(entry => Buffer.concat([time(entry.t), u32le(entry.off)]))));
      records.push(index);
      pos += index.length;
    }
  }
  const bytes = Buffer.concat([Buffer.from(ROSBAG_MAGIC), header(pos), ...records, ...connRecords, ...infos]);
  return bytes;
}

function countingSource(bytes, {budget, blockBytes = 64, cachedBlocks = 8} = {}) {
  const calls = [];
  const src = createRangeSource({size: bytes.length, label: 'fixture', budget, blockBytes, cachedBlocks,
    fetchRange: async (start, end) => { calls.push([start, end]); return bytes.subarray(start, end + 1); }});
  return {src, calls};
}

function decodePng(bytes) { return PNG.sync.read(bytes); }

test('raw colour frame becomes a PNG thumbnail through bounded ranged reads', async () => {
  const bag = fixture({chunks: [[{conn: 0, t: T0, data: patterned(8, 4)}]]});
  const budget = createBudget({maxBytes: 1 << 20, maxRequests: 50, timeMs: 5000});
  const {src, calls} = countingSource(bag, {budget, blockBytes: 4096});
  const frame = await findFirstColorFrame(src);
  assert.equal(frame.topic, '/cam/color/image_raw');
  assert.equal(frame.via, 'message', 'uncompressed chunk: the indexed message is read, the chunk is not inflated');
  assert.equal(frame.blank, false);
  assert.equal(frame.timeNs, String(T0));
  const image = await renderThumbnail(frame, {resizeJpeg: null});
  assert.equal(image.contentType, 'image/png');
  const png = decodePng(image.bytes);
  assert.deepEqual([png.width, png.height, image.sourceWidth, image.sourceHeight], [8, 4, 8, 4]);
  // bgr8 with padded rows: pixel (1,0) is b=45,g=120,r=190 on the wire → rgb 190,120,45.
  assert.deepEqual([...png.data.subarray(4, 8)], [190, 120, 45, 255]);
  assert.ok(budget.bytes <= bag.length && calls.length >= 1);
  assert.ok(calls.every(([a, b]) => b < bag.length && a <= b));
});

test('small index reads coalesce into blocks and the byte budget is enforced', async () => {
  const bag = fixture();
  const {src, calls} = countingSource(bag, {blockBytes: 4096});
  await src.read(0, 13); await src.read(13, 4); await src.read(40, 8);
  assert.equal(calls.length, 1, 'three small reads → one block request');
  assert.deepEqual(calls[0], [0, bag.length - 1]);
  const tight = createBudget({maxBytes: 100, maxRequests: 50, timeMs: 5000});
  const limitedSource = countingSource(bag, {budget: tight, blockBytes: 64}).src;
  await assert.rejects(findFirstColorFrame(limitedSource), error => error.code === 'THUMBNAIL_LIMIT' && /read budget/.test(error.message));
  const requests = createBudget({maxBytes: 1 << 20, maxRequests: 1, timeMs: 5000});
  await assert.rejects(findFirstColorFrame(countingSource(bag, {budget: requests, blockBytes: 64}).src), /request budget/);
  let clock = 0;
  const slow = createBudget({maxBytes: 1 << 20, maxRequests: 50, timeMs: 10, now: () => (clock += 20)});
  await assert.rejects(findFirstColorFrame(countingSource(bag, {budget: slow, blockBytes: 64}).src), /time budget/);
  await assert.rejects(src.read(bag.length - 2, 8), /out of range/);
});

test('blank warm-up frames are skipped by sampling; an all-blank bag keeps the blank frame as fallback', async () => {
  const chunk = [{conn: 0, t: T0, data: white()}, {conn: 0, t: T0 + 1n, data: white()}, {conn: 0, t: T0 + 2n, data: patterned()}];
  const frame = await findFirstColorFrame(bufferSource(fixture({chunks: [chunk]})));
  assert.equal(frame.frameOrdinal, 2);
  assert.equal(frame.blank, false);
  const blank = await findFirstColorFrame(bufferSource(fixture({chunks: [[{conn: 0, t: T0, data: white()}]]})));
  assert.equal(blank.blank, true);
  assert.equal(previewIsBlank(blank.preview), true);
  assert.equal(previewIsBlank(frame.preview), false);
  assert.deepEqual(sampleOrder(10, 4), [0, 9, 5, 2]);
  assert.deepEqual(sampleOrder(1, 4), [0]);
  assert.deepEqual(sampleOrder(0, 4), []);
  // Budget exhausted while hunting past blank frames still returns the blank
  // fallback. Frames are larger than a block so every frame costs one request;
  // measure the unconstrained cost, then squeeze the request budget below it.
  const many = Array.from({length: 8}, (_, i) => ({conn: 0, t: T0 + BigInt(i), data: white(64, 64)}));
  const bag = fixture({chunks: [many]});
  const full = createBudget({maxBytes: 1 << 24, maxRequests: 1000, timeMs: 5000});
  assert.equal((await findFirstColorFrame(countingSource(bag, {budget: full, blockBytes: 4096}).src)).blank, true);
  const outcomes = [];
  for (let max = 2; max < full.requests; max++) {
    const budget = createBudget({maxBytes: 1 << 24, maxRequests: max, timeMs: 5000});
    outcomes.push(await findFirstColorFrame(countingSource(bag, {budget, blockBytes: 4096}).src).then(f => (f.blank ? 'fallback' : 'found'), e => e.code));
  }
  assert.ok(outcomes.includes('THUMBNAIL_LIMIT'), 'starving the index walk is still an error');
  assert.ok(outcomes.includes('fallback'), `a budget too small for every sample returns the blank fallback: ${outcomes}`);
  assert.ok(!outcomes.includes('found'));
  assert.ok(outcomes.indexOf('fallback') > outcomes.indexOf('THUMBNAIL_LIMIT'));
});

test('compressed chunk is inflated once and the frame found inside it', async () => {
  const frame = await findFirstColorFrame(bufferSource(fixture({codec: 'lz4', chunks: [[{conn: 0, t: T0, data: patterned()}]]})));
  assert.equal(frame.via, 'chunk');
  const image = await renderThumbnail(frame);
  assert.equal(decodePng(image.bytes).width, 8);
  const unindexed = await findFirstColorFrame(bufferSource(fixture({messageIndex: false})));
  assert.equal(unindexed.via, 'chunk', 'no INDEX_DATA → the chunk is inflated instead');
});

test('JPEG CompressedImage passes through, is measured, and is downscaled when a resizer exists', async () => {
  const jpeg = Buffer.concat([Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10]), Buffer.alloc(14), Buffer.from([0xff, 0xc0, 0x00, 0x11, 0x08]), Buffer.from([0x01, 0xe0, 0x02, 0x80]), Buffer.alloc(10), Buffer.from([0xff, 0xd9])]);
  assert.deepEqual(jpegDimensions(jpeg), {width: 640, height: 480});
  assert.equal(jpegDimensions(Buffer.from('not a jpeg')), null);
  const bag = fixture({connections: [{id: 0, topic: '/cam/color/image_raw/compressed', type: 'sensor_msgs/CompressedImage'}], chunks: [[{conn: 0, t: T0, data: compressedImage('jpeg', jpeg)}]]});
  const frame = await findFirstColorFrame(bufferSource(bag));
  assert.equal(frame.preview.kind, 'jpeg');
  const passthrough = await renderThumbnail(frame, {resizeJpeg: null});
  assert.equal(passthrough.contentType, 'image/jpeg');
  assert.deepEqual([passthrough.width, passthrough.height, passthrough.resized], [640, 480, false]);
  assert.ok(passthrough.bytes.equals(jpeg));
  const small = Buffer.concat([jpeg.subarray(0, 25), Buffer.from([0x00, 0xf0, 0x01, 0x40]), jpeg.subarray(29)]);
  const resized = await renderThumbnail(frame, {width: 320, resizeJpeg: async (bytes, width) => { assert.equal(width, 320); return small; }});
  assert.deepEqual([resized.width, resized.height, resized.resized, resized.sourceWidth], [320, 240, true, 640]);
  const png = Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13]), Buffer.from('IHDR'), u32le(0), u32le(0)]);
  png.writeUInt32BE(12, 16); png.writeUInt32BE(7, 20);
  const pngFrame = await findFirstColorFrame(bufferSource(fixture({connections: [{id: 0, topic: '/cam/color/compressed', type: 'sensor_msgs/CompressedImage'}], chunks: [[{conn: 0, t: T0, data: compressedImage('png', png)}]]})));
  const pngOut = await renderThumbnail(pngFrame, {resizeJpeg: null});
  assert.deepEqual([pngOut.contentType, pngOut.width, pngOut.height], ['image/png', 12, 7]);
  await assert.rejects(renderThumbnail({preview: {kind: 'jpeg', format: 'rvl', jpeg: Buffer.from('xx')}}), /not a JPEG or PNG/);
});

test('bags without a decodable colour frame report an honest reason', async () => {
  const depthOnly = fixture({connections: [{id: 0, topic: '/cam/depth/image_rect_raw', type: 'sensor_msgs/Image'}]});
  await assert.rejects(findFirstColorFrame(bufferSource(depthOnly)), error => error.code === 'THUMBNAIL_UNSUPPORTED' && /No colour image topic/.test(error.message));
  const floats = fixture({chunks: [[{conn: 0, t: T0, data: float32()}]]});
  await assert.rejects(findFirstColorFrame(bufferSource(floats)), /Unsupported colour encoding 32FC1/);
  await assert.rejects(findFirstColorFrame(bufferSource(Buffer.from('MCAP0\r\n\x01(\x00\x00\x00\x00\x00\x00\x00' + 'x'.repeat(64)))), error => error.code === 'THUMBNAIL_UNSUPPORTED' && error.message === 'Not a rosbag (file starts with "MCAP0(")');
  await assert.rejects(findFirstColorFrame(bufferSource(fixture()), {...THUMBNAIL_LIMITS, chunks: 0}), /chunks/);
});

test('cache keys follow the object identity and listing decoration never generates', () => {
  const a = thumbnailCacheKey({provider: 's3', id: 'site/scan/scan.bag', etag: 'abc', size: 10});
  assert.equal(a, thumbnailCacheKey({provider: 's3', id: 'site/scan/scan.bag', etag: 'abc', size: 99}), 'etag wins over size');
  assert.notEqual(a, thumbnailCacheKey({provider: 's3', id: 'site/scan/scan.bag', etag: 'def', size: 10}));
  assert.notEqual(thumbnailCacheKey({provider: 's3', id: 'x/y/z.bag', size: 10}), thumbnailCacheKey({provider: 's3', id: 'x/y/z.bag', size: 11}));
  assert.match(a, /^[a-f0-9]{64}$/);
  assert.deepEqual(parseThumbnailId('rig/orin-1/scan.bag'), {kind: 's3-bag', id: 'rig/orin-1/scan.bag'});
  assert.deepEqual(parseThumbnailId('rig/orin-1'), {kind: 's3-folder', id: 'rig/orin-1'});
  assert.equal(parseThumbnailId('rig/orin-1/thermal.bin'), null);
  assert.equal(parseThumbnailId('../etc/passwd'), null);
  assert.equal(parseThumbnailId('rig/a b/scan.bag'), null);
  const items = decorateThumbnails([
    {provider: 's3', id: 'rig/s1/scan.bag', kind: 'file', sourceType: 'bag', bytes: 42, previewable: true},
    {provider: 's3', id: 'rig/s1/thermal.bin', kind: 'file', sourceType: 'thermal'},
    {provider: 's3', id: 'rig/s1', kind: 'folder', detail: 'bag · thermal · 3 artifacts', previewable: false},
    {provider: 's3', id: 'rig/s2', kind: 'folder', detail: '2 videos · srt', previewable: false},
    {provider: 's3', id: 'rig', kind: 'folder', detail: '5 scans', previewable: false},
    {provider: 'local', id: 'a/scan.bag', kind: 'file', sourceType: 'bag'},
  ]);
  assert.equal(items[0].thumbnail, '/api/thumbnail?id=rig%2Fs1%2Fscan.bag&bytes=42');
  assert.equal(items[1].thumbnail, undefined);
  assert.deepEqual([items[2].thumbnail, items[2].previewable], ['/api/thumbnail?id=rig%2Fs1', true]);
  assert.equal(items[3].thumbnail, undefined);
  assert.equal(items[4].thumbnail, undefined, 'site folders never get a thumbnail');
  assert.equal(items[5].thumbnail, undefined);
});

// The fake registry speaks the same contract as app/lib/sources.mjs: a
// presigned ranged GET answered with 206 + Content-Range + ETag.
function fakeRegistry(objects, {folders = {}} = {}) {
  const calls = [];
  return {calls,
    async content(provider, id, range) {
      assert.equal(provider, 's3');
      const object = objects[id];
      if (!object) return {response: new Response('missing', {status: 404})};
      const match = /^bytes=(\d+)-(\d+)$/.exec(range || '');
      assert.ok(match, 'thumbnails only ever ask for explicit byte ranges');
      const start = Number(match[1]), end = Math.min(Number(match[2]), object.bytes.length - 1);
      calls.push({id, start, end});
      return {response: new Response(object.bytes.subarray(start, end + 1), {status: 206, headers: {'content-range': `bytes ${start}-${end}/${object.bytes.length}`, etag: `"${object.etag}"`}})};
    },
    async list(provider, {prefix}) { return folders[prefix] || []; },
  };
}
const tempDir = () => fs.mkdtempSync(path.join(os.tmpdir(), 'thumb-test-'));

test('service generates once, serves from cache, honours size hints and expires failures', async () => {
  const dir = tempDir();
  const objects = {'rig/s1/scan.bag': {bytes: fixture(), etag: 'e1'}, 'rig/s1/depth.bag': {bytes: fixture({connections: [{id: 0, topic: '/depth', type: 'sensor_msgs/Image'}]}), etag: 'e2'}};
  const registry = fakeRegistry(objects);
  let clock = 1_000_000;
  const logs = [];
  const service = createThumbnailService({dir, registry, now: () => clock, resizeJpeg: null, log: line => logs.push(line)});
  const [first, dup] = await Promise.all([service.get('rig/s1/scan.bag'), service.get('rig/s1/scan.bag')]);
  assert.equal(first.status, 'ok');
  assert.equal(dup, first, 'concurrent requests share one generation');
  const generated = registry.calls.length;
  assert.ok(generated >= 1 && generated <= 3, `bounded reads: ${generated}`);
  assert.ok(fs.existsSync(first.file) && first.file.startsWith(dir));
  const sidecar = JSON.parse(fs.readFileSync(path.join(dir, `${first.key}.json`), 'utf8'));
  assert.equal(sidecar.sourceId, 'rig/s1/scan.bag');
  assert.equal(sidecar.topic, '/cam/color/image_raw');
  assert.equal(sidecar.timeNs, String(T0));
  assert.deepEqual([sidecar.width, sidecar.height, sidecar.etag], [8, 4, 'e1']);
  assert.ok(sidecar.bytesRead > 0 && sidecar.requests === generated);
  assert.equal(first.key, thumbnailCacheKey({provider: 's3', id: 'rig/s1/scan.bag', etag: 'e1'}));
  const again = await service.get('rig/s1/scan.bag', {bytes: objects['rig/s1/scan.bag'].bytes.length});
  assert.equal(again.cached, true);
  assert.equal(registry.calls.length, generated, 'cache hit performs no reads');
  // A different size hint means the listing sees a different object: regenerate.
  await service.get('rig/s1/scan.bag', {bytes: 1});
  assert.ok(registry.calls.length > generated);
  // Failures are cached with a reason and expire.
  const failed = await service.get('rig/s1/depth.bag');
  assert.equal(failed.status, 'failed');
  assert.match(failed.reason, /No colour image topic/);
  assert.equal(failed.statusCode, 404);
  const before = registry.calls.length;
  assert.equal((await service.get('rig/s1/depth.bag')).cached, true);
  assert.equal(registry.calls.length, before, 'cached failure performs no reads');
  clock += THUMBNAIL_LIMITS.failureTtlMs + 1;
  await service.get('rig/s1/depth.bag');
  assert.ok(registry.calls.length > before, 'expired failure is retried');
  const missing = await service.get('rig/s1/gone.bag');
  assert.equal(missing.status, 'failed');
  assert.equal(missing.statusCode, 404);
  assert.equal(missing.code, 'SOURCE_MISSING');
  await assert.rejects(service.get('not a valid id'), error => error.statusCode === 400);
  await assert.rejects(service.get(''), error => error.statusCode === 400);
  // A fresh service on the same directory reuses the persisted index.
  const reopened = createThumbnailService({dir, registry, now: () => clock, resizeJpeg: null});
  const reads = registry.calls.length;
  assert.equal((await reopened.get('rig/s1/scan.bag')).cached, true);
  assert.equal(registry.calls.length, reads);
  assert.ok(logs.some(line => /rig\/s1\/scan.bag/.test(line)));
  fs.rmSync(dir, {recursive: true, force: true});
});

test('folder thumbnails resolve to the first bag with a colour frame and are aliased', async () => {
  const dir = tempDir();
  const objects = {
    'rig/s1/scan-preview.bag': {bytes: fixture({connections: [{id: 0, topic: '/depth', type: 'sensor_msgs/Image'}]}), etag: 'd'},
    'rig/s1/scan.bag': {bytes: fixture(), etag: 'c'},
  };
  const folders = {'rig/s1': [
    {provider: 's3', id: 'rig/s1/scan.bag', name: 'scan.bag', kind: 'file', sourceType: 'bag', bytes: 900},
    {provider: 's3', id: 'rig/s1/scan-preview.bag', name: 'scan-preview.bag', kind: 'file', sourceType: 'bag', bytes: 100},
    {provider: 's3', id: 'rig/s1/thermal.bin', name: 'thermal.bin', kind: 'file', sourceType: 'thermal', bytes: 5},
  ], 'rig/empty': [{provider: 's3', id: 'rig/empty/thermal.bin', name: 'thermal.bin', kind: 'file', sourceType: 'thermal'}]};
  const registry = fakeRegistry(objects, {folders});
  const service = createThumbnailService({dir, registry, resizeJpeg: null});
  const result = await service.get('rig/s1');
  assert.equal(result.status, 'ok');
  assert.equal(result.meta.sourceId, 'rig/s1/scan.bag', 'smallest bag tried first, colour-less bag skipped');
  assert.equal(service._index()['rig/s1'].alias, 'rig/s1/scan.bag');
  const reads = registry.calls.length;
  assert.equal((await service.get('rig/s1')).cached, true);
  assert.equal(registry.calls.length, reads);
  const empty = await service.get('rig/empty');
  assert.equal(empty.status, 'failed');
  assert.match(empty.reason, /no bag/);
  fs.rmSync(dir, {recursive: true, force: true});
});

test('catalog bags use the local file reader and a file-signature key', async () => {
  const dir = tempDir();
  const file = path.join(dir, 'local.bag');
  fs.writeFileSync(file, fixture());
  const capture = {id: 'cat-1', kind: 'bag', path: file};
  const registry = fakeRegistry({});
  const service = createThumbnailService({dir: path.join(dir, 'cache'), registry, getCapture: id => (id === 'cat-1' ? capture : id === 'cat-mcap' ? {id, kind: 'mcap', path: file} : null), resizeJpeg: null});
  const result = await service.get('cat-1');
  assert.equal(result.status, 'ok');
  assert.equal(result.meta.provider, 'catalog');
  assert.equal(registry.calls.length, 0, 'no S3 reads for a cached recording');
  assert.equal(result.key, thumbnailCacheKey({provider: 'catalog', id: 'cat-1', signature: result.meta.signature}));
  await assert.rejects(service.get('cat-mcap'), /rosbag recordings/);
  fs.rmSync(dir, {recursive: true, force: true});
});

test('prefetch is bounded and a newer listing cancels the older queue', async () => {
  const dir = tempDir();
  const registry = fakeRegistry({'rig/s1/scan.bag': {bytes: fixture(), etag: 'p'}});
  const service = createThumbnailService({dir, registry, resizeJpeg: null});
  const items = Array.from({length: 20}, (_, i) => ({id: `rig/s${i}/scan.bag`, thumbnail: `/api/thumbnail?id=rig%2Fs${i}%2Fscan.bag`}));
  assert.equal(service.prefetch(items), THUMBNAIL_LIMITS.prefetch);
  service.cancelPrefetch();
  assert.equal(service.prefetch([]), 0);
  await new Promise(resolve => setTimeout(resolve, 20));
  assert.ok(Object.keys(service._index()).length <= THUMBNAIL_LIMITS.prefetch);
  fs.rmSync(dir, {recursive: true, force: true});
});

test('HTTP seam: image for success, JSON reason for no preview, 400 for a bad id, meta on request', async () => {
  const dir = tempDir();
  const registry = fakeRegistry({'rig/s1/scan.bag': {bytes: fixture(), etag: 'h'}, 'rig/s1/depth.bag': {bytes: fixture({connections: [{id: 0, topic: '/depth', type: 'sensor_msgs/Image'}]}), etag: 'h2'}});
  const service = createThumbnailService({dir, registry, resizeJpeg: null});
  const out = [];
  const json = (res, status, value) => out.push({status, value});
  const sendFile = (req, res, file) => out.push({file});
  await handleThumbnailRequest(service, new URLSearchParams({id: 'rig/s1/scan.bag', bytes: 'abc'}), {}, {}, {json, sendFile});
  assert.ok(out[0].file.endsWith('.png'));
  await handleThumbnailRequest(service, new URLSearchParams({id: 'rig/s1/scan.bag', meta: '1'}), {}, {}, {json, sendFile});
  assert.deepEqual([out[1].status, out[1].value.preview, out[1].value.topic], [200, true, '/cam/color/image_raw']);
  await handleThumbnailRequest(service, new URLSearchParams({id: 'rig/s1/depth.bag'}), {}, {}, {json, sendFile});
  assert.equal(out[2].status, 404);
  assert.match(out[2].value.error, /No colour image topic/);
  assert.equal(out[2].value.preview, false);
  assert.ok(out[2].value.retryAt);
  await handleThumbnailRequest(service, new URLSearchParams({id: 'nope'}), {}, {}, {json, sendFile});
  assert.equal(out[3].status, 400);
  await handleThumbnailRequest(service, new URLSearchParams(), {}, {}, {json, sendFile});
  assert.equal(out[4].status, 400);
  fs.rmSync(dir, {recursive: true, force: true});
});
