import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {APP} from './weave.mjs';
import {BAG_REVIEW_LIMITS, readBagIndex, readBagMessage} from './bag-review.mjs';
import {BagSource} from './bag-source.js';
import {decodePreviewPixels} from './preview-pixels.js';

const {
  buildBag, field, record, connectionRecord, imageMessage, cameraInfoMessage,
  u8, u32le, u64le, rosTime,
} = await import(pathToFileURL(path.join(APP, 'test/fixtures/make-bag.mjs')));
const {ROSBAG_MAGIC, OP, bufferSource, fileSource, indexBag, readRecordFrame} =
  await import(pathToFileURL(path.join(APP, 'lib/rosbag.mjs')));
const T0 = 1_700_000_000_000_000_123n;
const time = ns => rosTime(Number(ns / 1_000_000_000n), Number(ns % 1_000_000_000n));
const str = value => Buffer.concat([u32le(Buffer.byteLength(value)), Buffer.from(value)]);
const rosHeader = () => Buffer.concat([u32le(1), time(T0), str('camera')]);
const compressedMessage = (format, bytes) => Buffer.concat([rosHeader(), str(format), u32le(bytes.length), bytes]);
const json = value => Buffer.from(JSON.stringify(value));
const mono = () => imageMessage({width: 2, height: 2, encoding: 'mono8', channels: 1, pad: 2, fill: (x, y) => 10 * y + x});
const lz4Literal = bytes => Buffer.concat([
  Buffer.from([0x04, 0x22, 0x4d, 0x18, 0x60, 0x40, 0]),
  u32le((0x80000000 + bytes.length) >>> 0), bytes, u32le(0),
]);

test('recorded ROS Transform is decoded for the SLAM preview, malformed poses refuse',async()=>{
  const data=Buffer.alloc(56);[1,2,3,0,0,0,1].forEach((v,i)=>data.writeDoubleLE(v,i*8));
  const make=bytes=>bufferSource(indexedFixture({connections:[{id:0,topic:'/sensor/Pose_0/pose/transform/data',type:'geometry_msgs/Transform'}],chunks:[[{conn:0,t:T0,data:bytes}]]}).bytes);
  const d=(await readBagMessage(make(data),0,0)).decoded;
  assert.deepEqual([d.tx,d.ty,d.tz,d.qw],[1,2,3,1]);
  await assert.rejects(readBagMessage(make(Buffer.alloc(55)),0,0),/Transform length/);
  await assert.rejects(readBagMessage(make(Buffer.alloc(56)),0,0),/quaternion/);
});

// Real ROS v2 framing via APP's fixture primitives, with actual 12-byte
// INDEX_DATA entries (buildBag itself deliberately leaves that payload empty).
function indexedFixture({
  connections = [{id: 0, topic: '/test', type: 'example/Metadata'}],
  chunks = [[{conn: 0, t: T0, data: json({value: 1})}]],
  codec = 'none', messageIndex = true, declaredSize, offsetDelta = 0,
} = {}) {
  const connRecords = connections.map(c => connectionRecord(c.id, c.topic, c.type));
  const header = index => record([
    field('op', u8(OP.BAG_HEADER)), field('index_pos', u64le(index)),
    field('conn_count', u32le(connections.length)), field('chunk_count', u32le(chunks.length)),
  ]);
  let pos = ROSBAG_MAGIC.length + header(0).length;
  const records = [], infos = [], payloads = [];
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
    const chunk = record([field('op', u8(OP.CHUNK)), field('compression', codec), field('size', u32le(declaredSize ?? raw.length))], stored);
    payloads.push({start: pos + chunk.length - stored.length, length: stored.length});
    infos.push(record([
      field('op', u8(OP.CHUNK_INFO)), field('ver', u32le(1)), field('chunk_pos', u64le(pos)),
      field('start_time', time(messages.reduce((n, m) => m.t < n ? m.t : n, messages[0].t))),
      field('end_time', time(messages.reduce((n, m) => m.t > n ? m.t : n, messages[0].t))),
      field('count', u32le(entries.size)),
    ], Buffer.concat([...entries].map(([id, list]) => Buffer.concat([u32le(id), u32le(list.length)])))));
    records.push(chunk);
    pos += chunk.length;
    if (messageIndex) for (const [conn, list] of entries) {
      const index = record([
        field('op', u8(OP.INDEX_DATA)), field('ver', u32le(1)),
        field('conn', u32le(conn)), field('count', u32le(list.length)),
      ], Buffer.concat([...list].sort((a, b) => a.t < b.t ? -1 : a.t > b.t ? 1 : 0)
        .map(entry => Buffer.concat([time(entry.t), u32le(entry.off + offsetDelta)]))));
      records.push(index);
      pos += index.length;
    }
  }
  return {bytes: Buffer.concat([Buffer.from(ROSBAG_MAGIC), header(pos), ...records, ...connRecords, ...infos]), payloads};
}
function measured(bytes) {
  const source = bufferSource(bytes), reads = [], raw = source.read.bind(source);
  source.read = async (offset, length) => { reads.push({offset, length}); return raw(offset, length); };
  return {source, reads};
}
function overlaps(read, payload) { return read.offset < payload.start + payload.length && read.offset + read.length > payload.start; }

test('APP fixture fallback uses exact message headers and retains padded color/depth/CameraInfo', async () => {
  const {source, reads} = measured(buildBag());
  const index = await readBagIndex(source);
  assert.equal(index.channels.length, 4);
  assert.equal(index.chunkCount, 1);
  assert.doesNotThrow(() => JSON.stringify(index));
  assert.deepEqual(new Map(index.timelines).get(0).map(e => e.t), ['1700000000000000000', '1700000002000000000']);
  const image = (await readBagMessage(source, 0, 1)).decoded;
  assert.equal(image.encoding, 'bgr8');
  assert.equal(image.step, 17);
  assert.equal(image.is_bigendian, 0);
  const pixels = Buffer.from(image.data, 'base64');
  assert.equal(pixels.length, image.height * image.step);
  assert.deepEqual([...pixels.subarray(12, 17)], [238, 238, 238, 238, 238]);
  assert.deepEqual([...decodePreviewPixels(image, pixels).slice(16, 20)], [201, 101, 11, 255]);
  const depth = (await readBagMessage(source, 1, 1)).decoded;
  assert.equal(depth.encoding, '16UC1');
  assert.equal(Buffer.from(depth.data, 'base64').readUInt16LE(8), 28);
  const info = (await readBagMessage(source, 2, 0)).decoded;
  assert.deepEqual(info.json, {width: 848, height: 480, fx: 421.5, fy: 421.5, cx: 424, cy: 240, distortion_model: 'plumb_bob', D: [0, 0, 0, 0, 0]});
  assert.deepEqual((await readBagMessage(source, 3, 0)).decoded, {type: 'diagnostic_msgs/KeyValue', bytes: 9, supported: false});
  assert.ok(reads.every(r => r.length < source.size));
});

test('APP fixture without a trailing index also gets honest per-message times', async () => {
  const index = await readBagIndex(bufferSource(buildBag({withIndex: false})));
  assert.deepEqual(new Map(index.timelines).get(1).map(e => e.t), ['1700000000000000000', '1700000002000000000']);
});

test('INDEX_DATA retains sub-Number nanoseconds, duplicate times, and physical message ordinals', async () => {
  const fixture = indexedFixture({chunks: [[
    {conn: 0, t: T0 + 17n, data: json({value: 'later'})},
    {conn: 0, t: T0, data: json({value: 'first duplicate'})},
    {conn: 0, t: T0, data: json({value: 'second duplicate'})},
    {conn: 0, t: T0 + 1n, data: json({value: 'one ns'})},
  ]]});
  const {source, reads} = measured(fixture.bytes);
  const index = await readBagIndex(source), timeline = new Map(index.timelines).get(0);
  assert.deepEqual(timeline.map(e => e.t), [String(T0), String(T0), String(T0 + 1n), String(T0 + 17n)]);
  assert.deepEqual(timeline.map(e => e.ordinal), [1, 2, 3, 0]);
  assert.ok(reads.every(r => !fixture.payloads.some(p => overlaps(r, p))), 'index must skip all chunk payloads');
  const values = [];
  for (let i = 0; i < timeline.length; i++) {
    const message = await readBagMessage(source, '0', String(i));
    assert.equal(message.timeNs, timeline[i].t);
    assert.ok(Number.isFinite(message.timeMs));
    values.push(message.decoded.json.value);
  }
  assert.deepEqual(values, ['first duplicate', 'second duplicate', 'one ns', 'later']);
  timeline[0].t = '0';
  assert.equal(new Map((await readBagIndex(source)).timelines).get(0)[0].t, String(T0), 'returned index cannot mutate cached state');
});

test('big-endian padded depth retains wire bytes and librealsense trailing data is excluded', async () => {
  const image = imageMessage({width: 2, height: 2, encoding: '16UC1', channels: 2, pad: 3,
    fill: (x, y, c) => c === 0 ? 0x12 : x + y + 1});
  const endian = 16 + 8 + 4 + Buffer.byteLength('16UC1');
  image[endian] = 1;
  const fixture = indexedFixture({connections: [{id: 7, topic: '/depth', type: 'sensor_msgs/Image'}],
    chunks: [[{conn: 7, t: T0, data: Buffer.concat([image, Buffer.from([1, 2, 3, 4])])}]]});
  const d = (await readBagMessage(bufferSource(fixture.bytes), 7, 0)).decoded;
  assert.equal(d.step, 7);
  assert.equal(d.is_bigendian, 1);
  const bytes = Buffer.from(d.data, 'base64');
  assert.equal(bytes.length, 14);
  assert.equal(bytes.readUInt16BE(7), 0x1202);
  assert.deepEqual([...bytes.subarray(4, 7)], [238, 238, 238]);
});

test('lz4 chunk previews compressed images without fabricated dimensions, and metadata remains JSON-safe', async () => {
  const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aPrsAAAAASUVORK5CYII=', 'base64');
  const fixture = indexedFixture({codec: 'lz4', connections: [
    {id: 0, topic: '/compressed', type: 'sensor_msgs/CompressedImage'},
    {id: 1, topic: '/info', type: 'sensor_msgs/CameraInfo'},
  ], chunks: [[
    {conn: 0, t: T0, data: compressedMessage('rgb8; png compressed bgr8', png)},
    {conn: 0, t: T0 + 1n, data: compressedMessage('16UC1; compressedDepth png', png)},
    {conn: 1, t: T0, data: cameraInfoMessage(1, 1, 2, 3, 4, 5)},
  ]]});
  const source = bufferSource(fixture.bytes);
  const d = (await readBagMessage(source, 0, 0)).decoded;
  assert.equal(d.width, undefined);
  assert.equal(d.height, undefined);
  assert.equal(d.encoding, 'png');
  assert.equal(d.compressed, true);
  assert.deepEqual(Buffer.from(d.data, 'base64'), png);
  const refused = (await readBagMessage(source, 0, 1)).decoded;
  assert.equal(refused.supported, false);
  assert.equal(refused.data, undefined);
  assert.match(refused.format, /compressedDepth/);
  assert.equal((await readBagMessage(source, 1, 0)).decoded.fx, 2);
});

test('missing compressed indexes refuse without reading payload; uncompressed fallback has a record budget', async () => {
  const fixture = indexedFixture({codec: 'lz4', messageIndex: false});
  const {source, reads} = measured(fixture.bytes);
  await assert.rejects(readBagIndex(source), {code: 'BAG_INDEX_REQUIRED'});
  assert.ok(reads.every(r => !fixture.payloads.some(p => overlaps(r, p))));
  const many = Array.from({length: BAG_REVIEW_LIMITS.fallbackRecords + 1}, (_, i) => ({conn: 0, t: T0 + BigInt(i), data: Buffer.alloc(0)}));
  await assert.rejects(readBagIndex(bufferSource(indexedFixture({messageIndex: false, chunks: [many]}).bytes)), {code: 'BAG_REVIEW_LIMIT'});
});

test('bounded chunk cache reuses concurrent requests and evicts old chunks', async () => {
  const fixture = indexedFixture({chunks: [0, 1, 2, 3].map(i => [{conn: 0, t: T0 + BigInt(i), data: json({i})}])});
  const {source, reads} = measured(fixture.bytes);
  await readBagIndex(source);
  const chunkReads = () => reads.filter(r => fixture.payloads.some(p => r.offset === p.start && r.length === p.length)).length;
  await Promise.all([0, 0, 0].map(i => readBagMessage(source, 0, i)));
  assert.equal(chunkReads(), 1);
  for (const i of [1, 2, 3]) await readBagMessage(source, 0, i);
  assert.equal(chunkReads(), 4);
  await readBagMessage(source, 0, 0);
  assert.equal(chunkReads(), 5);
});

test('oversized inflation, invalid offsets, truncated pixels, and invalid seek inputs refuse explicitly', async () => {
  const oversized = indexedFixture({codec: 'lz4', declaredSize: BAG_REVIEW_LIMITS.chunkBytes + 1});
  const {source, reads} = measured(oversized.bytes);
  await readBagIndex(source);
  await assert.rejects(readBagMessage(source, 0, 0), {code: 'BAG_REVIEW_LIMIT'});
  assert.ok(reads.every(r => !oversized.payloads.some(p => overlaps(r, p))));
  await assert.rejects(readBagIndex(bufferSource(indexedFixture({offsetDelta: 10000}).bytes)), /offset/);
  const truncated = indexedFixture({connections: [{id: 0, topic: '/image', type: 'sensor_msgs/Image'}], chunks: [[{conn: 0, t: T0, data: mono().subarray(0, -1)}]]});
  await assert.rejects(readBagMessage(bufferSource(truncated.bytes), 0, 0), /Truncated ROS image pixels/);
  await assert.rejects(readBagMessage(source, '', 0), {code: 'BAG_ARGUMENT'});
  await assert.rejects(readBagMessage(source, 0, -1), {code: 'BAG_ARGUMENT'});
  await assert.rejects(readBagMessage(source, 999, 0), {code: 'BAG_MESSAGE_MISSING'});
});

test('BagSource performs only the agreed HTTP requests, hydrates maps, and has an honest no-map track', async () => {
  const fixture = bufferSource(indexedFixture().bytes), requests = [], item = {id: 'S3 /?&= capture.bag', bytes: 1000};
  const fetchImpl = async (url, options) => {
    requests.push({url, options});
    const parsed = new URL(url, 'http://local.test');
    assert.equal(parsed.searchParams.get('id'), item.id);
    const data = parsed.pathname === '/api/bag/index' ? await readBagIndex(fixture)
      : await readBagMessage(fixture, parsed.searchParams.get('channel'), parsed.searchParams.get('index'));
    return new Response(JSON.stringify(data), {headers: {'content-type': 'application/json'}});
  };
  const source = await BagSource.open(item, {fetchImpl});
  assert.equal(source.channels.get(0).messageEncoding, 'ros1');
  assert.equal(source.schemas.get(source.channels.get(0).schemaId).name, 'example/Metadata');
  assert.equal(source.chanTimeline.get(0)[0].t, T0);
  assert.equal(source.chunkCount, 1);
  assert.equal(source.fileSize, 1000);
  assert.equal((await source.indexedMessage(0, 0)).decoded.json.value, 1);
  const track = await source.recordingTrack();
  assert.equal(track.origin, null);
  assert.deepEqual(track.frames, []);
  assert.match(track.source, /unavailable/);
  await assert.rejects(source.indexedMessage(0, 1), /No indexed/);
  assert.equal(requests.length, 2);
  assert.ok(requests.every(r => r.options.method === 'GET'));
  assert.equal(new URL(requests[1].url, 'http://local.test').searchParams.get('index'), '0');
});

test('BagSource propagates endpoint and malformed response errors', async () => {
  await assert.rejects(BagSource.open({id: 'x'}, {fetchImpl: async () => new Response(JSON.stringify({error: 'Reindex this capture'}), {status: 422})}), /Reindex this capture/);
  await assert.rejects(BagSource.open({id: 'x'}, {fetchImpl: async () => new Response('not json', {status: 500})}), /invalid response/);
  await assert.rejects(BagSource.open({id: 'x'}, {fetchImpl: async () => new Response('{}')}), /Invalid bag index/);
});

test('real cached scan-mobile.bag indexes without payload reads and scrubs native color/depth bytes', async t => {
  const file = fileURLToPath(new URL('./workspace/inputs/scan-mobile.bag', import.meta.url));
  // This is a required local acceptance fixture: absence is a failure, not a
  // silently skipped "real-data" test. It is opened read-only throughout.
  const before = fs.statSync(file), direct = fileSource(file);
  t.after(() => direct.close());
  const summary = await indexBag(direct), payloads = [];
  for (const chunk of summary.chunks) {
    const frame = await readRecordFrame(direct, chunk.pos);
    assert.equal(frame.fields.compression.toString(), 'none');
    payloads.push({start: frame.dataOffset, length: frame.dataLength});
  }
  const reads = [], fds = new Set();
  const originalOpen = fs.openSync, originalRead = fs.readSync;
  fs.openSync = function (name, flags, ...args) {
    const fd = originalOpen.call(this, name, flags, ...args);
    if (typeof name === 'string' && path.resolve(name) === file) { assert.equal(flags, 'r'); fds.add(fd); }
    return fd;
  };
  fs.readSync = function (fd, buffer, offset, length, position) {
    if (fds.has(fd)) reads.push({offset: position, length});
    return originalRead.apply(this, arguments);
  };
  let index, indexBytes;
  try {
    index = await readBagIndex(file);
    indexBytes = reads.reduce((sum, r) => sum + r.length, 0);
    assert.ok(indexBytes < 256 * 1024, `metadata reads: ${indexBytes}`);
    assert.ok(reads.every(r => !payloads.some(p => overlaps(r, p))), 'index reads no compressed/uncompressed chunk payload');
    assert.equal(index.channels.length, 100);
    assert.equal(index.chunkCount, 19);
    assert.equal(index.timelines.reduce((n, [, entries]) => n + entries.length, 0), 383);
    const timelines = new Map(index.timelines);
    for (const channel of index.channels.filter(c => /image\/data$/.test(c.topic))) {
      const timeline = timelines.get(channel.id);
      assert.equal(timeline.length, 18);
      for (const frameIndex of [0, Math.floor(timeline.length / 2), timeline.length - 1]) {
        const entry = timeline[frameIndex];
        const message = await readBagMessage(file, channel.id, frameIndex);
        // Independently inspect exact record header and native pixel bytes.
        const header = await readRecordFrame(direct, payloads[entry.chunk].start + entry.off);
        const clock = header.fields.time;
        assert.equal(message.timeNs, String(BigInt(clock.readUInt32LE(0)) * 1_000_000_000n + BigInt(clock.readUInt32LE(4))));
        const raw = await direct.read(header.dataOffset, header.dataLength);
        const headerEnd = 16 + raw.readUInt32LE(12);
        const endianOffset = headerEnd + 12 + raw.readUInt32LE(headerEnd + 8);
        const pixelLength = raw.readUInt32LE(endianOffset + 5);
        assert.deepEqual(Buffer.from(message.decoded.data, 'base64'), raw.subarray(endianOffset + 9, endianOffset + 9 + pixelLength));
        assert.equal(message.decoded.is_bigendian, raw[endianOffset]);
        assert.equal(message.decoded.step * message.decoded.height, pixelLength);
        const n = reads.length;
        await readBagMessage(file, channel.id, frameIndex);
        assert.equal(reads.length, n, 'same chunk is served without disk reads');
      }
    }
  } finally { fs.openSync = originalOpen; fs.readSync = originalRead; }
  const after = fs.statSync(file);
  assert.equal(after.size, before.size);
  assert.equal(after.mtimeMs, before.mtimeMs);
  assert.ok(reads.every(r => r.length <= BAG_REVIEW_LIMITS.chunkBytes));
  t.diagnostic(`Real bag: ${before.size} bytes; ${indexBytes} metadata bytes; 100 channels, 19 chunks, 383 messages; six first/middle/last RGB/depth frames match native bytes.`);
});

test('3.98 GB cached scan.bag fits index and chunk budgets without whole-file reads', async t => {
  const file = process.env.SPLAT_STUDIO_LARGE_BAG_FIXTURE || fileURLToPath(new URL('./workspace/inputs/scan.bag', import.meta.url));
  // This optional real-capture probe is specifically the July 15 3.98 GB rig
  // bag. Older imports reused scan.bag; the current path may hold another take.
  if (!fs.existsSync(file) || (!process.env.SPLAT_STUDIO_LARGE_BAG_FIXTURE && fs.statSync(file).size < 3 * 1024 ** 3)) {
    t.skip('July 15 large rig bag is no longer cached here; set SPLAT_STUDIO_LARGE_BAG_FIXTURE to its retained original.'); return;
  }
  const before = fs.statSync(file), source = fileSource(file);
  t.after(() => source.close());
  const reads = [], rawRead = source.read.bind(source);
  source.read = async (offset, length) => { reads.push({offset, length}); return rawRead(offset, length); };
  const index = await readBagIndex(source);
  const indexReads = [...reads], indexBytes = indexReads.reduce((n, r) => n + r.length, 0);
  assert.equal(index.channels.length, 100);
  assert.equal(index.chunkCount, 2222);
  assert.equal(index.timelines.reduce((n, [, entries]) => n + entries.length, 0), 17888);
  assert.ok(indexBytes < 2 * 1024 * 1024);
  assert.ok(indexReads.every(r => r.length <= 65_532));
  const summary = await indexBag(source), payloads = [];
  let maxChunk = 0;
  for (const chunk of summary.chunks) {
    const frame = await readRecordFrame(source, chunk.pos);
    assert.equal(frame.fields.compression.toString(), 'none');
    maxChunk = Math.max(maxChunk, frame.dataLength, frame.fields.size.readUInt32LE());
    payloads.push({start: frame.dataOffset, length: frame.dataLength});
  }
  assert.ok(maxChunk <= BAG_REVIEW_LIMITS.chunkBytes);
  // Sorted ranges let this stay linear even with thousands of chunk records.
  let p = 0;
  for (const read of indexReads.sort((a, b) => a.offset - b.offset)) {
    while (p < payloads.length && payloads[p].start + payloads[p].length <= read.offset) p++;
    assert.ok(p === payloads.length || !overlaps(read, payloads[p]), 'large index must not read chunk payloads');
  }
  // A single selected frame proves preview viability; the remaining 3.98 GB
  // stays on disk. Capture identity is in this ROS header, not its reused name.
  const channel = index.channels.find(c => /Color_0\/image\/data$/.test(c.topic));
  const entry = new Map(index.timelines).get(channel.id)[0];
  const frame = await readRecordFrame(source, payloads[entry.chunk].start + entry.off);
  const clock = await source.read(frame.dataOffset + 4, 8);
  assert.equal(new Date(clock.readUInt32LE(0) * 1000).toISOString().slice(0, 10), '2026-07-15');
  const message = await readBagMessage(source, channel.id, 0);
  assert.equal(message.decoded.encoding, 'bgr8');
  assert.equal(Buffer.from(message.decoded.data, 'base64').length, message.decoded.step * message.decoded.height);
  assert.ok(reads.reduce((n, r) => n + r.length, 0) < 8 * 1024 * 1024);
  assert.equal(fs.statSync(file).mtimeMs, before.mtimeMs);
  assert.equal(fs.statSync(file).size, before.size);
  t.diagnostic(`Large bag: ${before.size} bytes; ${indexBytes} metadata bytes; ${index.chunkCount} chunks; max chunk ${maxChunk} bytes; capture header 2026-07-15; one selected color frame decoded.`);
});
