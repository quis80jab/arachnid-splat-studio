import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {APP, openRecording} from './weave.mjs';
import {decodeArachnidPayload} from './reader/scan-viewer.js';
import {convertBagToMcap, createBagMcapCache, rgbdPair, convertedTopic, colorClockPairs, clockDomainOf, reclockPoseTopic, ALIGNED_SUFFIX} from './bag-to-mcap.mjs';
import {readPoseTrack} from './recorded-pose-recovery.mjs';
import {sampleRigBag} from './tools/rig_bag_sample.mjs';
import {fileSignature} from './server-history.mjs';

const {field, record, connectionRecord, u8, u32le, u64le, rosTime} = await import(pathToFileURL(path.join(APP, 'test/fixtures/make-bag.mjs')));
const {ROSBAG_MAGIC, OP} = await import(pathToFileURL(path.join(APP, 'lib/rosbag.mjs')));

// Record clocks beyond 2^53 so any Number round-trip would show; header stamps on another clock.
const T0 = 1_700_000_000_000_000_123n, H0 = 1_800_000_000_000_000_777n;
const time = ns => rosTime(Number(ns / 1_000_000_000n), Number(ns % 1_000_000_000n));
const str = v => Buffer.concat([u32le(Buffer.byteLength(v)), Buffer.from(v)]);
const header = (stamp, frame = '', seq = 7) => Buffer.concat([u32le(seq), time(stamp), str(frame)]);
const f64 = values => Buffer.concat(values.map(v => { const b = Buffer.alloc(8); b.writeDoubleLE(v); return b; }));
const f32 = v => { const b = Buffer.alloc(4); b.writeFloatLE(v); return b; };
function image({stamp, width, height, encoding, bpp, pad = 0, fill, tail = null}) {
  const step = width * bpp + pad, data = Buffer.alloc(step * height);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) fill(data, y * step + x * bpp, x, y);
  return Buffer.concat([header(stamp), u32le(height), u32le(width), str(encoding), u8(0), u32le(step), u32le(data.length), data, ...(tail == null ? [] : [f32(tail)])]);
}
function cameraInfo({width, height, fx, fy, cx, cy, model = 'Brown Conrady', D = [0, 0, 0, 0, 0]}) {
  return Buffer.concat([header(H0), u32le(height), u32le(width), str(model), u32le(D.length), f64(D), f64([fx, 0, cx, 0, fy, cy, 0, 0, 1]), Buffer.alloc(72 + 96 + 8 + 16 + 1)]);
}
const transform = (t, q = [0, 0, 0, 1]) => f64([...t, ...q]);
const bgr = (d, o, x, y) => { d[o] = 10 + x; d[o + 1] = 20 + y; d[o + 2] = 30 + x + y; };

/** A real rosbag v2.0 with chunk index + per-message INDEX_DATA (same framing as bag-review.test.mjs). */
function buildBag(connections, messages) {
  const connRecords = connections.map(c => connectionRecord(c.id, c.topic, c.type));
  const bagHeader = index => record([field('op', u8(OP.BAG_HEADER)), field('index_pos', u64le(index)), field('conn_count', u32le(connections.length)), field('chunk_count', u32le(1))]);
  const pos = ROSBAG_MAGIC.length + bagHeader(0).length, inner = [...connRecords], entries = new Map();
  let off = Buffer.concat(inner).length;
  for (const m of messages) {
    const bytes = record([field('op', u8(OP.MESSAGE_DATA)), field('conn', u32le(m.conn)), field('time', time(m.t))], m.data);
    if (!entries.has(m.conn)) entries.set(m.conn, []);
    entries.get(m.conn).push({t: m.t, off}); inner.push(bytes); off += bytes.length;
  }
  const raw = Buffer.concat(inner);
  const chunk = record([field('op', u8(OP.CHUNK)), field('compression', 'none'), field('size', u32le(raw.length))], raw);
  const indexes = [...entries].map(([conn, list]) => record([field('op', u8(OP.INDEX_DATA)), field('ver', u32le(1)), field('conn', u32le(conn)), field('count', u32le(list.length))],
    Buffer.concat(list.map(e => Buffer.concat([time(e.t), u32le(e.off)])))));
  const ts = messages.map(m => m.t), lo = ts.reduce((a, b) => a < b ? a : b), hi = ts.reduce((a, b) => a > b ? a : b);
  const info = record([field('op', u8(OP.CHUNK_INFO)), field('ver', u32le(1)), field('chunk_pos', u64le(pos)), field('start_time', time(lo)), field('end_time', time(hi)), field('count', u32le(entries.size))],
    Buffer.concat([...entries].map(([id, list]) => Buffer.concat([u32le(id), u32le(list.length)]))));
  const tail = Buffer.concat([chunk, ...indexes]);
  return Buffer.concat([Buffer.from(ROSBAG_MAGIC), bagHeader(pos + tail.length), tail, ...connRecords, info]);
}

const IPAD = [
  {id: 0, topic: '/device_0/sensor_1/Color_0/image/data', type: 'sensor_msgs/Image'},
  {id: 1, topic: '/device_0/sensor_0/Depth_0/image/data', type: 'sensor_msgs/Image'},
  {id: 2, topic: '/device_0/sensor_1/Color_0/info/camera_info', type: 'sensor_msgs/CameraInfo'},
  {id: 3, topic: '/device_0/sensor_0/Depth_0/info/camera_info', type: 'sensor_msgs/CameraInfo'},
  {id: 4, topic: '/device_0/sensor_2/Pose_0/pose/transform/data', type: 'geometry_msgs/Transform'},
  {id: 5, topic: '/device_0/sensor_0/Depth_0/tf/1', type: 'geometry_msgs/Transform'},
  {id: 6, topic: '/device_0/sensor_0/Depth_0/image/metadata', type: 'diagnostic_msgs/KeyValue'},
  {id: 7, topic: '/device_0/sensor_1/Color_0/tf/2', type: 'geometry_msgs/Transform'},
];
const GRID = {width: 4, height: 2, fx: 3, fy: 3, cx: 1.5, cy: .5, model: 'None'};
function ipadBag(frames = 3) {
  const m = [{conn: 2, t: T0, data: cameraInfo(GRID)}, {conn: 3, t: T0, data: cameraInfo(GRID)}, {conn: 5, t: T0, data: transform([0, 0, 0])}, {conn: 7, t: T0, data: transform([0, 0, 0])}];
  for (let i = 0; i < frames; i++) {
    const rec = T0 + BigInt(i) * 33_000_000n, stamp = H0 + BigInt(i) * 33_333_333n;
    m.push({conn: 0, t: rec + 1n, data: image({stamp, width: 4, height: 2, encoding: 'bgra8', bpp: 4, pad: 3, fill: (d, o, x, y) => { bgr(d, o, x, y); d[o + 3] = 255; }})});
    m.push({conn: 1, t: rec, data: image({stamp, width: 4, height: 2, encoding: 'mono16', bpp: 2, fill: (d, o, x, y) => d.writeUInt16LE(1000 + 10 * x + y + i, o), tail: .001})});
    m.push({conn: 4, t: rec + 2n, data: transform([i * .1, 0, 0])});
    m.push({conn: 6, t: rec, data: Buffer.concat([str('k'), str('v')])});
  }
  return buildBag(IPAD, m);
}
const D455 = [
  {id: 0, topic: '/device_0/sensor_1/Color_0/image/data', type: 'sensor_msgs/Image'},
  {id: 1, topic: '/device_0/sensor_0/Depth_0/image/data', type: 'sensor_msgs/Image'},
  {id: 2, topic: '/device_0/sensor_1/Color_0/info/camera_info', type: 'sensor_msgs/CameraInfo'},
  {id: 3, topic: '/device_0/sensor_0/Depth_0/info/camera_info', type: 'sensor_msgs/CameraInfo'},
  {id: 4, topic: '/device_0/sensor_0/Depth_0/tf/0', type: 'geometry_msgs/Transform'},
  {id: 5, topic: '/device_0/sensor_1/Color_0/tf/0', type: 'geometry_msgs/Transform'},
  {id: 6, topic: '/device_0/sensor_0/option/Depth_Units/value', type: 'std_msgs/Float32'},
];
function d455Bag({units = true} = {}) {
  const m = [{conn: 2, t: T0, data: cameraInfo({width: 8, height: 4, fx: 6, fy: 6, cx: 3.5, cy: 1.5})}, {conn: 3, t: T0, data: cameraInfo({width: 4, height: 2, fx: 3, fy: 3, cx: 1.5, cy: .5})},
    {conn: 4, t: T0, data: transform([0, 0, 0])}, {conn: 5, t: T0, data: transform([0, 0, 0])}, ...(units ? [{conn: 6, t: T0, data: f32(.001)}] : [])];
  for (let i = 0; i < 2; i++) {
    const rec = T0 + 1000n + BigInt(i) * 33_000_000n;
    m.push({conn: 0, t: rec + 5n, data: image({stamp: H0 + BigInt(i), width: 8, height: 4, encoding: 'rgb8', bpp: 3, fill: bgr})});
    m.push({conn: 1, t: rec, data: image({stamp: H0 + BigInt(i), width: 4, height: 2, encoding: '16UC1', bpp: 2, fill: (d, o) => d.writeUInt16LE(2000, o)})});
  }
  return buildBag(D455, m);
}
const tmp = t => { const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bag-to-mcap-')); t.after(() => fs.rmSync(dir, {recursive: true, force: true})); return dir; };
async function readAll(file) {
  const opened = await openRecording(file), byTopic = new Map();
  try {
    for await (const m of opened.reader.readMessages()) {
      const ch = opened.reader.channelsById.get(m.channelId), schema = opened.reader.schemasById.get(ch.schemaId).name;
      if (!byTopic.has(ch.topic)) byTopic.set(ch.topic, {channel: ch, schema, messages: []});
      byTopic.get(ch.topic).messages.push({logTime: m.logTime, publishTime: m.publishTime, raw: Buffer.from(m.data), decoded: decodeArachnidPayload(schema, ch.messageEncoding, m.data)});
    }
  } finally { await opened.close(); }
  return byTopic;
}

test('iPad-layout bag → canonical MCAP: colour/depth/camera_info/pose round-trip with exact clocks and depth scale', async t => {
  const dir = tmp(t), bag = path.join(dir, 'scan.bag'), out = path.join(dir, 'scan.mcap');
  fs.writeFileSync(bag, ipadBag());
  const manifest = await convertBagToMcap({file: bag, out});
  const all = await readAll(out);
  const color = all.get('/device_0/sensor_1/Color_0/image/data'), depth = all.get('/device_0/sensor_0/Depth_0/image/data');
  assert.equal(color.schema, 'arachnid.sensor.ColorImage'); assert.equal(color.channel.messageEncoding, 'cdr');
  assert.equal(depth.schema, 'arachnid.sensor.DepthImage'); assert.equal(depth.channel.messageEncoding, 'cdr');
  // Exact u64 record clocks as log AND publish time; the header stamp in the payload.
  assert.deepEqual(color.messages.map(m => m.logTime), [0n, 1n, 2n].map(i => T0 + i * 33_000_000n + 1n));
  assert.deepEqual(color.messages.map(m => m.publishTime), color.messages.map(m => m.logTime));
  assert.deepEqual(depth.messages.map(m => m.logTime), [0n, 1n, 2n].map(i => T0 + i * 33_000_000n));
  assert.deepEqual(color.messages.map(m => m.raw.readBigUInt64LE(0)), [0n, 1n, 2n].map(i => H0 + i * 33_333_333n));
  // Pixels: row padding removed, bgra8 kept.
  const c0 = color.messages[0].decoded;
  assert.equal(c0.encoding, 'bgra8'); assert.equal(c0.width, 4); assert.equal(c0.height, 2);
  assert.deepEqual([...Buffer.from(c0.data).subarray(4 * 5, 4 * 5 + 4)], [11, 21, 32, 255]);   // x=1,y=1
  const d1 = depth.messages[1].decoded;
  assert.equal(d1.depth_scale_m, Math.fround(.001)); assert.equal(Buffer.from(d1.data).readUInt16LE((1 * 4 + 2) * 2), 1000 + 20 + 1 + 1);
  // camera_info siblings at <image topic>/camera_info, zero-D pinhole as 'none', source topic recorded.
  const info = all.get('/device_0/sensor_1/Color_0/image/data/camera_info');
  assert.equal(info.schema, 'arachnid.sensor.CameraInfo');
  const ci = JSON.parse(info.messages[0].raw.toString());
  assert.deepEqual([ci.width, ci.height, ci.fx, ci.cx, ci.distortion_model, ci.source_topic], [4, 2, 3, 1.5, 'none', '/device_0/sensor_1/Color_0/info/camera_info']);
  assert.equal(info.channel.metadata.get('source_topic'), '/device_0/sensor_1/Color_0/info/camera_info');
  // Pose track (ARKit recorder layout) → PoseStamped JSON with the exact clock; the static tf is skipped.
  const pose = all.get('/device_0/sensor_2/Pose_0/pose/transform/data');
  assert.equal(pose.schema, 'arachnid.geometry.PoseStamped');
  assert.deepEqual(pose.messages.map(m => m.decoded.translation.x), [0, .1, .2]);
  assert.match(pose.messages[2].raw.toString(), new RegExp(`"timestamp_ns":${T0 + 66_000_002n},`));
  assert.match(pose.channel.metadata.get('camera_convention'), /^arkit/);
  assert.ok(!all.has('/device_0/sensor_0/Depth_0/tf/1') && !all.has('/device_0/sensor_0/Depth_0/image/metadata'));
  assert.ok(manifest.skipped.some(s => s.topic === '/device_0/sensor_0/Depth_0/tf/1' && /static transform/.test(s.reason)));
  // Identical recorded calibration ⇒ registered; recorded in the manifest.
  const pair = rgbdPair(manifest, '/device_0/sensor_1/Color_0/image/data', '/device_0/sensor_0/Depth_0/image/data');
  assert.equal(pair.registered, true); assert.equal(pair.depthTopic, '/device_0/sensor_0/Depth_0/image/data'); assert.match(pair.basis, /identical recorded pinhole calibration/);
  assert.equal(convertedTopic(manifest, '/device_0/sensor_0/Depth_0/image/data').depthScaleM, Math.fround(.001));
});

test('D455-layout bag: depth on another grid is never declared registered; recorded extrinsics give an aligned topic', async t => {
  const dir = tmp(t), bag = path.join(dir, 'rig.bag'), out = path.join(dir, 'rig.mcap');
  fs.writeFileSync(bag, d455Bag());
  const manifest = await convertBagToMcap({file: bag, out});
  const reg = manifest.registration.find(r => r.depthTopic === '/device_0/sensor_0/Depth_0/image/data');
  assert.equal(reg.registered, false); assert.match(reg.reason, /different cameras/);
  const pair = rgbdPair(manifest, '/device_0/sensor_1/Color_0/image/data', '/device_0/sensor_0/Depth_0/image/data');
  assert.equal(pair.aligned, true); assert.equal(pair.depthTopic, '/device_0/sensor_0/Depth_0/image/data' + ALIGNED_SUFFIX);
  const all = await readAll(out), aligned = all.get(pair.depthTopic), alignedInfo = all.get(pair.depthTopic + '/camera_info');
  assert.equal(aligned.messages.length, 2); assert.equal(aligned.channel.metadata.get('registered_to'), '/device_0/sensor_1/Color_0/image/data');
  const a = aligned.messages[0].decoded;
  assert.deepEqual([a.width, a.height], [8, 4]); assert.equal(a.depth_scale_m, Math.fround(.001));
  assert.ok(Buffer.from(a.data).some((_, i) => i % 2 === 0 && Buffer.from(a.data).readUInt16LE(i) === 2000), 'projected 2 m samples land on the colour grid');
  assert.equal(JSON.parse(alignedInfo.messages[0].raw.toString()).width, 8);
  // rgb8 colour stays rgb8 (canonical cdr enum).
  assert.equal(all.get('/device_0/sensor_1/Color_0/image/data').messages[0].decoded.encoding, 'rgb8');
  assert.match(convertedTopic(manifest, '/device_0/sensor_0/Depth_0/image/data').depthScaleSource, /Depth_Units/);
});

test('a librealsense depth stream without recorded units is not converted, and says why', async t => {
  const dir = tmp(t), bag = path.join(dir, 'rig.bag'), out = path.join(dir, 'rig.mcap');
  fs.writeFileSync(bag, d455Bag({units: false}));
  const manifest = await convertBagToMcap({file: bag, out});
  assert.throws(() => convertedTopic(manifest, '/device_0/sensor_0/Depth_0/image/data'), /no metric depth scale: .*Depth_Units\/value is not recorded/);
  assert.throws(() => rgbdPair(manifest, '/device_0/sensor_1/Color_0/image/data', '/device_0/sensor_0/Depth_0/image/data'), /not registered to colour: depth not converted: no metric depth scale/);
  assert.equal(convertedTopic(manifest, '/device_0/sensor_1/Color_0/image/data').role, 'color');
});

test('mcapFor converts once per bag signature, shares a running conversion and re-converts when the bag changes', async t => {
  const dir = tmp(t), bag = path.join(dir, 'scan.bag'), registered = [];
  fs.writeFileSync(bag, ipadBag());
  let conversions = 0;
  const sig = f => { const s = fs.statSync(f, {bigint: true}); return [s.ino, s.size, s.mtimeNs].join(':'); };
  const cache = createBagMcapCache({root: path.join(dir, 'bag-mcap'), fileSignature: sig, register: item => { registered.push(item.id); return item; },
    convert: async args => { conversions++; return convertBagToMcap(args); }});
  const capture = {id: 'cap1', name: 'scan.bag', path: bag, kind: 'bag'}, stages = [];
  const [a, b] = await Promise.all([cache.mcapFor(capture, {onProgress: p => stages.push(p.stage)}), cache.mcapFor(capture)]);
  assert.equal(conversions, 1); assert.equal(a.capture.path, b.capture.path);
  assert.equal(a.capture.id, 'bagmcap-cap1'); assert.equal(a.capture.kind, 'mcap'); assert.equal(a.capture.hidden, true); assert.equal(a.capture.sourceCaptureId, 'cap1');
  assert.ok(stages.some(s => /^Converting rosbag to MCAP · 1\/1$/.test(s)), stages.join(' | '));
  const again = await cache.mcapFor(capture);
  assert.equal(conversions, 1); assert.equal(again.cached, true);
  // MCAP captures pass through untouched.
  assert.deepEqual((await cache.mcapFor({kind: 'mcap', path: '/x.mcap'})).converted, false);
  // A changed bag (new signature) is converted again into the same slot; the old output is replaced.
  fs.writeFileSync(bag, ipadBag(8));
  const changed = await cache.mcapFor(capture);
  assert.equal(conversions, 2); assert.equal(changed.manifest.topics.find(x => x.role === 'color').count, 8);
  assert.equal(fs.readdirSync(path.join(dir, 'bag-mcap')).length, 1);
  // readPoseTrack reads a bag pose track through the same cache.
  const track = await readPoseTrack({file: bag, kind: 'bag', topic: '/device_0/sensor_2/Pose_0/pose/transform/data', mcapFor: cache.mcapFor});
  assert.equal(track.poses.length, 8); assert.equal(track.convention, 'arkit'); assert.equal(track.poses[1].tNs, T0 + 33_000_002n);
  assert.equal(conversions, 2);
});

test('clock bridge: a record-clock pose maps onto the colour header clock through its colour frame', async t => {
  const dir = tmp(t), bag = path.join(dir, 'scan.bag'), out = path.join(dir, 'scan.mcap');
  fs.writeFileSync(bag, ipadBag());
  await convertBagToMcap({file: bag, out});
  const pairs = await colorClockPairs(out, '/device_0/sensor_1/Color_0/image/data');
  assert.equal(clockDomainOf(pairs.map(p => p.header), pairs), 'header');
  assert.equal(clockDomainOf(pairs.map(p => p.record), pairs), 'record');
  const r = await reclockPoseTopic({posePath: out, poseTopic: '/device_0/sensor_2/Pose_0/pose/transform/data', pairs, out: path.join(dir, 'pose.mcap')});
  assert.equal(r.kept, 3); assert.equal(r.dropped, 0);
  const pose = (await readAll(r.out)).get('/device_0/sensor_2/Pose_0/pose/transform/data');
  // pose record = colour record + 1 ns ⇒ header clock = colour header + 1 ns.
  assert.deepEqual(pose.messages.map(m => m.logTime), [0n, 1n, 2n].map(i => H0 + i * 33_333_333n + 1n));
});

test('rig_bag_sample registers an iPad-layout bag (shared grid, identical stamps, per-frame units) for Depth Enhance', async t => {
  const dir = tmp(t), bag = path.join(dir, 'scan.bag');
  fs.writeFileSync(bag, ipadBag(4));
  const r = await sampleRigBag({file: bag, outDir: path.join(dir, 'sample'), maxFrames: 2, colorTopic: '/device_0/sensor_1/Color_0/image/data', depthTopic: '/device_0/sensor_0/Depth_0/image/data'});
  assert.equal(r.registration.registered, true, r.registration.reason);
  assert.equal(r.registration.clockDomain, 'Shared Capture Stamps'); assert.equal(r.report.calibration.depthUnitM, Math.fround(.001));
  assert.match(r.registration.reason, /identity registration/);
  const f = r.frames[0], z = fs.readFileSync(path.join(dir, 'sample', f.sensorDepth));
  assert.ok(Math.abs(z.readFloatLE(0) - 1.0) < 1e-6, 'pixel (0,0) of frame 0 = 1000 units × 1 mm');
  // A D455 layout whose depth clock domain is not tagged still refuses (no identical-stamp proof).
  fs.writeFileSync(bag, d455Bag());
  const d = await sampleRigBag({file: bag, outDir: path.join(dir, 'sample2'), maxFrames: 2, colorTopic: '/device_0/sensor_1/Color_0/image/data', depthTopic: '/device_0/sensor_0/Depth_0/image/data'});
  assert.equal(d.registration.registered, false); assert.match(d.registration.reason, /unverified common capture clock/);
});

test('a conversion cached before a reboot (legacy dev-prefixed manifest signatures) is reused, not re-converted', async t => {
  const dir = tmp(t), bag = path.join(dir, 'scan.bag'); fs.writeFileSync(bag, ipadBag());
  let conversions = 0;
  const cache = createBagMcapCache({root: path.join(dir, 'bag-mcap'), fileSignature, convert: async args => { conversions++; return convertBagToMcap(args); }});
  const capture = {id: 'cap1', name: 'scan.bag', path: bag, kind: 'bag'}, first = await cache.mcapFor(capture);
  assert.equal(conversions, 1);
  const [slot] = fs.readdirSync(path.join(dir, 'bag-mcap')), manifestFile = path.join(dir, 'bag-mcap', slot, 'manifest.json');
  const manifest = JSON.parse(fs.readFileSync(manifestFile, 'utf8')), legacy = sig => '16777231' + sig.slice(2);
  assert.match(manifest.sourceSignature, /^v2:/);
  fs.writeFileSync(manifestFile, JSON.stringify({...manifest, sourceSignature: legacy(manifest.sourceSignature), outputSignature: legacy(manifest.outputSignature)}));
  const again = await cache.mcapFor(capture);
  assert.equal(conversions, 1); assert.equal(again.cached, true); assert.equal(again.capture.path, first.capture.path);
  fs.writeFileSync(bag, ipadBag(8));
  await cache.mcapFor(capture); assert.equal(conversions, 2);
});
