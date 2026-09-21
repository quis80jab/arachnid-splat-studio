import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {pathToFileURL} from 'node:url';
import {PNG} from 'pngjs';
import {APP, openRecording, weaveTopics} from './weave.mjs';
import {readBagIndex} from './bag-review.mjs';
import {BagSource} from './bag-source.js';
import {topicIsVisual} from './workspace-state.js';
import {topicEntriesForView} from './workspace-imports.js';
import {openModelRecording} from './model-node-weave.mjs';
import {createModelNodeService} from './model-node-service.mjs';
import {runDepthCommand} from './depth-pipeline.mjs';
import {
  ATH1_MAGIC, THERMAL_TOPIC, THERMAL_SCHEMA, ath1ClockNs, parseAth1, findThermalSidecar, describeThermalSidecar,
  withThermalChannel, readThermalMessage, isThermalChannel, thermalRecordingExtension, thermalJobReport,
  thermalCandidateSource, attachThermalSidecar, stageBagForWeave, thermalAlignment, readHeaderStamps, withThermalChannelAligned,
} from './thermal-sidecar.mjs';
import {thermalSidecarNote} from './thermal-ui.js';

const {buildBag, CONNS} = await import(pathToFileURL(path.join(APP, 'test/fixtures/make-bag.mjs')));
const FFMPEG = process.env.FFMPEG_BIN || '/opt/homebrew/bin/ffmpeg';
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const COLOR_TOPIC = CONNS[0].topic;
// Real sidecar cadence: ~4 fps host-epoch milliseconds with a fractional part.
const T0_MS = 1_781_622_373_304.839, FRAME_MS = [T0_MS, T0_MS + 250.2, T0_MS + 500.4];

/** Independent ATH1 writer following THERMAL-SIDECAR.md, not the parser. */
function writeAth1(frames, {magic = ATH1_MAGIC, truncatedTail = false} = {}) {
  const parts = [Buffer.from(magic, 'latin1')];
  for (const [tMs, jpeg] of frames) {const header = Buffer.alloc(12); header.writeDoubleLE(tMs, 0); header.writeUInt32LE(jpeg.length, 8); parts.push(header, jpeg);}
  if (truncatedTail) {const header = Buffer.alloc(12); header.writeDoubleLE(T0_MS + 750, 0); header.writeUInt32LE(999, 8); parts.push(header, Buffer.from([0xff, 0xd8, 0xff, 0x00]));}
  return Buffer.concat(parts);
}
/** A real hardware-like JPEG: grayscale content in a 3-component (yuvj444p) frame. */
function jpegFrame(width, height, fill, {gray = false} = {}) {
  const raw = Buffer.alloc(width * height); for (let i = 0; i < raw.length; i++) raw[i] = fill(i % width, Math.floor(i / width));
  return execFileSync(FFMPEG, ['-v', 'error', '-f', 'rawvideo', '-pixel_format', 'gray', '-video_size', `${width}x${height}`, '-i', 'pipe:0', '-frames:v', '1', '-pix_fmt', gray ? 'gray' : 'yuvj444p', '-q:v', '2', '-f', 'image2', '-c:v', 'mjpeg', 'pipe:1'], {input: raw, maxBuffer: 1 << 20});
}
const JPEGS = [0, 1, 2].map(i => jpegFrame(8, 6, (x, y) => 40 * i + 8 * y + x));
const FRAMES = FRAME_MS.map((t, i) => [t, JPEGS[i]]);
const expectedNs = tMs => {const whole = Math.floor(tMs); return BigInt(whole) * 1_000_000n + BigInt(Math.round((tMs - whole) * 1e6));};

function temporary(t) {const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'thermal-sidecar-')); t.after(() => fs.rmSync(dir, {recursive: true, force: true})); return dir;}
function fixture(t, {sidecar = true, frames = FRAMES, sidecarName = 'thermal.bin', ...ath1} = {}) {
  const dir = path.join(temporary(t), 'inputs', 'capture'); fs.mkdirSync(dir, {recursive: true});
  const bag = path.join(dir, 'scan.bag'); fs.writeFileSync(bag, buildBag());
  if (sidecar) fs.writeFileSync(path.join(dir, sidecarName), writeAth1(frames, ath1));
  return {dir, bag, capture: {id: 'capture', kind: 'bag', path: bag, name: 'scan.bag', siteId: 'rig-orin-01', scanId: 'orin-2026-06-16T15-06-11Z'}};
}

test('ATH1 clocks convert exactly from f64 epoch milliseconds', () => {
  assert.equal(ath1ClockNs(1_700_000_000_000), 1_700_000_000_000_000_000n);
  assert.equal(ath1ClockNs(1_700_000_000_000.5), 1_700_000_000_000_500_000n);
  for (const tMs of FRAME_MS) {const ns = ath1ClockNs(tMs); assert.ok(Math.abs(Number(ns) / 1e6 - tMs) < 1e-3); assert.equal(ns, expectedNs(tMs));}
  for (const bad of [12.5, 0, -1, NaN, 1e13, '1700000000000']) assert.throws(() => ath1ClockNs(bad), /plausible epoch/);
});

test('parser accepts the documented framing, reports a truncated tail, and refuses everything else', () => {
  const parsed = parseAth1(writeAth1(FRAMES));
  assert.equal(parsed.frames.length, 3); assert.equal(parsed.consumed, parsed.bytes); assert.equal(parsed.truncatedTail, null);
  assert.deepEqual([parsed.width, parsed.height], [8, 6]);
  assert.deepEqual(parsed.frames.map(f => f.ns), FRAME_MS.map(t => String(expectedNs(t))));
  assert.deepEqual(parsed.frames.map(f => f.offset), [16, 16 + JPEGS[0].length + 12, 16 + JPEGS[0].length + 12 + JPEGS[1].length + 12]);
  const truncated = parseAth1(writeAth1(FRAMES, {truncatedTail: true}));
  assert.equal(truncated.frames.length, 3); assert.deepEqual(truncated.truncatedTail, {offset: truncated.consumed, declared: 999, available: 4});
  assert.equal(parseAth1(writeAth1([[T0_MS, jpegFrame(8, 6, () => 7, {gray: true})]])).frames.length, 1, 'single-component JPEGs parse too');
  assert.throws(() => parseAth1(writeAth1(FRAMES, {magic: 'NOPE'})), /ATH1/);
  assert.throws(() => parseAth1(Buffer.from('ATH1')), /no complete frames/);
  assert.throws(() => parseAth1(writeAth1([[T0_MS, Buffer.from('not a jpeg at all')]])), /SOI\/EOI/);
  assert.throws(() => parseAth1(writeAth1([[T0_MS, Buffer.concat([Buffer.from([0xff, 0xd8, 0xff, 0xe0]), Buffer.alloc(8), Buffer.from([0xff, 0xd9])])]])), /record 0/);
  assert.throws(() => parseAth1(writeAth1([[T0_MS + 1, JPEGS[0]], [T0_MS, JPEGS[1]]])), /backwards/);
  assert.throws(() => parseAth1(writeAth1([[12.5, JPEGS[0]]])), /plausible epoch/);
  assert.throws(() => parseAth1(writeAth1([[T0_MS, JPEGS[0]], [T0_MS + 1, jpegFrame(4, 4, () => 1)]])), /geometry/);
});

test('sidecar discovery, description and candidate source', t => {
  const f = fixture(t, {sidecarName: 'scan.thermal.bin'});
  assert.equal(findThermalSidecar(f.bag), path.join(f.dir, 'scan.thermal.bin'));
  const d = describeThermalSidecar(findThermalSidecar(f.bag));
  assert.equal(d.frames.length, 3); assert.equal(d.sha256, sha(writeAth1(FRAMES))); assert.equal(d.format.radiometric, false);
  assert.equal(findThermalSidecar(path.join(f.dir, 'other.bag')), null);
  assert.deepEqual(thermalCandidateSource(f.capture), {provider: 's3', id: 'rig-orin-01/orin-2026-06-16T15-06-11Z/thermal.bin'});
  assert.equal(thermalCandidateSource({id: 'x', path: f.bag}), null);
  fs.writeFileSync(f.bag + '.source.json', JSON.stringify({provider: 's3', sourceId: 'site/scan/scan.bag'}));
  assert.deepEqual(thermalCandidateSource({id: 'x', path: f.bag}), {provider: 's3', id: 'site/scan/thermal.bin'});
});

test('bag index gains a synthetic /thermal/image channel the browser treats as a visual image topic', async t => {
  const f = fixture(t), base = await readBagIndex(f.bag), {index, thermal} = withThermalChannel(f.capture, base);
  assert.equal(base.channels.length, 4); assert.equal(index.channels.length, 5);
  const channel = index.channels.at(-1);
  assert.equal(channel.topic, THERMAL_TOPIC); assert.equal(channel.thermal, true); assert.equal(channel.messageEncoding, 'ath1');
  assert.equal(index.schemas.find(s => s.id === channel.schemaId).name, THERMAL_SCHEMA);
  assert.ok(!base.channels.some(c => c.id === channel.id)); assert.ok(isThermalChannel(index, channel.id)); assert.ok(!isThermalChannel(index, 0));
  const timeline = new Map(index.timelines).get(channel.id);
  assert.deepEqual(timeline.map(e => e.t), FRAME_MS.map(x => String(expectedNs(x)))); assert.deepEqual(timeline.map(e => e.ordinal), [0, 1, 2]);
  assert.equal(thermal.state, 'attached'); assert.equal(thermal.frames, 3); assert.equal(thermal.format.radiometric, false);
  assert.equal(thermal.sidecar.sha256, sha(writeAth1(FRAMES)));
  // Both clocks are absolute host epochs; the fixture bag is at 1.7e9 s so the
  // sidecar (2026) is later and does not overlap. Nothing is re-stamped.
  assert.equal(thermal.alignment.mode, 'epoch'); assert.equal(thermal.alignment.overlaps, false);
  assert.equal(thermal.alignment.bagStartNs, '1700000000000000000'); assert.equal(thermal.alignment.thermalStartNs, String(expectedNs(T0_MS)));
  const nonEpoch = thermalAlignment({timelines: [[0, [{t: '5000000000'}]]]}, {firstNs: thermal.firstNs, lastNs: thermal.lastNs});
  assert.equal(nonEpoch.mode, 'disjoint-clocks');
  // Browser-side classification with the real adapter.
  const source = await BagSource.open({id: 'capture'}, {fetchImpl: async url => {
    const u = new URL(url, 'http://x'); if (u.pathname === '/api/bag/index') return Response.json(index);
    return Response.json(readThermalMessage(f.capture, Number(u.searchParams.get('index'))));
  }});
  const [id, ch] = [...source.channels].find(([, c]) => c.topic === THERMAL_TOPIC);
  assert.equal(source.chanTimeline.get(id)[1].t, expectedNs(FRAME_MS[1]));
  assert.ok(topicIsVisual(ch, source.schemas.get(ch.schemaId).name));
  assert.ok(topicEntriesForView(source).some(([cid]) => cid === id));
  const message = await source.indexedMessage(id, 1);
  assert.equal(message.timeNs, String(expectedNs(FRAME_MS[1]))); assert.equal(message.decoded.encoding, 'jpeg');
  assert.deepEqual(Buffer.from(message.decoded.data, 'base64'), JPEGS[1]);
  assert.deepEqual([message.decoded.width, message.decoded.height], [8, 6]);
  assert.equal(message.decoded.thermal.radiometric, false); assert.match(message.decoded.thermal.temperature, /unavailable/);
  await assert.rejects(source.indexedMessage(id, 3), /No indexed bag message/);
  assert.throws(() => readThermalMessage(f.capture, 3), /No thermal frame/);
  // No sidecar: absent state with a candidate, no synthetic channel.
  const bare = fixture(t, {sidecar: false}), none = withThermalChannel(bare.capture, await readBagIndex(bare.bag));
  assert.equal(none.index.channels.length, 4); assert.equal(none.thermal.state, 'absent'); assert.equal(none.thermal.candidate.id, 'rig-orin-01/orin-2026-06-16T15-06-11Z/thermal.bin');
  assert.throws(() => readThermalMessage(bare.capture, 0), /no attached thermal/);
});

test('model-node recording extension yields thermal frames with exact clocks and payload hashes', async t => {
  const f = fixture(t), recording = await openModelRecording(f.capture);
  try {
    assert.ok(recording.topics.includes(THERMAL_TOPIC)); assert.equal(recording.count(THERMAL_TOPIC), 3); assert.equal(recording.count(COLOR_TOPIC), 2);
    assert.equal(recording.originNs, '1700000000000000000', 'origin is the earliest clock across bag and sidecar');
    const frames = []; for await (const m of recording.messages(THERMAL_TOPIC)) frames.push(m);
    assert.deepEqual(frames.map(m => m.sourceOrdinal), [0, 1, 2]);
    assert.deepEqual(frames.map(m => m.logTime), FRAME_MS.map(x => String(expectedNs(x))));
    assert.deepEqual(frames.map(m => m.publishTime), frames.map(m => m.logTime));
    assert.deepEqual(frames.map(m => m.sourcePayloadSha256), JPEGS.map(sha));
    assert.deepEqual(frames[2].decoded.data, JPEGS[2]); assert.equal(frames[2].decoded.encoding, 'jpeg'); assert.equal(frames[2].decoded.thermal.radiometric, false);
    const coverage = []; for await (const m of recording.messages(THERMAL_TOPIC, {decode: false})) coverage.push(m);
    assert.ok(coverage.every(m => !('decoded' in m)));
    const bare = fixture(t, {sidecar: false}), plain = await openModelRecording(bare.capture);
    try {assert.ok(!plain.topics.includes(THERMAL_TOPIC)); assert.equal(plain.count(THERMAL_TOPIC), 0);} finally {await plain.close();}
    assert.equal(thermalRecordingExtension(bare.capture, await readBagIndex(bare.bag)), null);
    assert.equal(thermalJobReport([{key: '1'}]), null);
    assert.equal(thermalJobReport([{key: '1', thermal: frames[0].decoded.thermal}]).colormap, 'none');
  } finally {await recording.close();}
});

/** Overlay runtime stand-in honouring arachnid.model-node/v1: per-frame data + preview, hashes, dims. */
function fakeRuntime(requests) {
  return async (bin, args, options) => {
    if (!args.includes('--request')) return runDepthCommand(bin, args, options);
    const request = JSON.parse(fs.readFileSync(args[args.indexOf('--request') + 1], 'utf8')); requests.push(request);
    const frames = request.frames.map(frame => {
      const input = PNG.sync.read(fs.readFileSync(frame.input)), {width, height} = input;
      const bytes = PNG.sync.write(input), data = frame.key + '.png', preview = frame.key + '-preview.png';
      fs.writeFileSync(path.join(request.outDir, data), bytes); fs.writeFileSync(path.join(request.outDir, preview), bytes);
      return {key: frame.key, width, height, data, preview, sha256: sha(bytes), report: {fixture: true}};
    });
    fs.writeFileSync(path.join(request.outDir, 'result.json'), JSON.stringify({schema: 'arachnid.model-node/v1', frames,
      model: {id: request.modelId, framework: 'fixture', task: 'segment', architecture: 'fixture', classes: {0: 'bg'}, device: 'cpu', weightsSha256: sha(fs.readFileSync(request.weights))},
      output: {kind: 'image', encoding: 'png', units: 'unitless', metric: false}}));
    return {code: 0};
  };
}

test('model-node service exports thermal frames as 8-bit grayscale-content PNGs and records the mapping', async t => {
  const f = fixture(t), root = path.dirname(path.dirname(f.dir)), weights = path.join(root, 'weights.pt'); fs.writeFileSync(weights, 'fixture weights');
  const registry = new Map([[f.capture.id, f.capture]]), requests = [];
  const service = createModelNodeService({workRoot: root, getCapture: id => registry.get(id), run: fakeRuntime(requests),
    models: {resolveFile: id => ({id, path: weights, bytes: fs.statSync(weights).size, mtime: fs.statSync(weights).mtimeMs, probe: {}})},
    registerOutput: async item => {registry.set(item.id, item); return {id: item.id, kind: item.kind, name: item.name, url: '/x'};}});
  const started = service.submit({captureId: 'capture', topic: THERMAL_TOPIC, modelId: 'fixture.pt', output: 'overlay'});
  await Promise.all(service.managedGroup.tasks.values());
  const job = service.get(started.id);
  assert.equal(job.state, 'done', job.error); assert.equal(job.result.frameCount, 3); assert.equal(job.result.coverage, 'complete');
  assert.equal(job.result.thermal.frames, 3); assert.equal(job.result.thermal.radiometric, false); assert.equal(job.result.thermal.colormap, 'none');
  assert.deepEqual(job.result.thermal.range, {lo: 0, hi: 255, units: '8-bit AGC intensity as encoded'});
  assert.equal(job.result.thermal.sidecarSha256[0], sha(writeAth1(FRAMES)));
  assert.equal(job.result.clocks.firstLogTime, String(expectedNs(T0_MS)));
  const inputs = JSON.parse(fs.readFileSync(path.join(root, 'model-node-runs', job.id, 'inputs.json'), 'utf8'));
  assert.equal(inputs.frames[0].thermal.radiometric, false); assert.equal(inputs.frames[0].sourcePayloadSha256, sha(JPEGS[0]));
  const png = PNG.sync.read(fs.readFileSync(path.join(root, 'model-node-runs', job.id, inputs.frames[1].input)));
  assert.deepEqual([png.width, png.height], [8, 6]);
  for (let i = 0; i < png.data.length; i += 4) assert.ok(Math.abs(png.data[i] - png.data[i + 1]) <= 1 && Math.abs(png.data[i] - png.data[i + 2]) <= 1, 'grayscale content survives decode');
  assert.equal(requests[0].frames.length, 3);
  // The verified output MCAP carries the exact sidecar clocks.
  const out = await openRecording(registry.get('model-' + job.id).path);
  try {const clocks = []; for await (const m of out.reader.readMessages()) clocks.push(m.logTime); assert.deepEqual(clocks, FRAME_MS.map(expectedNs));} finally {await out.close();}
});

test('weave staging writes ROS bytes and the canonical thermal channel, and the woven MCAP reads back exactly', async t => {
  const f = fixture(t), dir = path.join(path.dirname(f.dir), 'outputs');
  await assert.rejects(stageBagForWeave({capture: f.capture, topics: ['/nope'], dir}), /Topic absent/);
  const staged = await stageBagForWeave({capture: f.capture, topics: [COLOR_TOPIC, THERMAL_TOPIC], dir});
  assert.deepEqual(staged.topics, [{topic: COLOR_TOPIC, count: 2}, {topic: THERMAL_TOPIC, count: 3}]); assert.equal(staged.verified.ok, true);
  assert.equal(staged.thermal.frames, 3); assert.equal(staged.thermal.alignment.mode, 'epoch');
  const out = path.join(dir, 'woven.mcap');
  const woven = await weaveTopics({sources: [{id: 'capture', name: 'scan.bag', path: staged.path, topics: [COLOR_TOPIC, THERMAL_TOPIC]}], out});
  assert.equal(woven.messages, 5); assert.equal(woven.verified.ok, true);
  const recording = await openRecording(out);
  try {
    const channels = [...recording.reader.channelsById.values()], byTopic = new Map(channels.map(c => [c.topic, c]));
    const thermal = byTopic.get(THERMAL_TOPIC), color = byTopic.get(COLOR_TOPIC);
    assert.equal(recording.reader.schemasById.get(thermal.schemaId).name, THERMAL_SCHEMA); assert.equal(recording.reader.schemasById.get(thermal.schemaId).encoding, 'jsonschema'); assert.equal(thermal.messageEncoding, 'json');
    assert.equal(thermal.metadata.get('radiometric'), 'false'); assert.equal(thermal.metadata.get('sidecarSha256'), sha(writeAth1(FRAMES)));
    assert.equal(recording.reader.schemasById.get(color.schemaId).name, 'sensor_msgs/Image'); assert.equal(recording.reader.schemasById.get(color.schemaId).encoding, 'ros1msg'); assert.equal(color.messageEncoding, 'ros1');
    const messages = []; for await (const m of recording.reader.readMessages()) messages.push(m);
    const thermals = messages.filter(m => m.channelId === thermal.id), colors = messages.filter(m => m.channelId === color.id);
    assert.equal(thermals.length, 3); assert.equal(colors.length, 2);
    thermals.forEach((m, i) => {
      const ns = expectedNs(FRAME_MS[i]), text = Buffer.from(m.data).toString('utf8'), payload = JSON.parse(text);
      assert.equal(m.logTime, ns); assert.equal(m.publishTime, ns); assert.equal(m.sequence, i);
      assert.equal(/"timestamp_ns":(\d+)/.exec(text)[1], String(ns), 'exact digits in the canonical integer field');
      assert.equal(payload.encoding, 'jpeg'); assert.equal(payload.frame_id, 'thermal'); assert.deepEqual([payload.width, payload.height], [8, 6]);
      assert.deepEqual(Buffer.from(payload.data, 'base64'), JPEGS[i], 'JPEG bytes unchanged');
    });
    // ROS payloads are the bag's bytes; record time → logTime, header stamp → publishTime.
    const original = await openModelRecording(f.capture), sources = [];
    try {for await (const m of original.messages(COLOR_TOPIC, {decode: false})) sources.push(m);} finally {await original.close();}
    colors.forEach((m, i) => {
      assert.equal(String(m.logTime), sources[i].logTime); assert.equal(String(m.publishTime), sources[i].publishTime); assert.equal(m.sequence, sources[i].sequence);
      assert.equal(sha(Buffer.from(m.data)), sources[i].sourcePayloadSha256);
    });
    assert.deepEqual(messages.map(m => m.logTime), [...messages.map(m => m.logTime)].sort((a, b) => a < b ? -1 : a > b ? 1 : 0), 'merged in exact clock order');
  } finally {await recording.close();}
  const bare = fixture(t, {sidecar: false});
  await assert.rejects(stageBagForWeave({capture: bare.capture, topics: [THERMAL_TOPIC], dir}), /no attached thermal/);
});

test('attach downloads, validates and records provenance; invalid sidecars leave nothing behind', async t => {
  const f = fixture(t, {sidecar: false}), bytes = writeAth1(FRAMES, {truncatedTail: true});
  const registry = {calls: [], async content(provider, id) {this.calls.push([provider, id]); return {kind: 'response', response: new Response(bytes, {headers: {'content-length': String(bytes.length)}})};}};
  const attached = await attachThermalSidecar({registry, capture: f.capture});
  assert.deepEqual(registry.calls, [['s3', 'rig-orin-01/orin-2026-06-16T15-06-11Z/thermal.bin']]);
  assert.equal(attached.path, path.join(f.dir, 'thermal.bin')); assert.deepEqual(fs.readFileSync(attached.path), bytes);
  const provenance = JSON.parse(fs.readFileSync(attached.path + '.source.json', 'utf8'));
  assert.equal(provenance.sha256, sha(bytes)); assert.equal(provenance.bytes, bytes.length); assert.equal(provenance.frames, 3); assert.equal(provenance.truncatedTail.declared, 999);
  assert.deepEqual(attached.catalog, {relativePath: 'thermal.bin', bytes: bytes.length, sha256: sha(bytes), frames: 3});
  const {thermal} = withThermalChannel(f.capture, await readBagIndex(f.bag));
  assert.equal(thermal.state, 'attached'); assert.equal(thermal.sidecar.provenance.sha256, sha(bytes)); assert.deepEqual(thermal.truncatedTail, provenance.truncatedTail);
  await assert.rejects(attachThermalSidecar({registry, capture: f.capture}), /already attached/);
  const bad = fixture(t, {sidecar: false}), badRegistry = {async content() {return {kind: 'response', response: new Response(Buffer.from('ATH1junkjunkjunkjunk'))};}};
  await assert.rejects(attachThermalSidecar({registry: badRegistry, capture: bad.capture}), /ATH1|JPEG/);
  assert.ok(!fs.existsSync(path.join(bad.dir, 'thermal.bin'))); assert.ok(!fs.existsSync(path.join(bad.dir, 'thermal.bin.part')));
  await assert.rejects(attachThermalSidecar({registry, capture: {id: 'x', kind: 'bag', path: bad.bag}}), /no S3 scan provenance/);
});

// A librealsense-style bag: relative record times, host-epoch std_msgs/Header stamps.
const {field, record, connectionRecord, u8, u32le, u64le, rosTime} = await import(pathToFileURL(path.join(APP, 'test/fixtures/make-bag.mjs')));
const {ROSBAG_MAGIC, OP} = await import(pathToFileURL(path.join(APP, 'lib/rosbag.mjs')));
function rosImage({seq, stampNs, width = 2, height = 1}) {
  const str = v => Buffer.concat([u32le(Buffer.byteLength(v)), Buffer.from(v)]), pixels = Buffer.alloc(width * height * 3, seq);
  return Buffer.concat([u32le(seq), rosTime(Number(stampNs / 1_000_000_000n), Number(stampNs % 1_000_000_000n)), str('camera'), u32le(height), u32le(width), str('bgr8'), u8(0), u32le(width * 3), u32le(pixels.length), pixels]);
}
const relTime = ns => rosTime(Number(ns / 1_000_000_000n), Number(ns % 1_000_000_000n));
function relativeBag(messages) {
  const conn = connectionRecord(0, '/device_0/sensor_1/Color_0/image/data', 'sensor_msgs/Image');
  const inner = [conn]; let off = conn.length; const entries = [];
  for (const m of messages) {const bytes = record([field('op', u8(OP.MESSAGE_DATA)), field('conn', u32le(0)), field('time', relTime(m.recordNs))], m.data); entries.push({t: m.recordNs, off}); inner.push(bytes); off += bytes.length;}
  const raw = Buffer.concat(inner), chunk = record([field('op', u8(OP.CHUNK)), field('compression', 'none'), field('size', u32le(raw.length))], raw);
  const header = index => record([field('op', u8(OP.BAG_HEADER)), field('index_pos', u64le(index)), field('conn_count', u32le(1)), field('chunk_count', u32le(1))]);
  const pos = ROSBAG_MAGIC.length + header(0).length;
  const index = record([field('op', u8(OP.INDEX_DATA)), field('ver', u32le(1)), field('conn', u32le(0)), field('count', u32le(entries.length))], Buffer.concat(entries.map(e => Buffer.concat([relTime(e.t), u32le(e.off)]))));
  const info = record([field('op', u8(OP.CHUNK_INFO)), field('ver', u32le(1)), field('chunk_pos', u64le(pos)), field('start_time', relTime(entries[0].t)), field('end_time', relTime(entries.at(-1).t)), field('count', u32le(1))], Buffer.concat([u32le(0), u32le(entries.length)]));
  return Buffer.concat([Buffer.from(ROSBAG_MAGIC), header(pos + chunk.length + index.length), chunk, index, conn, info]);
}

test('relative-clock bags align through their epoch header stamps; nothing is re-stamped', async t => {
  const stamp0 = expectedNs(T0_MS) + 500_000_000n, stamp1 = stamp0 + 2_000_000_000n; // first frame 0.5 s after the first thermal record
  const bag = relativeBag([{recordNs: 1n, data: rosImage({seq: 7, stampNs: stamp0})}, {recordNs: 2_000_000_001n, data: rosImage({seq: 8, stampNs: stamp1})}]);
  const dir = path.join(temporary(t), 'inputs', 'rel'); fs.mkdirSync(dir, {recursive: true});
  const file = path.join(dir, 'scan.bag'); fs.writeFileSync(file, bag); fs.writeFileSync(path.join(dir, 'thermal.bin'), writeAth1(FRAMES));
  const capture = {id: 'rel', kind: 'bag', path: file, name: 'scan.bag'}, index = await readBagIndex(file);
  const plain = withThermalChannel(capture, index);
  assert.equal(plain.thermal.alignment.mode, 'disjoint-clocks');
  const stamps = await readHeaderStamps(capture, index);
  assert.deepEqual(stamps, {topic: '/device_0/sensor_1/Color_0/image/data', firstNs: String(stamp0), lastNs: String(stamp1), firstRecordNs: '1', lastRecordNs: '2000000001', frames: 2});
  const aligned = await withThermalChannelAligned(capture, index), a = aligned.thermal.alignment;
  assert.equal(a.mode, 'epoch-via-header-stamps'); assert.equal(a.overlaps, true);
  assert.equal(a.headerStamps.recordToEpochOffsetNs, String(stamp0 - 1n));
  assert.ok(Math.abs(a.thermalStartVsFirstFrameSec + 0.5) < 1e-6);
  assert.ok(Math.abs(a.overlapSec - 0.0004) < 1e-3, 'thermal spans 0.5004 s; frames start 0.5 s in');
  assert.equal(new Map(aligned.index.timelines).get(aligned.thermal.channelId)[0].t, FRAMES[0][0] && String(expectedNs(T0_MS)), 'timeline keeps the sidecar clock');
  assert.equal(new Map(aligned.index.timelines).get(0)[0].t, '1', 'bag timeline keeps its relative clock');
  assert.match(thermalSidecarNote({state: 'attached', frames: 3, width: 8, height: 6, alignment: a}), /epoch via sensor_1\/Color_0 header stamps · starts -0\.50 s from first frame/);
  // Pure report: header stamps that are not epoch fall back to disjoint clocks.
  assert.equal(thermalAlignment(index, describeThermalSidecar(findThermalSidecar(file)), {topic: '/x', firstNs: '5', lastNs: '9', firstRecordNs: '1', lastRecordNs: '2'}).mode, 'disjoint-clocks');
  // Staging carries the same evidence into the woven channel metadata.
  const staged = await stageBagForWeave({capture, topics: [THERMAL_TOPIC, '/device_0/sensor_1/Color_0/image/data'], dir: path.join(dir, 'out')});
  assert.equal(staged.thermal.alignment.mode, 'epoch-via-header-stamps');
  const rec = await openRecording(staged.path);
  try {const th = [...rec.reader.channelsById.values()].find(c => c.topic === THERMAL_TOPIC); assert.equal(JSON.parse(th.metadata.get('alignment')).mode, 'epoch-via-header-stamps');
    const colors = []; for await (const m of rec.reader.readMessages({topics: ['/device_0/sensor_1/Color_0/image/data']})) colors.push(m);
    assert.deepEqual(colors.map(m => [m.logTime, m.publishTime, m.sequence]), [[1n, stamp0, 7], [2_000_000_001n, stamp1, 8]]);
  } finally {await rec.close();}
});
