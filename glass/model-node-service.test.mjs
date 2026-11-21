import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash, randomUUID} from 'node:crypto';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
import {PNG} from 'pngjs';
import {APP, openRecording} from './weave.mjs';
import {createModelNodeService} from './model-node-service.mjs';
import {openModelRecording} from './model-node-weave.mjs';
import {DEPTH_MODEL_PROFILES, runDepthCommand} from './depth-pipeline.mjs';
import {decodeArachnidPayload} from './reader/scan-viewer.js';
import {encodePng} from './tools/rig_bag_sample.mjs';

const {McapWriter} = createRequire(path.join(APP, 'package.json'))('@mcap/core');
const bag = await import(pathToFileURL(path.join(APP, 'test/fixtures/make-bag.mjs')));
const ros = await import(pathToFileURL(path.join(APP, 'lib/rosbag.mjs')));
const T = 1_700_000_000_000_000_123n;
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const json = value => Buffer.from(JSON.stringify(value));
const png = (width = 2, height = 2) => encodePng({width, height, data: Buffer.alloc(width * height * 3, 83)});
function temporary(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'model-node-service-'));
  t.after(() => fs.rmSync(dir, {recursive: true, force: true})); return dir;
}
async function makeMcap(file, {count = 3, compressed = false, cdr = false, bgra = false, malformed = false} = {}) {
  const parts = []; let position = 0n;
  const writer = new McapWriter({writable: {position: () => position, write: async bytes => {parts.push(Buffer.from(bytes)); position += BigInt(bytes.length);}},
    useChunks: true, useChunkIndex: true, useMessageIndex: true, useStatistics: true, useSummaryOffsets: true, chunkSize: 1024});
  await writer.start({profile: 'arachnid', library: 'model-node-fixture'});
  const schemaId = await writer.registerSchema({name: 'arachnid.sensor.ColorImage', encoding: cdr ? 'ros2msg' : 'jsonschema', data: json({type: 'object'})});
  const channelId = await writer.registerChannel({topic: '/image', messageEncoding: cdr ? 'cdr' : 'json', schemaId, metadata: new Map()});
  const messages = [];
  for (let i = 0; i < count; i++) {
    const logTime = i < 2 ? T : T + BigInt(i - 1), publishTime = T - 10n + BigInt(i), sequence = 0xffffffff - i;
    // Two BGR rows with distinct padding; padding must never enter inference.
    const bytes = Buffer.from(bgra ? [1 + i, 2, 3, 255, 4, 5, 6, 255, 238, 238, 7, 8, 9, 255, 10, 11, 12, 255, 238, 238] : [1 + i, 2, 3, 4, 5, 6, 238, 238, 7, 8, 9, 10, 11, 12, 238, 238]);
    let data = json({width: 2, height: 2, encoding: bgra ? 'bgra8' : 'bgr8', step: bgra ? 10 : 8, data: bytes.toString('base64')});
    if (compressed) data = json({width: 2, height: 2, encoding: 'png', data: png().toString('base64')});
    if (malformed && i === count - 1) data = json({width: 2, height: 2, encoding: 'bgr8', step: 8, data: 'AA=='});
    if (cdr) {
      // Actual ARACHNID packed LE: u64 time, u16 frame_id length,
      // u32 width/height, u8 encoding, u32 pixel-array length. No alignment.
      const row = bgra ? 8 : 6, stride = row + 2, packed = Buffer.concat([bytes.subarray(0, row), bytes.subarray(stride, stride + row)]);
      const header = Buffer.alloc(23); header.writeBigUInt64LE(logTime, 0); header.writeUInt16LE(0, 8);
      header.writeUInt32LE(2, 10); header.writeUInt32LE(2, 14); header[18] = bgra ? 2 : 0; header.writeUInt32LE(packed.length, 19);
      data = Buffer.concat([header, packed]);
    }
    const message = {channelId, sequence, logTime, publishTime, data}; messages.push(message); await writer.addMessage(message);
  }
  await writer.end(); fs.writeFileSync(file, Buffer.concat(parts)); return messages;
}

function fakeRuntime({mutate = () => {}, requests = [], block} = {}) {
  return async (bin, args, options) => {
    if (!args.includes('--request')) return runDepthCommand(bin, args, options);
    const request = JSON.parse(fs.readFileSync(args[args.indexOf('--request') + 1], 'utf8')); requests.push({request, bin, options});
    if (block) return block(request, options);
    const output = {kind: request.output === 'overlay' ? 'image' : request.output, encoding: request.output === 'depth' ? '32FC1' : request.output === 'json' ? 'json' : 'png',
      units: request.output === 'depth' ? 'relative' : 'unitless', metric: false};
    const model = {id: request.modelId, framework: 'fixture', task: request.output === 'depth' ? 'depth' : 'segment', architecture: 'fixture-native-images', classes: {0: 'background', 1: 'target'}, device: request.device === 'auto' ? 'cpu' : request.device, weightsSha256: request.weights ? sha(fs.readFileSync(request.weights)) : null};
    if (request.adapter === 'depth-anything') {
      const profile = DEPTH_MODEL_PROFILES[request.modelId];
      Object.assign(model, {framework: profile.producer, architecture: request.modelId, classes: [],
        modelRepository: profile.modelRepository, modelRevision: profile.modelRevision, codeRevision: profile.codeRevision,
        runtime: {checkpointSha256: profile.checkpointSha256}});
    }
    const frames = request.frames.map(frame => {
      const input = PNG.sync.read(fs.readFileSync(frame.input)), {width, height} = input;
      let bytes, extension = '.png';
      if (request.output === 'depth') {bytes = Buffer.alloc(width * height * 4); for (let i = 0; i < width * height; i++) bytes.writeFloatLE(i + .5, i * 4); extension = '.bin';}
      else if (request.output === 'json') {bytes = json({detections: [{class: 1, confidence: .75}]}); extension = '.json';}
      else if (['labels', 'confidence'].includes(request.output)) bytes = encodePng({width, height, data: Buffer.alloc(width * height, 1), bitDepth: 8, colorType: 0});
      else {input.data[0] = 255 - input.data[0]; bytes = PNG.sync.write(input);}
      const data = frame.key + extension, preview = frame.key + '-preview.png';
      fs.writeFileSync(path.join(request.outDir, data), bytes); fs.writeFileSync(path.join(request.outDir, preview), PNG.sync.write(input));
      return {key: frame.key, width, height, data, preview, sha256: sha(bytes), report: {fixture: true, finite: true}};
    });
    const report = {schema: 'arachnid.model-node/v1', model, output, frames};
    await mutate({request, report, options});
    fs.writeFileSync(path.join(request.outDir, 'result.json'), JSON.stringify(report));
    return {code: 0};
  };
}
async function setup(t, {runtime = {}, source = {}, kind = 'mcap', env = {}} = {}) {
  const root = temporary(t), file = path.join(root, 'source.' + kind), weights = path.join(root, 'weights.pt');
  const original = kind === 'mcap' ? await makeMcap(file, source) : null;
  fs.writeFileSync(weights, 'fixture model weights');
  const capture = {id: 'capture', kind, path: file, name: 'fixture.' + kind}, registry = new Map([[capture.id, capture]]), registrations = [];
  const models = {resolveFile: id => ({id, path: weights, bytes: fs.statSync(weights).size, mtime: fs.statSync(weights).mtimeMs, probe: {ok: true}})};
  const options = {workRoot: root, models, getCapture: id => registry.get(id), env, run: fakeRuntime(runtime), registerOutput: async item => {
    assert.ok(fs.existsSync(item.path)); registrations.push(item); registry.set(item.id, item);
    return {id: item.id, kind: item.kind, name: item.name, url: '/api/content/' + item.id};
  }};
  const service = createModelNodeService(options), submit = (spec = {}) => service.submit({captureId: capture.id, topic: '/image', modelId: 'fixture.pt', ...spec});
  const finish = async job => {await Promise.all(service.managedGroup.tasks.values()); return service.get(job.id);};
  return {root, file, weights, capture, original, service, submit, finish, registrations, registry, options};
}
async function messages(file) {
  const recording = await openRecording(file), out = [];
  try {for await (const message of recording.reader.readMessages()) out.push(message); return out;}
  finally {await recording.close();}
}

test('whole-topic service extracts actual padded images, preserves duplicate u64 clocks and sequences, and publishes only verified MCAP', async t => {
  const requests = [], f = await setup(t, {runtime: {requests}}), pending = f.submit();
  assert.equal(pending.request.maxFrames, 0); assert.equal(pending.output, undefined);
  const job = await f.finish(pending); assert.equal(job.state, 'done', job.error);
  assert.equal(job.result.frameCount, 3); assert.equal(job.result.totalFrames, 3); assert.equal(job.result.coverage, 'complete');
  assert.equal(requests.length, 1); assert.deepEqual(requests[0].request.frames.map(f => f.key), ['000001', '000002', '000003']);
  assert.ok(requests[0].bin.endsWith('/.venvs/crackseg/bin/python')); assert.ok(requests[0].options.timeoutMs > 0);
  assert.deepEqual(job.result.frames.map(f => f.sourceOrdinal), [0, 1, 2]);
  assert.deepEqual(job.result.frames.map(f => f.timestampNs), [String(T), String(T), String(T + 1n)]);
  assert.match(job.result.frames[1].preview, /\/api\/model-nodes\/runs\/.+\/artifact\?path=prediction\/000002-preview.png$/);
  assert.match(job.result.frames[1].input, /artifact\?path=inputs\/000002.png$/);
  const input = PNG.sync.read(fs.readFileSync(f.service.artifact(job.id, 'inputs/000001.png')));
  assert.deepEqual([...input.data], [3, 2, 1, 255, 6, 5, 4, 255, 9, 8, 7, 255, 12, 11, 10, 255]);
  const output = await messages(f.service.artifact(job.id, 'output.mcap'));
  assert.equal(output.length, f.original.length); assert.equal(f.registrations.length, 1);
  output.forEach((m, i) => {
    assert.equal(m.logTime, f.original[i].logTime); assert.equal(m.publishTime, f.original[i].publishTime); assert.equal(m.sequence, f.original[i].sequence);
    const payload = decodeArachnidPayload('arachnid.model.Image', 'json', m.data);
    assert.equal(payload.source.sourceOrdinal, i); assert.equal(payload.source.logTime, String(m.logTime)); assert.equal(payload.source.publishTime, String(m.publishTime));
    assert.equal(sha(payload.data), sha(fs.readFileSync(f.service.artifact(job.id, `prediction/00000${i + 1}.png`))));
  });
  assert.equal(job._proof, undefined); assert.equal(job.report.frames[0].data, undefined);
  assert.equal(job.result.verified.indexedReopen, true); assert.equal(job.result.verified.exactClocks, true);
  const restored = createModelNodeService(f.options);
  assert.equal(restored.get(job.id).state, 'done'); assert.equal(restored.list('capture').length, 1); assert.equal(restored.list('other').length, 0);
  job.result.frames.pop(); assert.equal(f.service.get(job.id).result.frames.length, 3, 'public job mutation cannot alter verification state');
});

test('explicit first-N preview uses first ordinals; exact frameIndex ignores rounded range and persists nodeId/device', async t => {
  const requests = [], f = await setup(t, {runtime: {requests}});
  const first = await f.finish(f.submit({maxFrames: 2}));
  assert.equal(first.state, 'done', first.error); assert.equal(first.result.coverage, 'partial'); assert.equal(first.result.windowComplete, false);
  assert.deepEqual(first.result.frames.map(f => f.sourceOrdinal), [0, 1]);
  const nodeId = randomUUID(), exact = await f.finish(f.submit({maxFrames: 1, frameIndex: 1, startSec: 99.999999999, durationSec: 1, nodeId, device: 'cpu'}));
  assert.equal(exact.state, 'done', exact.error); assert.equal(exact.request.nodeId, nodeId); assert.equal(exact.request.frameIndex, 1);
  assert.deepEqual(exact.result.frames.map(f => f.sourceOrdinal), [1]); assert.equal(exact.result.frames[0].timestampNs, String(T));
  assert.equal(exact.result.window.rangeIgnored, true); assert.equal(exact.result.windowComplete, false); assert.equal(requests[1].request.device, 'cpu');
  const input = PNG.sync.read(fs.readFileSync(f.service.artifact(exact.id, 'inputs/000001.png'))); assert.equal(input.data[2], 2);
  assert.equal(createModelNodeService(f.options).get(exact.id).request.nodeId, nodeId);
  assert.throws(() => f.submit({frameIndex: 1}), /maxFrames=1/);
  const absent = await f.finish(f.submit({maxFrames: 1, frameIndex: 3})); assert.equal(absent.state, 'failed'); assert.match(absent.error, /outside/);
});

test('valid compressed source PNG is decoded through ffmpeg without browser input', async t => {
  const f = await setup(t, {source: {compressed: true, count: 1}}), job = await f.finish(f.submit());
  assert.equal(job.state, 'done', job.error); assert.equal(job.result.frameCount, 1);
});

for (const source of [{bgra: true}, {cdr: true}, {bgra: true, cdr: true}]) test(`native padded/packed image processing ${JSON.stringify(source)}`, async t => {
  const f = await setup(t, {source: {...source, count: 1}}), job = await f.finish(f.submit({outputTopic: '/nn/source/node1234'}));
  assert.equal(job.state, 'done', job.error); assert.equal(job.result.outputTopic, '/nn/source/node1234');
  const input = PNG.sync.read(fs.readFileSync(f.service.artifact(job.id, 'inputs/000001.png')));
  assert.deepEqual([...input.data], [3, 2, 1, 255, 6, 5, 4, 255, 9, 8, 7, 255, 12, 11, 10, 255]);
});

test('built-in da3-small uses the pinned descriptor and mandatory runtime checkpoint hash, never the uploaded-model registry', async t => {
  for (const failure of [null, 'missing hash', 'wrong hash', 'wrong revision']) {
    const requests = [], f = await setup(t, {source: {count: 1}, runtime: {requests, mutate: ({report}) => {
      if (failure === 'missing hash') delete report.model.runtime.checkpointSha256;
      if (failure === 'wrong hash') report.model.runtime.checkpointSha256 = '0'.repeat(64);
      if (failure === 'wrong revision') report.model.modelRevision = 'wrong';
    }}});
    f.options.models.resolveFile = () => {throw Error('Built-in depth must not query private registry weights');};
    const job = await f.finish(f.submit({adapter: 'depth-anything', modelId: 'da3-small', output: 'depth'}));
    assert.equal(requests[0].request.weights, undefined); assert.equal(Object.hasOwn(requests[0].request, 'weights'), false);
    assert.ok(requests[0].bin.endsWith('/.venvs/depth-anything/bin/python'));
    assert.equal(job.state, failure ? 'failed' : 'done', job.error);
    if (failure) {assert.match(job.error, /pinned|checkpoint/); assert.equal(f.registrations.length, 0);}
    else {assert.equal(job.result.model.sha256, DEPTH_MODEL_PROFILES['da3-small'].checkpointSha256); assert.equal(createModelNodeService(f.options).get(job.id).state, 'done');}
  }
});

test('runtime overlay units=null follows the runtime contract', async t => {
  const f = await setup(t, {source: {count: 1}, runtime: {mutate: ({report}) => {report.output.units = null;}}}), job = await f.finish(f.submit());
  assert.equal(job.state, 'done', job.error); assert.equal(job.report.output.units, null);
});

test('partial runs decode only selected images; a full run refuses a malformed later source frame', async t => {
  const f = await setup(t, {source: {malformed: true}});
  const preview = await f.finish(f.submit({frameIndex: 0, maxFrames: 1})); assert.equal(preview.state, 'done', preview.error);
  const full = await f.finish(f.submit()); assert.equal(full.state, 'failed'); assert.match(full.error, /Truncated|stride/); assert.equal(full.output, undefined);
});

for (const output of ['labels', 'confidence', 'depth', 'json']) test(`native ${output} artifacts pass encoding/hash gates and indexed payload comparison`, async t => {
  const f = await setup(t, {source: {count: 1}}), job = await f.finish(f.submit({output}));
  assert.equal(job.state, 'done', job.error);
  const m = (await messages(f.service.artifact(job.id, 'output.mcap')))[0], payload = JSON.parse(Buffer.from(m.data).toString());
  assert.equal(payload.representation, output); assert.equal(payload.metric, false);
  if (output === 'depth') {assert.equal(payload.encoding, '32FC1'); assert.equal(payload.units, 'relative'); assert.equal(payload.step, 8); assert.equal(Buffer.from(payload.data, 'base64').readFloatLE(4), 1.5);}
});

const badReports = [
  ['missing frame', ({report}) => report.frames.pop(), /frame count|missing/],
  ['duplicate key', ({report}) => {report.frames[1].key = report.frames[0].key;}, /duplicate/],
  ['unknown key', ({report}) => {report.frames[1].key = '999999';}, /missing/],
  ['wrong dimensions', ({report}) => {report.frames[0].width++;}, /dimensions/],
  ['wrong hash', ({report}) => {report.frames[0].sha256 = '0'.repeat(64);}, /hash mismatch/],
  ['wrong model', ({report}) => {report.model.id = 'different';}, /different model/],
  ['wrong weights revision', ({report}) => {report.model.weightsSha256 = '0'.repeat(64);}, /revision hash/],
  ['traversal', ({report}) => {report.frames[0].preview = '../inputs/000001.png';}, /artifact path/],
  ['reused preview', ({report}) => {report.frames[1].preview = report.frames[0].preview;}, /reuses/],
  ['truncated PNG', ({request, report}) => {const file = path.join(request.outDir, report.frames[0].data); fs.writeFileSync(file, png().subarray(0, 40)); report.frames[0].sha256 = sha(fs.readFileSync(file));}, /PNG/],
  ['preview dimensions', ({request, report}) => {fs.writeFileSync(path.join(request.outDir, report.frames[0].preview), png(1, 1));}, /dimensions/],
  ['input mutation', ({request}) => {fs.writeFileSync(request.frames[0].input, png());}, /source input/],
  ['symlink escape', ({request, report}) => {const file = path.join(request.outDir, report.frames[0].preview); fs.unlinkSync(file); fs.symlinkSync(request.weights, file);}, /escapes/],
];
for (const [name, mutate, pattern] of badReports) test(`${name} refuses output publication`, async t => {
  const f = await setup(t, {runtime: {mutate}, source: {count: 2}}), job = await f.finish(f.submit());
  assert.equal(job.state, 'failed', name); assert.match(job.error, pattern); assert.equal(job.output, undefined); assert.equal(job.result, undefined);
  assert.equal(f.registrations.length, 0); assert.throws(() => f.service.artifact(job.id, 'report.json'), /no completed/);
  assert.equal(fs.existsSync(path.join(f.root, 'model-node-runs', job.id, 'output.mcap')), false);
});

test('native depth refuses nonfinite float32 data and metric claims', async t => {
  for (const metric of [false, true]) {
    const f = await setup(t, {source: {count: 1}, runtime: {mutate: ({request, report}) => {
      if (metric) report.output.metric = true;
      else {const file = path.join(request.outDir, report.frames[0].data), bytes = fs.readFileSync(file); bytes.writeFloatLE(NaN); fs.writeFileSync(file, bytes); report.frames[0].sha256 = sha(bytes);}
    }}});
    const job = await f.finish(f.submit({output: 'depth'})); assert.equal(job.state, 'failed'); assert.match(job.error, metric ? /relative, metric=false/ : /nonfinite/); assert.equal(f.registrations.length, 0);
  }
});

test('model or source mutation during runtime fails even after restoring size and mtime', async t => {
  for (const model of [true, false]) {
    let f;
    f = await setup(t, {source: {count: 1}, runtime: {mutate: () => {
      const target = model ? f.weights : f.file, before = fs.statSync(target), bytes = fs.readFileSync(target); bytes[bytes.length - 1] ^= 1;
      fs.writeFileSync(target, bytes); fs.utimesSync(target, before.atime, before.mtime);
    }}});
    const job = await f.finish(f.submit()); assert.equal(job.state, 'failed'); assert.match(job.error, /revision changed/); assert.equal(f.registrations.length, 0);
  }
});

test('stale artifacts invalidate completed jobs and prevent traversal or stale restored output access', async t => {
  const f = await setup(t, {source: {count: 1}}), job = await f.finish(f.submit()); assert.equal(job.state, 'done', job.error);
  for (const relative of ['../weights.pt', '/etc/passwd', 'request.json', 'prediction/../report.json', 'prediction\\000001.png']) assert.throws(() => f.service.artifact(job.id, relative), /Unknown/);
  fs.appendFileSync(f.service.artifact(job.id, 'output.mcap'), 'corrupt');
  const failed = f.service.get(job.id); assert.equal(failed.state, 'failed'); assert.equal(failed.output, undefined); assert.equal(failed.result, undefined);
  assert.equal(createModelNodeService(f.options).get(job.id).output, undefined);
});

test('only one job runs, cancellation drains its owned task, and shutdown rejects new submissions', async t => {
  let ready; const started = new Promise(resolve => {ready = resolve;});
  const f = await setup(t, {source: {count: 1}, runtime: {block: (_request, {signal}) => new Promise((_resolve, reject) => {
    ready(); signal.addEventListener('abort', () => reject(signal.reason), {once: true});
  })}});
  const job = f.submit(); assert.throws(() => f.submit(), /already processing/);
  await started; f.service.cancel(job.id); const stopped = await f.finish(job);
  assert.equal(stopped.state, 'cancelled'); assert.equal(stopped.output, undefined); assert.equal(f.registrations.length, 0);
  assert.equal(f.service.managedGroup.controllers.size, 0); assert.equal(f.service.managedGroup.tasks.size, 0);
  f.service.stopAccepting(); assert.throws(() => f.submit(), /shutting down/);
});

test('runtime timeout is bounded and never registers an output', {timeout: 6000}, async t => {
  const f = await setup(t, {source: {count: 1}, env: {SPLAT_STUDIO_MODEL_NODE_TIMEOUT_MS: '600'}, runtime: {block: (_request, options) => runDepthCommand(process.execPath, ['-e', 'setInterval(()=>{},1000)'], options)}});
  const started = Date.now(), job = await f.finish(f.submit());
  assert.equal(job.state, 'failed'); assert.match(job.error, /timed out/); assert.ok(Date.now() - started < 4500); assert.equal(f.registrations.length, 0);
});

test('persisted interrupted processing jobs restart failed with no stale output', async t => {
  const f = await setup(t), id = randomUUID(), dir = path.join(f.root, 'model-node-runs', id); fs.mkdirSync(dir);
  fs.writeFileSync(path.join(dir, 'job.json'), JSON.stringify({id, state: 'processing', started: new Date().toISOString(), request: {captureId: 'capture'}, output: {id: 'stale'}, result: {frameCount: 99}}));
  const restored = createModelNodeService(f.options), job = restored.get(id);
  assert.equal(job.state, 'failed'); assert.match(job.error, /restarted/); assert.equal(job.output, undefined); assert.equal(job.result, undefined);
  assert.equal(JSON.parse(fs.readFileSync(path.join(dir, 'job.json'))).state, 'failed');
});

function indexedBagImageFixture(codec = 'none') {
  const {field, record, u8, u32le, u64le, rosTime, connectionRecord, imageMessage} = bag;
  const time = ns => rosTime(Number(ns / 1_000_000_000n), Number(ns % 1_000_000_000n));
  const conn = connectionRecord(0, '/image', 'sensor_msgs/Image');
  const header = index => record([field('op', u8(ros.OP.BAG_HEADER)), field('index_pos', u64le(index)), field('conn_count', u32le(1)), field('chunk_count', u32le(1))]);
  const chunkPos = ros.ROSBAG_MAGIC.length + header(0).length, inner = [conn], entries = []; let offset = conn.length;
  for (let i = 0; i < 3; i++) {
    const data = imageMessage({width: 2, height: 2, encoding: 'bgr8', channels: 3, pad: 2, fill: (x, y, c) => i * 20 + x + y + c});
    data.writeUInt32LE(100 + i, 0); time(T - 100n + BigInt(i)).copy(data, 4);
    const t = i < 2 ? T : T + 1n;
    const message = record([field('op', u8(ros.OP.MESSAGE_DATA)), field('conn', u32le(0)), field('time', time(t))], data);
    inner.push(message); entries.push({t, offset}); offset += message.length;
  }
  const raw = Buffer.concat(inner);
  const stored = codec === 'bz2' ? execFileSync('bzip2', ['-c'], {input: raw}) : codec === 'lz4' ? Buffer.concat([Buffer.from([4, 34, 77, 24, 96, 64, 0]), u32le((0x80000000 + raw.length) >>> 0), raw, u32le(0)]) : raw;
  const chunk = record([field('op', u8(ros.OP.CHUNK)), field('compression', codec), field('size', u32le(raw.length))], stored);
  const index = record([field('op', u8(ros.OP.INDEX_DATA)), field('ver', u32le(1)), field('conn', u32le(0)), field('count', u32le(3))], Buffer.concat(entries.map(e => Buffer.concat([time(e.t), u32le(e.offset)]))));
  const info = record([field('op', u8(ros.OP.CHUNK_INFO)), field('ver', u32le(1)), field('chunk_pos', u64le(chunkPos)), field('start_time', time(T)), field('end_time', time(T + 1n)), field('count', u32le(1))], Buffer.concat([u32le(0), u32le(3)]));
  return Buffer.concat([Buffer.from(ros.ROSBAG_MAGIC), header(chunkPos + chunk.length + index.length), chunk, index, conn, info]);
}

test('indexed rosbag preserves duplicate record clocks, exact header stamp and original sequence in derived MCAP', async t => {
  const f = await setup(t, {kind: 'bag'}); fs.writeFileSync(f.file, indexedBagImageFixture());
  const opened = await openModelRecording(f.capture), source = [];
  try {for await (const frame of opened.messages('/image')) source.push(frame);} finally {await opened.close();}
  assert.deepEqual(source.map(f => f.timestampNs), [String(T), String(T), String(T + 1n)]);
  assert.deepEqual(source.map(f => f.publishTime), [String(T - 100n), String(T - 99n), String(T - 98n)]);
  const job = await f.finish(f.submit()); assert.equal(job.state, 'done', job.error);
  const output = await messages(f.service.artifact(job.id, 'output.mcap'));
  assert.deepEqual(output.map(m => m.sequence), [100, 101, 102]); assert.deepEqual(output.map(m => String(m.publishTime)), source.map(m => m.publishTime));
  assert.deepEqual(job.result.frames.map(f => f.sourceOrdinal), [0, 1, 2]);
});

test('a rosbag source topic can be replaced by its verified model output in WEAVE', async t => {
  const f = await setup(t, {kind: 'bag'}); fs.writeFileSync(f.file, indexedBagImageFixture());
  const job = await f.finish(f.submit({outputTopic: '/image'})); assert.equal(job.state, 'done', job.error);
  // The bag keeps nothing else here, so only the model output remains, on the replaced topic.
  const resolved = await f.service.resolveReplacements({sources: [{id: 'capture', topics: ['/image']}], replacements: [{runId: job.id, sourceId: 'capture', sourceTopic: '/image'}]});
  assert.deepEqual(resolved.map(s => [s.id, s.topics]), [[job.output.id, ['/image']]]);
});

for (const codec of ['lz4', 'bz2']) test(`indexed ${codec} rosbag decompression retains exact records and clocks`, async t => {
  const f = await setup(t, {kind: 'bag'}); fs.writeFileSync(f.file, indexedBagImageFixture(codec));
  const job = await f.finish(f.submit({maxFrames: 1, frameIndex: 1})); assert.equal(job.state, 'done', job.error);
  const [message] = await messages(f.service.artifact(job.id, 'output.mcap'));
  assert.equal(message.logTime, T); assert.equal(message.publishTime, T - 99n); assert.equal(message.sequence, 101);
  assert.equal(job.result.frames[0].sourceOrdinal, 1);
});

const fixturePython = `import importlib.util,json,sys
from pathlib import Path
import numpy as np
spec=importlib.util.spec_from_file_location('fixture_runtime',sys.argv[1])
runtime=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=runtime
spec.loader.exec_module(runtime)
request=json.loads(Path(sys.argv[2]).read_text())
profile=json.loads(sys.argv[3])
assert Path(request['outDir']).is_dir() and not list(Path(request['outDir']).iterdir())
class Fixture:
    def __init__(self):
        self.info=dict(framework='fixture',task='segment',architecture='fixture',classes=['target'],device='cpu')
        if request['adapter']=='depth-anything':
            self.info.update(framework=profile['producer'],task='depth',architecture=request['modelId'],classes=[],modelRepository=profile['modelRepository'],modelRevision=profile['modelRevision'],codeRevision=profile['codeRevision'],checkpointSha256=profile['checkpointSha256'],runtime=dict(checkpointSha256=profile['checkpointSha256']))
    def predict(self,frame,image):
        data=dict(preview=image.copy(),report=dict(fixture=True))
        if request['adapter']=='depth-anything':
            data.update(depth=np.ones((frame.height,frame.width),dtype=np.float32),raw_confidence=np.ones((frame.height,frame.width),dtype=np.float32),confidence=np.full((frame.height,frame.width),128,dtype=np.uint8))
        return data
runtime.run(request,adapter_factory=lambda _:Fixture())
`;
for (const builtin of [false, true]) test(`real runtime writer with a fixture adapter verifies staging, ${builtin ? 'pinned depth and native sidecars' : 'BGRA input and overlay'} without loading ML`, async t => {
  const f = await setup(t, {source: {count: 1, bgra: true}});
  const actualRun = async (bin, args, options) => {
    if (!args.includes('--request')) return runDepthCommand(bin, args, options);
    return runDepthCommand(bin, ['-B', '-c', fixturePython, args[0], args.at(-1), JSON.stringify(DEPTH_MODEL_PROFILES['da3-small'])], options);
  };
  const service = createModelNodeService({...f.options, run: actualRun});
  const pending = service.submit({captureId: 'capture', topic: '/image', adapter: builtin ? 'depth-anything' : 'auto', modelId: builtin ? 'da3-small' : 'fixture.pt', output: builtin ? 'depth' : 'overlay'});
  await Promise.all(service.managedGroup.tasks.values()); const job = service.get(pending.id);
  assert.equal(job.state, 'done', job.error); assert.equal(job.result.frameCount, 1);
  if (builtin) {
    const depth = fs.readFileSync(service.artifact(job.id, 'prediction/000001-depth.bin')); assert.equal(depth.readFloatLE(), 1);
    const confidence = fs.readFileSync(service.artifact(job.id, 'prediction/000001-raw-confidence.bin')); assert.equal(confidence.readFloatLE(), 1);
  }
});

test('RF-DETR runs in its own interpreter, chosen by the checkpoint rfdetr_version: explicit adapter, auto with a recognized registry probe, and the env overrides', async t => {
  for (const [spec, probe, env, expected] of [
    [{adapter: 'rfdetr'}, {ok: true}, {}, '/.venvs/rfdetr/bin/python'],
    [{adapter: 'auto'}, {ok: true, framework: 'rfdetr'}, {}, '/.venvs/rfdetr/bin/python'],
    [{adapter: 'rfdetr'}, {ok: true}, {SPLAT_STUDIO_RFDETR_PYTHON: '/opt/custom/rfdetr-python'}, '/opt/custom/rfdetr-python'],
    [{adapter: 'auto'}, {ok: true, framework: 'ultralytics'}, {}, '/.venvs/crackseg/bin/python'],
    [{adapter: 'auto'}, {ok: true, framework: 'rfdetr', version: '1.10.1'}, {}, '/.venvs/rfdetr/bin/python'],
    [{adapter: 'auto'}, {ok: true, framework: 'rfdetr', version: '1.11.2'}, {}, '/.venvs/rfdetr-1.11/bin/python'],
    [{adapter: 'rfdetr'}, {ok: true, framework: 'rfdetr', version: '1.11.2'}, {SPLAT_STUDIO_RFDETR_PYTHON: '/opt/custom/rfdetr-python'}, '/.venvs/rfdetr-1.11/bin/python'],
    [{adapter: 'rfdetr'}, {ok: true, framework: 'rfdetr', version: '1.11.2'}, {SPLAT_STUDIO_RFDETR_PYTHON_1_11: '/opt/rf11/python'}, '/opt/rf11/python'],
  ]) {
    const requests = [], f = await setup(t, {source: {count: 1}, runtime: {requests}, env});
    const base = f.options.models.resolveFile; f.options.models.resolveFile = id => ({...base(id), probe});
    const job = await f.finish(f.submit(spec)); assert.equal(job.state, 'done', job.error);
    assert.equal(requests.length, 1); assert.equal(requests[0].request.adapter, spec.adapter); assert.ok(requests[0].bin.endsWith(expected), requests[0].bin);
  }
  const f = await setup(t, {source: {count: 1}});
  await assert.rejects(async () => f.submit({adapter: 'rf-detr'}), /Unsupported adapter/);
});

test('tiling reaches the local runtime request and is recorded in the result, MCAP and report', async t => {
  const tiling = {grid: [3, 3], overlap: 0.25, merge: 'stitch', nmsIou: 0.4, perClassConf: {target: 0.2}};
  const requests = [], f = await setup(t, {runtime: {requests, mutate: ({request, report}) => {report.model.tiling = request.tiling;}}});
  const single = await f.finish(f.submit({tiling, maxFrames: 1, frameIndex: 2}));
  assert.equal(single.state, 'done', single.error);
  assert.deepEqual(requests[0].request.tiling, tiling); assert.deepEqual(single.request.tiling, tiling);
  assert.deepEqual(single.result.tiling, tiling); assert.deepEqual(single.result.model.tiling, tiling);
  const whole = await f.finish(f.submit({tiling}));
  assert.equal(whole.state, 'done', whole.error); assert.equal(requests[1].request.frames.length, 3); assert.deepEqual(requests[1].request.tiling, tiling);
  const recording = await openRecording(f.service.artifact(whole.id, 'output.mcap'));
  try {
    const meta = [];
    for await (const record of recording.reader.readMetadata({name: 'arachnid.model-node.provenance'})) meta.push(record);
    assert.equal(meta.length, 1); assert.equal(meta[0].metadata.get('tiling'), JSON.stringify(tiling)); assert.equal(meta[0].metadata.get('target'), 'local');
  } finally { await recording.close(); }
  const plan = f.service.plan(whole.id);
  assert.equal(plan.target, 'local'); assert.equal(plan.logTimes.length, 3); assert.equal(plan.completed, 3);
  const untiled = await f.finish(f.submit({tiling: {grid: [1, 1]}}));
  assert.equal(untiled.request.tiling, null); assert.equal(requests[2].request.tiling, null); assert.equal(untiled.result.tiling, undefined);
});

test('a runtime that ignores the requested tiling is refused; bad tiling is refused before submitting', async t => {
  const f = await setup(t);
  const job = await f.finish(f.submit({tiling: {grid: [2, 2]}}));
  assert.equal(job.state, 'failed'); assert.match(job.error, /Runtime tiling differs/);
  for (const tiling of [{grid: [0, 2]}, {grid: [2, 2], merge: 'feather'}, {grid: [2, 2], overlap: 0.5}, {grid: [2, 2], perClassConf: {a: 3}}, {grid: [2, 2], extra: 1}, 'x'])
    assert.throws(() => f.submit({tiling}), e => e.status === 400, JSON.stringify(tiling));
  assert.throws(() => f.submit({adapter: 'depth-anything', modelId: 'da3-small', output: 'depth', tiling: {grid: [2, 2]}}), /not Depth Anything/);
});

test('completed jobs whose proofs were sealed before a reboot (legacy dev-prefixed signatures) stay valid', async t => {
  const f = await setup(t, {source: {count: 1}}), job = await f.finish(f.submit()); assert.equal(job.state, 'done', job.error);
  const file = path.join(f.root, 'model-node-runs', job.id, 'job.json'), stored = JSON.parse(fs.readFileSync(file, 'utf8'));
  const toLegacy = sig => typeof sig === 'string' && sig.startsWith('v2:') ? '16777231' + sig.slice(2) : sig;
  let converted = 0;
  const walk = value => { if (value && typeof value === 'object') for (const [k, v] of Object.entries(value)) {
    if (k === 'fileSignature' && typeof v === 'string' && v.startsWith('v2:')) { value[k] = toLegacy(v); converted++; } else walk(v); } };
  walk(stored._proof); assert.ok(converted >= 3, 'capture, weights and artifact signatures were converted');
  fs.writeFileSync(file, JSON.stringify(stored));
  const restored = createModelNodeService(f.options);
  assert.equal(restored.get(job.id).state, 'done', restored.get(job.id).error);
  fs.appendFileSync(f.file, 'changed');
  assert.equal(createModelNodeService(f.options).get(job.id).state, 'failed');
});

// ---- larger / metric / research-only depth profiles ----
const RESEARCH = 'apple-amlr-research-only';
function researchRuntime({camera = true} = {}) {
  return ({request, report}) => {
    if (request.adapter !== 'depth-anything') return;
    const profile = DEPTH_MODEL_PROFILES[request.modelId];
    Object.assign(report.output, {units: 'metres', metric: true});
    Object.assign(report.model, {license: profile.license, researchOnly: profile.license === RESEARCH, focalSource: camera ? 'camera_info' : 'depthpro2-focal-estimator'});
  };
}
test('Depth Pro 2 (research only) never runs without the workspace acknowledgement, and carries the licence flag when it does', async t => {
  const requests = [], f = await setup(t, {source: {count: 1}, runtime: {requests, mutate: researchRuntime({camera: false})}});
  // Default service: no acknowledgement store -> refused before any runtime is spawned.
  assert.throws(() => f.submit({adapter: 'depth-anything', modelId: 'depthpro2-s', output: 'depth'}), e => e.status === 428 && /research use only/i.test(e.message));
  assert.equal(requests.length, 0);
  const acks = [];
  const service = createModelNodeService({...f.options, requireResearchAck: id => {acks.push(id); return {acknowledged: true, license: RESEARCH};}});
  const job = await (async () => {const pending = service.submit({captureId: 'capture', topic: '/image', adapter: 'depth-anything', modelId: 'depthpro2-s', output: 'depth'});
    await Promise.all(service.managedGroup.tasks.values()); return service.get(pending.id);})();
  assert.equal(job.state, 'done', job.error); assert.deepEqual(acks, ['depthpro2-s']);
  assert.ok(requests[0].bin.endsWith('/.venvs/depthpro2/bin/python'));
  assert.equal(requests[0].request.depth.acknowledgeResearchOnly, true);
  const registered = f.registrations.at(-1);
  assert.equal(registered.license, RESEARCH); assert.equal(registered.researchOnly, true); assert.match(registered.source, /Research use only/);
  const out = await openRecording(service.artifact(job.id, 'output.mcap'));
  try {
    const meta = []; for await (const record of out.reader.readMetadata({name: 'arachnid.model-node.provenance'})) meta.push(record);
    assert.equal(meta[0].metadata.get('license'), RESEARCH); assert.equal(meta[0].metadata.get('researchOnly'), 'true'); assert.equal(meta[0].metadata.get('model'), 'depthpro2-s');
    const payload = JSON.parse(Buffer.from((await messages(service.artifact(job.id, 'output.mcap')))[0].data).toString());
    assert.equal(payload.license, RESEARCH); assert.equal(payload.researchOnly, true); assert.equal(payload.metric, true); assert.equal(payload.units, 'metres');
  } finally {await out.close();}
});
test('a research-only runtime that drops its licence flag is refused', async t => {
  const f = await setup(t, {source: {count: 1}, runtime: {mutate: args => {researchRuntime()(args); delete args.report.model.researchOnly;}}});
  const service = createModelNodeService({...f.options, requireResearchAck: () => ({acknowledged: true})});
  const pending = service.submit({captureId: 'capture', topic: '/image', adapter: 'depth-anything', modelId: 'depthpro2-b', output: 'depth'});
  await Promise.all(service.managedGroup.tasks.values());
  const job = service.get(pending.id); assert.equal(job.state, 'failed'); assert.match(job.error, /licence/); assert.equal(f.registrations.length, 0);
});
test('DA3 Metric Large refuses a colour topic with no CameraInfo, and a relative claim from a metric profile', async t => {
  const requests = [], f = await setup(t, {source: {count: 1}, runtime: {requests}});
  const job = await f.finish(f.submit({adapter: 'depth-anything', modelId: 'da3metric-large', output: 'depth'}));
  assert.equal(job.state, 'failed'); assert.match(job.error, /camera_info/); assert.equal(requests.length, 0);
});
