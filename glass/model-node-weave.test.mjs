import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {APP, openRecording, weaveTopics} from './weave.mjs';
import {createModelNodeService} from './model-node-service.mjs';
import {runDepthCommand} from './depth-pipeline.mjs';
import {modelNodeWindow} from './model-node-weave.mjs';
import {encodePng} from './tools/rig_bag_sample.mjs';

const {McapWriter} = createRequire(path.join(APP, 'package.json'))('@mcap/core');
const T = 1_700_000_000_000_000_123n;
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const PNG = encodePng({width: 2, height: 2, data: Buffer.alloc(12, 120)});
async function recording(file, {origin = T, imageStart = T, count = 3} = {}) {
  const parts = []; let position = 0n;
  const writer = new McapWriter({writable: {position: () => position, write: async bytes => {parts.push(Buffer.from(bytes)); position += BigInt(bytes.length);}},
    useChunks: true, useChunkIndex: true, useMessageIndex: true, useSummaryOffsets: true, useStatistics: true, chunkSize: 2048});
  await writer.start({profile: 'arachnid', library: 'model-node-weave-fixture'});
  const schemaId = await writer.registerSchema({name: 'arachnid.sensor.ColorImage', encoding: 'jsonschema', data: Buffer.from('{}')});
  const image = await writer.registerChannel({topic: '/image', schemaId, messageEncoding: 'json', metadata: new Map([['raw', 'original']])});
  const imuSchema = await writer.registerSchema({name: 'raw.opaque', encoding: 'custom', data: Buffer.from([21, 22, 23])});
  const imu = await writer.registerChannel({topic: '/imu', schemaId: imuSchema, messageEncoding: 'custom', metadata: new Map([['device', 'preserved']])});
  await writer.addMessage({channelId: imu, sequence: 0xf0000000, logTime: origin, publishTime: origin - 7n, data: Buffer.from([0, 255, 41, 42, 0, 9])});
  for (let i = 0; i < count; i++) {
    const logTime = imageStart + (i < 2 ? 0n : BigInt(i - 1) * 1_000_000_000n);
    await writer.addMessage({channelId: image, sequence: 30 + i, logTime, publishTime: logTime + BigInt(i + 1),
      data: Buffer.from(JSON.stringify({width: 2, height: 2, encoding: 'png', data: PNG.toString('base64')}))});
  }
  await writer.end(); fs.writeFileSync(file, Buffer.concat(parts));
}
async function setup(t, source = {}) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'model-node-weave-')); t.after(() => fs.rmSync(root, {recursive: true, force: true}));
  const file = path.join(root, 'source.mcap'), weights = path.join(root, 'fixture.pt'); await recording(file, source); fs.writeFileSync(weights, 'fixture weights');
  const capture = {id: 'raw', kind: 'mcap', path: file, name: 'source.mcap'}, catalog = new Map([['raw', capture]]);
  const service = createModelNodeService({workRoot: root, getCapture: id => catalog.get(id),
    models: {resolveFile: id => ({id, path: weights, mtime: fs.statSync(weights).mtimeMs})},
    registerOutput: item => {catalog.set(item.id, item); return {id: item.id, kind: item.kind, name: item.name};},
    run: async (bin, args, opts) => {
      if (!args.includes('--request')) return runDepthCommand(bin, args, opts);
      const request = JSON.parse(fs.readFileSync(args.at(-1)));
      // Match the real runtime's staging contract: outDir must be absent or
      // genuinely empty; it receives an atomic directory rename at completion.
      assert.deepEqual(fs.readdirSync(request.outDir), []);
      const staging = request.outDir + '.fixture-stage'; fs.mkdirSync(staging);
      const frames = request.frames.map(({key}) => {
        fs.writeFileSync(path.join(staging, key + '.png'), PNG); fs.writeFileSync(path.join(staging, key + '-preview.png'), PNG);
        return {key, width: 2, height: 2, data: key + '.png', preview: key + '-preview.png', sha256: sha(PNG), report: {fixture: true}};
      });
      fs.writeFileSync(path.join(staging, 'result.json'), JSON.stringify({schema: 'arachnid.model-node/v1',
        model: {modelId: request.modelId, framework: 'fixture', architecture: 'fixture', task: 'segment', classes: [], device: 'cpu', weightsSha256: sha(fs.readFileSync(weights))},
        output: {kind: 'overlay', encoding: 'png', units: null, metric: false}, frames}));
      fs.renameSync(staging, request.outDir);
    }});
  const run = async (spec = {}) => {
    const pending = service.submit({captureId: 'raw', topic: '/image', modelId: 'model', outputTopic: '/image', ...spec});
    await Promise.all(service.managedGroup.tasks.values()); const job = service.get(pending.id); assert.equal(job.state, 'done', job.error); return job;
  };
  const resolve = (job, spec = {}) => service.resolveReplacements({sources: [{id: 'raw', topics: ['/image', '/imu'], prefix: '/rig'}],
    replacements: [{runId: job.id, sourceId: 'raw', sourceTopic: '/image'}], ...spec});
  return {root, file, weights, service, run, resolve, catalog};
}
async function read(file) {
  const source = await openRecording(file), messages = [], channels = [];
  try {
    for (const c of source.reader.channelsById.values()) channels.push({...c, schema: source.reader.schemasById.get(c.schemaId)});
    for await (const m of source.reader.readMessages()) messages.push({...m, topic: source.reader.channelsById.get(m.channelId).topic, data: Buffer.from(m.data)});
    return {messages, channels};
  } finally {await source.close();}
}

test('replacement returns raw IDs, preserves prefixes without mutation, and leaves other messages/schema/metadata byte-exact through real WEAVE', async t => {
  const f = await setup(t), job = await f.run();
  const sources = Object.freeze([Object.freeze({id: 'raw', topics: Object.freeze(['/image', '/imu']), prefix: '/rig'})]);
  const replacements = Object.freeze([Object.freeze({runId: job.id, sourceId: 'raw', sourceTopic: '/image'})]);
  const actual = await f.resolve(job, {sources, replacements});
  assert.deepEqual(actual, [{id: 'raw', topics: ['/imu'], prefix: '/rig'}, {id: job.output.id, topics: ['/image'], prefix: '/rig'}]);
  assert.deepEqual(sources[0].topics, ['/image', '/imu']); assert.equal(actual[1].path, undefined);
  const out = path.join(f.root, 'woven.mcap'); await weaveTopics({sources: actual.map(s => ({...f.catalog.get(s.id), ...s})), out});
  const before = await read(f.file), after = await read(out), sourceImu = before.messages.find(m => m.topic === '/imu'), targetImu = after.messages.find(m => m.topic === '/rig/imu');
  for (const key of ['sequence', 'logTime', 'publishTime', 'data']) assert.deepEqual(targetImu[key], sourceImu[key]);
  const oldChannel = before.channels.find(c => c.topic === '/imu'), newChannel = after.channels.find(c => c.topic === '/rig/imu');
  assert.deepEqual(newChannel.metadata, oldChannel.metadata); assert.equal(newChannel.messageEncoding, oldChannel.messageEncoding);
  assert.equal(newChannel.schema.name, oldChannel.schema.name); assert.equal(newChannel.schema.encoding, oldChannel.schema.encoding); assert.deepEqual(newChannel.schema.data, oldChannel.schema.data);
  const images = after.messages.filter(m => m.topic === '/rig/image');
  assert.equal(images.length, 3); assert.deepEqual(images.map(m => m.logTime), [T, T, T + 1_000_000_000n]);
  assert.deepEqual(images.map(m => JSON.parse(m.data).source.sourceOrdinal), [0, 1, 2]);
  assert.equal(before.messages.filter(m => m.topic === '/image').length, 3);
});

test('no replacements returns isolated raw selections and leaves unknown kinds to existing parent mapping', async t => {
  const f = await setup(t), raw = [{id: 'any-parent-id', topics: ['/x']}];
  const out = await f.service.resolveReplacements({sources: raw}); out[0].topics.push('/new');
  assert.deepEqual(raw, [{id: 'any-parent-id', topics: ['/x']}]);
});

test('replacement of an unprefixed source cannot collide with another selected target', async t => {
  const f = await setup(t), job = await f.run(); f.catalog.set('other', {...f.catalog.get('raw'), id: 'other'});
  await assert.rejects(f.resolve(job, {sources: [{id: 'raw', topics: ['/image', '/imu']}, {id: 'other', topics: ['/image']}]}), /collides/);
});

test('replacement refuses duplicate selection, duplicate replacement and a derived output already in the collector', async t => {
  const f = await setup(t), job = await f.run(), replacement = {runId: job.id, sourceId: 'raw', sourceTopic: '/image'};
  await assert.rejects(f.resolve(job, {replacements: [replacement, replacement]}), /Duplicate replacement/);
  await assert.rejects(f.resolve(job, {sources: [{id: 'raw', topics: ['/image'], prefix: '/a'}, {id: 'raw', topics: ['/image'], prefix: '/b'}]}), /exactly one/);
  await assert.rejects(f.resolve(job, {sources: [{id: 'raw', topics: ['/image'], prefix: '/rig'}, {id: job.output.id, topics: ['/image'], prefix: '/rig'}]}), /collides/);
});

test('capture alias with the same physical file cannot authorize another capture ID replacement', async t => {
  const f = await setup(t), job = await f.run(); f.catalog.set('alias', {...f.catalog.get('raw'), id: 'alias'});
  await assert.rejects(f.resolve(job, {sources: [{id: 'alias', topics: ['/image']}], replacements: [{runId: job.id, sourceId: 'alias', sourceTopic: '/image'}]}), /identity\/topic/);
  await assert.rejects(f.resolve(job, {replacements: [{runId: job.id, sourceId: 'not-selected', sourceTopic: '/image'}]}), /exactly one/);
});

test('replacement output topic must be the actual original topic, not an added derived topic', async t => {
  const f = await setup(t), job = await f.run({outputTopic: '/nn/rig/prediction'});
  await assert.rejects(f.resolve(job), /original output topic/);
  await assert.rejects(f.resolve(job, {replacements: [{runId: job.id, sourceId: 'raw', sourceTopic: '/imu'}]}), /identity\/topic/);
});

for (const spec of [{maxFrames: 2}, {stride: 2}, {maxFrames: 1, frameIndex: 0}]) test(`partial/stride/ordinal runs cannot silently replace a topic: ${JSON.stringify(spec)}`, async t => {
  const f = await setup(t), job = await f.run(spec);
  await assert.rejects(f.resolve(job, {startSec: 0, durationSec: .5}), /entire topic or a matching time window/);
});

test('a complete matching bounded window replaces only that shared window and refuses uncovered frames', async t => {
  const f = await setup(t), job = await f.run({startSec: 1, durationSec: 1});
  assert.equal(job.result.coverage, 'partial'); assert.equal(job.result.windowComplete, true); assert.equal(job.result.frameCount, 1);
  const actual = await f.resolve(job, {startSec: 1, durationSec: 1});
  const out = path.join(f.root, 'window.mcap'); await weaveTopics({sources: actual.map(s => ({...f.catalog.get(s.id), ...s})), out, startSec: 1, durationSec: 1});
  const result = await read(out); assert.equal(result.messages.length, 1); assert.equal(result.messages[0].logTime, T + 1_000_000_000n);
  assert.equal(JSON.parse(result.messages[0].data).source.sourceOrdinal, 2);
  await assert.rejects(f.resolve(job), /missing source frame 0/);
});

test('shared window origin is the earliest collector capture, not the model run origin', async t => {
  const f = await setup(t), job = await f.run({startSec: 1, durationSec: 1}), early = path.join(f.root, 'early.mcap');
  await recording(early, {origin: T - 1_000_000_000n, imageStart: T - 1_000_000_000n});
  f.catalog.set('early', {id: 'early', path: early, kind: 'mcap', name: 'early.mcap'});
  await assert.rejects(f.resolve(job, {sources: [{id: 'early', topics: ['/imu'], prefix: '/early'}, {id: 'raw', topics: ['/image', '/imu'], prefix: '/rig'}], startSec: 1, durationSec: 1}), /missing source frame 0/);
});

test('removing the time-origin source refuses bounded WEAVE shifts while unbounded full-topic replacement is allowed', async t => {
  const f = await setup(t, {origin: T - 1_000_000_000n}), job = await f.run();
  await assert.rejects(f.resolve(job, {sources: [{id: 'raw', topics: ['/image']}], startSec: 1, durationSec: 1}), /shift WEAVE/);
  const unbounded = await f.resolve(job, {sources: [{id: 'raw', topics: ['/image']}]});
  assert.deepEqual(unbounded, [{id: job.output.id, topics: ['/image'], prefix: ''}]);
});

for (const target of ['capture', 'model', 'artifact']) test(`stale ${target} invalidates the job and refuses replacement`, async t => {
  const f = await setup(t), job = await f.run();
  const file = target === 'capture' ? f.file : target === 'model' ? f.weights : f.service.artifact(job.id, 'prediction/000001.png');
  fs.appendFileSync(file, 'changed');
  await assert.rejects(f.resolve(job), /completed|changed|verified/);
  const stale = f.service.get(job.id); assert.equal(stale.state, 'failed'); assert.equal(stale.output, undefined);
});

test('a named source must still resolve to its exact catalog identity and path signature', async t => {
  const f = await setup(t), job = await f.run(), another = path.join(f.root, 'another.mcap'); await recording(another);
  f.catalog.set('raw', {...f.catalog.get('raw'), path: another});
  await assert.rejects(f.resolve(job), /completed|changed|verified/); assert.equal(f.service.get(job.id).output, undefined);
});

test('a derived catalog ID remapped to another file cannot substitute unverified data', async t => {
  const f = await setup(t), job = await f.run(); f.catalog.set(job.output.id, {...f.catalog.get(job.output.id), path: f.file});
  await assert.rejects(f.resolve(job), /identity changed/); assert.equal(f.service.get(job.id).state, 'failed');
});

test('time windows retain one-nanosecond endpoints above 2^53 and refuse impossible or sub-nanosecond spans', () => {
  assert.deepEqual(modelNodeWindow(T, .000000001, .000000002), {originNs: String(T), startNs: String(T + 1n), endNs: String(T + 3n)});
  assert.throws(() => modelNodeWindow(T, 0, .0000000001), /shorter/);
  assert.throws(() => modelNodeWindow(T, Number.MAX_SAFE_INTEGER, 0), /representable/);
  assert.throws(() => modelNodeWindow(0xffffffffffffffffn, .000000001), /unsigned u64/);
});
