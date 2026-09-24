import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {execFileSync} from 'node:child_process';
import {PNG} from 'pngjs';
import {APP, openRecording} from './weave.mjs';
import {createModelNodeService} from './model-node-service.mjs';
import {createAnnotationService, settingsFromQuery} from './annotation-node-service.mjs';
import {runDepthCommand} from './depth-pipeline.mjs';
import {encodePng} from './tools/rig_bag_sample.mjs';

const {McapWriter} = createRequire(path.join(APP, 'package.json'))('@mcap/core');
const T = 1_700_000_000_000_000_000n, W = 40, H = 30;
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const json = value => Buffer.from(JSON.stringify(value));
const square = (x0, y0, x1, y1) => ({x: [x0, x1, x1, x0], y: [y0, y0, y1, y1]});
// Per source frame: instances [class, score, polygon]. Frame 1 is empty.
const PREDICTIONS = [
  [[0, .9, square(2, 2, 12, 10)], [1, .3, square(20, 4, 30, 14)]],
  [],
  [[1, .6, square(5, 15, 15, 25)], [0, .15, square(25, 18, 35, 26)]],
];
async function makeMcap(file) {
  const parts = []; let position = 0n;
  const writer = new McapWriter({writable: {position: () => position, write: async bytes => {parts.push(Buffer.from(bytes)); position += BigInt(bytes.length);}}, useChunks: true, useChunkIndex: true, useMessageIndex: true, useStatistics: true, useSummaryOffsets: true, chunkSize: 4096});
  await writer.start({profile: 'arachnid', library: 'annotation-fixture'});
  const schemaId = await writer.registerSchema({name: 'arachnid.sensor.ColorImage', encoding: 'jsonschema', data: json({type: 'object'})});
  const channelId = await writer.registerChannel({topic: '/cam/color', messageEncoding: 'json', schemaId, metadata: new Map()});
  for (let i = 0; i < PREDICTIONS.length; i++) {
    const png = encodePng({width: W, height: H, data: Buffer.alloc(W * H * 3, 40 + i * 30)});
    // Frames 0 and 1 share a timestamp and sequence: duplicate source clocks must survive.
    await writer.addMessage({channelId, sequence: 0, logTime: T + BigInt(i ? i - 1 : 0), publishTime: T + BigInt(i ? i - 1 : 0), data: json({width: W, height: H, encoding: 'png', data: png.toString('base64')})});
  }
  await writer.end(); fs.writeFileSync(file, Buffer.concat(parts));
}
/** Model-node runtime stand-in: YOLO-seg style JSON (instance) or SegFormer style JSON (semantic sidecars). */
function fakeRuntime(kind) {
  return async (bin, args, options) => {
    if (!args.includes('--request')) return runDepthCommand(bin, args, options);
    const request = JSON.parse(fs.readFileSync(args[args.indexOf('--request') + 1], 'utf8'));
    const frames = request.frames.map((frame, index) => {
      const input = PNG.sync.read(fs.readFileSync(frame.input)), {width, height} = input, report = {};
      let payload;
      if (kind === 'semantic') {
        const labels = Buffer.alloc(width * height), conf = Buffer.alloc(width * height);
        for (const [c, p, s] of PREDICTIONS[index]) for (let y = s.y[0]; y < s.y[2]; y++) for (let x = s.x[0]; x < s.x[1]; x++) { labels[y * width + x] = c + 1; conf[y * width + x] = Math.round(p * 255); }
        const write = (suffix, data) => { const bytes = encodePng({width, height, data, bitDepth: 8, colorType: 0}); fs.writeFileSync(path.join(request.outDir, frame.key + suffix), bytes); return {data: frame.key + suffix, encoding: 'png', sha256: sha(bytes)}; };
        report.assets = {labels: write('-labels.png', labels), confidence: write('-confidence.png', conf)};
        payload = {schema: 'arachnid.model-node/v1', key: frame.key, width, height, task: 'segment', classes: ['background', 'crack', 'corrosion'], report: {segmentationType: 'semantic'}};
      } else {
        payload = {schema: 'arachnid.model-node/v1', key: frame.key, width, height, task: 'segment', classes: ['crack', 'corrosion'],
          predictions: PREDICTIONS[index].filter(([, p]) => p >= request.confidence).map(([c, p, s]) => ({name: ['crack', 'corrosion'][c], class: c, confidence: p, box: {x1: s.x[0], y1: s.y[0], x2: s.x[1], y2: s.y[2]}, segments: s}))};
      }
      const image = request.output !== 'json', bytes = image ? PNG.sync.write(input) : json(payload), data = frame.key + (image ? '.png' : '.json'), preview = frame.key + '-preview.png';
      fs.writeFileSync(path.join(request.outDir, data), bytes); fs.writeFileSync(path.join(request.outDir, preview), PNG.sync.write(input));
      return {key: frame.key, width, height, data, preview, sha256: sha(bytes), report};
    });
    const model = {id: request.modelId, framework: 'fixture', task: 'segment', architecture: 'fixture', classes: kind === 'semantic' ? ['background', 'crack', 'corrosion'] : ['crack', 'corrosion'], device: 'cpu', weightsSha256: sha(fs.readFileSync(request.weights))};
    fs.writeFileSync(path.join(request.outDir, 'result.json'), JSON.stringify({schema: 'arachnid.model-node/v1', model, output: {kind: request.output === 'overlay' ? 'image' : request.output, encoding: request.output === 'json' ? 'json' : 'png', units: 'unitless', metric: false}, frames}));
    return {code: 0};
  };
}
async function setup(t, {kind = 'instance', output = 'json', confidence = 0.1} = {}) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'annotation-service-')); t.after(() => fs.rmSync(root, {recursive: true, force: true}));
  const file = path.join(root, 'source.mcap'), weights = path.join(root, 'weights.pt');
  await makeMcap(file); fs.writeFileSync(weights, 'fixture weights');
  const catalog = new Map([['capture', {id: 'capture', kind: 'mcap', path: file, name: 'fixture.mcap'}]]), registrations = [];
  const registerOutput = async item => { assert.ok(fs.existsSync(item.path)); registrations.push(item); catalog.set(item.id, item); return {id: item.id, kind: item.kind, name: item.name, url: '/api/content/' + item.id}; };
  const models = {resolveFile: id => ({id, path: weights, bytes: fs.statSync(weights).size, mtime: fs.statSync(weights).mtimeMs, probe: {ok: true}})};
  const modelNodes = createModelNodeService({workRoot: root, models, getCapture: id => catalog.get(id), run: fakeRuntime(kind), registerOutput, env: {}});
  const run = modelNodes.submit({captureId: 'capture', topic: '/cam/color', modelId: 'fixture.pt', output, confidence});
  await Promise.all(modelNodes.managedGroup.tasks.values());
  assert.equal(modelNodes.get(run.id).state, 'done', modelNodes.get(run.id).error);
  const service = createAnnotationService({workRoot: root, modelNodes, registerOutput, listModelRuns: id => modelNodes.list(id)});
  const finish = async job => { await Promise.all(service.managedGroup.tasks.values()); return service.get(job.id); };
  return {root, runId: run.id, modelNodes, service, finish, registrations, catalog};
}

test('instance run: per-frame counts follow the threshold and class filter; previews render at native size', async t => {
  const f = await setup(t);
  assert.deepEqual(f.service.eligibleRuns('capture').map(r => r.id), [f.runId]);
  const all = f.service.summary(f.runId, {confidence: 0.1});
  assert.equal(all.source.kind, 'instance'); assert.deepEqual(all.source.classes.map(c => c.name), ['crack', 'corrosion']);
  assert.deepEqual(all.frames.map(fr => fr.counts), [{0: 1, 1: 1}, {0: 0, 1: 0}, {0: 1, 1: 1}]);
  assert.deepEqual(all.frames.map(fr => fr.sourceOrdinal), [0, 1, 2]); assert.equal(all.frames[0].timestampNs, all.frames[1].timestampNs, 'duplicate source clocks kept');
  assert.equal(all.total, 4); assert.equal(all.framesWithDetections, 2);
  const strict = f.service.summary(f.runId, {confidence: 0.5});
  assert.deepEqual(strict.frames.map(fr => fr.total), [1, 0, 1]); assert.deepEqual(strict.totals, {0: 1, 1: 1});
  const corrosion = f.service.summary(f.runId, {confidence: 0.1, classes: [1]});
  assert.deepEqual(corrosion.frames.map(fr => fr.counts), [{1: 1}, {1: 0}, {1: 1}]);
  const floor = f.service.summary(f.runId, {confidence: 0});
  assert.equal(floor.effectiveConfidence, 0.1, 'the model run threshold is a floor');
  const colored = PNG.sync.read(f.service.renderFrame(f.runId, 0, {confidence: 0.1}));
  assert.deepEqual([colored.width, colored.height], [W, H]);
  const mask = PNG.sync.read(f.service.renderFrame(f.runId, 0, {confidence: 0.5}, 'mask'));
  assert.equal(mask.data[(5 * W + 5) * 4], 1); assert.equal(mask.data[(8 * W + 25) * 4], 0, 'below-threshold instance absent');
  assert.throws(() => f.service.renderFrame(f.runId, 9, {}), e => e.status === 404);
  assert.throws(() => f.service.summary(f.runId, {confidence: 7}), e => e.status === 400);
  assert.deepEqual(settingsFromQuery(k => ({confidence: '0.3', classes: '1,0', minArea: '4'})[k] ?? null), {confidence: 0.3, minArea: 4, classes: [1, 0]});
});

test('export writes colored, masked and JSON training data that agree with each other, seals it and registers the MCAP', async t => {
  const f = await setup(t);
  const job = await f.finish(f.service.submit({runId: f.runId, settings: {confidence: 0.25, outputs: ['colored', 'masked', 'json'], binaryMasks: true}}));
  assert.equal(job.state, 'done', job.error);
  const ds = job.datasetDir, read = rel => fs.readFileSync(path.join(ds, rel));
  for (const rel of ['images/000000.png', 'colored/000002.png', 'masks/000001.png', 'masks/binary/crack/000000.png', 'labels/000000.txt', 'annotations.json', 'classes.json', 'counts.csv', 'data.yaml', 'manifest.json']) assert.ok(fs.existsSync(path.join(ds, rel)), rel);
  // masks: 8-bit gray, native size, values 0..K
  const mask = PNG.sync.read(read('masks/000000.png'));
  assert.deepEqual([mask.width, mask.height], [W, H]);
  const values = new Set(); for (let i = 0; i < W * H; i++) values.add(mask.data[i * 4]);
  assert.deepEqual([...values].sort(), [0, 1, 2]);
  const binary = PNG.sync.read(read('masks/binary/corrosion/000000.png')); assert.equal(binary.data[(8 * W + 25) * 4], 255);
  // COCO
  const coco = JSON.parse(read('annotations.json'));
  assert.deepEqual(coco.categories.map(c => [c.id, c.name]), [[1, 'crack'], [2, 'corrosion']]);
  assert.equal(coco.images.length, 3); assert.equal(coco.annotations.length, 3, '0.9 crack + 0.3 corrosion + 0.6 corrosion');
  for (const a of coco.annotations) { assert.ok(a.area > 0 && a.bbox.length === 4 && a.segmentation[0].length >= 6 && a.iscrowd === 0); assert.ok(coco.images.some(i => i.id === a.image_id)); }
  assert.deepEqual(coco.images.map(i => i.counts), [{crack: 1, corrosion: 1}, {crack: 0, corrosion: 0}, {crack: 0, corrosion: 1}]);
  // counts.csv agrees with the JSON
  const rows = read('counts.csv').toString().trim().split('\n').map(l => l.split(','));
  assert.deepEqual(rows[0], ['frame', 'source_ordinal', 'timestamp_ns', 'file_name', 'crack', 'corrosion', 'total']);
  rows.slice(1).forEach((r, i) => { assert.equal(Number(r[4]), coco.images[i].counts.crack); assert.equal(Number(r[5]), coco.images[i].counts.corrosion); assert.equal(Number(r[6]), coco.annotations.filter(a => a.image_id === coco.images[i].id).length); });
  assert.deepEqual(coco.counts.totals, {crack: 1, corrosion: 2});
  // YOLO-seg: one line per instance, coordinates in [0,1]
  const lines = read('labels/000000.txt').toString().trim().split('\n');
  assert.equal(lines.length, 2); for (const line of lines) { const [cls, ...xy] = line.split(' ').map(Number); assert.ok([0, 1].includes(cls)); assert.ok(xy.length >= 6 && xy.every(v => v >= 0 && v <= 1)); }
  assert.equal(read('labels/000001.txt').toString(), '', 'negative frame has an empty label file');
  // manifest provenance: exported images are the verified model-node inputs
  const manifest = JSON.parse(read('manifest.json'));
  assert.equal(manifest.modelNodeRun.id, f.runId);
  for (const frame of manifest.frames) assert.equal(sha(read(frame.file)), frame.inputSha256);
  // MCAP: registered like model-node outputs, reopened with one message per frame per topic
  const reg = f.registrations.find(r => r.id === 'annotations-' + job.id);
  assert.ok(reg); assert.equal(job.output.id, reg.id); assert.equal(reg.modelNodeRunId, f.runId);
  assert.deepEqual(job.result.topics.map(t => t.topic), ['/annotations/cam/color/colored', '/annotations/cam/color/mask', '/annotations/cam/color/frames']);
  const opened = await openRecording(reg.path); let messages = 0;
  try { for await (const m of opened.reader.readMessages()) { messages++; if (opened.reader.channelsById.get(m.channelId).topic.endsWith('/frames')) assert.ok('counts' in JSON.parse(Buffer.from(m.data).toString())); } } finally { await opened.close(); }
  assert.equal(messages, 9);
  // Tar download round-trips through the system tar.
  const tar = path.join(f.root, 'dataset.tar'), out = fs.createWriteStream(tar);
  await f.service.writeArchive(job.id, out); await new Promise(r => out.end(r));
  assert.equal(fs.statSync(tar).size, f.service.datasetArchive(job.id).size);
  const listing = execFileSync('tar', ['-tf', tar]).toString().split('\n');
  assert.ok(listing.includes(`annotations-${job.id.slice(0, 8)}/annotations.json`)); assert.ok(listing.includes(`annotations-${job.id.slice(0, 8)}/masks/binary/crack/000000.png`));
  // Sealed: a changed file invalidates the export and its artifacts.
  fs.appendFileSync(path.join(ds, 'counts.csv'), 'tampered\n');
  assert.equal(f.service.get(job.id).state, 'failed'); assert.throws(() => f.service.artifact(job.id, 'dataset/counts.csv'), e => e.status === 409);
});

test('output mode limits what is written; a restarted service reloads the sealed export', async t => {
  const f = await setup(t);
  const job = await f.finish(f.service.submit({runId: f.runId, settings: {confidence: 0.5, outputs: ['masked']}}));
  assert.equal(job.state, 'done', job.error);
  assert.ok(fs.existsSync(path.join(job.datasetDir, 'masks'))); for (const absent of ['colored', 'labels', 'annotations.json', 'masks/binary']) assert.ok(!fs.existsSync(path.join(job.datasetDir, absent)), absent);
  assert.deepEqual(job.result.topics.map(t => t.topic.split('/').at(-1)), ['mask', 'frames']);
  const again = createAnnotationService({workRoot: f.root, modelNodes: f.modelNodes, registerOutput: async () => null});
  assert.equal(again.get(job.id).state, 'done'); assert.equal(again.list(f.runId).length, 1);
});

test('semantic JSON runs count connected components per class; the class filter can drop background', async t => {
  const f = await setup(t, {kind: 'semantic'});
  const s = f.service.summary(f.runId, {confidence: 0.1, classes: [1, 2]});
  assert.equal(s.source.kind, 'semantic');
  assert.deepEqual(s.frames.map(fr => fr.counts), [{1: 1, 2: 1}, {1: 0, 2: 0}, {1: 1, 2: 1}]);
  assert.deepEqual(f.service.summary(f.runId, {confidence: 0.5, classes: [1, 2]}).frames.map(fr => fr.total), [1, 0, 1]);
  const job = await f.finish(f.service.submit({runId: f.runId, settings: {confidence: 0.1, classes: [1, 2], outputs: ['json']}}));
  assert.equal(job.state, 'done', job.error);
  const coco = JSON.parse(fs.readFileSync(path.join(job.datasetDir, 'annotations.json')));
  assert.deepEqual(coco.categories.map(c => c.name), ['crack', 'corrosion']); assert.equal(coco.annotations.length, 4);
  assert.ok(coco.annotations.every(a => a.geometry === 'mask' && a.area === a.bbox[2] * a.bbox[3]), 'components are the painted rectangles');
});

test('runs without instance data, unknown runs and empty class filters are refused', async t => {
  const f = await setup(t, {output: 'overlay'});
  assert.throws(() => f.service.summary(f.runId, {}), e => e.status === 409 && /JSON output/.test(e.message));
  assert.deepEqual(f.service.eligibleRuns('capture'), []);
  assert.throws(() => f.service.summary('not-a-run', {}), e => e.status === 400);
  const g = await setup(t);
  assert.throws(() => g.service.submit({runId: g.runId, settings: {classes: []}}), e => e.status === 400);
});
