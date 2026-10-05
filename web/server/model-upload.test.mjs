import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {inspectOnnx, recogniseSegmentation, ultralyticsNames} from './onnx-inspect.js';
import {createRegistry, normalizeMeta, idFor, publicEntry, STAGING} from './registry.js';
import {publishOnnx} from './publish.js';
import {createConverter, installScript, convertArgs, publicJob} from './convert.js';
import {authorized} from './auth.js';
import {fakeBlob, encodeOnnx, RFDETR_OUT, YOLO_OUT} from './fakes.test-helpers.mjs';

const sha = b => createHash('sha256').update(b).digest('hex');

test('ONNX header: opset, IO shapes, metadata; initializer payloads skipped', () => {
  const m = inspectOnnx(encodeOnnx({outputs: RFDETR_OUT(), metadata: {names: "{0: 'bolt', 1: 'rivet'}"}, initializerBytes: 50000}));
  assert.equal(m.opsets['ai.onnx'], 17);
  assert.deepEqual(m.inputs, [{name: 'input', type: 'float32', shape: [1, 3, 768, 768]}]);
  assert.deepEqual(m.outputs.map(o => o.name), ['dets', 'labels', 'masks']);
  assert.equal(m.initializers, 1);
  assert.deepEqual(ultralyticsNames(m.metadata.names), ['bolt', 'rivet']);
  assert.throws(() => inspectOnnx(Uint8Array.from([1, 2, 3])), /ONNX|truncated|wire/);
});

test('recognise the three browser runner families and refuse what they cannot decode', () => {
  const rec = opts => recogniseSegmentation(inspectOnnx(encodeOnnx(opts)));
  assert.deepEqual(rec({outputs: RFDETR_OUT(1, 200)}), {family: 'rfdetr-seg', input: [768, 768], classCount: 1, metadataClasses: null, problems: []});
  const y = rec({inputs: [['images', [1, 3, 640, 640]]], outputs: YOLO_OUT(1), metadata: {names: "{0: 'crack'}"}});
  assert.equal(y.family, 'yolo-seg'); assert.equal(y.classCount, 1); assert.deepEqual(y.metadataClasses, ['crack']);
  assert.equal(rec({inputs: [['pixel_values', [1, 3, 512, 512]]], outputs: [['logits', [1, 3, 128, 128]]]}).family, 'segformer');
  assert.match(rec({outputs: [['depth', [1, 280, 504]]]}).problems.join(), /Unrecognised outputs/);
  assert.match(rec({opset: 9, outputs: RFDETR_OUT()}).problems.join(), /opset 9/);
  assert.match(rec({outputs: RFDETR_OUT(), extraOpsets: {'com.custom': 1}}).problems.join(), /Custom operator/);
  assert.match(rec({inputs: [['input', [1, 3, 'h', 'w']]], outputs: RFDETR_OUT()}).problems.join(), /fixed \[1, 3, H, W\]/);
  assert.match(rec({outputs: RFDETR_OUT().slice(0, 2)}).problems.join(), /no masks/);
  assert.match(recogniseSegmentation(inspectOnnx(encodeOnnx({outputs: RFDETR_OUT()})), 'yolo-seg').problems.join(), /not yolo-seg/);
});

test('metadata validation', () => {
  assert.deepEqual(normalizeMeta({classes: ' rust , ', conf: '0.3', imgsz: '432', family: 'rfdetr-seg'}), {family: 'rfdetr-seg', classes: ['rust'], conf: 0.3, imgsz: 432, label: '', uploadedBy: '', name: ''});
  for (const bad of [{family: 'resnet'}, {conf: 2}, {imgsz: 50}, {classes: ','}, []]) assert.throws(() => normalizeMeta(bad), e => e.status === 400);
  assert.ok(STAGING.test('staging/123e4567-e89b-42d3-a456-426614174000.pth'));
  for (const p of ['models/x.onnx', 'staging/../models/a.onnx', 'staging/abc.onnx', 'registry/x.json']) assert.ok(!STAGING.test(p));
});

test('publish an ONNX upload: copy from staging, registry entry, duplicate, list, delete; built-ins untouchable', async () => {
  const blob = fakeBlob(), registry = createRegistry(blob);
  const bytes = encodeOnnx({outputs: RFDETR_OUT(1, 200), inputs: [['input', [1, 3, 432, 432]]]});
  const staging = 'staging/123e4567-e89b-42d3-a456-426614174000.onnx';
  blob.files.set(staging, Buffer.from(bytes)); blob.files.set('models/rfdetr-seg-2xl-fasteners-768.onnx', Buffer.from('builtin'));
  const source = {via: 'onnx', name: 'Rust.onnx', bytes: bytes.length, sha256: sha(bytes)};
  const r = await publishOnnx({bytes, sha256: sha(bytes), meta: normalizeMeta({classes: 'rust', uploadedBy: 'ben'}), source, registry, blob, fromStaging: staging, now: () => '2026-10-06T12:00:00.000Z'});
  assert.equal(r.duplicate, false);
  const {id, file} = idFor('Rust.onnx', sha(bytes));
  assert.equal(r.model.id, id); assert.equal(r.model.file, file);
  assert.deepEqual([r.model.kind, r.model.input, r.model.classes, r.model.numSelect], ['rfdetr-seg', [432, 432], ['rust'], 200]);
  assert.equal(r.model.uploaded.by, 'ben'); assert.equal(r.model.uploaded.at, '2026-10-06T12:00:00.000Z');
  assert.ok(!JSON.stringify(r).includes('blob.vercel-storage'), 'no Blob URLs in responses');
  assert.deepEqual(blob.files.get(`models/${file}`), Buffer.from(bytes));
  assert.deepEqual((await registry.list()).map(e => e.id), [id]);
  assert.equal((await publishOnnx({bytes, sha256: sha(bytes), meta: {}, source, registry, blob})).duplicate, true);
  assert.equal((await publishOnnx({bytes, sha256: sha(bytes), meta: normalizeMeta({name: 'renamed.onnx'}), source, registry, blob})).model.id, id, 'same bytes under another name = duplicate');
  await assert.rejects(publishOnnx({bytes, sha256: sha(bytes), meta: normalizeMeta({classes: 'a,b', name: 'other'}), source, registry, blob}), e => e.status === 422 && /2 class name/.test(e.message));
  await assert.rejects(registry.remove('rfdetr-seg-2xl-fasteners'), e => e.status === 400);
  await registry.remove(id);
  assert.equal(blob.files.has(`models/${file}`), false); assert.equal((await registry.list()).length, 0);
  assert.ok(blob.files.has('models/rfdetr-seg-2xl-fasteners-768.onnx'), 'built-in weights untouched');
});

test('class names: typed > checkpoint > ONNX metadata > generated', async () => {
  const blob = fakeBlob(), registry = createRegistry(blob), y = encodeOnnx({inputs: [['images', [1, 3, 640, 640]]], outputs: YOLO_OUT(2), metadata: {names: "{0: 'a', 1: 'b'}"}});
  const pub = (meta, name, conversion) => publishOnnx({bytes: y, sha256: sha(Buffer.concat([y, Buffer.from(name)])), meta, source: {via: 'onnx', name, bytes: 1, sha256: 'x'.repeat(64)}, registry, blob, conversion});
  assert.deepEqual((await pub({}, 'm1')).model.classes, ['a', 'b']);
  assert.deepEqual((await pub({classes: ['x', 'y']}, 'm2')).model.classes, ['x', 'y']);
  assert.deepEqual((await pub({}, 'm3', {classes: ['p', 'q']})).model.classes, ['p', 'q']);
  const g = encodeOnnx({inputs: [['pixel_values', [1, 3, 512, 512]]], outputs: [['logits', [1, 3, 128, 128]]]});
  assert.deepEqual((await publishOnnx({bytes: g, sha256: sha(g), meta: {}, source: {via: 'onnx', name: 's', bytes: 1, sha256: 'x'.repeat(64)}, registry, blob})).model.classes, ['class 0', 'class 1', 'class 2']);
});

test('auth: Basic admin:<STUDIO_PASS> only', () => {
  const req = h => new Request('https://x/api/web/models', {headers: h ? {authorization: h} : {}});
  const b = s => 'Basic ' + Buffer.from(s).toString('base64');
  assert.equal(authorized(req(b('admin:pw')), 'pw'), true);
  for (const h of [null, b('admin:nope'), b('root:pw'), 'Bearer pw', b('admin:pw')]) assert.equal(authorized(req(h), h === b('admin:pw') ? undefined : 'pw'), false);
});

// ---- conversion job state machine with a fake sandbox ----
function fakeSandbox({exitAfterPolls = 1, result, onnx}) {
  const state = {created: 0, stopped: 0, policy: null, polls: 0, written: [], commands: []};
  const sbx = {
    name: 'sbx-test',
    async writeFiles(files) { state.written.push(...files.map(f => f.path)); },
    async runCommand(params) {
      state.commands.push(params);
      if (params.detached) return {cmdId: 'cmd-1'};
      return {exitCode: 0, stdout: async () => 'rfdetr_version=1.11.2\n{"torch":"2.13.0+cpu","rfdetr":"1.11.2"}', stderr: async () => ''};
    },
    async updateNetworkPolicy(p) { state.policy = p; },
    async getCommand() { state.polls++; return {exitCode: state.polls > exitAfterPolls ? (result.ok ? 0 : 3) : null, stderr: async () => ''}; },
    async readFileToBuffer({path}) {
      if (path.endsWith('progress.json')) return Buffer.from(JSON.stringify({stage: state.polls > 0 ? 'parity' : 'converting'}));
      if (path.endsWith('result.json')) return Buffer.from(JSON.stringify(result));
      if (path.endsWith('.onnx')) return Buffer.from(onnx);
      return null;
    },
    async stop() { state.stopped++; },
  };
  return {state, Sandbox: {create: async opts => { state.created++; state.createOpts = opts; return sbx; }, get: async () => sbx}};
}

test('convert job: boot -> install (rfdetr from checkpoint) -> deny-all -> convert -> parity pass -> published', async () => {
  const blob = fakeBlob(), registry = createRegistry(blob);
  const staging = 'staging/123e4567-e89b-42d3-a456-426614174001.pth';
  blob.files.set(staging, Buffer.from('pickle-bytes')); blob.files.set('parity/0004.png', Buffer.from('png'));
  const onnx = encodeOnnx({inputs: [['input', [1, 3, 432, 432]]], outputs: RFDETR_OUT(1, 200)});
  const result = {ok: true, family: 'rfdetr-seg', input: [432, 432], classes: ['rust'], numSelect: 200, conf: 0.25, rfdetrVersion: '1.11.2', onnx: {file: 'model.onnx', sha256: sha(onnx), bytes: onnx.length},
    parity: {passed: true, summary: '4 frame(s): 5/5 matched', criteria: {}, synthetic: false, frames: [{frame: '0004', torch: 2, onnx: 2, matched: 2, unmatched: 0, pass: true}]}};
  const {state, Sandbox} = fakeSandbox({result, onnx});
  const conv = createConverter({blob, registry, Sandbox});
  const job = await conv.create({staging, name: 'Rust.pth', meta: normalizeMeta({label: 'RF-DETR Seg Medium · rust'})});
  assert.equal(job.state, 'starting');
  await conv.boot(job);
  assert.equal(state.policy, 'deny-all', 'network cut before the checkpoint is unpickled');
  assert.equal(state.createOpts.persistent, false);
  assert.ok(state.written.some(p => p.endsWith('/work/weights.pth')) && state.written.some(p => p.endsWith('/work/frames/0004.png')) && state.written.some(p => p.endsWith('/tools/webgpu_convert_check.py')));
  assert.ok(!JSON.stringify(state.commands).includes('BLOB_READ_WRITE'), 'no Blob token in the sandbox');
  let j = await conv.poll(job.id);
  assert.equal(j.state, 'converting'); assert.equal(j.stage, 'parity', 'progress.json stage surfaces');
  const pending = [];
  j = await conv.poll(job.id, {waitUntil: p => pending.push(p)});
  assert.equal(j.state, 'publishing');
  await Promise.all(pending);
  j = await conv.poll(job.id);
  assert.equal(j.state, 'published');
  assert.equal(j.model.label, 'RF-DETR Seg Medium · rust');
  assert.equal(j.model.uploaded.conversion.checkpointRfdetrVersion, '1.11.2');
  assert.equal(j.model.uploaded.parity.passed, true);
  assert.equal(blob.files.has(staging), false, 'staging deleted');
  assert.equal(state.stopped, 1, 'sandbox stopped');
  const pub = publicJob(j);
  assert.ok(!('sandboxId' in pub) && !('staging' in pub) && !('cmdId' in pub));
});

test('convert job: parity failure is not published and reports numbers', async () => {
  const blob = fakeBlob(), registry = createRegistry(blob);
  const staging = 'staging/123e4567-e89b-42d3-a456-426614174002.pth';
  blob.files.set(staging, Buffer.from('pickle'));
  const result = {ok: false, family: 'rfdetr-seg', error: 'PyTorch-vs-ONNX parity failed: 3 unmatched', parity: {passed: false, summary: '3 unmatched', frames: []}};
  const {state, Sandbox} = fakeSandbox({result, exitAfterPolls: 0, onnx: new Uint8Array()});
  const conv = createConverter({blob, registry, Sandbox});
  const job = await conv.create({staging, name: 'bad.pth', meta: normalizeMeta({})});
  await conv.boot(job);
  const j = await conv.poll(job.id);
  assert.equal(j.state, 'failed'); assert.match(j.error, /parity failed/); assert.equal(j.parity.summary, '3 unmatched');
  assert.equal((await registry.list()).length, 0); assert.equal(blob.files.has(staging), false); assert.equal(state.stopped, 1);
});

test('install script pins torch and picks rfdetr from the checkpoint; converter args carry metadata', () => {
  const s = installScript('pth');
  assert.match(s, /torch==2\.13\.0 torchvision==0\.28\.0/);
  assert.match(s, /rfdetr_version/); assert.match(s, /"rfdetr==\$RF"/); assert.match(s, /weights_only=True/);
  assert.deepEqual(convertArgs({meta: {family: 'rfdetr-seg', imgsz: 432, conf: 0.3}}, 'pth').slice(-6), ['--family', 'rfdetr-seg', '--imgsz', '432', '--conf', '0.3']);
});
