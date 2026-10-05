import test from 'node:test';
import assert from 'node:assert/strict';
import {createWebModelUpload} from './model-upload.js';

const file = (name, size = 100) => ({name, size});
const model = {id: 'u-rust-abc', label: 'RF-DETR Seg · rust · 432', kind: 'rfdetr-seg', classes: ['rust'], input: [432, 432], uploaded: {by: 'admin'}};

test('ONNX: client upload to staging, then publish; runners reload', async () => {
  const calls = [], stages = [], progress = [];
  let reloaded = 0;
  const web = createWebModelUpload({reload: async () => { reloaded++; }, ask: async () => ({family: 'auto', name: 'm.onnx'}),
    uploadImpl: async (pathname, f, opts) => { calls.push(['upload', pathname, opts.access, opts.handleUploadUrl, opts.multipart]); opts.onUploadProgress({percentage: 50}); },
    fetchJson: async (url, opts) => { calls.push([url, JSON.parse(opts.body)]); return {model, duplicate: false}; }});
  const r = await web.upload(file('m.onnx', 200 * 1024 * 1024), {onProgress: p => progress.push(p), onStage: s => stages.push(s)});
  assert.match(calls[0][1], /^staging\/[0-9a-f-]{36}\.onnx$/);
  assert.deepEqual(calls[0].slice(2), ['private', '/api/web/models/token', true]);
  assert.equal(calls[1][0], '/api/web/models/publish'); assert.equal(calls[1][1].staging, calls[0][1]);
  assert.deepEqual(progress, [0, 0.5, 1]); assert.equal(reloaded, 1);
  assert.equal(r.model.id, 'u-rust-abc'); assert.equal(r.model.probe.framework, 'rfdetr');
  assert.match(stages.at(-1), /Published/);
});

test('.pth: convert job polled through its stages; failure surfaces parity numbers', async () => {
  const states = [{state: 'starting', stage: 'starting'}, {state: 'installing', stage: 'installing'}, {state: 'converting', stage: 'parity'}, {state: 'published', stage: 'published', model, parity: {summary: '26/26 matched'}}];
  const stages = [];
  let i = 0;
  const web = createWebModelUpload({ask: async () => ({}), uploadImpl: async () => {}, sleep: async () => {},
    fetchJson: async url => (url.endsWith('/convert') ? {job: {id: 'j', ...states[0]}} : {job: {id: 'j', ...states[++i]}})});
  const r = await web.upload(file('rust.pth'), {onStage: s => stages.push(s)});
  assert.equal(r.parity.summary, '26/26 matched');
  assert.ok(stages.some(s => /Installing/.test(s)) && stages.some(s => /parity/.test(s)));
  const failing = createWebModelUpload({ask: async () => ({}), uploadImpl: async () => {}, sleep: async () => {},
    fetchJson: async url => (url.endsWith('/convert') ? {job: {id: 'j', state: 'starting'}} : {job: {id: 'j', state: 'failed', error: 'PyTorch-vs-ONNX parity failed: 2 unmatched', parity: {summary: '2 unmatched'}}})});
  await assert.rejects(failing.upload(file('bad.pt')), /Not published: PyTorch-vs-ONNX parity failed/);
});

test('cancel and unsupported files never upload', async () => {
  let uploads = 0;
  const web = createWebModelUpload({ask: async () => null, uploadImpl: async () => { uploads++; }});
  await assert.rejects(web.upload(file('m.onnx')), /cancelled/);
  await assert.rejects(web.upload(file('m.h5')), /Choose a \.onnx/);
  assert.equal(uploads, 0);
});
