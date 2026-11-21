import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {DEPTH_MODELS, DEPTH_MODEL_PROFILES, DEFAULT_DEPTH_MODEL, RESEARCH_LICENSE, RESEARCH_NOTICE, PROFILES_FILE,
  createResearchAckStore, depthProducerCommand, depthLicenseFields, datasetLicenseFor, writeDatasetLicense, readDatasetLicense,
  depthNodeRuntime, isMetricDepthModel} from './depth-model-registry.mjs';
import {createCudaReconstructionService} from './cuda-trainer-service.mjs';
import {DA_SIZES, daSize, RESEARCH_ONLY_NOTICE} from './studio-sketch-state.js';
import {DEPTH_NODE_MODELS, modelNodeRequest, modelNodeDefaults} from './model-node-state.js';

const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), 'depth-registry-'));

test('profiles are pinned, licensed, and the default is never research-only', () => {
  const raw = JSON.parse(fs.readFileSync(PROFILES_FILE, 'utf8'));
  assert.deepEqual(DEPTH_MODELS.map(m => m.id), ['da3-small', 'da3-base', 'da3mono-large', 'da3metric-large', 'depthpro2-s', 'depthpro2-b', 'depthpro2-l']);
  for (const [id, p] of Object.entries(DEPTH_MODEL_PROFILES)) {
    assert.match(p.modelRevision, /^[0-9a-f]{40}$/, id); assert.match(p.checkpointSha256, /^[0-9a-f]{64}$/, id);
    assert.equal(p.license, raw.profiles[id].provenance.license);
    assert.ok(Object.isFrozen(p));
  }
  assert.equal(DEFAULT_DEPTH_MODEL, 'da3-small');
  assert.equal(DEPTH_MODELS.find(m => m.id === DEFAULT_DEPTH_MODEL).researchOnly, false);
  assert.deepEqual(DEPTH_MODELS.filter(m => m.researchOnly).map(m => m.id), ['depthpro2-s', 'depthpro2-b', 'depthpro2-l']);
  for (const m of DEPTH_MODELS.filter(m => m.researchOnly)) {assert.equal(m.license, RESEARCH_LICENSE); assert.equal(m.notice, RESEARCH_NOTICE);}
  assert.deepEqual(DEPTH_MODELS.filter(m => m.metric).map(m => m.id), ['da3metric-large', 'depthpro2-s', 'depthpro2-b', 'depthpro2-l']);
  assert.equal(RESEARCH_NOTICE, 'Research use only · non-commercial (Apple ML Research Model license)');
  // The browser copies of the list agree with the server registry, notice text included.
  assert.equal(RESEARCH_ONLY_NOTICE, RESEARCH_NOTICE);
  assert.deepEqual(DA_SIZES.map(z => [z.modelId, z.metric, z.researchOnly]), DEPTH_MODELS.map(m => [m.id, m.metric, m.researchOnly]));
  assert.deepEqual(DEPTH_NODE_MODELS.map(z => [z.id, z.metric, z.researchOnly]), DEPTH_MODELS.map(m => [m.id, m.metric, m.researchOnly]));
  for (const z of DA_SIZES.filter(z => z.researchOnly)) assert.match(z.note, /Research use only · non-commercial \(Apple ML Research Model license\)/);
});

test('no silent research-only choice: unknown sizes and model ids fall back to the Apache-2.0 default', () => {
  assert.equal(daSize(undefined).modelId, 'da3-small');
  assert.equal(daSize('nonsense').modelId, 'da3-small');
  assert.equal(daSize('dp2-l').modelId, 'depthpro2-l'); // only an explicit pick selects it
  const config = {...modelNodeDefaults('cap', '/image', '00000000-0000-4000-8000-000000000000'), adapter: 'depth-anything'};
  assert.equal(modelNodeRequest({...config, modelId: 'depthpro2-x'}).modelId, 'da3-small');
  assert.equal(modelNodeRequest({...config, modelId: 'depthpro2-b'}).modelId, 'depthpro2-b');
  assert.equal(modelNodeRequest({...config, modelId: 'da3metric-large'}).modelId, 'da3metric-large');
});

test('research acknowledgement is explicit, exact, and remembered per workspace', () => {
  const dir = tmp(), store = createResearchAckStore(dir);
  assert.equal(store.require('da3metric-large'), null); // Apache-2.0 needs nothing
  for (const id of ['depthpro2-s', 'depthpro2-b', 'depthpro2-l'])
    assert.throws(() => store.require(id), e => e.status === 428 && e.code === 'RESEARCH_ACK_REQUIRED' && e.notice === RESEARCH_NOTICE);
  assert.throws(() => store.require('da3-large'), e => e.status === 400); // CC BY-NC DA3 Large is not offered
  assert.throws(() => store.acknowledge({notice: 'ok'}), /quote the licence notice/);
  assert.throws(() => store.acknowledge({license: 'cc-by-nc', notice: RESEARCH_NOTICE}), /Unknown research licence/);
  const entry = store.acknowledge({notice: RESEARCH_NOTICE});
  assert.equal(entry.acknowledged, true); assert.deepEqual(entry.models, ['depthpro2-s', 'depthpro2-b', 'depthpro2-l']);
  assert.equal(store.require('depthpro2-l').license, RESEARCH_LICENSE);
  assert.ok(createResearchAckStore(dir).get(), 'remembered across restarts of this workspace');
  assert.equal(createResearchAckStore(tmp()).get(), null, 'another workspace must acknowledge on its own');
});

test('producer commands: metric needs CameraInfo, Depth Pro 2 needs the acknowledgement and uses its own venv + video windows', () => {
  const base = {imagesDir: '/i', outDir: '/o', env: {}};
  assert.throws(() => depthProducerCommand({...base, model: 'depthpro2-b', cameraJson: '/c.json'}), e => e.code === 'RESEARCH_ACK_REQUIRED');
  assert.throws(() => depthProducerCommand({...base, model: 'da3metric-large'}), /CameraInfo/);
  assert.throws(() => depthProducerCommand({...base, model: 'da3-giant'}), /Unsupported depth model/);
  const da3 = depthProducerCommand({...base, model: 'da3metric-large', cameraJson: '/c.json'});
  assert.ok(da3.python.endsWith('/.venvs/depth-anything/bin/python')); assert.ok(da3.args[0].endsWith('tools/depth_anything_export.py'));
  assert.deepEqual(da3.args.slice(-2), ['--camera-json', '/c.json']);
  const dp2 = depthProducerCommand({...base, model: 'depthpro2-l', acknowledged: true, ordered: true});
  assert.ok(dp2.python.endsWith('/.venvs/depthpro2/bin/python')); assert.ok(dp2.args[0].endsWith('tools/depth_pro2_export.py'));
  assert.ok(dp2.args.includes('--acknowledge-research-only')); assert.ok(dp2.args.includes('--video'));
  assert.ok(!depthProducerCommand({...base, model: 'depthpro2-l', acknowledged: true}).args.includes('--video'));
  assert.equal(depthNodeRuntime('da3metric-large', {}).requiresCamera, true);
  assert.equal(depthNodeRuntime('depthpro2-s', {}).requiresCamera, false); // falls back to the pinned focal estimator
  assert.equal(isMetricDepthModel('da3mono-large'), false);
});

test('licence flag propagates: catalog fields -> dataset sidecar -> CUDA splat run', async () => {
  assert.deepEqual(depthLicenseFields('da3-small'), {license: 'apache-2.0'});
  assert.deepEqual(depthLicenseFields('depthpro2-s'), {license: RESEARCH_LICENSE, researchOnly: true, licenseNotice: RESEARCH_NOTICE});
  assert.equal(datasetLicenseFor([{id: 'a', license: 'apache-2.0'}]), null);
  const grounded = {id: 'grounded-1', depthModel: 'depthpro2-s', ...depthLicenseFields('depthpro2-s')};
  const lic = datasetLicenseFor([{id: 'colour'}, grounded, {id: 'pose'}]);
  assert.deepEqual(lic.licenseSources, [{id: 'grounded-1', depthModel: 'depthpro2-s'}]);
  const recon = tmp(), datasetDir = path.join(recon, 'dataset');
  fs.mkdirSync(path.join(datasetDir, 'images'), {recursive: true}); fs.mkdirSync(path.join(datasetDir, 'sparse'));
  writeDatasetLicense(recon, lic);
  assert.equal(readDatasetLicense(recon).license, RESEARCH_LICENSE);
  assert.equal(readDatasetLicense(tmp()), null);
  const trainer = {capabilities: async () => ({targets: []}), train: async () => ({ply: '/x/splat_10.ply', finalSplats: 1, version: 'v', metrics: null})};
  const svc = createCudaReconstructionService({workRoot: tmp(), trainer,
    resolveDataset: spec => ({datasetDir, datasetId: spec.datasetId, captureId: 'c', ...readDatasetLicense(recon)})});
  const job = svc.submit({datasetId: 'prepared:1', strategy: 'mrnf', iterations: 10});
  assert.equal(job.license, RESEARCH_LICENSE); assert.equal(job.researchOnly, true);
  await svc.tasks.get(job.id);
  const done = svc.get(job.id);
  assert.equal(done.state, 'completed', done.error); assert.equal(done.result.license, RESEARCH_LICENSE); assert.equal(done.result.researchOnly, true);
});
