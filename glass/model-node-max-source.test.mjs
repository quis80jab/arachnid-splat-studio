import test from 'node:test';
import assert from 'node:assert/strict';
import {createModelNodeMaxSource, pickMaxSibling} from './model-node-max-source.mjs';

const GB = 1024 ** 3;
const siblings = [
  {id: 'siteA/scan1/scan.bag', name: 'scan.bag', bytes: 4.6 * GB},
  {id: 'siteA/scan1/scan-preview.bag', name: 'scan-preview.bag', bytes: 0.2 * GB},
  {id: 'siteA/scan1/scan-mobile.bag', name: 'scan-mobile.bag', bytes: 0.3 * GB},
  {id: 'siteA/scan1/notes.txt', name: 'notes.txt', bytes: 1000}
];

function harness(overrides = {}) {
  const calls = {imports: [], runs: []};
  const deps = {
    getCapture: id => ({id, siteId: 'siteA', scanId: 'scan1', name: 'scan-mobile.bag', path: '/x/' + id}),
    sizeOf: () => 0.3 * GB,                                  // current = mobile take
    listS3: async () => siblings,
    findImported: () => null,
    importCapture: async ({key, name}) => { calls.imports.push({key, name}); return {id: 'cap-max', name}; },
    topicsOf: async () => ['/video/image', '/camera/color'],
    submitRun: spec => { calls.runs.push(spec); return {id: 'job-1', state: 'processing', request: spec}; },
    ...overrides
  };
  return {deps, calls, svc: createModelNodeMaxSource(deps)};
}

test('pickMaxSibling picks the largest bag/mcap strictly larger, preferring canonical scan.bag', () => {
  assert.equal(pickMaxSibling(siblings, 0.3 * GB).name, 'scan.bag');
  // A non-canonical larger sibling wins when there is no scan.bag.
  const noCanonical = [{id: 'a/b/take-A.bag', name: 'take-A.bag', bytes: 2 * GB}, {id: 'a/b/take-B.bag', name: 'take-B.bag', bytes: 3 * GB}];
  assert.equal(pickMaxSibling(noCanonical, GB).name, 'take-B.bag');
  // Nothing strictly larger than the current source.
  assert.equal(pickMaxSibling(siblings, 5 * GB), null);
  // Non-recording objects are ignored.
  assert.equal(pickMaxSibling([{id: 'a/b/x.txt', name: 'x.txt', bytes: 9 * GB}], 0), null);
});

test('discover returns the full scan target when the current source is a smaller sibling', async () => {
  const {svc} = harness();
  const result = await svc.discover('cap-mobile');
  assert.equal(result.target.name, 'scan.bag');
  assert.equal(result.target.key, 'siteA/scan1/scan.bag');
  assert.equal(result.target.bytes, 4.6 * GB);
  assert.equal(result.currentBytes, 0.3 * GB);
  assert.equal(result.alreadyImportedId, null);
});

test('discover returns null when the source is already the max, or has no scan folder', async () => {
  const alreadyMax = harness({sizeOf: () => 4.6 * GB});
  assert.equal((await alreadyMax.svc.discover('cap')).target, null);
  assert.equal((await alreadyMax.svc.discover('cap')).reason, 'already-max');

  const noFolder = harness({getCapture: id => ({id, name: 'clip.video.mcap', path: '/x', siteId: null, scanId: null})});
  const r = await noFolder.svc.discover('cap');
  assert.equal(r.target, null);
  assert.equal(r.reason, 'no-scan-folder');
});

test('discover surfaces the already-imported capture id (dedupe)', async () => {
  const {svc} = harness({findImported: (siteId, scanId, name) => siteId === 'siteA' && scanId === 'scan1' && name === 'scan.bag' ? {id: 'cap-existing'} : null});
  const result = await svc.discover('cap-mobile');
  assert.equal(result.alreadyImportedId, 'cap-existing');
});

test('runOnMax imports the max bag, verifies the topic, and runs the SAME config against it', async () => {
  const {svc, calls} = harness();
  const request = {captureId: 'cap-mobile', topic: '/video/image', adapter: 'auto', modelId: 'yolo', confidence: 0.3, outputTopic: '/model/video/image'};
  const job = await svc.runOnMax(request);
  assert.equal(calls.imports.length, 1);
  assert.equal(calls.imports[0].key, 'siteA/scan1/scan.bag');
  assert.equal(calls.runs.length, 1);
  // Same config, only the capture changed to the imported max.
  assert.equal(calls.runs[0].captureId, 'cap-max');
  assert.equal(calls.runs[0].topic, '/video/image');
  assert.equal(calls.runs[0].modelId, 'yolo');
  assert.equal(calls.runs[0].confidence, 0.3);
  assert.equal(job.id, 'job-1');
});

test('runOnMax reuses an already-imported max capture instead of importing again', async () => {
  const {svc, calls} = harness({findImported: () => ({id: 'cap-existing'}), getCapture: id => ({id, siteId: 'siteA', scanId: 'scan1', name: id === 'cap-existing' ? 'scan.bag' : 'scan-mobile.bag', path: '/x/' + id})});
  await svc.runOnMax({captureId: 'cap-mobile', topic: '/video/image'});
  assert.equal(calls.imports.length, 0, 'no re-import');
  assert.equal(calls.runs[0].captureId, 'cap-existing');
});

test('runOnMax fails with a clear topic-named error when the full scan lacks the topic', async () => {
  const {svc, calls} = harness({topicsOf: async () => ['/camera/color']});
  await assert.rejects(() => svc.runOnMax({captureId: 'cap-mobile', topic: '/video/image'}),
    e => e.statusCode === 422 && /does not carry the topic \/video\/image/.test(e.message) && /scan\.bag/.test(e.message));
  assert.equal(calls.runs.length, 0, 'no run submitted when the topic is absent');
});

test('runOnMax refuses when there is no larger scan (already max)', async () => {
  const {svc} = harness({sizeOf: () => 4.6 * GB});
  await assert.rejects(() => svc.runOnMax({captureId: 'cap', topic: '/video/image'}), e => e.statusCode === 409 && /largest scan/.test(e.message));
});

test('runOnMax validates the request shape', async () => {
  const {svc} = harness();
  await assert.rejects(() => svc.runOnMax({topic: '/video/image'}), e => e.statusCode === 400);
  await assert.rejects(() => svc.runOnMax({captureId: 'c', topic: 'video'}), e => e.statusCode === 400);
});

test('createModelNodeMaxSource requires every dependency', () => {
  assert.throws(() => createModelNodeMaxSource({getCapture: () => {}}), /requires/);
});

test('discover lists the S3 scan folder as site/scan with no trailing slash', async () => {
  const seen = [];
  const {svc} = harness({listS3: async prefix => { seen.push(prefix); return siblings; }});
  await svc.discover('cap-mobile');
  assert.deepEqual(seen, ['siteA/scan1']);
  // Mirror the S3 lister's own rule: at most two segments, each non-empty and safe.
  const segments = seen[0].split('/');
  assert.ok(segments.length <= 2 && segments.every(x => /^[A-Za-z0-9_.-]+$/.test(x)));
});
