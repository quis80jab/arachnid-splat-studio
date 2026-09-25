import test from 'node:test';
import assert from 'node:assert/strict';
import {normalizeTiling, tileRects, createModelRuns, DEFAULT_TILING} from './model-runs.js';

test('tiling: defaults, validation, and [1,1] as untiled', () => {
  assert.deepEqual(normalizeTiling(undefined), DEFAULT_TILING);
  assert.deepEqual(normalizeTiling({grid: [1, 1]}).grid, null);
  assert.deepEqual(normalizeTiling({grid: [3, 2], overlap: 0.1, merge: 'mean', nmsIou: 0.4}), {grid: [3, 2], overlap: 0.1, merge: 'mean', nmsIou: 0.4});
  for (const bad of [{grid: [2]}, {grid: [0, 2]}, {overlap: 0.5}, {merge: 'vote'}, {nmsIou: 0}, [], 'x']) assert.throws(() => normalizeTiling(bad), e => e.statusCode === 400);
});

test('tileRects covers the frame edge to edge with the requested overlap', () => {
  const rects = tileRects(1280, 720, {grid: [3, 3], overlap: 0.2});
  assert.equal(rects.length, 9);
  assert.equal(Math.max(...rects.map(r => r.x + r.width)), 1280);
  assert.equal(Math.max(...rects.map(r => r.y + r.height)), 720);
  assert.ok(rects[1].x < rects[0].x + rects[0].width, 'neighbouring tiles overlap');
  assert.deepEqual(tileRects(640, 480, null), [{x: 0, y: 0, width: 640, height: 480, col: 0, row: 0}]);
});

test('jobs go to the submitting tab and follow the page host messages', async () => {
  const sent = [];
  const runs = createModelRuns({getCapture: async id => ({id}), dispatch: async (message, route) => sent.push([message.type, route.clientId]), hostTimeoutMs: 50});
  const job = await runs.submit({captureId: 'c1', topic: '/cam', tiling: {grid: [2, 2]}}, {clientId: 'tab-1'});
  assert.deepEqual(sent[0], ['studio-model-run', 'tab-1']);
  assert.equal(job.request.tiling.merge, 'nms');
  runs.onMessage({type: 'studio-model-accepted', id: job.id, runner: 'r'});
  runs.onMessage({type: 'studio-model-progress', id: job.id, completed: 1, total: 2});
  runs.onMessage({type: 'studio-model-result', id: job.id, result: {frames: [{}, {}]}});
  assert.equal(runs.get(job.id).state, 'done');
  const orphan = await runs.submit({captureId: 'c1', topic: '/cam'});
  await new Promise(r => setTimeout(r, 80));
  assert.equal(runs.get(orphan.id).state, 'failed', 'no host answering fails instead of hanging');
});
