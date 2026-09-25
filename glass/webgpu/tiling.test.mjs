import test from 'node:test';
import assert from 'node:assert/strict';
import {normalizeTiling, tileGrid, mergeNms, createStitcher} from './tiling.js';

test('normalizeTiling: off, defaults per model kind, validation', () => {
  assert.equal(normalizeTiling(null, 'instance'), null);
  assert.equal(normalizeTiling({grid: null}, 'instance'), null);
  assert.equal(normalizeTiling({grid: [1, 1]}, 'semantic'), null);
  assert.deepEqual(normalizeTiling({grid: [2, 2]}, 'instance'), {grid: [2, 2], overlap: 0, merge: 'nms', nmsIou: 0.5});
  assert.deepEqual(normalizeTiling({grid: [3, 3], overlap: 0.25}, 'semantic'), {grid: [3, 3], overlap: 0.25, merge: 'stitch', nmsIou: 0.5});
  assert.deepEqual(normalizeTiling({grid: [2, 2], merge: 'concat', overlap: 0.2}, 'instance').merge, 'concat');
  assert.equal(normalizeTiling({grid: [2, 2], merge: 'nms'}, 'semantic').merge, 'stitch'); // shim default merge on a semantic model
  assert.equal(normalizeTiling({grid: [2, 2], merge: 'max'}, 'semantic').merge, 'max');
  assert.throws(() => normalizeTiling({grid: [2, 2], overlap: 0.5}, 'instance'));
  assert.throws(() => normalizeTiling({grid: [2, 2], merge: 'blend'}, 'instance'));
  assert.throws(() => normalizeTiling({grid: [0, 2]}, 'instance'));
});

test('tileGrid covers the frame exactly with the requested overlap', () => {
  const tiles = tileGrid(1280, 720, {grid: [3, 3], overlap: 0.2});
  assert.equal(tiles.length, 9);
  assert.deepEqual(tiles[0], {index: 0, col: 0, row: 0, x: 0, y: 0, w: 492, h: 277});
  // Identical to web/sw/model-runs.js tileRects (3x3, overlap 0.2, 1280x720).
  assert.deepEqual(tiles.map(t => [t.x, t.y, t.w, t.h]).slice(0, 4), [[0, 0, 492, 277], [394, 0, 492, 277], [788, 0, 492, 277], [0, 222, 492, 277]]);
  const last = tiles.at(-1);
  assert.equal(last.x + last.w, 1280); assert.equal(last.y + last.h, 720);
  const ov = (tiles[0].x + tiles[0].w - tiles[1].x) / tiles[0].w;
  assert.ok(Math.abs(ov - 0.2) < 0.01, `overlap ${ov}`);
  const cover = new Uint8Array(1280 * 720);
  for (const t of tiles) for (let y = t.y; y < t.y + t.h; y++) for (let x = t.x; x < t.x + t.w; x++) cover[y * 1280 + x] = 1;
  assert.ok(cover.every(v => v === 1));
  assert.deepEqual(tileGrid(1280, 720, {grid: [2, 1], overlap: 0}).map(t => [t.x, t.w]), [[0, 640], [640, 640]]);
});

test('mergeNms is class-aware and keeps the higher score', () => {
  const kept = mergeNms([
    {cls: 0, score: 0.6, box: [0, 0, 10, 10]}, {cls: 0, score: 0.9, box: [1, 1, 11, 11]},
    {cls: 1, score: 0.5, box: [0, 0, 10, 10]}, {cls: 0, score: 0.4, box: [50, 50, 60, 60]}], 0.5);
  assert.deepEqual(kept.map(k => k.score), [0.9, 0.5, 0.4]);
});

test('stitcher reproduces a probability field that every tile agrees on', () => {
  const W = 40, H = 30, classes = ['a', 'b'], tiles = tileGrid(W, H, {grid: [3, 2], overlap: 0.3}), st = createStitcher(W, H, classes, tiles);
  const field = (x, y) => (x + y) / (W + H);
  for (const t of tiles) {
    const n = t.w * t.h, p = new Float32Array(2 * n);
    for (let y = 0; y < t.h; y++) for (let x = 0; x < t.w; x++) { const v = field(t.x + x, t.y + y); p[y * t.w + x] = v; p[n + y * t.w + x] = 1 - v; }
    st.add(t, p);
  }
  const out = st.finish();
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) assert.ok(Math.abs(out[y * W + x] - field(x, y)) < 1e-5);
});
