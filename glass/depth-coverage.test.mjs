import {test} from 'node:test';
import assert from 'node:assert/strict';
import {normalizeCoverage, coverageSelector, selectCoverage, coverageKey, nearestSortedIndex, DENSE_FRAME_CAP} from './depth-coverage.mjs';

test('legacy sampled coverage keeps the 1–32 bound; dense validates stride / window / cap', () => {
  assert.deepEqual(normalizeCoverage(null), {mode: 'sampled', maxFrames: 8});
  assert.deepEqual(normalizeCoverage(undefined, {legacyMaxFrames: 32}), {mode: 'sampled', maxFrames: 32});
  for (const bad of [0, 33, 1.5]) assert.throws(() => normalizeCoverage(null, {legacyMaxFrames: bad}), /1–32/);
  assert.deepEqual(normalizeCoverage({mode: 'dense'}), {mode: 'dense', stride: 3, startSec: null, endSec: null, cap: DENSE_FRAME_CAP});
  assert.throws(() => normalizeCoverage({mode: 'dense', stride: 4}), /Stride/);
  assert.throws(() => normalizeCoverage({mode: 'dense', startSec: 5, endSec: 2}), /after its start/);
  assert.throws(() => normalizeCoverage({mode: 'dense', cap: 5000}), /capped/);
  assert.throws(() => normalizeCoverage({mode: 'all'}), /mode/);
  assert.equal(coverageKey(normalizeCoverage({mode: 'dense', stride: 5, startSec: 1, endSec: 2})), 'dense:5:1:2:800');
});

test('dense selection: every stride-th frame from the first in-window frame, capped', () => {
  const times = Array.from({length: 30}, (_, i) => 100 + i * 0.1);   // 10 fps, arbitrary origin
  assert.deepEqual(selectCoverage(times, normalizeCoverage({mode: 'dense', stride: 3})), [0, 3, 6, 9, 12, 15, 18, 21, 24, 27]);
  assert.deepEqual(selectCoverage(times, normalizeCoverage({mode: 'dense', stride: 5, startSec: 1.05, endSec: 2.05})), [11, 16]);
  assert.deepEqual(selectCoverage(times, normalizeCoverage({mode: 'dense', stride: 1, cap: 3})), [0, 1, 2]);
  assert.deepEqual(selectCoverage(times, normalizeCoverage(null, {legacyMaxFrames: 3})), [0, 15, 29]);
  const sel = coverageSelector(normalizeCoverage(null, {legacyMaxFrames: 4}), {count: 2});
  assert.equal(sel.expected, 2);
  assert.throws(() => coverageSelector(normalizeCoverage(null), {count: 0}), /No image messages/);
});

test('nearestSortedIndex: binary search with earliest-wins ties, BigInt clocks', () => {
  const ds = [10n, 20n, 30n].map(t => ({t}));
  assert.equal(nearestSortedIndex(ds, 24n, d => d.t), 1);
  assert.equal(nearestSortedIndex(ds, 25n, d => d.t), 1, 'tie keeps the earlier frame like the old linear scan');
  assert.equal(nearestSortedIndex(ds, 99n, d => d.t), 2);
  assert.equal(nearestSortedIndex(ds, 0n, d => d.t), 0);
  assert.equal(nearestSortedIndex([], 1), -1);
  // Same answer as the O(N·M) scan on a random sorted list.
  const xs = Array.from({length: 500}, () => Math.round(Math.random() * 1e6)).sort((a, b) => a - b);
  for (let k = 0; k < 200; k++) { const q = Math.random() * 1e6; let best = 0; for (let i = 1; i < xs.length; i++) if (Math.abs(xs[i] - q) < Math.abs(xs[best] - q)) best = i;
    assert.equal(Math.abs(xs[nearestSortedIndex(xs, q)] - q), Math.abs(xs[best] - q)); }
});
