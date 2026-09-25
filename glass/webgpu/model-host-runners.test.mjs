import test from 'node:test';
import assert from 'node:assert/strict';
import {selectFrames} from './model-host-runners.js';

const entries = Array.from({length: 20}, (_, i) => ({t: String(1_000_000_000_000n + BigInt(i) * 100_000_000n)})); // 10 Hz
test('selectFrames: single frame, window, stride and cap', () => {
  assert.deepEqual(selectFrames(entries, {frameIndex: 4}), [4]);
  assert.deepEqual(selectFrames(entries, {frameIndex: 40}), []);
  assert.deepEqual(selectFrames(entries, {startSec: 0.5, durationSec: 0.5}), [5, 6, 7, 8, 9, 10]);
  assert.deepEqual(selectFrames(entries, {stride: 5}), [0, 5, 10, 15]);
  assert.deepEqual(selectFrames(entries, {stride: 2, maxFrames: 3, startSec: 1}), [10, 12, 14]);
});
