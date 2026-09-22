import test from 'node:test';
import assert from 'node:assert/strict';
import {sampleIndices, recoveryGate, MAX_RECOVERY_FRAMES} from './recover-pose.mjs';

const sorted = set => [...set].sort((a, b) => a - b);

test('sampleIndices raises the ceiling to 400 and spreads uniformly across the capture', () => {
  assert.equal(MAX_RECOVERY_FRAMES, 400);
  const idx = sampleIndices(1000, 400);
  assert.equal(idx.size, 400);
  const arr = sorted(idx);
  assert.equal(arr[0], 0);
  assert.equal(arr.at(-1), 999);
  // strictly increasing, roughly even spacing (uniform sampler).
  const gaps = arr.slice(1).map((v, i) => v - arr[i]);
  assert.ok(gaps.every(g => g >= 1), 'monotonic increasing');
  assert.ok(Math.max(...gaps) - Math.min(...gaps) <= 1, 'uniform spacing within 1');
});

test('sampleIndices honors an explicit count between 8 and the max, and the default of 32', () => {
  assert.equal(sampleIndices(1000, 200).size, 200);
  assert.equal(sampleIndices(1000).size, 32);          // no limit -> default 32
  assert.equal(sampleIndices(1000, 0).size, 32);       // falsy limit -> default 32
});

test('sampleIndices caps at the maximum and never exceeds the available frame count', () => {
  assert.equal(sampleIndices(1000, 999).size, 400);    // capped at MAX_RECOVERY_FRAMES
  assert.equal(sampleIndices(1000, 5000).size, 400);
  assert.equal(sampleIndices(50, 400).size, 50);       // min(count, n)
  assert.equal(sampleIndices(400, 400).size, 400);
});

test('sampleIndices keeps the lower bound of 8 and a configurable maximum', () => {
  assert.throws(() => sampleIndices(7, 32), /At least eight/);
  assert.equal(sampleIndices(1000, 300, 250).size, 250);   // lower configurable max
  assert.equal(sampleIndices(1000, 8).size, 8);
});

test('the pose-recovery gate is unchanged (still 8 frames / 0.9 registration / 1.5px / 30 points)', () => {
  assert.equal(recoveryGate({extracted: 400, registered: 400, meanReprojPx: 1.0, points: 5000}).pass, true);
  assert.equal(recoveryGate({extracted: 400, registered: 300, meanReprojPx: 1.0, points: 5000}).pass, false); // <0.9 registered
  assert.equal(recoveryGate({extracted: 100, registered: 100, meanReprojPx: 2.0, points: 5000}).pass, false); // >1.5px
  assert.equal(recoveryGate({extracted: 100, registered: 100, meanReprojPx: 1.0, points: 29}).pass, false);   // <30 points
});
