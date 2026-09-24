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

import {sampleWindows, frameQuality, cameraSetup, recoveryAdvice, MAX_CANDIDATES_PER_FRAME} from './recover-pose.mjs';

test('sampleWindows keeps the requested count and offers up to eight candidates per frame, covering the capture', () => {
  const w = sampleWindows(886, 110);
  assert.equal(w.length, 110);
  assert.equal(w[0].start, 0);
  assert.equal(w.at(-1).end, 886);
  w.forEach((x, i) => { if (i) assert.equal(x.start, w[i - 1].end); });
  assert.ok(w.every(x => x.candidates.length >= 1 && x.candidates.length <= MAX_CANDIDATES_PER_FRAME));
  assert.ok(w.every(x => x.candidates.every(c => c >= x.start && c < x.end)));
  // A 20k-frame capture still scores a bounded number of candidates.
  assert.equal(sampleWindows(20000, 32).reduce((n, x) => n + x.candidates.length, 0), 32 * MAX_CANDIDATES_PER_FRAME);
  // One candidate per window when every frame is sampled.
  assert.ok(sampleWindows(50, 400).every(x => x.candidates.length === 1));
});

test('frameQuality flags blank frames and ranks a sharp frame above a blurred one', () => {
  const w = 64, h = 36, sharp = new Uint8Array(w * h), soft = new Float64Array(w * h), blank = new Uint8Array(w * h).fill(255);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { sharp[y * w + x] = ((x >> 2) + (y >> 2)) % 2 ? 220 : 30; }
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    let s = 0; for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) s += sharp[(y + dy) * w + x + dx]; soft[y * w + x] = s / 9;
  }
  assert.equal(frameQuality(blank, w, h).contrast, 0);
  assert.ok(frameQuality(sharp, w, h).sharpness > frameQuality(soft, w, h).sharpness);
});

test('recorded calibration: fixed pinhole when undistorted, fixed K + fitted OpenCV distortion when distorted, estimate when absent', () => {
  const k = {width: 1280, height: 720, fx: 646.26, fy: 645.6, cx: 647.6, cy: 373.8};
  const pin = cameraSetup({...k, distortion_model: 'plumb_bob', D: [0, 0, 0, 0, 0]}, 1280, 720);
  assert.equal(pin.model, 'PINHOLE'); assert.deepEqual(pin.refine, {focal: 0, principal: 0, extra: 0});
  assert.equal(cameraSetup({...k, distortion_model: 'none'}, 1280, 720).model, 'PINHOLE');
  const rs = cameraSetup({...k, distortion_model: 'Inverse Brown Conrady', D: [-0.056, 0.065, 0, 0.0004, -0.02]}, 1280, 720);
  assert.equal(rs.model, 'OPENCV'); assert.deepEqual(rs.refine, {focal: 0, principal: 0, extra: 1});
  assert.equal(rs.args.at(-1), '646.26,645.6,647.6,373.8,0,0,0,0');
  assert.equal(cameraSetup(null, 1280, 720).model, 'SIMPLE_RADIAL');
  assert.equal(cameraSetup(k, 640, 480).model, 'SIMPLE_RADIAL'); // calibration for another size is not used
});

test('a coverage failure names a denser retry and whether a recorded-pose fallback exists', () => {
  const gate = {registered: 51, extracted: 110};
  const none = recoveryAdvice({gate, count: 886, requested: 110, fragments: [{registered: 51}, {registered: 30}]});
  assert.match(none, /2 unconnected pieces \(51 \+ 30 frames\)/);
  assert.match(none, /Retry with 220 frames/);
  assert.match(none, /no recorded pose topic/);
  assert.match(recoveryAdvice({gate, count: 886, requested: 110, poseTopics: ['/arkit/pose']}), /recorded poses \(\/arkit\/pose\)/);
  assert.match(recoveryAdvice({gate: {registered: 60, extracted: 100}, count: 100, requested: 100}), /Every usable frame was already sampled/);
});
