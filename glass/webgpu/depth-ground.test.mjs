import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {robustAffine, groundFrame, median, resizeDepth, GroundingRefusal} from './depth-ground.js';
import {parseNpy} from '../depth-colormap.js';

test('median matches numpy semantics', () => {
  assert.equal(median(Float64Array.from([3, 1, 2])), 2);
  assert.equal(median(Float64Array.from([4, 1, 3, 2])), 2.5);
  const r = Float64Array.from({length: 1001}, (_, i) => (i * 7919) % 1001);
  assert.equal(median(r), 500);
});

test('robust affine recovers scale/shift through outliers', () => {
  const n = 5000, x = new Float64Array(n), y = new Float64Array(n);
  let s = 1;
  const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < n; i++) { x[i] = 0.5 + rnd(); y[i] = 2.5 * x[i] - 0.4 + (rnd() - 0.5) * 0.01; }
  for (let i = 0; i < n; i += 10) y[i] += 5; // 10% gross outliers
  const fit = robustAffine(x, y);
  assert.ok(Math.abs(fit.a - 2.5) < 0.01, `a=${fit.a}`);
  assert.ok(Math.abs(fit.b + 0.4) < 0.01, `b=${fit.b}`);
});

test('refuses nonpositive scale and too few pixels', () => {
  const x = Float64Array.from({length: 400}, (_, i) => 1 + i / 400), y = Float64Array.from(x, v => 3 - v);
  assert.throws(() => robustAffine(x, y), GroundingRefusal);
  assert.throws(() => groundFrame(new Float32Array(100).fill(1), new Float32Array(100).fill(1)), GroundingRefusal);
});

test('groundFrame applies the fit to every predicted pixel and encodes Z16 mm', () => {
  const n = 64 * 64, rel = new Float32Array(n), sensor = new Float32Array(n);
  for (let i = 0; i < n; i++) { rel[i] = 0.5 + (i % 64) / 64 + Math.floor(i / 64) / 128; if (i % 3 === 0) sensor[i] = rel[i] * 2 + 0.25; }
  const {fit, metric, z16} = groundFrame(rel, sensor);
  assert.ok(Math.abs(fit.a - 2) < 1e-6 && Math.abs(fit.b - 0.25) < 1e-6);
  assert.equal(fit.denseValidFraction, 1);
  assert.ok(Math.abs(metric[1] - (rel[1] * 2 + 0.25)) < 1e-5);
  assert.equal(z16[1], Math.round(metric[1] * 1000));
});

test('resizeDepth keeps invalid pixels invalid', () => {
  const src = Float32Array.from([1, 1, 0, 1]), out = resizeDepth(src, 2, 2, 4, 4);
  assert.equal(out[0], 1);
  assert.equal(out[15], 1);
  assert.equal(out[2 * 4 + 1], 0); // touches the invalid source pixel
});

// Parity with the Python production grounding on real D455 frames, when the local fixture exists
// (produced by rig_bag_sample.mjs + depth_anything_export.py + depth_ground.py; see WEBGPU-COMPUTE.md).
const FIX = process.env.WEBGPU_GROUND_FIXTURE || '/Users/ben/work/studio-webgpu-shots';
const pyReport = path.join(FIX, 'mac-backend/grounded-w1/report.json');
test('matches depth_ground.py fits on real D455 frames', {skip: !fs.existsSync(pyReport) && 'no local fixture'}, () => {
  const report = JSON.parse(fs.readFileSync(pyReport, 'utf8'));
  for (const frame of report.frames) {
    const stem = path.parse(frame.name).name;
    const rel = parseNpy(fs.readFileSync(path.join(FIX, 'mac-backend/da3-w1/raw', stem + '.npy')).buffer.slice(0));
    const buf = fs.readFileSync(path.join(FIX, 'sample-d455/sensor-depth', stem + '.f32'));
    const sensor = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
    const t = performance.now();
    const {fit} = groundFrame(rel.values, sensor);
    const ms = performance.now() - t;
    assert.ok(Math.abs(fit.a - frame.fit.a) / frame.fit.a < 1e-6, `${stem}: a ${fit.a} vs ${frame.fit.a}`);
    assert.ok(Math.abs(fit.b - frame.fit.b) < 1e-6, `${stem}: b ${fit.b} vs ${frame.fit.b}`);
    assert.equal(fit.groundingPixels, frame.fit.groundingPixels);
    console.log(`# ${stem} a=${fit.a.toFixed(6)} b=${fit.b.toFixed(6)} px=${fit.groundingPixels} ${ms.toFixed(1)} ms`);
  }
});
