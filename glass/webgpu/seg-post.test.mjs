import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {letterbox, decodeYoloSeg, segformerPost, pyRound, da3Preprocess, largestComponent, MODEL_NODE_SCHEMA, modelNodeFrame} from './seg-post.js';
import {instancesFromPrediction, instancesFromSemantic} from '../annotation-core.mjs';

test('letterbox matches Ultralytics geometry', () => {
  assert.deepEqual(letterbox(1280, 720, [384, 640]), {r: 0.5, nw: 640, nh: 360, left: 0, top: 12, W: 640, H: 384});
  assert.deepEqual(letterbox(1280, 720, [640, 640]), {r: 0.5, nw: 640, nh: 360, left: 0, top: 140, W: 640, H: 640});
});

test('DA3 intermediate size uses Python rounding', () => {
  assert.equal(pyRound(283.5), 284);
  assert.equal(pyRound(282.5), 282);
  const out = da3Preprocess(new Uint8ClampedArray(1280 * 720 * 4).fill(100), 1280, 720, [280, 504]);
  assert.equal(out.length, 504 * 280 * 4);
  assert.equal(out[0], 100);
});

test('SegFormer post: argmax, confidence threshold and class stats', () => {
  // 2 classes, 2x2 logits upsampled to 4x4. Class 1 dominates the right column.
  const logits = Float32Array.from([5, 0, 5, 0, /* class 1 */ 0, 5, 0, 5]);
  const r = segformerPost({logits, dims: [1, 2, 2, 2], width: 4, height: 4, classes: ['a', 'b'], conf: 0.95});
  assert.deepEqual([...r.labels.slice(0, 4)], [0, 0, 1, 1]);
  assert.equal(r.confidence[0], Math.round(255 / (1 + Math.exp(-5)))); // edge pixel: logits 5 vs 0
  // Inner columns interpolate to 3.75 vs 1.25 (p≈0.924 < 0.95): label kept, confidence zeroed, as in Python.
  assert.equal(r.confidence[1], 0);
  assert.equal(r.labels.length, 16);
  // Feeds the Annotation node's semantic path unchanged.
  const inst = instancesFromSemantic({labels: r.labels, confidence: r.confidence, width: 4, height: 4, classCount: 2}, {confidence: 0.95});
  assert.ok(inst.length >= 2);
});

test('largestComponent keeps the biggest 8-connected blob', () => {
  const data = Uint8Array.from([1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1]);
  const m = largestComponent({x0: 0, y0: 0, w: 4, h: 3, data});
  assert.deepEqual([...m.data], [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1]);
});

const FIX = process.env.WEBGPU_FIXTURES || '/Users/ben/work/studio-webgpu-shots/fixtures';
const expected = path.join(FIX, 'yolo-0005.expected.json');
test('YOLOv8-seg decode matches Ultralytics on the same ONNX outputs', {skip: !fs.existsSync(expected) && 'no local fixture'}, () => {
  const ref = JSON.parse(fs.readFileSync(expected, 'utf8'));
  const f32 = file => { const b = fs.readFileSync(path.join(FIX, file)); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); };
  const lb = letterbox(ref.width, ref.height, [ref.dims1[2] * 4, ref.dims1[3] * 4]);
  const dec = decodeYoloSeg({out0: f32('yolo-0005.out0.f32'), dims0: ref.dims0, protos: f32('yolo-0005.out1.f32'), dimsP: ref.dims1,
    classes: ['crack'], width: ref.width, height: ref.height, box: lb, conf: 0.25});
  assert.equal(dec.predictions.length, ref.conf.length);
  dec.predictions.forEach((p, i) => {
    assert.ok(Math.abs(p.confidence - ref.conf[i]) < 1e-5, `conf ${i}`);
    const b = [p.box.x1, p.box.y1, p.box.x2, p.box.y2];
    b.forEach((v, k) => assert.ok(Math.abs(v - ref.boxes[i][k]) < 0.5, `box ${i}.${k} ${v} vs ${ref.boxes[i][k]}`));
    const rel = Math.abs(p.maskPixels - ref.maskPixels[i]) / ref.maskPixels[i];
    assert.ok(rel < 0.03, `mask ${i}: ${p.maskPixels} vs ${ref.maskPixels[i]}`);
  });
  // The model-node/v1 JSON frame feeds the Annotation node's instance path unchanged.
  const frame = modelNodeFrame({key: '0005', width: ref.width, height: ref.height, classes: ['crack'], predictions: dec.predictions, report: {}});
  assert.equal(frame.schema, MODEL_NODE_SCHEMA);
  const inst = instancesFromPrediction(JSON.parse(JSON.stringify(frame)), {width: ref.width, height: ref.height, classCount: 1});
  assert.equal(inst.length, ref.conf.length);
  assert.ok(inst.every(i => i.geometry === 'polygon' && i.area > 0));
});
