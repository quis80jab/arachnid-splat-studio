import {test} from 'node:test';
import assert from 'node:assert/strict';
import {rotateIntrinsics, rotateRaster, rotatePixel, rotateCameraPoint, detectRotation, normalizeRotation, ROTATIONS} from './source-rotation.js';

const project = ([X, Y, Z], k) => [k.fx * X / Z + k.cx, k.fy * Y / Z + k.cy];
const K = {width: 1280, height: 720, fx: 645.2, fy: 644.6, cx: 647.6, cy: 373.8};

test('rotated intrinsics project the rolled camera point onto the rotated pixel (no skew) for every rotation', () => {
  for (const deg of ROTATIONS) {
    const k = rotateIntrinsics(K, deg);
    assert.equal(k.width, deg % 180 ? K.height : K.width);assert.equal(k.height, deg % 180 ? K.width : K.height);
    for (const p of [[0.3, -0.2, 2], [-1, 0.5, 4], [0, 0, 1]]) {
      const [u, v] = project(p, K), [u2, v2] = project(rotateCameraPoint(p, deg), k), [eu, ev] = rotatePixel(u, v, K.width, K.height, deg);
      assert.ok(Math.abs(u2 - eu) < 1e-9 && Math.abs(v2 - ev) < 1e-9, `rotation ${deg}: (${u2},${v2}) vs (${eu},${ev})`);
    }
  }
  assert.deepEqual(rotateIntrinsics(rotateIntrinsics(K, 90), 270), K);
});

test('raster rotation moves pixels the same way (bytes per pixel preserved)', () => {
  // 3×2 frame, 1 byte per pixel: rows [1 2 3] [4 5 6]
  const src = Uint8Array.from([1, 2, 3, 4, 5, 6]);
  assert.deepEqual([...rotateRaster(src, 3, 2, 1, 90).data], [4, 1, 5, 2, 6, 3]);   // 2 wide × 3 tall, CW
  assert.deepEqual([...rotateRaster(src, 3, 2, 1, 180).data], [6, 5, 4, 3, 2, 1]);
  assert.deepEqual([...rotateRaster(src, 3, 2, 1, 270).data], [3, 6, 2, 5, 1, 4]);
  const rgb = Uint8Array.from([10, 11, 12, 20, 21, 22]);     // 2×1, 3 bytes per pixel
  const r = rotateRaster(rgb, 2, 1, 3, 90);
  assert.deepEqual([r.width, r.height, ...r.data], [1, 2, 10, 11, 12, 20, 21, 22]);
  const z16 = Uint16Array.from([1, 2, 3, 4]);
  assert.ok(rotateRaster(z16, 2, 2, 1, 90).data instanceof Uint16Array);
  assert.equal(normalizeRotation(-90), 270);assert.throws(() => normalizeRotation(45), /Rotation/);
});

test('detection: metadata wins, transposed camera_info means a portrait capture, otherwise 0', () => {
  assert.deepEqual(detectRotation({metadata: {orientation: 'portrait'}}).deg, 90);
  assert.deepEqual(detectRotation({metadata: {rotation: '270'}}).deg, 270);
  const aspect = detectRotation({imageWidth: 720, imageHeight: 1280, info: {width: 1280, height: 720}});
  assert.equal(aspect.deg, 90);assert.equal(aspect.source, 'aspect');
  const orin = detectRotation({imageWidth: 1280, imageHeight: 720, info: {width: 1280, height: 720}});
  assert.equal(orin.deg, 0);assert.match(orin.reason, /matches camera_info/);
});

test('composing the pose with cameraUnrollQuat keeps world points fixed when the raster is rotated', async () => {
  const {cameraUnrollQuat} = await import('./source-rotation.js');
  const {rotateByQuat} = await import('./slam-preview-data.js');
  const mul = (a, b) => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
  const q = [0.1, 0.3, -0.2, 0.927], n = Math.hypot(...q), pose = q.map(v => v / n);
  const optical = [0.4, -0.3, 2.5], three = p => [p[0], -p[1], -p[2]];
  for (const deg of ROTATIONS) {
    const rotatedThree = three(rotateCameraPoint(optical, deg)), qq = mul(pose, cameraUnrollQuat(deg));
    const a = rotateByQuat(pose, three(optical)), b = rotateByQuat(qq, rotatedThree);
    a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < 1e-9, `deg ${deg}: ${a} vs ${b}`));
  }
});
