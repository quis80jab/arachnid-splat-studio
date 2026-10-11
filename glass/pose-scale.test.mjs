import {test} from 'node:test';
import assert from 'node:assert/strict';
import {estimateScaleFromDepth, overlapScore} from './pose-scale.js';

// A random metric scene seen from two cameras 0.6 m apart; COLMAP reports the translation /2.5.
function scene(seed = 3) {
  let x = seed; const rnd = () => (x = (x * 16807) % 2147483647) / 2147483647;
  const pts = Array.from({length: 4000}, () => [rnd() * 4 - 2, rnd() * 3 - 1.5, -(2 + rnd() * 3)]);   // Three.js camera: −z forward
  const yaw = .15, q = [0, Math.sin(yaw / 2), 0, Math.cos(yaw / 2)], inv = [0, -Math.sin(yaw / 2), 0, Math.cos(yaw / 2)];
  const rot = (qq, p) => { const [qx, qy, qz, qw] = qq, [vx, vy, vz] = p, tx = 2 * (qy * vz - qz * vy), ty = 2 * (qz * vx - qx * vz), tz = 2 * (qx * vy - qy * vx);
    return [vx + qw * tx + (qy * tz - qz * ty), vy + qw * ty + (qz * tx - qx * tz), vz + qw * tz + (qx * ty - qy * tx)]; };
  const tB = [0.6, 0.05, -0.1];
  const camB = pts.map(p => rot(inv, [p[0] - tB[0], p[1] - tB[1], p[2] - tB[2]]));
  return {a: {q: [0, 0, 0, 1], t: [0, 0, 0], points: pts}, b: {q, t: tB.map(v => v / 2.5), points: camB}};
}

test('recovers the metric scale of an unscaled track from overlapping metric depth', () => {
  const {a, b} = scene();
  const r = estimateScaleFromDepth([[a, b]]);
  assert.ok(Math.abs(r.scale - 2.5) / 2.5 < .05, `scale ${r.scale}`);
  assert.ok(r.score > .9 && r.score > r.scoreAtZero, `score ${r.score} vs ${r.scoreAtZero}`);
  assert.ok(overlapScore(a, b, 2.5) > overlapScore(a, b, 1));
});

test('rotation-only motion carries no scale and is refused', () => {
  const {a, b} = scene();
  assert.equal(estimateScaleFromDepth([[a, {...b, t: [0, 0, 0]}]]).scale, null);
  assert.equal(estimateScaleFromDepth([]).scale, null);
});

test('COLMAP optical-convention poses are converted to the viewer (Three.js) camera convention', async () => {
  const {opticalToThreeCamera, rotateByQuat} = await import('./slam-preview-data.js');
  // COLMAP camera rotated 90° about world Y (looking along world +X in optical terms: z_opt → +X).
  const s = Math.SQRT1_2, colmap = {tx: 1, ty: 2, tz: 3, qx: 0, qy: s, qz: 0, qw: s, timeMs: 0};
  const optical = [0.1, -0.2, 2];                    // 2 m in front of the camera, OpenCV axes
  const three = [optical[0], -optical[1], -optical[2]];   // the same physical point, Three.js camera axes
  const want = rotateByQuat([colmap.qx, colmap.qy, colmap.qz, colmap.qw], optical).map((v, i) => v + [1, 2, 3][i]);
  const p = opticalToThreeCamera(colmap), got = rotateByQuat([p.qx, p.qy, p.qz, p.qw], three).map((v, i) => v + [1, 2, 3][i]);
  got.forEach((v, i) => assert.ok(Math.abs(v - want[i]) < 1e-9, `${got} vs ${want}`));
});
