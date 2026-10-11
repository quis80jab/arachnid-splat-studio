import {test} from 'node:test';
import assert from 'node:assert/strict';
import {sanitizePoseTrack, poseAt, poseSampleProblem, poseHealthLabel} from './pose-sanitize.js';

const P = (timeMs, tx, ty = 0, tz = 0, q = [0, 0, 0, 1]) => ({tx, ty, tz, qx: q[0], qy: q[1], qz: q[2], qw: q[3], timeMs});

test('a rotation-only track (translation 0 in every sample, like orin-jun13 /arkit/pose) is invalid, not "at the origin"', () => {
  const q = [0.2113, -0.3393, -0.7267, -0.5586], n = Math.hypot(...q), unit = q.map(v => v / n);
  const h = sanitizePoseTrack(Array.from({length: 255}, (_, i) => P(i * 50, 0, 0, 0, unit)));
  assert.equal(h.valid, false);assert.equal(h.rotationOnly, true);assert.match(h.reason, /translation is exactly zero in all 255/);
  assert.deepEqual(h.track, []);
  assert.match(poseHealthLabel(h, '/arkit/pose'), /no usable poses/);
});

test('null / NaN / zero-quaternion samples and isolated zero translations are dropped; a moving track stays valid', () => {
  const raw = [P(0, 0.0), P(50, 0.1), null, {...P(100, 0.2), qw: NaN}, {...P(150, 0.3), qx: 0, qy: 0, qz: 0, qw: 0}, P(200, 0, 0, 0), P(250, 0.5), P(250, 0.5)];
  const h = sanitizePoseTrack(raw);
  assert.equal(h.valid, true);
  assert.deepEqual(h.track.map(p => p.timeMs), [50, 250]);
  assert.equal(h.dropped['null sample'], 1);assert.equal(h.dropped['non-finite value'], 1);assert.equal(h.dropped['zero quaternion'], 1);
  assert.equal(h.dropped['zero translation (null sample)'], 2);assert.equal(h.dropped['duplicate clock'], 1);
  assert.equal(poseSampleProblem({...P(0, 1), qw: 1.5}), 'non-unit quaternion');
  assert.equal(sanitizePoseTrack([]).valid, false);
  assert.match(sanitizePoseTrack([P(0, 1), P(10, 1.0001)]).reason, /never moves/);
});

test('short gaps interpolate (lerp + slerp); long gaps and far samples return null', () => {
  const s = Math.SQRT1_2, track = sanitizePoseTrack([P(0, 0.001), P(400, 1, 0, 0, [0, 0, s, s]), P(2000, 2)]).track;
  const mid = poseAt(track, 200);
  assert.equal(mid.interpolated, true);assert.ok(Math.abs(mid.tx - 0.5005) < 1e-9);
  assert.ok(Math.abs(Math.hypot(mid.qx, mid.qy, mid.qz, mid.qw) - 1) < 1e-9);assert.ok(Math.abs(mid.qz - Math.sin(Math.PI / 8)) < 1e-6, 'slerp half way to a 90° yaw');
  assert.equal(poseAt(track, 1200), null, '1.6 s gap is not bridged');
  assert.equal(poseAt(track, 400).tx, 1);
  assert.equal(poseAt(track, 2100).tx, 2);assert.equal(poseAt(track, 2300), null);
});
