import test from 'node:test';
import assert from 'node:assert/strict';
import {convertFluPose, gravityConventionTest, alignTracks, compareTracks, trackStats, quatToMat, matVec, matToQuat, OPTICAL_IN_FLU, recordingHasDepth, noDepthReason} from './ros2-odometry.js';

const near = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} vs ${b}`);
const nearV = (a, b, eps = 1e-9) => a.forEach((v, i) => near(v, b[i], eps));
const camAxis = (pose, v) => matVec(quatToMat(pose.rotation), v);   // camera axis in world coords

test('FLU odometry → Studio ARKit axes: identity stays identity; forward motion becomes -z; camera forward is ARKit -z', () => {
  const id = convertFluPose({translation: [0, 0, 0], rotation: [0, 0, 0, 1]}, 'arkit');
  nearV(id.rotation, [0, 0, 0, 1]);
  // moved 2 m forward (FLU +x), 1 m left (+y), 0.5 m up (+z) → ARKit world: x=-y, y=z, z=-x
  nearV(convertFluPose({translation: [2, 1, .5], rotation: [0, 0, 0, 1]}, 'arkit').translation, [-1, .5, -2]);
  // camera yawed +90° (FLU, about +z): it now looks along world +y (left). In ARKit world, left is -x;
  // the ARKit camera looks along its -z, so camera -z must map to world -x.
  const yaw = convertFluPose({translation: [0, 0, 0], rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2]}, 'arkit');
  nearV(camAxis(yaw, [0, 0, -1]), [-1, 0, 0]);
  nearV(camAxis(yaw, [0, 1, 0]), [0, 1, 0], 1e-12);   // ARKit up stays world up
});

test('FLU → optical: optical +z (forward) is the body +x; +y (down) is body -z', () => {
  const p = convertFluPose({translation: [1, 2, 3], rotation: [0, 0, 0, 1]}, 'optical');
  nearV(p.translation, [1, 2, 3]);
  nearV(camAxis(p, [0, 0, 1]), [1, 0, 0]); nearV(camAxis(p, [0, 1, 0]), [0, 0, -1]); nearV(camAxis(p, [1, 0, 0]), [0, -1, 0]);
});

test('a colour-camera extrinsic (from /tf) is composed before the convention change', () => {
  const ext = {translation: [0, -0.059, 0], rotation: [0, 0, 0, 1]};
  const p = convertFluPose({translation: [1, 0, 0], rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2]}, 'flu', {extrinsic: ext});
  nearV(p.translation, [1 + .059, 0, 0]);   // the -y (right) offset rotated by +90° yaw → +x
});

test('gravity decides the child-frame axes: FLU poses + optical IMU give a constant world vector only as FLU', () => {
  const samples = [];
  for (let k = 0; k < 60; k++) {
    const yaw = k * .1, pitch = .3 * Math.sin(k * .2);
    // body→world rotation: yaw about z then pitch about y
    const cy = Math.cos(yaw / 2), sy = Math.sin(yaw / 2), cp = Math.cos(pitch / 2), sp = Math.sin(pitch / 2);
    const q = [-sy * sp, cy * sp, sy * cp, cy * cp];   // q_yaw ⊗ q_pitch
    const R = quatToMat(q), up = [0, 0, 9.81];
    const fBody = [0, 1, 2].map(i => R[0][i] * up[0] + R[1][i] * up[1] + R[2][i] * up[2]);   // Rᵀ·up
    const fOpt = [0, 1, 2].map(i => OPTICAL_IN_FLU[0][i] * fBody[0] + OPTICAL_IN_FLU[1][i] * fBody[1] + OPTICAL_IN_FLU[2][i] * fBody[2]);
    samples.push({q, accel: fOpt});
  }
  const g = gravityConventionTest(samples, {imuFrame: 'optical'});
  assert.equal(g.winner, 'flu'); assert.equal(g.decisive, true); assert.ok(g.flu.spread < 1e-9); assert.ok(g.optical.spread > 1);
  near(g.worldTiltDeg, 0, 1e-6);
});

test('Horn alignment recovers a known Sim3 and reports zero RMSE; SE3 keeps scale 1', () => {
  const src = [[0, 0, 0], [1, 0, 0], [1, 2, 0], [0, 2, 1], [3, 1, 2]];
  const q = matToQuat(quatToMat([0.1, -0.2, 0.3, 0.9])), R = quatToMat(q), s = 1.7, t = [5, -2, 1];
  const dst = src.map(p => matVec(R, p).map((v, i) => s * v + t[i]));
  const a = alignTracks(src, dst); near(a.scale, s, 1e-9); near(a.rmse, 0, 1e-9); nearV(a.translation, t, 1e-9);
  const e = alignTracks(src, dst, {withScale: false}); assert.equal(e.scale, 1); assert.ok(e.rmse > 0.1);
});

test('track comparison: lengths, end→start gap, pairwise SE3/Sim3, relative error vs a reference', () => {
  const loop = n => Array.from({length: n}, (_, i) => ({t: i * .1, p: [Math.cos(i / (n - 1) * 2 * Math.PI) * 3, Math.sin(i / (n - 1) * 2 * Math.PI) * 3, 0]}));
  const a = loop(200), b = a.map(p => ({t: p.t, p: [p.p[0] * 1.1 + .5, p.p[1] * 1.1, p.p[2]]}));
  const st = trackStats(a); near(st.endToStartM, 0, 1e-9); near(st.lengthM, 2 * Math.PI * 3, .01);
  const c = compareTracks({a, b}, {reference: {label: 'ref', poses: b}, stride: 1});
  near(c.pairs[0].sim3RmseM, 0, 1e-9); near(c.pairs[0].sim3Scale, 1.1, 1e-9); assert.ok(c.pairs[0].se3RmseM > .05);
  near(c.vsReference.perTrack.a.sim3RmseM, 0, 1e-9); near(c.vsReference.perTrack.a.relative[0].meanM, 0, 1e-9);
});

test('no-depth refusal names the recording and what the poses can still do', () => {
  assert.equal(recordingHasDepth([{topic: '/playback/color/compressed', schema: 'sensor_msgs/msg/CompressedImage'}, {topic: '/slam/x/odometry', schema: 'nav_msgs/msg/Odometry'}]), false);
  assert.equal(recordingHasDepth([{topic: '/camera/depth/image_rect_raw', schema: 'sensor_msgs/msg/Image'}]), true);
  assert.equal(recordingHasDepth([{topic: '/d', schema: 'arachnid.sensor.DepthImage'}]), true);
  const m = noDepthReason('wag5a3_playback.mcap');
  assert.match(m, /wag5a3_playback\.mcap has no depth topic/); assert.match(m, /COLMAP-free splat dataset if depth is supplied/); assert.match(m, /COLMAP run with known poses/);
});
