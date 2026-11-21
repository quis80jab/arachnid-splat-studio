import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createRequire} from 'node:module';
import {APP, openRecording} from './weave.mjs';
import {CdrWriter} from './ros2-cdr-fixture.mjs';
import {openSparseMcap} from './mcap-sparse.mjs';
import {analyzeRos2Recording, createRos2Cache, writeOdometryPoseMcap, ROS2_POSE_TOPIC, frameNameConvention} from './ros2-recording.mjs';
import {quatToMat, matVec, OPTICAL_IN_FLU} from './ros2-odometry.js';

const {McapWriter} = createRequire(path.join(APP, 'package.json'))('@mcap/core');
const T0 = 1_795_114_708_000_000_000n;
const SCHEMAS = {
  'nav_msgs/msg/Odometry': '', 'tf2_msgs/msg/TFMessage': '', 'sensor_msgs/msg/Imu': '', 'sensor_msgs/msg/NavSatFix': '',
};
/** A small ros2 bag MCAP: FLU odometry flying a circle, matching /tf, optical-frame IMU, GPS fixes. */
async function writeFixture(file, {fix = true, chunkSize = 2048} = {}) {
  const fd = fs.openSync(file, 'w'); let pos = 0n;
  const w = new McapWriter({writable: {position: () => pos, write: async d => { fs.writeSync(fd, d, 0, d.length, Number(pos)); pos += BigInt(d.length); }}, useChunks: true, useChunkIndex: true, useMessageIndex: true, useStatistics: true, useSummaryOffsets: true, chunkSize});
  await w.start({profile: 'ros2', library: 'test'});
  const ch = {};
  for (const [name, topic] of [['nav_msgs/msg/Odometry', '/slam/runA/odometry'], ['tf2_msgs/msg/TFMessage', '/tf'], ['sensor_msgs/msg/Imu', '/camera/imu'], ['sensor_msgs/msg/NavSatFix', '/gps']]) {
    const sid = await w.registerSchema({name, encoding: 'ros2msg', data: Buffer.from(SCHEMAS[name])});
    ch[topic] = await w.registerChannel({topic, schemaId: sid, messageEncoding: 'cdr', metadata: new Map()});
  }
  const N = 200; let seq = 0;
  for (let i = 0; i < N; i++) {
    const tNs = T0 + BigInt(i) * 50_000_000n, sec = Number(tNs / 1_000_000_000n), ns = Number(tNs % 1_000_000_000n), a = i / N * 2 * Math.PI;
    const p = [3 * Math.sin(a), 3 - 3 * Math.cos(a), .2 * Math.sin(2 * a)], yaw = a, q = [0, 0, Math.sin(yaw / 2), Math.cos(yaw / 2)];
    const o = new CdrWriter().header(sec, ns, 'slam_odom').str('slam_runA').vec(...p).quat(...q); for (let k = 0; k < 36; k++) o.f64(0); o.vec(0, 0, 0).vec(0, 0, 0); for (let k = 0; k < 36; k++) o.f64(0);
    await w.addMessage({channelId: ch['/slam/runA/odometry'], sequence: seq++, logTime: tNs, publishTime: tNs, data: o.out()});
    await w.addMessage({channelId: ch['/tf'], sequence: seq++, logTime: tNs, publishTime: tNs, data: new CdrWriter().u32(1).header(sec, ns, 'slam_odom').str('runA_camera').vec(...p).quat(...q).out()});
    // IMU in an optical frame: specific force = Rᵀ·(0,0,g) in FLU, then into optical axes
    const R = quatToMat(q), fBody = [0, 1, 2].map(k => R[2][k] * 9.81), fOpt = [0, 1, 2].map(k => OPTICAL_IN_FLU[0][k] * fBody[0] + OPTICAL_IN_FLU[1][k] * fBody[1] + OPTICAL_IN_FLU[2][k] * fBody[2]);
    const imu = new CdrWriter().header(sec, ns, 'cam_imu_optical_frame').quat(0, 0, 0, 0); for (let k = 0; k < 9; k++) imu.f64(0); imu.vec(0, 0, 0); for (let k = 0; k < 9; k++) imu.f64(0); imu.vec(...fOpt); for (let k = 0; k < 9; k++) imu.f64(0);
    await w.addMessage({channelId: ch['/camera/imu'], sequence: seq++, logTime: tNs, publishTime: tNs, data: imu.out()});
    const g = new CdrWriter().header(sec, ns, 'gps').i8(fix ? 0 : -1).u16(1).f64(fix ? 25.79 + p[1] / 111320 : 0).f64(fix ? -80.13 + p[0] / (111320 * Math.cos(25.79 * Math.PI / 180)) : 0).f64(10 + p[2]); for (let k = 0; k < 9; k++) g.f64(0); g.u8(0);
    await w.addMessage({channelId: ch['/gps'], sequence: seq++, logTime: tNs, publishTime: tNs, data: g.out()});
  }
  await w.end(); fs.closeSync(fd);
}

test('sparse reader returns exactly the @mcap/core messages of a channel, with exact u64 clocks', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ros2rec-')), file = path.join(dir, 'a.mcap');
  try {
    await writeFixture(file);
    const m = await openSparseMcap(file), ref = await openRecording(file);
    try {
      const id = m.channelByTopic('/slam/runA/odometry').id, mine = [];
      for await (const msg of m.messages([id])) mine.push(msg);
      const theirs = []; for await (const msg of ref.reader.readMessages({topics: ['/slam/runA/odometry']})) theirs.push(msg);
      assert.equal(mine.length, 200); assert.equal(mine.length, theirs.length);
      for (let i = 0; i < mine.length; i++) { assert.equal(mine[i].logTime, theirs[i].logTime); assert.deepEqual(Buffer.from(mine[i].data), Buffer.from(theirs[i].data)); }
      assert.equal(mine[7].logTime, T0 + 350_000_000n);
    } finally { await m.close(); await ref.close(); }
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
});

test('analysis: FLU child axes decided by frame names and IMU gravity; GPS → ENU reference; metric; no colour extrinsic in /tf', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ros2rec-')), file = path.join(dir, 'a.mcap');
  try {
    await writeFixture(file);
    const s = await analyzeRos2Recording(file);
    const o = s.odometry[0];
    assert.equal(o.convention, 'flu'); assert.equal(o.gravity.winner, 'flu'); assert.equal(o.gravity.decisive, true);
    assert.equal(o.tfChild, 'runA_camera'); assert.equal(o.metric, true); assert.match(o.extrinsicNote, /no colour-camera offset applied/);
    assert.ok(Math.abs(o.stats.lengthM - 2 * Math.PI * 3) < .2); assert.ok(o.stats.endToStartM < .2);
    assert.equal(s.reference.kind, 'gps');
    const g = s.comparison.vsReference.perTrack['/slam/runA/odometry'];
    assert.ok(g.sim3RmseM < .05, `GPS Sim3 RMSE ${g.sim3RmseM}`); assert.ok(Math.abs(g.sim3Scale - 1) < .01);
    assert.equal(s.track.frames.length > 10, true); assert.ok(Number.isFinite(s.track.frames[0].lat));
    assert.deepEqual(frameNameConvention('d455_color_optical_frame').convention, 'optical');
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
});

test('no GPS fix: the summary says so and falls back to no reference (or dead reckoning when velocity exists)', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ros2rec-')), file = path.join(dir, 'a.mcap');
  try {
    await writeFixture(file, {fix: false});
    const s = await analyzeRos2Recording(file);
    assert.match(s.gpsNote, /0 fixes/); assert.equal(s.reference, null); assert.equal(s.track.frames.length, 0); assert.match(s.track.source, /no GPS comparison possible/);
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
});

test('odometry → Studio pose MCAP: ARKit axes, metres, exact clocks; cached summary', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ros2rec-')), file = path.join(dir, 'a.mcap');
  try {
    await writeFixture(file);
    const cache = createRos2Cache({workRoot: dir, fileSignature: f => String(fs.statSync(f).size)});
    const cap = {path: file, name: 'a.mcap'};
    const s1 = await cache.summary(cap), s2 = await cache.summary(cap);
    assert.deepEqual(s1, s2); assert.ok(fs.readdirSync(path.join(dir, 'ros2-cache')).some(f => f.endsWith('.poses.json')));
    const poses = await cache.poses(cap, '/slam/runA/odometry');
    const out = path.join(dir, 'pose.mcap'), w = await writeOdometryPoseMcap(out, {poses, convention: 'flu', provenance: {topic: '/slam/runA/odometry', frame: 'slam_odom'}});
    assert.equal(w.topic, ROS2_POSE_TOPIC); assert.equal(w.poses, 200);
    const rec = await openRecording(out);
    try {
      const msgs = []; for await (const m of rec.reader.readMessages({topics: [ROS2_POSE_TOPIC]})) msgs.push(m);
      assert.equal(msgs[10].logTime, T0 + 500_000_000n);
      const d = msgs.map(m => JSON.parse(Buffer.from(m.data).toString()));
      assert.equal(d[0].scale_source, 'metric'); assert.equal(d[10].timestamp_ns, String(T0 + 500_000_000n));
      // FLU displacement (i=0 → i=50: quarter circle, Δp = (3, 3, 0) in FLU) → ARKit world (x=-y, y=z, z=-x) = (-3, 0, -3)
      const dp = ['x', 'y', 'z'].map(k => d[50].translation[k] - d[0].translation[k]);
      [-3, 0, -3].forEach((v, i) => assert.ok(Math.abs(dp[i] - v) < 1e-6, `${dp} vs [-3,0,-3]`));
      // at i=50 the body has yawed 90° left: the ARKit camera's forward (-z) points along world FLU +y = ARKit -x
      const q = d[50].rotation, fwd = matVec(quatToMat([q.x, q.y, q.z, q.w]), [0, 0, -1]);
      [-1, 0, 0].forEach((v, i) => assert.ok(Math.abs(fwd[i] - v) < 1e-6, `${fwd}`));
    } finally { await rec.close(); }
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
});

const REAL = process.env.ROS2_MCAP || '/Users/ben/Downloads/slam_playback.layout/wag5a3_playback.mcap';
test('real recording: three cuVSLAM runs are FLU, metric; VIO closes the loop best; GPS never had a fix', {skip: !fs.existsSync(REAL) && 'recording not present'}, async () => {
  const s = await analyzeRos2Recording(REAL);
  assert.deepEqual(s.odometry.map(o => [o.run, o.convention, o.gravity.decisive]), [['cuvslam15_stereo', 'flu', true], ['cuvslam17_stereo', 'flu', true], ['cuvslam17_vio', 'flu', true]]);
  assert.match(s.gpsNote, /0 fixes/); assert.equal(s.reference.kind, 'dead-reckoned');
  const gap = Object.fromEntries(s.odometry.map(o => [o.run, o.stats.endToStartM]));
  assert.ok(gap.cuvslam17_vio < gap.cuvslam17_stereo && gap.cuvslam17_vio < gap.cuvslam15_stereo);
  assert.equal(s.tf.length, 3);
});

test('ros2 cache reuses an analysis keyed by the pre-v2 (dev-prefixed) signature from this boot', t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ros2-legacy-')); t.after(() => fs.rmSync(dir, {recursive: true, force: true}));
  const file = path.join(dir, 'rec.mcap'); fs.writeFileSync(file, 'x');
  const capture = {path: file}, v2 = () => 'v2:sig', legacy = () => '16777234:sig';
  const old = createRos2Cache({workRoot: dir, fileSignature: legacy}), key = old.keyOf(capture);
  fs.mkdirSync(old.dir, {recursive: true}); fs.writeFileSync(path.join(old.dir, key + '.json'), '{}'); fs.writeFileSync(path.join(old.dir, key + '.poses.json'), '{}');
  assert.equal(createRos2Cache({workRoot: dir, fileSignature: v2, legacyFileSignature: legacy}).keyOf(capture), key);
  assert.notEqual(createRos2Cache({workRoot: dir, fileSignature: v2}).keyOf(capture), key);
});
