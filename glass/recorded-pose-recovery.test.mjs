import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {APP, openRecording} from './weave.mjs';
import {FRONTEND} from './reconstruction.mjs';
import {colmapImageFromCenterQuat, writeColmapModel, pairFramesToPoses, readPoseTrack,
  DEFAULT_PAIR_TOLERANCE_NS} from './recorded-pose-recovery.mjs';

const fcb = await import(pathToFileURL(path.join(FRONTEND, 'main/poses/colmap-bin.mjs')));
const acb = await import(pathToFileURL(path.join(APP, 'lib/colmap-bin.mjs')));
const {readImagesBin, readCamerasBin} = fcb;
const {cameraCenter, cameraQuaternion} = acb;
const {McapWriter} = createRequire(path.join(APP, 'package.json'))('@mcap/core');
const tmp = t => { const d = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'recorded-pose-'))); t.after(() => fs.rmSync(d, {recursive: true, force: true})); return d; };
const close = (a, b, eps = 1e-9) => Math.abs(a - b) <= eps;
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);

// A few camera->world quaternions [x,y,z,w] and centres.
const POSES = [
  {C: [0, 0, 0], q: [0, 0, 0, 1]},
  {C: [1, 2, 3], q: [0, 0, 0, 1]},
  {C: [-5, 4, 2], q: [0, 0, Math.SQRT1_2, Math.SQRT1_2]},          // 90° about z
  {C: [3, -1, 7], q: [0.1830127, 0.1830127, 0.6830127, 0.6830127]} // arbitrary
];

test('colmapImageFromCenterQuat round-trips through cameraCenter / cameraQuaternion', () => {
  for (const {C, q} of POSES) {
    const {qvec, tvec} = colmapImageFromCenterQuat(C, q);
    const centre = cameraCenter({qvec, tvec});
    for (let i = 0; i < 3; i++) assert.ok(close(centre[i], C[i], 1e-6), `centre[${i}] ${centre[i]} != ${C[i]}`);
    const back = cameraQuaternion({qvec});           // camera->world [x,y,z,w]
    const nb = Math.hypot(...back), nq = Math.hypot(...q);
    assert.ok(close(Math.abs(dot(back.map(v => v / nb), q.map(v => v / nq))), 1, 1e-6), 'orientation round-trips (up to sign)');
  }
});

test('writeColmapModel writes a fixed-pose model the COLMAP readers accept', t => {
  const dir = tmp(t), model = path.join(dir, 'sparse/0');
  const images = POSES.map((p, i) => ({imageId: i + 1, cameraId: 1, name: String(i + 1).padStart(4, '0') + '.jpg', ...colmapImageFromCenterQuat(p.C, p.q)}));
  writeColmapModel(model, {camera: {cameraId: 1, width: 640, height: 480, params: [500, 500, 320, 240]}, images});
  const readImages = readImagesBin(path.join(model, 'images.bin')).images;
  const readCameras = readCamerasBin(path.join(model, 'cameras.bin')).cameras;
  assert.equal(readImages.length, POSES.length);
  assert.equal(readCameras.length, 1);
  assert.deepEqual(readCameras[0].params, [500, 500, 320, 240]);
  assert.equal(readCameras[0].width, 640);
  for (let i = 0; i < POSES.length; i++) {
    assert.equal(readImages[i].name, images[i].name);
    for (let k = 0; k < 4; k++) assert.ok(close(readImages[i].qvec[k], images[i].qvec[k]));
    const centre = cameraCenter(readImages[i]);
    for (let k = 0; k < 3; k++) assert.ok(close(centre[k], POSES[i].C[k], 1e-6));
  }
});

test('pairFramesToPoses matches by nearest timestamp and refuses when coverage is missing', () => {
  const frames = [{name: '0001.jpg', logTime: '1000'}, {name: '0002.jpg', logTime: '2000'}, {name: '0003.jpg', logTime: '3000'}];
  const poses = [{tNs: 1005n, C: [0, 0, 0], q: [0, 0, 0, 1]}, {tNs: 1990n, C: [1, 0, 0], q: [0, 0, 0, 1]}, {tNs: 3020n, C: [2, 0, 0], q: [0, 0, 0, 1]}];
  const paired = pairFramesToPoses(frames, poses, {toleranceNs: 100n});
  assert.equal(paired.length, 3);
  assert.equal(paired[0].pose.tNs, 1005n);
  assert.equal(paired[1].pose.tNs, 1990n);
  assert.equal(paired[2].pose.tNs, 3020n);
  // A frame with no pose within tolerance refuses with the exact reason.
  assert.throws(() => pairFramesToPoses([{name: '0004.jpg', logTime: '9000'}], poses, {toleranceNs: 100n}),
    e => e.status === 422 && /does not cover these frames/.test(e.message));
});

// Build a small pose MCAP and read it back.
async function writePoseMcap(file, {schema, encoding, messages}) {
  const fd = fs.openSync(file, 'wx'); let position = 0n;
  const w = new McapWriter({writable: {position: () => position, write: async d => { let o = 0; while (o < d.length) { const n = fs.writeSync(fd, d, o, d.length - o, Number(position)); o += n; position += BigInt(n); } }}, useStatistics: true, useChunks: true, useChunkIndex: true, useMessageIndex: true, useSummaryOffsets: true});
  await w.start({profile: '', library: 'test'});
  const sid = await w.registerSchema({name: schema, encoding: encoding === 'ros1' ? 'ros1msg' : 'jsonschema', data: Buffer.from('{}')});
  const cid = await w.registerChannel({topic: '/pose', schemaId: sid, messageEncoding: encoding, metadata: new Map()});
  for (const m of messages) await w.addMessage({channelId: cid, sequence: 0, logTime: m.t, publishTime: m.t, data: m.data});
  await w.end(); fs.closeSync(fd);
}
function rosPoseStamped({C, q}) {
  const b = Buffer.alloc(12 + 4 + 56); let o = 12; b.writeUInt32LE(0, o); o += 4; // empty frame_id
  for (const v of [...C, ...q]) { b.writeDoubleLE(v, o); o += 8; } return b;
}

test('readPoseTrack decodes arachnid JSON PoseStamped and carries provenance', async t => {
  const dir = tmp(t), file = path.join(dir, 'poses.mcap');
  await writePoseMcap(file, {schema: 'arachnid.geometry.PoseStamped', encoding: 'json',
    messages: POSES.concat(POSES).map((p, i) => ({t: BigInt(1000 + i * 1000), data: Buffer.from(JSON.stringify({translation: {x: p.C[0], y: p.C[1], z: p.C[2]}, rotation: {x: p.q[0], y: p.q[1], z: p.q[2], w: p.q[3]}, pose_source: 'slam', scale_source: 'none'}))}))});
  const track = await readPoseTrack({file, kind: 'mcap', topic: '/pose'});
  assert.equal(track.poses.length, 8);
  assert.equal(track.pose_source, 'slam');
  assert.equal(track.scale_source, 'none');
  assert.deepEqual(track.poses[0].C, POSES[0].C);
});

test('readPoseTrack decodes ros1 geometry_msgs/PoseStamped', async t => {
  const dir = tmp(t), file = path.join(dir, 'ros-poses.mcap');
  await writePoseMcap(file, {schema: 'geometry_msgs/PoseStamped', encoding: 'ros1',
    messages: POSES.concat(POSES).map((p, i) => ({t: BigInt(1000 + i * 1000), data: rosPoseStamped(p)}))});
  const track = await readPoseTrack({file, kind: 'mcap', topic: '/pose'});
  assert.equal(track.poses.length, 8);
  assert.equal(track.pose_source, 'odometry');
  for (let k = 0; k < 3; k++) assert.ok(close(track.poses[0].C[k], POSES[0].C[k]));
});

test('readPoseTrack needs the rosbag converter for bag sources and refuses non-pose topics', async t => {
  await assert.rejects(() => readPoseTrack({file: '/x', kind: 'bag', topic: '/pose', mcapFor: null}), e => e.status === 422 && /no rosbag converter/.test(e.message));
  await assert.rejects(() => readPoseTrack({file: '/x', kind: 'bag', topic: '/pose', mcapFor: async () => ({capture: {path: '/x.mcap'}, manifest: {topics: [], skipped: [{topic: '/pose', reason: 'single static transform (sensor extrinsic), not a pose track'}]}})}),
    e => e.status === 422 && /static transform/.test(e.message));
  const dir = tmp(t), file = path.join(dir, 'notpose.mcap');
  await writePoseMcap(file, {schema: 'sensor_msgs/Image', encoding: 'ros1', messages: [{t: 1n, data: Buffer.alloc(4)}]});
  await assert.rejects(() => readPoseTrack({file, kind: 'mcap', topic: '/pose'}), e => e.status === 422 && /not a pose topic/.test(e.message));
  await assert.rejects(() => readPoseTrack({file, kind: 'mcap', topic: '/missing'}), e => e.status === 422 && /absent/.test(e.message));
});

test('DEFAULT_PAIR_TOLERANCE_NS is 50 ms', () => assert.equal(DEFAULT_PAIR_TOLERANCE_NS, 50_000_000n));
