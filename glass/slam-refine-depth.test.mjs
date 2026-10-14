// Drift tools on RAW recorded sensor depth (no Depth Enhance): slam-refine.mjs readDepthStream decodes
// recorded rig / iPad depth the way the SLAM viewer does (JSON or CDR arachnid.sensor.DepthImage,
// Z16/mono16 + depth_scale_m, float32 metres), and the Studio gate (slam-drift-view metricDepthInfo)
// only lets metric depth through.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createRequire} from 'node:module';
import {APP} from './weave.mjs';
import {readDepthStream, depthToZ16} from './slam-refine.mjs';
import {metricDepthInfo} from './slam-drift-view.js';

const {McapWriter} = createRequire(path.join(APP, 'package.json'))('@mcap/core');
const W = 8, H = 6, CAMERA = {width: W, height: H, fx: 7, fy: 7, cx: 4, cy: 3};

async function writeMcap(file, channels) {
  let fd = fs.openSync(file, 'w'), position = 0n;
  const writer = new McapWriter({writable: {position: () => position, write: async d => { fs.writeSync(fd, d, 0, d.length, Number(position)); position += BigInt(d.length); }},
    useStatistics: true, useChunks: true, useChunkIndex: true, useMessageIndex: true, useSummaryOffsets: true});
  await writer.start({profile: 'arachnid', library: 'test'});
  for (const c of channels) {
    const schemaId = await writer.registerSchema({name: c.schema, encoding: 'jsonschema', data: Buffer.from('{}')});
    const channelId = await writer.registerChannel({topic: c.topic, schemaId, messageEncoding: c.encoding, metadata: new Map()});
    let seq = 0;
    for (const [t, data] of c.messages) await writer.addMessage({channelId, sequence: seq++, logTime: t, publishTime: t, data});
  }
  await writer.end(); fs.closeSync(fd);
}
const cdrDepth = (t, mm, scale = .001) => {
  const frame = Buffer.from('d455_depth'), px = Buffer.alloc(W * H * 2);
  for (let i = 0; i < W * H; i++) px.writeUInt16LE(mm, i * 2);
  const b = Buffer.alloc(8 + 2 + frame.length + 4 + 4 + 8 + 4 + px.length); let o = 0;
  b.writeBigUInt64LE(t, o); o += 8; b.writeUInt16LE(frame.length, o); o += 2; frame.copy(b, o); o += frame.length;
  b.writeUInt32LE(W, o); o += 4; b.writeUInt32LE(H, o); o += 4; b.writeDoubleLE(scale, o); o += 8; b.writeUInt32LE(px.length, o); o += 4; px.copy(b, o);
  return b;
};
const info = t => [t, Buffer.from(JSON.stringify(CAMERA))];
const times = n => Array.from({length: n}, (_, k) => 1_000_000_000_000n + BigInt(k) * 33_000_000n);

test('readDepthStream: CDR-recorded iPad / rig depth (arachnid.sensor.DepthImage) decodes like the viewer', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'slam-depth-')), file = path.join(dir, 'ipad.mcap');
  try {
    await writeMcap(file, [
      {topic: '/d455/depth', schema: 'arachnid.sensor.DepthImage', encoding: 'cdr', messages: times(4).map(t => [t, cdrDepth(t, 1500)])},
      {topic: '/d455/depth/camera_info', schema: 'arachnid.sensor.CameraInfo', encoding: 'json', messages: [info(times(1)[0])]}]);
    const d = await readDepthStream(file, '/d455/depth');
    assert.equal(d.frames.length, 4); assert.equal(d.frameStride, 1);
    assert.deepEqual([d.frames[0].width, d.frames[0].height, d.frames[0].depthScaleM], [W, H, .001]);
    assert.equal(d.frames[2].z16.readUInt16LE(10), 1500);
    assert.deepEqual([d.intrinsics.fx, d.intrinsics.cx], [7, 4]);
    // More frames than the cap: read at an even stride instead of failing.
    const capped = await readDepthStream(file, '/d455/depth', {maxFrames: 2});
    assert.equal(capped.frames.length, 2); assert.equal(capped.frameStride, 2);
    assert.equal(capped.frames[1].timeNs, String(times(4)[2]));
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
});

test('readDepthStream: JSON mono16 + depth_scale_m (Orin rig) and float32 metres', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'slam-depth-')), file = path.join(dir, 'rig.mcap');
  try {
    const u16 = Buffer.alloc(W * H * 2); for (let i = 0; i < W * H; i++) u16.writeUInt16LE(400, i * 2);
    const f32 = Buffer.alloc(W * H * 4); for (let i = 0; i < W * H; i++) f32.writeFloatLE(i === 0 ? NaN : 2.25, i * 4);
    await writeMcap(file, [
      {topic: '/d455/depth', schema: 'arachnid.sensor.DepthImage', encoding: 'json', messages: times(2).map(t => [t, Buffer.from(JSON.stringify({width: W, height: H, encoding: 'mono16', depth_scale_m: .005, step: W * 2, data: u16.toString('base64')}))])},
      {topic: '/d455/depth/camera_info', schema: 'arachnid.sensor.CameraInfo', encoding: 'json', messages: [info(times(1)[0])]},
      {topic: '/lidar/depth', schema: 'arachnid.sensor.DepthImage', encoding: 'json', messages: times(2).map(t => [t, Buffer.from(JSON.stringify({width: W, height: H, encoding: '32FC1', data: f32.toString('base64')}))])},
      {topic: '/lidar/depth/camera_info', schema: 'arachnid.sensor.CameraInfo', encoding: 'json', messages: [info(times(1)[0])]}]);
    const rig = await readDepthStream(file, '/d455/depth');
    assert.equal(rig.frames[0].depthScaleM, .005); assert.equal(rig.frames[1].z16.readUInt16LE(2), 400);
    const lidar = await readDepthStream(file, '/lidar/depth');
    assert.equal(lidar.frames[0].depthScaleM, .001);
    assert.equal(lidar.frames[0].z16.readUInt16LE(0), 0, 'NaN → invalid');
    assert.equal(lidar.frames[0].z16.readUInt16LE(2), 2250);
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
});

test('depthToZ16 refuses non-metric encodings', () => {
  assert.throws(() => depthToZ16({width: 2, height: 1, encoding: 'rgb8', data: Buffer.alloc(6)}), /metric depth/);
  assert.throws(() => depthToZ16({width: 2, height: 1, encoding: '32FC1', data: Buffer.alloc(4)}), /Incomplete/);
});

test('metricDepthInfo: the Studio drift gate for raw sensor depth', () => {
  assert.deepEqual(metricDepthInfo({encoding: 'mono16', depth_scale_m: .001}), {metric: true, encoding: 'mono16', scaleM: .001});
  assert.equal(metricDepthInfo({encoding: '16UC1', depth_scale_m: .001}).metric, true);
  assert.equal(metricDepthInfo({encoding: 'Z16', depthScaleM: .0001}).scaleM, .0001);
  assert.equal(metricDepthInfo({encoding: '16UC1'}).metric, false);
  assert.equal(metricDepthInfo({encoding: '32FC1'}).metric, true);
  assert.match(metricDepthInfo({encoding: 'mono16'}).reason, /no known unit/);
  assert.match(metricDepthInfo({encoding: 'mono16', depth_scale_m: -1}).reason, /invalid/);
  assert.match(metricDepthInfo({encoding: 'rgb8'}).reason, /not a metric/);
  assert.equal(metricDepthInfo(null).metric, false);
});
