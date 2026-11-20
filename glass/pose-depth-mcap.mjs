// Derived RGB-D + pose recording for a recording that has colour and metric poses but NO depth
// sensor (e.g. a ROS 2 bag with cuVSLAM odometry). The depth comes from tools/pose_depth_ground.py
// (Depth Anything relative depth grounded on sparse metric anchors); this module writes it, the
// colour frames and the colour-camera pose tracks into ONE verified MCAP in Studio's own encodings,
// so the SLAM viewer, Drift check and "Make metric dataset" read it like a native capture:
//
//   <colorTopic>                 arachnid.sensor.ColorImage  cdr (jpeg)       exact source clocks
//   <colorTopic>/camera_info     arachnid.sensor.CameraInfo  json (pinhole; distortion removed)
//   /arachnid/depth_grounded     arachnid.sensor.DepthImage  json Z16 mono16, depth_scale_m 0.001
//   /arachnid/depth_grounded/camera_info  (same calibration as colour; depth is on the colour grid)
//   <pose topics>                arachnid.geometry.PoseStamped json, camera->world, Studio ARKit axes
//                                (x right, y up, z back; Y-up world), metres — the RGB-D odometry /
//                                ROS 2 odometry pose contract, so the drift tools read convention 'arkit'.
//
// Clocks are u64 strings in, BigInt out: nothing passes through a double.
import fs from 'node:fs';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {APP, openRecording} from './weave.mjs';
import {encodeCdrColor} from './bag-to-mcap.mjs';
import {GROUNDED_DEPTH_TOPIC, GROUNDED_INFO_TOPIC} from './depth-ground.mjs';

const require = createRequire(path.join(APP, 'package.json'));
const {McapWriter} = require('@mcap/core');
const {verifyMcap} = await import(pathToFileURL(path.join(APP, 'lib/assembler.mjs')));

const SCHEMA = {color: 'arachnid.sensor.ColorImage', depth: 'arachnid.sensor.DepthImage', info: 'arachnid.sensor.CameraInfo', pose: 'arachnid.geometry.PoseStamped'};
const u64 = v => { const n = BigInt(v); if (n < 0n || n > 0xffffffffffffffffn) throw Error('clock must fit u64'); return n; };
const cmp = (a, b) => (a.t < b.t ? -1 : a.t > b.t ? 1 : a.order - b.order);

/** Pinhole CameraInfo payload (no distortion: the inputs are already undistorted). */
export function pinholeInfo({width, height, fx, fy, cx, cy}) {
  if (![width, height, fx, fy, cx, cy].every(Number.isFinite) || fx <= 0 || fy <= 0) throw Error('pinhole intrinsics are incomplete');
  return {width, height, fx, fy, cx, cy, K: [fx, 0, cx, 0, fy, cy, 0, 0, 1], distortion_model: 'none', D: [0, 0, 0, 0, 0]};
}

/**
 * Write and verify the derived recording.
 *   color: {topic, frameId, frames:[{logTimeNs, file (jpeg)}]}
 *   camera: {width, height, fx, fy, cx, cy}
 *   depth: {frames:[{logTimeNs, z16File, width, height, fit?}]}
 *   poses: [{topic, samples:[{logTimeNs, translation:[x,y,z], rotation:[x,y,z,w]}], metadata:{...}}]
 *   provenance: flat object stored as MCAP metadata
 */
export async function writePoseDepthMcap(outFile, {color, camera, depth, poses = [], provenance = {}, signal} = {}) {
  if (!color?.frames?.length) throw Error('No colour frames');
  if (!depth?.frames?.length) throw Error('No depth frames');
  if (fs.existsSync(outFile)) throw Error('Output already exists');
  const info = pinholeInfo(camera), colorTopic = color.topic || '/arachnid/color/image';
  const infoTopic = /\/image$/.test(colorTopic) ? colorTopic.replace(/\/image$/, '/camera_info') : colorTopic + '/camera_info';
  for (const f of depth.frames) if (f.width !== info.width || f.height !== info.height) throw Error('Depth is not on the colour grid');
  const temporary = outFile + '.part';
  let fd = fs.openSync(temporary, 'wx'), position = 0n;
  try {
    const writer = new McapWriter({writable: {position: () => position, write: async data => {
      signal?.throwIfAborted();
      let o = 0; while (o < data.length) { const n = fs.writeSync(fd, data, o, data.length - o, Number(position)); if (!n) throw Error('MCAP write made no progress'); o += n; position += BigInt(n); }
    }}, useStatistics: true, useChunks: true, useChunkIndex: true, useMessageIndex: true, useSummaryOffsets: true, chunkSize: 4 * 1024 * 1024});
    await writer.start({profile: 'arachnid', library: 'splat-studio/pose-depth-mcap'});
    const js = o => Buffer.from(JSON.stringify(o));
    const sColor = await writer.registerSchema({name: SCHEMA.color, encoding: 'jsonschema', data: js({type: 'object'})});
    const sInfo = await writer.registerSchema({name: SCHEMA.info, encoding: 'jsonschema', data: js({type: 'object', required: ['width', 'height', 'fx', 'fy', 'cx', 'cy']})});
    const sDepth = await writer.registerSchema({name: SCHEMA.depth, encoding: 'jsonschema', data: js({type: 'object', required: ['width', 'height', 'encoding', 'data', 'step', 'depth_scale_m']})});
    const sPose = await writer.registerSchema({name: SCHEMA.pose, encoding: 'jsonschema', data: js({type: 'object', properties: {translation: {type: 'object'}, rotation: {type: 'object'}, frame_id: {type: 'string'}, scale_source: {type: 'string'}}})});
    const cColor = await writer.registerChannel({topic: colorTopic, schemaId: sColor, messageEncoding: 'cdr', metadata: new Map([['encoding', 'jpeg'], ['distortion', 'removed (pinhole camera_info)']])});
    const cInfo = await writer.registerChannel({topic: infoTopic, schemaId: sInfo, messageEncoding: 'json', metadata: new Map([['distortion_model', 'none']])});
    const cDepth = await writer.registerChannel({topic: GROUNDED_DEPTH_TOPIC, schemaId: sDepth, messageEncoding: 'json', metadata: new Map([
      ['depth_scale_m', '0.001'], ['metric', 'true'], ['registered_to', colorTopic],
      ['grounding', 'Depth Anything relative depth, robust per-window scale on sparse metric anchors (pose_depth_ground.py)']])});
    const cDepthInfo = await writer.registerChannel({topic: GROUNDED_INFO_TOPIC, schemaId: sInfo, messageEncoding: 'json', metadata: new Map([['distortion_model', 'none']])});
    const cPoses = [];
    for (const p of poses) cPoses.push(await writer.registerChannel({topic: p.topic, schemaId: sPose, messageEncoding: 'json', metadata: new Map([
      ['scale_source', 'metric'], ['metric', 'true'], ['camera_convention', 'arkit (x right, y up, z back); camera->world'],
      ['camera', `colour camera (${colorTopic})`], ...Object.entries(p.metadata || {}).map(([k, v]) => [k, typeof v === 'string' ? v : JSON.stringify(v)])])}));

    // Merge every message in time order (stable by kind) so chunks stay time-local.
    const ev = []; let order = 0;
    const firstT = [color.frames[0].logTimeNs, depth.frames[0].logTimeNs].map(u64).reduce((a, b) => (a < b ? a : b));
    ev.push({t: firstT, order: order++, kind: 'info'});
    for (const f of color.frames) ev.push({t: u64(f.logTimeNs), order: order++, kind: 'color', f});
    for (const f of depth.frames) ev.push({t: u64(f.logTimeNs), order: order++, kind: 'depth', f});
    poses.forEach((p, i) => { for (const s of p.samples) ev.push({t: u64(s.logTimeNs), order: order++, kind: 'pose', i, s}); });
    ev.sort(cmp);
    const seq = new Map();
    const next = ch => { const n = seq.get(ch) || 0; seq.set(ch, n + 1); return n; };
    for (const e of ev) {
      signal?.throwIfAborted();
      if (e.kind === 'info') {
        for (const ch of [cInfo, cDepthInfo]) await writer.addMessage({channelId: ch, sequence: next(ch), logTime: e.t, publishTime: e.t, data: js(info)});
      } else if (e.kind === 'color') {
        const data = fs.readFileSync(e.f.file);
        if (data[0] !== 0xff || data[1] !== 0xd8) throw Error(`${e.f.file} is not a JPEG`);
        await writer.addMessage({channelId: cColor, sequence: next(cColor), logTime: e.t, publishTime: e.t,
          data: encodeCdrColor({timestampNs: e.t, frameId: color.frameId || 'color_optical_frame', width: info.width, height: info.height, encoding: 'jpeg', data})});
      } else if (e.kind === 'depth') {
        const z16 = fs.readFileSync(e.f.z16File);
        if (z16.length !== e.f.width * e.f.height * 2) throw Error(`Z16 byte count differs from ${e.f.width}x${e.f.height}`);
        await writer.addMessage({channelId: cDepth, sequence: next(cDepth), logTime: e.t, publishTime: e.t, data: js({
          width: e.f.width, height: e.f.height, encoding: 'mono16', is_bigendian: 0, isBigEndian: false, step: e.f.width * 2,
          depth_scale_m: 0.001, depthScaleM: 0.001, metric: true, units: 'meters', timestamp_ns: String(e.t), data: z16.toString('base64'),
          source: {topic: colorTopic, name: e.f.name || null, fit: e.f.fit || null}})});
      } else {
        const [x, y, z] = e.s.translation, [qx, qy, qz, qw] = e.s.rotation, ch = cPoses[e.i];
        await writer.addMessage({channelId: ch, sequence: next(ch), logTime: e.t, publishTime: e.t, data: js({
          frame_id: 'color_camera', pose_source: poses[e.i].metadata?.pose_source || 'derived', scale_source: 'metric', metric: true, timestamp_ns: String(e.t),
          translation: {x, y, z}, rotation: {x: qx, y: qy, z: qz, w: qw}})});
      }
    }
    await writer.addMetadata({name: 'arachnid.pose_depth.provenance', metadata: new Map(Object.entries(provenance).map(([k, v]) => [k, typeof v === 'string' ? v : JSON.stringify(v)]))});
    await writer.end(); fs.closeSync(fd); fd = undefined;
    const expect = [{topic: colorTopic, count: color.frames.length}, {topic: GROUNDED_DEPTH_TOPIC, count: depth.frames.length}, ...poses.map(p => ({topic: p.topic, count: p.samples.length}))];
    const verified = await verifyMcap(temporary, {expect});
    if (!verified.ok) throw Error('Derived MCAP verification failed: ' + verified.issues.join('; '));
    const opened = await openRecording(temporary); await opened.close();
    fs.renameSync(temporary, outFile);
    return {out: outFile, colorTopic, infoTopic, depthTopic: GROUNDED_DEPTH_TOPIC, poseTopics: poses.map(p => p.topic), counts: Object.fromEntries(expect.map(e => [e.topic, e.count]))};
  } finally { if (fd !== undefined) fs.closeSync(fd); fs.rmSync(temporary, {force: true}); }
}
