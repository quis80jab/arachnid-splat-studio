// Metric RGB-D odometry as a SLAM pose source: colour + METRIC depth (the recorded D455/LiDAR depth
// topic, or Depth Enhance's /arachnid/depth_grounded) + camera_info → tools/rgbd_odometry.py
// (Open3D colored RGB-D odometry, hybrid photometric+depth, frame-to-keyframe) → a verified
// /arachnid/pose_rgbd MCAP registered as a catalog capture. The poses come out in metres, so the
// SLAM viewer consumes them like a device VIO track (no COLMAP, no after-the-fact pose-scale.js).
//
// Convention: the Python tool reports camera→world poses in the OpenCV optical frame (x right,
// y down, z forward; first frame = identity). The SLAM viewer's metric ('vio') feeds are in the
// ARKit / Three.js camera convention (x right, y up, z back) and it applies no flip to them, so the
// track is written in that convention: T' = F·T·F with F = diag(1,-1,-1) (world and camera both
// flipped; world axes = the first frame's camera axes, +y ≈ its up). The world ORIGIN is moved to
// the centroid of the camera centres: pose-sanitize.js treats an exact (0,0,0) translation inside a
// moving track as a null sample, so an identity first pose would be dropped. Origin choice is a
// gauge freedom of odometry — no measurement changes.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {APP, openRecording} from './weave.mjs';
import {runDepthCommand} from './depth-pipeline.mjs';
import {defaultBagMcapCache, rgbdPair, convertedTopic} from './bag-to-mcap.mjs';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(path.join(APP, 'package.json'));
const {McapWriter} = require('@mcap/core');
const {verifyMcap} = await import(pathToFileURL(path.join(APP, 'lib/assembler.mjs')));

export const RGBD_POSE_TOPIC = '/arachnid/pose_rgbd';
export const RGBD_POSE_LABEL = 'RGB-D odometry (metric)';
const POSE_SCHEMA = 'arachnid.geometry.PoseStamped';
export const RGBD_PYTHON = path.join(os.homedir(), '.venvs', 'slam-refine', 'bin', 'python');

const u64 = value => {
  const n = BigInt(value);
  if (n < 0n || n > 0xffffffffffffffffn) throw Error('MCAP clock must fit an unsigned u64');
  return n;
};

function quatToMatrix([x, y, z, w]) {
  const n = Math.hypot(x, y, z, w);
  if (!(n > 0)) throw Error('Pose quaternion has zero length');
  x /= n; y /= n; z /= n; w /= n;
  return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]];
}
function matrixToQuat(R) {
  const t = R[0][0] + R[1][1] + R[2][2];
  let x, y, z, w;
  if (t > 0) { const s = Math.sqrt(t + 1) * 2; w = s / 4; x = (R[2][1] - R[1][2]) / s; y = (R[0][2] - R[2][0]) / s; z = (R[1][0] - R[0][1]) / s; }
  else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) { const s = Math.sqrt(1 + R[0][0] - R[1][1] - R[2][2]) * 2; w = (R[2][1] - R[1][2]) / s; x = s / 4; y = (R[0][1] + R[1][0]) / s; z = (R[0][2] + R[2][0]) / s; }
  else if (R[1][1] > R[2][2]) { const s = Math.sqrt(1 + R[1][1] - R[0][0] - R[2][2]) * 2; w = (R[0][2] - R[2][0]) / s; x = (R[0][1] + R[1][0]) / s; y = s / 4; z = (R[1][2] + R[2][1]) / s; }
  else { const s = Math.sqrt(1 + R[2][2] - R[0][0] - R[1][1]) * 2; w = (R[1][0] - R[0][1]) / s; x = (R[0][2] + R[2][0]) / s; y = (R[1][2] + R[2][1]) / s; z = s / 4; }
  const n = Math.hypot(x, y, z, w), sign = w < 0 ? -1 : 1;
  return [x / n * sign, y / n * sign, z / n * sign, w / n * sign];
}

/** Optical camera→world pose (translation [x,y,z], rotation [x,y,z,w]) → ARKit/Three convention
 * (world and camera both rotated 180° about X). Pure; exported for tests. */
export function opticalToArkitPose({translation, rotation}) {
  if (!Array.isArray(translation) || translation.length !== 3 || !translation.every(Number.isFinite)) throw Error('Pose translation must be three finite numbers');
  if (!Array.isArray(rotation) || rotation.length !== 4 || !rotation.every(Number.isFinite)) throw Error('Pose rotation must be a finite quaternion');
  const R = quatToMatrix(rotation), F = [1, -1, -1];
  const flipped = R.map((row, i) => row.map((v, j) => F[i] * v * F[j]));
  return {translation: [translation[0], -translation[1], -translation[2]], rotation: matrixToQuat(flipped)};
}

/** Validate an odometry run spec (pure). Returns the normalised request. */
export function normalizeRgbdRequest(spec = {}) {
  if (!spec || typeof spec !== 'object') throw Error('Expected an RGB-D odometry request');
  const colorTopic = spec.colorTopic ?? spec.topic;
  if (typeof colorTopic !== 'string' || !colorTopic.startsWith('/')) throw Error('Choose a colour topic');
  const depthTopic = spec.depthTopic;
  if (typeof depthTopic !== 'string' || !depthTopic.startsWith('/')) throw Error('Choose a metric depth topic (recorded sensor depth or Depth Enhance)');
  const id = spec.id, depthId = spec.depthId || spec.id;
  if (typeof id !== 'string' || !id) throw Error('Choose a recording');
  const stride = Math.max(1, Math.min(30, Math.round(Number(spec.stride) || 1)));
  const maxFrames = Math.max(2, Math.min(5000, Math.round(Number(spec.maxFrames) || 600)));
  const maxDeltaMs = Number.isFinite(Number(spec.maxDeltaMs)) ? Math.max(1, Math.min(200, Number(spec.maxDeltaMs))) : 30;
  const maxWidth = Math.max(160, Math.min(1920, Math.round(Number(spec.maxWidth) || 640)));
  const opt = v => (v == null || v === '' || !Number.isFinite(Number(v)) ? null : Number(v));
  const startSec = opt(spec.startSec), endSec = opt(spec.endSec);
  if (startSec != null && endSec != null && endSec <= startSec) throw Error('The odometry window must end after it starts');
  return {id, depthId, colorTopic, depthTopic, colorInfoTopic: spec.colorInfoTopic || null, depthInfoTopic: spec.depthInfoTopic || null,
    stride, maxFrames, maxDeltaMs, maxWidth, startSec, endSec};
}

/** Write + verify the metric pose MCAP from rgbd_odometry.py report poses. */
export async function writeRgbdPoseMcap(outFile, {poses, provenance = {}, signal, fileSignature} = {}) {
  if (!Array.isArray(poses) || poses.length < 2) throw Error('RGB-D odometry produced fewer than two poses');
  const kept = poses.filter(p => p.ok !== false);
  if (kept.length < 2) throw Error('RGB-D odometry lost track on every frame');
  const ordered = [...kept].sort((a, b) => (u64(a.logTimeNs) < u64(b.logTimeNs) ? -1 : u64(a.logTimeNs) > u64(b.logTimeNs) ? 1 : 0));
  const temporary = outFile + '.part';
  let fd = fs.openSync(temporary, 'wx'), position = 0n;
  try {
    const writer = new McapWriter({writable: {position: () => position, write: async data => {
      signal?.throwIfAborted();
      let offset = 0;
      while (offset < data.length) { const n = fs.writeSync(fd, data, offset, data.length - offset, Number(position)); if (!n) throw Error('MCAP write made no progress'); offset += n; position += BigInt(n); }
    }}, useStatistics: true, useChunks: true, useChunkIndex: true, useMessageIndex: true, useSummaryOffsets: true});
    await writer.start({profile: 'arachnid', library: 'splat-studio/rgbd-odometry'});
    const schemaId = await writer.registerSchema({name: POSE_SCHEMA, encoding: 'jsonschema', data: Buffer.from(JSON.stringify({type: 'object', properties: {translation: {type: 'object'}, rotation: {type: 'object'}, frame_id: {type: 'string'}, scale_source: {type: 'string'}}}))});
    const channelId = await writer.registerChannel({topic: RGBD_POSE_TOPIC, schemaId, messageEncoding: 'json', metadata: new Map([
      ['pose_source', 'rgbd-odometry'], ['scale_source', 'metric-depth'], ['metric', 'true'],
      ['camera_convention', 'arkit (x right, y up, z back); camera->world'],
      ['world_frame', 'axes = first camera (arkit convention); origin = centroid of camera centres'],
      ['color_topic', String(provenance.colorTopic ?? '')], ['depth_topic', String(provenance.depthTopic ?? '')]])});
    const arkit = ordered.map(opticalToArkitPose);
    const centroid = [0, 1, 2].map(k => arkit.reduce((s, p) => s + p.translation[k], 0) / arkit.length);
    let sequence = 0;
    for (const [i, p] of ordered.entries()) {
      signal?.throwIfAborted();
      const {translation: t, rotation: [qx, qy, qz, qw]} = arkit[i], [x, y, z] = t.map((v, k) => v - centroid[k]);
      await writer.addMessage({channelId, sequence: sequence++, logTime: u64(p.logTimeNs), publishTime: u64(p.logTimeNs), data: Buffer.from(JSON.stringify({
        frame_id: 'rgbd_odometry', pose_source: 'rgbd-odometry', scale_source: 'metric-depth', metric: true, timestamp_ns: String(p.logTimeNs),
        translation: {x, y, z}, rotation: {x: qx, y: qy, z: qz, w: qw}, keyframe: !!p.keyframe}))});
    }
    await writer.addMetadata({name: 'arachnid.pose_rgbd.provenance', metadata: new Map([
      ['method', 'Open3D colored RGB-D odometry (hybrid photometric+depth vs colour-term candidates, frame-to-keyframe)'],
      ['scale', 'metres, from the metric depth topic (no COLMAP, no fitted scale)'],
      ...Object.entries(provenance).filter(([, v]) => v != null).map(([k, v]) => [k, typeof v === 'string' ? v : JSON.stringify(v)])])});
    await writer.end();
    fs.closeSync(fd); fd = undefined;
    signal?.throwIfAborted();
    const verified = await verifyMcap(temporary, {expect: [{topic: RGBD_POSE_TOPIC, count: ordered.length}]});
    if (!verified.ok) throw Error('RGB-D pose MCAP indexed verification failed: ' + verified.issues.join('; '));
    const opened = await openRecording(temporary);
    try {
      const ch = [...opened.reader.channelsById.values()].find(c => c.topic === RGBD_POSE_TOPIC);
      if (!ch || opened.reader.schemasById.get(ch.schemaId)?.name !== POSE_SCHEMA) throw Error('Reopened RGB-D pose MCAP is missing the pose channel');
    } finally { await opened.close(); }
    fs.renameSync(temporary, outFile);
    return {out: outFile, poses: ordered.length, topic: RGBD_POSE_TOPIC, verified: {ok: true, frameCount: ordered.length, chunkCount: verified.chunkCount, indexedReopen: true},
      ...(fileSignature ? {signature: fileSignature(outFile)} : {})};
  } finally {
    if (fd !== undefined) fs.closeSync(fd);
    fs.rmSync(temporary, {force: true});
  }
}

/** Rosbag inputs → the converted MCAP (bag-to-mcap.mjs, one conversion per bag signature) and the
 * topics the tool must read there. A colour/depth pair from a bag must be registered: identical
 * recorded calibration, or the converter's depth-registered-onto-colour topic (D455). Otherwise the
 * specific reason is thrown — the tool never invents an extrinsic. Pure apart from `mcapFor`. */
export async function resolveRgbdInputs({colorCapture, depthCapture, request, mcapFor, signal, onProgress = () => {}}) {
  const r = {...request}, notes = [];
  for (const c of [colorCapture, depthCapture]) if (!c || !['mcap', 'bag'].includes(c.kind)) throw Error(`RGB-D odometry reads recordings (MCAP or rosbag); ${c?.name || 'this source'} is a ${c?.kind || 'non-recording'} source`);
  if (colorCapture.kind !== 'bag' && depthCapture.kind !== 'bag') return {colorCapture, depthCapture, request: r, notes};
  if (!mcapFor) throw Error('This server has no rosbag converter; RGB-D odometry cannot read the rosbag');
  const progress = p => onProgress({stage: p.stage});
  const color = colorCapture.kind === 'bag' ? await mcapFor(colorCapture, {signal, onProgress: progress}) : {capture: colorCapture, manifest: null};
  const depth = depthCapture.kind === 'bag' ? (depthCapture.path === colorCapture.path ? color : await mcapFor(depthCapture, {signal, onProgress: progress})) : {capture: depthCapture, manifest: null};
  if (color.manifest) convertedTopic(color.manifest, r.colorTopic, {role: 'color'});
  if (depth.manifest) {
    convertedTopic(depth.manifest, r.depthTopic, {role: 'depth'});
    if (depth.manifest === color.manifest) {
      const pair = rgbdPair(depth.manifest, r.colorTopic, r.depthTopic);
      if (pair.aligned) { notes.push(`depth registered onto colour: ${pair.basis}`); r.depthTopic = pair.depthTopic; r.depthInfoTopic = pair.depthTopic + '/camera_info'; }
      else notes.push(`depth registered to colour: ${pair.basis}`);
    } else notes.push('colour and depth come from different recordings; rgbd_odometry.py checks their registration');
  }
  return {colorCapture: {...colorCapture, ...color.capture, id: colorCapture.id, name: colorCapture.name}, depthCapture: {...depthCapture, ...depth.capture, id: depthCapture.id, name: depthCapture.name}, request: r, notes};
}

/** Run the odometry producer. colorCapture/depthCapture: catalog items ({path, kind}); rosbags are
 * converted through `mcapFor` (default: the server's bag→MCAP cache). */
export async function runRgbdOdometry({colorCapture, depthCapture, request, outDir, signal, onProgress = () => {},
  pythonPath = process.env.SPLAT_STUDIO_SLAM_REFINE_PYTHON || RGBD_PYTHON, command = runDepthCommand, mcapFor = defaultBagMcapCache()?.mcapFor} = {}) {
  const normalized = normalizeRgbdRequest(request);
  if (!fs.existsSync(pythonPath)) throw Error(`RGB-D odometry runtime missing: ${pythonPath} (create ~/.venvs/slam-refine from tools/slam_refine_requirements.txt)`);
  if (fs.existsSync(outDir)) throw Error('RGB-D odometry output already exists');
  const inputs = await resolveRgbdInputs({colorCapture, depthCapture, request: normalized, mcapFor, signal, onProgress});
  ({colorCapture, depthCapture} = inputs);
  const r = inputs.request;
  fs.mkdirSync(outDir, {recursive: true});
  const runDir = path.join(outDir, 'odometry');
  onProgress({stage: 'RGB-D odometry · pairing colour and metric depth'});
  const args = [path.join(ROOT, 'tools', 'rgbd_odometry.py'), '--color-mcap', colorCapture.path, '--color-topic', r.colorTopic,
    '--depth-mcap', depthCapture.path, '--depth-topic', r.depthTopic, '--out', runDir, '--stride', String(r.stride), '--max-frames', String(r.maxFrames),
    '--max-delta-ms', String(r.maxDeltaMs), '--max-width', String(r.maxWidth),
    ...(r.colorInfoTopic ? ['--color-info-topic', r.colorInfoTopic] : []), ...(r.depthInfoTopic ? ['--depth-info-topic', r.depthInfoTopic] : []),
    ...(r.startSec != null ? ['--start-sec', String(r.startSec)] : []), ...(r.endSec != null ? ['--end-sec', String(r.endSec)] : [])];
  // ~0.3 s per 640-wide frame on an M-series CPU; give a generous proportional budget.
  // runDepthCommand is shared with the depth tools: name this job in its cancel/timeout/exit errors.
  try { await command(pythonPath, args, {cwd: ROOT, signal, onProgress, timeoutMs: Math.max(10 * 60 * 1000, r.maxFrames * 3000)}); }
  catch (error) { throw Object.assign(Error(String(error?.message || error).replace(/^Depth (study|tool)/, 'RGB-D odometry')), {cause: error}); }
  signal?.throwIfAborted();
  const report = JSON.parse(fs.readFileSync(path.join(runDir, 'report.json'), 'utf8'));
  onProgress({stage: 'Writing and verifying metric pose MCAP'});
  const written = await writeRgbdPoseMcap(path.join(outDir, 'pose_rgbd.mcap'), {poses: report.poses, signal,
    provenance: {colorTopic: r.colorTopic, depthTopic: r.depthTopic, colorCaptureId: colorCapture.id ?? null, depthCaptureId: depthCapture.id ?? null,
      stride: r.stride, maxWidth: r.maxWidth, trajectoryLengthM: report.stats?.trajectoryLengthM ?? null, lost: report.stats?.lost ?? null}});
  return {out: written.out, topic: written.topic, poses: written.poses, verified: written.verified, stats: report.stats, request: r, notes: inputs.notes};
}
