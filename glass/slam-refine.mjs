// SLAM drift tools for the Studio SLAM node / Advanced SLAM viewer (server side).
//
//   drift     measure the current pose track against metric depth (tools/slam_drift_metric.py)
//   refine    frame-to-map ICP refinement            → /arachnid/pose_icp        (tools/slam_refine.py refine)
//   optimize  pose-graph loop closure (offline BA)   → /arachnid/pose_optimized  (tools/slam_refine.py optimize)
//
// Inputs are a metric depth stream (the Depth Enhance / grounded /arachnid/depth_grounded MCAP: JSON
// Z16 + CameraInfo) and a pose track (COLMAP /arachnid/pose_refined — unscaled, so a metric scale is
// supplied by the viewer or estimated from depth overlap — or a metric track such as a previous
// refinement). Depth frames are paired with poses exactly as the viewer pairs them (pose-sanitize
// poseAt, 200 ms window, ≤500 ms interpolation), written as raw Z16 + a manifest, and handed to
// CPU Open3D. Refined / optimised tracks are written as verified PoseStamped MCAPs in the same
// convention as COLMAP's track (camera→world, OpenCV optical axes) but in METRES, so the viewer
// consumes them through its COLMAP path with the depth-overlap rescale switched off.
//
// Note the topic names: /arachnid/pose_refined is already COLMAP's recovered (unscaled) track, so the
// ICP output is /arachnid/pose_icp to keep the two distinguishable.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {APP, openRecording} from './weave.mjs';
import {runDepthCommand} from './depth-pipeline.mjs';
import {sanitizePoseTrack, poseAt} from './pose-sanitize.js';
import {decodeArachnidPayload} from './reader/scan-viewer.js';
import {normalizeDepth} from './slam-preview-data.js';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(path.join(APP, 'package.json'));
const {McapWriter} = require('@mcap/core');
const {verifyMcap} = await import(pathToFileURL(path.join(APP, 'lib/assembler.mjs')));

export const ICP_POSE_TOPIC = '/arachnid/pose_icp';
export const OPTIMIZED_POSE_TOPIC = '/arachnid/pose_optimized';
export const SLAM_REFINE_MODES = Object.freeze(['drift', 'refine', 'optimize']);
const POSE_SCHEMA = 'arachnid.geometry.PoseStamped';
const POSE_WINDOW_MS = 200;   // = createAdvancedSlamSource's poseWindowMs
const MAX_FRAMES = 2000;
const MAX_PIXELS = 32e6;

/** Python with open3d + numpy. SPLAT_STUDIO_SLAM_PYTHON wins; then the dedicated venv; then the
 * existing TSDF venv (open3d 0.19, numpy 2.4) that this Mac already has. */
export function slamRefinePython(env = process.env, exists = fs.existsSync) {
  const candidates = [env.SPLAT_STUDIO_SLAM_PYTHON,
    path.join(os.homedir(), '.venvs', 'slam-refine', 'bin', 'python'),
    path.join(os.homedir(), '.venvs', 'tsdf311', 'bin', 'python')].filter(Boolean);
  return candidates.find(p => exists(p)) || candidates[0];
}

/** Validated job options. Unknown keys are dropped; numbers are clamped to sane ranges. */
export function normalizeRefineOptions(raw = {}) {
  const o = raw && typeof raw === 'object' ? raw : {};
  const num = (v, lo, hi, d) => { const n = Number(v); return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : d; };
  const params = {
    voxel: num(o.voxel, .01, .2, .03), pixel_stride: Math.round(num(o.pixelStride, 1, 16, 4)),
    max_depth: num(o.maxDepth, .5, 30, 6), map_frames: Math.round(num(o.mapFrames, 1, 50, 8)),
    min_fitness: num(o.minFitness, .05, .95, .35), max_rmse: num(o.maxRmse, .005, .5, .06),
    max_step_t: num(o.maxStepM, .01, 5, .3), max_step_r: num(o.maxStepDeg, .5, 90, 10),
  };
  if (o.prune != null) params.prune = num(o.prune, 0, 1, .25);
  if (o.registerOn === 'enhanced' || o.registerOn === 'sensor') params.register_on = o.registerOn;
  // Evaluate revisits on a given pair set (e.g. the COLMAP → ICP job's) so successive jobs compare like with like.
  if (Array.isArray(o.revisitPairs)) params.revisit_pairs = o.revisitPairs.filter(p => Array.isArray(p) && p.length === 2 && p.every(Number.isSafeInteger) && p[0] >= 0 && p[1] > p[0]).slice(0, 500);
  return params;
}

const u64 = v => { const n = BigInt(v); if (n < 0n || n > 0xffffffffffffffffn) throw Error('MCAP clock must fit an unsigned u64'); return n; };
const toBuffer = d => typeof d === 'string' ? Buffer.from(d, 'base64') : Buffer.isBuffer(d) ? d : ArrayBuffer.isView(d) ? Buffer.from(d.buffer, d.byteOffset, d.byteLength) : Buffer.from(d || []);

async function readTopic(file, topic, each) {
  const opened = await openRecording(file);
  try {
    const ch = [...opened.reader.channelsById.values()].find(c => c.topic === topic);
    if (!ch) throw Error(`${path.basename(file)} has no ${topic} topic`);
    if (ch.messageEncoding !== 'json') throw Error(`${topic} is ${ch.messageEncoding}; SLAM refinement reads JSON-encoded Studio streams (grounded depth / recovered poses)`);
    for await (const m of opened.reader.readMessages({topics: [topic]})) await each(JSON.parse(Buffer.from(m.data).toString('utf8')), m);
    return ch;
  } finally { await opened.close(); }
}

/** Any arachnid / Studio stream message (JSON, or CDR by schema — the recorded rig / iPad depth), decoded
 * exactly as the viewer decodes it (reader/scan-viewer.js decodeArachnidPayload). */
async function readDecodedTopic(file, topic, each, {stride = 1} = {}) {
  const opened = await openRecording(file);
  try {
    const ch = [...opened.reader.channelsById.values()].find(c => c.topic === topic);
    if (!ch) throw Error(`${path.basename(file)} has no ${topic} topic`);
    if (ch.messageEncoding === 'ros1') throw Error(`${topic} is ROS1-encoded inside this MCAP (a staged / woven rosbag); feed the original .bag instead — the Studio converts it`);
    const schema = opened.reader.schemasById.get(ch.schemaId)?.name || '';
    let k = 0;
    for await (const m of opened.reader.readMessages({topics: [topic]})) { if (k++ % stride) continue; await each(decodeArachnidPayload(schema, ch.messageEncoding, m.data), m); }
    return {channel: ch, count: Number(opened.reader.statistics?.channelMessageCounts.get(ch.id) || 0n)};
  } finally { await opened.close(); }
}
async function topicCount(file, topic) {
  const opened = await openRecording(file);
  try { const ch = [...opened.reader.channelsById.values()].find(c => c.topic === topic); return ch ? Number(opened.reader.statistics?.channelMessageCounts.get(ch.id) || 0n) : 0; }
  finally { await opened.close(); }
}

/** One decoded depth message → tightly packed LE Z16 + its metre scale. 16-bit depth goes through the
 * SLAM viewer's own normalizeDepth (stride / endianness / depth_scale_m); float32 metres (32FC1) are
 * quantised to millimetres (0 = invalid, beyond 65.535 m dropped). */
export function depthToZ16(d) {
  const enc = d?.encoding || 'mono16';
  if (['32FC1', 'float32', 'f32'].includes(enc)) {
    const {width: w, height: h} = d;
    if (!Number.isSafeInteger(w) || !Number.isSafeInteger(h) || w < 1 || h < 1 || w * h > MAX_PIXELS) throw Error('Invalid depth dimensions');
    const raw = toBuffer(d.data), step = d.step || w * 4, be = Boolean(d.is_bigendian || d.isBigEndian);
    if (raw.length < (h - 1) * step + w * 4) throw Error('Incomplete depth rows');
    const z16 = Buffer.alloc(w * h * 2);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const v = be ? raw.readFloatBE(y * step + x * 4) : raw.readFloatLE(y * step + x * 4), mm = Math.round(v * 1000);
      z16.writeUInt16LE(Number.isFinite(v) && v > 0 && mm <= 65535 ? mm : 0, (y * w + x) * 2);
    }
    return {width: w, height: h, depthScaleM: .001, z16};
  }
  if (!['mono16', '16UC1', 'z16', 'Z16'].includes(enc)) throw Error(`SLAM refinement needs metric depth (Z16 / mono16 with depth_scale_m, or float32 metres); ${enc} is not one`);
  if (!(d.width * d.height <= MAX_PIXELS)) throw Error('Invalid depth dimensions');
  const n = normalizeDepth({...d, data: toBuffer(d.data)});
  return {width: n.width, height: n.height, depthScaleM: n.depthScaleM, z16: Buffer.from(n.data.buffer, n.data.byteOffset, n.data.byteLength)};
}

/** Metric depth stream — Depth Enhance's /arachnid/depth_grounded (JSON Z16) or a recorded sensor
 * depth topic (rig / iPad: JSON or CDR, Z16 / mono16 + depth_scale_m, or float32 metres):
 * [{index, timeNs, width, height, depthScaleM, z16 (LE Buffer)}] + CameraInfo. Recordings with more
 * than maxFrames depth frames are read at an even stride (frameStride in the result). */
export async function readDepthStream(file, topic, {infoTopic = topic + '/camera_info', maxFrames = MAX_FRAMES, signal} = {}) {
  let camera = null;
  try { await readDecodedTopic(file, infoTopic, d => { camera ??= d; }); } catch (e) { if (!/has no/.test(e.message)) throw e; }
  const total = await topicCount(file, topic), stride = Math.max(1, Math.ceil(total / maxFrames));
  const frames = [];
  await readDecodedTopic(file, topic, (d, m) => {
    signal?.throwIfAborted();
    if (frames.length >= maxFrames) return;
    const z = depthToZ16(d);
    frames.push({index: frames.length, timeNs: m.logTime.toString(), ...z, ...(d.source?.fit ? {fit: pickFit(d.source.fit)} : {})});
  }, {stride});
  if (!frames.length) throw Error(`${topic} has no depth frames`);
  if (!camera) throw Error('The depth stream carries no CameraInfo; refinement never invents calibration');
  let {fx, fy, cx, cy} = camera;
  if ((fx == null || fy == null) && Array.isArray(camera.K) && camera.K.length === 9) { fx ??= camera.K[0]; fy ??= camera.K[4]; cx ??= camera.K[2]; cy ??= camera.K[5]; }
  if (![fx, fy, cx, cy].every(Number.isFinite) || fx <= 0 || fy <= 0) throw Error('Depth CameraInfo has no usable pinhole intrinsics');
  const cw = camera.width || frames[0].width, ch = camera.height || frames[0].height, sx = frames[0].width / cw, sy = frames[0].height / ch;
  return {intrinsics: {fx: fx * sx, fy: fy * sy, cx: cx * sx, cy: cy * sy, width: frames[0].width, height: frames[0].height}, frames, frameStride: stride};
}

const pickFit = f => ({a: f.a ?? null, b: f.b ?? null, weightedTrainingRmseM: f.weightedTrainingRmseM ?? null, weightedCorrelation: f.weightedCorrelation ?? null,
  holeFillFraction: f.enhance?.holeFillFraction ?? null, aggression: f.enhance?.aggression ?? null});

/** Attach the raw sensor depth frame recorded at the same clock (±maxDeltaMs) to each frame. Only
 * when resolution matches (the D455 stream is registered to colour, so calibration is shared). */
export function attachSensorDepth(frames, sensorFrames, {maxDeltaMs = 20} = {}) {
  const times = sensorFrames.map(s => Number(BigInt(s.timeNs)) / 1e6);
  let attached = 0;
  const out = frames.map(f => {
    const t = Number(BigInt(f.timeNs)) / 1e6;
    let best = -1, gap = Infinity;
    for (let k = 0; k < times.length; k++) { const g = Math.abs(times[k] - t); if (g < gap) { gap = g; best = k; } }
    const s = best >= 0 ? sensorFrames[best] : null;
    if (!s || gap > maxDeltaMs || s.width !== f.width || s.height !== f.height) return f;
    attached++;
    return {...f, sensor: s};
  });
  return {frames: out, attached};
}

/** JSON PoseStamped track (COLMAP / refined), sanitized like the viewer's readExternalPoseTrack. */
// convention 'arkit': camera→world with ARKit camera axes (x right, y up, z backward), as the iPad
// ARKit track and RGB-D odometry write it. Converted on read to the optical axes the refine tools use
// (x right, y down, z forward): R_cv = R_ar · Rx(180°), i.e. q_cv = q_ar ⊗ (1, 0, 0, 0). Positions are unchanged.
export function arkitToOptical({x, y, z, w}) { return {x: w, y: z, z: -y, w: -x}; }
export async function readPoseStream(file, topic, {convention = 'optical'} = {}) {
  const raw = [];
  await readTopic(file, topic, (d, m) => {
    const t = d.translation ?? d.position ?? d.pose?.position; let q = d.rotation ?? d.orientation ?? d.pose?.orientation;
    if (q && convention === 'arkit') q = arkitToOptical(q);
    raw.push(t && q ? {tx: t.x, ty: t.y, tz: t.z, qx: q.x, qy: q.y, qz: q.z, qw: q.w, timeMs: Number(m.logTime) / 1e6} : null);
  });
  const health = sanitizePoseTrack(raw);
  if (!health.valid) throw Error(`${topic}: ${health.reason}`);
  return health.track;
}

/** Orientation-only stream (e.g. the Orin's /arkit/pose, which is really the D455 HID Madgwick
 * orientation with zero translation): [{timeMs, q}] with unit quaternions. A rotation prior only. */
export async function readOrientationStream(file, topic) {
  const out = [];
  await readTopic(file, topic, (d, m) => {
    const q = d.rotation ?? d.orientation ?? d.pose?.orientation;
    if (!q || ![q.x, q.y, q.z, q.w].every(Number.isFinite)) return;
    const n = Math.hypot(q.x, q.y, q.z, q.w);
    if (Math.abs(n - 1) > .02) return;
    out.push({timeMs: Number(m.logTime) / 1e6, q: [q.x, q.y, q.z, q.w]});
  });
  return out.sort((a, b) => a.timeMs - b.timeMs);
}

/** Pair depth frames with the pose track the way the SLAM viewer does (+ the nearest IMU orientation
 * within imuWindowMs, when an orientation stream is given). */
export function pairFrames(depthFrames, track, {windowMs = POSE_WINDOW_MS, imu = null, imuWindowMs = 60} = {}) {
  return depthFrames.map(f => {
    const t = Number(BigInt(f.timeNs)) / 1e6, p = poseAt(track, t, {windowMs});
    let imuQ = null;
    if (imu?.length) { let lo = 0, hi = imu.length - 1; while (lo < hi) { const mid = (lo + hi) >> 1; if (imu[mid].timeMs < t) lo = mid + 1; else hi = mid; }
      const best = [lo - 1, lo].filter(k => k >= 0).reduce((a, k) => Math.abs(imu[k].timeMs - t) < Math.abs(imu[a].timeMs - t) ? k : a, lo);
      if (Math.abs(imu[best].timeMs - t) <= imuWindowMs) imuQ = imu[best].q; }
    return {...f, pose: p ? {t: [p.tx, p.ty, p.tz], q: [p.qx, p.qy, p.qz, p.qw]} : null, poseSource: p ? (p.interpolated ? 'interpolated' : 'sample') : null, ...(imuQ ? {imuQ} : {})};
  });
}

/** Write the frames manifest + raw Z16 files the Python tools read. */
export function writeManifest(dir, {intrinsics, frames, scale = null, metric = false, track = '', sensorTopic = null}) {
  fs.mkdirSync(path.join(dir, 'depth'), {recursive: true});
  const out = frames.map(f => {
    const name = `depth/${String(f.index).padStart(5, '0')}.z16`;
    fs.writeFileSync(path.join(dir, name), f.z16);
    let sensor = {};
    if (f.sensor) { const sname = `depth/${String(f.index).padStart(5, '0')}.sensor.z16`; fs.writeFileSync(path.join(dir, sname), f.sensor.z16); sensor = {sensorDepthFile: sname, sensorDepthScaleM: f.sensor.depthScaleM}; }
    return {index: f.index, timeNs: f.timeNs, depthFile: name, width: f.width, height: f.height, depthScaleM: f.depthScaleM, pose: f.pose, poseSource: f.poseSource,
      ...(f.imuQ ? {imuQ: f.imuQ} : {}), ...(f.fit ? {fit: f.fit} : {}), ...sensor};
  });
  const file = path.join(dir, 'frames.json');
  fs.writeFileSync(file, JSON.stringify({intrinsics, frames: out, scale, metric, track, sensorTopic}));
  return file;
}

/** Verified PoseStamped MCAP (camera→world, optical axes, metres) for the refined/optimised track. */
export async function writePoseMcap(outFile, {topic, frames, poseSource, metadata = {}, signal}) {
  const posed = frames.filter(f => f.pose).sort((a, b) => (BigInt(a.timeNs) < BigInt(b.timeNs) ? -1 : 1));
  if (posed.length < 2) throw Error('Fewer than two refined poses to write');
  const temporary = outFile + '.part';
  let fd = fs.openSync(temporary, 'w'), position = 0n;
  try {
    const writer = new McapWriter({writable: {position: () => position, write: async data => {
      let off = 0; while (off < data.length) { const n = fs.writeSync(fd, data, off, data.length - off, Number(position)); if (!n) throw Error('MCAP write made no progress'); off += n; position += BigInt(n); }
    }}, useStatistics: true, useChunks: true, useChunkIndex: true, useMessageIndex: true, useSummaryOffsets: true});
    await writer.start({profile: 'arachnid', library: 'splat-studio/slam-refine'});
    const schemaId = await writer.registerSchema({name: POSE_SCHEMA, encoding: 'jsonschema', data: Buffer.from(JSON.stringify({type: 'object', properties: {translation: {type: 'object'}, rotation: {type: 'object'}, frame_id: {type: 'string'}, scale_source: {type: 'string'}}}))});
    const channelId = await writer.registerChannel({topic, schemaId, messageEncoding: 'json', metadata: new Map([['pose_source', poseSource], ['scale_source', 'metric'], ['convention', 'camera_to_world_opencv_optical'], ...Object.entries(metadata).map(([k, v]) => [k, String(v)])])});
    let seq = 0;
    for (const f of posed) {
      signal?.throwIfAborted();
      // pose-sanitize treats an exact (0,0,0) inside a moving track as a null ARKit sample and drops
      // it; a real anchor pose can sit exactly at the origin, so nudge it by 1 nm to keep the frame.
      let [x, y, z] = f.pose.t; const [qx, qy, qz, qw] = f.pose.q;
      if (x === 0 && y === 0 && z === 0) x = 1e-9;
      await writer.addMessage({channelId, sequence: seq++, logTime: u64(f.timeNs), publishTime: u64(f.timeNs), data: Buffer.from(JSON.stringify({
        frame_id: 'colmap_model', pose_source: poseSource, scale_source: 'metric', timestamp_ns: String(f.timeNs), status: f.status || null,
        translation: {x, y, z}, rotation: {x: qx, y: qy, z: qz, w: qw}}))});
    }
    await writer.end();
    fs.closeSync(fd); fd = undefined;
    const verified = await verifyMcap(temporary, {expect: [{topic, count: posed.length}]});
    if (!verified.ok) throw Error('Refined pose MCAP verification failed: ' + verified.issues.join('; '));
    fs.renameSync(temporary, outFile);
    return {out: outFile, topic, poses: posed.length};
  } finally { if (fd !== undefined) fs.closeSync(fd); fs.rmSync(temporary, {force: true}); }
}

/** One drift / refine / optimise run. depth {path, topic}; pose {path, topic, metric, scale}.
 * Returns {mode, report|result, out?, topic?, poses?}. */
export async function runSlamRefine({mode, depth, pose, imu = null, sensorDepth = null, outDir, options = {}, signal, onProgress = () => {},
  python = slamRefinePython(), command = runDepthCommand, timeoutMs = 30 * 60 * 1000} = {}) {
  if (!SLAM_REFINE_MODES.includes(mode)) throw Error('Unknown SLAM refinement mode');
  if (!depth?.path || !depth.topic) throw Error('Wire a metric depth feed (recorded sensor depth or Depth Enhance) into SLAM first');
  if (!pose?.path || !pose.topic) throw Error('SLAM refinement needs a pose track (COLMAP or a previous refinement)');
  const scale = pose.metric ? null : (Number.isFinite(Number(pose.scale)) && Number(pose.scale) > 0 ? Number(pose.scale) : null);
  fs.mkdirSync(outDir, {recursive: true});
  onProgress({stage: 'Reading metric depth and pose track'});
  const [d, track] = await Promise.all([readDepthStream(depth.path, depth.topic, {signal}), readPoseStream(pose.path, pose.topic, {convention: pose.convention === 'arkit' ? 'arkit' : 'optical'})]);
  signal?.throwIfAborted();
  let imuTrack = null, imuNote = null;
  if (imu?.path && imu.topic) { try { imuTrack = await readOrientationStream(imu.path, imu.topic); } catch (e) { imuNote = e.message; } }
  let frames = pairFrames(d.frames, track, {imu: imuTrack}), sensorInfo = null;
  // The raw sensor depth at the same clocks: the drift check splits the pose term from the depth term
  // with it, and refine/optimise REGISTER on it (enhanced depth bends the poses — see slam_refine.py).
  if (sensorDepth?.path && sensorDepth.topic && sensorDepth.topic !== depth.topic) {
    try {
      onProgress({stage: 'Reading raw sensor depth for the depth-consistency term'});
      const s = await readDepthStream(sensorDepth.path, sensorDepth.topic, {signal});
      const r = attachSensorDepth(frames, s.frames);
      frames = r.frames; sensorInfo = {topic: sensorDepth.topic, attached: r.attached};
    } catch (e) { sensorInfo = {topic: sensorDepth.topic, attached: 0, note: e.message}; }
  }
  const posed = frames.filter(f => f.pose).length;
  if (posed < 2) throw Error(`Only ${posed} depth frame(s) have a pose within ${POSE_WINDOW_MS} ms; recover poses over the Depth Enhance window`);
  const manifest = writeManifest(outDir, {intrinsics: d.intrinsics, frames, scale, metric: !!pose.metric, track: pose.label || pose.topic, sensorTopic: sensorInfo?.attached ? sensorInfo.topic : null});
  const params = normalizeRefineOptions(options);
  const out = path.join(outDir, mode === 'drift' ? 'drift.json' : 'result.json');
  const script = mode === 'drift' ? ['slam_drift_metric.py', '--manifest', manifest, '--out', out, '--label', pose.label || '']
    : ['slam_refine.py', mode, '--manifest', manifest, '--out', out];
  onProgress({stage: {drift: 'Drift check', refine: 'Frame-to-map ICP refinement', optimize: 'Pose-graph loop closure'}[mode] + ` · ${posed}/${frames.length} posed frames`, completed: 0, total: frames.length});
  try {
    await command(python, [path.join(ROOT, 'tools', script[0]), ...script.slice(1), '--params', JSON.stringify(params)], {cwd: path.join(ROOT, 'tools'), signal, onProgress, timeoutMs});
  } catch (e) {
    if (signal?.aborted) throw Error('SLAM refinement cancelled');
    const reported = /"error":\s*"([^"]+)"/.exec(e.message)?.[1];
    throw Error(reported || e.message.replace(/^Depth tool/, 'SLAM tool'));
  }
  signal?.throwIfAborted();
  const result = JSON.parse(fs.readFileSync(out, 'utf8'));
  fs.rmSync(path.join(outDir, 'depth'), {recursive: true, force: true});
  const imuInfo = imu?.topic ? {topic: imu.topic, frames: frames.filter(f => f.imuQ).length, ...(imuNote ? {note: imuNote} : {})} : null;
  if (mode === 'drift') return {mode, report: compactReport(result), framesPosed: posed, frames: frames.length, imu: imuInfo, sensorDepth: sensorInfo};
  onProgress({stage: 'Writing and verifying the refined pose MCAP'});
  const topic = mode === 'refine' ? ICP_POSE_TOPIC : OPTIMIZED_POSE_TOPIC;
  const written = await writePoseMcap(path.join(outDir, mode === 'refine' ? 'pose_icp.mcap' : 'pose_optimized.mcap'), {
    topic, frames: result.frames, poseSource: mode === 'refine' ? 'icp-frame-to-map' : 'pose-graph-loop-closure', signal,
    metadata: {input_topic: pose.topic, input_scale: result.scale ?? 1, depth_topic: depth.topic}});
  return {mode, out: written.out, topic, poses: written.poses, framesPosed: posed, frames: frames.length,
    before: compactReport(result.before), after: compactReport(result.after), gate: result.gate, seconds: result.seconds,
    registeredOn: result.registeredOn || 'enhanced', refine: result.refine || null, optimize: result.optimize ? {...result.optimize, loops: undefined} : null, scale: result.scale, imu: imuInfo};
}

/** Drop the per-pair arrays; keep summary / loop / counts for the UI and job JSON. */
export function compactReport(r) {
  if (!r) return null;
  const {local, revisit, ...rest} = r;
  if (rest.depthCheck?.agreement?.perFrame) rest.depthCheck = {...rest.depthCheck, agreement: {...rest.depthCheck.agreement, perFrame: rest.depthCheck.agreement.perFrame.map(x => ({k: x.k, ratio: x.ratio, a: x.a, b: x.b}))}};
  return {...rest, pairs: {local: local?.length ?? 0, revisit: revisit?.length ?? 0}, revisitPairs: (revisit || []).map(r => [r.i, r.j])};
}
