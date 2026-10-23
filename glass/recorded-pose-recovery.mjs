/** Prepare a LichtFeld dataset from EXISTING recorded poses (SLAM / ARKit /
 * odometry / a recovered-poses.mcap) instead of estimating poses with COLMAP.
 *
 * The pose-estimating COLMAP mapper is bypassed. The recorded poses are written
 * into a fixed COLMAP model and COLMAP only TRIANGULATES points from them
 * (feature_extractor → matcher → point_triangulator), so the same
 * prepareRecoveredDataset + recoveredModel gate (>=30 points, <=1.5px, >=0.9
 * frames covered) still validates that the recorded poses are geometrically
 * consistent. Nothing is faked: if the poses do not cover the sampled color
 * frames, lack intrinsics, or do not triangulate cleanly, it refuses with the
 * exact reason. Scale and pose provenance are carried honestly from the source.
 *
 * Pose sources: MCAP recordings/topics whose role is 'pose'
 *   - arachnid.geometry.PoseStamped (json): {translation:{x,y,z}, rotation:{x,y,z,w}, pose_source?, scale_source?}
 *   - ros1 geometry_msgs/PoseStamped, geometry_msgs/PoseWithCovarianceStamped, nav_msgs/Odometry
 * Rosbag pose sources (geometry_msgs/Transform tracks such as the iPad's Pose_0, PoseStamped,
 * Odometry …) are read through the shared bag→MCAP conversion (bag-to-mcap.mjs).
 */
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {pathToFileURL} from 'node:url';
import {openRecording} from './weave.mjs';
import {FRONTEND} from './reconstruction.mjs';
import {openRecoverySource, recoveryImage} from './recovery-inputs.mjs';
import {sampleIndices, recoveryGate} from './recover-pose.mjs';
import {runDepthCommand} from './depth-pipeline.mjs';
import {defaultBagMcapCache, convertedTopic} from './bag-to-mcap.mjs';

const colmapBin = await import(pathToFileURL(path.join(FRONTEND, 'main/poses/colmap-bin.mjs')));
const {readImagesBin, readPoints3DBin} = colmapBin;

export const DEFAULT_PAIR_TOLERANCE_NS = 50_000_000n;  // 50 ms
const POSE_SCHEMAS = /PoseStamped|Odometry|PoseWithCovarianceStamped/;
const sha = b => createHash('sha256').update(b).digest('hex');

// ---------------------------------------------------------------------------
// Pose decoding
// ---------------------------------------------------------------------------
function readRosString(buf, off) { const len = buf.readUInt32LE(off); return {value: buf.toString('utf8', off + 4, off + 4 + len), next: off + 4 + len}; }
function decodeRosPose(schema, bytes) {
  // std_msgs/Header: seq u32, stamp sec u32 nsec u32, frame_id string.
  let off = 12; off = readRosString(bytes, off).next;
  if (/Odometry/.test(schema)) off = readRosString(bytes, off).next;   // child_frame_id
  // geometry_msgs/Pose: position 3xf64, orientation 4xf64.
  const px = bytes.readDoubleLE(off), py = bytes.readDoubleLE(off + 8), pz = bytes.readDoubleLE(off + 16);
  const ox = bytes.readDoubleLE(off + 24), oy = bytes.readDoubleLE(off + 32), oz = bytes.readDoubleLE(off + 40), ow = bytes.readDoubleLE(off + 48);
  return {C: [px, py, pz], q: [ox, oy, oz, ow]};
}
function decodeJsonPose(bytes) {
  const value = JSON.parse(Buffer.from(bytes).toString('utf8'));
  const t = value.translation ?? value.position ?? value.pose?.position ?? value.pose?.pose?.position;
  const r = value.rotation ?? value.orientation ?? value.pose?.orientation ?? value.pose?.pose?.orientation;
  if (!t || !r) throw Error('Pose message has no translation/rotation');
  return {C: [Number(t.x), Number(t.y), Number(t.z)], q: [Number(r.x), Number(r.y), Number(r.z), Number(r.w)],
    pose_source: typeof value.pose_source === 'string' ? value.pose_source : null,
    scale_source: typeof value.scale_source === 'string' ? value.scale_source : null};
}
const finite = a => a.every(Number.isFinite);

/** Read a pose track {poses:[{tNs,C,q}], pose_source, scale_source} from an MCAP. */
export async function readPoseTrack({file, kind, topic, signal, onProgress, mcapFor = defaultBagMcapCache()?.mcapFor} = {}) {
  if (kind === 'bag') {
    if (!mcapFor) throw Object.assign(Error('This server has no rosbag converter; the rosbag pose track cannot be read'), {status: 422});
    const {capture, manifest} = await mcapFor({path: file, kind: 'bag'}, {signal, onProgress});
    try { convertedTopic(manifest, topic, {role: 'pose'}); } catch (e) { throw Object.assign(e, {status: 422}); }
    file = capture.path; kind = 'mcap';
  }
  if (kind !== 'mcap') throw Object.assign(Error(`A pose track must come from a recording (MCAP or rosbag), not a ${kind || 'non-recording'} source`), {status: 400});
  const recording = await openRecording(file);
  try {
    const {reader} = recording, channel = [...reader.channelsById.values()].find(c => c.topic === topic);
    if (!channel) throw Object.assign(Error(`Pose topic is absent: ${topic}`), {status: 422});
    const schema = reader.schemasById.get(channel.schemaId)?.name || '';
    if (!POSE_SCHEMAS.test(schema)) throw Object.assign(Error(`Topic ${topic} is not a pose topic (schema ${schema || 'unknown'})`), {status: 422});
    const isRos = channel.messageEncoding === 'ros1';
    // Camera axes of the track when the producer recorded them (converted iPad bags: ARKit).
    const convention = /^arkit/.test(channel.metadata?.get?.('camera_convention') || '') ? 'arkit' : null;
    const poses = []; let poseSource = null, scaleSource = null;
    for await (const m of reader.readMessages({topics: [topic]})) {
      signal?.throwIfAborted();
      let decoded;
      try { decoded = isRos ? decodeRosPose(schema.replace('/msg/', '/'), Buffer.from(m.data)) : decodeJsonPose(m.data); }
      catch (e) { throw Object.assign(Error(`Could not decode a pose message on ${topic}: ${e.message}`), {status: 422}); }
      if (!finite(decoded.C) || !finite(decoded.q) || Math.hypot(...decoded.q) < 1e-6) throw Object.assign(Error('Pose message has a nonfinite or zero pose'), {status: 422});
      if (decoded.pose_source && !poseSource) poseSource = decoded.pose_source;
      if (decoded.scale_source && !scaleSource) scaleSource = decoded.scale_source;
      poses.push({tNs: BigInt(m.logTime), C: decoded.C, q: decoded.q});
    }
    if (poses.length < 8) throw Object.assign(Error(`Pose topic ${topic} has too few poses (${poses.length}); at least 8 are needed`), {status: 422});
    poses.sort((a, b) => a.tNs < b.tNs ? -1 : a.tNs > b.tNs ? 1 : 0);
    return {poses, pose_source: poseSource || (isRos ? 'odometry' : 'slam'), scale_source: scaleSource || 'none', convention};
  } finally { await recording.close(); }
}

/** Pair each sampled color frame to the nearest pose within tolerance; require
 * every frame covered. Throws with the exact reason otherwise. */
export function pairFramesToPoses(frames, poses, {toleranceNs = DEFAULT_PAIR_TOLERANCE_NS} = {}) {
  if (!frames.length) throw Object.assign(Error('No color frames to pair'), {status: 422});
  if (!poses.length) throw Object.assign(Error('The pose source has no poses'), {status: 422});
  const tol = BigInt(toleranceNs), sorted = [...poses].sort((a, b) => a.tNs < b.tNs ? -1 : 1);
  const times = sorted.map(p => p.tNs);
  const nearest = t => {
    let lo = 0, hi = times.length - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (times[mid] < t) lo = mid + 1; else hi = mid; }
    let best = lo; const cands = [lo - 1, lo].filter(i => i >= 0 && i < times.length);
    for (const i of cands) if (i === cands[0] || (t > times[i] ? t - times[i] : times[i] - t) < (t > times[best] ? t - times[best] : times[best] - t)) best = i;
    return sorted[best];
  };
  const paired = [];
  for (const f of frames) {
    const t = BigInt(f.logTime), pose = nearest(t), delta = t > pose.tNs ? t - pose.tNs : pose.tNs - t;
    if (delta > tol) throw Object.assign(Error(`No pose within ${Number(tol) / 1e6} ms of color frame ${f.name} (nearest is ${Number(delta) / 1e6} ms away). The selected pose source does not cover these frames.`), {status: 422});
    paired.push({...f, pose, poseDeltaNs: delta.toString()});
  }
  return paired;
}

// ---------------------------------------------------------------------------
// COLMAP fixed-pose model (round-trip validated against the readers)
// ---------------------------------------------------------------------------
export function rotationFromCameraToWorld(q) {    // q = [x,y,z,w], camera->world
  const n = Math.hypot(...q) || 1, [x, y, z, w] = q.map(v => v / n);
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]
  ];
}
function quatFromMatrix(m) {                       // -> [w,x,y,z] (COLMAP order)
  const trace = m[0][0] + m[1][1] + m[2][2];
  let w, x, y, z;
  if (trace > 0) { const s = 0.5 / Math.sqrt(trace + 1); w = 0.25 / s; x = (m[2][1] - m[1][2]) * s; y = (m[0][2] - m[2][0]) * s; z = (m[1][0] - m[0][1]) * s; }
  else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) { const s = 2 * Math.sqrt(1 + m[0][0] - m[1][1] - m[2][2]); w = (m[2][1] - m[1][2]) / s; x = 0.25 * s; y = (m[0][1] + m[1][0]) / s; z = (m[0][2] + m[2][0]) / s; }
  else if (m[1][1] > m[2][2]) { const s = 2 * Math.sqrt(1 + m[1][1] - m[0][0] - m[2][2]); w = (m[0][2] - m[2][0]) / s; x = (m[0][1] + m[1][0]) / s; y = 0.25 * s; z = (m[1][2] + m[2][1]) / s; }
  else { const s = 2 * Math.sqrt(1 + m[2][2] - m[0][0] - m[1][1]); w = (m[1][0] - m[0][1]) / s; x = (m[0][2] + m[2][0]) / s; y = (m[1][2] + m[2][1]) / s; z = 0.25 * s; }
  return [w, x, y, z];
}
/** Convert a recorded (camera centre C, camera->world quat q) into COLMAP's
 * world->camera {qvec:[w,x,y,z], tvec}. Round-trips through cameraCenter /
 * cameraQuaternion (the exact readers the rest of the pipeline uses). */
export function colmapImageFromCenterQuat(C, q) {
  const Rc2w = rotationFromCameraToWorld(q);
  const Rw2c = [[Rc2w[0][0], Rc2w[1][0], Rc2w[2][0]], [Rc2w[0][1], Rc2w[1][1], Rc2w[2][1]], [Rc2w[0][2], Rc2w[1][2], Rc2w[2][2]]];
  const qvec = quatFromMatrix(Rw2c);
  const tvec = [-(Rw2c[0][0] * C[0] + Rw2c[0][1] * C[1] + Rw2c[0][2] * C[2]),
    -(Rw2c[1][0] * C[0] + Rw2c[1][1] * C[1] + Rw2c[1][2] * C[2]),
    -(Rw2c[2][0] * C[0] + Rw2c[2][1] * C[1] + Rw2c[2][2] * C[2])];
  return {qvec, tvec};
}
function writeCamerasBin(file, {cameraId, width, height, params}) {
  const buf = Buffer.alloc(8 + 4 + 4 + 8 + 8 + params.length * 8); let o = 0;
  buf.writeBigUInt64LE(1n, o); o += 8;
  buf.writeUInt32LE(cameraId, o); o += 4;
  buf.writeUInt32LE(1, o); o += 4;               // model_id 1 = PINHOLE
  buf.writeBigUInt64LE(BigInt(width), o); o += 8;
  buf.writeBigUInt64LE(BigInt(height), o); o += 8;
  for (const p of params) { buf.writeDoubleLE(p, o); o += 8; }
  fs.writeFileSync(file, buf);
}
function writeImagesBin(file, images) {
  const parts = [Buffer.alloc(8)]; parts[0].writeBigUInt64LE(BigInt(images.length), 0);
  for (const im of images) {
    const name = Buffer.from(im.name, 'utf8');
    const head = Buffer.alloc(4 + 32 + 24 + 4 + name.length + 1 + 8); let o = 0;
    head.writeUInt32LE(im.imageId, o); o += 4;
    for (const v of im.qvec) { head.writeDoubleLE(v, o); o += 8; }
    for (const v of im.tvec) { head.writeDoubleLE(v, o); o += 8; }
    head.writeUInt32LE(im.cameraId, o); o += 4;
    name.copy(head, o); o += name.length; head.writeUInt8(0, o); o += 1;
    head.writeBigUInt64LE(0n, o);                // num_points2D = 0 (triangulator fills)
    parts.push(head);
  }
  fs.writeFileSync(file, Buffer.concat(parts));
}
function writeEmptyPoints3D(file) { const b = Buffer.alloc(8); b.writeBigUInt64LE(0n, 0); fs.writeFileSync(file, b); }

export function writeColmapModel(dir, {camera, images}) {
  fs.mkdirSync(dir, {recursive: true});
  writeCamerasBin(path.join(dir, 'cameras.bin'), camera);
  writeImagesBin(path.join(dir, 'images.bin'), images);
  writeEmptyPoints3D(path.join(dir, 'points3D.bin'));
}

// ---------------------------------------------------------------------------
// Orchestrator
// ---------------------------------------------------------------------------
async function defaultCommand(bin, args, {dir, stage, signal, input, onProgress}) {
  signal?.throwIfAborted(); onProgress?.({stage});
  try {
    const result = await runDepthCommand(bin, args, {cwd: dir, signal, input, timeoutMs: 12 * 60 * 1000});
    fs.appendFileSync(path.join(dir, stage + '.log'), result.tail + '\n'); return result.tail;
  } catch (error) {
    fs.appendFileSync(path.join(dir, stage + '.log'), error.message + '\n');
    if (signal?.aborted) throw Error('Dataset preparation cancelled');
    throw Error(`${stage}: ${error.message}`);
  }
}

/**
 * @param file/kind/topic     the color capture + color topic
 * @param poseSource {file,kind,topic}
 * @returns recoverPose-shaped {out, gate, verified?, provenance, pose_source, scale_source}
 */
export async function recoverWithExistingPoses({file, kind, topic, dir, maxFrames = 32, poseSource, signal,
  onProgress = () => {}, ffmpeg = process.env.FFMPEG_BIN || '/opt/homebrew/bin/ffmpeg',
  colmap = process.env.COLMAP_BIN || '/opt/homebrew/bin/colmap', command = defaultCommand} = {}) {
  if (!poseSource?.file || !poseSource.topic) throw Object.assign(Error('A pose source {file,topic} is required'), {status: 400});
  fs.mkdirSync(path.join(dir, 'images'), {recursive: true});
  const source = await openRecoverySource({file, kind, topic, signal}), manifest = [];
  const camera = source.camera;
  try {
    // Pinhole = no distortion model, or one whose recorded coefficients are all zero (librealsense
    // writes "None"/"Brown Conrady" with D = 0 for the iPad sceneDepth grid and D455 depth).
    const pinhole = camera && (/^none$/i.test(camera.distortion_model || '') || (Array.isArray(camera.D) && camera.D.length > 0 && camera.D.every(v => v === 0)));
    if (!camera || ![camera.fx, camera.fy, camera.cx, camera.cy, camera.width, camera.height].every(Number.isFinite) || !pinhole)
      throw Object.assign(Error('Existing-pose preparation needs recorded pinhole intrinsics (a camera_info topic with no distortion). Use "Recover with COLMAP" for this recording.'), {status: 422});
    const selected = sampleIndices(source.count, maxFrames);
    for await (const {decoded, ...identity} of source.selected(selected)) {
      signal?.throwIfAborted();
      const packed = recoveryImage(decoded), name = String(manifest.length + 1).padStart(4, '0') + '.jpg', out = path.join(dir, 'images', name);
      if (packed.width !== camera.width || packed.height !== camera.height) throw Object.assign(Error('Color frame size differs from the recorded camera calibration'), {status: 422});
      await command(ffmpeg, ['-y', '-v', 'error', ...packed.args, '-frames:v', '1', '-threads', '2', '-q:v', '3', out], {dir, stage: 'extract', signal, onProgress: () => onProgress({stage: `Extracting color frames ${manifest.length + 1}/${selected.size}`}), input: packed.input});
      manifest.push({name, ...identity, width: packed.width, height: packed.height, sourceColorPayloadSha256: packed.sourceColorPayloadSha256});
    }
  } finally { await source.close(); }
  if (manifest.length < 8) throw Object.assign(Error('Not enough decoded color frames'), {status: 422});

  onProgress({stage: 'Reading recorded poses'});
  const track = await readPoseTrack({file: poseSource.file, kind: poseSource.kind, topic: poseSource.topic, signal, onProgress});
  // An ARKit-axes track (x right, y up, z back) → the optical camera axes COLMAP uses:
  // q_opt = q_arkit ⊗ (1,0,0,0), as slam-viewer-dataset.mjs does. Positions are unchanged.
  if (track.convention === 'arkit') for (const p of track.poses) { const [x, y, z, w] = p.q; p.q = [w, z, -y, -x]; }
  const paired = pairFramesToPoses(manifest, track.poses, {toleranceNs: DEFAULT_PAIR_TOLERANCE_NS});
  signal?.throwIfAborted();

  // Write a fixed-pose COLMAP model from the recorded poses.
  const model = path.join(dir, 'sparse', '0');
  const images = paired.map((f, i) => ({imageId: i + 1, cameraId: 1, name: f.name, ...colmapImageFromCenterQuat(f.pose.C, f.pose.q)}));
  writeColmapModel(model, {camera: {cameraId: 1, width: camera.width, height: camera.height, params: [camera.fx, camera.fy, camera.cx, camera.cy]}, images});

  // COLMAP triangulates points from the fixed poses (no pose estimation).
  const db = path.join(dir, 'database.db'), imagesDir = path.join(dir, 'images'), triangulated = path.join(dir, 'sparse-triangulated');
  fs.mkdirSync(triangulated, {recursive: true});
  await command(colmap, ['feature_extractor', '--database_path', db, '--image_path', imagesDir, '--ImageReader.single_camera', '1',
    '--ImageReader.camera_model', 'PINHOLE', '--ImageReader.camera_params', [camera.fx, camera.fy, camera.cx, camera.cy].join(','),
    '--FeatureExtraction.use_gpu', '0', '--FeatureExtraction.num_threads', '2', '--FeatureExtraction.max_image_size', '1280', '--SiftExtraction.max_num_features', '8192'],
    {dir, stage: 'features', onProgress, signal});
  await command(colmap, ['sequential_matcher', '--database_path', db, '--FeatureMatching.use_gpu', '0', '--FeatureMatching.num_threads', '2', '--SequentialMatching.overlap', '10'], {dir, stage: 'matching', onProgress, signal});
  await command(colmap, ['point_triangulator', '--database_path', db, '--image_path', imagesDir, '--input_path', model, '--output_path', triangulated,
    '--Mapper.num_threads', '2', '--Mapper.ba_refine_focal_length', '0', '--Mapper.ba_refine_principal_point', '0', '--Mapper.ba_refine_extra_params', '0'], {dir, stage: 'triangulation', onProgress, signal});
  signal?.throwIfAborted();

  // Adopt the triangulated model as sparse/0 and gate it.
  for (const name of ['cameras.bin', 'images.bin', 'points3D.bin']) fs.copyFileSync(path.join(triangulated, name), path.join(model, name));
  const parsedImages = readImagesBin(path.join(model, 'images.bin')).images;
  const points = readPoints3DBin(path.join(model, 'points3D.bin')).points;
  const meanReprojPx = points.length ? points.reduce((s, p) => s + p.error, 0) / points.length : Infinity;
  const gate = recoveryGate({extracted: manifest.length, registered: parsedImages.length, meanReprojPx, points: points.length});
  gate.pose_source = track.pose_source; gate.scale_source = track.scale_source;
  fs.writeFileSync(path.join(dir, 'gate.json'), JSON.stringify(gate, null, 2));
  fs.writeFileSync(path.join(dir, 'frames.json'), JSON.stringify({source: file, topic, poseSource, pose_source: track.pose_source, scale_source: track.scale_source,
    frames: paired.map(f => ({name: f.name, logTime: f.logTime, publishTime: f.publishTime, sequence: f.sequence, sourceOrdinal: f.sourceOrdinal,
      width: f.width, height: f.height, sourceColorPayloadSha256: f.sourceColorPayloadSha256, poseDeltaNs: f.poseDeltaNs}))}, null, 2));
  if (!gate.pass) throw Object.assign(Error('Pose recovery gate failed with the existing poses: ' + gate.reason + '. The selected poses may not match these frames or their scale/geometry.'), {status: 422});

  // Marker file so path.dirname(out) === the recovery dir, matching recoverPose's contract.
  const out = path.join(dir, 'existing-poses.json');
  fs.writeFileSync(out, JSON.stringify({source: file, topic, poseSource, pose_source: track.pose_source, scale_source: track.scale_source, frames: paired.length}, null, 2));
  return {out, gate, provenance: {pose_source: track.pose_source, scale_source: track.scale_source, poseSource},
    pose_source: track.pose_source, scale_source: track.scale_source};
}
