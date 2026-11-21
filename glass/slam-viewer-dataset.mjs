// "Make LichtFeld dataset" producer for the advanced SLAM viewer.
//
// Turns the viewer's resolved inputs into a trainable COLMAP dataset in the METRIC frame:
//   - poses come from the VIO/ARKit metric track (readPoseTrack), NOT unscaled COLMAP, so poses
//     and grounded metric depth are metres-consistent (the scale-consistency fix);
//   - points3D are seeded by deprojecting the grounded /arachnid/depth_grounded Z16 through each
//     metric pose + the colour intrinsics (the tank_capture_prepare seed loop, reused);
//   - colour frames are extracted to images/ with ffmpeg exactly as recover-pose.mjs does.
//
// It emits WORK/reconstruction/<uuid>/dataset (sparse/0/{cameras,images,points3D}.bin + images/ +
// meta/{frames.json,geo.json} + request.json + preparation.json) so the CUDA bridge picks it up as
// prepared:<uuid> and inspectPreparedDataset validates it via the NEW 'slam-metric' path (scale
// source 'vio' when anchored on the metric pose, 'grounded-depth' when COLMAP was rescaled).
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {pathToFileURL} from 'node:url';
import {APP, openRecording} from './weave.mjs';
import {decodeArachnidPayload} from './reader/scan-viewer.js';
import {decodeCaptureImage} from './capture-image-decode.mjs';
import {topicRole, FRONTEND} from './reconstruction.mjs';
import {packedImage, runDepthCommand} from './depth-pipeline.mjs';
import {GROUNDED_DEPTH_TOPIC, GROUNDED_INFO_TOPIC} from './depth-ground.mjs';
import {writeColmapModel, colmapImageFromCenterQuat, rotationFromCameraToWorld, readPoseTrack} from './recorded-pose-recovery.mjs';

const colmapReader = await import(pathToFileURL(path.join(FRONTEND, 'main/poses/colmap-bin.mjs')));
const {readImagesBin, readCamerasBin, readPoints3DBin} = colmapReader;
const sha = b => createHash('sha256').update(b).digest('hex');
const writeJson = (file, value) => fs.writeFileSync(file, JSON.stringify(value, null, 2) + '\n');
const toBuffer = data => typeof data === 'string' ? Buffer.from(data, 'base64') : Buffer.isBuffer(data) ? data : ArrayBuffer.isView(data) ? Buffer.from(data.buffer, data.byteOffset, data.byteLength) : Buffer.from(data || []);

function cameraIntrinsics(d) {
  let {fx, fy, cx, cy} = d || {};
  if ((fx == null || fy == null || cx == null || cy == null) && Array.isArray(d?.K) && d.K.length === 9) { fx ??= d.K[0]; fy ??= d.K[4]; cx ??= d.K[2]; cy ??= d.K[5]; }
  if (![fx, fy, cx, cy].every(Number.isFinite) || fx <= 0 || fy <= 0) throw Error('Colour/grounded CameraInfo has no usable pinhole intrinsics');
  return {width: d.width, height: d.height, fx, fy, cx, cy};
}

/** Track-less COLMAP points3D.bin: pure metric-position + colour seeds for 3DGS initialization
 * (not SfM observations). writeColmapModel leaves points3D empty for a triangulator; here the
 * grounded metric depth supplies the geometry, so we write the seeds directly. */
function writeSeededPoints3D(file, points) {
  const parts = [Buffer.alloc(8)]; parts[0].writeBigUInt64LE(BigInt(points.length), 0);
  for (const p of points) {
    const b = Buffer.alloc(8 + 24 + 3 + 8 + 8); let o = 0;
    b.writeBigUInt64LE(BigInt(p.id), o); o += 8;
    for (const v of p.xyz) { b.writeDoubleLE(v, o); o += 8; }
    b.writeUInt8(p.rgb[0], o); b.writeUInt8(p.rgb[1], o + 1); b.writeUInt8(p.rgb[2], o + 2); o += 3;
    b.writeDoubleLE(0, o); o += 8;              // reprojection error 0 (measured metric depth seed)
    b.writeBigUInt64LE(0n, o);                  // track length 0 (no SfM observation)
    parts.push(b);
  }
  fs.writeFileSync(file, Buffer.concat(parts));
}

/** Read the grounded metric depth stream (Z16 mono16 LE + depth_scale_m) and its CameraInfo. */
async function readGroundedDepth(file, depthTopic, {signal} = {}) {
  const rec = await openRecording(file); const frames = []; let camera = null;
  try {
    const channels = [...rec.reader.channelsById.values()];
    const schemaName = c => rec.reader.schemasById.get(c?.schemaId)?.name;
    const depthCh = channels.find(c => c.topic === depthTopic) || channels.find(c => topicRole({topic: c.topic, schema: schemaName(c)}) === 'depth');
    if (!depthCh) throw Error(`Grounded depth topic is absent: ${depthTopic}`);
    const infoCh = channels.find(c => c.topic === GROUNDED_INFO_TOPIC) || channels.find(c => c.topic === depthCh.topic + '/camera_info') || channels.find(c => /camera_info$/.test(c.topic));
    if (infoCh) for await (const m of rec.reader.readMessages({topics: [infoCh.topic]})) { camera = decodeArachnidPayload(schemaName(infoCh), infoCh.messageEncoding, m.data); break; }
    for await (const m of rec.reader.readMessages({topics: [depthCh.topic]})) {
      signal?.throwIfAborted();
      const d = decodeCaptureImage(rec.reader.schemasById.get(depthCh.schemaId), depthCh.messageEncoding, m.data);
      frames.push({logTime: m.logTime, logTimeNs: String(m.logTime), width: d.width, height: d.height,
        depth_scale_m: d.depth_scale_m ?? d.depthScaleM ?? 0.001, step: Number.isInteger(d.step) && d.step >= d.width * 2 ? d.step : d.width * 2,
        bigEndian: !!(d.is_bigendian || d.isBigEndian), data: toBuffer(d.data)});
    }
    if (!frames.length) throw Error('Grounded depth stream has no frames');
    return {frames, camera};
  } finally { await rec.close(); }
}

/** Decode the sampled colour frames (keyed by grounded-depth logTime) to packed pixels.
 * A colour message matches a depth key by its logTime, or by its exact header stamp (the first u64 of a
 * cdr payload): grounded depth made from a rosbag is stamped with the colour HEADER clock, while the
 * converted rosbag (bag-to-mcap.mjs) keeps the bag RECORD clock as logTime. Rosbag sensor depth is on
 * its own record clock, so the nearest colour within `nearestMs` is accepted as a last resort.
 * Each match carries the colour message's own logTime (`recordLogTime`) for pose pairing. */
async function readColorFrames(file, colorTopic, wantedLogs, {signal, nearestMs = 20} = {}) {
  const rec = await openRecording(file); const out = new Map(); let camera = null;
  try {
    const channels = [...rec.reader.channelsById.values()];
    const schemaName = c => rec.reader.schemasById.get(c?.schemaId)?.name;
    const ch = channels.find(c => c.topic === colorTopic);
    if (!ch || topicRole({topic: ch.topic, schema: schemaName(ch)}) !== 'color') throw Error(`Colour topic is absent or not an image: ${colorTopic}`);
    const infoTopic = /\/image$/.test(colorTopic) ? colorTopic.replace(/\/image$/, '/camera_info') : colorTopic + '/camera_info';
    const info = channels.find(c => c.topic === infoTopic && topicRole({topic: c.topic, schema: schemaName(c)}) === 'calibration');
    if (info) for await (const m of rec.reader.readMessages({topics: [info.topic]})) { camera = decodeArachnidPayload(schemaName(info), info.messageEncoding, m.data); break; }
    const wanted = [...wantedLogs].map(BigInt).sort((a, b) => a < b ? -1 : a > b ? 1 : 0), tol = BigInt(Math.round(nearestMs * 1e6)), near = new Map();
    const nearest = t => { let lo = 0, hi = wanted.length - 1; while (lo < hi) { const mid = (lo + hi) >> 1; if (wanted[mid] < t) lo = mid + 1; else hi = mid; }
      let best = null, gap = null; for (const i of [lo - 1, lo]) if (i >= 0 && i < wanted.length) { const d = wanted[i] > t ? wanted[i] - t : t - wanted[i]; if (gap == null || d < gap) { best = wanted[i]; gap = d; } } return {best, gap}; };
    for await (const m of rec.reader.readMessages({topics: [colorTopic]})) {
      signal?.throwIfAborted();
      let key = String(m.logTime);
      if (!wantedLogs.has(key) && ch.messageEncoding === 'cdr' && m.data.byteLength >= 8) { const stamp = String(Buffer.from(m.data.buffer, m.data.byteOffset, 8).readBigUInt64LE(0)); if (wantedLogs.has(stamp)) key = stamp; }
      if (wantedLogs.has(key)) { if (!out.has(key)) out.set(key, {...decodeCaptureImage(rec.reader.schemasById.get(ch.schemaId), ch.messageEncoding, m.data), recordLogTime: m.logTime}); continue; }
      if (!wanted.length) continue;
      const {best, gap} = nearest(m.logTime), k = best == null ? null : String(best);
      if (k == null || gap > tol || out.has(k) || (near.has(k) && near.get(k).gap <= gap)) continue;
      near.set(k, {gap, frame: {...decodeCaptureImage(rec.reader.schemasById.get(ch.schemaId), ch.messageEncoding, m.data), recordLogTime: m.logTime}});
    }
    for (const [k, v] of near) if (!out.has(k)) out.set(k, v.frame);
    return {colors: out, camera};
  } finally { await rec.close(); }
}

function nearestPose(sorted, times, tNs) {
  let lo = 0, hi = times.length - 1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (times[mid] < tNs) lo = mid + 1; else hi = mid; }
  let best = lo; for (const i of [lo - 1, lo]) if (i >= 0 && i < times.length) { const d = times[i] > tNs ? times[i] - tNs : tNs - times[i]; const db = times[best] > tNs ? times[best] - tNs : tNs - times[best]; if (d < db) best = i; }
  return sorted[best];
}

/** Produce a metric-frame COLMAP dataset for the advanced SLAM viewer.
 * Inputs are resolved paths/topics (the server route resolves catalog ids first).
 * poseMetric=true anchors on the VIO/ARKit metric pose (scale_source 'vio'); poseMetric=false
 * means COLMAP-only and is refused unless a metric rescale is supplied (reported honestly). */
export async function prepareSlamViewerDataset({
  colorCapture, colorTopic = '/d455/color',
  depthCapture, depthTopic = GROUNDED_DEPTH_TOPIC,
  poseCapture, poseTopic, poseMode = 'vio', poseMetric = true, poseConvention = 'optical',
  outDir, maxFrames = 32, seedStride = 4, maxSeedDepthM = 20, poseToleranceMs = 50,
  source = null, signal, onProgress = () => {}} = {}) {
  if (!colorCapture?.path || !depthCapture?.path || !poseCapture?.path) throw Error('colorCapture, depthCapture (grounded) and poseCapture paths are required');
  if (!poseTopic) throw Error('A pose topic is required (the VIO/ARKit metric track)');
  if (!poseMetric) throw Error('The advanced SLAM dataset must be built in the metric frame. Connect a VIO/ARKit metric pose (or a COLMAP track rescaled by grounded depth); unscaled COLMAP alone cannot anchor metric scale.');
  if (!Number.isInteger(maxFrames) || maxFrames < 8 || maxFrames > 512) throw Error('maxFrames must be an integer in 8..512');
  if (!Number.isInteger(seedStride) || seedStride < 1 || seedStride > 32) throw Error('seedStride must be in 1..32');
  if (fs.existsSync(outDir)) throw Error('Dataset output already exists');

  onProgress({stage: 'Reading grounded metric depth'});
  const grounded = await readGroundedDepth(depthCapture.path, depthTopic, {signal});
  // Evenly spaced over the whole recording (not the first N), so a long walk keeps full coverage.
  const all = grounded.frames, depthFrames = all.length <= maxFrames ? all
    : Array.from({length: maxFrames}, (_, i) => all[Math.round(i * (all.length - 1) / (maxFrames - 1))]);
  if (depthFrames.length < 8) throw Error(`Only ${depthFrames.length} grounded depth frames; at least 8 are needed (ground more frames first)`);
  const wantedLogs = new Set(depthFrames.map(f => f.logTimeNs));

  onProgress({stage: 'Reading colour frames'});
  const {colors, camera: colorCam} = await readColorFrames(colorCapture.path, colorTopic, wantedLogs, {signal});
  const intr = cameraIntrinsics(colorCam || grounded.camera);

  onProgress({stage: 'Reading metric pose track'});
  const track = await readPoseTrack({file: poseCapture.path, kind: poseCapture.kind || 'mcap', topic: poseTopic, signal});
  // ARKit / VIO tracks are camera→world with ARKit camera axes (x right, y up, z backward); COLMAP and the
  // seed deprojection below use optical axes (y down, z forward): R_opt = R_arkit · diag(1,-1,-1), i.e.
  // q_opt = q_arkit ⊗ (1,0,0,0). Refined / optimised / COLMAP tracks are already optical.
  if (poseConvention === 'arkit') for (const p of track.poses) { const [x, y, z, w] = p.q; p.q = [w, z, -y, -x]; }
  const poses = [...track.poses].sort((a, b) => a.tNs < b.tNs ? -1 : a.tNs > b.tNs ? 1 : 0);
  const poseTimes = poses.map(p => p.tNs), tolNs = BigInt(Math.round(poseToleranceMs * 1e6));

  const staging = outDir + '.part-' + createHash('sha1').update(outDir + Date.now()).digest('hex').slice(0, 8);
  fs.rmSync(staging, {recursive: true, force: true});
  const dataset = path.join(staging, 'dataset');
  for (const d of ['images', 'sparse/0', 'meta']) fs.mkdirSync(path.join(dataset, d), {recursive: true});
  const ffmpeg = process.env.FFMPEG_BIN || '/opt/homebrew/bin/ffmpeg';
  try {
    const images = [], seeds = [], frameMeta = [], warnings = []; let pointId = 1, maxSelfProjPx = 0, skipped = 0;
    for (const df of depthFrames) {
      signal?.throwIfAborted();
      const color = colors.get(df.logTimeNs);
      // Pair the pose on the colour message's own clock (the converted-rosbag record clock when the
      // grounded depth is header-stamped); identical to the depth logTime for native MCAPs.
      const tPose = color?.recordLogTime ?? df.logTime;
      const pose = poses.length ? nearestPose(poses, poseTimes, tPose) : null;
      const poseDelta = pose ? (pose.tNs > tPose ? pose.tNs - tPose : tPose - pose.tNs) : null;
      if (!color) { skipped++; warnings.push(`${df.logTimeNs}: no colour frame at this grounded-depth time`); continue; }
      if (!pose || poseDelta > tolNs) { skipped++; warnings.push(`${df.logTimeNs}: no metric pose within ${poseToleranceMs} ms`); continue; }
      if (color.width !== intr.width || color.height !== intr.height) { skipped++; warnings.push(`${df.logTimeNs}: colour ${color.width}x${color.height} != calibration ${intr.width}x${intr.height}`); continue; }
      if (df.width !== intr.width || df.height !== intr.height) { skipped++; warnings.push(`${df.logTimeNs}: grounded depth ${df.width}x${df.height} != colour grid`); continue; }
      const stem = String(images.length + 1).padStart(4, '0'), name = stem + '.png';
      // Colour -> images/<stem>.png (same ffmpeg invocation shape as recover-pose.mjs).
      const packed = packedImage(color);
      onProgress({stage: `Extracting colour ${images.length + 1}/${depthFrames.length}`});
      await runDepthCommand(ffmpeg, ['-y', '-v', 'error', ...packed.args, '-frames:v', '1', '-threads', '2', path.join(dataset, 'images', name)], {cwd: dataset, signal, input: packed.data, timeoutMs: 60000});
      const imageBytes = fs.readFileSync(path.join(dataset, 'images', name)), imageSha = sha(imageBytes);
      // Metric pose -> COLMAP world->camera. Deproject with the SAME camera->world rotation so
      // seeds self-project exactly (colmapImageFromCenterQuat uses rotationFromCameraToWorld too).
      const {qvec, tvec} = colmapImageFromCenterQuat(pose.C, pose.q);
      images.push({imageId: images.length + 1, cameraId: 1, name, qvec, tvec});
      const Rc2w = rotationFromCameraToWorld(pose.q);
      const rgb = colorRgb(color, packed);
      let seedCount = 0;
      for (let y = 0; y < df.height; y += seedStride) for (let x = 0; x < df.width; x += seedStride) {
        const raw = df.bigEndian ? df.data.readUInt16BE(y * df.step + x * 2) : df.data.readUInt16LE(y * df.step + x * 2);
        if (!raw || raw === 65535) continue;
        const z = raw * df.depth_scale_m; if (!(z > 0.15) || z > maxSeedDepthM) continue;
        const pc = [(x - intr.cx) * z / intr.fx, (y - intr.cy) * z / intr.fy, z];
        const world = [Rc2w[0][0] * pc[0] + Rc2w[0][1] * pc[1] + Rc2w[0][2] * pc[2] + pose.C[0],
          Rc2w[1][0] * pc[0] + Rc2w[1][1] * pc[1] + Rc2w[1][2] * pc[2] + pose.C[1],
          Rc2w[2][0] * pc[0] + Rc2w[2][1] * pc[1] + Rc2w[2][2] * pc[2] + pose.C[2]];
        if (!world.every(Number.isFinite)) continue;
        // Self-projection residual through the written extrinsics (metric consistency check).
        const cx = qvecProject(qvec, tvec, world, intr);
        if (!cx || cx.z <= 0) continue;
        maxSelfProjPx = Math.max(maxSelfProjPx, Math.hypot(cx.u - x, cx.v - y));
        const ci = (y * intr.width + x) * 3, col = rgb ? [rgb[ci] || 0, rgb[ci + 1] || 0, rgb[ci + 2] || 0] : [180, 180, 180];
        seeds.push({id: pointId++, xyz: world, rgb: col}); seedCount++;
      }
      if (seedCount < 8) { warnings.push(`${name}: only ${seedCount} metric depth seeds`); }
      frameMeta.push({name, timestamp: Number(df.logTime) / 1e9, timestamp_ns: df.logTimeNs, logTime: df.logTimeNs, sourceOrdinal: images.length - 1,
        width: intr.width, height: intr.height, pose_source: poseMode === 'colmap' ? 'colmap-tuned' : (poseMode || 'vio'),
        poseDeltaNs: poseDelta != null ? String(poseDelta) : null, seedCount, sourceImageSha256: imageSha, metric: true});
    }
    if (images.length < 8) throw Error(`Only ${images.length} frames had colour + metric pose + grounded depth (need >= 8). ${warnings.slice(0, 3).join('; ')}`);
    if (maxSelfProjPx > 1) throw Error(`Metric seed self-projection residual ${maxSelfProjPx.toFixed(3)} px exceeds 1 px; pose/deprojection convention is inconsistent`);
    if (!seeds.length) throw Error('No metric depth seeds were produced');

    onProgress({stage: 'Writing COLMAP model + metric seeds'});
    const model = path.join(dataset, 'sparse', '0');
    writeColmapModel(model, {camera: {cameraId: 1, width: intr.width, height: intr.height, params: [intr.fx, intr.fy, intr.cx, intr.cy]}, images});
    writeSeededPoints3D(path.join(model, 'points3D.bin'), seeds);   // replace writeColmapModel's empty points3D

    const scaleSource = poseMode === 'colmap' ? 'grounded-depth' : 'vio';
    const derived = source || {id: colorCapture.id || 'slam-viewer', name: colorCapture.name || path.basename(colorCapture.path), path: colorCapture.path,
      bytes: fs.statSync(colorCapture.path).size, mtimeMs: fs.statSync(colorCapture.path).mtimeMs, format: colorCapture.kind === 'bag' ? 'bag' : 'mcap'};
    writeJson(path.join(dataset, 'meta', 'frames.json'), {source: derived, poseMode, poseTopic, colorTopic, depthTopic, scale_source: scaleSource, frames: frameMeta});
    writeJson(path.join(dataset, 'meta', 'geo.json'), {enu_origin_llh: null, T_enu_from_model: null, scale_source: scaleSource, gps_sigma_m: null,
      coordinateFrame: poseMode === 'colmap' ? 'colmap-rescaled' : 'vio/arkit metric world', metricSource: 'VIO/ARKit metric pose translations + grounded metric depth (metres)', geoStatus: 'metric scale, no GPS georeference'});

    // Provenance + request so auditPrepared's 'slam-metric' branch accepts it and the CUDA bridge
    // consumes it as prepared:<uuid> (mode 'slam-metric'; NOT the tank locked-evaluation audit).
    const inventory = [];
    for (const rel of ['dataset/sparse/0/cameras.bin', 'dataset/sparse/0/images.bin', 'dataset/sparse/0/points3D.bin', ...images.map(im => 'dataset/images/' + im.name)]) {
      const bytes = fs.readFileSync(path.join(staging, rel)); inventory.push({path: rel, bytes: bytes.length, sha256: sha(bytes)});
    }
    const request = {schema: 'arachnid.reconstruction-request/v1', state: 'prepared', mode: 'slam-metric', job_kind: 'reconstruct_v2',
      source: derived, sourceDataset: 'dataset', pose_source: poseMode, scale_source: scaleSource,
      trainer: {name: 'LichtFeld-Studio', requiredRuntime: 'CUDA', capabilityProbeRequired: true},
      train: {iterations: 30000, strategy: 'mrnf', depthSupervision: false, eval: true, testEvery: 8, requiredFlags: ['--eval', '--test-every', '8']},
      dispatch: {enabled: false, reason: 'Prepare only. A CUDA worker must advertise reconstruct_v2 and pass its probe.'}};
    writeJson(path.join(staging, 'request.json'), request);
    writeJson(path.join(staging, 'preparation.json'), {state: 'prepared', mode: 'slam-metric', scale_source: scaleSource,
      contract: {conformant: true, kind: 'slam-metric', metric: true}, inventory,
      provenance: {poseTopic, poseMode, poseMetric: true, colorTopic, depthTopic, depthCapture: depthCapture.path, poseCapture: poseCapture.path,
        seedStride, maxSeedDepthM, seedPoints: seeds.length, maxSelfProjectionResidualPx: maxSelfProjPx, framesSkipped: skipped},
      notes: ['Poses are the VIO/ARKit metric track (metres); NOT unscaled COLMAP.',
        'points3D are metric depth seeds (grounded /arachnid/depth_grounded deprojected through each metric pose); no SfM triangulation, no observation tracks.',
        'No training ran and no completion sentinel was written.'], warnings});

    if (fs.existsSync(outDir)) throw Error('Dataset output appeared during preparation');
    fs.renameSync(staging, outDir);
    // Read the installed binaries back for the summary (counts the caller/inspect will confirm).
    const outModel = path.join(outDir, 'dataset', 'sparse', '0');
    const summary = {images: readImagesBin(path.join(outModel, 'images.bin')).images.length,
      cameras: readCamerasBin(path.join(outModel, 'cameras.bin')).cameras.length,
      points3D: readPoints3DBin(path.join(outModel, 'points3D.bin')).points.length};
    return {outDir, dataset: path.join(outDir, 'dataset'), requestPath: path.join(outDir, 'request.json'),
      mode: 'slam-metric', scale_source: scaleSource, poseMode, poseMetric: true, summary, warnings,
      maxSelfProjectionResidualPx: maxSelfProjPx, framesSkipped: skipped};
  } catch (error) { fs.rmSync(staging, {recursive: true, force: true}); throw error; }
}

// Unpack colour pixels to a tightly-packed RGB buffer for seed colours (mirrors packedImage's
// channel handling for the raw encodings; JPEG/PNG colours fall back to a neutral grey seed).
function colorRgb(color, packed) {
  const enc = color.encoding || '';
  if (/jpe?g|png/i.test(enc)) return null;
  const map = {bgr8: [3, 2, 1, 0], rgb8: [3, 0, 1, 2], bgra8: [4, 2, 1, 0], rgba8: [4, 0, 1, 2], mono8: [1, 0, 0, 0]}[enc];
  if (!map) return null;
  const bytes = toBuffer(color.data), [stridePx, ri, gi, bi] = map, w = color.width, h = color.height, row = w * stridePx, step = color.step || row;
  const rgb = new Uint8Array(w * h * 3);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const s = y * step + x * stridePx, o = (y * w + x) * 3; rgb[o] = bytes[s + ri]; rgb[o + 1] = bytes[s + gi]; rgb[o + 2] = bytes[s + bi]; }
  return rgb;
}

// Project a world point through COLMAP world->camera extrinsics (qvec [w,x,y,z], tvec) + pinhole.
function qvecProject(qvec, tvec, X, intr) {
  const n = Math.hypot(...qvec) || 1, [w, x, y, z] = qvec.map(v => v / n);
  const R = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]];
  const cx = R[0][0] * X[0] + R[0][1] * X[1] + R[0][2] * X[2] + tvec[0];
  const cy = R[1][0] * X[0] + R[1][1] * X[1] + R[1][2] * X[2] + tvec[1];
  const cz = R[2][0] * X[0] + R[2][1] * X[1] + R[2][2] * X[2] + tvec[2];
  if (!(cz > 0)) return {z: cz};
  return {u: intr.fx * cx / cz + intr.cx, v: intr.fy * cy / cz + intr.cy, z: cz};
}
