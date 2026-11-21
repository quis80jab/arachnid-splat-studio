// Metric-grounding producer: dense Depth-Anything depth, scaled+shifted per frame to agree with
// the recorded metric depth topic (LiDAR / D455), emitted as a verified /arachnid/depth_grounded
// MCAP (Z16 + CameraInfo) and registered as a catalog item. This is the metric anchor for the
// advanced SLAM viewer's depth feed ("Depth = depth-topic ⊕ Depth-Anything, metric-grounded").
//
// Pipeline: runDepthStudy() -> relative SSI depth at colour resolution + a registered-sensor
// sample report -> tools/depth_ground.py (robust affine on ALL valid pixels, full-frame apply,
// Z16 encode) -> writeGroundedMcap() (McapWriter + verifyMcap + reopen check, the same discipline
// as recover-pose.mjs / model-node-service.writeVerifiedMcap).
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {APP, openRecording} from './weave.mjs';
import {runDepthCommand, runDepthStudy} from './depth-pipeline.mjs';
import {normalizeCoverage} from './depth-coverage.mjs';
import {depthLicenseFields, depthModel} from './depth-model-registry.mjs';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(path.join(APP, 'package.json'));
const {McapWriter} = require('@mcap/core');
const {verifyMcap} = await import(pathToFileURL(path.join(APP, 'lib/assembler.mjs')));

export const GROUNDED_DEPTH_TOPIC = '/arachnid/depth_grounded';
export const GROUNDED_INFO_TOPIC = '/arachnid/depth_grounded/camera_info';
const DEPTH_SCHEMA = 'arachnid.sensor.DepthImage';
const INFO_SCHEMA = 'arachnid.sensor.CameraInfo';
const DEPTH_SCALE_M = 0.001;
const MAX_PIXELS = 32e6;

const u64 = value => {
  const n = BigInt(value);
  if (n < 0n || n > 0xffffffffffffffffn) throw Error('MCAP clock must fit an unsigned u64');
  return n;
};

/** Resolve pinhole intrinsics for the grounded depth resolution from a recorded camera_info-like
 * object. Scales fx/fy/cx/cy when the calibration resolution differs from the frame resolution.
 * Calibration is never invented: an object with no fx/fy/cx/cy and no K is refused. */
export function groundedCameraInfo(camera, width, height) {
  if (!camera || typeof camera !== 'object') throw Error('Grounding needs the colour camera_info to build depth calibration');
  let {fx, fy, cx, cy} = camera;
  if ((fx == null || fy == null || cx == null || cy == null) && Array.isArray(camera.K) && camera.K.length === 9) {
    fx ??= camera.K[0]; fy ??= camera.K[4]; cx ??= camera.K[2]; cy ??= camera.K[5];
  }
  if (![fx, fy, cx, cy].every(v => Number.isFinite(v)) || fx <= 0 || fy <= 0) throw Error('Recorded camera_info has no usable pinhole intrinsics; calibration cannot be invented');
  const cw = Number.isFinite(camera.width) && camera.width > 0 ? camera.width : width;
  const ch = Number.isFinite(camera.height) && camera.height > 0 ? camera.height : height;
  const sx = width / cw, sy = height / ch;
  const scaled = {fx: fx * sx, fy: fy * sy, cx: cx * sx, cy: cy * sy};
  return {width, height, ...scaled,
    K: [scaled.fx, 0, scaled.cx, 0, scaled.fy, scaled.cy, 0, 0, 1],
    distortion_model: 'none', D: [0, 0, 0, 0, 0]};
}

/** Write and verify the grounded-depth MCAP. `frames` are the depth_ground.py per-frame records
 * (each with an absolute `z16File`, width/height and exact source clocks). Returns
 * {out, signature?, verified, depthTopic, infoTopic}. */
export async function writeGroundedMcap(outFile, {frames, camera, signal, fileSignature, aggression = null, model = null, metricCorrection = null} = {}) {
  // Every grounded MCAP names its model, pins and licence; research-only weights are flagged.
  const profile = model ? depthModel(model) : null, lic = model ? depthLicenseFields(model) : {};
  const modelMeta = model ? [['model', model], ['modelMetric', String(!!profile?.metric)], ['license', lic.license || ''],
    ...(lic.researchOnly ? [['researchOnly', 'true'], ['licenseNotice', lic.licenseNotice]] : []),
    ...(metricCorrection ? [['metricCorrection', JSON.stringify(metricCorrection)]] : [])] : [];
  if (!Array.isArray(frames) || !frames.length) throw Error('No grounded frames to write');
  const first = frames[0];
  const info = groundedCameraInfo(camera, first.width, first.height);
  const ordered = [...frames].sort((a, b) => (u64(a.logTimeNs) < u64(b.logTimeNs) ? -1 : u64(a.logTimeNs) > u64(b.logTimeNs) ? 1 : 0));
  const temporary = outFile + '.part';
  let fd = fs.openSync(temporary, 'wx'), position = 0n;
  try {
    const writer = new McapWriter({writable: {position: () => position, write: async data => {
      signal?.throwIfAborted();
      let offset = 0;
      while (offset < data.length) { const n = fs.writeSync(fd, data, offset, data.length - offset, Number(position)); if (!n) throw Error('MCAP write made no progress'); offset += n; position += BigInt(n); }
    }}, useStatistics: true, useChunks: true, useChunkIndex: true, useMessageIndex: true, useSummaryOffsets: true, chunkSize: 4 * 1024 * 1024});
    await writer.start({profile: 'arachnid', library: 'splat-studio/depth-ground'});
    const infoSchema = await writer.registerSchema({name: INFO_SCHEMA, encoding: 'jsonschema', data: Buffer.from(JSON.stringify({type: 'object', required: ['width', 'height', 'fx', 'fy', 'cx', 'cy']}))});
    const depthSchema = await writer.registerSchema({name: DEPTH_SCHEMA, encoding: 'jsonschema', data: Buffer.from(JSON.stringify({type: 'object', required: ['width', 'height', 'encoding', 'data', 'step', 'depth_scale_m']}))});
    const infoChannel = await writer.registerChannel({topic: GROUNDED_INFO_TOPIC, schemaId: infoSchema, messageEncoding: 'json', metadata: new Map([['distortion_model', 'none']])});
    const depthChannel = await writer.registerChannel({topic: GROUNDED_DEPTH_TOPIC, schemaId: depthSchema, messageEncoding: 'json',
      metadata: new Map([['depth_scale_m', String(DEPTH_SCALE_M)], ['grounding', 'per-frame robust affine vs recorded metric depth topic'], ['metric', 'true'],
        ...(aggression == null ? [] : [['depth_enhance_aggression', String(aggression)]]),
        ...(lic.license ? [['license', lic.license]] : []), ...(lic.researchOnly ? [['researchOnly', 'true']] : [])])});
    // One CameraInfo at the first frame's clock; the calibration is constant for the stream.
    await writer.addMessage({channelId: infoChannel, sequence: 0, logTime: u64(first.logTimeNs), publishTime: u64(first.publishTimeNs ?? first.logTimeNs),
      data: Buffer.from(JSON.stringify(info))});
    for (const frame of ordered) {
      signal?.throwIfAborted();
      if (!Number.isSafeInteger(frame.width) || !Number.isSafeInteger(frame.height) || frame.width < 1 || frame.height < 1 || frame.width * frame.height > MAX_PIXELS) throw Error('Grounded frame has invalid dimensions');
      const z16 = fs.readFileSync(frame.z16File);
      if (z16.length !== frame.width * frame.height * 2) throw Error(`Grounded Z16 byte count differs from ${frame.width}x${frame.height}`);
      const payload = {width: frame.width, height: frame.height, encoding: 'mono16', is_bigendian: 0, isBigEndian: false,
        step: frame.width * 2, depth_scale_m: DEPTH_SCALE_M, depthScaleM: DEPTH_SCALE_M, metric: true, units: 'meters',
        timestamp_ns: String(frame.timestamp_ns ?? frame.logTimeNs), data: z16.toString('base64'),
        source: {topic: frame.sourceTopic || null, name: frame.name, fit: frame.fit || null, ...(model ? {model, ...lic} : {})}};
      await writer.addMessage({channelId: depthChannel, sequence: Number(frame.sequence ?? 0) >>> 0,
        logTime: u64(frame.logTimeNs), publishTime: u64(frame.publishTimeNs ?? frame.logTimeNs), data: Buffer.from(JSON.stringify(payload))});
    }
    await writer.addMetadata({name: 'arachnid.depth_grounded.provenance', metadata: new Map([
      ['depthTopic', GROUNDED_DEPTH_TOPIC], ['cameraInfoTopic', GROUNDED_INFO_TOPIC],
      ['metricAnchor', 'recorded sensor depth topic (LiDAR/D455)'],
      ['applied', (profile?.metric ? 'metric model depth * bounded smoothed scale correction' : 'metric = relative*a + b over the full dense Depth-Anything frame') + (aggression == null ? '' : `; Depth Enhance: sensor-valid pixels lerp(sensor, grounded, ${aggression}), sensor holes = grounded model depth`)],
      ['depth_scale_m', String(DEPTH_SCALE_M)], ...(aggression == null ? [] : [['depthEnhanceAggression', String(aggression)]]), ...modelMeta])});
    await writer.end();
    fs.closeSync(fd); fd = undefined;
    signal?.throwIfAborted();
    const verified = await verifyMcap(temporary, {expect: [{topic: GROUNDED_DEPTH_TOPIC, count: ordered.length}, {topic: GROUNDED_INFO_TOPIC, count: 1}]});
    if (!verified.ok) throw Error('Grounded MCAP indexed verification failed: ' + verified.issues.join('; '));
    // Reopen and confirm the channels/schemas are exactly what the SLAM previewer expects.
    const opened = await openRecording(temporary);
    try {
      const channels = [...opened.reader.channelsById.values()];
      const depthCh = channels.find(c => c.topic === GROUNDED_DEPTH_TOPIC);
      const infoCh = channels.find(c => c.topic === GROUNDED_INFO_TOPIC);
      if (!depthCh || !infoCh) throw Error('Reopened grounded MCAP is missing the depth or camera_info channel');
      if (opened.reader.schemasById.get(depthCh.schemaId)?.name !== DEPTH_SCHEMA || opened.reader.schemasById.get(infoCh.schemaId)?.name !== INFO_SCHEMA) throw Error('Reopened grounded MCAP schemas differ from the grounded contract');
    } finally { await opened.close(); }
    fs.renameSync(temporary, outFile);
    return {out: outFile, verified: {ok: true, frameCount: ordered.length, chunkCount: verified.chunkCount, indexedReopen: true},
      depthTopic: GROUNDED_DEPTH_TOPIC, infoTopic: GROUNDED_INFO_TOPIC, ...(fileSignature ? {signature: fileSignature(outFile)} : {})};
  } finally {
    if (fd !== undefined) fs.closeSync(fd);
    fs.rmSync(temporary, {force: true});
  }
}

/** Run the full grounding producer for one capture + colour topic. Produces a study (Depth
 * Anything relative depth + registered sensor sample report), grounds each frame against the
 * sensor, and writes the verified /arachnid/depth_grounded MCAP.
 *
 * Returns recoverPose-shaped {out, frames, depthTopic, infoTopic, verified, provenance, report}. */
/** Depth Enhance aggression: null (plain grounding) or a number in [0, 1]. */
export function depthEnhanceAggression(value) {
  if (value == null || value === '') return null;
  const n = Number(value);
  if (!Number.isFinite(n) || n < 0 || n > 1) throw Error('Depth Enhance aggression must be from 0 to 1');
  return n;
}

// studyCache {dir}: keep the Depth Anything study per (capture, topics, model, frames) so a
// Depth Enhance re-run that only changes aggression skips the model and redoes the fusion.
function cachedStudy(dir) {
  try {
    if (!dir || !fs.existsSync(path.join(dir, 'prediction', 'report.json')) || !fs.existsSync(path.join(dir, 'inputs', 'inputs.json'))) return null;
    return JSON.parse(fs.readFileSync(path.join(dir, 'study.json'), 'utf8'));
  } catch { return null; }
}
function storeStudy(dir, studyDir, study) {
  const tmp = `${dir}.tmp-${process.pid}-${Date.now()}`;
  try {
    fs.mkdirSync(path.dirname(dir), {recursive: true});
    fs.cpSync(path.join(studyDir, 'prediction'), path.join(tmp, 'prediction'), {recursive: true});
    fs.cpSync(path.join(studyDir, 'inputs'), path.join(tmp, 'inputs'), {recursive: true});
    fs.writeFileSync(path.join(tmp, 'study.json'), JSON.stringify(study));
    fs.rmSync(dir, {recursive: true, force: true});
    fs.renameSync(tmp, dir);
  } catch (error) { fs.rmSync(tmp, {recursive: true, force: true}); console.error('Depth study cache not written:', error.message); }
}

export async function runDepthGround({capture, topic, depthTopic, outDir, model = 'da3-small', maxFrames = 8, coverage = null, maxDeltaMs = 30, aggression = null, acknowledged = false,
  studyCache = null, signal, onProgress = () => {}, env = process.env,
  pythonPath = process.env.SPLAT_STUDIO_DEPTH_ANYTHING_PYTHON || path.join(os.homedir(), '.venvs', 'depth-anything', 'bin', 'python'),
  runStudy = runDepthStudy, command = runDepthCommand} = {}) {
  if (!capture || !['mcap', 'bag'].includes(capture.kind)) throw Error('Grounding needs an MCAP or rosbag recording with a registered metric depth topic');
  aggression = depthEnhanceAggression(aggression);
  // Dense coverage (every Nth frame, optional window, capped) feeds SLAM; sampled = the quick check.
  const cover = normalizeCoverage(coverage, {legacyMaxFrames: maxFrames});
  if (fs.existsSync(outDir)) throw Error('Grounding output already exists');
  fs.mkdirSync(outDir, {recursive: true});

  let studyDir = path.join(outDir, 'study');
  let study = cachedStudy(studyCache?.dir);
  if (study) {
    studyDir = studyCache.dir;
    onProgress({stage: 'Reusing Depth Anything result for these frames'});
  } else {
    const info = depthModel(model);
    onProgress({stage: `${info?.name || model} · ${info?.metric ? 'metric' : 'relative'} depth at colour resolution${info?.researchOnly ? ' · research use only' : ''}`});
    study = await runStudy({capture, topic, depthTopic, outDir: studyDir, model, maxFrames, coverage: cover, maxDeltaMs, acknowledged, signal, onProgress});
    signal?.throwIfAborted();
    if (studyCache?.dir && study?.inputs?.registration?.registered) storeStudy(studyCache.dir, studyDir, study);
  }
  const sampleReport = path.join(studyDir, 'inputs', 'inputs.json');
  const predictionDir = path.join(studyDir, 'prediction');
  if (!fs.existsSync(sampleReport) || !fs.existsSync(path.join(predictionDir, 'report.json'))) throw Error('Depth study did not produce a prediction and sample report');
  if (!study?.inputs?.registration?.registered) {
    const why = study?.depthSync?.reason || study?.inputs?.registration?.reason;
    throw Error('This recording has no registered metric depth (LiDAR/D455). Grounding requires a sensor depth topic registered to the colour camera' + (why ? ` (${why})` : '; use a rig bag or mcap with a registered depth topic') + '.');
  }

  onProgress({stage: aggression == null ? 'Grounding relative depth against recorded metric depth' : `Depth Enhance · grounding + sensor fusion (aggression ${aggression})`});
  const groundDir = path.join(outDir, 'grounded');
  await command(pythonPath, [path.join(ROOT, 'tools', 'depth_ground.py'), '--sample-report', sampleReport, '--prediction', predictionDir, '--out', groundDir,
    ...(aggression == null ? [] : ['--aggression', String(aggression)])],
    // ~1 s per 1280x720 frame for the robust fit + fusion; dense runs get a proportional budget.
    {cwd: ROOT, env, signal, onProgress, timeoutMs: Math.max(10 * 60 * 1000, (study?.inputs?.counts?.sampled || study?.counts?.sampled || 0) * 4000)});
  signal?.throwIfAborted();

  const report = JSON.parse(fs.readFileSync(path.join(groundDir, 'report.json'), 'utf8'));
  if (!Array.isArray(report.frames) || !report.frames.length) throw Error('Grounding produced no frames');
  const frames = report.frames.map(f => ({...f, z16File: path.join(groundDir, f.z16Path), sourceTopic: topic}));

  onProgress({stage: 'Writing and verifying grounded metric-depth MCAP'});
  const mcapOut = path.join(outDir, 'depth_grounded.mcap');
  const written = await writeGroundedMcap(mcapOut, {frames, camera: report.camera, signal, aggression, model, metricCorrection: report.metricCorrection || null});
  return {out: written.out, frames: frames.length, depthTopic: written.depthTopic, infoTopic: written.infoTopic,
    verified: written.verified, report, counts: study.counts || null, depthSync: study.depthSync || null,
    provenance: {captureId: capture.id, name: capture.name, topic, depthTopic: study.provenance?.depthTopic ?? depthTopic ?? null, model, maxFrames, coverage: cover, maxDeltaMs,
      metricAnchor: 'recorded sensor depth topic', pose_source: null, scale_source: 'sensor-depth', aggression,
      modelMetric: !!depthModel(model)?.metric, metricCorrection: report.metricCorrection || null, ...depthLicenseFields(model)}};
}
