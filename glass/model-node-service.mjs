import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash, randomUUID} from 'node:crypto';
import {createRequire} from 'node:module';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {PNG} from 'pngjs';
import {APP, openRecording} from './weave.mjs';
import {fileSignature, sameFileSignature} from './server-history.mjs';
import {DEPTH_MODELS, DEPTH_MODEL_PROFILES, packedImage, readImageDimensions, readValidatedPng, runDepthCommand} from './depth-pipeline.mjs';
import {
  modelNodeError as fail, digestBytes, captureRevision, sameCaptureRevision,
  openModelRecording, modelNodeWindow, inModelNodeWindow, createModelNodeReplacementResolver,
} from './model-node-weave.mjs';
import {thermalJobReport} from './thermal-sidecar.mjs';
import {normalizeTiling} from './model-node-state.js';
import {TARGET as REMOTE_TARGET, selectionFor, alignToProxy} from './model-node-remote.mjs';
import {rfdetrPython} from './rfdetr-interpreters.mjs';
import {depthModel, depthLicenseFields, depthNodeRuntime} from './depth-model-registry.mjs';
import {readTopicCameraInfo} from './depth-node-camera.mjs';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const TOOL = path.join(ROOT, 'tools/model_node_runtime.py');
const require = createRequire(path.join(APP, 'package.json'));
const {McapWriter} = require('@mcap/core');
const {verifyMcap} = await import(pathToFileURL(path.join(APP, 'lib/assembler.mjs')));
const UUID = /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/i;
const MAX_ARTIFACT_BYTES = 256 * 1024 ** 2, MAX_JSON_BYTES = 64 * 1024 ** 2;
const now = () => new Date().toISOString();
const clone = value => structuredClone(value);
const has = (value, key) => Object.hasOwn(value, key);

function finiteJson(value, label = 'Runtime JSON') {
  const stack = [value];
  while (stack.length) {
    const item = stack.pop();
    if (typeof item === 'number' && !Number.isFinite(item)) throw fail(`${label} contains a nonfinite number`);
    if (item && typeof item === 'object') for (const child of Object.values(item)) stack.push(child);
  }
  return value;
}
function readJson(file) {
  if (fs.statSync(file).size > MAX_JSON_BYTES) throw fail('Model-node JSON exceeds the bounded report size');
  return finiteJson(JSON.parse(fs.readFileSync(file, 'utf8')));
}
function writeJson(file, value) {
  fs.writeFileSync(file + '.tmp', JSON.stringify(value, null, 2), {mode: 0o600});
  fs.renameSync(file + '.tmp', file);
}
function specFrom(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) throw fail('Expected a model-node request', 400);
  const string = (value, label) => {
    if (typeof value !== 'string' || !value || value.length > 1000 || /[\x00-\x1f]/.test(value)) throw fail(`Invalid ${label}`, 400);
    return value;
  };
  const spec = {captureId: string(raw.captureId, 'capture ID'), topic: string(raw.topic, 'topic'),
    adapter: raw.adapter ?? 'auto', modelId: string(raw.modelId, 'model ID'), output: raw.output ?? 'overlay',
    outputTopic: raw.outputTopic ?? '/model' + raw.topic, confidence: raw.confidence ?? 0.25, imgsz: raw.imgsz ?? 512,
    stride: raw.stride ?? 1, startSec: raw.startSec ?? 0, durationSec: raw.durationSec ?? 0, maxFrames: raw.maxFrames ?? 0,
    device: raw.device ?? 'auto', onnx: clone(raw.onnx ?? {})};
  if (!spec.topic.startsWith('/') || !/^\/[A-Za-z0-9_/-]+$/.test(string(spec.outputTopic, 'output topic'))) throw fail('Output topic must be an absolute topic containing letters, numbers, underscores, slashes or hyphens', 400);
  if (!['auto', 'depth-anything', 'onnx', 'rfdetr'].includes(spec.adapter) || !['overlay', 'labels', 'confidence', 'depth', 'json'].includes(spec.output) || !['auto', 'cpu', 'mps'].includes(spec.device)) throw fail('Unsupported adapter, output or device', 400);
  if (typeof spec.confidence !== 'number' || !Number.isFinite(spec.confidence) || spec.confidence < 0 || spec.confidence > 1) throw fail('Confidence must be between zero and one', 400);
  if (!Number.isSafeInteger(spec.imgsz) || spec.imgsz < 32 || spec.imgsz > 2048 || !Number.isSafeInteger(spec.stride) || spec.stride < 1 || !Number.isSafeInteger(spec.maxFrames) || spec.maxFrames < 0) throw fail('Invalid image size, stride or frame limit (zero means the whole topic)', 400);
  modelNodeWindow('0', spec.startSec, spec.durationSec);
  if (!spec.onnx || typeof spec.onnx !== 'object' || Array.isArray(spec.onnx) || JSON.stringify(spec.onnx).length > 64 * 1024) throw fail('Invalid ONNX settings', 400);
  finiteJson(spec.onnx, 'ONNX settings');
  if (raw.nodeId != null) {
    if (typeof raw.nodeId !== 'string' || !UUID.test(raw.nodeId)) throw fail('nodeId must be a UUID', 400);
    spec.nodeId = raw.nodeId;
  }
  if (raw.frameIndex != null) {
    if (!Number.isSafeInteger(raw.frameIndex) || raw.frameIndex < 0 || spec.maxFrames !== 1) throw fail('frameIndex must be an exact source ordinal with maxFrames=1', 400);
    spec.frameIndex = raw.frameIndex;
  }
  const tiled = normalizeTiling(raw.tiling ?? null);
  if (tiled.error) throw fail(tiled.error, 400);
  spec.tiling = tiled.tiling;
  if (spec.tiling && spec.adapter === 'depth-anything') throw fail('Tiling applies to detection and segmentation models, not Depth Anything', 400);
  spec.target = raw.target ?? 'local';
  if (!['local', REMOTE_TARGET.id].includes(spec.target)) throw fail('Unsupported run target', 400);
  if (spec.target === REMOTE_TARGET.id) spec.device = 'auto'; // the RTX 2080 host runs CUDA; this computer's device choice does not apply
  return spec;
}

function modelRevision(models, id, adapter = 'auto') {
  const profile = has(DEPTH_MODEL_PROFILES, id) ? DEPTH_MODEL_PROFILES[id] : null;
  if (profile && adapter !== 'onnx') return {id, name: DEPTH_MODELS.find(m => m.id === id)?.name || id, builtin: true,
    profile: clone(profile), path: null, bytes: null, mtime: profile.modelRevision,
    fileSignature: `${profile.modelRepository}@${profile.modelRevision}:${profile.checkpointSha256}:${profile.codeRevision}`,
    sha256: profile.checkpointSha256, probe: {framework: profile.producer, architecture: id}};
  if (adapter === 'depth-anything') throw fail(`Choose a pinned built-in Depth Anything model (${Object.keys(DEPTH_MODEL_PROFILES).join(', ')})`, 400);
  const entry = models.resolveFile(id);
  if (!entry || typeof entry.path !== 'string' || (entry.id != null && entry.id !== id)) throw fail('Model registry returned a different model', 409);
  const real = fs.realpathSync(entry.path), stat = fs.statSync(real);
  if (!stat.isFile() || !stat.size) throw fail('Model weights must be a nonempty regular file');
  return {id, name: entry.name || path.basename(real), path: real, bytes: stat.size, mtime: entry.mtime ?? stat.mtimeMs,
    fileSignature: fileSignature(real), probe: clone(entry.probe || {})};
}
function sameModel(a, b) {
  return a?.id === b?.id && a?.path === b?.path && a?.bytes === b?.bytes && a?.mtime === b?.mtime && sameFileSignature(a?.fileSignature, b?.fileSignature);
}
async function hashFile(file, signal) {
  signal?.throwIfAborted();
  const hash = createHash('sha256');
  for await (const bytes of fs.createReadStream(file, {signal})) hash.update(bytes);
  return hash.digest('hex');
}
function safePath(dir, relative) {
  if (typeof relative !== 'string' || !relative || relative.length > 2000 || path.isAbsolute(relative) || /[\\\x00-\x1f]/.test(relative) || relative.split('/').some(p => !p || p === '.' || p === '..')) throw fail('Invalid artifact path', 400);
  const root = fs.realpathSync(dir), candidate = path.resolve(dir, relative), real = fs.realpathSync(candidate);
  if (!real.startsWith(root + path.sep) || !fs.statSync(real).isFile()) throw fail('Artifact escapes the model-node run', 403);
  return real;
}
function fileBytes(dir, relative, limit = MAX_ARTIFACT_BYTES) {
  const file = safePath(dir, relative), stat = fs.statSync(file);
  if (!stat.size || stat.size > limit) throw fail(`Artifact is empty or too large: ${relative}`);
  return {file, bytes: fs.readFileSync(file)};
}
function pngShape(bytes) {
  const header = readValidatedPng(bytes);
  const decoded = PNG.sync.read(bytes, {checkCRC: true});
  if (decoded.width !== header.width || decoded.height !== header.height) throw fail('PNG decoded dimensions disagree');
  return header;
}
function sameShape(a, b, label) {
  if (!Number.isSafeInteger(a?.width) || !Number.isSafeInteger(a?.height) || a.width !== b.width || a.height !== b.height) throw fail(`${label} dimensions differ from the native source image`);
}
const artifactUrl = (id, relative) => `/api/model-nodes/runs/${id}/artifact?path=${relative.split('/').map(encodeURIComponent).join('/')}`;
function publicJob(job) {
  const {_proof, ...value} = job;
  return clone(value);
}

function runtimeGate(dir, runtime, inputs, spec, revision) {
  if (runtime?.schema !== 'arachnid.model-node/v1' || !runtime.model || typeof runtime.model !== 'object' || Array.isArray(runtime.model)) throw fail('Runtime result does not implement arachnid.model-node/v1');
  const declared = runtime.model;
  for (const field of ['framework', 'task', 'architecture', 'device']) if (typeof declared[field] !== 'string' || !declared[field]) throw fail(`Runtime model is missing ${field}`);
  if (declared.classes == null || typeof declared.classes !== 'object') throw fail('Runtime must describe its model classes');
  for (const field of ['modelId', 'id']) if (declared[field] != null && declared[field] !== spec.modelId) throw fail('Runtime reported a different model ID');
  for (const field of ['sha256', 'weightsSha256', 'checkpointSha256']) if (declared[field] != null && declared[field] !== revision.sha256) throw fail('Runtime model revision hash differs from the selected weights');
  if (revision.builtin) {
    const reported = declared.checkpointSha256 ?? declared.runtime?.checkpointSha256;
    if (reported !== revision.sha256) throw fail('Built-in depth runtime must report the exact pinned checkpoint SHA256');
    if (declared.runtime?.checkpointSha256 != null && declared.runtime.checkpointSha256 !== revision.sha256) throw fail('Built-in depth runtime checkpoint hash differs from the pinned profile');
    for (const field of ['modelRepository', 'modelRevision', 'codeRevision']) if (declared[field] !== revision.profile[field]) throw fail(`Built-in depth runtime ${field} differs from the pinned profile`);
    if (declared.framework !== revision.profile.producer || declared.architecture !== spec.modelId) throw fail('Built-in depth runtime architecture differs from the pinned profile');
  }
  if (spec.device !== 'auto' && declared.device !== spec.device) throw fail('Runtime did not use the requested device');
  const output = runtime.output;
  const kinds = {overlay: ['image', 'overlay'], labels: ['labels'], confidence: ['confidence'], depth: ['depth'], json: ['json', 'prediction']};
  if (!output || !kinds[spec.output].includes(output.kind) || !has(output, 'units') || (output.units !== null && typeof output.units !== 'string') || typeof output.metric !== 'boolean') throw fail('Runtime output representation does not match the request');
  if (spec.output === 'depth') {
    // Metric profiles (DA3-Metric, Depth Pro 2) must report metres; relative profiles must not.
    const metric = !!(revision.builtin && depthModel(spec.modelId)?.metric);
    if (output.encoding !== '32FC1' || output.metric !== metric || output.units !== (metric ? 'metres' : 'relative')) throw fail(`Depth must be native float32LE 32FC1, ${metric ? 'metres, metric=true' : 'relative, metric=false'}`);
    if (revision.builtin && declared.license !== undefined && declared.license !== revision.profile.license) throw fail('Built-in depth runtime licence differs from the pinned profile');
    if (revision.builtin && depthModel(spec.modelId)?.researchOnly && (declared.researchOnly !== true || declared.license !== revision.profile.license)) throw fail('Research-only depth runtime lost its licence flag');
  } else if (output.encoding !== (spec.output === 'json' ? 'json' : 'png')) throw fail('Runtime output has an unsupported encoding');
  if (!Array.isArray(runtime.frames) || runtime.frames.length !== inputs.length || !inputs.length) throw fail('Runtime output frame count differs from the selected source frames; missing frames are not allowed');
  const rows = new Map(), paths = new Set(), validated = [];
  for (const row of runtime.frames) {
    if (!row || typeof row.key !== 'string' || rows.has(row.key)) throw fail('Runtime returned duplicate or invalid frame keys');
    rows.set(row.key, row);
  }
  const model = {...clone(declared), id: spec.modelId, modelId: spec.modelId, sha256: revision.sha256,
    bytes: revision.bytes, mtime: revision.mtime, fileSignature: revision.fileSignature};
  for (const input of inputs) {
    const row = rows.get(input.key);
    if (!row) throw fail(`Runtime is missing source frame key ${input.key}`);
    sameShape(row, input, 'Runtime frame');
    if (row.report?.sourceSha256 != null && row.report.sourceSha256 !== input.sha256) throw fail('Runtime source image hash differs from the extracted input');
    if (row.report?.sourceDimensions != null) sameShape(row.report.sourceDimensions, input, 'Runtime source');
    const ext = spec.output === 'depth' ? '.bin' : spec.output === 'json' ? '.json' : '.png';
    if (typeof row.data !== 'string' || path.extname(row.data) !== ext || typeof row.preview !== 'string' || path.extname(row.preview) !== '.png') throw fail('Runtime frame must name its data file and PNG preview');
    const dataRel = 'prediction/' + row.data, previewRel = 'prediction/' + row.preview;
    // Every ordinal has its own output and preview. Aliasing one prediction to
    // many source records must not masquerade as full inference coverage.
    for (const relative of [dataRel, previewRel]) {
      const real = safePath(dir, relative);
      if (paths.has(real)) throw fail('Runtime reuses an output path for multiple frame artifacts');
      paths.add(real);
    }
    const {bytes} = fileBytes(dir, dataRel), preview = fileBytes(dir, previewRel).bytes;
    if (!/^[a-f0-9]{64}$/.test(row.sha256 || '') || digestBytes(bytes) !== row.sha256) throw fail(`Runtime data hash mismatch for ${input.key}`);
    sameShape(pngShape(preview), input, 'Runtime preview');
    for (const declaredHash of [row.previewSha256, row.report?.previewSha256]) if (declaredHash != null && digestBytes(preview) !== declaredHash) throw fail('Runtime preview hash mismatch');
    let step = 0;
    if (spec.output === 'depth') {
      step = input.width * 4;
      if (bytes.length !== step * input.height) throw fail('Depth float32LE byte count differs from native image dimensions');
      for (let offset = 0; offset < bytes.length; offset += 4) if (!Number.isFinite(bytes.readFloatLE(offset))) throw fail('Depth contains nonfinite float32 values');
    } else if (spec.output === 'json') {
      if (bytes.length > MAX_JSON_BYTES) throw fail('Prediction JSON is too large');
      const prediction = finiteJson(JSON.parse(bytes.toString('utf8')), 'Prediction');
      if (!prediction || typeof prediction !== 'object') throw fail('Prediction must be a JSON object or array');
    } else {
      const shape = pngShape(bytes); sameShape(shape, input, 'Runtime PNG');
      if (['labels', 'confidence'].includes(spec.output) && (shape.colorType !== 0 || ![8, 16].includes(shape.bitDepth))) throw fail('Labels and confidence must be grayscale 8/16-bit PNGs');
    }
    const report = clone(row.report ?? {});
    if (JSON.stringify(report).length > 256 * 1024) throw fail('Per-frame runtime report is too large; store prediction data in its artifact');
    const sidecars = [];
    if (report.assets != null) {
      if (typeof report.assets !== 'object' || Array.isArray(report.assets)) throw fail('Runtime sidecar assets must be a map');
      for (const asset of Object.values(report.assets)) {
        if (!asset || typeof asset.data !== 'string' || !['png', '32FC1'].includes(asset.encoding) || !/^[a-f0-9]{64}$/.test(asset.sha256 || '')) throw fail('Runtime sidecar asset needs a path, encoding and hash');
        const relative = 'prediction/' + asset.data, bytes = fileBytes(dir, relative).bytes;
        if (digestBytes(bytes) !== asset.sha256) throw fail('Runtime sidecar hash mismatch');
        if (asset.encoding === 'png') sameShape(pngShape(bytes), input, 'Runtime sidecar');
        else {
          if (asset.byteOrder !== 'little' || asset.metric !== !!(revision.builtin && asset === report.assets.depth && depthModel(spec.modelId)?.metric) || JSON.stringify(asset.shape) !== JSON.stringify([input.height, input.width]) || bytes.length !== input.width * input.height * 4) throw fail('Runtime float sidecar is not native float32LE');
          for (let offset = 0; offset < bytes.length; offset += 4) if (!Number.isFinite(bytes.readFloatLE(offset))) throw fail('Runtime sidecar contains nonfinite floats');
        }
        sidecars.push({relative, sha256: asset.sha256});
      }
    }
    validated.push({...input, data: dataRel, preview: previewRel, dataSha256: row.sha256,
      previewSha256: digestBytes(preview), step, report, sidecars});
  }
  return {model, output: clone(output), frames: validated};
}

function payloadFor(frame, job, model, output, bytes) {
  return {width: frame.width, height: frame.height, encoding: output.encoding, data: bytes.toString('base64'), step: frame.step,
    representation: job.request.output, units: output.units, metric: output.metric,
    ...(job.request.output === 'depth' ? {isBigEndian: false, is_bigendian: 0} : {}), model,
    ...(job._proof.weights?.builtin ? depthLicenseFields(job.request.modelId) : {}),
    source: {captureId: job.request.captureId, topic: job.request.topic, sourceOrdinal: frame.sourceOrdinal,
      channelId: frame.channelId, timestampNs: frame.timestampNs, logTime: frame.logTime, publishTime: frame.publishTime,
      sequence: frame.sequence, sourcePayloadSha256: frame.sourcePayloadSha256, inputSha256: frame.sha256,
      fileSignature: job._proof.capture.fileSignature,
      // Run on max: the frame came from the full-res scan on the RTX 2080 host, not from captureId.
      ...(job._proof.remote && job._proof.remote.source?.kind !== 'bundle' ? {origin: 'full-res', fullRes: {key: job._proof.remote.source?.key ?? null, name: job._proof.remote.source?.name ?? null,
        sha256: job._proof.remote.source?.sha256 ?? null, target: job._proof.remote.target}} : {})}};
}

async function writeVerifiedMcap(dir, job, validated, signal) {
  const out = path.join(dir, 'output.mcap'), temporary = out + '.part';
  let fd, position = 0n;
  const frames = validated.frames;
  try {
    fd = fs.openSync(temporary, 'wx', 0o600);
    const writer = new McapWriter({writable: {position: () => position, write: async bytes => {
      signal.throwIfAborted();
      let offset = 0;
      while (offset < bytes.length) { const n = fs.writeSync(fd, bytes, offset, bytes.length - offset, Number(position)); if (!n) throw fail('MCAP write made no progress'); offset += n; position += BigInt(n); }
    }}, useStatistics: true, useChunks: true, useChunkIndex: true, useMessageIndex: true, useSummaryOffsets: true, chunkSize: 4 * 1024 * 1024});
    await writer.start({profile: 'arachnid', library: 'splat-studio/model-node'});
    const schemaName = job.request.output === 'json' ? 'arachnid.model.Prediction' : 'arachnid.model.Image';
    const schemaId = await writer.registerSchema({name: schemaName, encoding: 'jsonschema', data: Buffer.from(JSON.stringify({type: 'object', required: ['width', 'height', 'encoding', 'data', 'step', 'representation', 'units', 'metric', 'model', 'source']}))});
    const channelId = await writer.registerChannel({topic: job.request.outputTopic, schemaId, messageEncoding: 'json', metadata: new Map([['modelNodeRunId', job.id], ['sourceTopic', job.request.topic], ['sourceCaptureId', job.request.captureId]])});
    for (const frame of frames) {
      signal.throwIfAborted();
      const bytes = fileBytes(dir, frame.data).bytes;
      if (digestBytes(bytes) !== frame.dataSha256) throw fail('Prediction changed after runtime validation');
      const payload = Buffer.from(JSON.stringify(payloadFor(frame, job, validated.model, validated.output, bytes)));
      frame.payloadSha256 = digestBytes(payload);
      await writer.addMessage({channelId, sequence: frame.sequence, logTime: BigInt(frame.logTime), publishTime: BigInt(frame.publishTime), data: payload});
    }
    await writer.addMetadata({name: 'arachnid.model-node.provenance', metadata: new Map([['runId', job.id], ['captureId', job.request.captureId], ['sourceTopic', job.request.topic], ['modelSha256', validated.model.sha256], ['clock', 'Original logTime, publishTime and sequence; sourceOrdinal disambiguates duplicate timestamps'],
      ['tiling', JSON.stringify(job.request.tiling ?? null)], ['target', job.request.target || 'local'],
      // Built-in depth profiles: model, metric/relative, licence (research-only weights flagged) and focal source.
      ...(job._proof.weights?.builtin ? Object.entries({model: job.request.modelId, metric: String(!!depthModel(job.request.modelId)?.metric),
        modelRepository: job._proof.weights.profile?.modelRepository, modelRevision: job._proof.weights.profile?.modelRevision,
        checkpointSha256: job._proof.weights.profile?.checkpointSha256, focalSource: validated.model.focalSource ?? null,
        ...depthLicenseFields(job.request.modelId)}).filter(([, v]) => v != null).map(([k, v]) => [k, String(v)]) : []),
      ...(job._proof.remote ? [['fullResSource', JSON.stringify(job._proof.remote.source ?? null)], ['runtime', JSON.stringify(job._proof.remote.runtime ?? null)]] : [])])});
    await writer.end(); fs.closeSync(fd); fd = undefined;
    signal.throwIfAborted();
    const beforeVerification = fileSignature(temporary);
    const verified = await verifyMcap(temporary, {expect: [{topic: job.request.outputTopic, count: frames.length}]});
    if (!verified.ok) throw fail('MCAP indexed verification failed: ' + verified.issues.join('; '));
    const opened = await openRecording(temporary);
    let count = 0;
    try {
      const channels = [...opened.reader.channelsById.values()];
      if (channels.length !== 1 || channels[0].topic !== job.request.outputTopic || channels[0].messageEncoding !== 'json' || opened.reader.schemasById.get(channels[0].schemaId)?.name !== schemaName) throw fail('Reopened MCAP channel/schema differs from the requested model output');
      for await (const message of opened.reader.readMessages()) {
        signal.throwIfAborted();
        const frame = frames[count++];
        if (!frame || message.logTime !== BigInt(frame.logTime) || message.publishTime !== BigInt(frame.publishTime) || message.sequence !== frame.sequence || digestBytes(message.data) !== frame.payloadSha256) throw fail('Reopened MCAP payload hash or exact source clocks differ from the validated output');
        const payload = JSON.parse(Buffer.from(message.data).toString('utf8'));
        if (payload.source.sourceOrdinal !== frame.sourceOrdinal || digestBytes(Buffer.from(payload.data, 'base64')) !== frame.dataSha256) throw fail('Reopened MCAP frame identity/data hash differs');
      }
      if (count !== frames.length) throw fail('Reopened MCAP is missing validated frames');
    } finally { await opened.close(); }
    signal.throwIfAborted();
    if (!sameFileSignature(fileSignature(temporary), beforeVerification)) throw fail('MCAP changed while it was being verified');
    fs.renameSync(temporary, out);
    // verifyMcap includes rounded UI clocks. Report authoritative decimal clocks
    // separately and retain only its structural/count verdict here.
    return {out, signature: fileSignature(out), verified: {ok: true, frameCount: count, chunkCount: verified.chunkCount,
      exactClocks: true, payloadHashes: true, indexedReopen: true}};
  } finally {
    if (fd !== undefined) fs.closeSync(fd);
    fs.rmSync(temporary, {force: true});
  }
}

/** `run(bin,args,options)` is the runDepthCommand contract. All inference inputs
 * are decoded from the indexed recording; no browser image is accepted. */
// requireResearchAck(modelId) must return the workspace acknowledgement or throw (default: always refuse).
export function createModelNodeService({workRoot, models, getCapture, registerOutput, env = process.env, run = runDepthCommand, remote = null,
  requireResearchAck = id => { throw fail(`${id} is research use only; this Studio has no acknowledgement store`, 428); }}) {
  if (!path.isAbsolute(workRoot) || typeof models?.resolveFile !== 'function' || typeof getCapture !== 'function' || typeof registerOutput !== 'function') throw fail('Model-node service needs an absolute workRoot, models.resolveFile, getCapture and registerOutput', 500);
  const root = path.join(workRoot, 'model-node-runs'), jobs = new Map(), tasks = new Map(), controllers = new Map();
  let accepting = true;
  fs.mkdirSync(root, {recursive: true});
  const dirFor = id => {
    if (typeof id !== 'string' || !UUID.test(id)) throw fail('Unknown model-node run', 404);
    const dir = path.join(root, id);
    if (fs.existsSync(dir) && fs.realpathSync(dir) !== path.join(fs.realpathSync(root), id)) throw fail('Invalid model-node run directory', 403);
    return dir;
  };
  const persist = job => writeJson(path.join(dirFor(job.id), 'job.json'), job);
  function clearOutput(job) {
    for (const field of ['output', 'result', 'report', 'artifacts']) delete job[field];
  }
  function invalidate(job, error) {
    job.state = 'failed'; job.stage = 'Failed'; job.error = error.message; job.finished = now(); clearOutput(job); persist(job);
  }
  function currentProof(job) {
    const proof = job._proof;
    if (!proof || !sameCaptureRevision(proof.capture, captureRevision(getCapture(job.request.captureId), job.request.captureId))) throw fail('Capture revision changed; rerun this model node', 409);
    if (!sameModel(proof.weights, modelRevision(models, job.request.modelId, job.request.adapter))) throw fail('Model revision changed; rerun this model node', 409);
    if (job.state === 'done') {
      if (!proof.artifacts || !has(proof.artifacts, 'output.mcap') || !job.output || job.output.id !== 'model-' + job.id || !job.result?.verified?.payloadHashes) throw fail('Model-node output has no complete verification proof', 409);
      for (const [relative, expected] of Object.entries(proof.artifacts)) {
        const file = safePath(dirFor(job.id), relative);
        if (!sameFileSignature(expected.fileSignature, fileSignature(file))) throw fail(`Verified artifact changed: ${relative}; rerun this model node`, 409);
      }
      const registered = captureRevision(getCapture(job.output.id), job.output.id);
      if (registered.kind !== 'mcap' || registered.path !== safePath(dirFor(job.id), 'output.mcap') || !sameFileSignature(registered.fileSignature, proof.artifacts['output.mcap'].fileSignature)) throw fail('Registered output capture identity changed; rerun this model node', 409);
    }
  }
  function getInternal(id) {
    const dir = dirFor(id);
    if (!jobs.has(id)) {
      const file = path.join(dir, 'job.json');
      if (!fs.existsSync(file)) throw fail('Unknown model-node run', 404);
      const job = readJson(file);
      if (job.id !== id || !job.request) throw fail('Invalid persisted model-node run', 409);
      jobs.set(id, job);
      if (['processing', 'queued', 'cancelling'].includes(job.state)) invalidate(job, Error('Studio restarted before this model-node run completed'));
      else if (job.state !== 'done') { clearOutput(job); persist(job); }
    }
    const job = jobs.get(id);
    if (job.state === 'done') { try { currentProof(job); } catch (error) { invalidate(job, error); } }
    return job;
  }
  function get(id) { return publicJob(getInternal(id)); }
  function list(captureId) {
    for (const entry of fs.readdirSync(root, {withFileTypes: true})) if (entry.isDirectory() && UUID.test(entry.name) && fs.existsSync(path.join(root, entry.name, 'job.json'))) getInternal(entry.name);
    return [...jobs.values()].filter(j => captureId == null || j.request.captureId === captureId).sort((a, b) => b.started.localeCompare(a.started)).map(publicJob);
  }
  async function validateJob(id) {
    const job = getInternal(id);
    if (job.state !== 'done') throw fail(job.error || 'Model-node run has no verified output', 409);
    try {
      for (const [relative, proof] of Object.entries(job._proof.artifacts)) if (await hashFile(safePath(dirFor(id), relative)) !== proof.sha256) throw fail(`Verified artifact hash changed: ${relative}`, 409);
      if (!job._proof.weights.builtin && await hashFile(job._proof.weights.path) !== job._proof.weights.sha256) throw fail('Model weights hash changed; rerun this model node', 409);
      currentProof(job);
    } catch (error) { invalidate(job, error); throw error; }
    return job;
  }
  // Discover interrupted runs at construction, before they can look active to
  // restore/list clients. Completed runs are rechecked against current revisions.
  list();

  const plans = new Map();
  const isRemote = spec => spec.target === REMOTE_TARGET.id;
  function running(target) { return [...tasks.keys()].some(id => (jobs.get(id)?.request.target || 'local') === target); }
  function submit(raw) {
    if (!accepting) throw fail('Studio is shutting down', 503);
    const spec = specFrom(raw);
    if (running(spec.target)) throw fail(isRemote(spec) ? 'A Run on max job is already using the RTX 2080; wait or cancel it first' : 'A model node is already processing; wait or cancel it first', 409);
    if (isRemote(spec) && !remote) throw fail('Run on max (RTX 2080) is not configured on this Studio', 503);
    const capture = captureRevision(getCapture(spec.captureId), spec.captureId), weights = modelRevision(models, spec.modelId, spec.adapter);
    // Depth Anything on the RTX 2080 needs a runner that stages the pinned DA3 source + checkpoint; the
    // runner itself refuses with the specific reason (runtime installing / missing, local weights incomplete).
    if (isRemote(spec) && weights.builtin && !remote.depthAnything) throw fail('This Studio\'s Run on max runner cannot stage Depth Anything 3; run it on this computer', 400);
    // Depth Pro 2 has no venv on the 2080 (research-only, local MPS only): refuse Run on max clearly.
    if (isRemote(spec) && weights.builtin && depthModel(spec.modelId)?.family !== 'da3') throw fail(`${depthModel(spec.modelId)?.name || spec.modelId} runs on this computer only (research-use weights are not staged to the RTX 2080); use Run topic`, 400);
    // Research-only depth weights (Depth Pro 2) need the workspace's explicit acknowledgement; never silently chosen.
    const researchAck = weights.builtin && depthModel(spec.modelId)?.researchOnly ? requireResearchAck(spec.modelId) : null;
    const timeoutMs = Number(isRemote(spec) ? env.SPLAT_STUDIO_MODEL_NODE_REMOTE_TIMEOUT_MS ?? 6 * 3600 * 1000 : env.SPLAT_STUDIO_MODEL_NODE_TIMEOUT_MS ?? 30 * 60 * 1000);
    if (!Number.isSafeInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 24 * 60 * 60 * 1000) throw fail('Invalid model-node timeout configuration', 500);
    const id = randomUUID(), dir = dirFor(id), controller = new AbortController(), deadline = Date.now() + timeoutMs;
    fs.mkdirSync(path.join(dir, 'inputs'), {recursive: true}); fs.mkdirSync(path.join(dir, 'prediction'));
    const job = {id, state: 'processing', stage: isRemote(spec) ? 'Queued for the RTX 2080' : 'Reading selected topic', started: now(), request: spec,
      ...(isRemote(spec) ? {remote: {...REMOTE_TARGET, phase: 'queued'}} : {}), _proof: {capture, weights, frames: [], ...(researchAck ? {researchAck} : {})}};
    jobs.set(id, job); controllers.set(id, controller); persist(job);
    const plan = {logTimes: [], source: 'proxy'};
    plans.set(id, plan);
    let timedOut = false;
    const timer = setTimeout(() => { timedOut = true; controller.abort(Error('Model-node run timed out')); }, timeoutMs);
    const signal = controller.signal;
    const command = (bin, args, options = {}) => {
      signal.throwIfAborted();
      return run(bin, args, {cwd: ROOT, env, signal, ...options, timeoutMs: Math.max(1, Math.min(deadline - Date.now(), options.timeoutMs ?? timeoutMs)),
        onProgress: progress => {
          if (typeof progress?.stage === 'string') job.stage = progress.stage.slice(0, 300);
          for (const key of ['completed', 'total']) if (Number.isSafeInteger(progress?.[key]) && progress[key] >= 0) job[key] = progress[key];
        }});
    };
    // Local: decode the selected topic from the indexed recording and run the runtime here.
    async function runLocal() {
      const recording = await openModelRecording(capture), inputs = [];
      let totalFrames, windowFrames = 0, window;
      try {
        if (!recording.topics.includes(spec.topic)) throw fail('Selected topic is absent from this recording');
        totalFrames = recording.count(spec.topic);
        if (!totalFrames) throw fail('Selected topic has no actual source frames');
        if (spec.frameIndex != null && spec.frameIndex >= totalFrames) throw fail('Preview frameIndex is outside the selected source topic');
        window = modelNodeWindow(recording.originNs, spec.startSec, spec.durationSec);
        if (spec.frameIndex != null) window = {...window, selection: 'sourceOrdinal', frameIndex: spec.frameIndex, rangeIgnored: true};
        const selected = message => spec.frameIndex != null ? message.sourceOrdinal === spec.frameIndex : inModelNodeWindow(message.logTime, window);
        for await (const message of recording.messages(spec.topic, {signal, decode: message => selected(message) && windowFrames % spec.stride === 0 && (!spec.maxFrames || inputs.length < spec.maxFrames)})) {
          if (!selected(message)) continue;
          const index = windowFrames++;
          if (index % spec.stride || (spec.maxFrames && inputs.length >= spec.maxFrames)) continue;
          signal.throwIfAborted();
          const {decoded, ...identity} = message;
          if (!Number.isSafeInteger(identity.sequence) || identity.sequence < 0 || identity.sequence > 0xffffffff) throw fail('Source sequence is not an unsigned u32');
          const bytes = typeof decoded?.data === 'string' ? Buffer.from(decoded.data, 'base64') : Buffer.from(decoded?.data || []);
          let image = decoded;
          if (/^(jpeg|jpg|png)$/i.test(decoded?.encoding || '')) {
            const shape = readImageDimensions(bytes);
            if (decoded.width != null || decoded.height != null) sameShape(decoded, shape, 'Compressed source');
            image = {...decoded, ...shape};
          }
          const packed = packedImage(image), key = String(inputs.length + 1).padStart(6, '0'), relative = `inputs/${key}.png`;
          job.stage = 'Extracting native image'; job.completed = inputs.length; job.total = totalFrames;
          await command(env.FFMPEG_BIN || '/opt/homebrew/bin/ffmpeg', ['-v', 'error', ...packed.args, '-frames:v', '1', '-threads', '2', path.join(dir, relative)], {input: packed.data, timeoutMs: 60000});
          signal.throwIfAborted();
          const native = fileBytes(dir, relative).bytes, shape = pngShape(native);
          sameShape(shape, image, 'Extracted source');
          inputs.push({...identity, key, input: relative, width: shape.width, height: shape.height, sha256: digestBytes(native), ...(decoded?.thermal ? {thermal: decoded.thermal} : {})});
          plan.logTimes.push(identity.logTime);
        }
      } finally { await recording.close(); }
      if (!inputs.length) throw fail('No source images in the selected time window');
      const windowComplete = spec.frameIndex == null && spec.stride === 1 && inputs.length === windowFrames;
      job._proof.frames = inputs; job._proof.window = window;
      writeJson(path.join(dir, 'inputs.json'), {schema: 'arachnid.model-node-inputs/v1', captureId: spec.captureId,
        topic: spec.topic, captureSignature: capture.fileSignature, window, totalFrames, windowFrames, frames: inputs});
      if (!weights.builtin) weights.sha256 = await hashFile(weights.path, signal);
      currentProof(job);
      const depthRuntime = weights.builtin ? depthNodeRuntime(spec.modelId, env) : null;
      let depthOptions;
      if (depthRuntime) {
        // Metric profiles need the colour camera's recorded focal (CameraInfo); Depth Pro 2 uses it when present.
        job.stage = 'Reading CameraInfo';
        const camera = await readTopicCameraInfo(capture, spec.topic, signal);
        if (depthRuntime.requiresCamera && !camera) throw fail(`${depthRuntime.name} produces metric depth only with the colour topic's recorded camera_info; none found for ${spec.topic}`, 400);
        depthOptions = {...(camera ? {camera} : {}), ...(depthRuntime.researchOnly ? {acknowledgeResearchOnly: !!job._proof.researchAck} : {})};
      }
      const request = {adapter: weights.builtin ? 'depth-anything' : spec.adapter, modelId: spec.modelId, ...(weights.builtin ? {} : {weights: weights.path}), output: spec.output,
        ...(depthOptions ? {depth: depthOptions} : {}),
        imgsz: spec.imgsz, confidence: spec.confidence, device: spec.device, tiling: spec.tiling,
        frames: inputs.map(frame => ({key: frame.key, input: path.join(dir, frame.input)})), outDir: path.join(dir, 'prediction'), onnx: spec.onnx};
      writeJson(path.join(dir, 'request.json'), request); persist(job);
      const isDepth = weights.builtin;
      // RF-DETR checkpoints (explicit adapter, or auto with a registry probe that recognized one) need their own interpreter.
      const isRfdetr = !isDepth && (spec.adapter === 'rfdetr' || weights.probe?.framework === 'rfdetr');
      const python = isDepth ? depthRuntime.python : isRfdetr ? rfdetrPython(weights.probe?.version, env) : env.SPLAT_STUDIO_SEGMENT_PYTHON || path.join(os.homedir(), '.venvs/crackseg/bin/python');
      job.stage = 'Running model'; job.completed = 0; job.total = inputs.length;
      await command(python, [TOOL, '--request', path.join(dir, 'request.json')]).catch(error => {
        if (typeof error?.message === 'string') error.message = error.message.replace(/^Depth tool/, 'Model runtime').replace(/^Depth study/, 'Model runtime');
        throw error;
      });
      return {inputs, window, totalFrames, windowFrames, windowComplete};
    }
    // Run on max: the same request on scanstation2's RTX 2080 against the full-res scan.
    // The proxy supplies only clocks (frame selection + alignment); results come back here
    // and pass the SAME runtime gate, MCAP writer and sealing as a local run.
    async function runRemote() {
      job.stage = 'Reading proxy clocks'; persist(job);
      const recording = await openModelRecording(capture), proxyTimeline = [];
      let window, frameLogTime = null, proxyFrames;
      try {
        if (!recording.topics.includes(spec.topic)) throw fail('Selected topic is absent from this recording');
        proxyFrames = recording.count(spec.topic);
        if (spec.frameIndex != null && spec.frameIndex >= proxyFrames) throw fail('Preview frameIndex is outside the selected source topic');
        window = modelNodeWindow(recording.originNs, spec.startSec, spec.durationSec);
        for await (const message of recording.messages(spec.topic, {signal, decode: false})) {
          proxyTimeline.push({sourceOrdinal: message.sourceOrdinal, logTime: message.logTime});
          if (message.sourceOrdinal === spec.frameIndex) frameLogTime = message.logTime;
        }
      } finally { await recording.close(); }
      const selection = selectionFor(spec, {frameLogTime, window});
      if (spec.frameIndex != null) window = {...window, selection: 'nearest full-res frame to proxy ordinal', frameIndex: spec.frameIndex, targetNs: String(frameLogTime), rangeIgnored: true};
      // Built-in Depth Anything: weights.sha256 is the pinned profile hash; the runner verifies the local file against it.
      if (!weights.builtin) weights.sha256 = await hashFile(weights.path, signal);
      currentProof(job);
      const returnInputs = spec.output === 'json';
      // DA3 Metric Large on the 2080 converts with the proxy recording's CameraInfo (same camera, fx/fy rescaled to the full-res frame by width/height).
      let remoteDepth;
      if (weights.builtin && depthModel(spec.modelId)?.metric) {
        const camera = await readTopicCameraInfo(capture, spec.topic, signal);
        if (!camera) throw fail(`${depthModel(spec.modelId).name} produces metric depth only with the colour topic's recorded camera_info; none found for ${spec.topic}`, 400);
        remoteDepth = {camera};
      }
      // The resolver needs the catalog record (siteId/scanId), not just the revision identity.
      const result = await remote.run({runId: id, spec, capture: {...getCapture(spec.captureId), ...capture}, weights, selection, returnInputs, localOut: path.join(dir, 'remote'), signal,
        request: {adapter: weights.builtin ? 'depth-anything' : spec.adapter, modelId: spec.modelId, output: spec.output, imgsz: spec.imgsz, confidence: spec.confidence, tiling: spec.tiling, onnx: spec.onnx, ...(remoteDepth ? {depth: remoteDepth} : {})},
        onProgress: p => {
          if (p.stage) job.stage = String(p.stage).slice(0, 300);
          if (Number.isSafeInteger(p.completed)) job.completed = p.completed;
          if (Number.isSafeInteger(p.total)) job.total = p.total;
          // A new phase starts its own byte count: staging bytes must not show as "returning" progress.
          if (p.phase && p.phase !== job.remote?.phase && !Number.isFinite(p.bytesTotal)) { const {bytesDone, bytesTotal, ...rest} = job.remote || {}; job.remote = rest; }
          job.remote = {...job.remote, ...(p.phase ? {phase: p.phase} : {}), ...(p.gpu ? {gpu: p.gpu} : {}), ...(p.source ? {source: p.source} : {}),
            ...(Number.isFinite(p.bytesDone) ? {bytesDone: p.bytesDone} : {}), ...(Number.isFinite(p.bytesTotal) ? {bytesTotal: p.bytesTotal} : {})};
          if (p.plan?.frames && plan.source === 'proxy') Object.assign(plan, {source: job.remote?.source?.kind === 'bundle' ? 'capture' : 'full-res', logTimes: p.plan.frames.map(f => String(f.logTime))});
        }});
      signal.throwIfAborted();
      const out = result.outDir, remoteInputs = readJson(path.join(out, 'inputs.json'));
      fs.rmSync(path.join(dir, 'prediction'), {recursive: true, force: true});
      fs.renameSync(path.join(out, 'prediction'), path.join(dir, 'prediction'));
      if (returnInputs) for (const f of remoteInputs.frames) fs.renameSync(path.join(out, f.input), path.join(dir, f.input));
      const inputs = remoteInputs.frames.map(f => {
        if (typeof f.key !== 'string' || !/^\d{6}$/.test(f.key) || !Number.isSafeInteger(f.width) || !Number.isSafeInteger(f.height) || !/^[a-f0-9]{64}$/.test(f.sha256 || '')) throw fail('Remote frame identity is malformed');
        for (const clock of [f.logTime, f.publishTime, f.timestampNs]) if (!/^\d+$/.test(String(clock))) throw fail('Remote frame clock is malformed');
        if (!Number.isSafeInteger(f.sequence) || f.sequence < 0 || f.sequence > 0xffffffff) throw fail('Remote source sequence is not an unsigned u32');
        return {sourceOrdinal: f.sourceOrdinal, channelId: f.channelId, timestampNs: String(f.timestampNs), logTime: String(f.logTime), publishTime: String(f.publishTime),
          sequence: f.sequence, sourcePayloadSha256: f.sourcePayloadSha256, key: f.key, input: returnInputs ? f.input : null, width: f.width, height: f.height, sha256: f.sha256};
      });
      if (!inputs.length) throw fail('Remote run returned no frames');
      const provenance = {...result.provenance, source: {...result.provenance.source, ...result.source}};
      job._proof.frames = inputs; job._proof.window = window; job._proof.remote = provenance;
      writeJson(path.join(dir, 'inputs.json'), {schema: 'arachnid.model-node-inputs/v1', captureId: spec.captureId, topic: spec.topic,
        captureSignature: capture.fileSignature, window, target: REMOTE_TARGET.id, fullRes: {source: provenance.source, totalFrames: remoteInputs.totalFrames, selection: remoteInputs.selection,
          inputsReturned: returnInputs}, totalFrames: remoteInputs.totalFrames, windowFrames: remoteInputs.selection?.windowFrames ?? inputs.length, frames: inputs});
      writeJson(path.join(dir, 'provenance.json'), provenance);
      fs.rmSync(path.join(dir, 'remote'), {recursive: true, force: true});
      return {inputs, window, totalFrames: remoteInputs.totalFrames, windowFrames: remoteInputs.selection?.windowFrames ?? inputs.length, windowComplete: false,
        remote: provenance, proxyTimeline, proxyFrames};
    }
    const task = Promise.resolve().then(async () => {
      try {
        const {inputs, window, totalFrames, windowFrames, windowComplete, remote: remoteProvenance, proxyTimeline} = isRemote(spec) ? await runRemote() : await runLocal();
        signal.throwIfAborted(); currentProof(job);
        if (!weights.builtin && await hashFile(weights.path, signal) !== weights.sha256) throw fail('Model weights changed during inference');
        for (const input of inputs) if (input.input && digestBytes(fileBytes(dir, input.input).bytes) !== input.sha256) throw fail(remoteProvenance ? 'Returned full-res frame differs from its remote hash' : 'Runtime changed a source input image');
        const runtimeBytes = fileBytes(dir, 'prediction/result.json', MAX_JSON_BYTES).bytes;
        const runtime = finiteJson(JSON.parse(runtimeBytes.toString('utf8')));
        job.stage = 'Validating predictions';
        const validated = runtimeGate(dir, runtime, inputs, spec, weights);
        if (JSON.stringify(validated.model.tiling ?? null) !== JSON.stringify(spec.tiling ?? null)) throw fail('Runtime tiling differs from the requested tiling');
        if (remoteProvenance) validated.model = {...validated.model, target: REMOTE_TARGET.id, host: remoteProvenance.host, gpu: remoteProvenance.runtime?.gpu, driver: remoteProvenance.runtime?.driver};
        signal.throwIfAborted(); job.stage = 'Writing and reopening indexed MCAP';
        const {out, verified, signature} = await writeVerifiedMcap(dir, job, validated, signal);
        currentProof(job); signal.throwIfAborted();
        const frames = validated.frames;
        const aligned = remoteProvenance ? alignToProxy(frames, proxyTimeline) : null;
        const clocks = {originNs: window.originNs, firstLogTime: frames[0].logTime, lastLogTime: frames.at(-1).logTime,
          firstPublishTime: frames[0].publishTime, lastPublishTime: frames.at(-1).publishTime,
          timestampSource: capture.kind === 'bag' ? 'rosbag.record.time' : 'mcap.logTime',
          publishTimeSource: capture.kind === 'bag' ? 'ROS header.stamp' : 'mcap.publishTime',
          sequenceSource: capture.kind === 'bag' ? 'ROS header.seq' : 'mcap.sequence', exact: true, isUtc: false};
        const gaps = aligned ? aligned.map(f => Math.abs(Number(f.alignedGapNs))).sort((a, b) => a - b) : [];
        const result = {frameCount: frames.length, totalFrames, windowFrames, windowComplete,
          coverage: frames.length === totalFrames && spec.stride === 1 ? 'complete' : 'partial', window,
          outputTopic: spec.outputTopic, topics: [{topic: spec.outputTopic, count: frames.length}], clocks, model: validated.model, verified,
          ...(spec.tiling ? {tiling: spec.tiling} : {}),
          ...(remoteProvenance ? {remote: {...REMOTE_TARGET, host: remoteProvenance.host, runtime: remoteProvenance.runtime, source: remoteProvenance.source,
            timings: remoteProvenance.timings, seconds: remoteProvenance.seconds, inputsReturned: inputs.every(f => f.input)},
          alignment: {captureId: spec.captureId, topic: spec.topic, method: 'nearest proxy frame by capture clock (logTime)',
            medianGapNs: String(gaps[gaps.length >> 1] ?? 0), maxGapNs: String(gaps.at(-1) ?? 0)}} : {}),
          ...(thermalJobReport(inputs) ? {thermal: thermalJobReport(inputs)} : {}),
          frames: frames.map((frame, i) => ({sourceOrdinal: frame.sourceOrdinal, timestampNs: frame.timestampNs,
            input: frame.input ? artifactUrl(id, frame.input) : null, preview: artifactUrl(id, frame.preview), width: frame.width, height: frame.height,
            ...(aligned ? {alignedOrdinal: aligned[i].alignedOrdinal, alignedGapNs: aligned[i].alignedGapNs} : {})}))};
        const report = {schema: runtime.schema, model: validated.model, output: validated.output,
          frames: frames.map(frame => ({key: frame.key, report: frame.report}))};
        writeJson(path.join(dir, 'report.json'), {schema: 'arachnid.model-node-verification/v1', result, runtime: report});
        const relatives = new Set(['output.mcap', 'inputs.json', 'report.json', 'prediction/result.json', ...(remoteProvenance ? ['provenance.json'] : []),
          ...frames.flatMap(f => [...(f.input ? [f.input] : []), f.data, f.preview, ...f.sidecars.map(s => s.relative)])]);
        const artifacts = {};
        for (const relative of relatives) {
          signal.throwIfAborted();
          const file = safePath(dir, relative), before = fileSignature(file), sha256 = await hashFile(file, signal);
          if (!sameFileSignature(before, fileSignature(file))) throw fail('Artifact changed while sealing verification');
          artifacts[relative] = {sha256, fileSignature: before};
        }
        // Compare sealed artifacts to the independently validated frame bytes.
        for (const frame of frames) if ((frame.input && artifacts[frame.input].sha256 !== frame.sha256) || artifacts[frame.data].sha256 !== frame.dataSha256 || artifacts[frame.preview].sha256 !== frame.previewSha256) throw fail('Frame artifact changed after MCAP verification');
        for (const sidecar of frames.flatMap(f => f.sidecars)) if (artifacts[sidecar.relative].sha256 !== sidecar.sha256) throw fail('Runtime sidecar changed after validation');
        if (!sameFileSignature(artifacts['output.mcap'].fileSignature, signature) || artifacts['prediction/result.json'].sha256 !== digestBytes(runtimeBytes)) throw fail('MCAP or runtime report changed after verification');
        currentProof(job); signal.throwIfAborted();
        job._proof.artifacts = artifacts; job._proof.frames = frames; job._proof.plan = plan.logTimes;
        const bundled = remoteProvenance?.source?.kind === 'bundle';
        const output = await registerOutput({id: 'model-' + id, name: `${path.basename(capture.name, path.extname(capture.name))}${remoteProvenance ? (bundled ? '-rtx2080' : '-fullres') : ''}-${spec.output}.mcap`,
          kind: 'mcap', path: out, source: `Model node · ${weights.name}${weights.builtin && depthModel(spec.modelId)?.researchOnly ? ' · ' + depthLicenseFields(spec.modelId).licenseNotice : ''} · ${spec.topic}${remoteProvenance ? ` · ${REMOTE_TARGET.label} · ${bundled ? 'same capture, selected frames' : 'full-res ' + (remoteProvenance.source?.name || '')}` : ''}${spec.tiling ? ` · ${spec.tiling.grid.join('×')} tiles` : ''}`, runId: id,
          sourceCaptureId: spec.captureId, sourceTopic: spec.topic, modelId: spec.modelId, modelSha256: weights.sha256,
          ...(weights.builtin ? {depthModel: spec.modelId, metric: !!depthModel(spec.modelId)?.metric, ...depthLicenseFields(spec.modelId)} : {}),
          frameCount: frames.length, coverage: result.coverage, topics: result.topics});
        signal.throwIfAborted(); currentProof(job);
        if (!output || output.id !== 'model-' + id || output.kind !== 'mcap') throw fail('registerOutput must return the model-node MCAP catalog public item');
        Object.assign(job, {state: 'done', stage: remoteProvenance ? `Verified · ${REMOTE_TARGET.label}` : 'Verified', result, report, output: clone(output), completed: frames.length, total: frames.length,
          ...(remoteProvenance ? {remote: {...job.remote, phase: 'done'}} : {}),
          artifacts: {mcap: artifactUrl(id, 'output.mcap'), report: artifactUrl(id, 'report.json'), input: artifactUrl(id, 'inputs.json'),
            preview: result.frames[0].preview}});
        currentProof(job);
      } catch (error) {
        clearOutput(job); Object.assign(job, {state: signal.aborted && !timedOut ? 'cancelled' : 'failed', stage: signal.aborted && !timedOut ? 'Cancelled' : 'Failed', error: timedOut ? 'Model-node run timed out' : error.message,
          ...(job.remote ? {remote: {...job.remote, phase: signal.aborted && !timedOut ? 'cancelled' : error.code === 'NN_REMOTE_BUSY' ? 'busy' : 'error', ...(error.code ? {code: error.code} : {})}} : {})});
        // A failed/cancelled run never exposes a file that happened to be written.
        fs.rmSync(path.join(dir, 'output.mcap'), {force: true});
        fs.rmSync(path.join(dir, 'remote'), {recursive: true, force: true});
      } finally {
        clearTimeout(timer); job.finished = now();
        try { persist(job); } finally { tasks.delete(id); controllers.delete(id); }
      }
    });
    tasks.set(id, task);
    // Lifecycle retains the original task promise; suppress an unhandled error
    // if disk failure prevents the final job record from being persisted.
    task.catch(() => {});
    return publicJob(job);
  }
  /** Frame clocks a run plans / has processed, for the timeline coverage strip. */
  function planOf(id) {
    const job = getInternal(id), live = plans.get(id);
    const logTimes = live?.logTimes || job._proof?.plan || job._proof?.frames?.map(f => f.logTime) || [];
    return {id, state: job.state, target: job.request.target || 'local', source: live?.source || (job.remote ? (job.remote.source?.kind === 'bundle' ? 'capture' : 'full-res') : 'proxy'),
      completed: job.state === 'done' ? logTimes.length : job.completed ?? 0, total: job.state === 'done' ? logTimes.length : job.total ?? logTimes.length, logTimes};
  }
  function cancel(id) {
    const job = getInternal(id);
    if (controllers.has(id)) { job.stage = 'Cancelling'; controllers.get(id).abort(Error('Model-node run cancelled')); }
    return publicJob(job);
  }
  function artifact(id, relative) {
    const job = getInternal(id);
    if (job.state !== 'done') throw fail('Run has no completed, verified artifacts', 409);
    if (typeof relative !== 'string' || !has(job._proof.artifacts, relative)) throw fail('Unknown model-node artifact', 404);
    return safePath(dirFor(id), relative);
  }
  // Full rehash of a completed run's sealed artifacts and weights (annotation exports gate on it).
  async function validate(id) { return publicJob(await validateJob(id)); }
  return {submit, get, list, cancel, artifact, validate, plan: planOf, stopAccepting: () => { accepting = false; },
    managedGroup: {label: 'Model nodes', tasks, controllers, timeoutMs: 6000},
    resolveReplacements: createModelNodeReplacementResolver({getJob: getInternal, getCapture, validateJob})};
}
