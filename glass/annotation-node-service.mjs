// Annotation node service. Reads a COMPLETED, verified model-node run (JSON output
// of a segmentation or detection model), draws and counts its annotations per frame at the node's
// threshold and class filter, and exports training data: colored overlays, class-index masks, and
// COCO + YOLO-seg JSON/labels, plus counts.csv. Exports are sealed (sha256 + file signature),
// written into an indexed MCAP that is reopened and verified, and registered in the catalog the same
// way model-node outputs are.
//
// Every prediction byte read is checked against the sha256 the model-node runtime declared and the
// model-node service sealed; a full rehash of the model run (modelNodes.validate) gates every export.
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import {createHash, randomUUID} from 'node:crypto';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {PNG} from 'pngjs';
import {APP, openRecording} from './weave.mjs';
import {fileSignature, sameFileSignature} from './server-history.mjs';
import {modelNodeError as fail, digestBytes} from './model-node-weave.mjs';
import {
  normalizeAnnotationSettings, trainingClasses, instancesFromPrediction, instancesFromSemantic, filterInstances,
  countByClass, classIndexMask, binaryClassMask, renderColored, yoloSegLabel, cocoPolygon, countsCsv,
  tarHeader, tarPadding, tarSize, colorHex,
} from './annotation-core.mjs';

const require = createRequire(path.join(APP, 'package.json'));
const {McapWriter} = require('@mcap/core');
const {verifyMcap} = await import(pathToFileURL(path.join(APP, 'lib/assembler.mjs')));
const UUID = /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/i;
const MAX_JSON_BYTES = 64 * 1024 ** 2;
const now = () => new Date().toISOString();
const clone = value => structuredClone(value);

// ---------------- small PNG helpers ----------------
function crc32(bytes) { return zlib.crc32(bytes); }
function chunk(type, data) {
  const out = Buffer.alloc(12 + data.length); out.writeUInt32BE(data.length, 0); out.write(type, 4, 'ascii'); data.copy(out, 8);
  out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length); return out;
}
/** 8-bit single-channel PNG (colorType 0). */
export function encodeGrayPng(width, height, values) {
  if (values.length !== width * height) throw fail('Mask raster size mismatch');
  const scan = Buffer.alloc(height * (width + 1));
  for (let y = 0; y < height; y++) Buffer.from(values.buffer, values.byteOffset + y * width, width).copy(scan, y * (width + 1) + 1);
  const header = Buffer.alloc(13); header.writeUInt32BE(width, 0); header.writeUInt32BE(height, 4); header[8] = 8; header[9] = 0;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', header), chunk('IDAT', zlib.deflateSync(scan)), chunk('IEND', Buffer.alloc(0))]);
}
function decodePng(bytes) { return PNG.sync.read(bytes, {checkCRC: true}); }
function grayPlane(png) { const out = new Uint8Array(png.width * png.height); for (let i = 0; i < out.length; i++) out[i] = png.data[i * 4]; return out; }
function rgbaPng(rgba, width, height) { const png = new PNG({width, height}); png.data = Buffer.from(rgba.buffer, rgba.byteOffset, rgba.byteLength); return PNG.sync.write(png, {colorType: 2}); }
function writeJson(file, value) { fs.writeFileSync(file + '.tmp', JSON.stringify(value, null, 2), {mode: 0o600}); fs.renameSync(file + '.tmp', file); }
async function hashFile(file, signal) { const hash = createHash('sha256'); for await (const bytes of fs.createReadStream(file, {signal})) hash.update(bytes); return hash.digest('hex'); }
const safeName = name => String(name).replace(/[^A-Za-z0-9_-]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 60) || 'class';
function lru(limit) { const map = new Map(); return {get(k) { if (!map.has(k)) return undefined; const v = map.get(k); map.delete(k); map.set(k, v); return v; }, set(k, v) { map.delete(k); map.set(k, v); while (map.size > limit) map.delete(map.keys().next().value); return v; }, clear: () => map.clear()}; }

/** Parse `classes=0,2` / `confidence=` / `minArea=` from a URLSearchParams-like getter. */
export function settingsFromQuery(get) {
  const raw = {};
  if (get('confidence') != null) raw.confidence = Number(get('confidence'));
  if (get('minArea') != null) raw.minArea = Number(get('minArea'));
  const classes = get('classes');
  if (classes != null && classes !== 'all') raw.classes = classes === '' ? [] : classes.split(',').map(Number);
  return raw;
}

/**
 * modelNodes: {get(id), artifact(id, relative), validate(id)} from createModelNodeService.
 * registerOutput(item): same catalog registration callback the model-node service uses.
 */
export function createAnnotationService({workRoot, modelNodes, registerOutput, listModelRuns = () => []}) {
  if (!path.isAbsolute(workRoot) || typeof modelNodes?.get !== 'function' || typeof modelNodes?.artifact !== 'function' || typeof modelNodes?.validate !== 'function' || typeof registerOutput !== 'function') throw fail('Annotation service needs an absolute workRoot, the model-node service and registerOutput', 500);
  const root = path.join(workRoot, 'annotation-exports'), jobs = new Map(), tasks = new Map(), controllers = new Map();
  const sources = new Map(), predictions = lru(600), rasters = lru(48), semanticInstances = lru(256);
  let accepting = true;
  fs.mkdirSync(root, {recursive: true});
  const dirFor = id => {
    if (typeof id !== 'string' || !UUID.test(id)) throw fail('Unknown annotation export', 404);
    const dir = path.join(root, id);
    if (fs.existsSync(dir) && fs.realpathSync(dir) !== path.join(fs.realpathSync(root), id)) throw fail('Invalid annotation export directory', 403);
    return dir;
  };

  // ---------------- source (a verified model-node run) ----------------
  // modelNodes.artifact() re-proves the whole run (one stat per sealed file) on every call; source()
  // already does that once per request, so resolved paths are cached. Every read still checks sha256.
  const artifactPaths = lru(20000);
  function readSealed(runId, relative, expectedSha) {
    const key = runId + ':' + relative;
    const file = artifactPaths.get(key) || artifactPaths.set(key, modelNodes.artifact(runId, relative)), bytes = fs.readFileSync(file);
    if (expectedSha && digestBytes(bytes) !== expectedSha) throw fail(`Model-node artifact hash mismatch: ${relative}; rerun the model node`, 409);
    return bytes;
  }
  function source(runId) {
    if (typeof runId !== 'string' || !UUID.test(runId)) throw fail('Choose a completed model-node run', 400);
    const job = modelNodes.get(runId); // rechecks sealed signatures, capture and weights revisions
    if (job.state !== 'done') throw fail(job.error || 'The model-node run has no verified output', 409);
    if (job.request.output !== 'json') throw fail('Annotation nodes need a model node run with JSON output (instances with class, score and mask); set the model node output to JSON and rerun', 409);
    const cacheKey = `${runId}:${job.finished}`;
    if (sources.get(runId)?.cacheKey === cacheKey) return sources.get(runId);
    artifactPaths.clear();
    const runtimeBytes = readSealed(runId, 'prediction/result.json');
    if (runtimeBytes.length > MAX_JSON_BYTES) throw fail('Model-node report is too large');
    const runtime = JSON.parse(runtimeBytes.toString('utf8')), inputs = JSON.parse(readSealed(runId, 'inputs.json').toString('utf8'));
    const task = runtime.model?.task, rawClasses = runtime.model?.classes;
    if (!['segment', 'detect'].includes(task)) throw fail(`Annotation nodes support segmentation and detection models; this run is ${task || 'unknown'}`, 409);
    const classes = Array.isArray(rawClasses) ? rawClasses.map(String) : rawClasses && typeof rawClasses === 'object' ? Object.keys(rawClasses).map(Number).sort((a, b) => a - b).map(k => String(rawClasses[k])) : [];
    if (!classes.length || classes.length > 4096) throw fail('Model run declares no classes', 409);
    const byKey = new Map((inputs.frames || []).map(f => [f.key, f]));
    const frames = (runtime.frames || []).map((row, index) => {
      const input = byKey.get(row.key);
      if (!input || input.width !== row.width || input.height !== row.height) throw fail('Model-node inputs and predictions disagree', 409);
      const assets = row.report?.assets || {};
      return {index, key: row.key, sourceOrdinal: input.sourceOrdinal, timestampNs: String(input.timestampNs), logTime: String(input.logTime), publishTime: String(input.publishTime), sequence: input.sequence,
        width: row.width, height: row.height, input: input.input, inputSha256: input.sha256, data: 'prediction/' + row.data, dataSha256: row.sha256,
        labels: assets.labels ? {relative: 'prediction/' + assets.labels.data, sha256: assets.labels.sha256} : null,
        confidence: assets.confidence ? {relative: 'prediction/' + assets.confidence.data, sha256: assets.confidence.sha256} : null};
    });
    if (!frames.length) throw fail('Model-node run has no frames', 409);
    const first = JSON.parse(readSealed(runId, frames[0].data, frames[0].dataSha256).toString('utf8'));
    const kind = Array.isArray(first.predictions) ? 'instance' : (frames[0].labels && frames[0].confidence ? 'semantic' : null);
    if (!kind) throw fail('Model-node JSON has neither instance predictions nor semantic label/confidence rasters', 409);
    const value = {cacheKey, runId, job, kind, task, classes, frames, runConfidence: job.request.confidence, captureId: job.request.captureId, topic: job.request.topic,
      model: {id: job.request.modelId, name: String(job.request.modelId).split('/').at(-1), sha256: runtime.model?.sha256 ?? job.result?.model?.sha256 ?? null, framework: runtime.model?.framework, architecture: runtime.model?.architecture, task}};
    sources.set(runId, value);
    return value;
  }
  function publicSource(src) {
    return {runId: src.runId, kind: src.kind, task: src.task, captureId: src.captureId, topic: src.topic, runConfidence: src.runConfidence, model: clone(src.model),
      classes: src.classes.map((name, id) => ({id, name, color: colorHex(id)})), frameCount: src.frames.length};
  }
  function frameInstances(src, frame, settings) {
    if (src.kind === 'instance') {
      const key = `${src.cacheKey}:${frame.index}`;
      let all = predictions.get(key);
      if (!all) {
        const bytes = readSealed(src.runId, frame.data, frame.dataSha256);
        all = predictions.set(key, instancesFromPrediction(JSON.parse(bytes.toString('utf8')), {width: frame.width, height: frame.height, classCount: src.classes.length}));
      }
      return filterInstances(all, settings);
    }
    const key = `${src.cacheKey}:${frame.index}:${settings.confidence}:${settings.minArea}:${settings.classes?.join(',') ?? 'all'}`;
    const cached = semanticInstances.get(key); if (cached) return cached;
    let raster = rasters.get(`${src.cacheKey}:${frame.index}`);
    if (!raster) {
      const labels = decodePng(readSealed(src.runId, frame.labels.relative, frame.labels.sha256)), conf = decodePng(readSealed(src.runId, frame.confidence.relative, frame.confidence.sha256));
      if (labels.width !== frame.width || labels.height !== frame.height || conf.width !== frame.width || conf.height !== frame.height) throw fail('Semantic rasters differ from the native frame size', 409);
      raster = rasters.set(`${src.cacheKey}:${frame.index}`, {labels: grayPlane(labels), confidence: grayPlane(conf)});
    }
    return semanticInstances.set(key, filterInstances(instancesFromSemantic({...raster, width: frame.width, height: frame.height, classCount: src.classes.length}, settings), settings));
  }
  function settingsFor(src, raw) { return normalizeAnnotationSettings(raw, src.classes.length); }

  /** Per-frame counts across the whole run at the given threshold / class filter (the counts timeline). */
  function summary(runId, raw = {}) {
    const src = source(runId), settings = settingsFor(src, raw), selected = trainingClasses(src.classes, settings.classes);
    const totals = Object.fromEntries(selected.map(c => [c.modelClassId, 0]));
    const frames = src.frames.map(frame => {
      const instances = frameInstances(src, frame, settings), counts = countByClass(instances, selected);
      for (const [k, v] of Object.entries(counts)) totals[k] += v;
      return {index: frame.index, sourceOrdinal: frame.sourceOrdinal, timestampNs: frame.timestampNs, width: frame.width, height: frame.height,
        counts, total: instances.length, instances: instances.map(i => ({classId: i.classId, score: i.score, area: i.area, bbox: i.bbox, geometry: i.geometry}))};
    });
    return {source: publicSource(src), settings, effectiveConfidence: Math.max(settings.confidence, src.runConfidence), selected, frames, totals,
      framesWithDetections: frames.filter(f => f.total).length, total: frames.reduce((n, f) => n + f.total, 0)};
  }
  function frameAt(src, index) {
    if (!Number.isSafeInteger(index) || index < 0 || index >= src.frames.length) throw fail('Frame index is outside this model-node run', 404);
    return src.frames[index];
  }
  function coloredFrame(src, frame, settings, selected, instances) {
    const input = decodePng(readSealed(src.runId, frame.input, frame.inputSha256));
    const rgba = new Uint8Array(input.data.buffer, input.data.byteOffset, input.data.byteLength);
    renderColored(rgba, frame.width, frame.height, instances, selected, {title: `FRAME ${frame.sourceOrdinal + 1}  CONF>=${Math.max(settings.confidence, src.runConfidence).toFixed(2)}`});
    return rgbaPng(rgba, frame.width, frame.height);
  }
  /** Rendered preview PNG for one frame: `colored` overlay + legend, or the raw `mask` class-index raster. */
  function renderFrame(runId, index, raw = {}, product = 'colored') {
    const src = source(runId), settings = settingsFor(src, raw), selected = trainingClasses(src.classes, settings.classes), frame = frameAt(src, index);
    const instances = frameInstances(src, frame, settings);
    if (product === 'mask') return encodeGrayPng(frame.width, frame.height, classIndexMask(frame.width, frame.height, instances, selected));
    if (product !== 'colored') throw fail('Unknown preview product', 400);
    return coloredFrame(src, frame, settings, selected, instances);
  }

  // ---------------- export jobs ----------------
  const persist = job => writeJson(path.join(dirFor(job.id), 'job.json'), job);
  const publicJob = job => { const {_proof, ...value} = job; return clone(value); };
  const artifactUrl = (id, relative) => `/api/annotations/exports/${id}/artifact?path=${relative.split('/').map(encodeURIComponent).join('/')}`;
  function clearOutput(job) { for (const field of ['output', 'result', 'artifacts', 'datasetDir']) delete job[field]; }
  function invalidate(job, error) { job.state = 'failed'; job.stage = 'Failed'; job.error = error.message; job.finished ||= now(); clearOutput(job); persist(job); }
  function checkSealed(job) {
    const dir = dirFor(job.id);
    if (!job._proof?.artifacts) throw fail('Annotation export has no verification proof', 409);
    for (const [relative, expected] of Object.entries(job._proof.artifacts)) {
      const file = path.join(dir, relative);
      if (!fs.existsSync(file) || !sameFileSignature(expected.fileSignature, fileSignature(file))) throw fail(`Exported file changed: ${relative}; export again`, 409);
    }
  }
  function getInternal(id) {
    const dir = dirFor(id);
    if (!jobs.has(id)) {
      const file = path.join(dir, 'job.json');
      if (!fs.existsSync(file)) throw fail('Unknown annotation export', 404);
      const job = JSON.parse(fs.readFileSync(file, 'utf8'));
      if (job.id !== id) throw fail('Invalid persisted annotation export', 409);
      jobs.set(id, job);
      if (['processing', 'cancelling'].includes(job.state)) invalidate(job, Error('Studio restarted before this annotation export completed'));
    }
    const job = jobs.get(id);
    if (job.state === 'done') { try { checkSealed(job); } catch (error) { invalidate(job, error); } }
    return job;
  }
  function get(id) { return publicJob(getInternal(id)); }
  function list(runId) {
    for (const entry of fs.readdirSync(root, {withFileTypes: true})) if (entry.isDirectory() && UUID.test(entry.name) && fs.existsSync(path.join(root, entry.name, 'job.json'))) { try { getInternal(entry.name); } catch {} }
    return [...jobs.values()].filter(j => runId == null || j.request.runId === runId).sort((a, b) => b.started.localeCompare(a.started)).map(publicJob);
  }
  list();

  async function writeMcap(dir, job, src, rows, signal) {
    const out = path.join(dir, 'output.mcap'), temporary = out + '.part';
    const base = '/annotations' + src.topic, topics = [];
    let fd, position = 0n;
    try {
      fd = fs.openSync(temporary, 'wx', 0o600);
      const writer = new McapWriter({writable: {position: () => position, write: async bytes => {
        signal.throwIfAborted(); let offset = 0;
        while (offset < bytes.length) { const n = fs.writeSync(fd, bytes, offset, bytes.length - offset, Number(position)); if (!n) throw fail('MCAP write made no progress'); offset += n; position += BigInt(n); }
      }}, useStatistics: true, useChunks: true, useChunkIndex: true, useMessageIndex: true, useSummaryOffsets: true, chunkSize: 4 * 1024 * 1024});
      await writer.start({profile: 'arachnid', library: 'splat-studio/annotation-node'});
      const imageSchema = await writer.registerSchema({name: 'arachnid.annotation.Image', encoding: 'jsonschema', data: Buffer.from(JSON.stringify({type: 'object', required: ['width', 'height', 'encoding', 'data', 'representation', 'source']}))});
      const frameSchema = await writer.registerSchema({name: 'arachnid.annotation.Frame', encoding: 'jsonschema', data: Buffer.from(JSON.stringify({type: 'object', required: ['counts', 'total', 'instances', 'source']}))});
      const meta = new Map([['annotationExportId', job.id], ['modelNodeRunId', src.runId], ['sourceTopic', src.topic], ['sourceCaptureId', src.captureId]]);
      const channels = {};
      if (job.request.settings.outputs.includes('colored')) channels.colored = {id: await writer.registerChannel({topic: base + '/colored', schemaId: imageSchema, messageEncoding: 'json', metadata: meta}), topic: base + '/colored'};
      if (job.request.settings.outputs.includes('masked')) channels.mask = {id: await writer.registerChannel({topic: base + '/mask', schemaId: imageSchema, messageEncoding: 'json', metadata: meta}), topic: base + '/mask'};
      channels.frames = {id: await writer.registerChannel({topic: base + '/frames', schemaId: frameSchema, messageEncoding: 'json', metadata: meta}), topic: base + '/frames'};
      const hashes = [];
      for (const row of rows) {
        signal.throwIfAborted();
        const sourceInfo = {modelNodeRunId: src.runId, captureId: src.captureId, topic: src.topic, sourceOrdinal: row.frame.sourceOrdinal, timestampNs: row.frame.timestampNs,
          logTime: row.frame.logTime, publishTime: row.frame.publishTime, sequence: row.frame.sequence, inputSha256: row.frame.inputSha256, predictionSha256: row.frame.dataSha256};
        const clocks = {sequence: row.frame.sequence, logTime: BigInt(row.frame.logTime), publishTime: BigInt(row.frame.publishTime)};
        const add = async (channel, payload) => { const data = Buffer.from(JSON.stringify(payload)); hashes.push({topic: channel.topic, sha256: digestBytes(data), ...clocks}); await writer.addMessage({channelId: channel.id, ...clocks, data}); };
        if (channels.colored) await add(channels.colored, {width: row.frame.width, height: row.frame.height, encoding: 'png', step: 0, data: fs.readFileSync(path.join(dir, row.coloredFile)).toString('base64'), representation: 'annotations-colored', units: 'rgb', metric: false, counts: row.namedCounts, source: sourceInfo});
        if (channels.mask) await add(channels.mask, {width: row.frame.width, height: row.frame.height, encoding: 'png', step: 0, data: fs.readFileSync(path.join(dir, row.maskFile)).toString('base64'), representation: 'annotations-class-index', units: 'class-index', metric: false, background: 0, classes: job.result.classes.map(c => ({value: c.maskValue, name: c.name})), source: sourceInfo});
        await add(channels.frames, {schema: 'arachnid.annotation.Frame/v1', counts: row.namedCounts, total: row.total, instances: row.instances, source: sourceInfo});
      }
      await writer.addMetadata({name: 'arachnid.annotation-node.provenance', metadata: new Map([['exportId', job.id], ['modelNodeRunId', src.runId], ['captureId', src.captureId], ['sourceTopic', src.topic], ['settings', JSON.stringify(job.request.settings)]])});
      await writer.end(); fs.closeSync(fd); fd = undefined;
      for (const channel of Object.values(channels)) topics.push({topic: channel.topic, count: rows.length});
      const verified = await verifyMcap(temporary, {expect: topics});
      if (!verified.ok) throw fail('Annotation MCAP indexed verification failed: ' + verified.issues.join('; '));
      const opened = await openRecording(temporary); let count = 0;
      try {
        // Source clocks may repeat (duplicate u64 timestamps), so match each reopened message to one
        // unconsumed written payload with the same topic, clocks and hash.
        const expected = new Map();
        for (const h of hashes) { const k = `${h.topic}:${h.logTime}:${h.publishTime}:${h.sequence}`; expected.set(k, [...(expected.get(k) || []), h.sha256]); }
        for await (const message of opened.reader.readMessages()) {
          const topic = opened.reader.channelsById.get(message.channelId).topic, list = expected.get(`${topic}:${message.logTime}:${message.publishTime}:${message.sequence}`), at = list ? list.indexOf(digestBytes(message.data)) : -1;
          if (at < 0) throw fail('Reopened annotation MCAP payload or clocks differ');
          list.splice(at, 1); count++;
        }
      } finally { await opened.close(); }
      if (count !== hashes.length) throw fail('Reopened annotation MCAP is missing messages');
      fs.renameSync(temporary, out);
      return {topics, verified: {ok: true, messages: count, chunkCount: verified.chunkCount, exactClocks: true, payloadHashes: true, indexedReopen: true}};
    } finally { if (fd !== undefined) fs.closeSync(fd); fs.rmSync(temporary, {force: true}); }
  }

  function submit(raw) {
    if (!accepting) throw fail('Studio is shutting down', 503);
    if (tasks.size) throw fail('An annotation export is already running; wait or cancel it first', 409);
    if (!raw || typeof raw !== 'object') throw fail('Expected an annotation export request', 400);
    const src = source(raw.runId), settings = settingsFor(src, raw.settings || {});
    if (!trainingClasses(src.classes, settings.classes).length) throw fail('The class filter selects no classes', 400);
    const nodeId = raw.nodeId == null ? null : (typeof raw.nodeId === 'string' && UUID.test(raw.nodeId) ? raw.nodeId : (() => { throw fail('nodeId must be a UUID', 400); })());
    const id = randomUUID(), dir = dirFor(id), controller = new AbortController(), signal = controller.signal;
    fs.mkdirSync(dir, {recursive: true});
    const job = {id, state: 'processing', stage: 'Verifying model-node run', started: now(), request: {runId: src.runId, nodeId, settings, captureId: src.captureId, topic: src.topic}, _proof: {}};
    jobs.set(id, job); controllers.set(id, controller); persist(job);
    const task = Promise.resolve().then(async () => {
      try {
        await modelNodes.validate(src.runId); // full sha256 rehash of every sealed model-node artifact + weights
        signal.throwIfAborted();
        const selected = trainingClasses(src.classes, settings.classes), outputs = new Set(settings.outputs);
        if (!selected.length) throw fail('The class filter selects no classes', 400);
        const ds = path.join(dir, 'dataset');
        for (const sub of ['images', ...(outputs.has('colored') ? ['colored'] : []), ...(outputs.has('masked') ? ['masks'] : []), ...(outputs.has('json') ? ['labels'] : [])]) fs.mkdirSync(path.join(ds, sub), {recursive: true});
        if (outputs.has('masked') && settings.binaryMasks) for (const c of selected) fs.mkdirSync(path.join(ds, 'masks', 'binary', safeName(c.name)), {recursive: true});
        const nameOf = new Map(selected.map(c => [c.modelClassId, c.name])), trainOf = new Map(selected.map(c => [c.modelClassId, c]));
        job.result = {classes: selected.map(c => ({id: c.trainId, name: c.name, maskValue: c.maskValue, categoryId: c.categoryId, modelClassId: c.modelClassId, color: c.color}))};
        const rows = [], coco = {images: [], annotations: []};
        let annotationId = 1;
        job.total = src.frames.length;
        for (const frame of src.frames) {
          signal.throwIfAborted();
          job.stage = 'Writing frames'; job.completed = rows.length;
          const instances = frameInstances(src, frame, settings), counts = countByClass(instances, selected);
          const namedCounts = Object.fromEntries(selected.map(c => [c.name, counts[c.modelClassId]]));
          const stem = String(frame.sourceOrdinal).padStart(6, '0'), fileName = stem + '.png';
          const inputBytes = readSealed(src.runId, frame.input, frame.inputSha256);
          fs.writeFileSync(path.join(ds, 'images', fileName), inputBytes, {flag: 'wx'});
          const row = {frame, fileName, counts, namedCounts, total: instances.length,
            instances: instances.map(i => ({classId: trainOf.get(i.classId).trainId, modelClassId: i.classId, name: nameOf.get(i.classId), score: i.score, area: i.area, bbox: i.bbox, geometry: i.geometry, polygon: i.polygon.map(([x, y]) => [Math.round(x * 100) / 100, Math.round(y * 100) / 100])}))};
          if (outputs.has('colored')) { row.coloredFile = 'dataset/colored/' + fileName; fs.writeFileSync(path.join(dir, row.coloredFile), coloredFrame(src, frame, settings, selected, instances), {flag: 'wx'}); }
          if (outputs.has('masked')) {
            row.maskFile = 'dataset/masks/' + fileName;
            fs.writeFileSync(path.join(dir, row.maskFile), encodeGrayPng(frame.width, frame.height, classIndexMask(frame.width, frame.height, instances, selected)), {flag: 'wx'});
            if (settings.binaryMasks) for (const c of selected) fs.writeFileSync(path.join(ds, 'masks', 'binary', safeName(c.name), fileName), encodeGrayPng(frame.width, frame.height, binaryClassMask(frame.width, frame.height, instances, c.modelClassId)), {flag: 'wx'});
          }
          if (outputs.has('json')) {
            fs.writeFileSync(path.join(ds, 'labels', stem + '.txt'), yoloSegLabel(instances, frame.width, frame.height, selected), {flag: 'wx'});
            const imageId = rows.length + 1;
            coco.images.push({id: imageId, file_name: 'images/' + fileName, width: frame.width, height: frame.height, source_ordinal: frame.sourceOrdinal, timestamp_ns: frame.timestampNs, counts: namedCounts, total: instances.length});
            for (const inst of instances) coco.annotations.push({id: annotationId++, image_id: imageId, category_id: trainOf.get(inst.classId).categoryId, segmentation: cocoPolygon(inst, frame.width, frame.height),
              area: inst.area, bbox: inst.bbox, iscrowd: 0, score: inst.score, geometry: inst.geometry});
          }
          rows.push(row);
        }
        signal.throwIfAborted(); job.completed = rows.length; job.stage = 'Writing dataset metadata';
        const perFrame = rows.map((r, i) => ({frame: i + 1, sourceOrdinal: r.frame.sourceOrdinal, timestampNs: r.frame.timestampNs, fileName: 'images/' + r.fileName, counts: r.counts, total: r.total}));
        const totals = Object.fromEntries(selected.map(c => [c.name, rows.reduce((n, r) => n + r.counts[c.modelClassId], 0)]));
        const provenance = {schema: 'arachnid.annotation-export/v1', exportId: id, created: now(), modelNodeRun: {id: src.runId, captureId: src.captureId, topic: src.topic, model: src.model, runConfidence: src.runConfidence, sourceKind: src.kind},
          settings, effectiveConfidence: Math.max(settings.confidence, src.runConfidence),
          frames: rows.map(r => ({file: 'images/' + r.fileName, sourceOrdinal: r.frame.sourceOrdinal, timestampNs: r.frame.timestampNs, logTime: r.frame.logTime, publishTime: r.frame.publishTime, sequence: r.frame.sequence, inputSha256: r.frame.inputSha256, predictionSha256: r.frame.dataSha256}))};
        const classesJson = {background: {value: 0, name: 'background'}, classes: job.result.classes, note: 'id = YOLO class id; maskValue = pixel value in masks/*.png (0 = background); categoryId = COCO category_id; modelClassId = index in the source model'};
        fs.writeFileSync(path.join(ds, 'classes.json'), JSON.stringify(classesJson, null, 2));
        fs.writeFileSync(path.join(ds, 'counts.csv'), countsCsv(perFrame, selected));
        if (outputs.has('json')) {
          const categories = selected.map(c => ({id: c.categoryId, name: c.name, supercategory: 'annotation', model_class_id: c.modelClassId}));
          fs.writeFileSync(path.join(ds, 'annotations.json'), JSON.stringify({info: {description: `ARACHNID annotation export · ${src.model.id} · ${src.topic}`, version: '1.0', date_created: provenance.created, arachnid: {exportId: id, modelNodeRunId: src.runId, settings}},
            licenses: [], images: coco.images, annotations: coco.annotations, categories,
            counts: {classes: selected.map(c => c.name), perFrame: perFrame.map(f => ({image_id: f.frame, file_name: f.fileName, source_ordinal: f.sourceOrdinal, counts: Object.fromEntries(selected.map(c => [c.name, f.counts[c.modelClassId]])), total: f.total})), totals}}));
          fs.writeFileSync(path.join(ds, 'data.yaml'), `# Ultralytics YOLO-seg dataset (ARACHNID annotation export ${id})\npath: .\ntrain: images\nval: images\nnames:\n${selected.map(c => `  ${c.trainId}: ${JSON.stringify(c.name)}`).join('\n')}\n`);
        }
        fs.writeFileSync(path.join(ds, 'manifest.json'), JSON.stringify(provenance, null, 2));
        signal.throwIfAborted(); job.stage = 'Writing and reopening indexed MCAP';
        const mcap = await writeMcap(dir, job, src, rows, signal);
        // Seal every exported file (dataset + MCAP).
        job.stage = 'Sealing export';
        const artifacts = {}, walk = rel => { for (const e of fs.readdirSync(path.join(dir, rel), {withFileTypes: true})) { const r = rel ? rel + '/' + e.name : e.name; if (e.isDirectory()) walk(r); else if (e.isFile() && r !== 'job.json') artifacts[r] = null; } };
        walk('');
        for (const relative of Object.keys(artifacts)) { signal.throwIfAborted(); const file = path.join(dir, relative), before = fileSignature(file), sha256 = await hashFile(file, signal); if (!sameFileSignature(before, fileSignature(file))) throw fail('Export changed while sealing'); artifacts[relative] = {sha256, fileSignature: before, bytes: fs.statSync(file).size}; }
        // The model run must still be the one we read from.
        const after = modelNodes.get(src.runId); if (after.state !== 'done' || after.finished !== src.job.finished) throw fail('Model-node run changed during export; export again', 409);
        job._proof.artifacts = artifacts;
        const capture = src.job.output?.name ? path.basename(src.job.output.name, '.mcap') : 'recording';
        const output = await registerOutput({id: 'annotations-' + id, name: `${capture.replace(/-json$/, '')}-annotations.mcap`, kind: 'mcap', path: path.join(dir, 'output.mcap'),
          source: `Annotation node · ${settings.outputs.join(' + ')} · ${src.topic}`, runId: id, sourceCaptureId: src.captureId, sourceTopic: src.topic, modelNodeRunId: src.runId, frameCount: rows.length, topics: mcap.topics});
        if (!output || output.id !== 'annotations-' + id || output.kind !== 'mcap') throw fail('registerOutput must return the annotation MCAP catalog item');
        checkSealed(job);
        Object.assign(job, {state: 'done', stage: 'Verified', completed: rows.length, total: rows.length, finished: now(), output: clone(output), datasetDir: ds,
          result: {...job.result, frameCount: rows.length, framesWithDetections: rows.filter(r => r.total).length, instances: rows.reduce((n, r) => n + r.total, 0), totals, outputs: settings.outputs,
            effectiveConfidence: provenance.effectiveConfidence, topics: mcap.topics, verified: mcap.verified, files: Object.keys(artifacts).filter(r => r.startsWith('dataset/')).length,
            bytes: Object.entries(artifacts).filter(([r]) => r.startsWith('dataset/')).reduce((n, [, a]) => n + a.bytes, 0)},
          artifacts: {dataset: `/api/annotations/exports/${id}/dataset.tar`, mcap: artifactUrl(id, 'output.mcap'), counts: artifactUrl(id, 'dataset/counts.csv'), classes: artifactUrl(id, 'dataset/classes.json'),
            manifest: artifactUrl(id, 'dataset/manifest.json'), ...(outputs.has('json') ? {coco: artifactUrl(id, 'dataset/annotations.json')} : {})}});
      } catch (error) {
        clearOutput(job); Object.assign(job, {state: signal.aborted ? 'cancelled' : 'failed', stage: signal.aborted ? 'Cancelled' : 'Failed', error: signal.aborted ? 'Annotation export cancelled' : error.message, finished: now()});
        fs.rmSync(path.join(dir, 'output.mcap'), {force: true}); fs.rmSync(path.join(dir, 'dataset'), {recursive: true, force: true});
      } finally {
        try { persist(job); } finally { tasks.delete(id); controllers.delete(id); }
      }
    });
    tasks.set(id, task); task.catch(() => {});
    return publicJob(job);
  }
  function cancel(id) { const job = getInternal(id); if (controllers.has(id)) { job.stage = 'Cancelling'; controllers.get(id).abort(Error('Annotation export cancelled')); } return publicJob(job); }
  function artifact(id, relative) {
    const job = getInternal(id);
    if (job.state !== 'done') throw fail('Export has no completed, verified files', 409);
    if (typeof relative !== 'string' || !Object.hasOwn(job._proof.artifacts, relative)) throw fail('Unknown annotation export file', 404);
    return path.join(dirFor(id), relative);
  }
  /** Files of the dataset folder for a streamed tar (paths inside the archive start with the folder name). */
  function datasetArchive(id) {
    const job = getInternal(id);
    if (job.state !== 'done') throw fail('Export has no completed, verified files', 409);
    const folder = `annotations-${id.slice(0, 8)}`, dir = dirFor(id), dirs = new Set(), files = [];
    for (const [relative, proof] of Object.entries(job._proof.artifacts).sort(([a], [b]) => a.localeCompare(b))) {
      if (!relative.startsWith('dataset/')) continue;
      const name = folder + '/' + relative.slice('dataset/'.length), parts = name.split('/');
      for (let i = 1; i < parts.length; i++) { const d = parts.slice(0, i).join('/') + '/'; if (!dirs.has(d)) { dirs.add(d); files.push({name: d, directory: true, size: 0}); } }
      files.push({name, file: path.join(dir, relative), size: proof.bytes, fileSignature: proof.fileSignature});
    }
    return {name: folder + '.tar', files, size: tarSize(files)};
  }
  async function writeArchive(id, stream) {
    const archive = datasetArchive(id), write = bytes => new Promise((resolve, reject) => stream.write(bytes, error => error ? reject(error) : resolve()));
    for (const entry of archive.files) {
      await write(tarHeader(entry.name, entry.size, {directory: entry.directory, mtime: Date.now() / 1000}));
      if (entry.directory) continue;
      if (!sameFileSignature(entry.fileSignature, fileSignature(entry.file))) throw fail('Exported file changed; export again', 409);
      for await (const bytes of fs.createReadStream(entry.file)) await write(bytes);
      const pad = tarPadding(entry.size); if (pad) await write(Buffer.alloc(pad));
    }
    await write(Buffer.alloc(1024));
  }
  return {source: runId => publicSource(source(runId)), summary, renderFrame, submit, get, list, cancel, artifact, datasetArchive, writeArchive,
    eligibleRuns: captureId => listModelRuns(captureId).filter(j => j.state === 'done' && j.request.output === 'json' && ['segment', 'detect'].includes(j.result?.model?.task)),
    stopAccepting: () => { accepting = false; }, managedGroup: {label: 'Annotation exports', tasks, controllers, timeoutMs: 6000}};
}
