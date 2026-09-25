// Annotation node endpoints for the web build (same routes and JSON shapes as the Mac server's
// glass/annotation-node-service.mjs, answered in the browser):
//   GET  /api/annotations/runs?captureId=              finished in-browser runs with instances
//   GET  /api/annotations/source/:runId?settings        per-frame counts at threshold / classes / min area
//   GET  /api/annotations/source/:runId/frames/:i.png   colored overlay + legend (or &product=mask)
//   POST /api/annotations/exports                       training export job (colored / masked / json)
//   GET  /api/annotations/exports[?runId=] | /:id       job state
//   POST /api/annotations/exports/:id/cancel
//   GET  /api/annotations/exports/:id/dataset.tar       the dataset folder as a ustar archive (download)
//   GET  /api/annotations/exports/:id/artifact?path=    one exported file
// The source is an in-browser model run (web/sw/model-runs.js) whose per-frame input PNGs sit in
// IndexedDB. All geometry, counting, rasters and training formats come from glass/annotation-core.mjs
// (the same pure code the Mac exporter uses); PNGs are written by glass/webgpu/png.js (8-bit grey
// masks, RGB images). The Mac export's indexed MCAP is not produced here (no catalog to register it in).
import {
  normalizeAnnotationSettings, trainingClasses, instancesFromPrediction, instancesFromSemantic, filterInstances,
  countByClass, classIndexMask, binaryClassMask, renderColored, yoloSegLabel, cocoPolygon, countsCsv,
  tarHeader, tarPadding, colorHex,
} from '../../glass/annotation-core.mjs';
import {encodePng, decodePng, toRgba, rgbaToRgb, sha256Hex} from '../../glass/webgpu/png.js';

const UUID = /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/i;
const fail = (message, status = 400) => Object.assign(new Error(message), {statusCode: status});
const now = () => new Date().toISOString();
const clone = value => JSON.parse(JSON.stringify(value));
const safeName = name => String(name).replace(/[^A-Za-z0-9_-]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 60) || 'class';
const text = value => new TextEncoder().encode(value);
function lru(limit) { const map = new Map(); return {get(k) { if (!map.has(k)) return undefined; const v = map.get(k); map.delete(k); map.set(k, v); return v; }, set(k, v) { map.delete(k); map.set(k, v); while (map.size > limit) map.delete(map.keys().next().value); return v; }}; }

/** Query `classes=0,2` / `confidence=` / `minArea=` (same parser as the Mac service). */
export function settingsFromQuery(get) {
  const raw = {};
  if (get('confidence') != null) raw.confidence = Number(get('confidence'));
  if (get('minArea') != null) raw.minArea = Number(get('minArea'));
  const classes = get('classes');
  if (classes != null && classes !== 'all') raw.classes = classes === '' ? [] : classes.split(',').map(Number);
  return raw;
}

/** Uncompressed ustar archive of [{name, bytes}] under `folder/` (directories added), as a Blob. */
export function tarBlob(folder, files) {
  const parts = [], dirs = new Set();
  for (const f of [...files].sort((a, b) => a.name.localeCompare(b.name))) {
    const name = folder + '/' + f.name, segments = name.split('/');
    for (let i = 1; i < segments.length; i++) { const d = segments.slice(0, i).join('/') + '/'; if (!dirs.has(d)) { dirs.add(d); parts.push(tarHeader(d, 0, {directory: true, mtime: Date.now() / 1000})); } }
    parts.push(tarHeader(name, f.bytes.length, {mtime: Date.now() / 1000}), f.bytes);
    const pad = tarPadding(f.bytes.length); if (pad) parts.push(new Uint8Array(pad));
  }
  parts.push(new Uint8Array(1024));
  return new Blob(parts, {type: 'application/x-tar'});
}

export function createWebAnnotations({getRun, listRuns, blobs, exportsTable}) {
  const sources = new Map(), predictions = lru(600), rasters = lru(24), semanticInstances = lru(256);
  const jobs = new Map(), controllers = new Map();

  async function blob(key) { const b = await blobs.get(key); if (!b) throw fail('Frame data of this run is no longer stored in this browser; rerun the NN node', 409); return new Uint8Array(await b.arrayBuffer()); }

  // ---------------- source (a finished in-browser model run) ----------------
  async function source(runId) {
    if (typeof runId !== 'string' || !UUID.test(runId)) throw fail('Choose a completed model-node run');
    const job = await getRun(runId);
    if (!job) throw fail('Unknown model-node run', 404);
    if (job.state !== 'done') throw fail(job.error || 'The model-node run has no output yet', 409);
    const cacheKey = `${runId}:${job.finished}`;
    if (sources.get(runId)?.cacheKey === cacheKey) return sources.get(runId);
    const result = job.result || {}, classes = (result.model?.classes || []).map(String);
    if (!classes.length) throw fail('Model run declares no classes', 409);
    const frames = (result.frames || []).map((f, index) => ({index, key: f.key, sourceOrdinal: f.sourceOrdinal, timestampNs: String(f.timestampNs), width: f.width, height: f.height,
      inputSha256: f.inputSha256, prediction: f.prediction || null, semantic: !!f.semantic, hasInput: f.input === 'blob:input'}));
    if (!frames.length) throw fail('Model-node run has no frames', 409);
    const kind = frames[0].prediction ? 'instance' : frames[0].semantic ? 'semantic' : null;
    if (!kind) throw fail('Model-node run has neither instance predictions nor semantic rasters', 409);
    const value = {cacheKey, runId, job, kind, task: 'segment', classes, frames, runConfidence: Number.isFinite(job.request.confidence) ? job.request.confidence : 0,
      captureId: job.request.captureId, topic: job.request.topic,
      model: {id: job.request.modelId, name: result.model?.id || String(job.request.modelId).split('/').at(-1), sha256: result.model?.sha256 ?? null, framework: result.model?.framework, architecture: result.model?.kind, task: 'segment'}};
    sources.set(runId, value);
    return value;
  }
  function publicSource(src) {
    return {runId: src.runId, kind: src.kind, task: src.task, captureId: src.captureId, topic: src.topic, runConfidence: src.runConfidence, model: clone(src.model),
      classes: src.classes.map((name, id) => ({id, name, color: colorHex(id)})), frameCount: src.frames.length, webBuild: true};
  }
  async function frameInstances(src, frame, settings) {
    if (src.kind === 'instance') {
      const key = `${src.cacheKey}:${frame.index}`;
      const all = predictions.get(key) || predictions.set(key, instancesFromPrediction(frame.prediction, {width: frame.width, height: frame.height, classCount: src.classes.length}));
      return filterInstances(all, settings);
    }
    const key = `${src.cacheKey}:${frame.index}:${settings.confidence}:${settings.minArea}:${settings.classes?.join(',') ?? 'all'}`;
    const cached = semanticInstances.get(key); if (cached) return cached;
    let raster = rasters.get(`${src.cacheKey}:${frame.index}`);
    if (!raster) {
      const labels = await decodePng(await blob(`run:${src.runId}:${frame.index}:labels`)), conf = await decodePng(await blob(`run:${src.runId}:${frame.index}:confidence`));
      if (labels.width !== frame.width || conf.width !== frame.width || labels.channels !== 1) throw fail('Semantic rasters differ from the native frame size', 409);
      raster = rasters.set(`${src.cacheKey}:${frame.index}`, {labels: labels.data, confidence: conf.data});
    }
    return semanticInstances.set(key, filterInstances(instancesFromSemantic({...raster, width: frame.width, height: frame.height, classCount: src.classes.length}, settings), settings));
  }
  const settingsFor = (src, raw) => normalizeAnnotationSettings(raw, src.classes.length);
  const frameAt = (src, index) => { if (!Number.isSafeInteger(index) || index < 0 || index >= src.frames.length) throw fail('Frame index is outside this model-node run', 404); return src.frames[index]; };

  async function summary(runId, raw = {}) {
    const src = await source(runId), settings = settingsFor(src, raw), selected = trainingClasses(src.classes, settings.classes);
    const totals = Object.fromEntries(selected.map(c => [c.modelClassId, 0])), frames = [];
    for (const frame of src.frames) {
      const instances = await frameInstances(src, frame, settings), counts = countByClass(instances, selected);
      for (const [k, v] of Object.entries(counts)) totals[k] += v;
      frames.push({index: frame.index, sourceOrdinal: frame.sourceOrdinal, timestampNs: frame.timestampNs, width: frame.width, height: frame.height,
        counts, total: instances.length, instances: instances.map(i => ({classId: i.classId, score: i.score, area: i.area, bbox: i.bbox, geometry: i.geometry}))});
    }
    return {source: publicSource(src), settings, effectiveConfidence: Math.max(settings.confidence, src.runConfidence), selected, frames, totals,
      framesWithDetections: frames.filter(f => f.total).length, total: frames.reduce((n, f) => n + f.total, 0)};
  }
  async function inputBytes(src, frame) {
    const bytes = await blob(`run:${src.runId}:${frame.index}:input`);
    if (frame.inputSha256 && await sha256Hex(bytes) !== frame.inputSha256) throw fail('Stored frame differs from the one the model saw; rerun the NN node', 409);
    return bytes;
  }
  async function coloredPng(src, frame, settings, selected, instances, input) {
    const rgba = toRgba(await decodePng(input || await inputBytes(src, frame)));
    renderColored(rgba, frame.width, frame.height, instances, selected, {title: `FRAME ${frame.sourceOrdinal + 1}  CONF>=${Math.max(settings.confidence, src.runConfidence).toFixed(2)}`});
    return encodePng(frame.width, frame.height, 3, rgbaToRgb(rgba));
  }
  async function renderFrame(runId, index, raw = {}, product = 'colored') {
    const src = await source(runId), settings = settingsFor(src, raw), selected = trainingClasses(src.classes, settings.classes), frame = frameAt(src, index);
    const instances = await frameInstances(src, frame, settings);
    if (product === 'mask') return encodePng(frame.width, frame.height, 1, classIndexMask(frame.width, frame.height, instances, selected));
    if (product !== 'colored') throw fail('Unknown preview product');
    return coloredPng(src, frame, settings, selected, instances);
  }

  // ---------------- export jobs ----------------
  const publicJob = job => clone(job);
  const artifactUrl = (id, relative) => `/api/annotations/exports/${id}/artifact?path=${relative.split('/').map(encodeURIComponent).join('/')}`;
  const save = job => exportsTable.put(clone(job)).catch(() => {});
  async function getInternal(id) {
    if (typeof id !== 'string' || !UUID.test(id)) throw fail('Unknown annotation export', 404);
    if (!jobs.has(id)) {
      const job = await exportsTable.get(id);
      if (!job) throw fail('Unknown annotation export', 404);
      if (['processing', 'cancelling'].includes(job.state)) Object.assign(job, {state: 'failed', stage: 'Failed', error: 'The browser backend restarted before this export completed', finished: now()});
      jobs.set(id, job);
    }
    return jobs.get(id);
  }
  async function list(runId) {
    for (const job of await exportsTable.all()) if (!jobs.has(job.id)) await getInternal(job.id).catch(() => {});
    return [...jobs.values()].filter(j => runId == null || j.request.runId === runId).sort((a, b) => b.started.localeCompare(a.started)).map(publicJob);
  }

  async function submit(raw) {
    if (controllers.size) throw fail('An annotation export is already running; wait or cancel it first', 409);
    if (!raw || typeof raw !== 'object') throw fail('Expected an annotation export request');
    const src = await source(raw.runId), settings = settingsFor(src, raw.settings || {});
    if (!trainingClasses(src.classes, settings.classes).length) throw fail('The class filter selects no classes');
    const nodeId = raw.nodeId == null ? null : (typeof raw.nodeId === 'string' && UUID.test(raw.nodeId) ? raw.nodeId : (() => { throw fail('nodeId must be a UUID'); })());
    const id = crypto.randomUUID(), controller = new AbortController(), signal = controller.signal;
    const job = {id, state: 'processing', stage: 'Reading model-node run', started: now(), request: {runId: src.runId, nodeId, settings, captureId: src.captureId, topic: src.topic}, webBuild: true};
    jobs.set(id, job); controllers.set(id, controller); await save(job);
    const task = (async () => {
      try {
        const selected = trainingClasses(src.classes, settings.classes), outputs = new Set(settings.outputs);
        const nameOf = new Map(selected.map(c => [c.modelClassId, c.name])), trainOf = new Map(selected.map(c => [c.modelClassId, c]));
        job.result = {classes: selected.map(c => ({id: c.trainId, name: c.name, maskValue: c.maskValue, categoryId: c.categoryId, modelClassId: c.modelClassId, color: c.color}))};
        const files = [], rows = [], coco = {images: [], annotations: []}, add = (name, bytes) => files.push({name, bytes});
        let annotationId = 1;
        job.total = src.frames.length;
        for (const frame of src.frames) {
          signal.throwIfAborted();
          job.stage = 'Writing frames'; job.completed = rows.length;
          const instances = await frameInstances(src, frame, settings), counts = countByClass(instances, selected);
          const namedCounts = Object.fromEntries(selected.map(c => [c.name, counts[c.modelClassId]]));
          const stem = String(frame.sourceOrdinal).padStart(6, '0'), fileName = stem + '.png';
          const input = await inputBytes(src, frame);
          add('images/' + fileName, input);
          if (outputs.has('colored')) add('colored/' + fileName, await coloredPng(src, frame, settings, selected, instances, input));
          if (outputs.has('masked')) {
            add('masks/' + fileName, await encodePng(frame.width, frame.height, 1, classIndexMask(frame.width, frame.height, instances, selected)));
            if (settings.binaryMasks) for (const c of selected) add(`masks/binary/${safeName(c.name)}/${fileName}`, await encodePng(frame.width, frame.height, 1, binaryClassMask(frame.width, frame.height, instances, c.modelClassId)));
          }
          if (outputs.has('json')) {
            add('labels/' + stem + '.txt', text(yoloSegLabel(instances, frame.width, frame.height, selected)));
            const imageId = rows.length + 1;
            coco.images.push({id: imageId, file_name: 'images/' + fileName, width: frame.width, height: frame.height, source_ordinal: frame.sourceOrdinal, timestamp_ns: frame.timestampNs, counts: namedCounts, total: instances.length});
            for (const inst of instances) coco.annotations.push({id: annotationId++, image_id: imageId, category_id: trainOf.get(inst.classId).categoryId, segmentation: cocoPolygon(inst, frame.width, frame.height),
              area: inst.area, bbox: inst.bbox, iscrowd: 0, score: inst.score, geometry: inst.geometry});
          }
          rows.push({frame, fileName, counts, namedCounts, total: instances.length,
            predictionSha256: frame.prediction ? await sha256Hex(text(JSON.stringify(frame.prediction))) : null,
            instances: instances.map(i => ({classId: trainOf.get(i.classId).trainId, modelClassId: i.classId, name: nameOf.get(i.classId), score: i.score, area: i.area, bbox: i.bbox}))});
        }
        signal.throwIfAborted(); job.completed = rows.length; job.stage = 'Writing dataset metadata';
        const perFrame = rows.map((r, i) => ({frame: i + 1, sourceOrdinal: r.frame.sourceOrdinal, timestampNs: r.frame.timestampNs, fileName: 'images/' + r.fileName, counts: r.counts, total: r.total}));
        const totals = Object.fromEntries(selected.map(c => [c.name, rows.reduce((n, r) => n + r.counts[c.modelClassId], 0)]));
        const provenance = {schema: 'arachnid.annotation-export/v1', exportId: id, created: now(), builtBy: 'web build (in-browser)',
          modelNodeRun: {id: src.runId, captureId: src.captureId, topic: src.topic, model: src.model, runConfidence: src.runConfidence, sourceKind: src.kind, runtime: src.job.result?.model?.runtime, tiling: src.job.request?.tiling || null},
          settings, effectiveConfidence: Math.max(settings.confidence, src.runConfidence),
          frames: rows.map(r => ({file: 'images/' + r.fileName, sourceOrdinal: r.frame.sourceOrdinal, timestampNs: r.frame.timestampNs, inputSha256: r.frame.inputSha256, predictionSha256: r.predictionSha256}))};
        const classesJson = {background: {value: 0, name: 'background'}, classes: job.result.classes, note: 'id = YOLO class id; maskValue = pixel value in masks/*.png (0 = background); categoryId = COCO category_id; modelClassId = index in the source model'};
        add('classes.json', text(JSON.stringify(classesJson, null, 2)));
        add('counts.csv', text(countsCsv(perFrame, selected)));
        if (outputs.has('json')) {
          const categories = selected.map(c => ({id: c.categoryId, name: c.name, supercategory: 'annotation', model_class_id: c.modelClassId}));
          add('annotations.json', text(JSON.stringify({info: {description: `ARACHNID annotation export · ${src.model.id} · ${src.topic}`, version: '1.0', date_created: provenance.created, arachnid: {exportId: id, modelNodeRunId: src.runId, settings}},
            licenses: [], images: coco.images, annotations: coco.annotations, categories,
            counts: {classes: selected.map(c => c.name), perFrame: perFrame.map(f => ({image_id: f.frame, file_name: f.fileName, source_ordinal: f.sourceOrdinal, counts: Object.fromEntries(selected.map(c => [c.name, f.counts[c.modelClassId]])), total: f.total})), totals}})));
          add('data.yaml', text(`# Ultralytics YOLO-seg dataset (ARACHNID annotation export ${id})\npath: .\ntrain: images\nval: images\nnames:\n${selected.map(c => `  ${c.trainId}: ${JSON.stringify(c.name)}`).join('\n')}\n`));
        }
        add('manifest.json', text(JSON.stringify(provenance, null, 2)));
        signal.throwIfAborted(); job.stage = 'Sealing and archiving';
        const artifacts = {};
        for (const f of files) artifacts[f.name] = {sha256: await sha256Hex(f.bytes), bytes: f.bytes.length};
        const folder = `annotations-${id.slice(0, 8)}`, tar = tarBlob(folder, files);
        await blobs.setMany([[`export:${id}:tar`, tar], ...files.filter(f => /\.(json|csv|yaml)$/.test(f.name)).map(f => [`export:${id}:file:${f.name}`, new Blob([f.bytes])])]);
        signal.throwIfAborted();
        Object.assign(job, {state: 'done', stage: 'Verified', completed: rows.length, total: rows.length, finished: now(), output: null, datasetDir: `${folder}.tar (browser download)`,
          sealed: artifacts,
          result: {...job.result, frameCount: rows.length, framesWithDetections: rows.filter(r => r.total).length, instances: rows.reduce((n, r) => n + r.total, 0), totals, outputs: settings.outputs,
            effectiveConfidence: provenance.effectiveConfidence, files: files.length, bytes: files.reduce((n, f) => n + f.bytes.length, 0), archiveBytes: tar.size, verified: {ok: true, sha256: true, mcap: 'not produced in the web build'}},
          artifacts: {dataset: `/api/annotations/exports/${id}/dataset.tar`, counts: artifactUrl(id, 'counts.csv'), classes: artifactUrl(id, 'classes.json'), manifest: artifactUrl(id, 'manifest.json'),
            ...(outputs.has('json') ? {coco: artifactUrl(id, 'annotations.json')} : {})}});
      } catch (error) {
        Object.assign(job, {state: signal.aborted ? 'cancelled' : 'failed', stage: signal.aborted ? 'Cancelled' : 'Failed', error: signal.aborted ? 'Annotation export cancelled' : error.message, finished: now()});
      } finally { controllers.delete(id); await save(job); }
    })();
    task.catch(() => {});
    return {job: publicJob(job), task};
  }
  async function cancel(id) { const job = await getInternal(id); if (controllers.has(id)) { job.stage = 'Cancelling'; job.state = 'cancelling'; controllers.get(id).abort(); } return publicJob(job); }
  async function file(id, relative) {
    const job = await getInternal(id);
    if (job.state !== 'done') throw fail('Export has no completed, verified files', 409);
    if (relative === ':tar') { const tar = await blobs.get(`export:${id}:tar`); if (!tar) throw fail('Export archive is no longer stored in this browser', 410); return {blob: tar, name: `annotations-${id.slice(0, 8)}.tar`}; }
    if (typeof relative !== 'string' || !Object.hasOwn(job.sealed || {}, relative)) throw fail('Unknown annotation export file', 404);
    const b = await blobs.get(`export:${id}:file:${relative}`);
    if (!b) throw fail('Only the dataset archive and its JSON/CSV files are served individually in the web build', 404);
    return {blob: b, name: relative.split('/').at(-1)};
  }
  async function eligibleRuns(captureId) {
    return (await listRuns(captureId)).filter(j => j.state === 'done' && j.result?.frames?.length && j.result?.model?.task === 'segment');
  }
  return {source: async runId => publicSource(await source(runId)), summary, renderFrame, submit, get: async id => publicJob(await getInternal(id)), list, cancel, file, eligibleRuns};
}
