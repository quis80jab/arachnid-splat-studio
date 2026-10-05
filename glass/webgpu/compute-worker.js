// In-browser compute worker: Depth Anything + segmentation on the visitor's GPU (WebGPU via
// onnxruntime-web), with the JS depth grounding. Module worker; one instance owns the GPU sessions.
//
// Protocol (postMessage {id, type, ...} -> {id, ok, result|error}):
//   init    {ortUrl?}                         -> {backend, adapter, features, limits}
//   load    {model}  (entry of models.json)   -> {bytes, fromCache, fetchMs, createMs, provider}
//   depth   {modelId, bitmap, sensor?, sensorWidth?, sensorHeight?}
//           -> {width, height, relative:Float32Array (native res), grounded?:{fit, metric}, refusal?, timings}
//   segment {modelId, bitmap, conf, key?, tiling?: {grid:[cols,rows]|null, overlap, merge:'nms'|'stitch', nmsIou}}
//           -> instance: {kind:'instance', frame (model-node/v1 JSON), labels, mask, timings}
//              semantic: {kind:'semantic', labels, confidence, stats, timings}
//   unload  {modelId}
import {groundFrame, resizeDepth, GroundingRefusal} from './depth-ground.js';
import {letterbox, rgbaToChw, IMAGENET, yoloSegInstances, offsetInstances, composeInstances, segformerProbs, labelsFromProbs, modelNodeFrame, da3Preprocess, bilinearResizeRGBA, pilBilinearResizeRGBA, bilinearChwFloat, rfdetrInstances} from './seg-post.js';
import {normalizeTiling, tileGrid, mergeNms, createStitcher} from './tiling.js';

const DEFAULT_ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/';
let ort = null, gpuInfo = null;
const sessions = new Map(); // modelId -> {session, model, provider}
const CACHE = 'arachnid-webgpu-models-v1';

async function init({ortUrl = DEFAULT_ORT} = {}) {
  if (!ort) {
    ort = await import(ortUrl + 'ort.webgpu.bundle.min.mjs').catch(() => import(ortUrl + 'ort.webgpu.min.mjs'));
    ort.env.wasm.wasmPaths = ortUrl;
    ort.env.logLevel = 'error';
  }
  if (!gpuInfo) {
    const adapter = await navigator.gpu?.requestAdapter({powerPreference: 'high-performance'});
    if (!adapter) gpuInfo = {backend: 'wasm', reason: 'navigator.gpu unavailable or no adapter'};
    else {
      const info = adapter.info || {};
      gpuInfo = {backend: 'webgpu', adapter: {vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description},
        features: [...adapter.features].sort(),
        limits: Object.fromEntries(['maxBufferSize', 'maxStorageBufferBindingSize', 'maxComputeWorkgroupStorageSize', 'maxComputeInvocationsPerWorkgroup', 'maxStorageBuffersPerShaderStage'].map(k => [k, adapter.limits[k]]))};
    }
  }
  return {...gpuInfo, ortVersion: ort.env.versions?.web || null};
}

const hex = buf => [...new Uint8Array(buf)].map(b => b.toString(16).padStart(2, '0')).join('');
// Cache API keyed by URL + sha256 (a re-exported model with the same URL never reuses stale bytes);
// downloads are verified against the manifest sha256 before they are cached or used.
async function fetchModel(url, onProgress, sha256 = null) {
  const key = sha256 ? `${url}${url.includes('?') ? '&' : '?'}sha256=${sha256}` : url;
  let cache = null;
  try { cache = await caches.open(CACHE); } catch {}
  const hit = cache && await cache.match(key);
  const t0 = performance.now();
  if (hit) { const buf = new Uint8Array(await hit.arrayBuffer()); return {buf, fromCache: true, fetchMs: performance.now() - t0}; }
  const res = await fetch(url);
  if (!res.ok) throw Error(`Model download failed: HTTP ${res.status} ${url}`);
  const total = Number(res.headers.get('content-length')) || 0, reader = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) { const {done, value} = await reader.read(); if (done) break; parts.push(value); got += value.length; onProgress?.(got, total); }
  const buf = new Uint8Array(got); let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }
  const fetchMs = performance.now() - t0;
  let verifyMs = null;
  if (sha256) {
    const tv = performance.now(), digest = hex(await crypto.subtle.digest('SHA-256', buf)); verifyMs = performance.now() - tv;
    if (digest !== sha256) throw Error(`Model ${url} sha256 ${digest.slice(0, 12)}… does not match the manifest ${sha256.slice(0, 12)}…`);
  }
  try { await cache?.put(key, new Response(buf, {headers: {'content-type': 'application/octet-stream'}})); } catch {}
  return {buf, fromCache: false, fetchMs, verifyMs};
}

async function load({model}, progress) {
  await init();
  if (sessions.has(model.id)) return {cached: true, provider: sessions.get(model.id).provider};
  const {buf, fromCache, fetchMs, verifyMs} = await fetchModel(model.url, (got, total) => progress({stage: 'download', got, total}), model.sha256 || null);
  const t0 = performance.now();
  const providers = gpuInfo.backend === 'webgpu' ? ['webgpu'] : ['wasm'];
  const session = await ort.InferenceSession.create(buf, {executionProviders: providers, graphOptimizationLevel: 'all',
    ...(model.freeDimensions ? {freeDimensionOverrides: model.freeDimensions} : {})});
  const createMs = performance.now() - t0;
  sessions.set(model.id, {session, model, provider: providers[0]});
  return {bytes: buf.length, fromCache, fetchMs, verifyMs, createMs, provider: providers[0], inputs: session.inputNames, outputs: session.outputNames};
}

function pixels(bitmap, w, h, {fill = null, dx = 0, dy = 0, dw = w, dh = h} = {}) {
  const canvas = new OffscreenCanvas(w, h), ctx = canvas.getContext('2d', {willReadFrequently: true});
  if (fill) { ctx.fillStyle = fill; ctx.fillRect(0, 0, w, h); }
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bitmap, dx, dy, dw, dh);
  return ctx.getImageData(0, 0, w, h).data;
}

async function run(entry, feeds) {
  const t0 = performance.now();
  const out = await entry.session.run(feeds);
  const result = {};
  for (const [k, t] of Object.entries(out)) { result[k] = {data: t.data instanceof Float32Array ? t.data : Float32Array.from(t.data), dims: t.dims}; t.dispose?.(); }
  return {out: result, ms: performance.now() - t0};
}

async function depth({modelId, bitmap, sensor, sensorWidth, sensorHeight}) {
  const entry = sessions.get(modelId); if (!entry) throw Error('Load the depth model first');
  const m = entry.model, [H, W] = m.input, width = bitmap.width, height = bitmap.height, timings = {};
  let t = performance.now();
  // DA3: same two-step INTER_AREA resize as the official InputProcessor; others: canvas resample.
  const rgba = m.preprocess === 'da3' ? da3Preprocess(pixels(bitmap, width, height), width, height, [H, W]) : pixels(bitmap, W, H);
  const x = rgbaToChw(rgba, W, H, IMAGENET);
  timings.preprocessMs = performance.now() - t;
  const {out, ms} = await run(entry, {[entry.session.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, H, W])});
  timings.inferenceMs = ms;
  t = performance.now();
  const d = out[m.depthOutput || entry.session.outputNames[0]];
  let pred = d.data;
  if (m.representation === 'disparity') { // DA2: relative inverse depth -> relative depth for display/grounding
    pred = Float32Array.from(pred, v => (v > 1e-6 ? 1 / v : 0));
  }
  const relative = resizeDepth(pred, W, H, width, height);
  timings.resizeMs = performance.now() - t;
  const result = {width, height, relative, modelWidth: W, modelHeight: H, representation: m.representation, timings};
  if (sensor) {
    t = performance.now();
    try {
      if (sensorWidth !== width || sensorHeight !== height) throw new GroundingRefusal('sensor depth must be registered to the colour frame resolution');
      const g = groundFrame(relative, sensor, {z16: false});
      result.grounded = {fit: g.fit, metric: g.metric};
    } catch (e) { if (e instanceof GroundingRefusal) result.refusal = e.message; else throw e; }
    timings.groundMs = performance.now() - t;
  }
  return result;
}

function cropRGBA(rgba, width, {x, y, w, h}) {
  if (x === 0 && y === 0 && w === width && rgba.length === w * h * 4) return rgba;
  const out = new Uint8ClampedArray(w * h * 4);
  for (let r = 0; r < h; r++) out.set(rgba.subarray(((y + r) * width + x) * 4, ((y + r) * width + x + w) * 4), r * w * 4);
  return out;
}

// One YOLO pass on an RGBA image (whole frame or a tile): Ultralytics letterbox (cv2 INTER_LINEAR into a
// 114-grey canvas), inference, instance decode in that image's pixel coordinates.
async function yoloPass(entry, rgba, width, height, conf, timings) {
  const m = entry.model, [H, W] = m.input, lb = letterbox(width, height, [H, W]);
  let t = performance.now();
  const small = bilinearResizeRGBA(rgba, width, height, lb.nw, lb.nh), boxed = new Uint8ClampedArray(H * W * 4).fill(114);
  for (let y = 0; y < lb.nh; y++) boxed.set(small.subarray(y * lb.nw * 4, (y + 1) * lb.nw * 4), ((y + lb.top) * W + lb.left) * 4);
  const x = rgbaToChw(boxed, W, H);
  timings.preprocessMs += performance.now() - t;
  const {out, ms} = await run(entry, {[entry.session.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, H, W])});
  timings.inferenceMs += ms;
  t = performance.now();
  const [o0, o1] = entry.session.outputNames;
  const r = yoloSegInstances({out0: out[o0].data, dims0: out[o0].dims, protos: out[o1].data, dimsP: out[o1].dims, classes: m.classes, width, height, box: lb, conf});
  timings.postprocessMs += performance.now() - t;
  return r;
}
// One RF-DETR pass: float bilinear resize (no antialias) + ImageNet, top-k query/class decode, whole-image masks.
async function rfdetrPass(entry, rgba, width, height, conf, timings) {
  const m = entry.model, [H, W] = m.input;
  let t = performance.now();
  const x = bilinearChwFloat(rgba, width, height, W, H, IMAGENET);
  timings.preprocessMs += performance.now() - t;
  const {out, ms} = await run(entry, {[entry.session.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, H, W])});
  timings.inferenceMs += ms;
  t = performance.now();
  const r = rfdetrInstances({dets: out.dets.data, logits: out.labels.data, dimsL: out.labels.dims, masks: out.masks.data, dimsM: out.masks.dims,
    classes: m.classes, width, height, conf, numSelect: m.numSelect || 300});
  timings.postprocessMs += performance.now() - t;
  return r;
}
// One SegFormer pass: HF SegformerImageProcessor (Pillow antialiased BILINEAR, 1/255, ImageNet), softmax
// probabilities upsampled back to the input image size.
async function segformerPass(entry, rgba, width, height, timings) {
  const m = entry.model, [H, W] = m.input;
  let t = performance.now();
  const x = rgbaToChw(pilBilinearResizeRGBA(rgba, width, height, W, H), W, H, IMAGENET);
  timings.preprocessMs += performance.now() - t;
  const {out, ms} = await run(entry, {[entry.session.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, H, W])});
  timings.inferenceMs += ms;
  t = performance.now();
  const lo = out[entry.session.outputNames[0]];
  if (lo.dims[1] !== m.classes.length) throw Error(`SegFormer logits have ${lo.dims[1]} channels, expected ${m.classes.length}`);
  const probs = segformerProbs({logits: lo.data, dims: lo.dims, width, height});
  timings.postprocessMs += performance.now() - t;
  return probs;
}

async function segment({modelId, bitmap, conf = 0.25, key = 'frame', tiling = null}) {
  const entry = sessions.get(modelId); if (!entry) throw Error('Load the segmentation model first');
  const m = entry.model, width = bitmap.width, height = bitmap.height, timings = {preprocessMs: 0, inferenceMs: 0, postprocessMs: 0};
  const kind = m.kind === 'yolo-seg' || m.kind === 'rfdetr-seg' ? 'instance' : m.kind === 'segformer' ? 'semantic' : null;
  if (!kind) throw Error('Unknown segmentation model kind ' + m.kind);
  const tile = normalizeTiling(tiling, kind);
  // Per-class confidence (tiling.perClassConf, class name -> gate), as tools/nn_tiling.py: the model runs at the
  // lowest gate and each class is gated after mapping. Applies with or without a tile grid.
  const perClassConf = tiling?.perClassConf && typeof tiling.perClassConf === 'object' ? tiling.perClassConf : null;
  const gateOf = cls => { const v = perClassConf?.[m.classes[cls]]; return Number.isFinite(v) ? v : conf; };
  const runConf = perClassConf ? Math.min(conf, ...Object.values(perClassConf).filter(Number.isFinite)) : conf;
  let t = performance.now();
  const rgba = pixels(bitmap, width, height);
  const tiles = tile ? tileGrid(width, height, tile) : [{index: 0, col: 0, row: 0, x: 0, y: 0, w: width, h: height}];
  timings.decodeMs = performance.now() - t;
  const tilingReport = tile ? {...tile, tiles: tiles.map(({index, x, y, w, h}) => ({index, x, y, w, h}))} : null;
  if (kind === 'instance') {
    let all = [], candidates = 0;
    for (const tl of tiles) {
      const r = await (m.kind === 'rfdetr-seg' ? rfdetrPass : yoloPass)(entry, cropRGBA(rgba, width, tl), tl.w, tl.h, runConf, timings);
      candidates += r.candidates;
      all.push(...offsetInstances(r.instances, tl.x, tl.y).map(i => (tile ? {...i, tile: tl.index} : i)));
    }
    t = performance.now();
    if (perClassConf) all = all.filter(i => i.score >= gateOf(i.cls));
    const before = all.length;
    if (tile?.merge === 'nms') all = mergeNms(all, tile.nmsIou);
    const comp = composeInstances(all, {width, height, classes: m.classes});
    timings.mergeMs = performance.now() - t;
    const frame = modelNodeFrame({key, width, height, classes: m.classes, predictions: comp.predictions,
      report: {runtime: 'onnxruntime-web', provider: entry.provider, model: m.id, conf, imgsz: m.input, candidates, timings,
        perClassConf, tiling: tilingReport && {...tilingReport, instancesBeforeMerge: before, instancesAfterMerge: all.length}}});
    // Per-instance crop masks (full-frame x0/y0), aligned with frame.predictions, for parity checks / exports.
    return {kind, frame, labels: comp.labels, mask: comp.mask, instanceMasks: all.map(i => i.crop), timings, tiling: frame.report.tiling};
  }
  let probs;
  if (!tile) probs = await segformerPass(entry, rgba, width, height, timings);
  else {
    const st = createStitcher(width, height, m.classes, tiles, tile.merge);
    for (const tl of tiles) st.add(tl, await segformerPass(entry, cropRGBA(rgba, width, tl), tl.w, tl.h, timings));
    t = performance.now(); probs = st.finish(); timings.mergeMs = performance.now() - t;
  }
  t = performance.now();
  const post = labelsFromProbs(probs, {width, height, classes: m.classes, conf, perClassConf});
  timings.postprocessMs += performance.now() - t;
  return {kind, labels: post.labels, confidence: post.confidence, stats: post.stats, classes: m.classes, timings, tiling: tilingReport};
}

const handlers = {init, load, depth, segment,
  unload: async ({modelId}) => { const s = sessions.get(modelId); if (s) { await s.session.release(); sessions.delete(modelId); } return {released: !!s}; }};

self.onmessage = async ({data}) => {
  const {id, type} = data;
  const progress = p => self.postMessage({id, progress: p});
  try {
    const result = await handlers[type](data, progress);
    const transfer = [];
    for (const v of [result?.relative, result?.grounded?.metric, result?.labels, result?.mask, result?.confidence, ...(result?.instanceMasks || []).map(m => m.data)]) if (v?.buffer && !transfer.includes(v.buffer)) transfer.push(v.buffer);
    self.postMessage({id, ok: true, result}, transfer);
  } catch (error) {
    self.postMessage({id, ok: false, error: String(error?.message || error)});
  } finally { data.bitmap?.close?.(); }
};
