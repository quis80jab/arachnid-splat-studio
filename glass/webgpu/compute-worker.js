// In-browser compute worker: Depth Anything + segmentation on the visitor's GPU (WebGPU via
// onnxruntime-web), with the JS depth grounding. Module worker; one instance owns the GPU sessions.
//
// Protocol (postMessage {id, type, ...} -> {id, ok, result|error}):
//   init    {ortUrl?}                         -> {backend, adapter, features, limits}
//   load    {model}  (entry of models.json)   -> {bytes, fromCache, fetchMs, createMs, provider}
//   depth   {modelId, bitmap, sensor?, sensorWidth?, sensorHeight?}
//           -> {width, height, relative:Float32Array (native res), grounded?:{fit, metric}, refusal?, timings}
//   segment {modelId, bitmap, conf, key?}
//           -> instance: {kind:'instance', frame (model-node/v1 JSON), labels, mask, timings}
//              semantic: {kind:'semantic', labels, confidence, stats, timings}
//   unload  {modelId}
import {groundFrame, resizeDepth, GroundingRefusal} from './depth-ground.js';
import {letterbox, rgbaToChw, IMAGENET, decodeYoloSeg, segformerPost, modelNodeFrame, da3Preprocess, bilinearResizeRGBA, pilBilinearResizeRGBA} from './seg-post.js';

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

async function fetchModel(url, onProgress) {
  let cache = null;
  try { cache = await caches.open(CACHE); } catch {}
  const hit = cache && await cache.match(url);
  const t0 = performance.now();
  if (hit) { const buf = new Uint8Array(await hit.arrayBuffer()); return {buf, fromCache: true, fetchMs: performance.now() - t0}; }
  const res = await fetch(url);
  if (!res.ok) throw Error(`Model download failed: HTTP ${res.status} ${url}`);
  const total = Number(res.headers.get('content-length')) || 0, reader = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) { const {done, value} = await reader.read(); if (done) break; parts.push(value); got += value.length; onProgress?.(got, total); }
  const buf = new Uint8Array(got); let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }
  const fetchMs = performance.now() - t0;
  try { await cache?.put(url, new Response(buf, {headers: {'content-type': 'application/octet-stream'}})); } catch {}
  return {buf, fromCache: false, fetchMs};
}

async function load({model}, progress) {
  await init();
  if (sessions.has(model.id)) return {cached: true, provider: sessions.get(model.id).provider};
  const {buf, fromCache, fetchMs} = await fetchModel(model.url, (got, total) => progress({stage: 'download', got, total}));
  const t0 = performance.now();
  const providers = gpuInfo.backend === 'webgpu' ? ['webgpu'] : ['wasm'];
  const session = await ort.InferenceSession.create(buf, {executionProviders: providers, graphOptimizationLevel: 'all',
    ...(model.freeDimensions ? {freeDimensionOverrides: model.freeDimensions} : {})});
  const createMs = performance.now() - t0;
  sessions.set(model.id, {session, model, provider: providers[0]});
  return {bytes: buf.length, fromCache, fetchMs, createMs, provider: providers[0], inputs: session.inputNames, outputs: session.outputNames};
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

async function segment({modelId, bitmap, conf = 0.25, key = 'frame'}) {
  const entry = sessions.get(modelId); if (!entry) throw Error('Load the segmentation model first');
  const m = entry.model, width = bitmap.width, height = bitmap.height, timings = {};
  let t = performance.now();
  if (m.kind === 'yolo-seg') {
    const [H, W] = m.input, lb = letterbox(width, height, [H, W]);
    // Ultralytics letterbox: cv2 INTER_LINEAR resize into a 114-grey square.
    const small = bilinearResizeRGBA(pixels(bitmap, width, height), width, height, lb.nw, lb.nh), rgba = new Uint8ClampedArray(H * W * 4).fill(114);
    for (let y = 0; y < lb.nh; y++) rgba.set(small.subarray(y * lb.nw * 4, (y + 1) * lb.nw * 4), ((y + lb.top) * W + lb.left) * 4);
    const x = rgbaToChw(rgba, W, H);
    timings.preprocessMs = performance.now() - t;
    const {out, ms} = await run(entry, {[entry.session.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, H, W])});
    timings.inferenceMs = ms;
    t = performance.now();
    const [o0, o1] = entry.session.outputNames;
    const dec = decodeYoloSeg({out0: out[o0].data, dims0: out[o0].dims, protos: out[o1].data, dimsP: out[o1].dims, classes: m.classes, width, height, box: lb, conf});
    timings.postprocessMs = performance.now() - t;
    const frame = modelNodeFrame({key, width, height, classes: m.classes, predictions: dec.predictions,
      report: {runtime: 'onnxruntime-web', provider: entry.provider, model: m.id, conf, imgsz: [H, W], candidates: dec.candidates, timings}});
    return {kind: 'instance', frame, labels: dec.labels, mask: dec.mask, timings};
  }
  if (m.kind === 'segformer') {
    const [H, W] = m.input;
    // HF SegformerImageProcessor: Pillow BILINEAR (antialiased) resize, rescale 1/255, ImageNet normalise.
    const x = rgbaToChw(pilBilinearResizeRGBA(pixels(bitmap, width, height), width, height, W, H), W, H, IMAGENET);
    timings.preprocessMs = performance.now() - t;
    const {out, ms} = await run(entry, {[entry.session.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, H, W])});
    timings.inferenceMs = ms;
    t = performance.now();
    const lo = out[entry.session.outputNames[0]];
    const post = segformerPost({logits: lo.data, dims: lo.dims, width, height, classes: m.classes, conf});
    timings.postprocessMs = performance.now() - t;
    return {kind: 'semantic', labels: post.labels, confidence: post.confidence, stats: post.stats, classes: m.classes, timings};
  }
  throw Error('Unknown segmentation model kind ' + m.kind);
}

const handlers = {init, load, depth, segment,
  unload: async ({modelId}) => { const s = sessions.get(modelId); if (s) { await s.session.release(); sessions.delete(modelId); } return {released: !!s}; }};

self.onmessage = async ({data}) => {
  const {id, type} = data;
  const progress = p => self.postMessage({id, progress: p});
  try {
    const result = await handlers[type](data, progress);
    const transfer = [];
    for (const v of [result?.relative, result?.grounded?.metric, result?.labels, result?.mask, result?.confidence]) if (v?.buffer) transfer.push(v.buffer);
    self.postMessage({id, ok: true, result}, transfer);
  } catch (error) {
    self.postMessage({id, ok: false, error: String(error?.message || error)});
  } finally { data.bitmap?.close?.(); }
};
