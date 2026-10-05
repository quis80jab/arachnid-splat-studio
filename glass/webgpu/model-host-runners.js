// Registers the WebGPU segmentation models with the web build's in-page model host
// (web/model-host.js):
//
//   import {registerWebgpuRunners} from './webgpu/model-host-runners.js';
//   registerWebgpuRunners(window.studioModelHost, {modelBase: '/models/'});
//
// One runner per manifest segmentation model. The primary runner (RF-DETR Seg 2XL, the user's
// best weights) also answers requests that name the original checkpoint (checkpoint_best_total.pth),
// so an NN node configured against the Mac registry runs in the browser unchanged.
//
// run() reads frames from the capture through the same /api/* backend:
//   rosbag  /api/bag/index + /api/bag/message
//   MCAP    /api/content/:id Range reads (IndexedMcapSource; /api/topics/:id lists the same channels)
// runs the model (with request.tiling), and returns {result, report}:
//   result.frames[i] = {sourceOrdinal, timestampNs, width, height, key, counts, prediction, inputSha256,
//                       input: Blob (RGB PNG of the exact model input frame), labels?/confidence?: Blob}
//   prediction = arachnid.model-node/v1 JSON ({schema, key, width, height, task, classes, predictions:
//     [{name, class, confidence, box, segments}], report}) — annotation-core.instancesFromPrediction input.
// The /api/* backend keeps the PNG blobs (IndexedDB) for the Annotation node and strips them from JSON.
import {createBrowserCompute} from './compute-client.js';
import {encodePng, rgbaToRgb, sha256Hex} from './png.js';

const RAW = {rgb8: [3, [0, 1, 2]], bgr8: [3, [2, 1, 0]], rgba8: [4, [0, 1, 2]], bgra8: [4, [2, 1, 0]], mono8: [1, [0, 0, 0]]};
const bytesOf = d => typeof d === 'string' ? Uint8Array.from(atob(d), c => c.charCodeAt(0)) : d instanceof Uint8Array ? d : new Uint8Array(d);

/** Decoded image message (bag-review JSON or MCAP decode) -> {width, height, rgba}. */
export async function rgbaFromDecoded(d) {
  const data = bytesOf(d.data);
  if (d.compressed || /jpe?g|png/i.test(d.encoding || '')) {
    const bitmap = await createImageBitmap(new Blob([data], {type: /png/i.test(d.encoding || d.format || '') ? 'image/png' : 'image/jpeg'}));
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height), ctx = canvas.getContext('2d', {willReadFrequently: true});
    ctx.drawImage(bitmap, 0, 0); bitmap.close();
    return {width: canvas.width, height: canvas.height, rgba: new Uint8Array(ctx.getImageData(0, 0, canvas.width, canvas.height).data.buffer)};
  }
  const spec = RAW[d.encoding];
  if (!spec) throw Error(`Image encoding ${d.encoding} is not supported by the browser runner`);
  const [ch, map] = spec, step = d.step || d.width * ch, rgba = new Uint8Array(d.width * d.height * 4);
  for (let y = 0; y < d.height; y++) for (let x = 0; x < d.width; x++) {
    const s = y * step + x * ch, o = (y * d.width + x) * 4;
    rgba[o] = data[s + map[0]]; rgba[o + 1] = data[s + map[1]]; rgba[o + 2] = data[s + map[2]]; rgba[o + 3] = 255;
  }
  return {width: d.width, height: d.height, rgba};
}
/** Kept for callers of the earlier API. */
export async function imageBitmapFromDecoded(d) { const {width, height, rgba} = await rgbaFromDecoded(d); return createImageBitmap(new ImageData(new Uint8ClampedArray(rgba.buffer), width, height)); }

/** Frame indices for an NN-node request over one topic timeline (entries have integer `t` ns). */
export function selectFrames(entries, request) {
  if (Number.isSafeInteger(request.frameIndex)) return entries[request.frameIndex] ? [request.frameIndex] : [];
  const t0 = BigInt(entries[0]?.t ?? 0), start = t0 + BigInt(Math.round((request.startSec || 0) * 1e9));
  const end = Number.isFinite(request.durationSec) && request.durationSec > 0 ? start + BigInt(Math.round(request.durationSec * 1e9)) : null;
  const stride = Math.max(1, request.stride || 1), max = request.maxFrames > 0 ? request.maxFrames : Infinity, out = [];
  for (let i = 0, k = 0; i < entries.length && out.length < max; i++) {
    const t = BigInt(entries[i].t); if (t < start || (end != null && t > end)) continue;
    if (k++ % stride === 0) out.push(i);
  }
  return out;
}

/** {entries, read(ordinal) -> {decoded, timeNs}} for one image topic of a catalog capture. */
export async function openFrameSource(capture, topic, api) {
  if (capture.kind === 'bag') {
    const index = await api(`/api/bag/index?id=${encodeURIComponent(capture.id)}`);
    const channel = index.channels.find(c => c.topic === topic);
    if (!channel) throw Error(`Topic ${topic} is not in this capture`);
    const entries = index.timelines.find(([id]) => id === channel.id)?.[1] || [];
    return {entries, async read(ordinal) {
      const msg = await api(`/api/bag/message?id=${encodeURIComponent(capture.id)}&channel=${channel.id}&index=${ordinal}`);
      return {decoded: msg.decoded, timeNs: String(msg.timeNs ?? entries[ordinal].t)};
    }};
  }
  if (capture.kind === 'mcap') {
    const described = await api(`/api/topics/${encodeURIComponent(capture.id)}`);
    if (!described.topics?.some(t => t.topic === topic)) throw Error(`Topic ${topic} is not in this capture`);
    const [{IndexedMcapSource}, {indexedMessage, decodeMessage}] = await Promise.all([import('../reader/scan-viewer.js'), import('../review-data.js')]);
    const source = await IndexedMcapSource.open(`/api/content/${encodeURIComponent(capture.id)}`, {fetchImpl: (url, options) => fetch(url, options)});
    if (!source) throw Error('This MCAP cannot be read over Range requests (no chunk index)');
    const channel = [...source.channels].find(([, c]) => c.topic === topic)?.[0];
    if (channel == null) throw Error(`Topic ${topic} is not in this MCAP`);
    const entries = (source.chanTimeline.get(channel) || []).map(e => ({t: String(BigInt(e.t))}));
    return {entries, async read(ordinal) {
      const message = await indexedMessage(source, channel, ordinal), decoded = decodeMessage(source, channel, message);
      if (!decoded || decoded.supported === false) throw Error(`${topic} frame ${ordinal} is not a decodable image`);
      return {decoded, timeNs: entries[ordinal].t};
    }};
  }
  throw Error(`The WebGPU runner reads rosbag and MCAP captures; this capture is ${capture.kind}`);
}

export async function registerWebgpuRunners(host = globalThis.studioModelHost, {modelBase, include = () => true, compute = createBrowserCompute({modelBase})} = {}) {
  if (!host?.register) throw Error('studioModelHost is not loaded');
  const models = (await compute.models()).filter(m => m.task === 'segment' && include(m));
  const loaded = new Map(); // model id -> load report
  const unregister = [];
  for (const m of models) {
    const aliases = new Set([m.id, m.file, ...(m.primary ? ['checkpoint_best_total.pth'] : [])].filter(Boolean));
    unregister.push(host.register({
      id: `webgpu:${m.id}`,
      label: `${m.label} (WebGPU)`,
      models: [{id: m.id, name: m.file || m.id, label: m.label, primary: !!m.primary, bytes: m.bytes || null, sha256: m.sha256 || null, kind: m.kind, input: m.input,
        // Uploaded through the web build (Blob registry): who/when/how, parity numbers; null for built-ins.
        uploaded: m.uploaded && Object.keys(m.uploaded).length ? m.uploaded : null,
        probe: {ok: true, supported: true, task: 'segment', framework: 'onnxruntime-web', runtime: 'webgpu', classes: m.classes, imgsz: m.input, kind: m.kind}}],
      matches: request => { const id = String(request.modelId || ''); return aliases.has(id) || aliases.has(id.split('/').at(-1)); },
      async run({request, capture, signal, progress, api}) {
        const started = performance.now();
        if (!loaded.has(m.id)) {
          progress({stage: `Loading ${m.label}`, completed: 0, total: null});
          let step = -1; // report every 5 MB, not every network chunk
          const t = performance.now();
          // Proxied downloads may carry no Content-Length: the manifest byte count is the fallback total.
          const info = await compute.load(m.id, p => { const s = Math.floor(p.got / 5e6), total = p.total || m.bytes || 0; if (s !== step) { step = s; progress({stage: total ? `Downloading model ${(p.got / 1e6).toFixed(0)}/${(total / 1e6).toFixed(0)} MB` : `Downloading model ${(p.got / 1e6).toFixed(0)} MB`, completed: p.got, total: total || null, unit: 'bytes'}); } });
          loaded.set(m.id, {...info, loadMs: Math.round(performance.now() - t)});
        }
        signal.throwIfAborted();
        progress({stage: 'Indexing frames', completed: 0, total: null});
        const source = await openFrameSource(capture, request.topic, api);
        const picks = selectFrames(source.entries, request), frames = [], reports = [];
        if (!picks.length) throw Error('No frames of this topic fall in the requested window');
        progress({stage: 'Indexing frames', completed: 0, total: picks.length, unit: 'frames', plan: picks.map(i => String(source.entries[i].t))});
        const conf = Number.isFinite(request.confidence) ? request.confidence : (m.conf ?? 0.25);
        const perFrameMs = [];
        for (const [n, ordinal] of picks.entries()) {
          signal.throwIfAborted();
          const f0 = performance.now();
          progress({stage: 'inference', detail: `in the browser (WebGPU) · ${m.label}`, completed: n, total: picks.length, unit: 'frames'});
          const {decoded, timeNs} = await source.read(ordinal);
          const {width, height, rgba} = await rgbaFromDecoded(decoded), key = String(ordinal).padStart(6, '0');
          const inputPng = await encodePng(width, height, 3, rgbaToRgb(rgba)), inputSha256 = await sha256Hex(inputPng);
          const bitmap = await createImageBitmap(new ImageData(new Uint8ClampedArray(rgba.buffer), width, height));
          const r = await compute.segment(m.id, bitmap, {conf, key, tiling: request.tiling});
          const frame = {sourceOrdinal: ordinal, timestampNs: timeNs, width, height, key, inputSha256, input: new Blob([inputPng], {type: 'image/png'})};
          if (r.kind === 'instance') {
            const counts = {}; for (const p of r.frame.predictions) counts[p.name] = (counts[p.name] || 0) + 1;
            Object.assign(frame, {counts, prediction: r.frame});
            reports.push({key, report: r.frame.report});
          } else {
            // Semantic: class-index + winning-confidence rasters (annotation-core.instancesFromSemantic input).
            Object.assign(frame, {counts: {}, semantic: true,
              labels: new Blob([await encodePng(width, height, 1, r.labels)], {type: 'image/png'}), confidence: new Blob([await encodePng(width, height, 1, r.confidence)], {type: 'image/png'})});
            reports.push({key, report: {timings: r.timings, tiling: r.tiling, stats: r.stats}});
          }
          frame.ms = Math.round(performance.now() - f0); perFrameMs.push(frame.ms);
          frames.push(frame);
        }
        progress({stage: 'complete', completed: picks.length, total: picks.length, unit: 'frames'});
        const model = {id: m.id, task: 'segment', classes: m.classes, framework: 'onnxruntime-web', runtime: 'webgpu', kind: m.kind, input: m.input, sha256: m.sha256 || null,
          device: `browser ${loaded.get(m.id)?.provider || 'webgpu'}`};
        const sorted = [...perFrameMs].sort((a, b) => a - b);
        const timing = {load: loaded.get(m.id), runMs: Math.round(performance.now() - started), frames: frames.length,
          perFrameMs: {mean: Math.round(perFrameMs.reduce((a, b) => a + b, 0) / perFrameMs.length), median: sorted[sorted.length >> 1], min: sorted[0], max: sorted.at(-1)},
          inferenceMs: reports.reduce((n, r) => n + (r.report?.timings?.inferenceMs || 0), 0) / reports.length};
        return {result: {frameCount: frames.length, coverage: request.frameIndex != null ? 'single' : 'partial', model, tiling: request.tiling || null, output: 'json', frames, timing},
          report: {schema: 'arachnid.model-node/v1', model, timing, frames: reports}};
      },
    }));
  }
  return () => unregister.forEach(f => f());
}
