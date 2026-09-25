// Registers the WebGPU segmentation models with the web build's in-page model host
// (web/model-host.js, branch claude/studio-browser-gpu):
//
//   import {registerWebgpuRunners} from './webgpu/model-host-runners.js';
//   registerWebgpuRunners(window.studioModelHost, {modelBase: 'https://<bucket>/models/'});
//
// One runner per manifest segmentation model. The primary runner (RF-DETR Seg 2XL, the user's
// best weights) also answers requests that name the original checkpoint (checkpoint_best_total.pth),
// so an NN node configured against the Mac registry runs in the browser unchanged.
//
// run() reads frames from the capture through the same /api/* backend (bag index + message), runs
// the model (with request.tiling), and returns {result, report}:
//   result.frames[i] = {sourceOrdinal, timestampNs, width, height, key, counts, prediction}
//   prediction = arachnid.model-node/v1 JSON ({schema, key, width, height, task, classes, predictions:
//     [{name, class, confidence, box, segments}], report}) — annotation-core.instancesFromPrediction input.
import {createBrowserCompute} from './compute-client.js';

const RAW = {rgb8: [3, [0, 1, 2]], bgr8: [3, [2, 1, 0]], rgba8: [4, [0, 1, 2]], bgra8: [4, [2, 1, 0]], mono8: [1, [0, 0, 0]]};
const b64 = s => { const bin = atob(s), out = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i); return out; };

/** Decoded bag image (bag-review decode) -> ImageBitmap. */
export async function imageBitmapFromDecoded(d) {
  if (d.compressed) return createImageBitmap(new Blob([b64(d.data)], {type: d.encoding === 'png' ? 'image/png' : 'image/jpeg'}));
  const spec = RAW[d.encoding];
  if (!spec) throw Error(`Image encoding ${d.encoding} is not supported by the browser runner`);
  const [ch, map] = spec, src = b64(d.data), rgba = new Uint8ClampedArray(d.width * d.height * 4);
  for (let y = 0; y < d.height; y++) for (let x = 0; x < d.width; x++) {
    const s = y * d.step + x * ch, o = (y * d.width + x) * 4;
    rgba[o] = src[s + map[0]]; rgba[o + 1] = src[s + map[1]]; rgba[o + 2] = src[s + map[2]]; rgba[o + 3] = 255;
  }
  return createImageBitmap(new ImageData(rgba, d.width, d.height));
}

/** Frame indices for an NN-node request over one topic timeline (entries have exact `t` ns strings). */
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

export async function registerWebgpuRunners(host = globalThis.studioModelHost, {modelBase, compute = createBrowserCompute({modelBase})} = {}) {
  if (!host?.register) throw Error('studioModelHost is not loaded');
  const models = (await compute.models()).filter(m => m.task === 'segment');
  const loaded = new Set();
  const unregister = [];
  for (const m of models) {
    const aliases = new Set([m.id, m.file, ...(m.primary ? ['checkpoint_best_total.pth'] : [])].filter(Boolean));
    unregister.push(host.register({
      id: `webgpu:${m.id}`,
      label: `${m.label} (WebGPU)`,
      models: [{id: m.id, name: m.file || m.id, bytes: m.bytes || null, sha256: m.sha256 || null,
        probe: {ok: true, supported: true, task: 'segment', framework: 'onnxruntime-web', runtime: 'webgpu', classes: m.classes, imgsz: m.input, kind: m.kind}}],
      matches: request => { const id = String(request.modelId || ''); return aliases.has(id) || aliases.has(id.split('/').at(-1)); },
      async run({request, capture, signal, progress, api}) {
        if (capture.kind !== 'bag') throw Error('The WebGPU runner reads rosbag captures through /api/bag/*; MCAP frame reads are not wired into the web build yet');
        if (!loaded.has(m.id)) {
          progress({stage: `Loading ${m.label}`});
          let step = -1; // report every 10 MB, not every network chunk
          await compute.load(m.id, p => { const s = Math.floor(p.got / 1e7); if (p.total && s !== step) { step = s; progress({stage: `Downloading model ${(p.got / 1e6).toFixed(0)}/${(p.total / 1e6).toFixed(0)} MB`}); } });
          loaded.add(m.id);
        }
        const index = await api(`/api/bag/index?id=${encodeURIComponent(capture.id)}`);
        const channel = index.channels.find(c => c.topic === request.topic);
        if (!channel) throw Error(`Topic ${request.topic} is not in this capture`);
        const entries = index.timelines.find(([id]) => id === channel.id)?.[1] || [];
        const picks = selectFrames(entries, request), frames = [], reports = [];
        const conf = Number.isFinite(request.confidence) ? request.confidence : (m.conf ?? 0.25);
        for (const [n, ordinal] of picks.entries()) {
          signal.throwIfAborted();
          progress({stage: 'Inferring in the browser (WebGPU)', completed: n, total: picks.length});
          const msg = await api(`/api/bag/message?id=${encodeURIComponent(capture.id)}&channel=${channel.id}&index=${ordinal}`);
          const bitmap = await imageBitmapFromDecoded(msg.decoded), width = bitmap.width, height = bitmap.height, key = String(ordinal).padStart(6, '0');
          const r = await compute.segment(m.id, bitmap, {conf, key, tiling: request.tiling});
          const counts = {}; for (const p of r.frame.predictions) counts[p.name] = (counts[p.name] || 0) + 1;
          frames.push({sourceOrdinal: ordinal, timestampNs: String(msg.timeNs ?? entries[ordinal].t), width, height, key, counts, prediction: r.frame});
          reports.push({key, report: r.frame.report});
        }
        progress({stage: 'Done', completed: picks.length, total: picks.length});
        const model = {id: m.id, task: 'segment', classes: m.classes, framework: 'onnxruntime-web', runtime: 'webgpu', kind: m.kind, input: m.input, sha256: m.sha256 || null};
        return {result: {frameCount: frames.length, coverage: request.frameIndex != null ? 'single' : 'partial', model, tiling: request.tiling || null, output: 'json', frames},
          report: {schema: 'arachnid.model-node/v1', model, frames: reports}};
      },
    }));
  }
  return () => unregister.forEach(f => f());
}
