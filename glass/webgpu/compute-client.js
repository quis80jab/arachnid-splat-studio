// Main-thread client for compute-worker.js. This is the seam the Studio API shim calls instead of
// POSTing frames to the Mac backend (model-node-service / segmentation-inference / depth-ground).
//
//   const gpu = createBrowserCompute({modelBase: 'https://…/models/'});
//   await gpu.ready();                         // adapter + features
//   await gpu.load('da3-small-280x504');       // download (Cache API) + session create
//   const d = await gpu.depth('da3-small-280x504', imageBitmap, {sensor, sensorWidth, sensorHeight});
//   const s = await gpu.segment('crackseg-yolov8n-seg', imageBitmap, {conf: .25, key: '000123'});
export function createBrowserCompute({modelBase = './models/', manifestUrl = new URL('./models.json', import.meta.url).href, workerUrl = new URL('./compute-worker.js', import.meta.url)} = {}) {
  const worker = new Worker(workerUrl, {type: 'module'});
  let seq = 0, manifest = null;
  const pending = new Map();
  worker.onmessage = ({data}) => {
    const p = pending.get(data.id); if (!p) return;
    if (data.progress) { p.onProgress?.(data.progress); return; }
    pending.delete(data.id);
    data.ok ? p.resolve(data.result) : p.reject(Object.assign(Error(data.error), {worker: true}));
  };
  // A worker that fails to start (e.g. a module import error) never answers: fail every call instead of hanging.
  let dead = null;
  worker.onerror = e => { dead = Error(`compute worker crashed: ${e.message || 'module failed to load'}${e.filename ? ` (${e.filename}:${e.lineno})` : ''}`); for (const p of pending.values()) p.reject(dead); pending.clear(); };
  const call = (type, payload = {}, {transfer = [], onProgress} = {}) => new Promise((resolve, reject) => {
    if (dead) return reject(dead);
    const id = ++seq; pending.set(id, {resolve, reject, onProgress});
    worker.postMessage({id, type, ...payload}, transfer);
  });
  async function models() {
    if (!manifest) manifest = await (await fetch(manifestUrl)).json();
    return manifest.models.map(m => ({...m, url: m.url || new URL(m.file, new URL(modelBase, location.href)).href}));
  }
  const find = async id => { const m = (await models()).find(x => x.id === id); if (!m) throw Error('Unknown browser model ' + id); return m; };
  const toBitmap = async src => src instanceof ImageBitmap ? src : createImageBitmap(src);
  return {
    models,
    ready: () => call('init'),
    load: async (id, onProgress) => call('load', {model: await find(id)}, {onProgress}),
    unload: id => call('unload', {modelId: id}),
    async depth(id, image, {sensor, sensorWidth, sensorHeight} = {}) {
      const bitmap = await toBitmap(image);
      return call('depth', {modelId: id, bitmap, sensor, sensorWidth, sensorHeight}, {transfer: [bitmap]});
    },
    async segment(id, image, {conf = 0.25, key, tiling = null} = {}) {
      const bitmap = await toBitmap(image);
      return call('segment', {modelId: id, bitmap, conf, key, tiling}, {transfer: [bitmap]});
    },
    terminate: () => worker.terminate(),
  };
}
