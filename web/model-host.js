// In-page model host for the web build. The /api/* backend (service worker or
// in-page shim) owns NN-node job state; the models themselves run HERE, where
// WebGPU is available. The WebGPU model port registers runners:
//
//   window.studioModelHost.register({
//     id: 'crackseg-yolov8n',                      // stable runner id
//     label: 'CrackSeg · YOLOv8n-seg (WebGPU)',
//     models: [{id: 'crackseg-yolov8n', name: 'crackseg-yolov8n.onnx', probe: {task: 'segment'}}],
//     matches: request => request.modelId === 'crackseg-yolov8n',
//     async run({request, capture, signal, progress, api}) {
//       // request: the NN node's run request, including
//       //   request.tiling = {grid: [cols, rows] | null, overlap, merge, nmsIou}  (validated)
//       //   request.topic / startSec / durationSec / maxFrames / stride / frameIndex / confidence / imgsz
//       // capture: the catalog item ({id, kind: 'bag'|'mcap', url, bytes, ...})
//       // api(path): fetch JSON from the same /api/* backend, e.g.
//       //   api(`/api/bag/index?id=${capture.id}`), api(`/api/bag/message?id=…&channel=…&index=…`)
//       // tileRects(width, height, request.tiling): shared tiling geometry
//       progress({stage: 'Inferring', completed: 3, total: 10});
//       return {result: {frames: [...]}, report: {...}};   // the Node job's result/report shape
//     },
//   });
//
// Messages: backend -> page {type:'studio-model-run'|'studio-model-cancel'};
// page -> backend {type:'studio-model-accepted'|'-progress'|'-result'|'-error'|'-catalog'}.
(() => {
  const runners = new Map(), running = new Map();
  const send = message => {
    if (navigator.serviceWorker?.controller) navigator.serviceWorker.controller.postMessage(message);
    else window.dispatchEvent(new CustomEvent('studio-model-reply', {detail: message}));
  };
  const catalog = () => send({type: 'studio-model-catalog', models: [...runners.values()].flatMap(r => (r.models || []).map(m => ({...m, runner: r.id, webgpu: true})))});
  const api = async (path, options) => {
    const response = await fetch(path, options);
    const data = await response.json().catch(() => null);
    if (!response.ok) throw new Error(data?.error || `HTTP ${response.status}`);
    return data;
  };
  // Same geometry as web/sw/model-runs.js tileRects().
  function tileRects(width, height, tiling) {
    const grid = tiling?.grid, overlap = tiling?.overlap || 0;
    if (!grid || (grid[0] === 1 && grid[1] === 1)) return [{x: 0, y: 0, width, height, col: 0, row: 0}];
    const [cols, rows] = grid, tw = width / (cols - (cols - 1) * overlap), th = height / (rows - (rows - 1) * overlap), rects = [];
    for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) {
      const x = Math.round(col * tw * (1 - overlap)), y = Math.round(row * th * (1 - overlap));
      rects.push({x, y, width: Math.min(width, Math.round(x + tw)) - x, height: Math.min(height, Math.round(y + th)) - y, col, row});
    }
    return rects;
  }

  async function start({job, capture}) {
    const request = job.request, id = job.id;
    const runner = [...runners.values()].find(r => { try { return r.matches(request); } catch { return false; } });
    if (!runner) {
      send({type: 'studio-model-accepted', id, stage: 'No runner'});
      send({type: 'studio-model-error', id, error: `No in-browser runner for ${request.adapter || 'this adapter'} · ${request.modelId || 'no weights selected'} yet. WebGPU model runners register through web/model-host.js.`});
      return;
    }
    const controller = new AbortController();
    running.set(id, controller);
    send({type: 'studio-model-accepted', id, runner: runner.id, stage: `Running ${runner.label || runner.id} in the browser`});
    try {
      const out = await runner.run({request, capture, signal: controller.signal, api, tileRects,
        progress: patch => send({type: 'studio-model-progress', id, ...patch})});
      controller.signal.throwIfAborted();
      send({type: 'studio-model-result', id, result: out?.result ?? null, report: out?.report ?? null, output: out?.output ?? null});
    } catch (error) {
      send({type: 'studio-model-error', id, cancelled: controller.signal.aborted, error: controller.signal.aborted ? 'Cancelled' : (error?.message || String(error))});
    } finally { running.delete(id); }
  }

  const receive = data => {
    if (data?.type === 'studio-model-run') start(data);
    else if (data?.type === 'studio-model-announce') catalog();
    else if (data?.type === 'studio-model-cancel') running.get(data.id)?.abort(new DOMException('Cancelled', 'AbortError'));
  };
  navigator.serviceWorker?.addEventListener('message', event => receive(event.data));
  window.addEventListener('studio-model', event => receive(event.data));

  window.studioModelHost = {
    register(runner) {
      if (!runner || typeof runner.id !== 'string' || typeof runner.run !== 'function' || typeof runner.matches !== 'function') throw new TypeError('A runner needs id, matches(request) and run(context)');
      runners.set(runner.id, runner); catalog(); return () => { runners.delete(runner.id); catalog(); };
    },
    runners: () => [...runners.keys()],
    tileRects,
    announce: catalog,
  };
  catalog();
})();
