// In-browser model runs for the web build: the NN node's endpoints
//   POST /api/model-nodes/runs            GET /api/model-nodes/runs[?captureId=]
//   GET  /api/model-nodes/runs/:id        POST /api/model-nodes/runs/:id/cancel
//   GET  /api/model-nodes/max-source      POST /api/model-nodes/run-on-max
//   GET  /api/segmentation/models
// keep the Node server's job contract (state processing|cancelling|done|failed|
// cancelled, stage, completed/total, result, report) but the work is done by a
// runner registered in the PAGE (web/model-host.js), where WebGPU is available.
// This module only owns job state and the hand-off:
//   router -> dispatch({type:'studio-model-run', job, capture}) -> page host
//   page host -> onMessage({type:'studio-model-progress'|'studio-model-result'|'studio-model-error', id, ...})
//   page host -> onMessage({type:'studio-model-catalog', models})  (weights it can run)
// `dispatch` is supplied by the entry point: the service worker posts to its
// window clients; the in-page shim calls the host directly.

export const TILING_MERGES = ['nms', 'concat', 'mean', 'max', 'stitch'];
export const DEFAULT_TILING = Object.freeze({grid: null, overlap: 0, merge: 'nms', nmsIou: 0.5});

const fail = (status, message) => Object.assign(new Error(message), {statusCode: status});

/** Validate the request's `tiling` field: {grid: [cols, rows] | null, overlap, merge, nmsIou, perClassConf?}
 *  (the same field as glass/model-node-state.js normalizeTiling and tools/nn_tiling.py).
 *  Absent or null means untiled (DEFAULT_TILING). grid [1,1] is normalised to null. */
export function normalizeTiling(raw) {
  if (raw == null) return {...DEFAULT_TILING};
  if (typeof raw !== 'object' || Array.isArray(raw)) throw fail(400, 'tiling must be an object {grid, overlap, merge, nmsIou}');
  let grid = raw.grid ?? null;
  if (grid !== null) {
    if (!Array.isArray(grid) || grid.length !== 2 || !grid.every(n => Number.isInteger(n) && n >= 1 && n <= 16)) throw fail(400, 'tiling.grid must be null or [cols, rows] with whole numbers from 1 to 16');
    if (grid[0] === 1 && grid[1] === 1) grid = null;
  }
  const overlap = raw.overlap ?? DEFAULT_TILING.overlap;
  if (typeof overlap !== 'number' || !Number.isFinite(overlap) || overlap < 0 || overlap >= 0.5) throw fail(400, 'tiling.overlap must be a fraction from 0 up to (not including) 0.5');
  const merge = raw.merge ?? DEFAULT_TILING.merge;
  if (!TILING_MERGES.includes(merge)) throw fail(400, `tiling.merge must be one of ${TILING_MERGES.join(', ')}`);
  const nmsIou = raw.nmsIou ?? DEFAULT_TILING.nmsIou;
  if (typeof nmsIou !== 'number' || !Number.isFinite(nmsIou) || nmsIou <= 0 || nmsIou > 1) throw fail(400, 'tiling.nmsIou must be in (0, 1]');
  const per = raw.perClassConf ?? {};
  if (!per || typeof per !== 'object' || Array.isArray(per) || Object.keys(per).length > 256) throw fail(400, 'tiling.perClassConf must be a {class: confidence} map');
  const perClassConf = {};
  for (const [name, value] of Object.entries(per)) {
    if (!name || name.length > 128) throw fail(400, 'tiling.perClassConf keys must be class names');
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) throw fail(400, `tiling.perClassConf[${name}] must be 0..1`);
    perClassConf[name] = value;
  }
  const extra = Object.keys(raw).filter(k => !['grid', 'overlap', 'merge', 'nmsIou', 'perClassConf'].includes(k));
  if (extra.length) throw fail(400, `Unknown tiling field ${extra[0]}`);
  return {grid: grid ? [...grid] : null, overlap, merge, nmsIou, ...(Object.keys(perClassConf).length ? {perClassConf} : {})};
}

/** Tile rectangles for a frame (pixel ints, row-major), shared by runners so
 *  every WebGPU model tiles identically. Overlap is a fraction of tile size. */
export function tileRects(width, height, tiling) {
  const t = normalizeTiling(tiling);
  if (!t.grid) return [{x: 0, y: 0, width, height, col: 0, row: 0}];
  const [cols, rows] = t.grid, rects = [];
  const tw = width / (cols - (cols - 1) * t.overlap), th = height / (rows - (rows - 1) * t.overlap);
  for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) {
    const x = Math.round(col * tw * (1 - t.overlap)), y = Math.round(row * th * (1 - t.overlap));
    rects.push({x, y, width: Math.min(width, Math.round(x + tw)) - x, height: Math.min(height, Math.round(y + th)) - y, col, row});
  }
  return rects;
}

const TERMINAL = new Set(['done', 'failed', 'cancelled']);
const clone = value => JSON.parse(JSON.stringify(value));

/** Pull the per-frame PNG blobs out of a runner result (they go to IndexedDB, not into job JSON) and
 *  give every frame a preview URL the review dock can draw (rendered by the Annotation endpoints). */
export function splitRunBlobs(id, result) {
  const blobs = [];
  for (const [index, frame] of (result?.frames || []).entries()) {
    for (const name of ['input', 'labels', 'confidence']) {
      if (frame[name] && typeof frame[name] === 'object') { blobs.push([`run:${id}:${index}:${name}`, frame[name]]); frame[name] = `blob:${name}`; }
    }
    frame.preview ??= `/api/annotations/source/${id}/frames/${index}.png`;
  }
  return blobs;
}

export function createModelRuns({getCapture, dispatch, persist = async () => {}, now = () => new Date().toISOString(), hostTimeoutMs = 10000}) {
  const jobs = new Map(), routes = new Map(); // routes: job id -> {clientId} of the tab that submitted it
  const plans = new Map(); // job id -> selected frames' log times (ns strings), for the timeline coverage strip
  let hostModels = [], hostSeen = false;

  function publicJob(job) { const {_timer, ...rest} = job; return clone(rest); }
  function get(id) { const job = jobs.get(id); if (!job) throw fail(404, 'Unknown model-node run'); return publicJob(job); }
  function finish(job, patch) {
    if (TERMINAL.has(job.state)) return;
    clearTimeout(job._timer);
    Object.assign(job, patch, {finished: now()});
  }

  async function submit(raw, context = {}) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) throw fail(400, 'Invalid run request');
    const {captureId, topic} = raw;
    if (typeof captureId !== 'string' || !captureId || typeof topic !== 'string' || !topic.startsWith('/')) throw fail(400, 'captureId and an absolute topic are required');
    const capture = await getCapture(captureId);
    const request = {...raw, tiling: normalizeTiling(raw.tiling)};
    const id = crypto.randomUUID();
    const job = {id, state: 'processing', stage: 'Waiting for the in-browser model runtime', started: now(), request, completed: 0, total: null, backend: 'web'};
    jobs.set(id, job);
    const route = {clientId: context.clientId || null};
    routes.set(id, route);
    // No page host answering within hostTimeoutMs: fail clearly instead of hanging.
    job._timer = setTimeout(() => finish(job, {state: 'failed', stage: 'Failed', error: 'No in-browser model runtime answered. Keep a Studio tab open; the WebGPU model host may not be loaded.'}), hostTimeoutMs);
    try { await dispatch({type: 'studio-model-run', job: publicJob(job), capture}, route); }
    catch (error) { finish(job, {state: 'failed', stage: 'Failed', error: `Could not reach the in-browser model runtime: ${error.message}`}); }
    return publicJob(job);
  }

  function cancel(id) {
    const job = jobs.get(id);
    if (!job) throw fail(404, 'Unknown model-node run');
    if (!TERMINAL.has(job.state)) { job.state = 'cancelling'; job.stage = 'Cancelling'; Promise.resolve(dispatch({type: 'studio-model-cancel', id}, routes.get(id) || {})).catch(() => {}); }
    return publicJob(job);
  }

  function onMessage(message) {
    if (!message || typeof message !== 'object') return false;
    if (message.type === 'studio-model-catalog') { hostSeen = true; hostModels = Array.isArray(message.models) ? clone(message.models) : []; return true; }
    const job = message.id && jobs.get(message.id);
    if (!job) return false;
    if (message.type === 'studio-model-accepted') { clearTimeout(job._timer); hostSeen = true; job.stage = message.stage || 'Running in the browser'; job.runner = message.runner || null; return true; }
    if (message.type === 'studio-model-progress') {
      if (TERMINAL.has(job.state)) return true;
      for (const key of ['stage', 'completed', 'total', 'detail', 'unit']) if (message[key] !== undefined) job[key] = message[key];
      if (Array.isArray(message.plan)) plans.set(job.id, message.plan.map(String));
      return true;
    }
    if (message.type === 'studio-model-result') {
      if (TERMINAL.has(job.state)) return true;
      const result = message.result ?? null, blobs = splitRunBlobs(job.id, result);
      finish(job, {state: 'done', stage: 'Done in the browser', result, report: message.report ?? null, output: message.output ?? null,
        completed: result?.frames?.length ?? job.completed, total: result?.frames?.length ?? job.total, unit: 'frames'});
      // Persist (job JSON + frame PNGs): the service worker can be stopped between requests.
      return persist(publicJob(job), blobs).then(() => true, error => { job.persistError = error.message; return true; });
    }
    if (message.type === 'studio-model-error') {
      finish(job, {state: message.cancelled || job.state === 'cancelling' ? 'cancelled' : 'failed', stage: message.cancelled ? 'Cancelled' : 'Failed', error: message.error || 'In-browser model run failed'});
      return true;
    }
    return false;
  }

  return {
    submit, get, cancel, onMessage, normalizeTiling, has: id => jobs.has(id),
    /** Same shape as the Mac backend's GET /api/model-nodes/runs/:id/plan. */
    plan: (id, job = jobs.get(id)) => ({logTimes: plans.get(id) || (job?.result?.frames || []).map(f => String(f.timestampNs ?? '')).filter(Boolean), source: 'browser'}),
    list: captureId => [...jobs.values()].filter(j => !captureId || j.request.captureId === captureId).map(publicJob),
    models: () => ({models: clone(hostModels), webBuild: true, runtime: hostSeen ? 'browser' : 'not-loaded',
      detail: hostModels.length ? `${hostModels.length} in-browser model(s)` : 'No in-browser models registered yet (WebGPU runners register through web/model-host.js)'}),
  };
}
