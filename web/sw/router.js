// ARACHNID Splat Studio, web build: the Studio front-end calls same-origin
// /api/* exactly as it does against the local Node server (glass/server.mjs).
// This router answers those calls in the browser instead (run by the service
// worker, sw.js, or by the in-page fetch shim, page-shim.js, where service
// workers are unavailable):
//   - catalog / library / workspaces      IndexedDB (store.js)
//   - S3 site/scan browsing               the shared app/lib/sources.mjs listing
//                                         logic over the presign broker
//   - import                              registers the S3 object (no download)
//   - /api/content/:id                    HTTP Range passthrough to S3
//   - /api/topics/:id (MCAP)              the shared IndexedMcapSource reader
//   - /api/bag/index, /api/bag/message    the shared bag-review core over Range reads
// Every other /api/* route answers 501 with a JSON error; nothing 404s silently.
import {createSourceRegistry} from '../../app/lib/sources.mjs';
import * as rosbag from '../../app/lib/rosbag.mjs';
import {createBagReview} from '../../glass/bag-review-core.mjs';
import {IndexedMcapSource} from '../../glass/reader/scan-viewer.js';
import {normalizeLibrary} from '../../glass/library-state.js';
import {normalizeWorkspaceState, shareWorkspaceDocument} from '../../glass/workspace-state.js';
import {kv, captures, workspaces, runs, blobs, exportsTable} from './store.js';
import {BROKER_BASE, parseS3Id, presign, rangeFetch, readRange, byteSource} from './s3.js';
import {createModelRuns, normalizeTiling} from './model-runs.js';
import {createWebAnnotations, settingsFromQuery} from './annotations.js';
import {createThermal} from './thermal.js';

/** Server routes (Vercel functions) under /api/* that the in-browser backend must not answer: model upload. */
export const SERVER_API = /^\/api\/web\//;

const WEB_BUILD = 'web build';
const registry = createSourceRegistry({siteDir: '/web', env: {SPLAT_STUDIO_FLIGHT_BASE: BROKER_BASE}, fetchImpl: (url, options = {}) => fetch(url, {...options, signal: options.signal || AbortSignal.timeout(20000)})});
const bagReview = createBagReview({rosbag, Buffer});
const thermal = createThermal({rangeFetch, readRange, headerStamp: async (record, channel, ordinal) => bagReview.readBagHeaderStamp(await bagSource(record), channel, ordinal)});
const bagIndex = async record => thermal.extend(record, await bagReview.readBagIndex(await bagSource(record)));

// In-browser model runs: jobs live here, the work runs in the page (web/model-host.js).
// The entry point (sw.js or page-shim.js) installs how messages reach the page.
let modelDispatch = async () => { throw new Error('no model runtime transport installed'); };
export function setModelDispatch(fn) { modelDispatch = fn; }
const modelRuns = createModelRuns({getCapture: async id => publicItem(await capture(id)), dispatch: (message, context) => modelDispatch(message, context),
  persist: async (job, frameBlobs) => { await blobs.setMany(frameBlobs); await runs.put(job); }});
export const onModelMessage = message => modelRuns.onMessage(message);
// A finished run outlives the service worker: memory first, then IndexedDB.
async function getRun(id) { if (modelRuns.has(id)) return modelRuns.get(id); return (await runs.get(id)) || null; }
async function listRuns(captureId) {
  const live = modelRuns.list(captureId), seen = new Set(live.map(j => j.id));
  return [...live, ...(await runs.all()).filter(j => !seen.has(j.id) && (!captureId || j.request.captureId === captureId))];
}
const annotations = createWebAnnotations({getRun, listRuns, blobs, exportsTable});
const png = bytes => new Response(bytes, {status: 200, headers: {'Content-Type': 'image/png', 'Cache-Control': 'no-store', 'X-Studio-Backend': 'web build'}});
const download = ({blob, name}, type) => new Response(blob, {status: 200, headers: {'Content-Type': type || 'application/octet-stream', 'Content-Length': String(blob.size),
  'Content-Disposition': `attachment; filename="${name.replace(/"/g, '')}"`, 'Cache-Control': 'no-store'}});

// "Run on max" = run the NN job on the studio RTX 2080. That path is the Mac backend's SSH
// session (glass/model-node-remote.mjs); the browser build cannot reach it and
// that host is never exposed to the internet. The buttons stay visible and answer with this.
export const REMOTE_RUN = {gpu: 'RTX 2080', desktopOnly: true,
  reason: 'Run on max needs the Studio desktop backend (RTX 2080)'};
async function runOnMax(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) throw new HttpError(400, 'Invalid run request');
  throw new HttpError(501, REMOTE_RUN.reason, {webBuild: true, desktopOnly: true});
}

class HttpError extends Error { constructor(status, message, extra = {}) { super(message); this.statusCode = status; Object.assign(this, extra); } }
const json = (status, value) => new Response(JSON.stringify(value), {status, headers: {'Content-Type': 'application/json', 'Cache-Control': 'no-store', 'X-Studio-Backend': WEB_BUILD}});
const notYet = (request, url) => json(501, {error: `${request.method} ${url.pathname} is not available in the web build yet`, webBuild: true, route: url.pathname});
const body = async request => { const text = await request.text(); if (text.length > 4 * 1024 * 1024) throw new HttpError(413, 'Request too large'); return JSON.parse(text || '{}'); };

// ---------- catalog ----------
const KIND = name => /\.mcap$/i.test(name) ? 'mcap' : /\.bag$/i.test(name) ? 'bag' : /\.srt$/i.test(name) ? 'srt' : 'video';
function publicItem(record) {
  return {provider: 'catalog', id: record.id, name: record.name, kind: record.kind, source: record.source, cacheIssue: null,
    bytes: record.bytes, url: `/api/content/${record.id}`, scanId: record.scanId, siteId: record.siteId};
}
async function capture(id) {
  const record = id && await captures.get(String(id));
  if (!record) throw new HttpError(400, 'Unknown source');
  return record;
}

// ---------- S3 import = register, then stream on demand ----------
const importJobs = new Map();
function jobView(job) {
  return {id: job.id, name: job.name, state: job.state, phase: job.state === 'done' ? 'done' : job.state, receivedBytes: 0, totalBytes: job.item?.bytes ?? null,
    rateBytesPerSecond: null, etaSeconds: null, fraction: job.state === 'done' ? 1 : null, error: job.error || '', terminal: ['done', 'failed', 'cancelled'].includes(job.state),
    ...(job.item ? {item: job.item} : {})};
}
async function registerS3(spec) {
  if (spec.provider !== 's3') throw new HttpError(501, `Importing from ${spec.provider || 'this source'} is not available in the web build yet; choose an S3 recording`, {webBuild: true});
  const {siteId, scanId, part} = parseS3Id(spec.id);
  const kind = KIND(part);
  if (!['mcap', 'bag'].includes(kind)) throw new HttpError(501, `${part}: only MCAP and ROS bag recordings stream in the web build (video/SRT ingest needs the backend)`, {webBuild: true});
  const existing = (await captures.all()).find(r => r.s3Id === spec.id);
  if (existing) return publicItem(existing);
  // Verify reachability, size, and format with a 16-byte Range read.
  const {bytes, total} = await readRange(spec.id, 0, 15);
  const magic = new TextDecoder().decode(bytes.subarray(0, 13));
  if (kind === 'bag' && magic !== '#ROSBAG V2.0\n') throw new HttpError(422, `${part} is not a ROS bag v2.0 file`);
  if (kind === 'mcap' && !(bytes[0] === 0x89 && magic.slice(1, 5) === 'MCAP')) throw new HttpError(422, `${part} is not an MCAP file`);
  const record = {id: crypto.randomUUID(), name: part, kind, provider: 's3', s3Id: spec.id, bytes: total, siteId, scanId,
    source: `S3 · ${siteId}/${scanId} · streamed`, importedAt: new Date().toISOString(), camera: spec.camera || null, role: spec.role || spec.camera || null};
  await captures.put(record);
  return publicItem(record);
}

// ---------- content: Range passthrough ----------
async function content(record, request) {
  if (record.provider !== 's3') throw new HttpError(501, 'Only S3-backed captures stream in the web build');
  const range = request.headers.get('range');
  const upstream = await rangeFetch(record.s3Id, range, {method: request.method === 'HEAD' ? 'HEAD' : 'GET', signal: request.signal});
  const headers = new Headers({'Content-Type': 'application/octet-stream', 'Accept-Ranges': 'bytes', 'Cache-Control': 'no-cache'});
  for (const name of ['content-length', 'content-range', 'etag', 'last-modified']) { const v = upstream.headers.get(name); if (v) headers.set(name, v); }
  return new Response(upstream.body, {status: upstream.status, headers});
}

// ---------- MCAP topics ----------
const mcapDescriptions = new Map(); // capture id -> Promise (a capture's bytes never change)
function describeMcap(record) {
  if (!mcapDescriptions.has(record.id)) { const p = describeMcapUncached(record); mcapDescriptions.set(record.id, p); p.catch(() => mcapDescriptions.delete(record.id)); }
  return mcapDescriptions.get(record.id);
}
async function describeMcapUncached(record) {
  const internalFetch = async (_url, options = {}) => {
    const range = options.headers?.Range || options.headers?.range || null;
    return content(record, new Request(self.location.origin + '/internal', {headers: range ? {Range: range} : {}}));
  };
  const source = await IndexedMcapSource.open(`/api/content/${record.id}`, {fetchImpl: internalFetch});
  if (!source) throw new HttpError(422, 'MCAP could not be indexed over Range reads');
  let start = null, end = null;
  for (const c of source.chunks) {
    if (start === null || c.messageStartTime < start) start = c.messageStartTime;
    if (end === null || c.messageEndTime > end) end = c.messageEndTime;
  }
  return {bytes: source.fileSize, topics: [...source.channels].map(([id, c]) => ({channelId: id, topic: c.topic, schema: source.schemas.get(c.schemaId)?.name || '',
    encoding: c.messageEncoding, count: source.chanTimeline.get(id)?.length || 0})), startNs: String(start ?? 0n), endNs: String(end ?? 0n)};
}

// ---------- ROS bag review over Range reads ----------
const bagSources = new Map(); // capture id -> {source, warmed: Promise}
async function bagSource(record) {
  if (record.kind !== 'bag') throw new HttpError(400, 'Choose a rosbag recording');
  let entry = bagSources.get(record.id);
  if (!entry) {
    const source = byteSource(record.s3Id, record.bytes, {label: record.name});
    // Warm the per-chunk metadata windows in parallel: the trailing index gives
    // every chunk position; a chunk's INDEX_DATA records sit just before the
    // next chunk and its header just after. One ~5 KiB window per chunk,
    // 24 in flight, instead of two sequential round trips per chunk.
    const warmed = (async () => {
      const summary = await rosbag.indexBag(source);
      const positions = summary.chunks.map(c => c.pos).sort((a, b) => a - b);
      await source.prefetch(positions.map(pos => [pos - 4096, pos + 1024]));
    })();
    entry = {source, warmed};
    bagSources.set(record.id, entry);
    while (bagSources.size > 4) bagSources.delete(bagSources.keys().next().value);
    warmed.catch(() => bagSources.delete(record.id));
  }
  await entry.warmed;
  return entry.source;
}

// ---------- workspaces (IndexedDB mirror of workspace-store.mjs semantics) ----------
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
async function saveWorkspace(spec) {
  if (!spec || typeof spec !== 'object') throw new HttpError(400, 'Workspace save must be an object');
  const id = spec.id === undefined ? crypto.randomUUID() : String(spec.id);
  if (!UUID.test(id)) throw new HttpError(400, 'Invalid workspace id');
  const name = typeof spec.name === 'string' ? spec.name.trim().slice(0, 256) : '';
  if (!name) throw new HttpError(400, 'Workspace name is required');
  const state = normalizeWorkspaceState(JSON.parse(JSON.stringify(spec.state ?? {})));
  const previous = await workspaces.get(id);
  if (!previous && spec.baseRevision !== undefined) throw new HttpError(404, 'Workspace not found');
  if (previous && spec.baseRevision !== previous.revision) throw new HttpError(409, 'Workspace revision conflict; reload before saving');
  const updatedAt = new Date(Math.max(Date.now(), previous ? Date.parse(previous.updatedAt) + 1 : 0)).toISOString();
  const document = {schema: 'arachnid.workspace', version: 1, id, name, revision: previous ? previous.revision + 1 : 1, createdAt: previous?.createdAt ?? updatedAt, updatedAt, state};
  await workspaces.put(document);
  return document;
}
async function workspace(id) { const doc = await workspaces.get(id); if (!doc) throw new HttpError(404, 'Workspace not found'); return {...doc, state: normalizeWorkspaceState(doc.state)}; }

// ---------- source providers ----------
async function s3Status() {
  try {
    const r = await fetch(`${BROKER_BASE}/api/aws/site/list?with_stats=1`, {headers: {Accept: 'application/json'}, signal: AbortSignal.timeout(20000)});
    const d = await r.json().catch(() => null);
    if (!r.ok || d?.ok === false) return {ready: false, detail: `${d?.error || 'broker error'} · HTTP ${r.status}`, status: r.status, code: null, endpoint: 'arachnid-flight.vercel.app'};
    return {ready: true, detail: `${d?.sites?.length || 0} sites via presign broker`, status: r.status, code: null, endpoint: 'arachnid-flight.vercel.app'};
  } catch (error) { return {ready: false, detail: error.name === 'TimeoutError' ? 'connection timed out' : error.message, status: null, code: null, endpoint: 'arachnid-flight.vercel.app'}; }
}
const offline = (id, label) => ({id, label, ready: false, detail: `${label} is not available in the web build yet`});

// ---------- router ----------
async function route(request, url, context = {}) {
  const p = url.pathname, m = request.method, q = k => url.searchParams.get(k);
  if (p === '/api/catalog' && m === 'GET') return json(200, {items: (await captures.all()).sort((a, b) => String(b.importedAt).localeCompare(String(a.importedAt))).map(publicItem), defaultId: null});
  if (p === '/api/library' && m === 'GET') return json(200, normalizeLibrary(await kv.get('library') || {}));
  if (p === '/api/library' && m === 'PUT') { const library = normalizeLibrary(await body(request)); await kv.set('library', library); return json(200, library); }
  if (p === '/api/workspaces' && m === 'GET') return json(200, {workspaces: (await workspaces.all()).map(({state, ...meta}) => meta).sort((a, b) => Date.parse(b.updatedAt) - Date.parse(a.updatedAt))});
  if (p === '/api/workspaces' && m === 'POST') return json(200, await saveWorkspace(await body(request)));
  let match;
  if ((match = /^\/api\/workspaces\/([a-f0-9-]+)$/.exec(p)) && m === 'GET') return json(200, await workspace(match[1]));
  if ((match = /^\/api\/workspaces\/([a-f0-9-]+)\/share$/.exec(p)) && m === 'GET') { const doc = await workspace(match[1]); return json(200, shareWorkspaceDocument(doc.name, doc.state)); }
  if (p === '/api/s3-check') return json(200, await s3Status());
  if (p === '/api/source-statuses') return json(200, {providers: [offline('local', 'Local'), offline('gdrive', 'Google Drive'), {id: 's3', label: 'S3', ...await s3Status()}, offline('gcs', 'Google Cloud')]});
  if (p === '/api/drive-check' && m === 'GET') return json(200, {ready: false, status: 'unavailable', title: 'Google Drive is not available in the web build yet', detail: 'Use S3 recordings.'});
  if (p.startsWith('/api/source-list/')) {
    const provider = p.split('/').at(-1);
    if (provider !== 's3') return json(501, {error: `${provider} browsing is not available in the web build yet; use S3`, webBuild: true});
    try { return json(200, {provider, prefix: q('prefix') || '', items: await registry.list('s3', {prefix: q('prefix') || '', query: q('q') || ''})}); }
    catch (error) { const s3 = await s3Status(); return json(503, {error: `S3 ${s3.ready ? error.message : s3.detail}.`, diagnostic: s3}); }
  }
  if (p === '/api/s3') {
    try { return json(200, {items: await registry.list('s3', {prefix: q('prefix') || ''})}); }
    catch { return json(503, {error: 'S3 presign broker is unavailable.'}); }
  }
  if (p === '/api/source-import' && m === 'POST') {
    const spec = await body(request), id = crypto.randomUUID(), name = String(spec.name || spec.id || 'recording').split('/').pop();
    const job = {id, name, state: 'processing'};
    importJobs.set(id, job);
    try { job.item = await registerS3(spec); job.state = 'done'; }
    catch (error) { if (!spec.async) throw error; job.state = 'failed'; job.error = error.message; }
    if (!spec.async) return json(200, {item: job.item, provenance: {version: 2, provider: 's3', sourceId: spec.id, streamed: true}});
    return json(202, jobView(job));
  }
  if (p === '/api/source-import' && m === 'GET') return json(200, {jobs: [...importJobs.values()].map(jobView)});
  if ((match = /^\/api\/source-import\/([a-f0-9-]{36})$/.exec(p)) && m === 'GET') { const job = importJobs.get(match[1]); if (!job) throw new HttpError(404, 'Unknown import'); return json(200, jobView(job)); }
  if ((match = /^\/api\/source-import\/([a-f0-9-]{36})\/cancel$/.exec(p)) && m === 'POST') { const job = importJobs.get(match[1]); if (!job) throw new HttpError(404, 'Unknown import'); return json(202, jobView(job)); }
  if (p.startsWith('/api/content/') && ['GET', 'HEAD'].includes(m)) return content(await capture(decodeURIComponent(p.split('/').at(-1))), request);
  if (p.startsWith('/api/topics/') && m === 'GET') {
    const record = await capture(decodeURIComponent(p.split('/').at(-1)));
    if (record.kind !== 'mcap') throw new HttpError(400, 'Topic listing needs an MCAP recording');
    return json(200, await describeMcap(record));
  }
  if (p === '/api/bag/index' && m === 'GET') return json(200, (await bagIndex(await capture(q('id')))).index);
  if (p === '/api/bag/message' && m === 'GET') {
    const record = await capture(q('id'));
    if (!/^\d+$/.test(q('channel') || '') || !/^\d+$/.test(q('index') || '')) throw new HttpError(400, 'A channel and frame index are required');
    const thermalFrame = Number(q('channel')) >= 1_000_000 ? await thermal.message(record, (await bagIndex(record)).index, Number(q('channel')), Number(q('index'))) : null;
    if (thermalFrame) return json(200, thermalFrame);
    return json(200, await bagReview.readBagMessage(await bagSource(record), Number(q('channel')), Number(q('index'))));
  }
  if (p === '/api/bag/thermal' && m === 'GET') return json(200, (await bagIndex(await capture(q('id')))).thermal);
  if (p === '/api/bag/thermal/attach' && m === 'POST') { const {id} = await body(request); return json(201, {thermal: (await bagIndex(await capture(id))).thermal, provenance: {provider: 's3', automatic: true}}); }
  if (p === '/api/segmentation/models' && m === 'GET') {
    // A restarted service worker forgets the page's runner list: ask the tab to re-announce.
    if (modelRuns.models().runtime !== 'browser') { await modelDispatch({type: 'studio-model-announce'}, context).catch(() => {}); await new Promise(r => setTimeout(r, 200)); }
    return json(200, modelRuns.models());
  }
  if (p === '/api/model-nodes/runs' && m === 'POST') return json(202, await modelRuns.submit(await body(request), context));
  if (p === '/api/model-nodes/runs' && m === 'GET' && q('view') === 'progress') {
    // Light rows for the progress bar (no per-frame results).
    return json(200, {jobs: modelRuns.list(q('captureId')).map(({id, state, stage, completed, total, unit, detail, error, started, finished, runner, request, result}) =>
      ({id, state, stage, completed, total, unit, detail, error, started, finished, runner, request: {modelId: request.modelId, topic: request.topic, captureId: request.captureId, tiling: request.tiling, nodeId: request.nodeId},
        timing: result?.timing || null}))});
  }
  if (p === '/api/model-nodes/runs' && m === 'GET') return json(200, {jobs: modelRuns.list(q('captureId'))});
  if ((match = /^\/api\/model-nodes\/runs\/([a-f0-9-]+)$/.exec(p)) && m === 'GET') { const job = await getRun(match[1]); if (!job) throw new HttpError(404, 'Unknown model-node run'); return json(200, job); }
  // ---------- Annotation node (web/sw/annotations.js) ----------
  const settings = () => settingsFromQuery(k => url.searchParams.get(k));
  if (p === '/api/annotations/runs' && m === 'GET') return json(200, {runs: await annotations.eligibleRuns(q('captureId'))});
  if ((match = /^\/api\/annotations\/source\/([a-f0-9-]{36})$/.exec(p)) && m === 'GET') return json(200, await annotations.summary(match[1], settings()));
  if ((match = /^\/api\/annotations\/source\/([a-f0-9-]{36})\/frames\/(\d+)\.png$/.exec(p)) && m === 'GET') return png(await annotations.renderFrame(match[1], Number(match[2]), settings(), q('product') || 'colored'));
  if (p === '/api/annotations/exports' && m === 'POST') { const {job, task} = await annotations.submit(await body(request)); context.waitUntil?.(task); return json(202, job); }
  if (p === '/api/annotations/exports' && m === 'GET') return json(200, {jobs: await annotations.list(q('runId'))});
  if ((match = /^\/api\/annotations\/exports\/([a-f0-9-]{36})$/.exec(p)) && m === 'GET') return json(200, await annotations.get(match[1]));
  if ((match = /^\/api\/annotations\/exports\/([a-f0-9-]{36})\/cancel$/.exec(p)) && m === 'POST') return json(202, await annotations.cancel(match[1]));
  if ((match = /^\/api\/annotations\/exports\/([a-f0-9-]{36})\/dataset\.tar$/.exec(p)) && m === 'GET') return download(await annotations.file(match[1], ':tar'), 'application/x-tar');
  if ((match = /^\/api\/annotations\/exports\/([a-f0-9-]{36})\/artifact$/.exec(p)) && m === 'GET') return download(await annotations.file(match[1], q('path')));
  if ((match = /^\/api\/model-nodes\/runs\/([a-f0-9-]+)\/plan$/.exec(p)) && m === 'GET') { const job = await getRun(match[1]); if (!job) throw new HttpError(404, 'Unknown model-node run'); return json(200, modelRuns.plan(match[1], job)); }
  if ((match = /^\/api\/model-nodes\/runs\/([a-f0-9-]+)\/cancel$/.exec(p)) && m === 'POST') return json(202, modelRuns.cancel(match[1]));
  if (p === '/api/model-nodes/max-source' && m === 'GET') return json(200, {target: null, reason: REMOTE_RUN.reason, desktopOnly: true});
  if (p === '/api/model-nodes/remote' && m === 'GET') return json(200, {available: false, desktopOnly: true, reason: REMOTE_RUN.reason});
  if (p === '/api/model-nodes/run-on-max' && m === 'POST') { const r = await runOnMax(await body(request)); return r instanceof Response ? r : json(202, r); }
  // The NN node's upload control calls globalThis.studioWebModelUpload (web/model-upload.js -> /api/web/models/*); a raw
  // POST here (older page) gets a pointer instead of a bare 501.
  if (p === '/api/segmentation/models/upload' && m === 'POST') return json(409, {error: 'In the web build, upload models from the NN node: reload this page so the web uploader loads (it publishes to /api/web/models).', webBuild: true});
  if (p === '/api/segmentation/models/probe' && m === 'POST') {
    const {id} = await body(request), model = modelRuns.models().models.find(x => x.id === id);
    if (!model) throw new HttpError(404, 'Unknown model');
    return json(200, {model: {...model, selectable: true}});
  }
  if (p === '/api/web-build') return json(200, {webBuild: true, implemented: IMPLEMENTED});
  return notYet(request, url);
}
export const IMPLEMENTED = ['GET /api/catalog', 'GET|PUT /api/library', 'GET|POST /api/workspaces', 'GET /api/workspaces/:id', 'GET /api/workspaces/:id/share',
  'GET /api/s3-check', 'GET /api/source-statuses', 'GET /api/drive-check', 'GET /api/source-list/s3', 'GET /api/s3',
  'POST|GET /api/source-import', 'GET /api/source-import/:id', 'POST /api/source-import/:id/cancel', 'GET|HEAD /api/content/:id',
  'GET /api/topics/:id', 'GET /api/bag/index', 'GET /api/bag/message', 'GET /api/bag/thermal + POST /api/bag/thermal/attach (S3 thermal.bin sidecar, auto-attached)',
  'GET /api/segmentation/models (in-browser runners: built-in + uploaded)', 'POST /api/segmentation/models/probe', '/api/web/models/* (server: upload, convert, publish, delete; not intercepted)', 'POST|GET /api/model-nodes/runs', 'GET /api/model-nodes/runs/:id', 'GET /api/model-nodes/runs/:id/plan', 'POST /api/model-nodes/runs/:id/cancel',
  'GET /api/model-nodes/max-source + GET /api/model-nodes/remote + POST /api/model-nodes/run-on-max (answer: needs the desktop backend)', 'GET /api/annotations/runs', 'GET /api/annotations/source/:runId', 'GET /api/annotations/source/:runId/frames/:i.png',
  'POST|GET /api/annotations/exports', 'GET /api/annotations/exports/:id', 'POST /api/annotations/exports/:id/cancel', 'GET /api/annotations/exports/:id/dataset.tar', 'GET /api/annotations/exports/:id/artifact'];

export async function handle(request, url = new URL(request.url), context = {}) {
  try { return await route(request, url, context); }
  catch (error) {
    const status = Number.isInteger(error.statusCode) && error.statusCode >= 400 && error.statusCode < 600 ? error.statusCode : 400;
    return json(status, {error: error.message || String(error), ...(error.code ? {code: error.code} : {}), ...(error.webBuild ? {webBuild: true} : {})});
  }
}
