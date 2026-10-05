// Uploaded-model registry for the web build, kept in the PRIVATE Vercel Blob store next to the built-in weights:
//   models/<file>.onnx      published weights (served to logged-in pages by middleware.js /models/*)
//   registry/<id>.json      one entry per uploaded model (merged with glass/webgpu/models.json in the page)
//   staging/<uuid>.<ext>    client uploads waiting for validation / conversion (deleted afterwards)
//   jobs/<id>.json          .pth -> ONNX conversion jobs (Vercel Sandbox)
//   parity/*.png            sample rig frames used by the conversion parity check
// Blob URLs and the read-write token never leave the server: responses carry ids, file names and metadata only.
import {createHash} from 'node:crypto';

export const FAMILIES = ['rfdetr-seg', 'yolo-seg', 'segformer'];
export const FAMILY_LABEL = {'rfdetr-seg': 'RF-DETR Seg', 'yolo-seg': 'YOLO-seg', segformer: 'SegFormer'};
export const MAX_UPLOAD_BYTES = 1024 ** 3;
export const STAGING = /^staging\/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\.(onnx|pt|pth)$/;
export const UPLOADED_ID = /^u-[a-z0-9][a-z0-9-]{0,60}-[0-9a-f]{12}$/;

export class HttpError extends Error { constructor(status, message, extra = {}) { super(message); this.status = status; Object.assign(this, extra); } }

export function slug(name) {
  return String(name || 'model').replace(/\.(onnx|pt|pth)$/i, '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 48) || 'model';
}
/** Stable id + file from the display name and the ONNX sha256 (same bytes => same id: re-uploads are duplicates). */
export function idFor(name, sha256) { const id = `u-${slug(name)}-${sha256.slice(0, 12)}`; return {id, file: `${id}.onnx`}; }

const str = (v, max = 200) => (typeof v === 'string' ? v.trim().slice(0, max) : '');
/** Validate the metadata a user typed (all optional); throws HttpError(400). */
export function normalizeMeta(raw = {}) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) throw new HttpError(400, 'metadata must be an object');
  const meta = {};
  const family = raw.family ?? 'auto';
  if (family !== 'auto' && !FAMILIES.includes(family)) throw new HttpError(400, `family must be auto or one of ${FAMILIES.join(', ')}`);
  meta.family = family;
  if (raw.classes != null && raw.classes !== '') {
    const list = Array.isArray(raw.classes) ? raw.classes : String(raw.classes).split(',');
    const classes = list.map(c => str(String(c), 128)).filter(Boolean);
    if (!classes.length || classes.length > 255) throw new HttpError(400, 'classes must list 1 to 255 names');
    meta.classes = classes;
  }
  for (const [key, lo, hi] of [['conf', 0.01, 0.99]]) if (raw[key] != null && raw[key] !== '') {
    const v = Number(raw[key]); if (!Number.isFinite(v) || v < lo || v > hi) throw new HttpError(400, `${key} must be between ${lo} and ${hi}`); meta[key] = v;
  }
  if (raw.imgsz != null && raw.imgsz !== '' && Number(raw.imgsz) !== 0) {
    const v = Number(raw.imgsz); if (!Number.isInteger(v) || v < 96 || v > 2048) throw new HttpError(400, 'imgsz must be a whole number from 96 to 2048'); meta.imgsz = v;
  }
  meta.label = str(raw.label, 120);
  meta.uploadedBy = str(raw.uploadedBy, 60);
  meta.name = str(raw.name, 200);
  return meta;
}

/** Registry entry -> what the page sees (models.json shape + upload provenance). No URLs. */
export function publicEntry(e) {
  return {id: e.id, task: 'segment', kind: e.kind, label: e.label, file: e.file, bytes: e.bytes, sha256: e.sha256, input: e.input, classes: e.classes,
    conf: e.conf, ...(e.numSelect ? {numSelect: e.numSelect} : {}), source: e.source, uploaded: e.uploaded};
}

export function createRegistry(blob) {
  // blob: {list, get, put, del, copy, head} from @vercel/blob (or a test double), always access 'private'.
  const opts = {access: 'private'};
  async function readJson(pathname) {
    const r = await blob.get(pathname, {...opts, useCache: false});
    if (!r || r.statusCode === 404 || !r.stream) return null;
    return new Response(r.stream).json();
  }
  const writeJson = (pathname, value) => blob.put(pathname, JSON.stringify(value), {...opts, contentType: 'application/json', addRandomSuffix: false, allowOverwrite: true});
  async function listPathnames(prefix) {
    const out = []; let cursor;
    do { const page = await blob.list({prefix, cursor, limit: 1000}); out.push(...page.blobs.map(b => ({pathname: b.pathname, size: b.size, uploadedAt: b.uploadedAt}))); cursor = page.hasMore ? page.cursor : undefined; } while (cursor);
    return out;
  }
  return {
    readJson, writeJson, listPathnames,
    async list() {
      const rows = await listPathnames('registry/');
      const entries = (await Promise.all(rows.filter(r => /^registry\/u-[a-z0-9-]+\.json$/.test(r.pathname)).map(r => readJson(r.pathname).catch(() => null)))).filter(Boolean);
      return entries.sort((a, b) => String(b.uploaded?.at).localeCompare(String(a.uploaded?.at)));
    },
    get: id => (UPLOADED_ID.test(id) ? readJson(`registry/${id}.json`) : null),
    put: entry => writeJson(`registry/${entry.id}.json`, entry),
    async remove(id) {
      if (!UPLOADED_ID.test(id)) throw new HttpError(400, 'Only uploaded models (u-…) can be deleted; built-in models are part of the build');
      const entry = await readJson(`registry/${id}.json`);
      if (!entry) throw new HttpError(404, 'Unknown uploaded model');
      await blob.del([`registry/${id}.json`, `models/${entry.file}`]);
      return entry;
    },
  };
}

/** Hash + collect a stream (Node Readable or web ReadableStream) with a byte cap. */
export async function readAll(stream, limit = MAX_UPLOAD_BYTES) {
  const hash = createHash('sha256'), parts = []; let size = 0;
  for await (const chunk of stream) {
    const c = chunk instanceof Uint8Array ? chunk : new Uint8Array(chunk);
    size += c.length; if (size > limit) throw new HttpError(413, 'Model exceeds the upload limit');
    hash.update(c); parts.push(c);
  }
  return {bytes: Buffer.concat(parts, size), sha256: hash.digest('hex'), size};
}
