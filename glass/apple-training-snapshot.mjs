/** C15.2 — Live, persistent, shareable Apple training snapshots.
 *
 * The native trainer streams JSON progress lines and writes periodic
 * report/state artifacts; apple-training.mjs surfaces the live view via get():
 * status, progress {iteration,total,loss,gaussians}, tail, config and (only
 * after verification) artifacts. This module captures that view into a
 * sanitized, shareable snapshot and persists a bounded ring of them per job so
 * a running run can be shared/streamed without leaking local filesystem paths,
 * the private job directory, or any credential-looking token.
 *
 * Sharing rule (mirrors workspace-state.shareWorkspaceDocument): a shared
 * document carries no absolute paths, no local job-dir bindings and no secrets.
 * Artifact objects keep only {url, sha256, bytes, verified, ...} — never .path.
 */
import fs from 'node:fs';
import path from 'node:path';

export const APPLE_SNAPSHOT_SCHEMA = 'apple-training-snapshot-v1';
const RING = 20;                       // snapshots retained per job
const TAIL_CHARS = 4000;               // shared tail excerpt bound
const jobID = id => typeof id === 'string' && /^apple-[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/.test(id);

/** Redact absolute filesystem paths and obvious credentials from free text.
 * Absolute POSIX paths collapse to `‹path›/<basename>`; secrets to `‹redacted›`.
 * sha256 hex (64 chars) is intentionally preserved — it is a public identity. */
export function redactText(value) {
  if (typeof value !== 'string' || !value) return typeof value === 'string' ? value : '';
  let out = value;
  // key=secret / token: value / Authorization: Bearer xxx / aws-style keys.
  out = out.replace(/\b(?:AKIA|ASIA)[0-9A-Z]{12,}\b/g, '‹redacted›');
  out = out.replace(/\b(authorization|token|secret|password|passwd|api[_-]?key|access[_-]?key|bearer)\b(\s*[:=]\s*)("?)[^\s"'&]+\3/gi,
    (_m, k, sep) => `${k}${sep}‹redacted›`);
  // Absolute paths (>=2 segments) -> keep only the final component.
  out = out.replace(/(?<![\w.])\/(?:[A-Za-z0-9._~-]+\/)+[A-Za-z0-9._~-]+/g, m => '‹path›/' + m.split('/').filter(Boolean).pop());
  return out;
}

function sanitizeArtifacts(artifacts) {
  if (!artifacts || typeof artifacts !== 'object') return undefined;
  const out = {};
  for (const [name, a] of Object.entries(artifacts)) {
    if (!a || typeof a !== 'object') continue;
    // Drop .path (private job dir); keep only shareable, server-owned fields.
    const {path: _drop, ...rest} = a;
    const clean = {};
    for (const key of ['url', 'sha256', 'bytes', 'verified', 'gaussians', 'validation', 'nativeStateValidated', 'resumeAuthorized'])
      if (rest[key] !== undefined) clean[key] = rest[key];
    out[name] = clean;
  }
  return out;
}

/** Build a shareable snapshot from a get()-shaped job view. Pure. */
export function buildSnapshot(view, {capturedAt = new Date().toISOString()} = {}) {
  const v = view && typeof view === 'object' ? view : {};
  const p = v.progress && typeof v.progress === 'object' ? v.progress : {};
  const snap = {
    schema: APPLE_SNAPSHOT_SCHEMA,
    capturedAt,
    jobId: typeof v.id === 'string' ? v.id : null,
    runId: typeof v.runId === 'string' ? v.runId : null,
    status: typeof v.status === 'string' ? v.status : null,
    experimental: v.experimental === true,
    productionTraining: v.productionTraining === true,
    fullTrainingParity: v.fullTrainingParity === true,
    artifactVerified: v.artifactVerified === true,
    iterations: Number.isInteger(v.iterations) ? v.iterations : null,
    budgetMiB: Number.isInteger(v.budgetMiB) ? v.budgetMiB : null,
    buildIdentity: (typeof v.buildIdentity === 'string' && /^[a-f0-9]{64}$/.test(v.buildIdentity)) ? v.buildIdentity : null,
    createdAt: typeof v.createdAt === 'string' ? v.createdAt : null,
    finishedAt: typeof v.finishedAt === 'string' ? v.finishedAt : null,
    exitCode: Number.isInteger(v.exitCode) ? v.exitCode : (v.exitCode === null ? null : undefined),
    interrupted: v.interrupted === true ? true : undefined,
    progress: {
      iteration: Number.isInteger(p.iteration) ? p.iteration : 0,
      total: Number.isInteger(p.total) ? p.total : (Number.isInteger(v.iterations) ? v.iterations : null),
      loss: Number.isFinite(p.loss) ? p.loss : undefined,
      gaussians: Number.isInteger(p.gaussians) ? p.gaussians : undefined
    },
    config: v.config && typeof v.config === 'object' && !Array.isArray(v.config) ? {...v.config} : undefined,
    qualitySummary: v.qualitySummary ?? null,
    error: v.error ? redactText(v.error) : undefined,
    tailExcerpt: typeof v.tail === 'string' ? redactText(v.tail.slice(-TAIL_CHARS)) : '',
    artifacts: sanitizeArtifacts(v.artifacts),
    shareable: true,
    redactions: {absolutePathsRemoved: true, artifactPathsRemoved: true, credentialsRedacted: true}
  };
  for (const k of Object.keys(snap)) if (snap[k] === undefined) delete snap[k];
  return snap;
}

/**
 * @param workRoot  absolute Studio workspace root (a temp dir in tests).
 * @param getJob    id => apple-training get(id) view (throws for unknown).
 */
export function createAppleTrainingSnapshots({workRoot, getJob} = {}) {
  if (!path.isAbsolute(workRoot || '')) throw Error('Absolute workRoot is required');
  if (typeof getJob !== 'function') throw Error('getJob(id) is required');
  const root = path.join(workRoot, 'apple-training-snapshots');
  const dirFor = id => { if (!jobID(id)) throw Object.assign(Error('Invalid Apple training job id'), {statusCode: 400}); return path.join(root, id); };
  const stamp = () => new Date().toISOString().replace(/[:.]/g, '-');
  function readList(id) {
    const dir = dirFor(id);
    if (!fs.existsSync(dir)) return [];
    return fs.readdirSync(dir).filter(n => n.endsWith('.json')).sort()
      .map(name => {
        try {
          const snap = JSON.parse(fs.readFileSync(path.join(dir, name), 'utf8'));
          return {file: name, capturedAt: snap.capturedAt, status: snap.status,
            iteration: snap.progress?.iteration ?? null, total: snap.progress?.total ?? null};
        } catch { return null; }
      }).filter(Boolean);
  }
  function readLatest(id) {
    const dir = dirFor(id), list = readList(id);
    if (!list.length) return null;
    try { return JSON.parse(fs.readFileSync(path.join(dir, list.at(-1).file), 'utf8')); } catch { return null; }
  }
  // Only persist when the shareable content changed since the last snapshot, so
  // repeated polling of a quiescent job does not grow the ring unbounded.
  function changedSince(prev, next) {
    if (!prev) return true;
    const key = s => JSON.stringify([s.status, s.progress, s.artifactVerified, s.error, s.finishedAt, Object.keys(s.artifacts || {}).sort()]);
    return key(prev) !== key(next);
  }
  function prune(dir) {
    const files = fs.readdirSync(dir).filter(n => n.endsWith('.json')).sort();
    for (const name of files.slice(0, Math.max(0, files.length - RING)))
      try { fs.unlinkSync(path.join(dir, name)); } catch {}
  }
  /** Capture (and persist when changed) a snapshot of the current job view. */
  function capture(id) {
    const view = getJob(id);          // throws 404 for unknown ids
    const dir = dirFor(id);
    fs.mkdirSync(dir, {recursive: true, mode: 0o700});
    const snap = buildSnapshot(view);
    const previous = readLatest(id);
    if (changedSince(previous, snap)) {
      const tmp = path.join(dir, `.snap-${stamp()}.tmp`), file = path.join(dir, `${stamp()}-${snap.progress.iteration}.json`);
      fs.writeFileSync(tmp, JSON.stringify(snap, null, 2), {mode: 0o600});
      fs.renameSync(tmp, file);
      prune(dir);
      return snap;
    }
    return {...previous, capturedAt: snap.capturedAt, restated: true};
  }
  return {capture, list: readList, latest: id => { capture(id); return readLatest(id); }, buildSnapshot, redactText};
}
