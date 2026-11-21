// Depth Anything 3 assets for Run on max: the pinned source tree and the pinned checkpoint.
//
// Source: `git archive` of the pinned commit object (immutable by hash, independent of the working
// tree) restricted to src/, re-packed as a deterministic ustar (sorted, mtime 0) with an
// ARACHNID-SOURCE.json manifest (revision + sha256 of every file). The same bytes every time, so the
// tarball's sha256 addresses its cache on scanstation2 and is sent once. The host has no git;
// depth_anything_export.verify_source_manifest re-checks every file against the manifest.
//
// Checkpoint: the local Hugging Face cache snapshot of the pinned revision. Its sha256 must equal the
// profile's pinned checkpointSha256 (a partial download, e.g. a half-fetched DA3-Base, is refused with
// that reason). The verdict is cached per file signature so a 542 MB file is hashed once.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import {DEPTH_MODEL_PROFILES} from './depth-pipeline.mjs';
import {fileSignature, sameFileSignature} from './server-history.mjs';

export const DA3_SOURCE_SCHEMA = 'arachnid.da3-source/v1';
export const SOURCE_MANIFEST = 'ARACHNID-SOURCE.json';
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const fail = (message, code = 'NN_REMOTE_DA3', status = 503) => Object.assign(Error(message), {code, status, statusCode: status});

// ---------------------------------------------------------------- tar (pure, unit-tested)
/** Regular files of a tar stream (ustar/pax), as [{name, data}] in archive order. */
export function readTarFiles(buffer) {
  const files = [];
  let pos = 0, longName = null;
  while (pos + 512 <= buffer.length) {
    const header = buffer.subarray(pos, pos + 512);
    if (header.every(b => b === 0)) break;
    const field = (o, n) => header.subarray(o, o + n).toString('utf8').replace(/\0.*$/s, '');
    const size = parseInt(field(124, 12).trim() || '0', 8), type = field(156, 1) || '0';
    const prefix = field(345, 155), name = longName || (prefix ? prefix + '/' : '') + field(0, 100);
    const data = buffer.subarray(pos + 512, pos + 512 + size);
    pos += 512 + Math.ceil(size / 512) * 512;
    longName = null;
    if (type === 'x') { const m = data.toString('utf8').match(/\d+ path=([^\n]*)\n/); if (m) longName = m[1]; continue; }
    if (type === 'g' || type === '5') continue;
    if (type !== '0') throw fail(`Unsupported tar entry type ${type} for ${name}`);
    files.push({name, data: Buffer.from(data)});
  }
  return files;
}
function octal(value, length) { return value.toString(8).padStart(length - 1, '0') + '\0'; }
/** Deterministic ustar: files sorted by name, mode 0644, uid/gid 0, mtime 0. */
export function writeTar(files) {
  const blocks = [];
  for (const {name, data} of [...files].sort((a, b) => a.name < b.name ? -1 : a.name > b.name ? 1 : 0)) {
    if (Buffer.byteLength(name) > 99 || name.startsWith('/') || name.split('/').includes('..')) throw fail(`Unsafe or long tar name ${name}`);
    const h = Buffer.alloc(512);
    h.write(name, 0, 'utf8'); h.write(octal(0o644, 8), 100); h.write(octal(0, 8), 108); h.write(octal(0, 8), 116);
    h.write(octal(data.length, 12), 124); h.write(octal(0, 12), 136); h.write('        ', 148); h.write('0', 156);
    h.write('ustar\0', 257); h.write('00', 263);
    let sum = 0; for (const b of h) sum += b;
    h.write(sum.toString(8).padStart(6, '0') + '\0 ', 148);
    blocks.push(h, data, Buffer.alloc((512 - data.length % 512) % 512));
  }
  blocks.push(Buffer.alloc(1024));
  return Buffer.concat(blocks);
}
/** Files of the pinned src/ tree + manifest → deterministic tarball bytes. */
export function buildSourceTar(files, codeRevision) {
  const manifest = {schema: DA3_SOURCE_SCHEMA, codeRevision, files: Object.fromEntries(files.map(f => [f.name, sha256(f.data)]).sort())};
  return writeTar([...files, {name: SOURCE_MANIFEST, data: Buffer.from(JSON.stringify(manifest, null, 1) + '\n')}]);
}

// ---------------------------------------------------------------- source
export function da3Repo(env = process.env) { return env.DEPTH_ANYTHING_REPO || path.join(os.homedir(), 'dev/depth-anything-3'); }
/** Build (or reuse) the pinned source tarball. Returns {path, sha256, bytes, files, codeRevision}. */
export function da3SourceTarball({profile, repo = da3Repo(), cacheDir = path.join(os.tmpdir(), 'arachnid-da3-source')} = {}) {
  const revision = profile.codeRevision;
  if (!/^[a-f0-9]{40}$/.test(revision || '')) throw fail('Depth Anything profile has no pinned code revision');
  fs.mkdirSync(cacheDir, {recursive: true});
  const out = path.join(cacheDir, `da3-src-${revision.slice(0, 12)}.tar`), meta = out + '.json';
  try { const m = JSON.parse(fs.readFileSync(meta, 'utf8')); if (m.codeRevision === revision && fs.existsSync(out) && sha256(fs.readFileSync(out)) === m.sha256) return {path: out, ...m}; } catch {}
  const archive = spawnSync('git', ['-C', repo, 'archive', '--format=tar', revision, 'src'], {maxBuffer: 256 * 1024 * 1024});
  if (archive.status !== 0) throw fail(`The pinned DA3 source ${revision.slice(0, 12)} is not available in ${repo}: ${String(archive.stderr || archive.error?.message || '').trim().slice(-300)}`);
  const files = readTarFiles(archive.stdout);
  if (!files.some(f => f.name === 'src/depth_anything_3/api.py')) throw fail('The pinned DA3 archive has no src/depth_anything_3');
  const bytes = buildSourceTar(files, revision), digest = sha256(bytes);
  fs.writeFileSync(out + '.tmp', bytes); fs.renameSync(out + '.tmp', out);
  const info = {sha256: digest, bytes: bytes.length, files: files.length, codeRevision: revision};
  fs.writeFileSync(meta, JSON.stringify(info));
  return {path: out, ...info};
}

// ---------------------------------------------------------------- checkpoint
const verified = new Map();
export function hfSnapshotPath(profile, env = process.env) {
  const hub = env.HF_HUB_CACHE || path.join(env.HF_HOME || path.join(os.homedir(), '.cache/huggingface'), 'hub');
  return path.join(hub, 'models--' + profile.modelRepository.replace('/', '--'), 'snapshots', profile.modelRevision, 'model.safetensors');
}
/** The pinned checkpoint on this computer, sha256-verified. Throws a specific reason when it is
 * missing or incomplete. Returns {path, sha256, bytes}. */
export async function localDa3Checkpoint(modelId, {env = process.env, hash = fileSha256} = {}) {
  const profile = DEPTH_MODEL_PROFILES[modelId];
  if (!profile) throw fail(`Unknown Depth Anything model ${modelId}`, 'NN_REMOTE_DA3', 400);
  const link = hfSnapshotPath(profile, env);
  let real;
  try { real = fs.realpathSync(link); } catch { throw fail(`${modelId} weights (${profile.modelRepository}@${profile.modelRevision.slice(0, 8)}) are not cached on this computer; run it locally once to download them`, 'NN_REMOTE_DA3_WEIGHTS'); }
  const stat = fs.statSync(real), signature = fileSignature(real), seen = verified.get(real);
  if (seen && sameFileSignature(seen.signature, signature)) return {path: real, sha256: seen.sha256, bytes: stat.size};
  const digest = await hash(real);
  if (digest !== profile.checkpointSha256) throw fail(`${modelId} weights on this computer are incomplete or differ from the pinned checkpoint (sha256 ${digest.slice(0, 12)} ≠ ${profile.checkpointSha256.slice(0, 12)}, ${(stat.size / 1048576).toFixed(0)} MB)`, 'NN_REMOTE_DA3_WEIGHTS');
  verified.set(real, {signature, sha256: digest});
  return {path: real, sha256: digest, bytes: stat.size};
}
async function fileSha256(file) {
  const h = createHash('sha256');
  for await (const chunk of fs.createReadStream(file, {highWaterMark: 1 << 20})) h.update(chunk);
  return h.digest('hex');
}
