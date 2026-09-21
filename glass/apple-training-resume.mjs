/**
 * Read-only, IO-independent resume policy. No process, filesystem or GPU access.
 * Snapshots/inspection results MUST come from trusted server adapters, never an
 * HTTP body. Hashes authenticate bytes against that authority, not their author.
 * See APPLE-RESUME-HANDOFF.md for the required native and filesystem contracts.
 */
import path from 'node:path';
import {createHash} from 'node:crypto';
import {isDeepStrictEqual as equal} from 'node:util';

export const APPLE_RESUME_PIN = '02f40876803a2cfb78c9602be2dc05a4e433280f';
export const APPLE_RESUME_LIMITS = Object.freeze({checkpointBytes: 8 * 1024 ** 3,
  metadataBytes: 1024 ** 2, jsonBytes: 16 * 1024 ** 2, frames: 256,
  preparedBytes: 8 * 1024 ** 3, iterations: 1000, gaussians: 2000000});
const PIN = APPLE_RESUME_PIN, L = APPLE_RESUME_LIMITS;
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const hashOK = s => typeof s === 'string' && /^[a-f0-9]{64}$/.test(s);
const jobOK = s => typeof s === 'string' && /^apple-[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/.test(s);
const object = o => o !== null && typeof o === 'object' && !Array.isArray(o);
const uint = (n, max = Number.MAX_SAFE_INTEGER) => Number.isSafeInteger(n) && n >= 0 && n <= max;
const abs = p => typeof p === 'string' && path.posix.isAbsolute(p) && path.posix.normalize(p) === p && !/[\\\x00-\x1f]/.test(p) && p !== '/';
const child = p => typeof p === 'string' && /^[A-Za-z0-9][A-Za-z0-9_.-]*$/.test(p);
const issuedPlans = new WeakMap();

export class AppleResumeError extends Error {
  constructor(code, message) { super(message); this.name = 'AppleResumeError'; this.code = code; this.statusCode = 422; }
}
const reject = (code, message) => { throw new AppleResumeError(code, message); };
function requireThat(ok, code, message) { if (!ok) reject(code, message); }
function keys(o, names, label) {
  requireThat(object(o) && equal(Object.keys(o).sort(), names.split(' ').sort()), 'UNSUPPORTED_METADATA', `${label}: missing or unknown fields`);
}
function frozen(value) {
  if (value && typeof value === 'object') { for (const v of Object.values(value)) frozen(v); Object.freeze(value); }
  return value;
}

// JSON.parse alone accepts duplicate keys and rounds large integer tokens. Walk
// the grammar first, including escaped keys, before accepting native metadata.
export function parseResumeJSON(bytes, maximum = L.jsonBytes) {
  requireThat(Buffer.isBuffer(bytes) && bytes.length > 0 && bytes.length <= maximum, 'SIZE_LIMIT', 'JSON byte limit exceeded or empty JSON');
  let s;
  try { s = new TextDecoder('utf-8', {fatal: true}).decode(bytes); }
  catch { reject('CORRUPT_JSON', 'JSON is not valid UTF-8'); }
  let i = 0;
  const bad = () => reject('CORRUPT_JSON', 'Invalid, duplicate-key, unsafe-number or excessively nested JSON');
  const ws = () => { while (/[ \t\r\n]/.test(s[i] ?? '\0')) i++; };
  function string() {
    const start = i++;
    while (i < s.length) {
      const c = s[i++];
      if (c === '"') { try { return JSON.parse(s.slice(start, i)); } catch { bad(); } }
      if (c === '\\') i++;
    }
    bad();
  }
  function value(depth) {
    if (depth > 64) bad();
    ws();
    const c = s[i];
    if (c === '"') { string(); return; }
    if (c === '{' || c === '[') {
      i++; ws(); const end = c === '{' ? '}' : ']', seen = new Set();
      if (s[i] === end) { i++; return; }
      while (true) {
        if (c === '{') {
          if (s[i] !== '"') bad();
          const key = string(); if (seen.has(key)) bad(); seen.add(key);
          ws(); if (s[i++] !== ':') bad();
        }
        value(depth + 1); ws();
        if (s[i] === end) { i++; return; }
        if (s[i++] !== ',') bad(); ws();
      }
    }
    const literal = /^(true|false|null)/.exec(s.slice(i));
    if (literal) { i += literal[0].length; return; }
    const num = /^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/.exec(s.slice(i));
    if (!num) bad();
    const n = Number(num[0]);
    if (!Number.isFinite(n) || Number.isInteger(n) && !Number.isSafeInteger(n)) bad();
    i += num[0].length;
  }
  value(0); ws(); if (i !== s.length) bad();
  try { return JSON.parse(s); } catch { bad(); }
}

/** Only the envelope/metadata are inspected here. Payload, CRC and RNG require
 * the native CPU inspection below. Never call this a complete checkpoint read. */
export function inspectAppleCheckpointMetadata({header, metadataBytes, fileBytes}) {
  requireThat(Buffer.isBuffer(header) && header.length === 32, 'CORRUPT_CHECKPOINT', 'Checkpoint needs the exact 32-byte header');
  requireThat(header.subarray(0, 8).equals(Buffer.from('LFVKCP01')), 'FOREIGN_CHECKPOINT', 'Expected Apple LFVKCP01, not a CUDA .resume or another format');
  const version = header.readUInt32LE(8), headerBytes = header.readUInt32LE(12);
  requireThat([1, 2].includes(version) && headerBytes === 32, 'UNSUPPORTED_CHECKPOINT', 'Unsupported Apple checkpoint version or header length');
  const meta = header.readBigUInt64LE(16), payload = header.readBigUInt64LE(24);
  requireThat(uint(fileBytes, L.checkpointBytes) && meta > 0n && meta <= BigInt(L.metadataBytes) && payload <= BigInt(L.checkpointBytes), 'SIZE_LIMIT', 'Checkpoint exceeds bounded file/metadata limits');
  requireThat(32n + meta + payload + 4n === BigInt(fileBytes) && Buffer.isBuffer(metadataBytes) && BigInt(metadataBytes.length) === meta, 'CORRUPT_CHECKPOINT', 'Truncated checkpoint, trailing bytes or mismatched declared lengths');
  const m = parseResumeJSON(metadataBytes, L.metadataBytes);
  keys(m, 'format pinned_ref iteration random_state schedule_state scene encoding arrays', 'checkpoint');
  requireThat(m.format === 'lichtfeld.mac.fp32.experimental' && m.encoding === 'float32-le' && m.pinned_ref === PIN, 'FOREIGN_CHECKPOINT', 'Checkpoint format, encoding or pinned revision differs');
  requireThat(uint(m.iteration, L.iterations), 'ITERATION_LIMIT', 'Checkpoint iteration exceeds Studio limits');
  keys(m.scene, 'count sh_degree sh_slots center radius', 'scene');
  const {count: n, sh_degree: degree, sh_slots: slots, center, radius} = m.scene;
  requireThat(uint(n, L.gaussians) && n > 0 && uint(degree, 3) && uint(slots, 12) && slots >= [0, 3, 6, 12][degree] && Array.isArray(center) && center.length === 3 && center.every(x => Number.isFinite(x) && Number.isFinite(Math.fround(x))) && Number.isFinite(radius) && Math.fround(radius) > 0 && Number.isFinite(Math.fround(radius)), 'CORRUPT_CHECKPOINT', 'Invalid bounded scene dimensions or metadata');
  const counts = [3*n, 3*n, Math.max(4, Math.ceil(n/32)*slots*128), 3*n, 4*n, n];
  const arrays = ['xyz', 'sh0', 'shN', 'scaling', 'rotation', 'opacity'].flatMap((name, k) => ['scene.', 'm.', 'v.'].map(prefix => ({name: prefix + name, count: counts[k]})));
  if (version === 2) arrays.push({name: 'strategy.refinement_scores', count: n});
  requireThat(equal(m.arrays, arrays) && BigInt(arrays.reduce((sum, a) => sum + a.count*4, 0)) === payload, 'CORRUPT_CHECKPOINT', 'Scene, all six Adam groups, refinement scores or payload dimensions disagree');
  requireThat(object(m.schedule_state) && object(m.random_state), 'CORRUPT_CHECKPOINT', 'Missing schedule or RNG object');
  return frozen({version, fileBytes, metadataBytes: Number(meta), payloadBytes: Number(payload), headerSha256: sha(header), metadataSha256: sha(metadataBytes), metadata: m, fullValidation: false});
}

function fp32(value, min, max, label, exclusive = false) {
  requireThat(Number.isFinite(value) && Math.fround(value) === value && !Object.is(value, -0) && value >= min && (exclusive ? value < max : value <= max) && (value === 0 || Math.abs(value) >= 2 ** -126), 'UNSUPPORTED_RECIPE', `${label}: expected exact finite normal FP32 in range (subnormals refused for std::stof)`);
  return String(value);
}

/** Exact current train_main.cpp recipe, not defaults filled into older recipes. */
export function appleResumeRecipeArguments(m) {
  const s = m?.schedule_state, r = s?.recipe;
  requireThat(r?.version === 2, 'UNSUPPORTED_RECIPE', 'Only the complete current version-2 recipe is supported; no legacy defaults');
  keys(r, 'version backend build_identity sampling rates adam_beta1 adam_beta2 adam_epsilon loss ssim_weight depth_weight regularization rasterizer optimizer precision strategy refinement', 'recipe');
  requireThat(hashOK(r.build_identity) && r.backend === 'apple-vulkan-experimental' && r.sampling === 'mt19937_64-modulo-training-count' && r.adam_beta1 === .9 && r.adam_beta2 === .999 && r.adam_epsilon === 1e-15 && r.rasterizer === 'vulkan-pinhole' && r.optimizer === 'dense-fp32' && r.precision === 'fp32-precise' && ['l1','l2','l1-ssim'].includes(r.loss), 'UNSUPPORTED_RECIPE', 'Unsupported optimizer, sampling, rasterizer, loss or precision recipe');
  requireThat(Number.isFinite(s.lr_scale) && s.lr_scale > 0 && s.lr_scale <= 100 && s.lr_scale >= 2 ** -1022 && equal(r.rates, [.000016,.0025,.0025/20,.005,.001,.025].map(x => x*s.lr_scale)) && s.loss === r.loss && s.ssim_weight === r.ssim_weight, 'UNSUPPORTED_RECIPE', 'Learning-rate schedule/loss does not reproduce the checkpoint recipe');
  keys(r.regularization, 'scaleWeight opacityWeight parameterization', 'regularization');
  requireThat(r.regularization.parameterization === 'activated-mean-raw-gradient', 'UNSUPPORTED_RECIPE', 'Unknown regularization parameterization');
  const args = ['--loss', r.loss, '--lr-scale', String(s.lr_scale), '--depth-weight', fp32(r.depth_weight, 0, 10, 'depthWeight'), '--scale-reg', fp32(r.regularization.scaleWeight, 0, Infinity, 'scaleWeight'), '--opacity-reg', fp32(r.regularization.opacityWeight, 0, Infinity, 'opacityWeight')];
  fp32(r.ssim_weight, 0, 1, 'ssimWeight');
  if (r.loss === 'l1-ssim') args.push('--ssim-weight', String(r.ssim_weight));
  else requireThat(r.ssim_weight === 0, 'UNSUPPORTED_RECIPE', 'Non-SSIM recipe has a nonzero SSIM weight');
  requireThat(['fixed-count','gradient-refine'].includes(r.strategy), 'UNSUPPORTED_RECIPE', 'Unsupported strategy');
  args.push('--strategy', r.strategy);
  if (r.strategy === 'fixed-count') requireThat(r.refinement === null, 'UNSUPPORTED_RECIPE', 'Fixed-count recipe contains refinement');
  else {
    const f = r.refinement;
    keys(f, 'maxGaussians refineEvery growFraction gradientThreshold pruneOpacity selection split', 'refinement');
    requireThat(uint(f.maxGaussians, L.gaussians) && f.maxGaussians > 0 && uint(f.refineEvery, 1000000) && f.refineEvery > 0 && f.selection === 'max-normalized-screen-gradient-topk-stable-ties' && f.split === 'pinned-long-axis', 'UNSUPPORTED_RECIPE', 'Unsupported refinement bounds or algorithm');
    args.push('--max-gaussians', String(f.maxGaussians), '--refine-every', String(f.refineEvery), '--grow-fraction', fp32(f.growFraction, 0, 1, 'growFraction'), '--gradient-threshold', fp32(f.gradientThreshold, 0, Infinity, 'gradientThreshold'), '--prune-opacity', fp32(f.pruneOpacity, 0, 1, 'pruneOpacity', true));
  }
  return frozen(args);
}

function validateState(envelope) {
  const m = envelope.metadata, s = m.schedule_state, r = s.recipe;
  keys(s, 'dataset_id loss lr_scale ssim_weight recipe initial_gaussians refinement_windows total_split total_pruned topology_changes topology_events', 'schedule');
  requireThat(hashOK(s.dataset_id) && ['initial_gaussians','refinement_windows','total_split','total_pruned','topology_changes'].every(k => uint(s[k])) && s.initial_gaussians > 0 && s.initial_gaussians <= L.gaussians && s.total_split <= 2e12 && s.total_pruned <= s.initial_gaussians + s.total_split && s.initial_gaussians+s.total_split-s.total_pruned === m.scene.count && s.refinement_windows <= m.iteration && s.topology_changes <= s.refinement_windows && Array.isArray(s.topology_events) && s.topology_events.length === Math.min(s.topology_changes, 100), 'CORRUPT_STATE', 'Inconsistent checkpoint topology accounting');
  requireThat((s.topology_changes === 0) === (s.total_split+s.total_pruned === 0) && s.topology_changes <= s.total_split+s.total_pruned, 'CORRUPT_STATE', 'Topology change count disagrees with split/prune totals');
  if (r.strategy === 'fixed-count') requireThat(envelope.version === 1 && !s.refinement_windows && !s.total_split && !s.total_pruned && !s.topology_changes && !s.topology_events.length, 'CORRUPT_STATE', 'Fixed-count checkpoint contains refinement state');
  else requireThat(envelope.version === 2 && m.scene.count <= r.refinement.maxGaussians && s.refinement_windows === Math.floor(m.iteration/r.refinement.refineEvery), 'CORRUPT_STATE', 'Missing or inconsistent refinement windows/scores');
  let prior, split = 0, pruned = 0;
  for (const e of s.topology_events) {
    keys(e,'stage iteration before after split pruned','topology event');
    requireThat(e.stage === 'refine' && ['iteration','before','after','split','pruned'].every(k => uint(e[k])) && e.iteration > 0 && e.iteration <= m.iteration && e.iteration % r.refinement.refineEvery === 0 && e.before > 0 && e.after > 0 && e.before <= r.refinement.maxGaussians && e.after <= r.refinement.maxGaussians && e.split + e.pruned > 0 && e.pruned <= e.before && e.split <= e.before-e.pruned && e.after === e.before+e.split-e.pruned && (!prior || e.iteration > prior.iteration && e.before === prior.after), 'CORRUPT_STATE', 'Invalid topology event history');
    prior = e; split += e.split; pruned += e.pruned;
  }
  requireThat(!prior || prior.after === m.scene.count && split <= s.total_split && pruned <= s.total_pruned && (s.topology_changes > 100 || s.topology_events[0].before === s.initial_gaussians && split === s.total_split && pruned === s.total_pruned), 'CORRUPT_STATE', 'Topology history disagrees with totals/current scene');
  keys(m.random_state, 'mt19937_64', 'RNG');
  // Token counts/meaning are implementation-dependent; only native extraction
  // and round-trip may validate this string. Do not synthesize or reseed it.
  requireThat(typeof m.random_state.mt19937_64 === 'string' && m.random_state.mt19937_64.length > 0 && m.random_state.mt19937_64.length <= 16384, 'CORRUPT_STATE', 'Missing or oversized serialized RNG');
}

function fileProof(p, expectedPath, maximum = L.checkpointBytes) {
  requireThat(object(p) && abs(expectedPath) && p.path === expectedPath && p.canonicalPath === expectedPath && p.kind === 'file' && p.links === 1 && p.stable === true && typeof p.device === 'string' && /^\d+$/.test(p.device) && typeof p.inode === 'string' && /^[1-9]\d*$/.test(p.inode) && typeof p.stamp === 'string' && p.stamp.length > 0, 'UNSAFE_PATH', `Unstable, aliased, linked or nonregular file: ${expectedPath}`);
  requireThat(uint(p.bytes, maximum) && p.bytes > 0 && hashOK(p.sha256), 'SIZE_LIMIT', `Invalid bounded file proof: ${expectedPath}`);
  return {path: p.path, canonicalPath: p.canonicalPath, kind: p.kind, links: p.links, stable: p.stable, device: p.device, inode: p.inode, stamp: p.stamp, bytes: p.bytes, sha256: p.sha256};
}
function jsonProof(p, expectedPath) {
  const proof = fileProof(p, expectedPath, L.jsonBytes);
  requireThat(Buffer.isBuffer(p.data) && p.data.length === proof.bytes && sha(p.data) === proof.sha256, 'STALE_ARTIFACT', `JSON bytes differ from their proof: ${expectedPath}`);
  const value = parseResumeJSON(p.data);
  requireThat(object(value), 'CORRUPT_JSON', `Expected a JSON object: ${expectedPath}`);
  return {proof, value};
}
function matchesArtifact(proof, expected) {
  requireThat(expected?.verified === true && expected.path === proof.path && expected.bytes === proof.bytes && expected.sha256 === proof.sha256, 'STALE_ARTIFACT', `Published artifact identity differs: ${proof.path}`);
}
export function appleResumeInventoryIdentity(root, files) {
  requireThat(abs(root) && Array.isArray(files) && files.length > 0 && files.length <= 1024, 'INVALID_INVENTORY', 'Expected a bounded inventory under a canonical root');
  const rows = files.map(p => {
    requireThat(typeof p?.path === 'string' && p.path.startsWith(root+'/'), 'UNSAFE_PATH', 'Inventory file escaped its root');
    const f = fileProof(p,p.path);
    return [f.path.slice(root.length+1),f.bytes,f.sha256];
  }).sort((a,b) => a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0);
  requireThat(new Set(rows.map(r => r[0])).size === rows.length, 'INVALID_INVENTORY', 'Duplicate inventory paths');
  return sha(Buffer.from(JSON.stringify(rows)));
}
function checkConfig(c, r, lr) {
  requireThat(object(c) && Object.keys(c).every(k => ['strategy','loss','depthWeight','maxGaussians','refineEvery','growFraction','gradientThreshold','pruneOpacity','ssimWeight','scaleReg','opacityReg','lrScale'].includes(k)), 'INCOMPATIBLE_CONFIG', 'Original Studio configuration missing or unknown');
  requireThat(c.strategy === r.strategy && c.loss === r.loss && Math.fround(c.depthWeight ?? 0) === r.depth_weight, 'INCOMPATIBLE_CONFIG', 'Parent strategy/loss/depth differs from checkpoint');
  for (const [k,v] of [['ssimWeight',r.ssim_weight],['scaleReg',r.regularization.scaleWeight],['opacityReg',r.regularization.opacityWeight]]) if (Object.hasOwn(c,k)) requireThat(Math.fround(c[k]) === v, 'INCOMPATIBLE_CONFIG', `Parent ${k} differs from checkpoint`);
  if (Object.hasOwn(c,'lrScale')) requireThat(c.lrScale === lr, 'INCOMPATIBLE_CONFIG', 'Parent learning rate differs from checkpoint');
  if (r.strategy === 'gradient-refine') for (const k of ['maxGaussians','refineEvery','growFraction','gradientThreshold','pruneOpacity']) requireThat((['maxGaussians','refineEvery'].includes(k) ? c[k] : Math.fround(c[k])) === r.refinement[k], 'INCOMPATIBLE_CONFIG', `Parent ${k} differs from checkpoint`);
}

function preparedCopies(prepared, jobDir, m) {
  const doc = jsonProof(prepared?.manifest, `${jobDir}/prepared/dataset.json`), d = doc.value;
  requireThat(doc.proof.sha256 === m.schedule_state.dataset_id && d.schema_version === 1 && d.kind === 'lichtfeld-apple-experimental-rgb' && d.rgb_encoding === 'uint8-div-255-no-gamma-transform' && abs(d.source), 'STALE_DATASET', 'Prepared dataset identity/schema differs from checkpoint');
  keys(d, `schema_version kind source rgb_encoding frames${Object.hasOwn(d,'depth') ? ' depth' : ''}${Object.hasOwn(d,'evaluationSplitProof') ? ' evaluationSplitProof' : ''}`, 'prepared dataset');
  if (Object.hasOwn(d,'evaluationSplitProof')) requireThat(typeof d.evaluationSplitProof === 'string' && (hashOK(d.evaluationSplitProof) || /^generated-every-[1-9][0-9]{0,6}$/.test(d.evaluationSplitProof)), 'INCOMPATIBLE_DATASET', 'Unknown evaluation split provenance');
  requireThat(Array.isArray(d.frames) && d.frames.length > 0 && d.frames.length <= L.frames && d.frames.some(f => f?.split === 'train'), 'INCOMPATIBLE_DATASET', 'Invalid bounded prepared camera set');
  const depth = Object.hasOwn(d,'depth'), names = new Set(), files = new Set(), timestamps = new Set(), copies = [{source: doc.proof, relative: 'prepared/dataset.json'}];
  requireThat(!m.schedule_state.recipe.depth_weight || depth, 'INCOMPATIBLE_DATASET', 'Depth recipe requires its original registered targets');
  if (depth) requireThat(d.depth?.units === 'm' && d.depth.representation === 'camera-z' && d.depth.registeredTo === 'color' && d.depth.registrationVerified === true && hashOK(d.depth.manifestSha256) && object(d.depth.provenance), 'INCOMPATIBLE_DATASET', 'Missing metric-depth registration/provenance');
  requireThat(Array.isArray(prepared.files) && prepared.files.length <= L.frames*3, 'INCOMPATIBLE_DATASET', 'Missing bounded prepared file inventory');
  const inventory = new Map();
  for (const p of prepared.files) { requireThat(object(p) && typeof p.path === 'string' && !inventory.has(p.path), 'INCOMPATIBLE_DATASET', 'Invalid/duplicate prepared file inventory'); inventory.set(p.path,p); }
  function add(name, hash, bytes) {
    requireThat(child(name) && name !== 'dataset.json' && !files.has(name) && hashOK(hash), 'INCOMPATIBLE_DATASET', 'Unsafe, duplicate or missing prepared payload');
    const expectedPath = `${jobDir}/prepared/${name}`, p = fileProof(inventory.get(expectedPath), expectedPath, 4096*4096*12);
    requireThat(p.sha256 === hash && p.bytes === bytes, 'STALE_DATASET', `Prepared payload differs: ${name}`);
    files.add(name); copies.push({source:p, relative:`prepared/${name}`});
  }
  for (const f of d.frames) {
    requireThat(object(f) && child(f.name) && !names.has(f.name) && ['train','holdout'].includes(f.split), 'INCOMPATIBLE_DATASET', 'Duplicate/invalid camera name or split'); names.add(f.name);
    const c = f.camera;
    requireThat(object(c) && uint(c.width,4096) && c.width > 0 && uint(c.height,4096) && c.height > 0 && ['fx','fy','cx','cy'].every(k => Number.isFinite(c[k]) && Number.isFinite(Math.fround(c[k]))) && c.fx > 0 && c.fy > 0 && Array.isArray(c.world_to_camera) && c.world_to_camera.length === 16 && c.world_to_camera.every(v => Number.isFinite(v) && Number.isFinite(Math.fround(v))), 'INCOMPATIBLE_DATASET', 'Invalid camera calibration');
    const pixels = c.width*c.height;
    add(f.rgb, f.sha256, pixels*12);
    if (Object.hasOwn(f,'rgb8')) add(f.rgb8, f.rgb8_sha256, pixels*3);
    else requireThat(!Object.hasOwn(f,'rgb8_sha256'), 'INCOMPATIBLE_DATASET', 'Orphan uint8 RGB hash');
    if (depth) {
      requireThat(uint(f.depth_valid_pixels,pixels) && f.depth_valid_pixels > 0 && typeof f.depth_source_timestamp_ns === 'string' && /^[1-9][0-9]{0,19}$/.test(f.depth_source_timestamp_ns) && BigInt(f.depth_source_timestamp_ns) <= 0xffffffffffffffffn, 'INCOMPATIBLE_DATASET', 'Invalid depth validity/timestamp');
      requireThat(!timestamps.has(f.depth_source_timestamp_ns), 'INCOMPATIBLE_DATASET', 'Duplicate original depth timestamp'); timestamps.add(f.depth_source_timestamp_ns);
      add(f.depth, f.depth_sha256, pixels*4);
    } else requireThat(!Object.keys(f).some(k => k.startsWith('depth')), 'INCOMPATIBLE_DATASET', 'Depth frame lacks registration metadata');
  }
  requireThat(files.size === inventory.size && copies.reduce((n,c) => n+c.source.bytes,0) <= L.preparedBytes, 'SIZE_LIMIT', 'Unexpected prepared files or excessive prepared bytes');
  return {doc, copies};
}

/**
 * trusted is an authenticated, fresh server snapshot, not user input. request
 * admits only parentId and ABSOLUTE totalIterations. See the handoff schema.
 * The return value is a reviewable copy/argument plan, never permission to spawn.
 */
export function prepareAppleResumePlan(trusted, request) {
  requireThat(object(request) && equal(Object.keys(request).sort(), ['parentId','totalIterations']) && jobOK(request.parentId) && uint(request.totalIterations,L.iterations) && request.totalIterations > 0, 'INVALID_REQUEST', 'Only parentId and totalIterations (1..1000) are accepted');
  const {parent, checkpoint, prepared, source, build, destination, nativeInspection: native} = trusted ?? {};
  requireThat(abs(parent?.jobsRoot) && parent.authorized === true && parent.quiescent === true && parent.id === request.parentId && hashOK(parent.recordSha256), 'FOREIGN_JOB', 'Parent must be an authenticated, quiescent server-owned job');
  const dir = `${parent.jobsRoot}/${parent.id}`;
  const record = jsonProof(parent.record, `${dir}/job.json`), j = record.value.job;
  requireThat(record.proof.sha256 === parent.recordSha256 && record.value.schemaVersion === 1 && j?.id === parent.id && typeof j.runId === 'string' && /^[A-Za-z0-9_-]{1,120}$/.test(j.runId), 'FOREIGN_JOB', 'Parent record identity differs from authenticated authority');
  requireThat(['cancelled','experimental-complete'].includes(j.status), 'NONTERMINAL_JOB', 'Only verified cancelled or completed jobs can resume; failed/active jobs are ineligible');
  requireThat(j.interrupted !== true && typeof j.finishedAt === 'string' && Number.isFinite(Date.parse(j.finishedAt)) && j.experimental === true && j.productionTraining === false && j.fullTrainingParity === false && uint(j.iterations,L.iterations) && j.iterations > 0 && j.exitCode === (j.status === 'cancelled' ? 130 : 0), 'INCOMPATIBLE_JOB', 'Interrupted or unverified terminal job');
  requireThat(j.artifacts?.checkpoint?.verified === true, 'CHECKPOINT_PROOF_MISSING', 'Parent lacks a published checkpoint SHA/size proof; legacy completed jobs need an explicit trusted adoption step');
  const cp = fileProof(checkpoint?.file, `${dir}/output/state.lfapple`);
  matchesArtifact(cp, j.artifacts.checkpoint);
  const envelope = inspectAppleCheckpointMetadata({header:checkpoint.header, metadataBytes:checkpoint.metadataBytes, fileBytes:cp.bytes});
  const m = envelope.metadata, recipeArgs = appleResumeRecipeArguments(m), recipe = m.schedule_state.recipe;
  validateState(envelope);
  requireThat(request.totalIterations >= j.iterations && request.totalIterations > m.iteration && m.iteration <= j.iterations && (j.status !== 'experimental-complete' || m.iteration === j.iterations), 'ITERATION_CONFLICT', 'Use an absolute total extending the checkpoint without shrinking the parent goal');
  requireThat(j.progress?.iteration === m.iteration && j.progress?.total === j.iterations, 'STALE_JOB', 'Parent progress differs from the checkpoint iteration');
  checkConfig(j.config, recipe, m.schedule_state.lr_scale);
  requireThat(build?.capabilities?.schemaVersion === 1 && build.capabilities.pinnedRevision === PIN && build.capabilities.backend === 'apple-vulkan-experimental' && build.capabilities.experimentalTraining === true && build.capabilities.productionTraining === false && build.capabilities.fullTrainingParity === false && build.capabilities.cudaCheckpointTransfer === false && build.capabilities.cudaRuntimeRequired === false && hashOK(j.buildIdentity) && build.capabilities.buildIdentity === j.buildIdentity && recipe.build_identity === j.buildIdentity, 'INCOMPATIBLE_BUILD', 'Exact parent, checkpoint and executable build identities must match');
  requireThat(Array.isArray(build.capabilities.strategies) && build.capabilities.strategies.includes(recipe.strategy) && Array.isArray(build.capabilities.losses) && build.capabilities.losses.includes(recipe.loss) && build.capabilities.checkpointFormat === 'apple-fp32-v1' && (envelope.version === 1 || build.capabilities.refinementCheckpointFormat === 'apple-fp32-v2'), 'INCOMPATIBLE_BUILD', 'Build lacks the checkpoint recipe/format capability');
  const binary = fileProof(build.file, build.file?.path);
  requireThat(binary.sha256 === parent.binarySha256 && uint(parent.budgetMiB,24576) && parent.budgetMiB >= 64, 'INCOMPATIBLE_BUILD', 'Original binary hash or resource budget attestation missing/different');
  requireThat(abs(build.runtimeRoot) && Array.isArray(build.runtimeFiles) && build.runtimeFiles.length > 0 && build.runtimeFiles.length <= 256 && hashOK(parent.runtimeIdentity) && appleResumeInventoryIdentity(build.runtimeRoot,build.runtimeFiles) === parent.runtimeIdentity, 'INCOMPATIBLE_BUILD', 'Original runtime/shader identity inventory is missing or changed');
  const runtime = build.runtimeFiles.map(p => fileProof(p,p.path));
  const report = jsonProof(parent.report, `${dir}/output/report.json`);
  requireThat(report.value.status === j.status && report.value.iteration === m.iteration, 'STALE_JOB', 'Native terminal report differs from checkpoint/job');
  const originals = [record.proof, cp, binary, report.proof, ...runtime];
  if (j.status === 'cancelled') requireThat(report.value.checkpoint === 'state.lfapple', 'STALE_JOB', 'Cancelled report does not identify its checkpoint');
  else {
    matchesArtifact(report.proof, j.artifacts.report);
    const ply = fileProof(parent.trainedPLY, `${dir}/output/trained.ply`); matchesArtifact(ply,j.artifacts.trainedPLY); originals.push(ply);
    const r = report.value, s = m.schedule_state;
    requireThat(j.artifactVerified === true && r.artifactVerified === true && r.fullParity === false && r.buildIdentity === recipe.build_identity && r.datasetId === s.dataset_id && r.gaussians === m.scene.count && r.loss === recipe.loss && r.strategy === recipe.strategy && r.optimizer === recipe.optimizer && r.depthWeight === recipe.depth_weight && r.ssimWeight === recipe.ssim_weight && equal(r.regularization,recipe.regularization) && equal(r.refinement,recipe.refinement) && r.initialGaussians === s.initial_gaussians && r.refinementWindows === s.refinement_windows && r.totalSplit === s.total_split && r.totalPruned === s.total_pruned && r.topologyChanges === s.topology_changes && equal(r.topologyEvents,s.topology_events) && r.topologyEventsTruncated === (s.topology_changes > 100), 'STALE_JOB', 'Completed report recipe/state differs from checkpoint');
  }
  const data = preparedCopies(prepared, dir, m);
  const provenanceCopies = [];
  requireThat(source?.authorized === true && source.runId === j.runId && source.root === data.doc.value.source && hashOK(source.identity) && source.identity === parent.sourceIdentity && Array.isArray(source.files) && source.files.length >= 3 && source.files.length <= 1024, 'FOREIGN_SOURCE', 'Original validated source identity is missing or changed; do not reprepare');
  const sourceFiles = source.files.map(p => { requireThat(abs(source.root) && typeof p?.path === 'string' && p.path.startsWith(source.root+'/'), 'FOREIGN_SOURCE', 'Source evidence escaped approved dataset'); return fileProof(p,p.path); });
  requireThat(new Set(sourceFiles.map(p => p.path)).size === sourceFiles.length && ['sparse/0/cameras.bin','sparse/0/images.bin',...data.doc.value.frames.map(f => `images/${f.name}`)].every(p => sourceFiles.some(f => f.path === `${source.root}/${p}`)), 'FOREIGN_SOURCE', 'Source camera/model/image identity inventory is incomplete');
  const sourceIdentity = appleResumeInventoryIdentity(source.root,sourceFiles);
  requireThat(sourceIdentity === source.identity && sourceFiles.reduce((n,p)=>n+p.bytes,0) <= L.preparedBytes, 'FOREIGN_SOURCE', 'Source inventory does not match its original bounded identity');
  if (hashOK(data.doc.value.evaluationSplitProof)) requireThat(sourceFiles.some(p => p.path === `${source.root}/meta/evaluation-split.json` && p.sha256 === data.doc.value.evaluationSplitProof) && sourceFiles.some(p => p.path === `${source.root}/sparse/0/points3D.bin`), 'FOREIGN_SOURCE', 'Saved evaluation split/model proof is missing or changed');
  if (data.doc.value.depth) {
    requireThat(parent.depthManifest?.path?.startsWith(`${dir}/sensor-depth/`) && child(path.posix.basename(parent.depthManifest.path)) && path.posix.dirname(parent.depthManifest.path) === `${dir}/sensor-depth`, 'FOREIGN_SOURCE', 'Missing original owned sensor-depth manifest');
    const depth = jsonProof(parent.depthManifest,parent.depthManifest.path), d = data.doc.value.depth;
    requireThat(depth.proof.sha256 === d.manifestSha256 && depth.proof.sha256 === j.depthSource?.sha256 && depth.proof.bytes === j.depthSource?.bytes && depth.proof.path === j.depthSource?.path && depth.value.dataset === source.root && depth.value.kind === 'lichtfeld-apple-metric-depth' && depth.value.schema_version === 1 && equal(depth.value.source,d.provenance), 'FOREIGN_SOURCE', 'Original sensor-depth provenance differs from prepared dataset/parent');
    originals.push(depth.proof);
    provenanceCopies.push({source:depth.proof,relative:`sensor-depth/${path.posix.basename(depth.proof.path)}`});
  }
  const seed = fileProof(parent.seed, `${dir}/seed.ply`);
  requireThat(source.seed?.verified === true && source.seed.sha256 === seed.sha256 && source.seed.bytes === seed.bytes && source.seed.gaussians === m.schedule_state.initial_gaussians, 'FOREIGN_SOURCE', 'Parent seed does not match the validated source artifact');
  originals.push(seed, ...sourceFiles, ...data.copies.map(c => c.source));
  provenanceCopies.push({source:seed,relative:'seed.ply'});
  const recipeSha256 = sha(Buffer.from(JSON.stringify(recipe))), rngStateSha256 = sha(Buffer.from(m.random_state.mt19937_64));
  requireThat(object(native), 'NATIVE_INSPECTION_REQUIRED', 'Full CPU checkpoint/dataset/recipe/RNG inspection is unavailable; metadata alone cannot authorize resume');
  requireThat(native.schema === 'apple-resume-inspection-v1' && native.complete === true && native.gpuInitialized === false && native.pinnedRevision === PIN && native.buildIdentity === j.buildIdentity && native.binarySha256 === binary.sha256 && native.checkpoint?.path === cp.path && native.checkpoint.bytes === cp.bytes && native.checkpoint.sha256 === cp.sha256 && native.checkpoint.headerSha256 === envelope.headerSha256 && native.checkpoint.metadataSha256 === envelope.metadataSha256 && native.datasetId === m.schedule_state.dataset_id && native.recipeSha256 === recipeSha256 && native.rngStateSha256 === rngStateSha256 && equal(native.recipeArguments,recipeArgs) && equal(native.preparedFiles,data.copies.map(c => ({path:c.source.path,bytes:c.source.bytes,sha256:c.source.sha256}))), 'NATIVE_INSPECTION_FAILED', 'Native inspection is incomplete, stale, foreign or not bound to these exact bytes/arguments');
  const checks = ['crc32','finitePayload','allAdamMoments','strategyState','rngRoundTrip','recipeMatch','datasetPayloads','cameraOrder'];
  requireThat(object(native.checks) && checks.every(k => native.checks[k] === true), 'NATIVE_INSPECTION_FAILED', 'Native inspection did not validate all continuation state');
  requireThat(destination?.jobsRoot === parent.jobsRoot && destination.rootCanonical === parent.jobsRoot && destination.absent === true && jobOK(destination.id) && destination.id !== parent.id, 'UNSAFE_DESTINATION', 'Resume requires a new server-allocated job ID under the canonical job root');
  const newDir = `${parent.jobsRoot}/${destination.id}`;
  const copies = [{source:cp,relative:'resume-input/state.lfapple'},...data.copies,...provenanceCopies].map(c => ({...c,destination:`${newDir}/${c.relative}`}));
  const args = ['--experimental','--dataset',`${newDir}/prepared/dataset.json`,'--resume',`${newDir}/resume-input/state.lfapple`,'--output',`${newDir}/output`,'--iterations',String(request.totalIterations),'--budget-mib',String(parent.budgetMiB),...recipeArgs];
  requireThat(new Set(originals.map(p => p.path)).size === originals.length, 'INVALID_INVENTORY', 'Source/runtime/original inventories overlap');
  const plan = frozen({schema:'apple-resume-plan-v1',readyToLaunch:false,experimental:true,cudaCheckpointTransfer:false,productionTraining:false,fullTrainingParity:false,parentId:j.id,runId:j.runId,id:destination.id,directory:newDir,output:`${newDir}/output`,completedIterations:m.iteration,totalIterations:request.totalIterations,remainingIterations:request.totalIterations-m.iteration,identities:{parentRecordSha256:record.proof.sha256,checkpointSha256:cp.sha256,datasetId:m.schedule_state.dataset_id,sourceIdentity:source.identity,seedSha256:seed.sha256,buildIdentity:j.buildIdentity,binarySha256:binary.sha256,runtimeIdentity:parent.runtimeIdentity,recipeSha256,rngStateSha256},recipe:structuredClone(recipe),originalFiles:originals,copies,invocation:{file:binary.path,args,cwd:newDir,shell:false},requirements:['exclusive-copy-staging','revalidate-all-originals','exclusive-launch-lock']});
  issuedPlans.set(plan, originals);
  return plan;
}

/** Pure final comparison of a fresh trusted filesystem snapshot under the
 * parent's launch lock. The caller performs exclusive copies, not links, then
 * supplies all original and staged file proofs. This function never writes. */
export function validateAppleResumeStaging(plan, stage) {
  const originals = issuedPlans.get(plan);
  requireThat(originals, 'UNTRUSTED_PLAN', 'Use a plan issued in this process; persisted/request plans are not launch authority');
  requireThat(stage?.directory === plan.directory && stage.canonicalDirectory === plan.directory && stage.exclusivelyReserved === true && stage.mode === 0o700 && stage.outputAbsent === true && stage.launchLockHeld === true, 'UNSAFE_DESTINATION', 'New private job directory, absent output and exclusive launch lock required');
  requireThat(Array.isArray(stage.originals) && stage.originals.length === originals.length && Array.isArray(stage.files) && stage.files.length === plan.copies.length && equal(stage.entries?.slice().sort(),plan.copies.map(c => c.relative).sort()), 'STALE_STAGING', 'Unexpected, missing or extra staged/original files');
  const current = new Map(stage.originals.map(p => [p.path,p]));
  requireThat(current.size === originals.length, 'STALE_STAGING', 'Duplicate original proofs');
  for (const p of originals) requireThat(equal(fileProof(current.get(p.path),p.path),p), 'STALE_STAGING', `Original changed before launch: ${p.path}`);
  const staged = new Map(stage.files.map(p => [p.path,p])), inodes = new Set(originals.map(p => `${p.device}:${p.inode}`));
  requireThat(staged.size === plan.copies.length, 'STALE_STAGING', 'Duplicate staging proofs');
  const verified = [];
  for (const c of plan.copies) {
    const p = fileProof(staged.get(c.destination),c.destination), inode = `${p.device}:${p.inode}`;
    requireThat(p.bytes === c.source.bytes && p.sha256 === c.source.sha256 && !inodes.has(inode), 'STALE_STAGING', 'Staged copy differs or reuses an old/shared mutable inode');
    inodes.add(inode); verified.push(p);
  }
  issuedPlans.delete(plan);
  return frozen({schema:'apple-resume-launch-v1',readyToLaunch:true,plan,stagedFiles:verified,invocation:plan.invocation});
}
