// Custom node types: reusable, user-defined image nodes backed by either the
// existing ONNX adapter contract or a user-authored Python adapter script.
// Definitions persist under <workspace>/custom-nodes; instances live in the
// saved workspace as model nodes with a `customNodeId`; runs go through the
// model-node service via the runner wrapper below. See CUSTOM-NODES.md.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash, randomUUID} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {PNG} from 'pngjs';
import {packedImage, readImageDimensions, readValidatedPng, runDepthCommand} from './depth-pipeline.mjs';
import {captureRevision, openModelRecording, digestBytes} from './model-node-weave.mjs';
import {encodePng} from './tools/rig_bag_sample.mjs';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
export const CUSTOM_TOOL = path.join(ROOT, 'tools/custom_node_runtime.py');
export const MODEL_TOOL = path.join(ROOT, 'tools/model_node_runtime.py');
export const CUSTOM_NODE_SCHEMA = 'arachnid.custom-node/v1';
export const OUTPUT_KINDS = ['overlay', 'labels', 'confidence', 'depth', 'json'];
export const INPUT_KINDS = ['rgb', 'depth', 'thermal'];
export const IMPLEMENTATIONS = ['python', 'onnx'];
export const CLAUDE_MODEL = 'claude-opus-5';
export const CUSTOM_LABEL = 'custom adapter · user code';
export const ONNX_LABEL = 'custom node · ONNX contract';
const SLUG = /^[a-z0-9][a-z0-9-]{1,63}$/, HEX = /^[a-f0-9]{64}$/, ISO = /^\d{4}-\d\d-\d\dT[\d:.]+Z$/;
const MAX_SCRIPT_BYTES = 1024 * 1024, MAX_OPTIONS_BYTES = 16 * 1024, MAX_PREVIEW_BYTES = 4 * 1024 ** 2;
export const fail = (message, status = 400) => Object.assign(Error(message), {status, statusCode: status});
const now = () => new Date().toISOString();
const plain = v => v && typeof v === 'object' && !Array.isArray(v) ? v : {};
const text = (v, n, label, {required = false} = {}) => {
  if (v == null || v === '') { if (required) throw fail(`${label} is required`); return ''; }
  if (typeof v !== 'string' || /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/.test(v)) throw fail(`${label} must be text`);
  const value = v.trim();
  if (value.length > n) throw fail(`${label} is longer than ${n} characters`);
  if (required && !value) throw fail(`${label} is required`);
  return value;
};
const num = (v, d, min, max, label) => {
  if (v == null || v === '') return d;
  if (typeof v !== 'number' || !Number.isFinite(v) || v < min || v > max) throw fail(`${label} must be between ${min} and ${max}`);
  return v;
};
const registryId = (v, label) => {
  const value = text(v, 512, label);
  if (value && (value.startsWith('/') || value.includes('://') || /^[A-Za-z]:/.test(value) || value.includes('..'))) throw fail(`${label} must be a model registry id, not a path`);
  return value;
};
function safeJson(v, depth = 0) {
  if (depth > 8) throw fail('Options nest too deeply');
  if (v === null || typeof v === 'boolean') return v;
  if (typeof v === 'string') return v.slice(0, 2048);
  if (typeof v === 'number') { if (!Number.isFinite(v)) throw fail('Options contain a nonfinite number'); return v; }
  if (Array.isArray(v)) { if (v.length > 256) throw fail('Options array is too long'); return v.map(x => safeJson(x, depth + 1)); }
  const out = {};
  for (const [k, x] of Object.entries(plain(v))) { if (['__proto__', 'constructor', 'prototype'].includes(k)) throw fail('Invalid options key'); out[k] = safeJson(x, depth + 1); }
  return out;
}
export const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
export const isCustomModelId = id => typeof id === 'string' && id.startsWith('custom:') && SLUG.test(id.slice(7));
export const customModelId = id => 'custom:' + id;
export function slugFrom(name) {
  const slug = String(name || '').toLowerCase().normalize('NFKD').replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 64);
  return SLUG.test(slug) ? slug : slug ? ('n-' + slug).slice(0, 64) : 'custom-node';
}

/** Validate and normalize a definition. Throws 400 errors with plain messages. */
export function normalizeCustomNodeDefinition(raw) {
  const v = plain(raw);
  if (v.schema != null && v.schema !== CUSTOM_NODE_SCHEMA) throw fail('Unsupported custom node schema');
  const name = text(v.name, 80, 'Name', {required: true});
  const id = v.id == null || v.id === '' ? slugFrom(name) : text(v.id, 64, 'Id');
  if (!SLUG.test(id)) throw fail('Id must be 2-64 lowercase letters, digits or dashes');
  const icon = text(v.icon, 8, 'Icon') || '⚙';
  if ([...icon].length > 4) throw fail('Icon must be at most 4 characters');
  const color = text(v.color, 7, 'Colour') || '#7c9cff';
  if (!/^#[0-9a-fA-F]{6}$/.test(color)) throw fail('Colour must be a #rrggbb value');
  const inputs = plain(v.inputs), primary = inputs.primary ?? 'rgb';
  if (!INPUT_KINDS.includes(primary)) throw fail('Primary input must be rgb, depth or thermal');
  const references = Array.isArray(inputs.references) ? inputs.references : [];
  if (references.length > 4) throw fail('At most four reference inputs');
  const referenceRows = references.map((r, i) => {
    const row = plain(r), label = text(row.name, 40, `Reference input ${i + 1} name`, {required: true});
    if (!INPUT_KINDS.includes(row.kind)) throw fail(`Reference input ${label} needs a kind (rgb, depth or thermal)`);
    return {name: label, kind: row.kind};
  });
  if (new Set(referenceRows.map(r => r.name)).size !== referenceRows.length) throw fail('Reference input names must be unique');
  const output = v.output ?? 'overlay';
  if (!OUTPUT_KINDS.includes(output)) throw fail('Output kind must be overlay, labels, confidence, depth or json');
  const classes = Array.isArray(v.classes) ? v.classes.map((c, i) => text(c, 80, `Class ${i + 1}`, {required: true})) : [];
  if (classes.length > 256) throw fail('At most 256 classes');
  if (output === 'labels' && !classes.length) throw fail('Labels output needs at least one class name');
  const impl = plain(v.implementation), kind = impl.kind ?? 'python';
  if (!IMPLEMENTATIONS.includes(kind)) throw fail('Implementation must be python or onnx');
  const x = plain(impl.onnx), norm = (a, d, label) => {
    if (a == null) return [...d];
    if (!Array.isArray(a) || a.length !== 3 || a.some(n => typeof n !== 'number' || !Number.isFinite(n))) throw fail(`${label} needs three finite numbers`);
    return [...a];
  };
  const onnx = {modelId: registryId(x.modelId, 'ONNX model'), task: ['segmentation', 'depth', 'image', 'tensor'].includes(x.task) ? x.task : 'segmentation',
    layout: x.layout === 'NHWC' ? 'NHWC' : 'NCHW', outputLayout: x.outputLayout === 'NHWC' ? 'NHWC' : 'NCHW', scale: num(x.scale, 1 / 255, -1e6, 1e6, 'ONNX scale'),
    mean: norm(x.mean, [0, 0, 0], 'ONNX mean'), std: norm(x.std, [1, 1, 1], 'ONNX standard deviation'), inputName: text(x.inputName, 240, 'ONNX input name'), outputName: text(x.outputName, 240, 'ONNX output name')};
  if (onnx.std.some(n => n <= 0)) throw fail('ONNX standard deviation must be positive');
  if (kind === 'onnx') {
    if (!onnx.modelId) throw fail('Choose the ONNX model from the registry');
    const allowed = {segmentation: ['overlay', 'labels', 'confidence', 'json'], depth: ['depth', 'overlay', 'json'], image: ['overlay', 'json'], tensor: ['json']}[onnx.task];
    if (!allowed.includes(output)) throw fail(`ONNX task ${onnx.task} cannot produce ${output}; choose ${allowed.join(', ')}`);
  }
  const options = safeJson(plain(v.options));
  if (JSON.stringify(options).length > MAX_OPTIONS_BYTES) throw fail('Options exceed 16 KiB');
  const defaults = plain(v.defaults), sandbox = plain(v.sandbox), validation = plain(v.validation), dry = plain(validation.dryRun), source = plain(v.source);
  const createdAt = ISO.test(v.createdAt || '') ? v.createdAt : now();
  return {schema: CUSTOM_NODE_SCHEMA, id, name, description: text(v.description, 2000, 'Description'), icon, color,
    inputs: {primary, references: referenceRows}, output, classes,
    implementation: {kind, onnx, weightsModelId: registryId(impl.weightsModelId, 'Weights model')},
    options, defaults: {imgsz: Math.round(num(defaults.imgsz, 512, 32, 2048, 'Input size')), confidence: num(defaults.confidence, 0.25, 0, 1, 'Confidence')},
    sandbox: {timeoutSec: Math.round(num(sandbox.timeoutSec, 600, 1, 24 * 3600, 'Timeout')), memoryMb: Math.round(num(sandbox.memoryMb, 4096, 256, 1024 * 1024, 'Memory limit')), fileMb: Math.round(num(sandbox.fileMb, 512, 16, 64 * 1024, 'File limit'))},
    source: {kind: ['template', 'user', 'claude-draft', 'onnx'].includes(source.kind) ? source.kind : kind === 'onnx' ? 'onnx' : 'user', model: text(source.model, 80, 'Draft model')},
    createdAt, updatedAt: ISO.test(v.updatedAt || '') ? v.updatedAt : createdAt,
    scriptSha256: HEX.test(v.scriptSha256 || '') ? v.scriptSha256 : null,
    validation: {dryRun: HEX.test(dry.scriptSha256 || '') || dry.ok != null ? {at: ISO.test(dry.at || '') ? dry.at : now(), ok: dry.ok === true, seconds: num(dry.seconds, 0, 0, 1e6, 'Dry run seconds'),
      scriptSha256: HEX.test(dry.scriptSha256 || '') ? dry.scriptSha256 : null, frame: {width: Math.round(num(dry.frame?.width, 0, 0, 16384, 'Width')), height: Math.round(num(dry.frame?.height, 0, 0, 16384, 'Height'))},
      sample: text(dry.sample, 200, 'Sample')} : null}};
}
export const definitionLabel = definition => definition.implementation.kind === 'onnx' ? ONNX_LABEL : CUSTOM_LABEL;

// ---------------------------------------------------------------- contract and template

export const ADAPTER_CONTRACT = `# Custom node adapter contract (arachnid.custom-node/v1)

Your script is plain Python that runs in Studio's model-node interpreter
(numpy and Pillow are available; torch and onnxruntime are usually present but
check your imports). It must define exactly these two functions:

    def load(weights_path: str | None, options: dict) -> object
        Called once per run. weights_path is the registry file chosen for this
        node type (or None). options contains your node options plus
        "output", "imgsz", "confidence", "device" and "classes".
        Return whatever state infer() needs.

    def infer(model, image_rgb) -> dict
        Called once per frame with an H x W x 3 uint8 numpy array (RGB, native
        size, no EXIF rotation). Return a dict for the node's output kind:

        overlay     {"image": H x W x 3 uint8, or float 0..1, or H x W gray}
        labels      {"labels": H x W int class ids (255 = no prediction),
                     "confidence": H x W float 0..1 (optional)}
        confidence  {"confidence": H x W float 0..1}
        depth       {"depth": H x W float, positive relative depth}
        json        {"json": JSON-serialisable object, "image": optional preview}

Arrays may be any size; they are resized to the native frame (nearest for
labels, bilinear otherwise). Missing required keys, non-finite values and
out-of-range values are refused; nothing is invented on your behalf.

Rules: no network access (sockets are disabled), no pip install, no writes
outside the run directory, print() goes to stderr. Keep per-frame work bounded;
runs are killed at the node's timeout. Your code runs as this local user.
`;

export function adapterTemplate(definition) {
  const d = normalizeCustomNodeDefinition(definition);
  const bodies = {
    overlay: `    # Return an RGB image the same size as the input (any size is resized).
    out = 255 - image_rgb  # TODO: replace with your model's rendering
    return {"image": out}`,
    labels: `    # Return class ids 0..${Math.max(0, d.classes.length - 1)} (255 = no prediction) per pixel.
    gray = image_rgb.mean(axis=-1)
    labels = (gray > 127).astype(np.uint8)  # TODO: replace with your model
    confidence = np.abs(gray - 127) / 128.0  # optional, 0..1
    return {"labels": labels, "confidence": confidence}`,
    confidence: `    # Return a 0..1 score per pixel.
    score = image_rgb[..., 1].astype(np.float32) / 255.0  # TODO: replace with your model
    return {"confidence": score}`,
    depth: `    # Return positive relative depth per pixel (any size is resized to native).
    h, w = image_rgb.shape[:2]
    depth = np.linspace(1.0, 2.0, h * w, dtype=np.float32).reshape(h, w)  # TODO: replace
    return {"depth": depth}`,
    json: `    # Return a bounded JSON-serialisable object (and optionally an "image" preview).
    result = {"mean_rgb": [float(v) for v in image_rgb.reshape(-1, 3).mean(axis=0))]}  # TODO
    return {"json": result}`,
  };
  return `"""${d.name} · custom node adapter (${d.output}).

${d.description || 'Describe what this node computes.'}
Contract: load(weights_path, options) -> model; infer(model, image_rgb) -> dict.
"""
import numpy as np

CLASSES = ${JSON.stringify(d.classes)}


def load(weights_path, options):
    """Load weights once. weights_path may be None. options["output"] == "${d.output}"."""
    # TODO: e.g. import torch; model = torch.load(weights_path, map_location="cpu")
    return {"weights": weights_path, "options": dict(options)}


def infer(model, image_rgb):
    """image_rgb: H x W x 3 uint8 RGB at native size."""
${bodies[d.output]}
`;
}

// ---------------------------------------------------------------- store

export function createCustomNodeStore({dir}) {
  if (!path.isAbsolute(dir)) throw fail('Custom node store needs an absolute directory', 500);
  fs.mkdirSync(dir, {recursive: true, mode: 0o700});
  const fileFor = (id, ext) => { if (!SLUG.test(id)) throw fail('Unknown custom node type', 404); return path.join(dir, id + ext); };
  const writeAtomic = (file, data) => { fs.writeFileSync(file + '.tmp', data, {mode: 0o600}); fs.renameSync(file + '.tmp', file); };
  function read(id) {
    const file = fileFor(id, '.json');
    if (!fs.existsSync(file)) throw fail('Unknown custom node type', 404);
    const definition = normalizeCustomNodeDefinition(JSON.parse(fs.readFileSync(file, 'utf8')));
    if (definition.id !== id) throw fail('Custom node file name disagrees with its id', 409);
    return definition;
  }
  function scriptFor(definition) {
    if (definition.implementation.kind !== 'python') return '';
    const file = fileFor(definition.id, '.py');
    return fs.existsSync(file) ? fs.readFileSync(file, 'utf8') : '';
  }
  function list() {
    const rows = [];
    for (const name of fs.readdirSync(dir)) {
      if (!name.endsWith('.json') || name.endsWith('.tmp')) continue;
      try { rows.push(read(name.slice(0, -5))); } catch (error) { rows.push({id: name.slice(0, -5), name: name, invalid: error.message}); }
    }
    return rows.sort((a, b) => String(a.name).localeCompare(String(b.name)));
  }
  function get(id) { const definition = read(id); return {definition, script: scriptFor(definition)}; }
  /** Save a type. A Python type must carry a dry-run report for exactly this script. */
  function save({definition: raw, script = '', dryRun = null} = {}) {
    const previous = raw?.id && SLUG.test(raw.id) && fs.existsSync(fileFor(raw.id, '.json')) ? read(raw.id) : null;
    const definition = normalizeCustomNodeDefinition({...raw, createdAt: previous?.createdAt, updatedAt: now()});
    if (definition.implementation.kind === 'python') {
      if (typeof script !== 'string' || !script.trim()) throw fail('A Python adapter script is required');
      if (Buffer.byteLength(script) > MAX_SCRIPT_BYTES) throw fail('Adapter script exceeds 1 MiB');
      if (!/\bdef\s+load\s*\(/.test(script) || !/\bdef\s+infer\s*\(/.test(script)) throw fail('Adapter script must define load() and infer()');
      const hash = sha256(Buffer.from(script));
      const report = dryRun ? normalizeCustomNodeDefinition({...definition, validation: {dryRun}}).validation.dryRun : definition.validation.dryRun;
      if (!report?.ok || report.scriptSha256 !== hash) throw fail('Run a successful dry run of this exact script before saving the node type', 422);
      definition.scriptSha256 = hash; definition.validation = {dryRun: report};
      writeAtomic(fileFor(definition.id, '.py'), script);
    } else {
      definition.scriptSha256 = null;
      const report = dryRun ? normalizeCustomNodeDefinition({...definition, validation: {dryRun}}).validation.dryRun : definition.validation.dryRun;
      definition.validation = {dryRun: report?.ok ? report : null};
      fs.rmSync(fileFor(definition.id, '.py'), {force: true});
    }
    writeAtomic(fileFor(definition.id, '.json'), JSON.stringify(definition, null, 2));
    return definition;
  }
  function remove(id) { fileFor(id, '.json'); if (!fs.existsSync(fileFor(id, '.json'))) throw fail('Unknown custom node type', 404); fs.rmSync(fileFor(id, '.json'), {force: true}); fs.rmSync(fileFor(id, '.py'), {force: true}); return {removed: id}; }
  /** Registry-shaped resolution so the model-node service can hash the script as the "weights". */
  function resolveFile(modelId) {
    if (!isCustomModelId(modelId)) return null;
    const definition = read(modelId.slice(7));
    if (definition.implementation.kind !== 'python') throw fail('This custom node type uses the ONNX contract; run it with adapter onnx', 409);
    const file = fileFor(definition.id, '.py'), stat = fs.statSync(file);
    if (!stat.isFile() || !stat.size) throw fail('Custom node script is missing', 422);
    if (sha256(fs.readFileSync(file)) !== definition.validation?.dryRun?.scriptSha256) throw fail('Custom node script changed since its dry run; edit and re-validate the type', 409);
    return {id: modelId, name: `${definition.name} · ${CUSTOM_LABEL}`, path: file, bytes: stat.size, mtime: stat.mtimeMs, kind: 'custom-adapter',
      probe: {ok: true, framework: 'custom-adapter', task: definition.output, label: CUSTOM_LABEL}};
  }
  return {dir, list, get, save, remove, resolveFile, scriptPath: id => fileFor(id, '.py')};
}

// ---------------------------------------------------------------- runner wrapper

export function pythonFor(env) {
  return env.SPLAT_STUDIO_CUSTOM_NODE_PYTHON || env.SPLAT_STUDIO_SEGMENT_PYTHON || path.join(os.homedir(), '.venvs/crackseg/bin/python');
}
/** Wraps the registry and the command runner for createModelNodeService: `custom:` model ids
 * resolve to the type's script, and their runtime request is rewritten for custom_node_runtime.py. */
export function createCustomNodeRunner({store, models, env = process.env, run = runDepthCommand, tool = CUSTOM_TOOL}) {
  const registry = {resolveFile: id => isCustomModelId(id) ? store.resolveFile(id) : models.resolveFile(id)};
  function customRequest(request) {
    const {definition} = store.get(request.modelId.slice(7));
    if (definition.implementation.kind !== 'python') throw fail('Custom node type is not a Python adapter', 409);
    const weights = definition.implementation.weightsModelId ? models.resolveFile(definition.implementation.weightsModelId) : null;
    if (definition.implementation.weightsModelId && (!weights?.path || !fs.existsSync(weights.path))) throw fail('Weights chosen for this custom node are missing from the registry', 422);
    const {onnx, ...rest} = request;
    return {definition, request: {...rest, adapter: 'custom', script: request.weights, weights: weights?.path || null,
      custom: {id: definition.id, name: definition.name, classes: definition.classes, options: definition.options,
        sandbox: {memoryMb: definition.sandbox.memoryMb, fileMb: definition.sandbox.fileMb, network: false}}}};
  }
  async function command(bin, args, options = {}) {
    const at = args.indexOf('--request');
    if (at < 0) return run(bin, args, options);
    const file = args[at + 1], request = JSON.parse(fs.readFileSync(file, 'utf8'));
    if (!isCustomModelId(request.modelId)) return run(bin, args, options);
    const {definition, request: rewritten} = customRequest(request);
    fs.writeFileSync(file + '.tmp', JSON.stringify(rewritten, null, 2), {mode: 0o600}); fs.renameSync(file + '.tmp', file);
    const timeoutMs = Math.min(options.timeoutMs ?? Infinity, definition.sandbox.timeoutSec * 1000);
    return run(env.SPLAT_STUDIO_CUSTOM_NODE_PYTHON || bin, [tool, '--request', file], {...options, timeoutMs});
  }
  return {models: registry, run: command, customRequest};
}

// ---------------------------------------------------------------- dry run

export function syntheticFrame(width = 96, height = 64) {
  const data = Buffer.alloc(width * height * 3);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const i = (y * width + x) * 3;
    data[i] = Math.round(255 * x / (width - 1)); data[i + 1] = Math.round(255 * y / (height - 1)); data[i + 2] = ((x >> 3) + (y >> 3)) & 1 ? 200 : 40;
  }
  return encodePng({width, height, data});
}
async function extractFrame({capture, topic, frameIndex = 0, file, run, env, signal}) {
  const recording = await openModelRecording(captureRevision(capture, capture.id));
  try {
    if (!recording.topics.includes(topic)) throw fail('Selected topic is absent from this recording');
    let picked = null;
    for await (const message of recording.messages(topic, {signal, decode: m => m.sourceOrdinal === frameIndex})) {
      if (message.sourceOrdinal !== frameIndex) continue;
      picked = message; break;
    }
    if (!picked) throw fail('Sample frame index is outside the selected topic');
    const {decoded} = picked, bytes = typeof decoded?.data === 'string' ? Buffer.from(decoded.data, 'base64') : Buffer.from(decoded?.data || []);
    let image = decoded;
    if (/^(jpeg|jpg|png)$/i.test(decoded?.encoding || '')) image = {...decoded, ...readImageDimensions(bytes)};
    const packed = packedImage(image);
    await run(env.FFMPEG_BIN || '/opt/homebrew/bin/ffmpeg', ['-v', 'error', ...packed.args, '-frames:v', '1', '-threads', '2', file], {cwd: ROOT, env, input: packed.data, timeoutMs: 60000, signal});
    return {sample: `${capture.name || capture.id} · ${topic} · frame ${frameIndex + 1}`};
  } finally { await recording.close(); }
}
function prune(root, keep = 12) {
  if (!fs.existsSync(root)) return;
  const dirs = fs.readdirSync(root).filter(n => /^[a-f0-9-]{36}$/.test(n)).map(n => ({n, t: fs.statSync(path.join(root, n)).mtimeMs})).sort((a, b) => b.t - a.t);
  for (const {n} of dirs.slice(keep)) fs.rmSync(path.join(root, n), {recursive: true, force: true});
}
/** One-frame validation run, bounded and offline. Never registers anything; returns a report. */
export async function dryRunCustomNode({root, definition: raw, script = '', sample = {}, models, getCapture, env = process.env, run = runDepthCommand, tool = CUSTOM_TOOL, modelTool = MODEL_TOOL, signal}) {
  const definition = normalizeCustomNodeDefinition(raw), started = Date.now(), at = now();
  const timeoutMs = Math.min(600000, Math.max(1000, Number(env.SPLAT_STUDIO_CUSTOM_NODE_DRY_RUN_TIMEOUT_MS ?? 120000)));
  const runs = path.join(root, 'dry-runs'); fs.mkdirSync(runs, {recursive: true, mode: 0o700}); prune(runs);
  const id = randomUUID(), dir = path.join(runs, id), inputs = path.join(dir, 'inputs'), out = path.join(dir, 'prediction');
  fs.mkdirSync(inputs, {recursive: true, mode: 0o700});
  const events = [];
  const report = {id, at, ok: false, definitionId: definition.id, implementation: definition.implementation.kind, timeoutMs, events};
  try {
    const frame = path.join(inputs, '000001.png');
    let sampleLabel = 'synthetic 96×64 gradient frame';
    if (sample?.captureId && sample?.topic) {
      const capture = getCapture?.(sample.captureId);
      if (!capture) throw fail('Sample recording is unavailable');
      ({sample: sampleLabel} = await extractFrame({capture, topic: sample.topic, frameIndex: Number.isSafeInteger(sample.frameIndex) && sample.frameIndex >= 0 ? sample.frameIndex : 0, file: frame, run, env, signal}));
    } else fs.writeFileSync(frame, syntheticFrame(), {mode: 0o600});
    const shape = readValidatedPng(fs.readFileSync(frame));
    report.sample = sampleLabel;
    let request, bin = pythonFor(env), args;
    if (definition.implementation.kind === 'python') {
      if (typeof script !== 'string' || !script.trim()) throw fail('Write or draft the adapter script first');
      if (Buffer.byteLength(script) > MAX_SCRIPT_BYTES) throw fail('Adapter script exceeds 1 MiB');
      const scriptFile = path.join(dir, 'adapter.py'); fs.writeFileSync(scriptFile, script, {mode: 0o600});
      report.scriptSha256 = sha256(Buffer.from(script));
      const weights = definition.implementation.weightsModelId ? models?.resolveFile(definition.implementation.weightsModelId) : null;
      if (definition.implementation.weightsModelId && !weights?.path) throw fail('Weights chosen for this node are missing from the registry', 422);
      request = {adapter: 'custom', modelId: customModelId(definition.id), script: scriptFile, weights: weights?.path || null, output: definition.output,
        imgsz: definition.defaults.imgsz, confidence: definition.defaults.confidence, device: 'cpu', frames: [{key: '000001', input: frame}], outDir: out,
        custom: {id: definition.id, name: definition.name, classes: definition.classes, options: definition.options, sandbox: {memoryMb: definition.sandbox.memoryMb, fileMb: definition.sandbox.fileMb, network: false}}};
      args = [tool, '--request', path.join(dir, 'request.json')];
    } else {
      const weights = models?.resolveFile(definition.implementation.onnx.modelId);
      if (!weights?.path) throw fail('ONNX model is missing from the registry', 422);
      const {modelId, ...onnx} = definition.implementation.onnx;
      request = {adapter: 'onnx', modelId, weights: weights.path, output: definition.output, imgsz: definition.defaults.imgsz, confidence: definition.defaults.confidence,
        device: 'cpu', frames: [{key: '000001', input: frame}], outDir: out, onnx};
      args = [modelTool, '--request', path.join(dir, 'request.json')];
    }
    fs.writeFileSync(path.join(dir, 'request.json'), JSON.stringify(request, null, 2), {mode: 0o600});
    let tail = '';
    try {
      ({tail} = await run(bin, args, {cwd: ROOT, env: {...env, PYTHONDONTWRITEBYTECODE: '1'}, timeoutMs, signal, onProgress: p => { if (events.length < 64) events.push({...p}); }}));
    } catch (error) {
      const last = events.at(-1);
      throw fail((last?.stage === 'error' && last.message) ? last.message : String(error.message || error).replace(/^Depth (tool|study)/, 'Custom node runtime').slice(0, 4000), 422);
    }
    report.tail = tail.slice(-4000);
    const resultFile = path.join(out, 'result.json');
    if (!fs.existsSync(resultFile)) throw fail('Runtime finished without publishing result.json', 422);
    const result = JSON.parse(fs.readFileSync(resultFile, 'utf8'));
    if (result.schema !== 'arachnid.model-node/v1' || !Array.isArray(result.frames) || result.frames.length !== 1) throw fail('Runtime result does not implement arachnid.model-node/v1 for one frame', 422);
    const row = result.frames[0];
    if (row.key !== '000001' || row.width !== shape.width || row.height !== shape.height) throw fail('Runtime frame dimensions differ from the sample frame', 422);
    const inside = rel => { const file = path.resolve(out, rel); if (!file.startsWith(out + path.sep) || !fs.statSync(file).isFile()) throw fail('Runtime artifact escapes the dry run', 422); return file; };
    const data = fs.readFileSync(inside(row.data)), preview = fs.readFileSync(inside(row.preview));
    if (digestBytes(data) !== row.sha256) throw fail('Runtime data hash mismatch', 422);
    const previewShape = readValidatedPng(preview); PNG.sync.read(preview, {checkCRC: true});
    if (previewShape.width !== shape.width || previewShape.height !== shape.height) throw fail('Preview dimensions differ from the sample frame', 422);
    if (definition.implementation.kind === 'python' && result.model?.checkpointSha256 !== report.scriptSha256) throw fail('Runtime did not report the script hash as its checkpoint', 422);
    Object.assign(report, {ok: true, seconds: (Date.now() - started) / 1000, runtimeSeconds: result.seconds,
      model: {framework: result.model.framework, task: result.model.task, architecture: result.model.architecture, label: result.model.label || ONNX_LABEL, classes: result.model.classes, device: result.model.device, guards: result.model.guards || null, checkpointSha256: result.model.checkpointSha256},
      output: result.output, frame: {width: shape.width, height: shape.height, data: row.data, dataBytes: data.length, preview: row.preview,
        previewDataUrl: preview.length <= MAX_PREVIEW_BYTES ? 'data:image/png;base64,' + preview.toString('base64') : null,
        json: definition.output === 'json' && data.length <= 256 * 1024 ? JSON.parse(data.toString('utf8')) : undefined},
      dryRun: {at, ok: true, seconds: (Date.now() - started) / 1000, scriptSha256: report.scriptSha256 || null, frame: {width: shape.width, height: shape.height}, sample: sampleLabel}});
    return report;
  } catch (error) {
    Object.assign(report, {ok: false, error: error.message, status: error.status || 422, seconds: (Date.now() - started) / 1000});
    return report;
  } finally {
    try { fs.writeFileSync(path.join(dir, 'dry-run.json'), JSON.stringify(report, null, 2), {mode: 0o600}); } catch {}
  }
}

// ---------------------------------------------------------------- Claude draft (server-side key only)

export function claudeDraftStatus(env = process.env) {
  const available = typeof env.ANTHROPIC_API_KEY === 'string' && env.ANTHROPIC_API_KEY.trim().length > 0;
  return {available, model: env.SPLAT_STUDIO_CLAUDE_MODEL || CLAUDE_MODEL, endpoint: 'https://api.anthropic.com/v1/messages',
    howTo: ['Add ANTHROPIC_API_KEY=sk-ant-… to the Studio secrets file (~/Library/Mobile Documents/com~apple~CloudDocs/ARACHNID/secrets/arachnid-secrets.env) or export it in the shell that starts the server.',
      'Restart the Studio server. The key stays on the server; the browser only ever receives the drafted script.',
      'Optional: SPLAT_STUDIO_CLAUDE_MODEL overrides the model id (default ' + (env.SPLAT_STUDIO_CLAUDE_MODEL || CLAUDE_MODEL) + ').',
      'Without a key the wizard still works: start from the generated template and edit it by hand.']};
}
export function draftPrompt({definition, script = '', notes = ''}) {
  const d = normalizeCustomNodeDefinition(definition);
  const system = `You write Python adapter scripts for ARACHNID Studio custom nodes.\n\n${ADAPTER_CONTRACT}\nRespond with exactly one \`\`\`python code block containing the complete script and nothing else outside it except a one-paragraph note. Never call the network, never install packages, never read files outside weights_path. If the request cannot be met honestly with the contract, say so in the note and return the closest safe script.`;
  const user = [`Node name: ${d.name}`, `Output kind: ${d.output}`, `Primary input: ${d.inputs.primary}${d.inputs.references.length ? ` · references: ${d.inputs.references.map(r => `${r.name} (${r.kind})`).join(', ')}` : ''}`,
    d.classes.length ? `Classes: ${JSON.stringify(d.classes)}` : '', `Weights: ${d.implementation.weightsModelId ? 'a registry file is passed as weights_path' : 'none (weights_path is None)'}`,
    `Options passed to load(): ${JSON.stringify(d.options)}`, `Description of what the node should do:\n${d.description || '(none given)'}`,
    notes ? `Additional notes:\n${notes.slice(0, 4000)}` : '', script.trim() ? `Current script to improve:\n\`\`\`python\n${script.slice(0, 40000)}\n\`\`\`` : ''].filter(Boolean).join('\n\n');
  return {system, user};
}
export function extractPythonBlock(textValue) {
  const blocks = [...String(textValue || '').matchAll(/```(?:python|py)?\s*\n([\s\S]*?)```/g)].map(m => m[1]);
  return blocks.sort((a, b) => b.length - a.length)[0] || '';
}
export async function draftAdapterWithClaude({definition, script = '', notes = '', env = process.env, fetchImpl = globalThis.fetch, model, timeoutMs = 180000}) {
  const status = claudeDraftStatus(env);
  if (!status.available) throw fail('ANTHROPIC_API_KEY is not configured on the Studio server; see the wizard for how to enable drafting', 409);
  const {system, user} = draftPrompt({definition, script, notes});
  const chosen = model || status.model;
  const response = await fetchImpl(status.endpoint, {method: 'POST', signal: AbortSignal.timeout(timeoutMs),
    headers: {'content-type': 'application/json', 'x-api-key': env.ANTHROPIC_API_KEY, 'anthropic-version': '2023-06-01', 'anthropic-beta': 'server-side-fallback-2026-07-01'},
    body: JSON.stringify({model: chosen, max_tokens: 16000, thinking: {type: 'adaptive'}, fallbacks: 'default', system, messages: [{role: 'user', content: user}]})});
  const bodyText = await response.text();
  let payload = null; try { payload = JSON.parse(bodyText); } catch {}
  if (!response.ok) throw fail(`Claude API error ${response.status}: ${payload?.error?.message || bodyText.slice(0, 300)}`, response.status >= 500 ? 502 : 422);
  if (payload?.stop_reason === 'refusal') throw fail(`Claude declined to draft this adapter${payload.stop_details?.category ? ` (${payload.stop_details.category})` : ''}`, 422);
  const textOut = (payload?.content || []).filter(b => b.type === 'text').map(b => b.text).join('\n');
  const draft = extractPythonBlock(textOut);
  if (!draft.trim() || !/\bdef\s+load\s*\(/.test(draft) || !/\bdef\s+infer\s*\(/.test(draft)) throw fail('Claude returned no complete adapter script (load and infer); try again with a clearer description', 422);
  return {script: draft, note: textOut.replace(/```[\s\S]*?```/g, '').trim().slice(0, 2000), model: payload.model || chosen, requestedModel: chosen,
    stopReason: payload.stop_reason, usage: payload.usage || null, fallbackApplied: !!payload.fallback, label: 'Draft by Claude · unvalidated until the dry run passes and you accept it'};
}
