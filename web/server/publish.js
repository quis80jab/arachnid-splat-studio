// Validate an ONNX model and publish it to the uploaded-model registry (private Blob store).
// Shared by the direct ONNX upload (bytes copied from staging/) and the .pth conversion (bytes read from the sandbox).
import {inspectOnnx, recogniseSegmentation} from './onnx-inspect.js';
import {FAMILY_LABEL, HttpError, idFor, publicEntry} from './registry.js';

/** Decide classes / input / thresholds for a recognised graph. Pure; throws HttpError(422) with every problem. */
export function describeModel(model, meta = {}, conversion = null) {
  const r = recogniseSegmentation(model, meta.family || 'auto');
  const problems = [...r.problems];
  let classes = null;
  if (r.classCount) {
    const candidates = [meta.classes, conversion?.classes, r.metadataClasses];
    for (const c of candidates) if (Array.isArray(c) && c.length === r.classCount) { classes = c.map(String); break; }
    if (meta.classes && meta.classes.length !== r.classCount) problems.push(`You listed ${meta.classes.length} class name(s); the graph has ${r.classCount} class output(s)`);
    classes ??= Array.from({length: r.classCount}, (_, i) => `class ${i}`);
  }
  if (meta.imgsz && r.input && (r.input[0] !== meta.imgsz || r.input[1] !== meta.imgsz) && !conversion)
    problems.push(`The graph input is ${r.input[1]}×${r.input[0]}; an ONNX file cannot be resized here (re-export at ${meta.imgsz})`);
  if (problems.length) throw new HttpError(422, `This ONNX model cannot run in the browser runners: ${problems.join('; ')}`, {problems, onnx: summary(model)});
  const out = Object.fromEntries(model.outputs.map(o => [o.name, o]));
  return {family: r.family, input: r.input, classes, conf: meta.conf ?? conversion?.conf ?? 0.25,
    numSelect: r.family === 'rfdetr-seg' ? Math.min(conversion?.numSelect || 300, out.dets.shape[1]) : undefined,
    classNamesSource: meta.classes ? 'typed at upload' : conversion?.classes ? (conversion.classNamesSource || 'checkpoint') : r.metadataClasses ? 'onnx metadata (names)' : 'generated (no class names in the model; type them at upload)'};
}

export const summary = m => ({irVersion: m.irVersion, opsets: m.opsets, producer: [m.producer, m.producerVersion].filter(Boolean).join(' '), nodes: m.nodes, initializers: m.initializers,
  inputs: m.inputs.map(i => ({name: i.name, type: i.type, shape: i.shape})), outputs: m.outputs.map(o => ({name: o.name, type: o.type, shape: o.shape}))});

const fmtDate = iso => new Date(iso).toLocaleDateString('en-US', {month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC'});

/**
 * @param bytes      ONNX bytes (already sha256-hashed by the caller as `sha256`)
 * @param source     {via: 'onnx'|'pth', name, bytes, sha256}  the file the user uploaded
 * @param store      {fromStaging?: pathname}  copy instead of re-uploading when the bytes are already in Blob
 */
export async function publishOnnx({bytes, sha256, meta = {}, source, conversion = null, parity = null, registry, blob, fromStaging = null, now = () => new Date().toISOString()}) {
  let model;
  try { model = inspectOnnx(bytes); } catch (error) { throw new HttpError(422, `Not a readable ONNX model: ${error.message}`); }
  const d = describeModel(model, meta, conversion);
  const displayName = meta.name || source.name;
  const {id, file} = idFor(displayName, sha256);
  // Same ONNX bytes under any name are one model.
  const existing = await registry.get(id) || (await registry.list()).find(e => e.sha256 === sha256);
  if (existing) return {model: publicEntry(existing), duplicate: true};
  const at = now();
  const label = meta.label || `${FAMILY_LABEL[d.family]} · ${displayName.replace(/\.(onnx|pt|pth)$/i, '')} · ${d.input[0] === d.input[1] ? d.input[0] : `${d.input[1]}×${d.input[0]}`} · uploaded ${fmtDate(at)}`;
  const pathname = `models/${file}`;
  // Short CDN max-age: ids are content hashes (bytes never change), but a delete should stop serving within ~1 min.
  if (fromStaging) await blob.copy(fromStaging, pathname, {access: 'private', addRandomSuffix: false, allowOverwrite: true, contentType: 'application/octet-stream', cacheControlMaxAge: 60});
  else await blob.put(pathname, bytes, {access: 'private', addRandomSuffix: false, allowOverwrite: true, contentType: 'application/octet-stream', cacheControlMaxAge: 60, multipart: bytes.length > 50 * 1024 * 1024});
  const entry = {id, kind: d.family, label, file, bytes: bytes.length, sha256, input: d.input, classes: d.classes, conf: d.conf, ...(d.numSelect ? {numSelect: d.numSelect} : {}),
    source: source.via === 'pth' ? `Uploaded ${source.name} (sha256 ${source.sha256.slice(0, 8)}…), converted to ONNX in a Vercel Sandbox by webgpu_convert_check.py${conversion?.rfdetrVersion ? ` (rfdetr ${conversion.rfdetrVersion})` : ''}` : `Uploaded ONNX ${source.name}`,
    uploaded: {by: meta.uploadedBy || 'admin', at, via: source.via, originalName: source.name, originalBytes: source.bytes, originalSha256: source.sha256,
      family: d.family, classNamesSource: d.classNamesSource, onnx: summary(model), ...(conversion ? {conversion} : {}), ...(parity ? {parity} : {})}};
  await registry.put(entry);
  return {model: publicEntry(entry), duplicate: false};
}
