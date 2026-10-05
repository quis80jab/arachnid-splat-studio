// Minimal ONNX ModelProto reader (protobuf wire format, no dependencies): opset imports, graph inputs and
// outputs with static shapes, metadata_props, node and initializer counts. Initializer payloads are skipped by
// length, so a 140 MB model parses in milliseconds. Used to validate uploaded models server-side before they are
// published, and to recognise which browser runner (seg-post.js) can decode their outputs.

const WIRE_VARINT = 0, WIRE_64 = 1, WIRE_LEN = 2, WIRE_32 = 5;
const ELEM = {1: 'float32', 2: 'uint8', 3: 'int8', 6: 'int32', 7: 'int64', 9: 'bool', 10: 'float16', 11: 'float64'};

class Reader {
  constructor(bytes, start = 0, end = bytes.length) { this.b = bytes; this.p = start; this.end = end; }
  varint() {
    let result = 0n, shift = 0n;
    for (;;) {
      if (this.p >= this.end) throw new Error('ONNX: truncated varint');
      const byte = this.b[this.p++];
      result |= BigInt(byte & 0x7f) << shift;
      if (!(byte & 0x80)) return result;
      shift += 7n;
      if (shift > 70n) throw new Error('ONNX: bad varint');
    }
  }
  *fields() {
    while (this.p < this.end) {
      const key = Number(this.varint()), field = key >>> 3, wire = key & 7;
      if (wire === WIRE_VARINT) yield {field, wire, value: this.varint()};
      else if (wire === WIRE_LEN) {
        const len = Number(this.varint()), start = this.p;
        if (start + len > this.end) throw new Error('ONNX: truncated field');
        this.p += len;
        yield {field, wire, start, end: start + len};
      } else if (wire === WIRE_64) { this.p += 8; yield {field, wire}; }
      else if (wire === WIRE_32) { this.p += 4; yield {field, wire}; }
      else throw new Error(`ONNX: unsupported wire type ${wire}`);
    }
  }
}
const text = (b, f) => new TextDecoder().decode(b.subarray(f.start, f.end));
const sub = (b, f) => new Reader(b, f.start, f.end);
const signed = v => Number(BigInt.asIntN(64, v));

function dimension(b, f) {
  for (const d of sub(b, f).fields()) {
    if (d.field === 1 && d.wire === WIRE_VARINT) return signed(d.value);
    if (d.field === 2 && d.wire === WIRE_LEN) return text(b, d);
  }
  return null;
}
function valueInfo(b, f) {
  const out = {name: '', type: null, shape: null};
  for (const v of sub(b, f).fields()) {
    if (v.field === 1 && v.wire === WIRE_LEN) out.name = text(b, v);
    if (v.field === 2 && v.wire === WIRE_LEN) {
      for (const t of sub(b, v).fields()) {
        if (t.field !== 1 || t.wire !== WIRE_LEN) continue; // tensor_type
        for (const tt of sub(b, t).fields()) {
          if (tt.field === 1 && tt.wire === WIRE_VARINT) out.type = ELEM[Number(tt.value)] || `elem${tt.value}`;
          if (tt.field === 2 && tt.wire === WIRE_LEN) { out.shape = []; for (const d of sub(b, tt).fields()) if (d.field === 1 && d.wire === WIRE_LEN) out.shape.push(dimension(b, d)); }
        }
      }
    }
  }
  return out;
}

/** Parse the header of an ONNX file. Throws on anything that is not a ModelProto with a graph. */
export function inspectOnnx(bytes) {
  if (!(bytes instanceof Uint8Array)) bytes = new Uint8Array(bytes);
  const model = {irVersion: null, opsets: {}, producer: '', producerVersion: '', metadata: {}, inputs: [], outputs: [], nodes: 0, initializers: 0, externalData: false, initializerNames: new Set()};
  let graph = null;
  for (const f of new Reader(bytes).fields()) {
    if (f.field === 1 && f.wire === WIRE_VARINT) model.irVersion = Number(f.value);
    else if (f.field === 2 && f.wire === WIRE_LEN) model.producer = text(bytes, f);
    else if (f.field === 3 && f.wire === WIRE_LEN) model.producerVersion = text(bytes, f);
    else if (f.field === 7 && f.wire === WIRE_LEN) graph = f;
    else if (f.field === 8 && f.wire === WIRE_LEN) {
      let domain = '', version = 0;
      for (const o of sub(bytes, f).fields()) { if (o.field === 1 && o.wire === WIRE_LEN) domain = text(bytes, o); if (o.field === 2 && o.wire === WIRE_VARINT) version = Number(o.value); }
      model.opsets[domain || 'ai.onnx'] = version;
    } else if (f.field === 14 && f.wire === WIRE_LEN) {
      let key = '', value = '';
      for (const o of sub(bytes, f).fields()) { if (o.field === 1 && o.wire === WIRE_LEN) key = text(bytes, o); if (o.field === 2 && o.wire === WIRE_LEN) value = text(bytes, o); }
      if (key) model.metadata[key] = value;
    }
  }
  if (model.irVersion == null || !graph) throw new Error('Not an ONNX model (no ir_version / graph)');
  for (const g of sub(bytes, graph).fields()) {
    if (g.field === 1 && g.wire === WIRE_LEN) model.nodes++;
    else if (g.field === 5 && g.wire === WIRE_LEN) {
      model.initializers++;
      for (const t of sub(bytes, g).fields()) {
        if (t.field === 8 && t.wire === WIRE_LEN) model.initializerNames.add(text(bytes, t));
        if (t.field === 14 && t.wire === WIRE_VARINT && Number(t.value) === 1) model.externalData = true; // data_location EXTERNAL
      }
    } else if (g.field === 11 && g.wire === WIRE_LEN) model.inputs.push(valueInfo(bytes, g));
    else if (g.field === 12 && g.wire === WIRE_LEN) model.outputs.push(valueInfo(bytes, g));
  }
  // Older exporters list initializers as graph inputs too; only real feeds count.
  model.inputs = model.inputs.filter(i => !model.initializerNames.has(i.name));
  delete model.initializerNames;
  return model;
}

const isInt = v => Number.isInteger(v) && v > 0;
const fixed = (shape, rank) => Array.isArray(shape) && shape.length === rank;

/** Ultralytics stores names as a Python dict literal: "{0: 'bolt', 1: 'rivet'}". */
export function ultralyticsNames(value) {
  if (!value) return null;
  const names = [];
  for (const m of String(value).matchAll(/(\d+)\s*:\s*(['"])((?:\\.|(?!\2).)*)\2/g)) names[Number(m[1])] = m[3].replace(/\\(.)/g, '$1');
  return names.length && names.every(n => typeof n === 'string') ? names : null;
}

/** Which browser runner can decode this graph, with its input size and class-count evidence.
 *  Returns {family, input: [H, W], classCount, metadataClasses, problems: [...]} (problems empty when usable). */
export function recogniseSegmentation(model, wanted = 'auto') {
  const problems = [], opset = model.opsets['ai.onnx'];
  if (!Number.isInteger(opset)) problems.push('The model declares no ai.onnx opset');
  else if (opset < 11 || opset > 22) problems.push(`ai.onnx opset ${opset} is outside what onnxruntime-web 1.30 runs reliably here (11 to 22)`);
  const custom = Object.keys(model.opsets).filter(d => !['ai.onnx', 'ai.onnx.ml', 'com.microsoft'].includes(d));
  if (custom.length) problems.push(`Custom operator domains are not available in the browser: ${custom.join(', ')}`);
  if (model.externalData) problems.push('The model keeps weights in external data files; export a single self-contained .onnx');
  if (model.inputs.length !== 1) problems.push(`Expected exactly one image input, found ${model.inputs.length} (${model.inputs.map(i => i.name).join(', ')})`);
  const input = model.inputs[0];
  let hw = null;
  if (input) {
    if (input.type !== 'float32') problems.push(`Input ${input.name} is ${input.type || 'untyped'}; the browser runners feed float32`);
    if (!fixed(input.shape, 4) || input.shape[1] !== 3 || !isInt(input.shape[2]) || !isInt(input.shape[3])) problems.push(`Input ${input.name} must be a fixed [1, 3, H, W] image tensor; found [${(input.shape || []).join(', ')}]`);
    else hw = [input.shape[2], input.shape[3]];
    if (fixed(input.shape, 4) && input.shape[0] !== 1 && typeof input.shape[0] !== 'string') problems.push('Batch dimension must be 1 (or symbolic)');
  }
  const out = Object.fromEntries(model.outputs.map(o => [o.name, o]));
  const metadataClasses = ultralyticsNames(model.metadata.names);
  let family = null, classCount = null;
  const rf = out.dets && out.labels, yo = model.outputs.length === 2 && fixed(model.outputs[0].shape, 3) && fixed(model.outputs[1].shape, 4);
  if (rf) {
    family = 'rfdetr-seg';
    if (!out.masks) problems.push('RF-DETR export has no masks output (detection-only model); the browser runner needs RF-DETR Seg');
    const l = out.labels.shape;
    if (fixed(l, 3) && isInt(l[2])) classCount = l[2] - 1; else problems.push('RF-DETR labels output must be [1, queries, classes + 1]');
    if (!fixed(out.dets.shape, 3) || out.dets.shape[2] !== 4) problems.push('RF-DETR dets output must be [1, queries, 4]');
  } else if (yo) {
    family = 'yolo-seg';
    const [o0, o1] = model.outputs;
    if (o1.shape[1] !== 32) problems.push(`YOLO-seg prototypes must have 32 channels; found ${o1.shape[1]}`);
    if (isInt(o0.shape[1])) classCount = o0.shape[1] - 4 - 32;
    if (!(classCount > 0)) problems.push('YOLO-seg output0 must be [1, 4 + classes + 32, anchors]');
  } else if (model.outputs.length === 1 && fixed(model.outputs[0].shape, 4)) {
    family = 'segformer';
    const o = model.outputs[0].shape;
    if (isInt(o[1])) classCount = o[1]; else problems.push('Semantic logits must be [1, classes, h, w] with a fixed class count');
  } else problems.push(`Unrecognised outputs (${model.outputs.map(o => `${o.name} [${(o.shape || []).join(', ')}]`).join('; ')}); expected RF-DETR Seg (dets, labels, masks), YOLO-seg (output0, protos) or SegFormer logits`);
  if (wanted !== 'auto' && family && wanted !== family) problems.push(`The graph looks like ${family}, not ${wanted}`);
  if (hw && family === 'rfdetr-seg' && hw[0] !== hw[1]) problems.push('RF-DETR input must be square');
  return {family, input: hw, classCount, metadataClasses, problems};
}
