// Test doubles: an in-memory private Blob store and a tiny ONNX (protobuf) encoder.
import {Readable} from 'node:stream';

export function fakeBlob() {
  const files = new Map(), calls = [];
  const bytes = body => (typeof body === 'string' ? Buffer.from(body) : Buffer.from(body));
  return {
    files, calls,
    async put(pathname, body, opts) {
      calls.push(['put', pathname]);
      if (opts?.access !== 'private') throw new Error('non-private put');
      if (files.has(pathname) && opts.allowOverwrite === false) throw new Error('exists');
      files.set(pathname, bytes(body)); return {pathname};
    },
    async get(pathname, opts) {
      if (opts?.access !== 'private') throw new Error('non-private get');
      const b = files.get(pathname); if (!b) return null;
      return {statusCode: 200, stream: Readable.from([b])};
    },
    async head(pathname) { const b = files.get(pathname); if (!b) throw new Error('not found'); return {pathname, size: b.length}; },
    async copy(from, to, opts) { calls.push(['copy', from, to]); if (opts?.access !== 'private') throw new Error('non-private copy'); files.set(to, files.get(from)); return {pathname: to}; },
    async del(paths) { for (const p of [].concat(paths)) { calls.push(['del', p]); files.delete(p); } },
    async list({prefix}) { return {blobs: [...files.keys()].filter(k => k.startsWith(prefix)).map(pathname => ({pathname, size: files.get(pathname).length, uploadedAt: new Date()})), hasMore: false}; },
  };
}

// ---- protobuf encoding (just enough ModelProto) ----
const varint = n => { n = BigInt(n); const out = []; do { let b = Number(n & 0x7fn); n >>= 7n; if (n) b |= 0x80; out.push(b); } while (n); return out; };
const key = (field, wire) => varint((field << 3) | wire);
const len = (field, payload) => [...key(field, 2), ...varint(payload.length), ...payload];
const vi = (field, n) => [...key(field, 0), ...varint(n)];
const str = (field, s) => len(field, [...Buffer.from(s)]);
const dim = d => (typeof d === 'string' ? str(2, d) : vi(1, d));
const valueInfo = (name, shape, elem = 1) => str(1, name).concat(len(2, len(1, [...vi(1, elem), ...len(2, shape.flatMap(d => len(1, dim(d))))])));
export function encodeOnnx({opset = 17, inputs = [['input', [1, 3, 768, 768]]], outputs, metadata = {}, extraOpsets = {}, initializerBytes = 1024, inputElem = 1}) {
  const graph = [
    ...len(1, str(4, 'Conv')),
    ...len(5, [...str(8, 'w0'), ...len(9, new Array(initializerBytes).fill(7))]), // raw_data skipped by length
    ...inputs.flatMap(([n, s]) => len(11, valueInfo(n, s, inputElem))),
    ...outputs.flatMap(([n, s]) => len(12, valueInfo(n, s))),
  ];
  const model = [...vi(1, 8), ...str(2, 'pytorch'), ...len(7, graph), ...len(8, [...str(1, ''), ...vi(2, opset)]),
    ...Object.entries(extraOpsets).flatMap(([d, v]) => len(8, [...str(1, d), ...vi(2, v)])),
    ...Object.entries(metadata).flatMap(([k, v]) => len(14, [...str(1, k), ...str(2, v)]))];
  return Uint8Array.from(model);
}
export const RFDETR_OUT = (classes = 3, q = 300) => [['dets', [1, q, 4]], ['labels', [1, q, classes + 1]], ['masks', [1, q, 192, 192]]];
export const YOLO_OUT = (classes = 1) => [['output0', [1, 4 + classes + 32, 8400]], ['output1', [1, 32, 160, 160]]];
