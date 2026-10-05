// POST /api/web/models/publish {staging, name, meta}: validate a staged ONNX upload (protobuf header, opset,
// inputs/outputs, recognised browser runner, sha256 over the stored bytes) and publish it to the registry.
import {route, json, body, registry, blob} from '../../../server/context.js';
import {HttpError, STAGING, normalizeMeta, readAll} from '../../../server/registry.js';
import {publishOnnx} from '../../../server/publish.js';

export const POST = route(async request => {
  const {staging, name, meta} = await body(request);
  const m = STAGING.exec(staging || '');
  if (!m || m[2] !== 'onnx') throw new HttpError(400, 'publish takes a staged .onnx upload; checkpoints go to /convert');
  const clean = normalizeMeta(meta || {});
  const got = await blob.get(staging, {access: 'private', useCache: false});
  if (!got?.stream) throw new HttpError(404, 'The upload is not in staging (upload it first)');
  try {
    const {bytes, sha256, size} = await readAll(got.stream);
    const source = {via: 'onnx', name: String(name || 'model.onnx').slice(0, 200), bytes: size, sha256};
    const result = await publishOnnx({bytes, sha256, meta: clean, source, registry, blob, fromStaging: staging});
    return json(result.duplicate ? 200 : 201, result);
  } finally { await blob.del(staging).catch(() => {}); }
});
