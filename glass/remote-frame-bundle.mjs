// Run on max for a LOCAL capture (no S3 scan folder): send only the selected frames, not the scan.
//
// The link to scanstation2 is a few hundred kB/s to a few MB/s; a 910 MB MCAP for a 20-frame run is
// minutes to an hour of transfer for a few hundred kB of images. The Studio already decodes the
// capture (capture-image-decode.mjs: Arachnid JSON/CDR, ROS 1, ROS 2 CDR), so it selects the frames
// here with the SAME rules as a local run (window / stride / maxFrames, or the exact frameIndex) and
// writes a compact bundle: compressed frames keep their original JPEG/PNG bytes, raw frames their
// pixel rows. tools/nn_remote_job.py BundleSource reads it (sha256 per payload) and the job runs the
// unchanged runtime. The bundle is staged with the same chunked, sha256-addressed transfer as weights.
//
// Layout: "ARFB1\n" | u32 LE header length | header JSON | payloads back to back (offsets in the header).
import fs from 'node:fs';
import {createHash} from 'node:crypto';
import {openModelRecording, modelNodeWindow, inModelNodeWindow, modelNodeError as fail} from './model-node-weave.mjs';

export const BUNDLE_MAGIC = Buffer.from('ARFB1\n');
export const BUNDLE_SCHEMA = 'arachnid.nn-frame-bundle/v1';
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const RAW = new Set(['rgb8', 'bgr8', 'rgba8', 'bgra8', 'mono8']);

/** Pack {header, payloads[]} into one buffer; header.frames[i] gains offset/length/sha256. Deterministic. */
export function packFrameBundle(header, payloads) {
  if (!Array.isArray(header?.frames) || header.frames.length !== payloads.length || !payloads.length) throw fail('Frame bundle needs one payload per frame', 400);
  let offset = 0;
  const frames = header.frames.map((frame, i) => {
    const data = Buffer.from(payloads[i]), row = {...frame, offset, length: data.length, sha256: sha256(data)};
    offset += data.length; return row;
  });
  const json = Buffer.from(JSON.stringify({...header, schema: BUNDLE_SCHEMA, frames})), length = Buffer.alloc(4);
  length.writeUInt32LE(json.length);
  return Buffer.concat([BUNDLE_MAGIC, length, json, ...payloads.map(p => Buffer.from(p))]);
}

/** Parse a bundle (tests + local verification). */
export function readFrameBundle(bytes) {
  const buf = Buffer.from(bytes);
  if (!buf.subarray(0, BUNDLE_MAGIC.length).equals(BUNDLE_MAGIC)) throw fail('Frame bundle has the wrong magic');
  const length = buf.readUInt32LE(BUNDLE_MAGIC.length), base = BUNDLE_MAGIC.length + 4 + length;
  const header = JSON.parse(buf.subarray(BUNDLE_MAGIC.length + 4, base).toString('utf8'));
  if (header.schema !== BUNDLE_SCHEMA) throw fail('Frame bundle schema differs');
  const payloads = header.frames.map(f => {
    const data = buf.subarray(base + f.offset, base + f.offset + f.length);
    if (data.length !== f.length || sha256(data) !== f.sha256) throw fail('Frame bundle payload fails its sha256');
    return data;
  });
  return {header, payloads};
}

/** One selected message → bundle row + payload. Compressed frames keep their original bytes. */
export function bundleFrame(identity, decoded) {
  if (decoded?.thermal) throw Object.assign(fail('Thermal frames carry sidecar metadata a frame bundle does not hold'), {code: 'NN_BUNDLE_UNSUPPORTED'});
  const data = typeof decoded?.data === 'string' ? Buffer.from(decoded.data, 'base64') : Buffer.from(decoded?.data || []);
  if (!data.length) throw fail('Selected frame has no image data');
  const encoding = String(decoded.encoding || '').toLowerCase();
  const id = {sourceOrdinal: identity.sourceOrdinal, channelId: identity.channelId, timestampNs: String(identity.timestampNs), logTime: String(identity.logTime),
    publishTime: String(identity.publishTime), sequence: identity.sequence, sourcePayloadSha256: identity.sourcePayloadSha256};
  if (/^(jpeg|jpg|png)$/.test(encoding)) return {row: {...id, encoding: encoding === 'jpg' ? 'jpeg' : encoding}, payload: data};
  if (!RAW.has(encoding)) throw Object.assign(fail(`Frame bundle cannot carry ${decoded.encoding || 'unknown'} images`), {code: 'NN_BUNDLE_UNSUPPORTED'});
  const {width, height} = decoded, channels = {mono8: 1, rgb8: 3, bgr8: 3}[encoding] || 4, row = width * channels, step = decoded.step || row;
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1 || step < row || data.length < step * (height - 1) + row) throw fail('Selected raw frame is truncated');
  return {row: {...id, encoding, width, height, step}, payload: data.subarray(0, step * (height - 1) + row)};
}

/**
 * Select the node's frames from a capture exactly like a local model-node run and write the bundle.
 * Returns {path, sha256, bytes, frames, totalFrames, windowFrames, selection}.
 */
export async function buildFrameBundle({capture, spec, out, signal, onProgress = () => {}, open = openModelRecording}) {
  const recording = await open(capture), rows = [], payloads = [];
  let totalFrames, windowFrames = 0, window;
  try {
    if (!recording.topics.includes(spec.topic)) throw fail('Selected topic is absent from this recording');
    totalFrames = recording.count(spec.topic);
    if (!totalFrames) throw fail('Selected topic has no actual source frames');
    if (spec.frameIndex != null && spec.frameIndex >= totalFrames) throw fail('Preview frameIndex is outside the selected source topic');
    window = modelNodeWindow(recording.originNs, spec.startSec, spec.durationSec);
    const selected = message => spec.frameIndex != null ? message.sourceOrdinal === spec.frameIndex : inModelNodeWindow(message.logTime, window);
    const full = () => spec.maxFrames && rows.length >= spec.maxFrames;
    for await (const message of recording.messages(spec.topic, {signal, decode: message => selected(message) && windowFrames % spec.stride === 0 && !full()})) {
      if (!selected(message)) continue;
      const index = windowFrames++;
      if (index % spec.stride || full()) continue;
      signal?.throwIfAborted();
      const {decoded, ...identity} = message;
      if (!Number.isSafeInteger(identity.sequence) || identity.sequence < 0 || identity.sequence > 0xffffffff) throw fail('Source sequence is not an unsigned u32');
      const {row, payload} = bundleFrame(identity, decoded);
      rows.push(row); payloads.push(payload);
      onProgress({phase: 'staging', stage: `Extracting selected frames for scanstation2 · ${rows.length}${spec.maxFrames ? '/' + spec.maxFrames : ''}`});
      if (spec.frameIndex != null) break;
    }
  } finally { await recording.close(); }
  if (!rows.length) throw fail('No source images in the selected time window');
  const selection = spec.frameIndex != null ? {mode: 'frameIndex', frameIndex: spec.frameIndex}
    : {mode: 'window', startNs: window.startNs, endNs: window.endNs, stride: spec.stride, maxFrames: spec.maxFrames, windowFrames};
  // `rows` carry identity + encoding; packFrameBundle adds offsets and per-payload sha256.
  const packed = packFrameBundle({topic: spec.topic, captureId: capture.id, captureSignature: capture.fileSignature ?? null, totalFrames, selection, frames: rows}, payloads);
  fs.writeFileSync(out + '.tmp', packed); fs.renameSync(out + '.tmp', out);
  return {path: out, sha256: sha256(packed), bytes: packed.length, frames: rows.length, totalFrames, windowFrames, selection};
}
