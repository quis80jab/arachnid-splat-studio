import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {APP, openRecording} from './weave.mjs';
import {fileSignature, sameFileSignature} from './server-history.mjs';
import {readBagIndex} from './bag-review.mjs';
import {decodeArachnidPayload} from './reader/scan-viewer.js';
import {runDepthCommand} from './depth-pipeline.mjs';
import {thermalRecordingExtension} from './thermal-sidecar.mjs';

const ros = await import(pathToFileURL(path.join(APP, 'lib/rosbag.mjs')));
const U64 = 0xffffffffffffffffn;
export const modelNodeError = (message, status = 422) => Object.assign(Error(message), {status, statusCode: status});
export const digestBytes = bytes => createHash('sha256').update(bytes).digest('hex');

export function exactClock(value) {
  if (typeof value !== 'bigint' && !(typeof value === 'string' && /^\d+$/.test(value))) throw modelNodeError('Expected an exact unsigned u64 clock');
  const n = BigInt(value);
  if (n < 0n || n > U64) throw modelNodeError('Clock is outside unsigned u64');
  return n;
}

export function modelNodeWindow(origin, startSec = 0, durationSec = 0) {
  for (const value of [startSec, durationSec]) if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || !Number.isSafeInteger(Math.round(value * 1e9))) {
    throw modelNodeError('Time window must be nonnegative and representable in exact nanoseconds', 400);
  }
  const start = exactClock(origin) + BigInt(Math.round(startSec * 1e9));
  const span = BigInt(Math.round(durationSec * 1e9));
  if (durationSec > 0 && span === 0n) throw modelNodeError('Time window is shorter than one nanosecond', 400);
  const end = span ? start + span : null; // Exclusive, like weaveTopics' inclusive end minus 1ns.
  if (start > U64 || (end !== null && end > U64 + 1n)) throw modelNodeError('Time window exceeds unsigned u64');
  return {originNs: String(origin), startNs: String(start), endNs: end === null ? null : String(end)};
}
export function inModelNodeWindow(clock, window) {
  const n = exactClock(clock);
  return n >= BigInt(window.startNs) && (window.endNs === null || n < BigInt(window.endNs));
}

export function captureRevision(capture, expectedId = capture?.id) {
  if (!capture || capture.id !== expectedId || typeof capture.path !== 'string' || !['mcap', 'bag'].includes(capture.kind)) {
    throw modelNodeError('Choose a catalog MCAP or rosbag recording', 400);
  }
  const real = fs.realpathSync(capture.path), stat = fs.statSync(real);
  return {id: capture.id, name: capture.name || path.basename(real), kind: capture.kind,
    path: real, fileSignature: fileSignature(real), bytes: stat.size};
}
export function sameCaptureRevision(a, b) {
  return a?.id === b?.id && a?.kind === b?.kind && a?.path === b?.path && sameFileSignature(a?.fileSignature, b?.fileSignature);
}

function rosClock(bytes) {
  if (bytes?.length !== 8 || bytes.readUInt32LE(4) >= 1e9) throw modelNodeError('Invalid exact ROS timestamp');
  return BigInt(bytes.readUInt32LE(0)) * 1_000_000_000n + BigInt(bytes.readUInt32LE(4));
}
function stringEnd(bytes, offset) {
  if (offset + 4 > bytes.length) throw modelNodeError('Truncated ROS string');
  const end = offset + 4 + bytes.readUInt32LE(offset);
  if (end > bytes.length) throw modelNodeError('Truncated ROS string data');
  return end;
}
function decodeRos(type, bytes) {
  const canonical = type.replace('/msg/', '/');
  if (!['sensor_msgs/Image', 'sensor_msgs/CompressedImage'].includes(canonical)) throw modelNodeError('Selected ROS topic is not an image');
  if (bytes.length < 16) throw modelNodeError('Truncated ROS image header');
  const headerEnd = stringEnd(bytes, 12);
  if (canonical === 'sensor_msgs/CompressedImage') {
    const offset = stringEnd(bytes, headerEnd);
    if (offset + 4 > bytes.length || offset + 4 + bytes.readUInt32LE(offset) !== bytes.length) throw modelNodeError('Truncated ROS compressed image');
    const image = ros.decodeRosCompressedImage(bytes);
    const encoding = /compressedDepth/i.test(image.format) ? null : /jpe?g/i.test(image.format) ? 'jpeg' : /png/i.test(image.format) ? 'png' : null;
    if (!encoding) throw modelNodeError('Unsupported ROS compressed image format');
    return {encoding, data: image.data, compressed: true};
  }
  const offset = stringEnd(bytes, headerEnd + 8);
  if (offset + 9 > bytes.length || bytes[offset] > 1) throw modelNodeError('Truncated or invalid ROS image layout');
  const length = bytes.readUInt32LE(offset + 5);
  if (offset + 9 + length > bytes.length) throw modelNodeError('Truncated ROS image data');
  const image = ros.decodeRosImage(bytes);
  if (image.step * image.height > length) throw modelNodeError('Incomplete ROS image rows');
  return {...image, is_bigendian: bytes[offset]};
}

async function boundedBzip2(bytes, size, signal) {
  // The shared bag bzip2 helper has no timeout/abort/output bound. Own a
  // process group with runDepthCommand, including the bzip2 descendant, and
  // exchange binary data through a private temporary file (never stdout text).
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'model-node-bzip2-')), out = path.join(dir, 'chunk.bin');
  const program = `const fs=require('node:fs'),{spawn}=require('node:child_process');
    const child=spawn('bzip2',['-dc'],{stdio:['pipe','pipe','inherit']}),chunks=[];let length=0,overflow=false;
    process.stdin.pipe(child.stdin);child.stdin.on('error',()=>{});
    child.stdout.on('data',bytes=>{length+=bytes.length;if(length>Number(process.argv[2])){overflow=true;child.kill('SIGKILL')}else chunks.push(bytes)});
    child.on('error',error=>{console.error(error.message);process.exitCode=1});
    child.on('close',code=>{if(code!==0||overflow||length!==Number(process.argv[2])){console.error('Bzip2 chunk size/decode mismatch');process.exitCode=1}else fs.writeFileSync(process.argv[1],Buffer.concat(chunks),{flag:'wx',mode:0o600})});`;
  try {
    await runDepthCommand(process.execPath, ['-e', program, out, String(size)], {signal, input: bytes, timeoutMs: 60000});
    return fs.readFileSync(out);
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
}

/** Topic-order identity never uses Number timestamps or timestamp-keyed maps.
 * For bags, index offsets address exact records; header.seq/stamp become the
 * MCAP sequence/publishTime and the record's time remains logTime. */
export async function openModelRecording(capture) {
  if (capture.kind === 'mcap') {
    const recording = await openRecording(capture.path), reader = recording.reader;
    try {
      if (!reader.statistics || !reader.chunkIndexes.length) throw modelNodeError('Recording requires a complete MCAP index and statistics');
      const channels = [...reader.channelsById.values()];
      const count = topic => channels.filter(c => c.topic === topic).reduce((n, c) => {
        const value = reader.statistics.channelMessageCounts.get(c.id);
        if (value === undefined || value > BigInt(Number.MAX_SAFE_INTEGER)) throw modelNodeError('MCAP topic count is missing or too large');
        return n + Number(value);
      }, 0);
      return {originNs: String(exactClock(reader.statistics.messageStartTime)), topics: [...new Set(channels.map(c => c.topic))], count,
        async *messages(topic, {decode = true, signal} = {}) {
          let ordinal = 0;
          for await (const m of reader.readMessages({topics: [topic]})) {
            signal?.throwIfAborted();
            const ch = reader.channelsById.get(m.channelId), schema = reader.schemasById.get(ch.schemaId)?.name || '';
            const source = {sourceOrdinal: ordinal++, channelId: m.channelId, timestampNs: String(exactClock(m.logTime)),
              logTime: String(exactClock(m.logTime)), publishTime: String(exactClock(m.publishTime)), sequence: m.sequence,
              sourcePayloadSha256: digestBytes(m.data)};
            const shouldDecode = typeof decode === 'function' ? decode(source) : decode;
            let decoded;
            if (shouldDecode) decoded = ch.messageEncoding === 'ros1' ? decodeRos(schema, Buffer.from(m.data)) : decodeArachnidPayload(schema, ch.messageEncoding, m.data);
            yield {...source, ...(shouldDecode ? {decoded} : {})};
          }
          if (ordinal !== count(topic)) throw modelNodeError('MCAP index count differs from actual source messages');
        }, close: recording.close};
    } catch (error) { await recording.close(); throw error; }
  }
  if (capture.kind !== 'bag') throw modelNodeError('Expected MCAP or rosbag');
  const index = await readBagIndex(capture.path), summary = await ros.indexBag(capture.path);
  const chunks = [...summary.chunks].sort((a, b) => a.pos - b.pos), timelines = new Map(index.timelines);
  const src = ros.fileSource(capture.path), schemas = new Map(index.schemas.map(s => [s.id, s.name]));
  let cachedChunk = -1, inner = null;
  const entries = index.channels.flatMap(ch => (timelines.get(ch.id) || []).map(entry => ({...entry, ch})));
  entries.sort((a, b) => BigInt(a.t) < BigInt(b.t) ? -1 : BigInt(a.t) > BigInt(b.t) ? 1 : a.chunk - b.chunk || a.off - b.off || a.ch.id - b.ch.id);
  const byTopic = new Map();
  for (const entry of entries) {
    if (!byTopic.has(entry.ch.topic)) byTopic.set(entry.ch.topic, []);
    byTopic.get(entry.ch.topic).push(entry);
  }
  // An attached ATH1 thermal sidecar is exposed as one more source topic
  // (thermal-sidecar.mjs); its frames carry their own exact clocks and hashes.
  const thermal = thermalRecordingExtension(capture, index);
  const clocks = [entries[0]?.t, thermal?.firstNs].filter(Boolean).map(BigInt);
  return {originNs: clocks.length ? String(clocks.reduce((a, b) => a < b ? a : b)) : '0', topics: [...new Set([...index.channels.map(c => c.topic), ...(thermal ? [thermal.topic] : [])])],
    count: topic => thermal && topic === thermal.topic ? thermal.count : byTopic.get(topic)?.length || 0,
    async *messages(topic, {decode = true, signal} = {}) {
      if (thermal && topic === thermal.topic) { yield* thermal.messages({decode, signal}); return; }
      let ordinal = 0;
      for (const entry of byTopic.get(topic) || []) {
        signal?.throwIfAborted();
        if (cachedChunk !== entry.chunk) {
          const descriptor = chunks[entry.chunk];
          if (!descriptor) throw modelNodeError('Bag chunk is missing from source index');
          const frame = await ros.readRecordFrame(src, descriptor.pos);
          if (!frame || frame.op !== ros.OP.CHUNK || frame.fields.size?.length !== 4) throw modelNodeError('Invalid bag chunk');
          const size = frame.fields.size.readUInt32LE(0);
          if (size > ros.MAX_CHUNK_BYTES || frame.dataLength > ros.MAX_CHUNK_BYTES) throw modelNodeError('Bag chunk exceeds bounded decode size');
          const raw = await src.read(frame.dataOffset, frame.dataLength), codec = frame.fields.compression?.toString('ascii') || 'none';
          if (raw.length !== frame.dataLength) throw modelNodeError('Truncated bag chunk');
          if (codec === 'none') inner = raw;
          else if (codec === 'lz4') inner = Buffer.from(ros.lz4DecompressFrame(raw));
          else if (codec === 'bz2') inner = await boundedBzip2(raw, size, signal);
          else throw modelNodeError(`Unsupported bag compression ${codec}`);
          if (inner.length !== size) throw modelNodeError('Bag chunk inflated size mismatch');
          cachedChunk = entry.chunk;
        }
        const source = ros.bufferSource(inner), record = await ros.readRecordFrame(source, entry.off);
        if (!record || record.op !== ros.OP.MESSAGE_DATA || record.fields.conn?.length !== 4 || record.fields.conn.readUInt32LE(0) !== entry.ch.id || rosClock(record.fields.time) !== BigInt(entry.t)) {
          throw modelNodeError('Bag indexed record identity or exact clock mismatch');
        }
        if (record.next > inner.length) throw modelNodeError('Truncated indexed bag message');
        const bytes = inner.subarray(record.dataOffset, record.next);
        // Even coverage-only reads verify source byte identity and exact ROS clocks.
        if (bytes.length < 12) throw modelNodeError('Truncated ROS image header');
        const identity = {sourceOrdinal: ordinal++, channelId: entry.ch.id, timestampNs: entry.t, logTime: entry.t,
          publishTime: String(rosClock(bytes.subarray(4, 12))), sequence: bytes.readUInt32LE(0),
          sourcePayloadSha256: digestBytes(bytes)};
        const shouldDecode = typeof decode === 'function' ? decode(identity) : decode;
        yield {...identity, ...(shouldDecode ? {decoded: decodeRos(schemas.get(entry.ch.schemaId), bytes)} : {})};
      }
    }, close: async () => { inner = null; src.close(); }};
}

export function sourceFrameIdentity(frame) {
  return JSON.stringify([frame.sourceOrdinal, frame.channelId, frame.logTime, frame.publishTime, frame.sequence, frame.sourcePayloadSha256]);
}

/** Returns fresh raw catalog selections. The parent maps IDs to file paths
 * only after this gate and then invokes the unmodified weaveTopics. */
export function createModelNodeReplacementResolver({getJob, getCapture, validateJob}) {
  return async function resolveReplacements({sources, replacements = [], startSec = 0, durationSec = 0} = {}) {
    if (!Array.isArray(sources) || !sources.length || !Array.isArray(replacements)) throw modelNodeError('Choose collector sources and valid replacements', 400);
    modelNodeWindow('0', startSec, durationSec);
    const selected = sources.map(s => {
      if (typeof s?.id !== 'string' || !s.id || !Array.isArray(s.topics) || !s.topics.length || s.topics.some(t => typeof t !== 'string' || !t.startsWith('/')) || new Set(s.topics).size !== s.topics.length || (s.prefix != null && typeof s.prefix !== 'string')) {
        throw modelNodeError('Each collector source needs an ID, unique topics and a string prefix', 400);
      }
      return {...s, topics: [...s.topics], prefix: s.prefix || ''};
    });
    if (!replacements.length) return selected;
    const runs = new Map();
    for (const replacement of replacements) {
      if (typeof replacement?.runId !== 'string' || typeof replacement.sourceId !== 'string' || typeof replacement.sourceTopic !== 'string') throw modelNodeError('Replacement needs runId, sourceId and sourceTopic', 400);
      const job = await getJob(replacement.runId);
      if (job?.state !== 'done' || !job.output || !job._proof) throw modelNodeError(`Replacement requires a completed, verified model-node run${job?.error ? ': ' + job.error : ''}`, 409);
      runs.set(replacement.runId, job);
    }
    const captures = new Map(), origins = new Map(), descriptors = new Map();
    for (const s of selected) if (!captures.has(s.id)) {
      const capture = captureRevision(getCapture(s.id), s.id), recording = await openModelRecording(capture);
      try {
        captures.set(s.id, capture); origins.set(s.id, BigInt(recording.originNs)); descriptors.set(s.id, recording.topics);
      } finally { await recording.close(); }
    }
    for (const s of selected) for (const topic of s.topics) if (!descriptors.get(s.id).includes(topic)) throw modelNodeError(`Source topic is absent: ${topic}`);
    const origin = [...origins.values()].reduce((a, b) => a < b ? a : b), window = modelNodeWindow(origin, startSec, durationSec);
    const removed = new Map(), additions = [], used = new Set();
    for (const replacement of replacements) {
      const {runId, sourceId, sourceTopic} = replacement || {};
      if (typeof runId !== 'string' || typeof sourceId !== 'string' || typeof sourceTopic !== 'string') throw modelNodeError('Replacement needs runId, sourceId and sourceTopic', 400);
      const key = JSON.stringify([sourceId, sourceTopic]);
      if (used.has(key)) throw modelNodeError('Duplicate replacement for this source topic', 409);
      used.add(key);
      const matches = selected.filter(s => s.id === sourceId && s.topics.includes(sourceTopic));
      if (matches.length !== 1) throw modelNodeError('Replacement must name exactly one selected source ID and topic', 409);
      const selection = matches[0], job = runs.get(runId);
      // A rosbag source is staged into an MCAP for WEAVE (thermal-sidecar.mjs stageBagForWeave) with its
      // record clock as logTime — the same clock the model node's bag frames keep — so the replaced
      // topic is simply left out of the staged bag and the verified model output takes its place.
      if (job?.state !== 'done' || !job.output || !job._proof) throw modelNodeError('Replacement requires a completed, verified model-node run', 409);
      if (job.request.target && job.request.target !== 'local') throw modelNodeError('A full-res Run on max result comes from a different recording; add it to WEAVE as its own topic instead of replacing the proxy topic', 409);
      await validateJob(runId);
      if (job.request.captureId !== sourceId || job.request.topic !== sourceTopic || job.request.outputTopic !== sourceTopic || !sameCaptureRevision(job._proof.capture, captures.get(sourceId))) {
        throw modelNodeError('Replacement source identity/topic or revision does not match the completed run; rerun this capture and use the original output topic', 409);
      }
      const rerun = 'Run the entire topic or a matching time window with stride 1 and no truncated frame limit.';
      if (job.request.stride !== 1 || !job.result.windowComplete) throw modelNodeError(`Partial or stride-skipping model output cannot replace a topic. ${rerun}`, 409);
      const frames = new Map(job._proof.frames.map(f => [f.sourceOrdinal, f])), recording = await openModelRecording(captures.get(sourceId));
      let expected = 0;
      try {
        if (recording.count(sourceTopic) !== job.result.totalFrames) throw modelNodeError(`Source topic count changed. ${rerun}`, 409);
        for await (const source of recording.messages(sourceTopic, {decode: false})) if (inModelNodeWindow(source.logTime, window)) {
          expected++;
          const inferred = frames.get(source.sourceOrdinal);
          if (!inferred || sourceFrameIdentity(inferred) !== sourceFrameIdentity(source)) throw modelNodeError(`Model output is missing source frame ${source.sourceOrdinal} in the collector window. ${rerun}`, 409);
        }
      } finally { await recording.close(); }
      if (!expected) throw modelNodeError('Replacement has no source frames in the requested collector window', 409);
      if (!removed.has(selection)) removed.set(selection, new Set());
      removed.get(selection).add(sourceTopic);
      additions.push({id: job.output.id, topics: [sourceTopic], prefix: selection.prefix});
      origins.set(job.output.id, BigInt(job.result.clocks.firstLogTime));
    }
    const result = selected.map(s => ({...s, topics: s.topics.filter(t => !removed.get(s)?.has(t))})).filter(s => s.topics.length).concat(additions);
    const targets = new Set();
    for (const source of result) for (const topic of source.topics) {
      const target = source.prefix + topic;
      if (targets.has(target)) throw modelNodeError(`Replacement collides with output topic ${target}; set distinct source prefixes`, 409);
      targets.add(target);
    }
    const nextOrigin = result.map(s => origins.get(s.id)).reduce((a, b) => a < b ? a : b);
    // weaveTopics computes this origin from every input file. Retiming derived
    // clocks or inventing an anchor message to hide a changed origin is invalid.
    if ((startSec || durationSec) && nextOrigin !== origin) throw modelNodeError('Replacement would shift WEAVE’s shared time origin. Keep an original source selected to anchor the window, or weave the entire topic without a time limit.', 409);
    for (const [id, capture] of captures) if (!sameCaptureRevision(capture, captureRevision(getCapture(id), id))) throw modelNodeError('Source changed during replacement validation; rerun the model node', 409);
    for (const {runId} of replacements) await validateJob(runId);
    return result;
  };
}
