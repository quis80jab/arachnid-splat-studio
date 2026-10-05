// Bounded ROS1 bag review (index + one decoded message), shared by the Node
// server (bag-review.mjs, file paths) and the web build (byte sources backed
// by HTTP Range reads). Pure logic: no fs, no Node imports. Node Buffer
// methods are used on the bytes the rosbag module returns; the web build
// provides the `buffer` package as its Buffer.
export const BAG_REVIEW_LIMITS = Object.freeze({
  indexReadBytes: 32 * 1024 * 1024,
  indexEntries: 250_000,
  chunks: 20_000,
  fallbackRecords: 20_000,
  chunkBytes: 32 * 1024 * 1024,
  cacheBytes: 64 * 1024 * 1024,
  cachedChunks: 3,
  cachedFiles: 4,
  pendingRequests: 32,
});

/** rosbag: the APP lib/rosbag.mjs module namespace.
 *  resolveFile(path) -> {key, signature, source, close()} for string inputs. */
export function createBagReview({rosbag, resolveFile = () => null, Buffer = globalThis.Buffer}) {
const {
  OP, indexBag, readRecordFrame, readChunkMessages, parseHeaderFields,
  decodeRosImage, decodeRosCompressedImage, decodeRosCameraInfo,
} = rosbag;
// These are aggregate read/cache budgets, not a file-size limit. Nothing calls
// readFile, downloads data, or writes the capture. Byte sources also let tests
// use APP's in-memory fixtures without writing temporary capture files.

const indexes = new Map(), chunkCache = new Map();
let cachedBytes = 0, queue = Promise.resolve(), pending = 0;

function fail(message, code = 'BAG_INVALID', statusCode = 422) {
  return Object.assign(new Error(message), {code, statusCode});
}
function limited(message) { return fail(message, 'BAG_REVIEW_LIMIT', 413); }
function integer(value, label) {
  if (typeof value !== 'number' && !(typeof value === 'string' && /^\d+$/.test(value))) {
    throw fail(`Invalid ${label}`, 'BAG_ARGUMENT', 400);
  }
  const n = Number(value);
  if (!Number.isSafeInteger(n) || n < 0) throw fail(`Invalid ${label}`, 'BAG_ARGUMENT', 400);
  return n;
}
function u32(bytes, label) {
  if (bytes?.length !== 4) throw fail(`Missing or invalid ${label}`);
  return bytes.readUInt32LE(0);
}
function timestamp(bytes) {
  if (bytes?.length !== 8) throw fail('Missing ROS message timestamp');
  const ns = bytes.readUInt32LE(4);
  if (ns >= 1e9) throw fail('Invalid ROS nanoseconds');
  return BigInt(bytes.readUInt32LE(0)) * 1_000_000_000n + BigInt(ns);
}

// Serialize inflation and bound the pending queue as well as retained chunks.
// No file descriptors survive a request, including failed index/decode reads.
async function serial(operation) {
  if (pending >= BAG_REVIEW_LIMITS.pendingRequests) throw fail('Bag preview is busy; retry shortly', 'BAG_BUSY', 503);
  pending++;
  const task = queue.then(operation);
  queue = task.catch(() => {});
  try { return await task; } finally { pending--; }
}
function evictIndex(key) {
  const old = indexes.get(key);
  indexes.delete(key);
  for (const [chunk, value] of chunkCache) if (value.owner === old) {
    cachedBytes -= value.inflatedBytes;
    chunkCache.delete(chunk);
  }
}
function touch(map, key, value) { map.delete(key); map.set(key, value); }

async function withFile(file, operation) {
  // Paths are resolved by the host (Node: fs; browser: never). Byte sources
  // ({size, read(offset,length)}) are keyed by identity.
  const opened = typeof file === 'string' ? resolveFile(file) : null;
  if (!opened && (!file || typeof file.read !== 'function' || !Number.isSafeInteger(file.size))) {
    throw fail('Expected a bag path or random-access byte source', 'BAG_ARGUMENT', 400);
  }
  const key = opened ? opened.key : file, signature = opened ? opened.signature : undefined;
  const src = opened ? opened.source : file;
  try {
    let entry = indexes.get(key);
    if (entry && entry.signature !== signature) { evictIndex(key); entry = null; }
    if (!entry) {
      entry = await buildIndex(src);
      entry.signature = signature;
      while (indexes.size >= BAG_REVIEW_LIMITS.cachedFiles) evictIndex(indexes.keys().next().value);
    }
    touch(indexes, key, entry);
    return await operation(entry, src);
  } finally { if (opened) opened.close(); }
}

async function buildIndex(source) {
  let bytesRead = 0, reads = 0, totalEntries = 0, fallbackRecords = 0;
  const src = {size: source.size, label: source.label, async read(offset, length) {
    bytesRead += length;
    if (bytesRead > BAG_REVIEW_LIMITS.indexReadBytes || ++reads > 1_000_000) {
      throw limited('Bag index exceeds the bounded metadata-read budget');
    }
    const bytes = await source.read(offset, length);
    if (bytes.length !== length) throw fail('Truncated bag index');
    return bytes;
  }};
  const summary = await indexBag(src);
  if (summary.chunks.length > BAG_REVIEW_LIMITS.chunks) throw limited('Bag has too many chunks for preview');
  if (summary.declaredChunks != null && summary.declaredChunks !== summary.chunks.length) {
    throw fail('Incomplete bag chunk index');
  }
  const connections = new Map(summary.connections.map(c => [c.id, c]));
  const chunks = [], timelines = new Map();
  const add = (byChannel, conn, t, off, chunk) => {
    if (++totalEntries > BAG_REVIEW_LIMITS.indexEntries) throw limited('Bag has too many messages for preview');
    if (!byChannel.has(conn)) byChannel.set(conn, []);
    byChannel.get(conn).push({t: String(t), chunk, off});
  };

  for (const descriptor of [...summary.chunks].sort((a, b) => a.pos - b.pos)) {
    const chunkId = chunks.length;
    const frame = await readRecordFrame(src, descriptor.pos);
    if (!frame || frame.op !== OP.CHUNK) throw fail(`Missing chunk at ${descriptor.pos}`);
    const size = u32(frame.fields.size, 'chunk size');
    const compression = frame.fields.compression?.toString('ascii') || 'none';
    if (compression === 'none' && size !== frame.dataLength) throw fail('Uncompressed chunk size mismatch');
    const chunk = {pos: descriptor.pos, frame, size, compression, byChannel: new Map()};
    chunks.push(chunk);
    let offset = frame.next, missing = false, indexRecords = 0;
    const seenConnections = new Set(), seenOffsets = new Set();
    while (offset < src.size) {
      const next = await readRecordFrame(src, offset);
      if (!next) throw fail('Truncated record after bag chunk');
      if (next.op !== OP.INDEX_DATA) break;
      if (++indexRecords > BAG_REVIEW_LIMITS.indexEntries) throw limited('Too many per-chunk index records');
      if (u32(next.fields.ver, 'INDEX_DATA version') !== 1) throw fail('Unsupported INDEX_DATA version');
      const conn = u32(next.fields.conn, 'INDEX_DATA connection');
      const count = u32(next.fields.count, 'INDEX_DATA count');
      if (seenConnections.has(conn)) throw fail('Duplicate connection index in bag chunk');
      seenConnections.add(conn);
      if (count > 0 && next.dataLength === 0) {
        missing = true; // APP fixtures and some unfinished writers omit entries.
      } else {
        if (next.dataLength !== count * 12) throw fail('Truncated or invalid per-message INDEX_DATA');
        if (totalEntries + count > BAG_REVIEW_LIMITS.indexEntries) throw limited('Bag has too many messages for preview');
        // Each entry is u32 seconds | u32 nanoseconds | u32 chunk offset.
        for (let start = 0; start < next.dataLength; start += 65_532) {
          const data = await src.read(next.dataOffset + start, Math.min(65_532, next.dataLength - start));
          for (let p = 0; p < data.length; p += 12) {
            const off = data.readUInt32LE(p + 8);
            if (off + 8 > size || seenOffsets.has(off)) throw fail('Invalid or duplicate bag message offset');
            seenOffsets.add(off);
            add(chunk.byChannel, conn, timestamp(data.subarray(p, p + 8)), off, chunkId);
          }
        }
      }
      offset = next.next;
    }
    if (summary.via === 'trailing-index' && descriptor.conns.some(c => !seenConnections.has(c))) missing = true;
    if (missing || !indexRecords || !connections.size) {
      if (compression !== 'none') {
        throw fail('Per-message index missing in compressed bag chunk; bounded preview requires a reindexed bag', 'BAG_INDEX_REQUIRED');
      }
      for (const entries of chunk.byChannel.values()) totalEntries -= entries.length;
      chunk.byChannel.clear();
      // Read record headers only: even fallback never copies image payloads.
      const inner = {size, read: (o, n) => src.read(frame.dataOffset + o, n)};
      let p = 0;
      while (p < size) {
        if (++fallbackRecords > BAG_REVIEW_LIMITS.fallbackRecords) {
          throw limited('Per-message index missing; uncompressed header fallback exceeds its record budget');
        }
        const record = await readRecordFrame(inner, p);
        if (!record) throw fail('Truncated record in unindexed bag chunk');
        if (record.op === OP.MESSAGE_DATA) {
          add(chunk.byChannel, u32(record.fields.conn, 'message connection'), timestamp(record.fields.time), p, chunkId);
        } else if (record.op === OP.CONNECTION) {
          if (record.dataLength > 4 * 1024 * 1024) throw limited('Oversized bag connection metadata');
          const meta = parseHeaderFields(await inner.read(record.dataOffset, record.dataLength));
          const id = u32(record.fields.conn, 'connection id');
          if (!connections.has(id)) connections.set(id, {id,
            topic: (record.fields.topic || meta.topic || Buffer.alloc(0)).toString('utf8'),
            type: (meta.type || Buffer.from('?')).toString('utf8')});
        }
        p = record.next;
      }
    }
    for (const [conn, entries] of chunk.byChannel) {
      if (!connections.has(conn)) throw fail(`Bag message connection ${conn} has no schema`);
      entries.sort((a, b) => a.off - b.off);
      if (!timelines.has(conn)) timelines.set(conn, []);
      for (let ordinal = 0; ordinal < entries.length; ordinal++) {
        entries[ordinal].ordinal = ordinal;
        timelines.get(conn).push(entries[ordinal]);
      }
    }
  }

  // A partial trailing index must not quietly make a shorter recording.
  for (const topic of summary.topics) {
    const count = topic.connIds.reduce((n, id) => n + (timelines.get(id)?.length || 0), 0);
    if (topic.count && topic.count !== count) throw fail(`Incomplete message index for ${topic.topic}`);
  }
  const schemas = [], channels = [], schemaIds = new Map();
  for (const conn of [...connections.values()].sort((a, b) => a.id - b.id)) {
    if (!schemaIds.has(conn.type)) {
      const id = schemas.length + 1;
      schemaIds.set(conn.type, id);
      schemas.push({id, name: conn.type});
    }
    channels.push({id: conn.id, topic: conn.topic, schemaId: schemaIds.get(conn.type), messageEncoding: 'ros1'});
    if (!timelines.has(conn.id)) timelines.set(conn.id, []);
  }
  for (const entries of timelines.values()) entries.sort((a, b) => {
    const ta = BigInt(a.t), tb = BigInt(b.t);
    return ta < tb ? -1 : ta > tb ? 1 : a.chunk - b.chunk || a.off - b.off;
  });
  return {connections, chunks, timelines, public: {channels, schemas, timelines: [...timelines], chunkCount: chunks.length}};
}

async function loadChunk(owner, src, chunk) {
  let cached = chunkCache.get(chunk);
  if (cached) { touch(chunkCache, chunk, cached); return cached; }
  if (chunk.size > BAG_REVIEW_LIMITS.chunkBytes || chunk.frame.dataLength > BAG_REVIEW_LIMITS.chunkBytes) {
    throw limited('Bag chunk exceeds the 32 MiB preview limit');
  }
  // Reserve capacity before inflating, rather than retaining a full old cache
  // alongside the new chunk. Only one inflation runs at a time.
  while (chunkCache.size && (chunkCache.size >= BAG_REVIEW_LIMITS.cachedChunks || cachedBytes + chunk.size > BAG_REVIEW_LIMITS.cacheBytes)) {
    const oldest = chunkCache.keys().next().value;
    cachedBytes -= chunkCache.get(oldest).inflatedBytes;
    chunkCache.delete(oldest);
  }
  const result = await readChunkMessages(src, chunk.pos);
  if (result.inflatedBytes !== chunk.size) throw fail('Inflated bag chunk size differs from its header');
  const byChannel = new Map();
  for (const message of result.messages) {
    if (!byChannel.has(message.conn)) byChannel.set(message.conn, []);
    byChannel.get(message.conn).push(message);
  }
  for (const conn of new Set([...byChannel.keys(), ...chunk.byChannel.keys()])) {
    if ((byChannel.get(conn)?.length || 0) !== (chunk.byChannel.get(conn)?.length || 0)) {
      throw fail('Bag chunk messages disagree with the per-message index');
    }
  }
  cached = {owner, byChannel, inflatedBytes: result.inflatedBytes};
  chunkCache.set(chunk, cached);
  cachedBytes += result.inflatedBytes;
  return cached;
}

// The shared decoder keeps only K. Pose recovery also needs the distortion
// model and D, so it can use recorded intrinsics as fixed only when they are
// a plain pinhole (all D coefficients zero).
function cameraInfoDistortion(bytes) {
  const modelAt = stringEnd(bytes, 12) + 8, modelEnd = stringEnd(bytes, modelAt);
  const distortion_model = bytes.toString('utf8', modelAt + 4, modelEnd);
  if (modelEnd + 4 > bytes.length) throw fail('Truncated ROS camera distortion');
  const n = bytes.readUInt32LE(modelEnd);
  if (n > 16 || modelEnd + 4 + n * 8 > bytes.length) throw fail('Invalid ROS camera distortion length');
  const D = Array.from({length: n}, (_, i) => bytes.readDoubleLE(modelEnd + 4 + i * 8));
  return {distortion_model, D};
}

function stringEnd(bytes, offset) {
  if (offset + 4 > bytes.length) throw fail('Truncated ROS string');
  const end = offset + 4 + bytes.readUInt32LE(offset);
  if (end > bytes.length) throw fail('Truncated ROS string data');
  return end;
}
function metadata(type, bytes) {
  // Do not mislabel arbitrary ROS serialization as JSON or as a pose track.
  const out = {type, bytes: bytes.length, supported: false};
  if (bytes.length <= 64 * 1024 && /^\s*[\[{]/.test(bytes.toString('utf8', 0, 32))) {
    try { out.json = JSON.parse(bytes.toString('utf8')); } catch { /* binary ROS payload */ }
  }
  return out;
}
function decode(type, bytes) {
  const canonical = type.replace('/msg/', '/');
  // Same 56-byte raw Transform used by Flight's scan-viewer.decodeTransform.
  // Only pose topics are selected by the preview; static sensor tf is not SLAM.
  if (canonical === 'geometry_msgs/Transform') {
    if (bytes.length !== 56) throw fail('Invalid ROS Transform length');
    const values=Array.from({length:7},(_,i)=>bytes.readDoubleLE(i*8));
    if(!values.every(Number.isFinite)||Math.abs(Math.hypot(...values.slice(3))-1)>.02)throw fail('Invalid ROS pose quaternion or translation');
    const [tx,ty,tz,qx,qy,qz,qw]=values;
    return {type,tx,ty,tz,qx,qy,qz,qw};
  }
  if (canonical === 'sensor_msgs/Image') {
    const headerEnd = stringEnd(bytes, 12);
    const endianOffset = stringEnd(bytes, headerEnd + 8);
    if (endianOffset + 9 > bytes.length) throw fail('Truncated ROS image layout');
    const is_bigendian = bytes[endianOffset];
    if (is_bigendian > 1) throw fail('Invalid ROS image endian flag');
    const length = bytes.readUInt32LE(endianOffset + 5);
    // librealsense appends a depth scale after the declared image array.
    if (endianOffset + 9 + length > bytes.length) throw fail('Truncated ROS image pixels');
    const image = decodeRosImage(bytes);
    if (image.step * image.height > length) throw fail('Incomplete ROS image rows');
    return {type, width: image.width, height: image.height, encoding: image.encoding,
      step: image.step, is_bigendian, data: image.data.toString('base64')};
  }
  if (canonical === 'sensor_msgs/CompressedImage') {
    const dataOffset = stringEnd(bytes, stringEnd(bytes, 12));
    if (dataOffset + 4 > bytes.length || dataOffset + 4 + bytes.readUInt32LE(dataOffset) > bytes.length) {
      throw fail('Truncated ROS compressed image');
    }
    const image = decodeRosCompressedImage(bytes);
    const encoding = /compressedDepth/i.test(image.format) ? null : /jpe?g/i.test(image.format) ? 'jpeg' : /png/i.test(image.format) ? 'png' : null;
    if (!encoding) return {...metadata(type, bytes), format: image.format};
    // CompressedImage has no width/height on the wire; the bitmap decoder
    // discovers them. compressedDepth includes an extra header and is refused.
    return {type, encoding, format: image.format, compressed: true, data: image.data.toString('base64')};
  }
  if (canonical === 'sensor_msgs/CameraInfo') {
    const info = {...decodeRosCameraInfo(bytes), ...cameraInfoDistortion(bytes)};
    return {type, bytes: bytes.length, ...info, json: info};
  }
  return metadata(type, bytes);
}

/** JSON-safe exact message indexes. `chunk` is zero-based; `off` is within
 * its inflated record stream. `ordinal` is per connection in physical order. */
async function readBagIndex(file) {
  return serial(() => withFile(file, entry => structuredClone(entry.public)));
}

/** One decoded ROS1 message; image `data` stays base64 across the HTTP seam. */
async function readBagMessage(file, channel, index) {
  channel = integer(channel, 'bag channel');
  index = integer(index, 'bag message index');
  return serial(() => withFile(file, async (owner, src) => {
    const entry = owner.timelines.get(channel)?.[index];
    if (!entry) throw fail('No indexed bag message at this channel/frame', 'BAG_MESSAGE_MISSING', 404);
    const cached = await loadChunk(owner, src, owner.chunks[entry.chunk]);
    const message = cached.byChannel.get(channel)?.[entry.ordinal];
    const ns = BigInt(entry.t);
    // The shared reader rounds ROS times through Number. Compare in its own
    // arithmetic, but return the authoritative exact index clock in timeNs.
    const rounded = Number(ns / 1_000_000_000n) * 1e9 + Number(ns % 1_000_000_000n);
    if (!message || message.timeNs !== rounded) throw fail('Bag message timestamp disagrees with its index');
    return {timeMs: Number(ns / 1_000_000n) + Number(ns % 1_000_000n) / 1e6,
      timeNs: entry.t, decoded: decode(owner.connections.get(channel).type, message.data)};
  }));
}

/** std_msgs/Header stamp (ns string) of one indexed message whose type starts with a Header
 * (sensor_msgs/Image, CompressedImage, ...): seq u32, sec u32, nsec u32. null when absent. */
async function readBagHeaderStamp(file, channel, index) {
  channel = integer(channel, 'bag channel');
  index = integer(index, 'bag message index');
  return serial(() => withFile(file, async (owner, src) => {
    const entry = owner.timelines.get(channel)?.[index];
    if (!entry) throw fail('No indexed bag message at this channel/frame', 'BAG_MESSAGE_MISSING', 404);
    const cached = await loadChunk(owner, src, owner.chunks[entry.chunk]);
    const data = cached.byChannel.get(channel)?.[entry.ordinal]?.data;
    if (!data || data.length < 12) return null;
    const sec = data.readUInt32LE(4), nsec = data.readUInt32LE(8);
    return nsec < 1e9 ? String(BigInt(sec) * 1_000_000_000n + BigInt(nsec)) : null;
  }));
}

return {BAG_REVIEW_LIMITS, readBagIndex, readBagMessage, readBagHeaderStamp};
}
