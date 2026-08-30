// Minimal rosbag1 v2.0 reader — index first, decode lazily.
//
// Ported (not imported — it lives in another repo) from the flight UI's
// `scan-viewer.js` `parseBag()`, which is proven against real librealsense
// iPad `.bag` captures. Two deliberate departures from that port:
//
//  1. **The op codes are the spec's.** scan-viewer carries an OP table with
//     CHUNK_INFO=0x02 / MESSAGE_DATA=0x05 / CHUNK=0x06 and calls the result
//     "librealsense's non-standard flavour". The rosbag 2.0 spec actually
//     assigns 0x02=MessageData, 0x05=Chunk, 0x06=ChunkInfo — so those bags are
//     standard and that table was simply off by the two swapped slots. Its
//     field-presence heuristics quietly compensated. We use the spec numbers
//     and keep the heuristics only as a fallback for headers we cannot type.
//
//  2. **Nothing reads the whole file.** scan-viewer takes an ArrayBuffer,
//     which is fine for a 77 MB bag in a browser tab and is not fine for the
//     712 MB bag sitting in a real site's `inputs/`. Here a bag is a
//     random-access byte source: the topic list comes from the trailing index
//     (a few kB), and message bytes are only inflated for the one chunk that
//     holds a frame someone actually asked to see.
//
// Compression: `none` and `lz4` are decoded in-process; `bz2` is shelled out
// to the system `bzip2`. An unsupported codec is a visible refusal, never a
// silently short topic list.

import fs from "node:fs";
import { spawn } from "node:child_process";

export const ROSBAG_MAGIC = "#ROSBAG V2.0\n";

/** rosbag 2.0 record op codes, per the format spec. */
export const OP = {
  MESSAGE_DATA: 0x02,
  BAG_HEADER: 0x03,
  INDEX_DATA: 0x04,
  CHUNK: 0x05,
  CHUNK_INFO: 0x06,
  CONNECTION: 0x07,
};

/** A record header this large means we are not looking at a rosbag record. */
const MAX_HEADER_BYTES = 1 << 20;
/** Data blocks read whole during a walk (connections, index blocks). */
const MAX_INLINE_DATA_BYTES = 4 << 20;
/** One chunk we are willing to inflate for a preview frame. */
export const MAX_CHUNK_BYTES = 96 << 20;
/** Records visited before a sequential walk gives up on a malformed file. */
const MAX_WALK_RECORDS = 2_000_000;

// ---------------------------------------------------------------------------
// Byte sources
// ---------------------------------------------------------------------------

/** Random-access view of a bag file. Never holds more than one read. */
export function fileSource(filePath) {
  const size = fs.statSync(filePath).size;
  let fd = null;
  return {
    size,
    label: filePath,
    async read(offset, length) {
      if (length <= 0) return Buffer.alloc(0);
      if (offset < 0 || offset + length > size) {
        throw new Error(`bag read out of range: ${offset}+${length} of ${size}`);
      }
      if (fd == null) fd = fs.openSync(filePath, "r");
      const out = Buffer.alloc(length);
      let got = 0;
      while (got < length) {
        const n = fs.readSync(fd, out, got, length - got, offset + got);
        if (!n) break;
        got += n;
      }
      return got === length ? out : out.subarray(0, got);
    },
    close() {
      if (fd != null) fs.closeSync(fd);
      fd = null;
    },
  };
}

/** In-memory source — what the tests build fixtures against. */
export function bufferSource(buffer, label = "<buffer>") {
  const buf = Buffer.isBuffer(buffer) ? buffer : Buffer.from(buffer);
  return {
    size: buf.length,
    label,
    async read(offset, length) {
      if (offset < 0 || offset > buf.length) throw new Error(`bag read out of range: ${offset} of ${buf.length}`);
      return buf.subarray(offset, Math.min(buf.length, offset + length));
    },
    close() {},
  };
}

// ---------------------------------------------------------------------------
// Record plumbing
// ---------------------------------------------------------------------------

/** `[u32 len][key=value bytes]` repeated. Truncation stops the walk cleanly. */
export function parseHeaderFields(buf) {
  const out = {};
  let i = 0;
  while (i + 4 <= buf.length) {
    const n = buf.readUInt32LE(i);
    i += 4;
    if (n > buf.length - i) break;
    const kv = buf.subarray(i, i + n);
    i += n;
    const eq = kv.indexOf(0x3d);
    if (eq < 0) continue;
    out[kv.toString("utf8", 0, eq)] = kv.subarray(eq + 1);
  }
  return out;
}

const u32 = (b) => (b && b.length >= 4 ? b.readUInt32LE(0) : null);
/** rosbag `time` is `u32 sec | u32 nsec`; ns as a Number is exact to 2255. */
const rosTimeNs = (b) => (b && b.length >= 8 ? b.readUInt32LE(0) * 1e9 + b.readUInt32LE(4) : null);
const u64 = (b) => {
  if (!b || b.length < 8) return null;
  const value = b.readBigUInt64LE(0);
  if (value > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error(`implausible u64 ${value} in bag header`);
  return Number(value);
};
const opOf = (fields) => (fields.op && fields.op.length ? fields.op[0] : null);

/**
 * Read one record's frame at `offset` WITHOUT reading its data block.
 * Returns { fields, op, dataOffset, dataLength, next }.
 */
export async function readRecordFrame(src, offset) {
  const lead = await src.read(offset, 4);
  if (lead.length < 4) return null;
  const headerLength = lead.readUInt32LE(0);
  if (headerLength > MAX_HEADER_BYTES || offset + 4 + headerLength + 4 > src.size) return null;
  const header = await src.read(offset + 4, headerLength);
  if (header.length < headerLength) return null;
  const lenBuf = await src.read(offset + 4 + headerLength, 4);
  if (lenBuf.length < 4) return null;
  const dataLength = lenBuf.readUInt32LE(0);
  const dataOffset = offset + 4 + headerLength + 4;
  if (dataOffset + dataLength > src.size) return null;
  const fields = parseHeaderFields(header);
  return { fields, op: opOf(fields), dataOffset, dataLength, next: dataOffset + dataLength };
}

async function readRecordData(src, frame) {
  if (frame.dataLength > MAX_INLINE_DATA_BYTES) {
    throw new Error(`bag record data of ${frame.dataLength} bytes refused during index walk`);
  }
  return src.read(frame.dataOffset, frame.dataLength);
}

// ---------------------------------------------------------------------------
// Decompression
// ---------------------------------------------------------------------------

const LZ4_MAGIC_FRAME = 0x184d2204;

function lz4DecodeBlock(src, dst, dstStart) {
  let sp = 0;
  let dp = dstStart;
  while (sp < src.length) {
    const token = src[sp++];
    let litLen = token >> 4;
    if (litLen === 0xf) {
      let b;
      do {
        b = src[sp++];
        litLen += b;
      } while (b === 0xff);
    }
    for (let i = 0; i < litLen; i += 1) dst[dp++] = src[sp++];
    if (sp >= src.length) break;
    const matchOff = src[sp] | (src[sp + 1] << 8);
    sp += 2;
    let matchLen = token & 0xf;
    if (matchLen === 0xf) {
      let b;
      do {
        b = src[sp++];
        matchLen += b;
      } while (b === 0xff);
    }
    matchLen += 4;
    let mp = dp - matchOff;
    for (let i = 0; i < matchLen; i += 1) dst[dp++] = dst[mp++];
  }
  return dp - dstStart;
}

/** lz4 frame → raw bytes. Checksums are skipped; the file is ours. */
export function lz4DecompressFrame(src) {
  if (src.length < 7 || src.readUInt32LE(0) !== LZ4_MAGIC_FRAME) {
    throw new Error("lz4: not a frame (missing magic)");
  }
  let p = 4;
  const flg = src[p++];
  p += 1; // bd — block max size class, not enforced
  if (((flg >> 6) & 0x3) !== 1) throw new Error(`lz4: unsupported frame version ${(flg >> 6) & 0x3}`);
  const blockChecksum = (flg >> 4) & 1;
  if ((flg >> 3) & 1) p += 8; // content size
  p += 1; // header checksum
  const chunks = [];
  let total = 0;
  while (p + 4 <= src.length) {
    const raw = src.readUInt32LE(p);
    p += 4;
    if (raw === 0) break;
    const uncompressed = (raw & 0x80000000) >>> 31;
    const blockSize = raw & 0x7fffffff;
    if (p + blockSize > src.length) throw new Error("lz4: block extends past frame");
    const block = src.subarray(p, p + blockSize);
    p += blockSize;
    if (blockChecksum) p += 4;
    if (uncompressed) {
      chunks.push(block);
      total += blockSize;
    } else {
      const dst = Buffer.alloc(Math.max(blockSize * 16, 256 * 1024));
      const written = lz4DecodeBlock(block, dst, 0);
      chunks.push(dst.subarray(0, written));
      total += written;
    }
  }
  const out = Buffer.alloc(total);
  let off = 0;
  for (const c of chunks) {
    c.copy ? c.copy(out, off) : out.set(c, off);
    off += c.length;
  }
  return out;
}

/** bz2 through the system binary — Node has no bzip2 and JPEG-heavy bags use it. */
export function bz2Decompress(bytes) {
  return new Promise((resolve, reject) => {
    const child = spawn("bzip2", ["-dc"], { stdio: ["pipe", "pipe", "pipe"] });
    const out = [];
    const err = [];
    child.stdout.on("data", (d) => out.push(d));
    child.stderr.on("data", (d) => err.push(d));
    child.on("error", (error) =>
      reject(
        new Error(
          error.code === "ENOENT"
            ? "bag chunk is bz2 and no `bzip2` binary is on PATH — install bzip2 or re-record uncompressed"
            : `bzip2 failed: ${error.message}`
        )
      )
    );
    child.on("close", (code) => {
      if (code === 0) resolve(Buffer.concat(out));
      else reject(new Error(`bzip2 exited ${code}: ${Buffer.concat(err).toString().trim()}`));
    });
    child.stdin.on("error", () => {});
    child.stdin.end(bytes);
  });
}

async function inflateChunk(compression, bytes) {
  const codec = String(compression || "none");
  if (codec === "none") return bytes;
  if (codec === "lz4") return lz4DecompressFrame(bytes);
  if (codec === "bz2") return bz2Decompress(bytes);
  throw new Error(`bag chunk compression "${codec}" is not supported`);
}

// ---------------------------------------------------------------------------
// Index
// ---------------------------------------------------------------------------

function connectionFromRecord(fields, data) {
  const meta = parseHeaderFields(data);
  const id = u32(fields.conn ?? fields.conn_id);
  return {
    id,
    topic: (fields.topic ?? meta.topic ?? Buffer.alloc(0)).toString("utf8"),
    type: (meta.type ?? Buffer.from("?")).toString("utf8"),
    md5: meta.md5sum ? meta.md5sum.toString("utf8") : null,
  };
}

function chunkInfoFromRecord(fields, data) {
  const counts = new Map();
  for (let i = 0; i + 8 <= data.length; i += 8) {
    const conn = data.readUInt32LE(i);
    counts.set(conn, (counts.get(conn) || 0) + data.readUInt32LE(i + 4));
  }
  return {
    pos: u64(fields.chunk_pos),
    startTimeNs: rosTimeNs(fields.start_time),
    endTimeNs: rosTimeNs(fields.end_time),
    counts,
  };
}

/**
 * Topic list from the bag's trailing index — connections and chunk infos live
 * after `index_pos` in a section that is a few kilobytes even on a huge bag.
 * Returns null when the file has no usable index so the caller can walk.
 */
async function readTrailingIndex(src) {
  const magic = await src.read(0, ROSBAG_MAGIC.length);
  if (magic.toString("ascii") !== ROSBAG_MAGIC) {
    throw new Error(`not a rosbag (magic="${magic.toString("ascii").trim()}")`);
  }
  const header = await readRecordFrame(src, ROSBAG_MAGIC.length);
  if (!header || header.op !== OP.BAG_HEADER) return null;
  const indexPos = u64(header.fields.index_pos);
  if (!indexPos || indexPos >= src.size) return null;

  const connections = new Map();
  const chunks = [];
  let offset = indexPos;
  let visited = 0;
  while (offset < src.size && visited < MAX_WALK_RECORDS) {
    const frame = await readRecordFrame(src, offset);
    if (!frame) break;
    visited += 1;
    if (frame.op === OP.CONNECTION) {
      const conn = connectionFromRecord(frame.fields, await readRecordData(src, frame));
      if (conn.id != null && !connections.has(conn.id)) connections.set(conn.id, conn);
    } else if (frame.op === OP.CHUNK_INFO) {
      chunks.push(chunkInfoFromRecord(frame.fields, await readRecordData(src, frame)));
    }
    offset = frame.next;
  }
  if (!connections.size || !chunks.length) return null;
  return {
    connections,
    chunks,
    connCount: u32(header.fields.conn_count),
    chunkCount: u32(header.fields.chunk_count),
    via: "trailing-index",
  };
}

/**
 * Fallback for a bag whose index is missing or truncated: walk the record
 * frames from the front. Chunk payloads are skipped by offset, and per-topic
 * counts come from the uncompressed IndexData headers that follow each chunk,
 * so even a multi-gigabyte bag costs a few megabytes of reads.
 */
async function walkRecords(src) {
  const magic = await src.read(0, ROSBAG_MAGIC.length);
  if (magic.toString("ascii") !== ROSBAG_MAGIC) {
    throw new Error(`not a rosbag (magic="${magic.toString("ascii").trim()}")`);
  }
  const connections = new Map();
  const chunkPositions = [];
  const counts = new Map();
  let startTimeNs = null;
  let endTimeNs = null;
  let offset = ROSBAG_MAGIC.length;
  let visited = 0;
  while (offset < src.size && visited < MAX_WALK_RECORDS) {
    const frame = await readRecordFrame(src, offset);
    if (!frame) break;
    visited += 1;
    const looksLikeConnection = frame.fields.topic !== undefined && frame.fields.time === undefined;
    if (frame.op === OP.CONNECTION || (frame.op == null && looksLikeConnection)) {
      const conn = connectionFromRecord(frame.fields, await readRecordData(src, frame));
      if (conn.id != null && !connections.has(conn.id)) connections.set(conn.id, conn);
    } else if (frame.op === OP.CHUNK || (frame.op == null && frame.fields.compression !== undefined)) {
      chunkPositions.push(offset);
    } else if (frame.op === OP.INDEX_DATA) {
      const conn = u32(frame.fields.conn);
      const count = u32(frame.fields.count) || 0;
      if (conn != null) counts.set(conn, (counts.get(conn) || 0) + count);
    } else if (frame.op === OP.CHUNK_INFO) {
      const info = chunkInfoFromRecord(frame.fields, await readRecordData(src, frame));
      if (info.startTimeNs != null) startTimeNs = Math.min(startTimeNs ?? info.startTimeNs, info.startTimeNs);
      if (info.endTimeNs != null) endTimeNs = Math.max(endTimeNs ?? info.endTimeNs, info.endTimeNs);
    }
    offset = frame.next;
  }
  const chunks = chunkPositions.map((pos) => ({ pos, startTimeNs, endTimeNs, counts: new Map() }));
  // The walk knows totals per connection but not which chunk holds them; hand
  // the totals to the first chunk so `chunkFor()` still has somewhere to start.
  if (chunks.length) chunks[0].counts = counts;
  return { connections, chunks, connCount: connections.size, chunkCount: chunks.length, via: "sequential-walk" };
}

const IMAGE_TYPES = /^sensor_msgs\/(msg\/)?(Compressed)?Image$/;

/**
 * Image-ish, depth-ish, pose-ish — the same ladder the feeds UI colours by.
 *
 * The **type** decides, not the topic name. A librealsense bag carries
 * `/device_0/sensor_0/Depth_0/image/metadata` as `diagnostic_msgs/KeyValue`;
 * matching "depth" in the path would put a key/value stream in the depth lane
 * and then fail to decode it.
 */
export function classifyBagTopic(topic, type) {
  const t = String(topic || "").toLowerCase();
  const ty = String(type || "");
  if (/CameraInfo/.test(ty)) return "camera";
  if (IMAGE_TYPES.test(ty)) {
    if (/thermal/.test(t)) return "thermal";
    if (/depth/.test(t)) return "depth";
    return "color";
  }
  if (/Imu/.test(ty)) return "imu";
  if (/Transform|Pose|Odometry/.test(ty)) return "pose";
  if (ty && ty !== "?") return "data";
  // Type unknown (a truncated connection record): fall back to the name.
  if (/camera_info/.test(t)) return "camera";
  if (/thermal/.test(t)) return "thermal";
  if (/depth/.test(t)) return "depth";
  if (/color|rgb|infrared/.test(t)) return "color";
  if (/pose/.test(t)) return "pose";
  return "data";
}

/**
 * Index a bag: connections, per-topic message counts, time span, and where
 * each topic's first message lives. Reads the trailing index when there is
 * one and falls back to a header-only walk when there is not.
 */
export async function indexBag(source) {
  const src = typeof source === "string" ? fileSource(source) : source;
  const owned = typeof source === "string";
  try {
    let index = null;
    try {
      index = await readTrailingIndex(src);
    } catch (error) {
      if (/not a rosbag/.test(error.message)) throw error;
      index = null;
    }
    if (!index) index = await walkRecords(src);

    const perConn = new Map();
    let startTimeNs = null;
    let endTimeNs = null;
    for (const chunk of index.chunks) {
      if (chunk.startTimeNs != null) startTimeNs = Math.min(startTimeNs ?? chunk.startTimeNs, chunk.startTimeNs);
      if (chunk.endTimeNs != null) endTimeNs = Math.max(endTimeNs ?? chunk.endTimeNs, chunk.endTimeNs);
      for (const [conn, count] of chunk.counts) perConn.set(conn, (perConn.get(conn) || 0) + count);
    }
    const durationSec = startTimeNs != null && endTimeNs != null ? (endTimeNs - startTimeNs) / 1e9 : null;

    const byTopic = new Map();
    for (const conn of index.connections.values()) {
      const count = perConn.get(conn.id) || 0;
      const existing = byTopic.get(conn.topic);
      if (existing) {
        existing.count += count;
        existing.connIds.push(conn.id);
        continue;
      }
      byTopic.set(conn.topic, {
        topic: conn.topic,
        type: conn.type,
        kind: classifyBagTopic(conn.topic, conn.type),
        count,
        connIds: [conn.id],
      });
    }
    const topics = [...byTopic.values()]
      .map((entry) => ({
        ...entry,
        hz: durationSec && durationSec > 0 && entry.count > 1 ? Number((entry.count / durationSec).toFixed(2)) : null,
      }))
      .sort((a, b) => a.topic.localeCompare(b.topic));

    return {
      ok: true,
      format: "rosbag1",
      path: src.label,
      fileSize: src.size,
      via: index.via,
      connectionCount: index.connections.size,
      declaredConnections: index.connCount ?? null,
      chunkCount: index.chunks.length,
      declaredChunks: index.chunkCount ?? null,
      startTimeNs,
      endTimeNs,
      durationSec: durationSec != null ? Number(durationSec.toFixed(3)) : null,
      topics,
      connections: [...index.connections.values()],
      chunks: index.chunks.map((chunk) => ({
        pos: chunk.pos,
        startTimeNs: chunk.startTimeNs,
        conns: [...chunk.counts.keys()],
      })),
    };
  } finally {
    if (owned) src.close();
  }
}

// ---------------------------------------------------------------------------
// Lazy message reads
// ---------------------------------------------------------------------------

/** Inflate one chunk and return its messages. Connection records update `into`. */
export async function readChunkMessages(src, chunkPos, connections = null) {
  const frame = await readRecordFrame(src, chunkPos);
  if (!frame) throw new Error(`no record at chunk offset ${chunkPos}`);
  if (frame.dataLength > MAX_CHUNK_BYTES) {
    throw new Error(`bag chunk at ${chunkPos} is ${frame.dataLength} bytes — refusing to inflate`);
  }
  const compression = frame.fields.compression ? frame.fields.compression.toString("ascii") : "none";
  const raw = await src.read(frame.dataOffset, frame.dataLength);
  const inner = await inflateChunk(compression, raw);
  const messages = [];
  let p = 0;
  while (p + 4 <= inner.length) {
    const headerLength = inner.readUInt32LE(p);
    if (headerLength > MAX_HEADER_BYTES || p + 4 + headerLength + 4 > inner.length) break;
    p += 4;
    const fields = parseHeaderFields(inner.subarray(p, p + headerLength));
    p += headerLength;
    const dataLength = inner.readUInt32LE(p);
    p += 4;
    if (p + dataLength > inner.length) break;
    const data = inner.subarray(p, p + dataLength);
    p += dataLength;
    const op = opOf(fields);
    if (op === OP.CONNECTION || (op == null && fields.topic !== undefined && fields.time === undefined)) {
      const conn = connectionFromRecord(fields, data);
      if (connections && conn.id != null && !connections.has(conn.id)) connections.set(conn.id, conn);
    } else if (fields.conn !== undefined && fields.time !== undefined) {
      messages.push({ conn: u32(fields.conn), timeNs: rosTimeNs(fields.time), data });
    }
  }
  return { messages, compression, inflatedBytes: inner.length };
}

// ---------------------------------------------------------------------------
// ROS message decoders
// ---------------------------------------------------------------------------

function readRosString(buf, off) {
  const len = buf.readUInt32LE(off);
  return { value: buf.toString("utf8", off + 4, off + 4 + len), next: off + 4 + len };
}

/** `sensor_msgs/Image`. */
export function decodeRosImage(bytes) {
  let off = 4; // header.seq
  const sec = bytes.readUInt32LE(off);
  off += 4;
  const nsec = bytes.readUInt32LE(off);
  off += 4;
  off = readRosString(bytes, off).next; // frame_id
  const height = bytes.readUInt32LE(off);
  off += 4;
  const width = bytes.readUInt32LE(off);
  off += 4;
  const enc = readRosString(bytes, off);
  off = enc.next;
  off += 1; // is_bigendian
  const step = bytes.readUInt32LE(off);
  off += 4;
  const dataLen = bytes.readUInt32LE(off);
  off += 4;
  return {
    width,
    height,
    encoding: enc.value,
    step,
    timestampNs: sec * 1e9 + nsec,
    data: bytes.subarray(off, off + dataLen),
  };
}

/** `sensor_msgs/CompressedImage` — `format` is "jpeg"/"png"/"bgr8; jpeg…". */
export function decodeRosCompressedImage(bytes) {
  let off = 4;
  const sec = bytes.readUInt32LE(off);
  off += 4;
  const nsec = bytes.readUInt32LE(off);
  off += 4;
  off = readRosString(bytes, off).next;
  const format = readRosString(bytes, off);
  off = format.next;
  const dataLen = bytes.readUInt32LE(off);
  off += 4;
  return {
    format: format.value,
    timestampNs: sec * 1e9 + nsec,
    data: bytes.subarray(off, off + dataLen),
  };
}

/** `sensor_msgs/CameraInfo` — only width/height and the K intrinsics. */
export function decodeRosCameraInfo(bytes) {
  let off = 4 + 4 + 4;
  off = readRosString(bytes, off).next;
  const height = bytes.readUInt32LE(off);
  off += 4;
  const width = bytes.readUInt32LE(off);
  off += 4;
  off = readRosString(bytes, off).next; // distortion_model
  const dLen = bytes.readUInt32LE(off);
  off += 4 + dLen * 8;
  const K = [];
  for (let i = 0; i < 9; i += 1) {
    K.push(bytes.readDoubleLE(off));
    off += 8;
  }
  return { width, height, fx: K[0], fy: K[4], cx: K[2], cy: K[5] };
}

const CHANNELS = { rgb8: 3, bgr8: 3, rgba8: 4, bgra8: 4, "8UC4": 4, "8UC3": 3, mono8: 1, "8UC1": 1 };

/**
 * A decoded raw image → packed RGB, decimated to `maxWidth`.
 *
 * `step` is honoured rather than assumed from the width: librealsense pads
 * rows, and reading width*channels per row silently shears such a frame.
 * Returns null for an encoding we do not claim to understand — a caller that
 * gets null shows "no preview", never a wrong picture.
 */
export function rawImageToRgb(image, maxWidth = 320) {
  const { width, height, encoding, data } = image;
  if (!width || !height || !data?.length) return null;
  const chans = CHANNELS[encoding];
  const yuv = encoding === "yuv422" || encoding === "yuyv" || encoding === "yuv422_yuy2";
  if (!chans && !yuv) return null;
  const step = image.step && image.step >= width * (chans || 2) ? image.step : width * (chans || 2);
  const stride = Math.max(1, Math.ceil(width / maxWidth));
  const outW = Math.ceil(width / stride);
  const outH = Math.ceil(height / stride);
  const rgb = Buffer.alloc(outW * outH * 3);
  let d = 0;
  for (let y = 0; y < height; y += stride) {
    const row = y * step;
    for (let x = 0; x < width; x += stride) {
      let r = 0;
      let g = 0;
      let b = 0;
      if (yuv) {
        const pair = row + (x >> 1) * 4;
        const luma = data[pair + (x & 1 ? 2 : 0)];
        const cb = data[pair + 1] - 128;
        const cr = data[pair + 3] - 128;
        r = luma + 1.402 * cr;
        g = luma - 0.344136 * cb - 0.714136 * cr;
        b = luma + 1.772 * cb;
      } else {
        const p = row + x * chans;
        if (chans === 1) {
          r = g = b = data[p];
        } else if (encoding === "rgb8" || encoding === "8UC3") {
          r = data[p];
          g = data[p + 1];
          b = data[p + 2];
        } else if (encoding === "rgba8") {
          r = data[p];
          g = data[p + 1];
          b = data[p + 2];
        } else {
          b = data[p];
          g = data[p + 1];
          r = data[p + 2];
        }
      }
      rgb[d++] = r < 0 ? 0 : r > 255 ? 255 : r;
      rgb[d++] = g < 0 ? 0 : g > 255 ? 255 : g;
      rgb[d++] = b < 0 ? 0 : b > 255 ? 255 : b;
    }
  }
  return { width: outW, height: outH, rgb, sourceWidth: width, sourceHeight: height, encoding };
}

/** 16-bit depth → decimated u16-LE bytes, the shape the feeds painter reads. */
export function rawDepthToU16(image, maxWidth = 320) {
  const { width, height, data } = image;
  if (!width || !height || !data?.length) return null;
  const step = image.step && image.step >= width * 2 ? image.step : width * 2;
  const stride = Math.max(1, Math.ceil(width / maxWidth));
  const outW = Math.ceil(width / stride);
  const outH = Math.ceil(height / stride);
  const out = Buffer.alloc(outW * outH * 2);
  let d = 0;
  for (let y = 0; y < height; y += stride) {
    for (let x = 0; x < width; x += stride) {
      const p = y * step + x * 2;
      out[d++] = data[p];
      out[d++] = data[p + 1];
    }
  }
  return { width: outW, height: outH, data: out, sourceWidth: width, sourceHeight: height };
}

const DEPTH_ENCODINGS = new Set(["16UC1", "mono16", "z16"]);

/** One message body → a preview payload, or null when we cannot read it. */
export function previewFromMessage(type, bytes, maxWidth = 320) {
  const ty = String(type || "");
  if (/CompressedImage/.test(ty)) {
    const compressed = decodeRosCompressedImage(bytes);
    return {
      kind: "jpeg",
      format: compressed.format,
      jpeg: Buffer.from(compressed.data),
      timestampNs: compressed.timestampNs,
    };
  }
  if (IMAGE_TYPES.test(ty)) {
    const image = decodeRosImage(bytes);
    if (DEPTH_ENCODINGS.has(image.encoding)) {
      const depth = rawDepthToU16(image, maxWidth);
      return depth ? { kind: "depth", timestampNs: image.timestampNs, ...depth } : null;
    }
    const rgb = rawImageToRgb(image, maxWidth);
    return rgb ? { kind: "rgb", timestampNs: image.timestampNs, ...rgb } : null;
  }
  if (/CameraInfo/.test(ty)) return { kind: "camera", ...decodeRosCameraInfo(bytes) };
  return null;
}

/**
 * First previewable frame for each requested topic.
 *
 * Chunks are visited in file order and each is inflated at most once, so
 * asking for four topics that share a chunk costs one inflate — and a topic
 * whose first message never turns up inside `maxChunks` is reported as
 * `null` rather than driving a full-file scan.
 */
export async function firstFrames(source, { topics = null, maxWidth = 320, maxChunks = 6 } = {}) {
  const src = typeof source === "string" ? fileSource(source) : source;
  const owned = typeof source === "string";
  try {
    const index = await indexBag(src);
    const wanted = new Map();
    for (const entry of index.topics) {
      if (topics && !topics.includes(entry.topic)) continue;
      if (!["color", "depth", "thermal", "camera"].includes(entry.kind)) continue;
      for (const id of entry.connIds) wanted.set(id, entry);
    }
    const out = new Map();
    if (!wanted.size) return { index, frames: [] };

    const connections = new Map(index.connections.map((c) => [c.id, c]));
    const ordered = [...index.chunks].sort((a, b) => (a.pos ?? 0) - (b.pos ?? 0));
    let visited = 0;
    for (const chunk of ordered) {
      if (out.size >= wanted.size || visited >= maxChunks) break;
      if (chunk.pos == null) continue;
      visited += 1;
      let messages;
      try {
        ({ messages } = await readChunkMessages(src, chunk.pos, connections));
      } catch (error) {
        out.set(`__error_${chunk.pos}`, { error: error.message });
        continue;
      }
      for (const message of messages) {
        const entry = wanted.get(message.conn);
        if (!entry || out.has(entry.topic)) continue;
        const conn = connections.get(message.conn);
        try {
          const preview = previewFromMessage(conn?.type || entry.type, message.data, maxWidth);
          if (preview) out.set(entry.topic, { topic: entry.topic, kind: entry.kind, timeNs: message.timeNs, ...preview });
        } catch (error) {
          out.set(entry.topic, { topic: entry.topic, kind: entry.kind, error: error.message });
        }
      }
    }
    return {
      index,
      chunksRead: visited,
      frames: [...out.entries()]
        .filter(([key]) => !key.startsWith("__error_"))
        .map(([, value]) => value),
      errors: [...out.entries()].filter(([key]) => key.startsWith("__error_")).map(([, value]) => value.error),
    };
  } finally {
    if (owned) src.close();
  }
}

/** The wire shape the feeds UI consumes: base64 pixel payloads, capped. */
export function encodeFrameForWire(frame) {
  if (!frame) return null;
  const base = { topic: frame.topic, kind: frame.kind, timeNs: frame.timeNs ?? null };
  if (frame.error) return { ...base, error: frame.error };
  if (frame.kind === "jpeg" || frame.jpeg) {
    return { ...base, kind: "jpeg", format: frame.format || "jpeg", jpeg: frame.jpeg.toString("base64") };
  }
  if (frame.rgb) {
    return {
      ...base,
      kind: "rgb",
      width: frame.width,
      height: frame.height,
      sourceWidth: frame.sourceWidth,
      sourceHeight: frame.sourceHeight,
      encoding: frame.encoding,
      rgb: frame.rgb.toString("base64"),
    };
  }
  if (frame.kind === "depth" && frame.data) {
    return {
      ...base,
      width: frame.width,
      height: frame.height,
      sourceWidth: frame.sourceWidth,
      sourceHeight: frame.sourceHeight,
      data: frame.data.toString("base64"),
    };
  }
  if (frame.kind === "camera") {
    return { ...base, width: frame.width, height: frame.height, fx: frame.fx, fy: frame.fy, cx: frame.cx, cy: frame.cy };
  }
  return base;
}
