// Sparse, index-driven MCAP topic reader for the server (Node). Reads the summary + MessageIndex
// records, then only the bytes of the wanted channels' messages — never the whole recording:
//   • uncompressed chunks: each Message record is read in place (positional reads at
//     chunk records-start + MessageIndex offset), so reading a 10 Hz topic out of a 910 MB
//     camera recording touches a few MB;
//   • compressed chunks (zstd / lz4): the chunk is inflated once (small LRU) and sliced.
// Clocks are exact u64 BigInts (log_time / publish_time); nothing is rounded through a double.
import fs from 'node:fs';
import {decompress as zstdDecompress} from './reader/vendor/fzstd.js';
import {lz4DecompressFrame} from './reader/scan-viewer.js';

const MAGIC = Buffer.from([0x89, 0x4d, 0x43, 0x41, 0x50, 0x30, 0x0d, 0x0a]);
const OP = {FOOTER: 0x02, SCHEMA: 0x03, CHANNEL: 0x04, MESSAGE: 0x05, CHUNK: 0x06, MESSAGE_INDEX: 0x07, CHUNK_INDEX: 0x08, STATISTICS: 0x0b};

class Cursor {
  constructor(buf, pos = 0) { this.b = buf; this.p = pos; }
  u8() { return this.b[this.p++]; }
  u16() { const v = this.b.readUInt16LE(this.p); this.p += 2; return v; }
  u32() { const v = this.b.readUInt32LE(this.p); this.p += 4; return v; }
  u64() { const v = this.b.readBigUInt64LE(this.p); this.p += 8; return v; }
  str() { const n = this.u32(); const s = this.b.toString('utf8', this.p, this.p + n); this.p += n; return s; }
  bytes32() { const n = this.u32(); const s = this.b.subarray(this.p, this.p + n); this.p += n; return s; }
  map() { const n = this.u32(), end = this.p + n, m = new Map(); while (this.p < end) m.set(this.str(), this.str()); return m; }
}
function walk(buf, cb) {
  let p = 0;
  while (p + 9 <= buf.length) {
    const op = buf[p], len = Number(buf.readBigUInt64LE(p + 1));
    if (p + 9 + len > buf.length) break;
    cb(op, buf.subarray(p + 9, p + 9 + len));
    p += 9 + len;
  }
}

/** Open a chunked + indexed MCAP. Returns {schemas, channels, chunks, timeline(channelId), read(...), close}. */
export async function openSparseMcap(file) {
  const fh = await fs.promises.open(file, 'r');
  const read = async (pos, len) => {
    const b = Buffer.alloc(len); const {bytesRead} = await fh.read(b, 0, len, Number(pos));
    if (bytesRead !== len) throw Error(`MCAP ended early at byte ${pos}`);
    return b;
  };
  try {
    const size = (await fh.stat()).size;
    if (size < 8 + 29 + 8) throw Error('Not an MCAP (too small)');
    const tail = await read(size - 8 - 29, 29 + 8);
    if (!tail.subarray(29).equals(MAGIC) || tail[0] !== OP.FOOTER) throw Error('No MCAP footer (truncated or not an MCAP)');
    const summaryStart = tail.readBigUInt64LE(9);
    if (!summaryStart) throw Error('MCAP has no summary section; re-index it (mcap recover) before importing');
    const summary = await read(summaryStart, size - 8 - 29 - Number(summaryStart));
    const schemas = new Map(), channels = new Map(), chunks = [];
    walk(summary, (op, body) => {
      const c = new Cursor(body);
      if (op === OP.SCHEMA) { const id = c.u16(); schemas.set(id, {id, name: c.str(), encoding: c.str(), data: Buffer.from(c.bytes32())}); }
      else if (op === OP.CHANNEL) { const id = c.u16(), schemaId = c.u16(); channels.set(id, {id, schemaId, topic: c.str(), messageEncoding: c.str(), metadata: c.map()}); }
      else if (op === OP.CHUNK_INDEX) {
        const start = c.u64(), end = c.u64(), offset = c.u64(), length = c.u64(), miLen = c.u32(), miEnd = c.p + miLen, mi = new Map();
        while (c.p < miEnd) { const ch = c.u16(); mi.set(ch, c.u64()); }
        c.p = miEnd;
        chunks.push({start, end, offset, length, messageIndexOffsets: mi, messageIndexLength: c.u64(), compression: c.str(), compressedSize: c.u64(), uncompressedSize: c.u64()});
      }
    });
    if (!chunks.length) throw Error('MCAP summary has no chunk index (unchunked recording)');
    chunks.sort((a, b) => (a.offset < b.offset ? -1 : 1));
    const timelines = new Map();   // channelId -> [{t: BigInt, chunk, off: BigInt}]
    const recordsStart = new Map(); // chunk idx -> absolute byte of the first inner record (uncompressed only)
    const indexFor = async channelId => {
      if (timelines.has(channelId)) return timelines.get(channelId);
      const out = [];
      for (const [ci, ch] of chunks.entries()) {
        const off = ch.messageIndexOffsets.get(channelId);
        if (off == null) continue;
        const head = await read(off, 9 + 6);
        if (head[0] !== OP.MESSAGE_INDEX) throw Error(`Bad MessageIndex at ${off}`);
        const body = await read(off + 9n, Number(head.readBigUInt64LE(1)));
        const c = new Cursor(body); c.u16(); const n = c.u32(), end = c.p + n;
        while (c.p < end) out.push({t: c.u64(), chunk: ci, off: c.u64()});
      }
      out.sort((a, b) => (a.t < b.t ? -1 : a.t > b.t ? 1 : a.chunk - b.chunk || (a.off < b.off ? -1 : 1)));
      timelines.set(channelId, out);
      return out;
    };
    const inflated = new Map();
    const chunkRecords = async ci => {
      if (inflated.has(ci)) return inflated.get(ci);
      const ch = chunks[ci], raw = await read(ch.offset, Number(ch.length));
      const c = new Cursor(raw, 9); c.u64(); c.u64(); c.u64(); c.u32();
      const compression = c.str(), len = Number(c.u64()), body = raw.subarray(c.p, c.p + len);
      const data = !compression ? body : compression === 'zstd' ? Buffer.from(zstdDecompress(body)) : compression === 'lz4' ? Buffer.from(lz4DecompressFrame(body)) : null;
      if (!data) throw Error(`Unsupported MCAP chunk compression ${compression}`);
      inflated.set(ci, data); if (inflated.size > 4) inflated.delete(inflated.keys().next().value);
      return data;
    };
    const startOf = async ci => {
      if (recordsStart.has(ci)) return recordsStart.get(ci);
      const ch = chunks[ci], head = await read(ch.offset, 9 + 8 + 8 + 8 + 4 + 4);
      const clen = head.readUInt32LE(9 + 28), pos = ch.offset + BigInt(9 + 28 + 4 + clen + 8);
      recordsStart.set(ci, pos); return pos;
    };
    const parseMessage = body => { const c = new Cursor(body); const channelId = c.u16(), sequence = c.u32(), logTime = c.u64(), publishTime = c.u64(); return {channelId, sequence, logTime, publishTime, data: body.subarray(c.p)}; };
    /** Message at one index entry → {channelId, logTime, publishTime, data}. */
    const message = async e => {
      const ch = chunks[e.chunk];
      if (!ch.compression) {
        const at = (await startOf(e.chunk)) + e.off, head = await read(at, 9);
        if (head[0] !== OP.MESSAGE) throw Error(`Bad Message record at ${at}`);
        return parseMessage(await read(at + 9n, Number(head.readBigUInt64LE(1))));
      }
      const recs = await chunkRecords(e.chunk), p = Number(e.off);
      if (recs[p] !== OP.MESSAGE) throw Error('Bad Message record in compressed chunk');
      return parseMessage(recs.subarray(p + 9, p + 9 + Number(recs.readBigUInt64LE(p + 1))));
    };
    /** Async iterate every message of `channelIds` in log-time order (exact u64 clocks). */
    async function* messages(channelIds, {stride = 1} = {}) {
      const all = [];
      for (const id of channelIds) for (const [i, e] of (await indexFor(id)).entries()) if (i % stride === 0) all.push(e);
      all.sort((a, b) => (a.t < b.t ? -1 : a.t > b.t ? 1 : 0));
      for (const e of all) yield await message(e);
    }
    return {file, size, schemas, channels, chunks, timeline: indexFor, message, messages,
      channelByTopic: topic => [...channels.values()].find(c => c.topic === topic) || null,
      close: () => fh.close()};
  } catch (e) { await fh.close(); throw e; }
}
