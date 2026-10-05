// Thermal sidecar for the web build: the ATH1 `thermal.bin` that sits next to a rig
// `scan.bag` in the same S3 scan folder. Same wire contract as the Mac backend
// (glass/thermal-sidecar.mjs): /api/bag/index gains a synthetic /thermal/image
// channel (id >= 1e6, `thermal: true`) plus `index.thermal` with the clock
// alignment, and /api/bag/message on that channel returns the JPEG frame.
// glass/bag-source.js then moves the channel onto the bag record clock with
// alignment.headerStamps.recordToEpochOffsetNs ('epoch-via-header-stamps').
//
// The sidecar is attached automatically (it comes from the same scan folder the
// user opened). It is fetched once (bounded to 512 MiB), parsed and kept in memory.

export const THERMAL_TOPIC = '/thermal/image';
export const THERMAL_SCHEMA = 'arachnid.sensor.ThermalImage';
const LIMITS = {fileBytes: 512 * 1024 ** 2, frameBytes: 4 * 1024 ** 2, epochMinMs: 1e12, epochMaxMs: 1e13};
const FORMAT = {container: 'ATH1', record: '[f64 t_ms epoch LE][u32 len LE][JPEG]', radiometric: false,
  sensor: 'AMPBANK M256 LWIR 256×192 via Jetson v4l2 → nvjpegenc'};

function ath1ClockNs(tMs) {
  if (!Number.isFinite(tMs) || tMs < LIMITS.epochMinMs || tMs >= LIMITS.epochMaxMs) throw Error('ATH1 timestamp is not a plausible epoch millisecond clock');
  const whole = Math.floor(tMs);
  return BigInt(whole) * 1_000_000n + BigInt(Math.round((tMs - whole) * 1e6));
}

/** JPEG SOFn dimensions. */
function jpegSize(b) {
  let p = 2;
  while (p + 9 < b.length) {
    if (b[p] !== 0xff) { p++; continue; }
    const marker = b[p + 1], len = (b[p + 2] << 8) | b[p + 3];
    if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker)) return {height: (b[p + 5] << 8) | b[p + 6], width: (b[p + 7] << 8) | b[p + 8]};
    p += 2 + len;
  }
  throw Error('JPEG has no SOF marker');
}

/** Parse a whole ATH1 buffer (Uint8Array). Tolerates only a truncated final record. */
export function parseAth1(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.length < 4 || String.fromCharCode(...bytes.subarray(0, 4)) !== 'ATH1') throw Error('Not an ATH1 thermal sidecar (missing "ATH1" magic)');
  const frames = []; let offset = 4, truncatedTail = null, previous = null, width = 0, height = 0;
  while (offset < bytes.length) {
    if (offset + 12 > bytes.length) { truncatedTail = {offset, declared: null, available: bytes.length - offset}; break; }
    const tMs = view.getFloat64(offset, true), length = view.getUint32(offset + 8, true), start = offset + 12;
    if (start + length > bytes.length) { truncatedTail = {offset, declared: length, available: bytes.length - start}; break; }
    if (length < 4 || length > LIMITS.frameBytes) throw Error(`ATH1 record ${frames.length} has an implausible JPEG length ${length}`);
    const jpeg = bytes.subarray(start, start + length);
    if (!(jpeg[0] === 0xff && jpeg[1] === 0xd8 && jpeg[length - 2] === 0xff && jpeg[length - 1] === 0xd9)) throw Error(`ATH1 record ${frames.length} is not an SOI/EOI framed JPEG`);
    const dims = jpegSize(jpeg);
    if (!width) ({width, height} = dims); else if (dims.width !== width || dims.height !== height) throw Error('ATH1 frames change geometry mid-file');
    const ns = ath1ClockNs(tMs);
    if (previous !== null && ns < previous) throw Error(`ATH1 timestamps go backwards at record ${frames.length}`);
    previous = ns;
    frames.push({index: frames.length, tMs, ns: String(ns), offset: start, length, width: dims.width, height: dims.height});
    offset = start + length;
  }
  if (!frames.length) throw Error('ATH1 sidecar contains no complete frames');
  return {frames, width, height, truncatedTail, bytes: bytes.length};
}

function bagBounds(index) {
  let start = null, end = null;
  for (const [, entries] of index.timelines) for (const e of entries) { const t = BigInt(e.t); if (start === null || t < start) start = t; if (end === null || t > end) end = t; }
  return {start, end};
}

/** Same modes and fields as glass/thermal-sidecar.mjs thermalAlignment. */
export function thermalAlignment(index, d, headerStamps = null) {
  const {start, end} = bagBounds(index), first = BigInt(d.firstNs), last = BigInt(d.lastNs), epochMin = BigInt(LIMITS.epochMinMs) * 1_000_000n;
  if (start === null) return {mode: 'epoch', note: 'Bag has no indexed messages to compare against; thermal keeps its recorded epoch clock', thermalStartNs: d.firstNs, thermalEndNs: d.lastNs};
  const overlap = (a0, a1, b0, b1) => (a1 < b1 ? a1 : b1) - (a0 > b0 ? a0 : b0), overlapNs = overlap(first, last, start, end);
  const base = {bagStartNs: String(start), bagEndNs: String(end), thermalStartNs: d.firstNs, thermalEndNs: d.lastNs, offsetStartSec: Number(first - start) / 1e9, overlapSec: Math.max(0, Number(overlapNs) / 1e9)};
  if (start >= epochMin) return {...base, mode: 'epoch', overlaps: overlapNs > 0n, note: 'Both clocks are the rig host epoch; timestamps are used as recorded'};
  if (headerStamps && BigInt(headerStamps.firstNs) >= epochMin) {
    const h0 = BigInt(headerStamps.firstNs), h1 = BigInt(headerStamps.lastNs), shared = overlap(first, last, h0, h1);
    return {...base, mode: 'epoch-via-header-stamps', overlaps: shared > 0n, headerStamps: {...headerStamps, recordToEpochOffsetNs: String(h0 - BigInt(headerStamps.firstRecordNs))},
      thermalStartVsFirstFrameSec: Number(first - h0) / 1e9, overlapSec: Math.max(0, Number(shared) / 1e9),
      note: `Bag record times are relative, but its ${headerStamps.topic} std_msgs/Header stamps are host epoch like the sidecar; thermal ${shared > 0n ? 'overlaps' : 'does not overlap'} that range`};
  }
  return {...base, mode: 'disjoint-clocks', overlaps: false, note: 'Bag record times are not an epoch clock; the thermal sidecar keeps its own host-epoch stamps'};
}

const b64 = bytes => { let s = ''; for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000)); return btoa(s); };

/** createThermal({rangeFetch, readRange, headerStamp(record, channelId, ordinal) -> ns string|null}) */
export function createThermal({rangeFetch, readRange, headerStamp}) {
  const loaded = new Map(); // record.id -> Promise<{bytes, parsed, s3Id} | null>
  const stamps = new Map(); // record.id -> Promise<headerStamps|null>

  const sidecarId = record => record.provider === 's3' && /\.bag$/i.test(record.s3Id || '') ? record.s3Id.replace(/\/[^/]+$/, '/thermal.bin') : null;
  function load(record) {
    if (!loaded.has(record.id)) {
      const p = (async () => {
        const id = sidecarId(record); if (!id) return null;
        let head; try { head = await readRange(id, 0, 3); } catch { return null; } // no sidecar in this scan folder
        if (head.total > LIMITS.fileBytes) throw Error('Thermal sidecar exceeds the bounded size');
        const response = await rangeFetch(id, null);
        if (!response.ok) throw Error(`Thermal sidecar download returned HTTP ${response.status}`);
        const bytes = new Uint8Array(await response.arrayBuffer());
        const parsed = parseAth1(bytes);
        return {bytes, parsed, s3Id: id, firstNs: parsed.frames[0].ns, lastNs: parsed.frames.at(-1).ns};
      })();
      loaded.set(record.id, p); p.catch(() => loaded.delete(record.id));
    }
    return loaded.get(record.id);
  }
  async function stampsFor(record, index) {
    if (!stamps.has(record.id)) {
      const p = (async () => {
        const types = new Map(index.schemas.map(s => [s.id, s.name])), timelines = new Map(index.timelines);
        const channel = index.channels.find(c => !c.thermal && /^sensor_msgs\/(msg\/)?(Image|CompressedImage)$/.test(types.get(c.schemaId) || '') && timelines.get(c.id)?.length);
        if (!channel) return null;
        const entries = timelines.get(channel.id);
        const firstNs = await headerStamp(record, channel.id, 0), lastNs = await headerStamp(record, channel.id, entries.length - 1);
        return firstNs != null && lastNs != null ? {topic: channel.topic, firstNs, lastNs, firstRecordNs: entries[0].t, lastRecordNs: entries.at(-1).t, frames: entries.length} : null;
      })();
      stamps.set(record.id, p); p.catch(() => stamps.delete(record.id));
    }
    return stamps.get(record.id);
  }

  /** {index (extended), thermal (status)} like withThermalChannelAligned. */
  async function extend(record, index) {
    let side = null, error = null;
    try { side = await load(record); } catch (e) { error = e.message; }
    if (!side) return {index, thermal: {state: error ? 'error' : 'absent', topic: THERMAL_TOPIC, candidate: null, webBuild: true, ...(error ? {error} : {})}};
    const used = new Set(index.channels.map(c => c.id)); let channelId = 1_000_000; while (used.has(channelId)) channelId++;
    const schemaId = Math.max(0, ...index.schemas.map(s => s.id)) + 1, {parsed} = side;
    let alignment = thermalAlignment(index, side);
    if (alignment.mode === 'disjoint-clocks') { let hs = null; try { hs = await stampsFor(record, index); } catch {} alignment = thermalAlignment(index, side, hs); }
    const thermal = {state: 'attached', topic: THERMAL_TOPIC, channelId, schema: THERMAL_SCHEMA, frames: parsed.frames.length, width: parsed.width, height: parsed.height,
      firstNs: side.firstNs, lastNs: side.lastNs, spanSec: Number(BigInt(side.lastNs) - BigInt(side.firstNs)) / 1e9, alignment, format: FORMAT,
      truncatedTail: parsed.truncatedTail, sidecar: {name: 'thermal.bin', bytes: parsed.bytes, provenance: {provider: 's3', sourceId: side.s3Id}}, candidate: null};
    const extended = {...index, schemas: [...index.schemas, {id: schemaId, name: THERMAL_SCHEMA}],
      channels: [...index.channels, {id: channelId, topic: THERMAL_TOPIC, schemaId, messageEncoding: 'ath1', thermal: true}],
      timelines: [...index.timelines, [channelId, parsed.frames.map(f => ({t: f.ns, chunk: -1, off: f.offset, ordinal: f.index}))]], thermal};
    return {index: extended, thermal};
  }

  /** /api/bag/message for the synthetic channel, or null when `channel` is not it. */
  async function message(record, index, channel, ordinal) {
    if (!index.channels.some(c => c.id === channel && c.thermal === true)) return null;
    const side = await load(record), frame = side?.parsed.frames[ordinal];
    if (!frame) throw Object.assign(Error('No thermal frame at this index'), {statusCode: 404});
    const ns = BigInt(frame.ns);
    return {timeMs: Number(ns / 1_000_000n) + Number(ns % 1_000_000n) / 1e6, timeNs: frame.ns,
      decoded: {type: THERMAL_SCHEMA, encoding: 'jpeg', format: 'jpeg', compressed: true, width: frame.width, height: frame.height,
        data: b64(side.bytes.subarray(frame.offset, frame.offset + frame.length)),
        thermal: {radiometric: false, source: 'ATH1 thermal sidecar', sensor: FORMAT.sensor, tMs: frame.tMs, frame: frame.index, frames: side.parsed.frames.length}}};
  }
  return {extend, message};
}
