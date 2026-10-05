// Browser-only HTTP adapter. Kept free of Node imports so the same contract is
// directly testable in Node with a fetchImpl, without starting the server.

const nsToMs = ns => Number(ns / 1_000_000n) + Number(ns % 1_000_000n) / 1e6;

/**
 * One playhead needs one clock. librealsense bags record RELATIVE times
 * (first frame near 0 s) while an attached thermal.bin keeps host-epoch
 * stamps. When the server proved the relation from the bag's own
 * std_msgs/Header stamps ('epoch-via-header-stamps'), the sidecar channel is
 * moved onto the bag's record clock: t_bag = t_epoch - recordToEpochOffsetNs.
 * Colour/depth keep their recorded times untouched. Any other alignment mode
 * (already-epoch bag, no proof) returns no shift. Returns Map(channelId → BigInt ns).
 */
export function thermalClockShifts(index) {
  const shifts = new Map(), thermal = index?.thermal, alignment = thermal?.alignment;
  if (thermal?.state !== 'attached' || alignment?.mode !== 'epoch-via-header-stamps') return shifts;
  const offset = alignment.headerStamps?.recordToEpochOffsetNs;
  if (!/^-?\d+$/.test(String(offset ?? ''))) return shifts;
  for (const channel of index.channels || []) {
    if (channel?.thermal === true && (thermal.channelId == null || channel.id === thermal.channelId)) shifts.set(channel.id, BigInt(offset));
  }
  return shifts;
}

export class BagSource {
  static async open(item, {fetchImpl = fetch} = {}) {
    if (item?.id == null || String(item.id) === '') throw Error('A catalog item id is required for bag review');
    const source = new BagSource(item, fetchImpl);
    const index = await source._get('/api/bag/index');
    if (!Array.isArray(index.channels) || !Array.isArray(index.schemas) || !Array.isArray(index.timelines)
      || !Number.isSafeInteger(index.chunkCount) || index.chunkCount < 0) throw Error('Invalid bag index response');
    source.channels = new Map(index.channels.map(channel => [channel.id, channel]));
    source.schemas = new Map(index.schemas.map(schema => [schema.id, schema]));
    source.clockShifts = thermalClockShifts(index);
    source.chanTimeline = new Map(index.timelines.map(([channel, entries]) => {
      const shift = source.clockShifts.get(channel);
      return [channel, entries.map(entry => shift == null ? {...entry, t: BigInt(entry.t)}
        : {...entry, t: BigInt(entry.t) - shift, recordT: BigInt(entry.t)})];
    }));
    source.chunkCount = index.chunkCount;
    return source;
  }

  constructor(item, fetchImpl) {
    this.item = item;
    this.fetchImpl = fetchImpl;
    this.mode = 'bag';
    this.fileSize = item.bytes || 0;
    this.channels = new Map();
    this.schemas = new Map();
    this.chanTimeline = new Map();
    this.clockShifts = new Map();
    this.chunkCount = 0;
  }

  async _get(route, fields = {}) {
    const query = new URLSearchParams({id: String(this.item.id), ...fields});
    const response = await this.fetchImpl(`${route}?${query}`, {method: 'GET'});
    let data;
    try { data = await response.json(); }
    catch { throw Error(`Bag review returned an invalid response (HTTP ${response.status})`); }
    if (!response.ok || data?.ok === false || data?.error) {
      throw Error(typeof data?.error === 'string' ? data.error : data?.error?.message || `Bag review failed (HTTP ${response.status})`);
    }
    if (!data || typeof data !== 'object') throw Error('Invalid bag review response');
    return data;
  }

  async indexedMessage(channel, index) {
    if (!Number.isSafeInteger(channel) || !Number.isSafeInteger(index) || index < 0 || !this.chanTimeline.get(channel)?.[index]) {
      throw Error('No indexed bag message at this channel/frame');
    }
    const message = await this._get('/api/bag/message', {channel: String(channel), index: String(index)});
    if (!Number.isFinite(message.timeMs) || !message.decoded || typeof message.decoded !== 'object') {
      throw Error('Invalid bag message response');
    }
    const shift = this.clockShifts.get(channel);
    if (shift == null || !/^-?\d+$/.test(String(message.timeNs ?? ''))) return message;
    // Present the sidecar frame on the bag's record clock, like its timeline
    // entry; the recorded host-epoch stamp stays available as recordTimeNs.
    const ns = BigInt(message.timeNs) - shift;
    return {...message, timeNs: String(ns), timeMs: nsToMs(ns), recordTimeNs: String(message.timeNs)};
  }

  async recordingTrack() {
    return {origin: null, frames: [], count: 0, source: 'ROS bag preview · georeferenced track unavailable'};
  }
}
