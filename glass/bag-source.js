// Browser-only HTTP adapter. Kept free of Node imports so the same contract is
// directly testable in Node with a fetchImpl, without starting the server.
export class BagSource {
  static async open(item, {fetchImpl = fetch} = {}) {
    if (item?.id == null || String(item.id) === '') throw Error('A catalog item id is required for bag review');
    const source = new BagSource(item, fetchImpl);
    const index = await source._get('/api/bag/index');
    if (!Array.isArray(index.channels) || !Array.isArray(index.schemas) || !Array.isArray(index.timelines)
      || !Number.isSafeInteger(index.chunkCount) || index.chunkCount < 0) throw Error('Invalid bag index response');
    source.channels = new Map(index.channels.map(channel => [channel.id, channel]));
    source.schemas = new Map(index.schemas.map(schema => [schema.id, schema]));
    source.chanTimeline = new Map(index.timelines.map(([channel, entries]) => [channel, entries.map(entry => ({...entry, t: BigInt(entry.t)}))]));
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
    return message;
  }

  async recordingTrack() {
    return {origin: null, frames: [], count: 0, source: 'ROS bag preview · georeferenced track unavailable'};
  }
}
