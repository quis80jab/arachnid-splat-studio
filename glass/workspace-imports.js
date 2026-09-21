// Import lifecycle is independent of navigation. Every recording owns its nodes;
// a slow download must never replace a newer selection or resurrect a reset graph.
export function topicEntriesForView(source) {
  const rank=([id,channel])=>{
    if (!source.chanTimeline.get(id)?.length) return 7;
    const schema=source.schemas?.get(channel.schemaId)?.name||'';
    const image=/(?:^|[\/.:])(?:CompressedImage|Image|ColorFrame|DepthImage)$/.test(schema)
      || /^\/(?:.*\/)?(?:color|rgb|depth|thermal)(?:\/image)?$/i.test(channel.topic);
    if(image)return /depth/i.test(channel.topic)?1:/color|rgb/i.test(channel.topic)?0:2;
    if(/pose|telemetry/i.test(channel.topic))return 3;
    if(/CameraInfo/.test(schema)||/camera_info/i.test(channel.topic))return 4;
    return 5;
  };
  return [...source.channels].sort((a,b)=>rank(a)-rank(b));
}

export function createWorkspaceImports({keyOf,create,resolve,decode,ready,failed,focus,remove}) {
  const records = new Map();
  let intent = 0;
  const live = record => records.get(record.key) === record;
  async function add(item, {topic = null} = {}) {
    const key = keyOf(item), selection = ++intent;
    let record = records.get(key);
    if (!record) {
      record = {key,item,state:'loading',controller:new AbortController()};
      records.set(key,record);
      create(record);
      record.promise = (async () => {
        try {
          record.item = await resolve(item,record.controller.signal);
          if (!live(record)) return;
          record.source = await decode(record.item,record.controller.signal);
          if (!live(record)) return;
          if (!record.source?.channels?.size) throw Error('No topics found in this recording');
          if (![...record.source.chanTimeline.values()].some(timeline => timeline.length)) throw Error('No indexed messages found in this recording');
          await ready(record);
          if (live(record)) record.state = 'ready';
        } catch (error) {
          if (!live(record)) return;
          record.state = 'error'; record.error = error;
          failed(record,error);
        }
      })();
    }
    await record.promise;
    if (live(record) && selection === intent && record.state === 'ready') focus(record,topic);
    return record;
  }
  function discard(record) {
    if (!live(record)) return;
    records.delete(record.key);
    record.controller.abort();
    remove(record);
  }
  return {add,discard,records,clear(){++intent;for(const record of [...records.values()])discard(record)}};
}
