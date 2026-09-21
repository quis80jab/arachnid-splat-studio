import {decodeArachnidPayload} from './reader/scan-viewer.js';
import {wgs84ToEnu, enuToWgs84} from './reused/geo-frame.js';

export function decodeMessage(source, channel, message) {
  if (message.decoded) return message.decoded;
  const ch = source.channels.get(channel);
  return decodeArachnidPayload(source.schemas.get(ch.schemaId)?.name, ch.messageEncoding, message.data);
}

// Match chunk-local record order, never rounded timestamps (duplicates are valid).
export async function indexedMessage(source, channel, index) {
  if (source.indexedMessage) return source.indexedMessage(channel,index);
  const timeline = source.chanTimeline.get(channel) || [];
  const entry = timeline[index];
  if (!entry) throw Error('No indexed message at this frame');
  const ordinal = timeline.slice(0, index).filter(e => e.chunk === entry.chunk).length;
  const messages = (await source.chunkMessages(entry.chunk)).filter(m => m.conn === channel);
  if (!messages[ordinal]) throw Error('Indexed message is absent from its chunk');
  return messages[ordinal];
}

export function nearestFrame(frames, time, maxGap = Infinity) {
  if (!frames.length || !Number.isFinite(time)) return null;
  let best = null, gap = Infinity;
  for (const f of frames) {
    if (!Number.isFinite(f.t)) continue;
    const d = Math.abs(f.t - time);
    if (d < gap) { best = f; gap = d; }
  }
  return gap <= maxGap ? {frame: best, gap} : null;
}

export function timelineBounds(channelTimelines = []) {
  let start = Infinity, end = -Infinity;
  for (const timeline of channelTimelines) for (const entry of timeline || []) {
    const t = Number(entry?.t) / 1e9;
    if (!Number.isFinite(t)) continue;
    start = Math.min(start, t);
    end = Math.max(end, t);
  }
  return Number.isFinite(start) && Number.isFinite(end) ? { start, end, duration: Math.max(0, end - start) } : null;
}

export function nearestTimelineIndex(timeline, timeSec) {
  if (!timeline?.length || !Number.isFinite(timeSec)) return null;
  let lo = 0, hi = timeline.length - 1;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    const t = Number(timeline[mid].t) / 1e9;
    if (t < timeSec) lo = mid + 1;
    else hi = mid;
  }
  const candidates = [lo, Math.max(0, lo - 1)];
  let index = candidates[0], gap = Infinity;
  for (const candidate of candidates) {
    const t = Number(timeline[candidate].t) / 1e9;
    const d = Math.abs(t - timeSec);
    if (d < gap || (d === gap && candidate < index)) { index = candidate; gap = d; }
  }
  return { index, time: Number(timeline[index].t) / 1e9, gap };
}

export function telemetryTrack(samples) {
  const usable = samples.filter(s => Number.isFinite(s.data?.lat) && Number.isFinite(s.data?.lon));
  if (!usable.length) return {origin: null, frames: [], source: 'No GPS track in this recording'};
  const origin = {lat: usable[0].data.lat, lon: usable[0].data.lon, alt: 0};
  const baro0 = usable[0].data.baro;
  const frames = usable.map((s, index) => {
    const d = s.data;
    const height = Number.isFinite(d.alt) ? d.alt : Number.isFinite(d.baro) && Number.isFinite(baro0) ? d.baro - baro0 : 0;
    return {name: String(index), t: s.timeSec, lat: d.lat, lon: d.lon, alt: height,
      enu: wgs84ToEnu(d.lat, d.lon, height, [origin.lat, origin.lon, origin.alt])};
  }).sort((a,b) => a.t-b.t);
  return {origin, frames, source: 'MCAP · SRT GPS', altitudeModel: 'relative to the first fix', count: frames.length};
}

export async function recordingTrack(source) {
  const telemetry = [...source.channels].find(([,c]) => /telemetry/.test(c.topic));
  const pose = [...source.channels].find(([,c]) => /pose_refined/.test(c.topic))||[...source.channels].find(([,c]) => /pose/.test(c.topic));
  const relay = [...source.channels].find(([,c]) => /relay_info/.test(c.topic));
  if (telemetry) {
    const samples = [];
    const tl = source.chanTimeline.get(telemetry[0]) || [];
    for (let i=0; i<tl.length; i++) {
      const m = await indexedMessage(source, telemetry[0], i);
      samples.push({timeSec: m.timeMs/1000, data: decodeMessage(source, telemetry[0], m)});
    }
    const track = telemetryTrack(samples);
    if (track.frames.length) return track;
  }
  // ENU poses require a recorded geodetic origin; a zero quaternion is never GPS.
  let info;
  if (relay) info = decodeMessage(source, relay[0], await indexedMessage(source, relay[0], 0));
  if (pose && (!Number.isFinite(info?.t0_gps?.lat) || !Number.isFinite(info?.t0_gps?.lon))) {
    const frames=[];let unscaled=false;
    const isArkit=/arkit/i.test(pose[1].topic);
    for(let i=0;i<(source.chanTimeline.get(pose[0])||[]).length;i++) {
      const m=await indexedMessage(source,pose[0],i),d=decodeMessage(source,pose[0],m),p=d.translation;
      if(!p||![p.x,p.y,p.z].every(Number.isFinite))continue;
      const r=d.rotation,orientation=r&&[r.x,r.y,r.z,r.w].every(Number.isFinite)?[r.x,r.y,r.z,r.w]:null;
      unscaled ||= d.scale_source==='none';frames.push({name:String(i),t:m.timeMs/1000,enu:isArkit?[p.x,-p.z,p.y]:[p.x,p.y,p.z],arkitOrientation:isArkit?orientation:null,q:!isArkit?orientation:null});
    }
    const stationary=frames.length>0&&frames.every(f=>f.enu.every((v,i)=>Math.abs(v-frames[0].enu[i])<1e-6));
    return {origin:null,local:true,units:unscaled?'model units':'m',frames,stationary,source:unscaled?'COLMAP · recovered camera poses':isArkit?'ARKit · local tracking frame':'Local pose frame',altitudeModel:unscaled?'Relative reconstruction · scale and GPS are unanchored':stationary?'Fixed recorded position · orientation changes · no GPS anchor':'No GPS anchor · positions in metres from the capture origin',count:frames.length};
  }
  if (!pose) {
    return {origin: null, frames: [], source: 'No georeferenced pose track in this recording'};
  }
  const origin = {lat: info.t0_gps.lat, lon: info.t0_gps.lon, alt: 0};
  const frames = [];
  for (let i=0; i<(source.chanTimeline.get(pose[0])||[]).length; i++) {
    const m = await indexedMessage(source, pose[0], i);
    const d = decodeMessage(source, pose[0], m), p=d.translation;
    if (!p || ![p.x,p.y,p.z].every(Number.isFinite)) continue;
    const enu=[p.x,p.y,p.z], llh=enuToWgs84(enu,[origin.lat,origin.lon,origin.alt]);
    frames.push({name:String(i),t:m.timeMs/1000,enu,...llh});
  }
  return {origin,frames,source:'MCAP · ENU poses',altitudeModel:'relative to the first fix',count:frames.length};
}

export function savedPair(summary, index, model, confidence) {
  const frame=summary?.frames?.[index];
  if (!frame) return null;
  // Outputs belong to the run's actual model and confidence, not a new selection.
  const matches = model === summary.model?.name && Math.abs(confidence - summary.params?.conf) < 1e-6;
  return {frame, pre:frame.image, post:matches?frame.overlay:null,
    reason: matches ? null : 'No result for these model settings'};
}
