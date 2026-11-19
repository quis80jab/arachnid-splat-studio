import {decodeArachnidPayload} from './reader/scan-viewer.js';
import {wgs84ToEnu, enuToWgs84} from './reused/geo-frame.js';
import {isRos2Channel, decodeRos2Message} from './ros2-cdr.js';

export function decodeMessage(source, channel, message) {
  if (message.decoded) return message.decoded;
  const ch = source.channels.get(channel), sch = source.schemas.get(ch.schemaId), schema = sch?.name;
  if (ch.messageEncoding === 'ros1') return decodeRos1Preview(schema, message.data);
  // ROS 2 recordings (ros2 bag / Foxglove): CDR decoded from the channel's own ros2msg schema.
  if (isRos2Channel(schema, ch.messageEncoding, sch?.encoding)) return decodeRos2Message(sch, message.data);
  return decodeArachnidPayload(schema, ch.messageEncoding, message.data);
}

// ros1-encoded MCAP channels (rosbag topics staged by the weaver keep their ROS
// serialization). Images preview; every other ROS type shows metadata only.
function rosString(view, offset) {
  if (offset + 4 > view.byteLength) throw Error('Truncated ROS string');
  const length = view.getUint32(offset, true), end = offset + 4 + length;
  if (end > view.byteLength) throw Error('Truncated ROS string data');
  return {value: new TextDecoder().decode(new Uint8Array(view.buffer, view.byteOffset + offset + 4, length)), next: end};
}
export function decodeRos1Preview(type = '', bytes) {
  const data = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes || []);
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength), canonical = String(type).replace('/msg/', '/');
  if (!['sensor_msgs/Image', 'sensor_msgs/CompressedImage'].includes(canonical)) return {type, bytes: data.byteLength, supported: false};
  if (data.byteLength < 16) throw Error('Truncated ROS image header');
  let offset = rosString(view, 12).next; // std_msgs/Header: seq, stamp, frame_id
  if (canonical === 'sensor_msgs/CompressedImage') {
    const format = rosString(view, offset); offset = format.next;
    const length = view.getUint32(offset, true);
    if (offset + 4 + length > data.byteLength) throw Error('Truncated ROS compressed image');
    const encoding = /compressedDepth/i.test(format.value) ? null : /jpe?g/i.test(format.value) ? 'jpeg' : /png/i.test(format.value) ? 'png' : null;
    if (!encoding) return {type, bytes: data.byteLength, supported: false, format: format.value};
    return {type, encoding, format: format.value, compressed: true, data: data.subarray(offset + 4, offset + 4 + length)};
  }
  const height = view.getUint32(offset, true), width = view.getUint32(offset + 4, true);
  const encoding = rosString(view, offset + 8); offset = encoding.next;
  if (offset + 9 > data.byteLength) throw Error('Truncated ROS image layout');
  const is_bigendian = view.getUint8(offset), step = view.getUint32(offset + 1, true), length = view.getUint32(offset + 5, true);
  if (is_bigendian > 1 || offset + 9 + length > data.byteLength || step * height > length) throw Error('Truncated or invalid ROS image pixels');
  return {type, width, height, encoding: encoding.value, step, is_bigendian, data: data.subarray(offset + 9, offset + 9 + length)};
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

/**
 * Real-time playback on the recording clock. `anchorSec` is the playhead when
 * Play started and `elapsedSec` the wall time since; the shown frame is the
 * last one recorded at or before the playhead, so every topic advances at the
 * capture rate however long a frame takes to fetch/decode (slow frames are
 * skipped, never slowed down). Returns the next index (never behind `index`),
 * the playhead, whether the timeline ended, and how long until the next frame.
 */
export function playbackStep(timeline, index, anchorSec, elapsedSec) {
  if (!timeline?.length || !Number.isFinite(anchorSec) || !Number.isFinite(elapsedSec)) return null;
  const sec = i => Number(timeline[i].t) / 1e9, last = timeline.length - 1;
  const current = Math.max(0, Math.min(Number.isSafeInteger(index) ? index : 0, last));
  const playhead = anchorSec + Math.max(0, elapsedSec);
  let lo = current, hi = last;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (sec(mid) <= playhead) lo = mid; else hi = mid - 1;
  }
  const done = lo >= last;
  return {index: lo, playheadSec: done ? sec(last) : playhead, done,
    waitMs: done ? 0 : Math.max(0, (sec(lo + 1) - playhead) * 1000)};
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

const schemaOf = (source, c) => String(source.schemas?.get(c.schemaId)?.name || '').replace('/msg/', '/');
/** sensor_msgs/NavSatFix samples → a georeferenced track (fixes only: status ≥ 0, not 0/0). */
export function navSatTrack(samples, topic = 'NavSatFix') {
  const fixes = samples.filter(s => s.data?.fix);
  if (!fixes.length) return {origin: null, frames: [], source: `${topic} · no GPS fix in ${samples.length} messages (NavSatStatus ${[...new Set(samples.map(s => s.data?.status))].join('/')})`, noFix: true, count: 0};
  const track = telemetryTrack(fixes.map(s => ({timeSec: s.timeSec, data: {lat: s.data.lat, lon: s.data.lon, alt: s.data.alt - fixes[0].data.alt}})));
  return {...track, source: `${topic} · ROS 2 NavSatFix`, altitudeModel: 'GNSS altitude relative to the first fix'};
}
/** Ground-frame velocity (geometry_msgs/Vector3Stamped in an *enu frame) integrated to a local ENU
 *  track, with an optional height topic for Up. A dead-reckoned stand-in when GPS has no fix. */
export function velocityTrack(samples, heights = [], label = 'velocity') {
  if (samples.length < 2) return {origin: null, frames: [], source: 'No velocity samples'};
  let p = [0, 0, 0], h = 0; const frames = [];
  const heightAt = t => { if (!heights.length) return null; while (h + 1 < heights.length && heights[h + 1].timeSec <= t) h++; return heights[h].value - heights[0].value; };
  for (let i = 0; i < samples.length; i++) {
    if (i) { const dt = samples[i].timeSec - samples[i - 1].timeSec, v = samples[i - 1].v; if (dt > 0 && dt < 2) p = [p[0] + v[0] * dt, p[1] + v[1] * dt, p[2] + v[2] * dt]; }
    const up = heightAt(samples[i].timeSec);
    frames.push({name: String(i), t: samples[i].timeSec, enu: [p[0], p[1], up ?? p[2]]});
  }
  return {origin: null, local: true, units: 'm', frames, deadReckoned: true, source: `Dead-reckoned from ${label} (no GPS fix)`,
    altitudeModel: heights.length ? 'Up = height above takeoff' : 'Up = integrated vertical velocity', count: frames.length};
}
async function readAll(source, channel, fn, {stride = 1} = {}) {
  const tl = source.chanTimeline.get(channel) || [], out = [];
  for (let i = 0; i < tl.length; i += stride) { const m = await indexedMessage(source, channel, i); out.push(fn(decodeMessage(source, channel, m), m)); }
  return out;
}
/** ROS 2 GPS: NavSatFix fixes, else the dead-reckoned ground velocity track. Null when neither exists. */
export async function ros2GpsTrack(source) {
  const chans = [...source.channels];
  const gps = chans.find(([, c]) => schemaOf(source, c) === 'sensor_msgs/NavSatFix' && (source.chanTimeline.get(c.id ?? 0)?.length ?? 1));
  let noFix = null;
  if (gps) {
    const samples = await readAll(source, gps[0], (d, m) => ({timeSec: m.timeMs / 1000, data: d}), {stride: Math.max(1, Math.floor((source.chanTimeline.get(gps[0])?.length || 0) / 4000))});
    const track = navSatTrack(samples, gps[1].topic);
    if (track.frames.length) return track;
    noFix = track.source;
  }
  const vel = chans.find(([, c]) => schemaOf(source, c) === 'geometry_msgs/Vector3Stamped' && /velocity/i.test(c.topic));
  if (vel) {
    const first = decodeMessage(source, vel[0], await indexedMessage(source, vel[0], 0));
    if (/enu/i.test(first.frame_id || '')) {
      const n = source.chanTimeline.get(vel[0])?.length || 0, stride = Math.max(1, Math.floor(n / 4000));
      const samples = await readAll(source, vel[0], (d, m) => ({timeSec: m.timeMs / 1000, v: [d.vector.x, d.vector.y, d.vector.z]}), {stride});
      const hc = chans.find(([, c]) => /height/i.test(c.topic) && /Float(32|64)$/.test(schemaOf(source, c)));
      const heights = hc ? await readAll(source, hc[0], (d, m) => ({timeSec: m.timeMs / 1000, value: d.msg.data}), {stride: Math.max(1, Math.floor((source.chanTimeline.get(hc[0])?.length || 0) / 4000))}) : [];
      const track = velocityTrack(samples, heights, `${vel[1].topic} (${first.frame_id})${hc ? ' + ' + hc[1].topic : ''}`);
      if (noFix) track.source = `${noFix} · ${track.source}`;
      return track;
    }
  }
  return noFix ? {origin: null, frames: [], source: noFix} : null;
}

export async function recordingTrack(source) {
  const ros2 = [...source.channels].some(([, c]) => /^(sensor_msgs\/NavSatFix|geometry_msgs\/Vector3Stamped)$/.test(schemaOf(source, c)));
  if (ros2) { const t = await ros2GpsTrack(source); if (t) return t; }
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
    // Translation exactly 0 in every sample = a null / rotation-only track (e.g. a relayed ARKit orientation), not a fixed position.
    const nullTrack=stationary&&frames[0].enu.every(v=>v===0);
    return {origin:null,local:true,units:unscaled?'model units':'m',frames,stationary,source:unscaled?'COLMAP · recovered camera poses':isArkit?'ARKit · local tracking frame':'Local pose frame',altitudeModel:unscaled?'Relative reconstruction · scale and GPS are unanchored':nullTrack?'Null position track · translation is 0 in every sample · orientation only':stationary?'Fixed recorded position · orientation changes · no GPS anchor':'No GPS anchor · positions in metres from the capture origin',count:frames.length};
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
