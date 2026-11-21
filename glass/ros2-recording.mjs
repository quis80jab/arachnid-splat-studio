// ROS 2 recordings (ros2 bag → MCAP, CDR) on the server: a cached per-file summary (topics, /tf tree,
// odometry tracks + their camera convention, GPS / dead-reckoned reference, track comparison) and
// odometry → Studio pose-source MCAPs. Reads only the needed channels through mcap-sparse.mjs, so a
// 900 MB camera recording is never loaded or streamed whole.
//
// Odometry as a SLAM pose source (cuVSLAM, or any nav_msgs/Odometry):
//   • camera convention: decided per track, not assumed. Evidence, in order:
//       1. frame names — child_frame_id / /tf children ending in `_optical_frame` → optical;
//          `*_camera`, `base_link`, `odom`-style link frames → REP-103 body FLU (x fwd, y left, z up)
//       2. gravity — an IMU in the recording (sensor_msgs/Imu) rotated into the odometry world under
//          each hypothesis; the right axes give a constant world vector (gravityConventionTest).
//     Gravity decides when it is decisive (≥4× lower spread); otherwise the frame-name rule.
//   • camera↔body extrinsic: taken from /tf when the colour camera's optical frame is connected to
//     the odometry child frame; otherwise none is applied and that is reported (the poses are
//     the tracked camera's, which for a stereo cuVSLAM is the left IR imager).
//   • scale: stereo / stereo-inertial cuVSLAM is metric; written as metres, no fitted scale.
//   • output: camera→world in Studio's 'arkit' convention (ARKit camera axes, Y-up world), the same
//     layout RGB-D odometry writes, so the SLAM viewer's metric ('vio') path and the drift tools
//     (convention:'arkit') consume it unchanged. The origin moves to the camera-centre centroid
//     (pose-sanitize treats an exact (0,0,0) sample inside a moving track as a null pose).
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {openSparseMcap} from './mcap-sparse.mjs';
import {ros2Decoder, ros2View, isRos2Channel} from './ros2-cdr.js';
import {convertFluPose, gravityConventionTest, compareTracks, trackStats, quatToMat, matVec, OPTICAL_IN_FLU, transpose, matToQuat, matMul} from './ros2-odometry.js';
import {APP, openRecording} from './weave.mjs';
import {wgs84ToEnu} from './reused/geo-frame.js';

const require = createRequire(path.join(APP, 'package.json'));
const {McapWriter} = require('@mcap/core');
const {verifyMcap} = await import(pathToFileURL(path.join(APP, 'lib/assembler.mjs')));

export const ROS2_POSE_TOPIC = '/arachnid/pose_ros2odom';
const POSE_SCHEMA = 'arachnid.geometry.PoseStamped';
export const SUMMARY_VERSION = 4;
const canon = s => String(s || '').replace('/msg/', '/');

/** Is this MCAP a ROS 2 (CDR) recording? Cheap: summary only. */
export async function isRos2Mcap(file) {
  const m = await openSparseMcap(file);
  try { return [...m.channels.values()].some(c => { const s = m.schemas.get(c.schemaId); return isRos2Channel(s?.name, c.messageEncoding, s?.encoding); }); }
  finally { await m.close(); }
}

async function readTopic(m, channel, fn, {stride = 1} = {}) {
  const s = m.schemas.get(channel.schemaId), dec = ros2Decoder(s.name, s.data), out = [];
  for await (const msg of m.messages([channel.id], {stride})) out.push(fn(ros2View(s.name, dec(msg.data)), msg));
  return out;
}
const secOf = ns => Number(ns / 1000n) / 1e6;   // BigInt ns → seconds (µs exact)

/** Frame-name evidence for a frame id. */
export function frameNameConvention(frame) {
  const f = String(frame || '');
  if (/optical/i.test(f)) return {convention: 'optical', reason: `"${f}" is an *_optical_frame (REP-103 optical: x right, y down, z forward)`};
  if (f) return {convention: 'flu', reason: `"${f}" is a link / body frame (REP-103: x forward, y left, z up)`};
  return {convention: null, reason: 'no frame name'};
}

/** /tf + /tf_static edges (parent→child) with their latest transform. */
async function tfTree(m) {
  const edges = new Map();
  for (const ch of m.channels.values()) {
    if (canon(m.schemas.get(ch.schemaId)?.name) !== 'tf2_msgs/TFMessage') continue;
    const stride = 1;   // every message: a decimated /tf aliases with interleaved publishers
    await readTopic(m, ch, v => { for (const t of v.msg.transforms) { const k = `${t.header.frame_id}→${t.child_frame_id}`; const e = edges.get(k) || {parent: t.header.frame_id, child: t.child_frame_id, topic: ch.topic, count: 0}; e.count++; e.last = t.transform; edges.set(k, e); } }, {stride});
  }
  return [...edges.values()];
}
/** Fixed transform child-in-parent chain from `from` up to `to` when every link is static-like. */
function chainTransform(edges, from, to) {
  let R = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], t = [0, 0, 0], cur = from, guard = 0;
  while (cur !== to && guard++ < 16) {
    const e = edges.find(x => x.child === cur); if (!e) return null;
    const Rp = quatToMat([e.last.rotation.x, e.last.rotation.y, e.last.rotation.z, e.last.rotation.w]), tp = [e.last.translation.x, e.last.translation.y, e.last.translation.z];
    t = matVec(Rp, t).map((v, i) => v + tp[i]); R = matMul(Rp, R); cur = e.parent;
  }
  return cur === to ? {rotation: matToQuat(R), translation: t} : null;
}

/** Full analysis of a ROS 2 recording (pure function of the file; cache by file signature). */
export async function analyzeRos2Recording(file, {onProgress = () => {}} = {}) {
  const m = await openSparseMcap(file);
  try {
    const channels = [];
    for (const c of m.channels.values()) {
      const s = m.schemas.get(c.schemaId);
      channels.push({topic: c.topic, schema: s?.name || '', encoding: c.messageEncoding, count: (await m.timeline(c.id)).length, ros2: isRos2Channel(s?.name, c.messageEncoding, s?.encoding)});
    }
    const bySchema = name => [...m.channels.values()].filter(c => canon(m.schemas.get(c.schemaId)?.name) === name);
    onProgress({stage: 'Reading /tf'});
    const tf = await tfTree(m);
    // IMU for the gravity test (decimated to ~2000 samples).
    const imuCh = bySchema('sensor_msgs/Imu')[0];
    let imu = [], imuFrame = null;
    if (imuCh) {
      onProgress({stage: `Reading ${imuCh.topic}`});
      const n = (await m.timeline(imuCh.id)).length;
      imu = await readTopic(m, imuCh, (v, msg) => { imuFrame ??= v.frame_id; const a = v.msg.linear_acceleration; return {t: secOf(msg.logTime), a: [a.x, a.y, a.z]}; }, {stride: Math.max(1, Math.floor(n / 4000))});
    }
    const accelAt = t => { // 1 s mean around t
      let lo = 0, hi = imu.length; while (lo < hi) { const mid = (lo + hi) >> 1; if (imu[mid].t < t - .5) lo = mid + 1; else hi = mid; }
      const s = [0, 0, 0]; let k = 0; for (let i = lo; i < imu.length && imu[i].t <= t + .5; i++) { s[0] += imu[i].a[0]; s[1] += imu[i].a[1]; s[2] += imu[i].a[2]; k++; }
      return k ? s.map(v => v / k) : null;
    };
    const odometry = [];
    for (const ch of bySchema('nav_msgs/Odometry')) {
      onProgress({stage: `Reading ${ch.topic}`});
      let frame = null, child = null;
      const poses = await readTopic(m, ch, (v, msg) => { frame ??= v.frame_id; child ??= v.child_frame_id; return {t: secOf(msg.logTime), logTimeNs: msg.logTime.toString(), stampNs: v.stampNs, p: [v.translation.x, v.translation.y, v.translation.z], q: [v.rotation.x, v.rotation.y, v.rotation.z, v.rotation.w]}; });
      // The /tf child that mirrors this odometry (same parent, pose equal at the end) names the camera link.
      const run = ch.topic.split('/').filter(Boolean).at(-2) || '';
      const tfChild = tf.find(e => e.parent === frame && run && e.child.includes(run))?.child || null;
      const names = [frameNameConvention(child), tfChild ? frameNameConvention(tfChild) : null].filter(Boolean);
      const byName = names.find(n => n.convention === 'optical') || names.find(n => n.convention);
      let gravity = null;
      if (imu.length && poses.length > 10) {
        const samples = []; const step = Math.max(1, Math.floor(poses.length / 400));
        for (let i = 0; i < poses.length; i += step) { const a = accelAt(poses[i].t); if (a) samples.push({q: poses[i].q, accel: a}); }
        if (samples.length >= 10) gravity = gravityConventionTest(samples, {imuFrame: /optical/i.test(imuFrame || '') ? 'optical' : 'flu'});
      }
      const convention = gravity?.decisive ? gravity.winner : byName?.convention || 'flu';
      const evidence = [...names.map(n => n.reason), gravity ? `gravity (${imuCh.topic}, ${imuFrame}): spread ${gravity.flu.spread.toFixed(2)} m/s² as FLU vs ${gravity.optical.spread.toFixed(2)} m/s² as optical → ${gravity.winner}${gravity.decisive ? ' (decisive)' : ' (not decisive)'}; odometry world tilted ${gravity.worldTiltDeg.toFixed(1)}° from gravity (world = first camera pose)` : 'no IMU for a gravity check'];
      // Colour-camera extrinsic: only when /tf links an optical colour frame into the odometry child.
      const colorFrame = tf.find(e => /color.*optical|rgb.*optical/i.test(e.child))?.child || null;
      const ext = colorFrame && (tfChild || child) ? chainTransform(tf, colorFrame, tfChild || child) : null;
      const zeroStart = poses.findIndex(p => p.p.some(v => v !== 0));
      odometry.push({topic: ch.topic, run, frame, child, tfChild, convention, evidence, gravity, colorFrame, colorExtrinsic: ext,
        extrinsicNote: ext ? `colour optical frame ${colorFrame} composed from /tf` : `/tf has no link from a colour optical frame to ${tfChild || child} (only ${[...new Set(tf.map(e => `${e.parent}→${e.child}`))].join(', ') || 'no transforms'}); poses are the tracked camera's (${tfChild || child}), no colour-camera offset applied`,
        metric: true, scaleNote: 'stereo cuVSLAM: metric (stereo baseline), no scale fitted', leadingIdentity: Math.max(0, zeroStart),
        stats: trackStats(poses), poses});
    }
    // Reference: GPS fixes → ENU, else the ground-velocity dead-reckoned track.
    onProgress({stage: 'Reading GPS'});
    let reference = null, gpsNote = null;
    const gps = bySchema('sensor_msgs/NavSatFix')[0];
    if (gps) {
      const fixes = await readTopic(m, gps, (v, msg) => ({t: secOf(msg.logTime), fix: v.fix, lat: v.lat, lon: v.lon, alt: v.alt, status: v.status}));
      const ok = fixes.filter(f => f.fix);
      if (ok.length >= 3) { const o = [ok[0].lat, ok[0].lon, ok[0].alt]; reference = {label: `${gps.topic} (GPS → local ENU m)`, kind: 'gps', poses: ok.map(f => ({t: f.t, p: wgs84ToEnu(f.lat, f.lon, f.alt, o)})), origin: {lat: o[0], lon: o[1], alt: o[2]}}; }
      else gpsNote = `${gps.topic}: ${fixes.length} messages, ${ok.length} fixes (NavSatStatus ${[...new Set(fixes.map(f => f.status))].join('/')}, lat/lon ${fixes.every(f => !f.lat && !f.lon) ? 'all 0' : 'present'}) — no GPS comparison possible`;
    }
    if (!reference) {
      const vel = bySchema('geometry_msgs/Vector3Stamped').find(c => /velocity/i.test(c.topic));
      const hc = [...m.channels.values()].find(c => /height/i.test(c.topic) && /Float(32|64)$/.test(canon(m.schemas.get(c.schemaId)?.name)));
      if (vel) {
        let frame = null;
        const v = await readTopic(m, vel, (x, msg) => { frame ??= x.frame_id; return {t: secOf(msg.logTime), v: [x.vector.x, x.vector.y, x.vector.z]}; });
        const h = hc ? await readTopic(m, hc, (x, msg) => ({t: secOf(msg.logTime), h: x.msg.data})) : [];
        if (/enu/i.test(frame || '') && v.length > 2) {
          let p = [0, 0, 0], k = 0; const poses = [];
          for (let i = 0; i < v.length; i++) {
            if (i) { const dt = v[i].t - v[i - 1].t; if (dt > 0 && dt < 2) p = p.map((x, j) => x + v[i - 1].v[j] * dt); }
            while (k + 1 < h.length && h[k + 1].t <= v[i].t) k++;
            poses.push({t: v[i].t, p: [p[0], p[1], h.length ? h[k].h - h[0].h : p[2]]});
          }
          reference = {label: `dead-reckoned ${vel.topic} (${frame})${hc ? ` + ${hc.topic}` : ''} — NOT GPS; drifts with velocity bias`, kind: 'dead-reckoned', poses: poses.filter((_, i) => i % 2 === 0)};
        }
      }
    }
    // Vertical check: each track's gravity-up coordinate vs a height-above-takeoff topic (offset fitted).
    const heightCh = [...m.channels.values()].find(c => /height/i.test(c.topic) && /Float(32|64)$/.test(canon(m.schemas.get(c.schemaId)?.name)));
    if (heightCh) {
      const h = await readTopic(m, heightCh, (x, msg) => ({t: secOf(msg.logTime), h: x.msg.data}));
      for (const o of odometry) {
        const g = o.gravity?.[o.gravity.winner]?.meanWorldAccel; if (!g || o.gravity.winner !== 'flu') continue;
        const gn = Math.hypot(...g), up = g.map(v => v / gn), xs = [], ys = []; let k = 0;
        for (const p of o.poses.slice(o.leadingIdentity)) { while (k + 1 < h.length && h[k + 1].t <= p.t) k++; if (Math.abs(h[k].t - p.t) < .2) { xs.push(up[0] * p.p[0] + up[1] * p.p[1] + up[2] * p.p[2]); ys.push(h[k].h); } }
        if (xs.length < 10) continue;
        const mx = xs.reduce((a, b) => a + b) / xs.length, my = ys.reduce((a, b) => a + b) / ys.length;
        let sxy = 0, sxx = 0, syy = 0, se = 0; for (let i = 0; i < xs.length; i++) { sxy += (xs[i] - mx) * (ys[i] - my); sxx += (xs[i] - mx) ** 2; syy += (ys[i] - my) ** 2; se += ((xs[i] - mx) - (ys[i] - my)) ** 2; }
        o.vsHeight = {topic: heightCh.topic, pairs: xs.length, rmseM: Math.sqrt(se / xs.length), correlation: sxy / Math.sqrt(sxx * syy), slope: sxy / sxx, heightRangeM: Math.max(...ys) - Math.min(...ys), trackUpRangeM: Math.max(...xs) - Math.min(...xs)};
      }
    }
    onProgress({stage: 'Comparing tracks'});
    const tracks = Object.fromEntries(odometry.map(o => [o.topic, o.poses.slice(o.leadingIdentity)]));
    const comparison = odometry.length ? compareTracks(tracks, {reference}) : null;
    return {version: SUMMARY_VERSION, channels, tf: tf.map(({last, ...e}) => ({...e, last})), imu: imuCh ? {topic: imuCh.topic, frame: imuFrame, samples: imu.length} : null,
      odometry: odometry.map(({poses, ...o}) => ({...o, poseCount: poses.length})), gpsNote, reference: reference ? {label: reference.label, kind: reference.kind, origin: reference.origin || null, stats: trackStats(reference.poses)} : null,
      comparison, track: referenceTrack(reference, gpsNote), _tracks: tracks, _odometryPoses: Object.fromEntries(odometry.map(o => [o.topic, o.poses]))};
  } finally { await m.close(); }
}
/** Studio pose-map track ({frames:[{t, lat, lon, enu}]} or local) for the map pane. */
function referenceTrack(reference, gpsNote) {
  if (!reference) return {origin: null, frames: [], source: gpsNote || 'No GPS in this recording'};
  const step = Math.max(1, Math.floor(reference.poses.length / 3000));
  const frames = reference.poses.filter((_, i) => i % step === 0).map((p, i) => ({name: String(i), t: p.t, enu: p.p}));
  if (reference.kind === 'gps') {
    const o = reference.origin; const R = 6378137;
    for (const f of frames) { f.lat = o.lat + f.enu[1] / R * 180 / Math.PI; f.lon = o.lon + f.enu[0] / (R * Math.cos(o.lat * Math.PI / 180)) * 180 / Math.PI; }
    return {origin: o, frames, source: reference.label, altitudeModel: 'GNSS altitude relative to the first fix', count: frames.length};
  }
  return {origin: null, local: true, units: 'm', frames, deadReckoned: true, source: `${gpsNote ? gpsNote + ' · ' : ''}${reference.label}`, altitudeModel: 'Up = height above takeoff', count: frames.length};
}

/** Cached analysis (WORK/ros2-cache/<sig>.json + per-track pose JSON). */
export function createRos2Cache({workRoot, fileSignature, legacyFileSignature = null}) {
  const dir = path.join(workRoot, 'ros2-cache'); const inflight = new Map();
  const hashKey = (capture, signature) => createHash('sha256').update(JSON.stringify([SUMMARY_VERSION, capture.path, signature])).digest('hex').slice(0, 24);
  // Entries written before dev-free (v2) file signatures were keyed by the dev-prefixed
  // form; reuse one written this boot (same dev) rather than re-analysing the recording.
  const keyOf = capture => {
    const key = hashKey(capture, fileSignature(capture.path));
    if (!legacyFileSignature || fs.existsSync(path.join(dir, key + '.json'))) return key;
    const legacy = hashKey(capture, legacyFileSignature(capture.path));
    return fs.existsSync(path.join(dir, legacy + '.json')) && fs.existsSync(path.join(dir, legacy + '.poses.json')) ? legacy : key;
  };
  async function summary(capture, opts) {
    const key = keyOf(capture), file = path.join(dir, key + '.json');
    if (fs.existsSync(file)) return JSON.parse(fs.readFileSync(file, 'utf8'));
    if (inflight.has(key)) return inflight.get(key);
    const p = (async () => {
      const full = await analyzeRos2Recording(capture.path, opts);
      fs.mkdirSync(dir, {recursive: true});
      fs.writeFileSync(path.join(dir, key + '.poses.json'), JSON.stringify(full._odometryPoses));
      const {_tracks, _odometryPoses, ...pub} = full;
      fs.writeFileSync(file + '.part', JSON.stringify(pub)); fs.renameSync(file + '.part', file);
      return pub;
    })().finally(() => inflight.delete(key));
    inflight.set(key, p); return p;
  }
  async function poses(capture, topic) {
    await summary(capture);
    const all = JSON.parse(fs.readFileSync(path.join(dir, keyOf(capture) + '.poses.json'), 'utf8'));
    if (!all[topic]) throw Error(`${topic} is not a nav_msgs/Odometry topic in ${capture.name}`);
    return all[topic];
  }
  return {summary, poses, dir, keyOf};
}

/** Odometry poses (child axes `convention`) → verified Studio pose MCAP (arkit, metres, exact clocks). */
export async function writeOdometryPoseMcap(outFile, {poses, convention = 'flu', extrinsic = null, provenance = {}}) {
  const kept = poses.filter((p, i) => i === 0 || p.p.some(v => v !== 0) || p.q.slice(0, 3).some(v => v !== 0));
  if (kept.length < 2) throw Error('The odometry track has fewer than two poses');
  // Optical-convention children: re-express as FLU first so one conversion path serves both.
  const toFlu = p => convention === 'optical' ? {translation: p.p, rotation: matToQuat(matMul(quatToMat(p.q), transpose(OPTICAL_IN_FLU)))} : {translation: p.p, rotation: p.q};
  const ark = kept.map(p => convertFluPose(toFlu(p), 'arkit', {extrinsic}));
  const c = [0, 1, 2].map(k => ark.reduce((s, p) => s + p.translation[k], 0) / ark.length);
  fs.mkdirSync(path.dirname(outFile), {recursive: true});
  const temporary = outFile + '.part'; let fd = fs.openSync(temporary, 'w'), position = 0n;
  try {
    const writer = new McapWriter({writable: {position: () => position, write: async data => { let o = 0; while (o < data.length) { const n = fs.writeSync(fd, data, o, data.length - o, Number(position)); o += n; position += BigInt(n); } }},
      useStatistics: true, useChunks: true, useChunkIndex: true, useMessageIndex: true, useSummaryOffsets: true});
    await writer.start({profile: 'arachnid', library: 'splat-studio/ros2-odometry'});
    const schemaId = await writer.registerSchema({name: POSE_SCHEMA, encoding: 'jsonschema', data: Buffer.from(JSON.stringify({type: 'object', properties: {translation: {type: 'object'}, rotation: {type: 'object'}, frame_id: {type: 'string'}, scale_source: {type: 'string'}}}))});
    const channelId = await writer.registerChannel({topic: ROS2_POSE_TOPIC, schemaId, messageEncoding: 'json', metadata: new Map([
      ['pose_source', 'ros2-odometry'], ['scale_source', 'metric'], ['metric', 'true'],
      ['camera_convention', 'arkit (x right, y up, z back); camera->world'],
      ['world_frame', `${provenance.frame || 'odometry'} re-expressed Y-up (x=-y, y=z, z=-x); origin = centroid of camera centres`],
      ['source_topic', String(provenance.topic || '')], ['source_child_convention', convention]])});
    let seq = 0;
    for (const [i, p] of kept.entries()) {
      const [x, y, z] = ark[i].translation.map((v, k) => v - c[k]), [qx, qy, qz, qw] = ark[i].rotation, t = BigInt(p.logTimeNs);
      await writer.addMessage({channelId, sequence: seq++, logTime: t, publishTime: t, data: Buffer.from(JSON.stringify({
        frame_id: 'ros2_odometry', pose_source: 'ros2-odometry', scale_source: 'metric', metric: true, timestamp_ns: p.stampNs || p.logTimeNs,
        translation: {x, y, z}, rotation: {x: qx, y: qy, z: qz, w: qw}}))});
    }
    await writer.addMetadata({name: 'arachnid.pose_ros2odom.provenance', metadata: new Map(Object.entries({...provenance, centroidOffsetArkit: c, extrinsic}).map(([k, v]) => [k, typeof v === 'string' ? v : JSON.stringify(v)]))});
    await writer.end(); fs.closeSync(fd); fd = undefined;
    const verified = await verifyMcap(temporary, {expect: [{topic: ROS2_POSE_TOPIC, count: kept.length}]});
    if (!verified.ok) throw Error('Odometry pose MCAP verification failed: ' + verified.issues.join('; '));
    const opened = await openRecording(temporary); await opened.close();
    fs.renameSync(temporary, outFile);
    return {out: outFile, topic: ROS2_POSE_TOPIC, poses: kept.length, dropped: poses.length - kept.length};
  } finally { if (fd !== undefined) fs.closeSync(fd); fs.rmSync(temporary, {force: true}); }
}
