// One shared rosbag → MCAP conversion for every Studio feature that reads MCAP only (RGB-D
// odometry, the SLAM drift / refine / optimise feeds, recorded-pose tracks for the metric dataset,
// existing-pose preparation …). Instead of a bag reader per tool, a .bag capture is converted ONCE
// per file signature into an MCAP in the SAME encodings the Studio's own recordings use, so every
// existing Node and Python MCAP reader works unchanged:
//
//   colour   sensor_msgs/Image bgr8|rgb8|bgra8|rgba8|8UC3|8UC4  → arachnid.sensor.ColorImage (cdr)
//            sensor_msgs/CompressedImage jpeg                    → arachnid.sensor.ColorImage (cdr, jpeg)
//            mono8 / png                                         → arachnid.sensor.ColorImage (json)
//   depth    sensor_msgs/Image mono16|16UC1|z16                  → arachnid.sensor.DepthImage (cdr, depth_scale_m)
//            sensor_msgs/Image 32FC1 metres                      → DepthImage, quantised to millimetres
//   calib    sensor_msgs/CameraInfo  → arachnid.sensor.CameraInfo (json) at `<image topic>/camera_info`
//   pose     geometry_msgs/Transform (a track, not a static extrinsic) | PoseStamped |
//            PoseWithCovarianceStamped | TransformStamped | nav_msgs/Odometry
//                                    → arachnid.geometry.PoseStamped (json)
//   imu      sensor_msgs/Imu         → arachnid.sensor.Imu (json; orientation kept when recorded)
//
// Clocks: every message keeps the bag's own exact u64 record time as MCAP logTime AND publishTime
// (what the Studio's other bag paths do — recovery-inputs, model-node weave); the message header
// stamp, when the type has one, is carried exactly in the payload's timestamp_ns. Nothing is retimed.
//
// Depth scale comes from the recording, never a guess: the iPad software-device's per-frame
// depth_units (4 bytes after the image array), librealsense's `<sensor>/option/Depth_Units/value`,
// or REP-118 (16UC1 = millimetres) for plain ROS camera topics. A depth topic without one is NOT
// converted and the manifest says why.
//
// Registration: colour and depth are never declared registered without evidence. A depth stream
// is registered to a colour stream when both carry identical recorded pinhole calibration (the iPad
// sceneDepth grid) — and, when they share a librealsense extrinsic group, an identity depth→colour
// transform. Otherwise, when the bag records what rig_bag_sample.registerDepth needs (shared tf
// group, Depth_Units, supported distortion), an extra depth topic registered onto the colour camera
// is written (`<depth topic>/aligned_to_color`, colour intrinsics + colour frame_id), with the method
// in its channel metadata. The manifest's `registration` list is what consumers check before using
// a colour/depth pair as RGB-D.
import fs from 'node:fs';
import path from 'node:path';
import {createHash, randomUUID} from 'node:crypto';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {APP, openRecording} from './weave.mjs';
import {sameFileSignature} from './server-history.mjs';
import {exactMessages, rosTimeExact, cameraInfo as rosCameraInfo, decodeTransform, depthToColor, registerDepth} from './tools/rig_bag_sample.mjs';

const ros = await import(pathToFileURL(path.join(APP, 'lib/rosbag.mjs')));
const require = createRequire(path.join(APP, 'package.json'));
const {McapWriter} = require('@mcap/core');

export const BAG_MCAP_SCHEMA = 'arachnid.bag-mcap/v1';
export const BAG_MCAP_VERSION = 1;            // bump to invalidate every cached conversion
export const ALIGNED_SUFFIX = '/aligned_to_color';
const SCHEMA = {color: 'arachnid.sensor.ColorImage', depth: 'arachnid.sensor.DepthImage', info: 'arachnid.sensor.CameraInfo',
  pose: 'arachnid.geometry.PoseStamped', imu: 'arachnid.sensor.Imu', relay: 'arachnid.meta.RelayInfo'};
const CDR_COLOR = {bgr8: 0, rgb8: 1, bgra8: 2, jpeg: 3};
const POSE_TYPES = /^(geometry_msgs\/(Transform|TransformStamped|PoseStamped|PoseWithCovarianceStamped)|nav_msgs\/Odometry)$/;
const CLOCK_NOTE = 'logTime = publishTime = exact rosbag record time (u64 ns, unchanged); payload timestamp_ns = message header stamp when the type has one, else the record time';
const sha = value => createHash('sha256').update(value).digest('hex');
const canonical = type => String(type || '').replace('/msg/', '/');
const exactJSON = value => Buffer.from(JSON.stringify(value, (_k, v) => typeof v === 'bigint' ? JSON.rawJSON(String(v)) : v));

// ---------------------------------------------------------------------------------------------
// ROS1 payload decoders (exact clocks; strides and endianness honoured)
// ---------------------------------------------------------------------------------------------
function rosString(bytes, offset) {
  if (offset + 4 > bytes.length) throw Error('truncated ROS string');
  const n = bytes.readUInt32LE(offset), next = offset + 4 + n;
  if (next > bytes.length) throw Error('truncated ROS string body');
  return {value: bytes.toString('utf8', offset + 4, next), next};
}
function rosHeader(bytes) {
  const frame = rosString(bytes, 12);
  return {seq: bytes.readUInt32LE(0), stampNs: rosTimeExact(bytes, 4), frameId: frame.value, next: frame.next};
}
/** sensor_msgs/Image with its exact header, stride, endianness and any trailing bytes (the iPad
 * software device appends a float32 depth_units after the declared pixel array). */
export function decodeImageExact(bytes) {
  const h = rosHeader(bytes);
  let off = h.next;
  const height = bytes.readUInt32LE(off), width = bytes.readUInt32LE(off + 4); off += 8;
  const enc = rosString(bytes, off); off = enc.next;
  const bigEndian = bytes[off] === 1; off += 1;
  const step = bytes.readUInt32LE(off), length = bytes.readUInt32LE(off + 4); off += 8;
  if (off + length > bytes.length || length < step * height) throw Error('truncated image pixels');
  const tail = bytes.length - (off + length);
  return {...h, width, height, encoding: enc.value, bigEndian, step, data: bytes.subarray(off, off + length),
    depthUnits: tail === 4 ? bytes.readFloatLE(off + length) : null};
}
function decodeCompressedExact(bytes) {
  const h = rosHeader(bytes), format = rosString(bytes, h.next), n = bytes.readUInt32LE(format.next);
  if (format.next + 4 + n > bytes.length) throw Error('truncated compressed image');
  return {...h, format: format.value, data: bytes.subarray(format.next + 4, format.next + 4 + n)};
}
function f64s(bytes, off, n) { return Array.from({length: n}, (_, i) => bytes.readDoubleLE(off + i * 8)); }
/** Pose-like ROS messages → {stampNs|null, frameId, t:[x,y,z], q:[x,y,z,w]}. */
export function decodeRosPoseExact(type, bytes) {
  const ty = canonical(type);
  if (ty === 'geometry_msgs/Transform') {
    const t = decodeTransform(bytes);
    return {stampNs: null, frameId: '', t: t.translation, q: t.quaternion};
  }
  const h = rosHeader(bytes); let off = h.next;
  if (ty === 'nav_msgs/Odometry' || ty === 'geometry_msgs/TransformStamped') off = rosString(bytes, off).next; // child_frame_id
  if (off + 56 > bytes.length) throw Error(`truncated ${ty}`);
  const a = f64s(bytes, off, 7);
  if (!a.every(Number.isFinite) || !(Math.hypot(...a.slice(3)) > 1e-6)) throw Error(`nonfinite or zero pose in ${ty}`);
  return {stampNs: h.stampNs, frameId: h.frameId, t: a.slice(0, 3), q: a.slice(3)};
}
function decodeImuExact(bytes) {
  const h = rosHeader(bytes); let off = h.next;
  const need = off + (4 + 9 + 3 + 9 + 3 + 9) * 8;
  if (need > bytes.length) throw Error('truncated sensor_msgs/Imu');
  const q = f64s(bytes, off, 4); off += 32;
  const qCov0 = bytes.readDoubleLE(off); off += 72;
  const gyro = f64s(bytes, off, 3); off += 24 + 72;
  const accel = f64s(bytes, off, 3);
  const orientationValid = qCov0 !== -1 && q.every(Number.isFinite) && Math.abs(Math.hypot(...q) - 1) < .02;
  return {...h, accel, gyro, orientation: orientationValid ? q : null};
}

// ---------------------------------------------------------------------------------------------
// Topic planning
// ---------------------------------------------------------------------------------------------
const streamRoot = topic => topic.replace(/\/image\/data$/, '');
const deviceOf = topic => /^(\/device_\d+)\//.exec(topic)?.[1] ?? null;
const isRealsenseStream = topic => /^\/device_\d+\/sensor_\d+\/[^/]+\/image\/data$/.test(topic);
/** CameraInfo topic candidates for an image topic (librealsense and ROS camera layouts). */
export function infoCandidates(imageTopic) {
  return [...new Set([imageTopic.replace(/\/image\/data$/, '/info/camera_info'), imageTopic.replace(/\/image(?:_raw|_rect_raw|_rect|_color|_rect_color)?$/, '/camera_info'),
    imageTopic.replace(/\/[^/]+$/, '/camera_info'), imageTopic + '/camera_info'])].filter(t => t !== imageTopic);
}
/** librealsense: `/device_0/sensor_0/Depth_0/image/data` → `/device_0/sensor_0/option/Depth_Units/value`. */
const depthUnitsTopic = depthTopic => isRealsenseStream(depthTopic) ? streamRoot(depthTopic).replace(/\/[^/]+$/, '') + '/option/Depth_Units/value' : null;
const sameCalibration = (a, b) => a && b && ['width', 'height', 'fx', 'fy', 'cx', 'cy'].every(k => a[k] === b[k]) && a.D.every(v => v === 0) && b.D.every(v => v === 0);
const isIdentity = tf => Math.hypot(...tf.translation) < 1e-3 && Math.abs(Math.abs(tf.R[0] + tf.R[4] + tf.R[8]) - 3) < 1e-5;

function planTopics(index) {
  const images = index.topics.filter(t => /^sensor_msgs\/(Compressed)?Image$/.test(canonical(t.type)));
  const infos = index.topics.filter(t => canonical(t.type) === 'sensor_msgs/CameraInfo');
  const plan = new Map(), skipped = [];
  for (const t of index.topics) {
    const type = canonical(t.type);
    if (/^sensor_msgs\/(Compressed)?Image$/.test(type)) {
      const info = infoCandidates(t.topic).map(c => infos.find(i => i.topic === c)).find(Boolean) || null;
      plan.set(t.topic, {topic: t.topic, type, role: t.kind === 'depth' ? 'depth' : t.kind === 'thermal' ? 'thermal' : 'color', count: t.count, infoTopic: info?.topic ?? null});
    } else if (type === 'sensor_msgs/Imu') plan.set(t.topic, {topic: t.topic, type, role: 'imu', count: t.count});
    else if (POSE_TYPES.test(type)) {
      if (t.count < 2) skipped.push({topic: t.topic, type, reason: 'single static transform (sensor extrinsic), not a pose track'});
      else plan.set(t.topic, {topic: t.topic, type, role: 'pose', count: t.count});
    } else if (type === 'sensor_msgs/CameraInfo') {
      if (!images.some(i => infoCandidates(i.topic).includes(t.topic))) plan.set(t.topic, {topic: t.topic, type, role: 'info', count: t.count, orphan: true});
    } else if (type === 'tf2_msgs/TFMessage') skipped.push({topic: t.topic, type, reason: 'tf trees carry many frames per message; not converted'});
    else skipped.push({topic: t.topic, type, reason: 'metadata / not an image, depth, pose or IMU stream'});
  }
  return {plan, skipped, infos};
}

// ---------------------------------------------------------------------------------------------
// Conversion
// ---------------------------------------------------------------------------------------------
function fileWriter(file) {
  const fd = fs.openSync(file, 'wx'); let position = 0n;
  return {writable: {position: () => position, write: async bytes => {
    let offset = 0;
    while (offset < bytes.length) { const n = fs.writeSync(fd, bytes, offset, bytes.length - offset, Number(position)); if (!n) throw Error('MCAP write made no progress'); offset += n; position += BigInt(n); }
  }}, close: () => fs.closeSync(fd)};
}
function packRows(image, bytesPerPixel) {
  const row = image.width * bytesPerPixel;
  if (image.step < row) throw Error('image row stride is shorter than its width');
  if (image.step === row) return Buffer.from(image.data.subarray(0, row * image.height));
  const out = Buffer.alloc(row * image.height);
  for (let y = 0; y < image.height; y++) image.data.copy(out, y * row, y * image.step, y * image.step + row);
  return out;
}
function packDepthLE(image) {
  const out = packRows(image, 2);
  if (image.bigEndian) for (let i = 0; i < out.length; i += 2) { const a = out[i]; out[i] = out[i + 1]; out[i + 1] = a; }
  return out;
}
function cdrHeader(timestampNs, frameId) {
  const id = Buffer.from(String(frameId || ''), 'utf8');
  if (id.length > 0xffff) throw Error('frame_id exceeds the CDR u16 length prefix');
  const b = Buffer.alloc(10 + id.length); b.writeBigUInt64LE(BigInt(timestampNs), 0); b.writeUInt16LE(id.length, 8); id.copy(b, 10); return b;
}
/** Same packed-LE layout as splatstudio main/enhanced/cdr-encode.mjs and reader/scan-viewer.js. */
export function encodeCdrColor({timestampNs, frameId, width, height, encoding, data}) {
  const e = CDR_COLOR[encoding]; if (e === undefined) throw Error(`ColorImage cdr has no encoding ${encoding}`);
  const h = cdrHeader(timestampNs, frameId), body = Buffer.alloc(13);
  body.writeUInt32LE(width, 0); body.writeUInt32LE(height, 4); body.writeUInt8(e, 8); body.writeUInt32LE(data.length, 9);
  return Buffer.concat([h, body, data]);
}
export function encodeCdrDepth({timestampNs, frameId, width, height, depthScaleM, data}) {
  const h = cdrHeader(timestampNs, frameId), body = Buffer.alloc(20);
  body.writeUInt32LE(width, 0); body.writeUInt32LE(height, 4); body.writeDoubleLE(depthScaleM, 8); body.writeUInt32LE(data.length, 16);
  return Buffer.concat([h, body, data]);
}

/** Colour image → {encoding:'cdr'|'json', payload}. Throws for an encoding with no honest mapping. */
function colorPayload(img, stamp, frameId) {
  const enc = img.encoding;
  if (['bgr8', 'rgb8', '8UC3'].includes(enc)) return {encoding: 'cdr', payload: encodeCdrColor({timestampNs: stamp, frameId, width: img.width, height: img.height, encoding: enc === '8UC3' ? 'bgr8' : enc, data: packRows(img, 3)})};
  if (['bgra8', '8UC4'].includes(enc)) return {encoding: 'cdr', payload: encodeCdrColor({timestampNs: stamp, frameId, width: img.width, height: img.height, encoding: 'bgra8', data: packRows(img, 4)})};
  if (enc === 'rgba8') {
    const d = packRows(img, 4); for (let i = 0; i < d.length; i += 4) { const r = d[i]; d[i] = d[i + 2]; d[i + 2] = r; }
    return {encoding: 'cdr', payload: encodeCdrColor({timestampNs: stamp, frameId, width: img.width, height: img.height, encoding: 'bgra8', data: d})};
  }
  if (['mono8', '8UC1'].includes(enc)) return {encoding: 'json', payload: exactJSON({timestamp_ns: BigInt(stamp), frame_id: frameId, width: img.width, height: img.height, encoding: 'mono8', step: img.width, data: packRows(img, 1).toString('base64')})};
  throw Error(`colour encoding ${enc} has no canonical ColorImage mapping`);
}

/** Convert one rosbag to an MCAP + manifest. `out` must not exist. */
export async function convertBagToMcap({file, out, signal, onProgress = () => {}, align = true} = {}) {
  if (!file || !out) throw Error('file and out are required');
  if (fs.existsSync(out)) throw Error('Converted MCAP already exists');
  const started = Date.now(), stat = fs.statSync(file), src = ros.fileSource(file);
  let handle = null, done = false;
  const temporary = out + '.part-' + randomUUID();
  try {
    onProgress({stage: 'Converting rosbag to MCAP · indexing'});
    const index = await ros.indexBag(src);
    const connections = new Map(index.connections.map(c => [c.id, c]));
    const {plan, skipped} = planTopics(index);
    const chunks = [...index.chunks].sort((a, b) => a.pos - b.pos);

    // ---- Pre-pass: calibration, extrinsics and depth units (single messages; usually chunk 0).
    const metaTopics = new Set();
    for (const p of plan.values()) if (p.infoTopic) metaTopics.add(p.infoTopic);
    for (const p of plan.values()) if (p.role === 'depth' && depthUnitsTopic(p.topic)) metaTopics.add(depthUnitsTopic(p.topic));
    for (const t of index.topics) if (/\/tf\/\d+$/.test(t.topic) && canonical(t.type) === 'geometry_msgs/Transform' && t.count === 1) metaTopics.add(t.topic);
    for (const p of plan.values()) if (p.role === 'info' && p.orphan) metaTopics.add(p.topic);
    const metaIds = new Set(index.connections.filter(c => metaTopics.has(c.topic)).map(c => c.id)), meta = new Map(), firstDepth = new Map();
    const depthTopics = new Set([...plan.values()].filter(p => p.role === 'depth' && p.type === 'sensor_msgs/Image').map(p => p.topic));
    for (const chunk of chunks) {
      signal?.throwIfAborted();
      const known = index.via === 'trailing-index' ? chunk.conns : null;
      const wantDepth = [...depthTopics].some(t => !firstDepth.has(t));
      if (known && !known.some(id => metaIds.has(id) && !meta.has(connections.get(id).topic)) && !wantDepth) continue;
      for (const m of await exactMessages(src, chunk.pos)) {
        const topic = connections.get(m.conn)?.topic;
        if (metaIds.has(m.conn) && !meta.has(topic)) meta.set(topic, Buffer.from(m.data));
        if (depthTopics.has(topic) && !firstDepth.has(topic)) firstDepth.set(topic, decodeImageExact(m.data));
      }
      if ([...metaTopics].every(t => meta.has(t) || !index.topics.some(x => x.topic === t)) && [...depthTopics].every(t => firstDepth.has(t))) break;
    }
    const cameras = new Map();
    for (const p of plan.values()) if (p.infoTopic && meta.has(p.infoTopic)) { try { cameras.set(p.topic, rosCameraInfo(meta.get(p.infoTopic))); } catch (e) { p.infoError = e.message; } }
    // The iPad ARKit recorder writes a librealsense-layout bag: a Pose_0 transform TRACK plus colour
    // resampled onto the sceneDepth grid (identical colour/depth calibration). Its Pose_0 is the ARKit
    // camera→world transform (x right, y up, z back) — tank_capture_prepare.mjs / RSBagRecorder.swift.
    // Any other bag's pose axes are left as recorded and labelled unknown.
    const poseTrack = [...plan.values()].some(p => p.role === 'pose' && /\/Pose_\d+\/pose\/transform\/data$/.test(p.topic));
    const sameGrid = [...plan.values()].some(d => d.role === 'depth' && [...plan.values()].some(c => c.role === 'color' && sameCalibration(cameras.get(d.topic), cameras.get(c.topic))));
    const ipad = poseTrack && sameGrid;

    // ---- Depth scale per depth topic.
    for (const p of plan.values()) {
      if (p.role !== 'depth') continue;
      if (p.type !== 'sensor_msgs/Image') { p.refused = `${p.type} depth (compressedDepth) is not decoded`; continue; }
      const first = firstDepth.get(p.topic);
      if (first && ['32FC1'].includes(first.encoding)) { p.depthScaleM = .001; p.depthScaleSource = '32FC1 metres quantised to millimetres (0 = invalid)'; continue; }
      if (first && !['mono16', '16UC1', 'z16', 'Z16'].includes(first.encoding)) { p.refused = `depth encoding ${first.encoding} is not a metric depth format`; continue; }
      if (first?.depthUnits != null) { if (!(first.depthUnits > 0 && first.depthUnits < 1)) { p.refused = `recorded per-frame depth_units ${first.depthUnits} is invalid`; continue; } p.perFrameUnits = true; p.depthScaleM = first.depthUnits; p.depthScaleSource = 'per-frame depth_units recorded after each depth image (librealsense / iPad software device)'; continue; }
      const unitsTopic = depthUnitsTopic(p.topic);
      if (unitsTopic) {
        const u = meta.get(unitsTopic);
        if (!u || u.length !== 4) { p.refused = `no metric depth scale: ${unitsTopic} is not recorded, and the frames carry no depth_units — metres cannot be invented`; continue; }
        const unit = u.readFloatLE(0);
        if (!(unit > 0 && unit < 1)) { p.refused = `recorded Depth_Units ${unit} is invalid`; continue; }
        p.depthScaleM = unit; p.depthScaleSource = `librealsense ${unitsTopic}`; continue;
      }
      p.depthScaleM = .001; p.depthScaleSource = 'REP-118: 16UC1 depth images are millimetres';
    }

    // ---- Registration (colour ↔ depth) and the optional aligned depth topic.
    const registration = [], aligners = new Map();
    const tfOf = topic => { const root = streamRoot(topic), hit = [...meta.keys()].filter(k => k.startsWith(root + '/tf/')); return hit.length === 1 ? {group: hit[0].split('/').at(-1), tf: decodeTransform(meta.get(hit[0]))} : null; };
    const colorTopics = [...plan.values()].filter(p => p.role === 'color');
    for (const d of [...plan.values()].filter(p => p.role === 'depth')) {
      for (const c of colorTopics) {
        if (deviceOf(d.topic) !== deviceOf(c.topic)) continue;
        const entry = {depthTopic: d.topic, colorTopic: c.topic, registered: false};
        const dc = cameras.get(d.topic), cc = cameras.get(c.topic);
        try {
          if (d.refused) throw Error(`depth not converted: ${d.refused}`);
          if (!dc || !cc) throw Error(`${!dc ? 'depth' : 'colour'} CameraInfo is not recorded; registration cannot be established`);
          const dt = tfOf(d.topic), ct = tfOf(c.topic);
          if (sameCalibration(dc, cc)) {
            if (dt && ct && dt.group === ct.group && !isIdentity(depthToColor(dt.tf, ct.tf))) throw Error('identical intrinsics but a non-identity recorded depth→colour extrinsic');
            Object.assign(entry, {registered: true, basis: 'identical recorded pinhole calibration (same grid, zero distortion)' + (dt && ct && dt.group === ct.group ? ' and identity recorded extrinsic' : '')});
          } else {
            entry.reason = `depth ${dc.width}x${dc.height} and colour ${cc.width}x${cc.height} are different cameras (different calibration)`;
            if (!dt || !ct || dt.group !== ct.group) throw Error(entry.reason + '; no shared recorded extrinsic to register them');
            if (!d.depthScaleM || p32(d)) throw Error(entry.reason + '; depth units unavailable for registration');
            if (align) {
              const alignedTopic = d.topic + ALIGNED_SUFFIX;
              if (!aligners.has(d.topic)) aligners.set(d.topic, {alignedTopic, colorTopic: c.topic, depthCamera: dc, colorCamera: cc, transform: depthToColor(dt.tf, ct.tf), unitM: d.depthScaleM, count: 0, frameId: streamRoot(c.topic)});
              if (aligners.get(d.topic).colorTopic === c.topic) Object.assign(entry, {alignedTopic, alignment: 'rig_bag_sample.registerDepth: recorded librealsense extrinsics + distortion-aware projection into the colour camera, nearest-Z occlusion, no hole fill'});
            }
          }
        } catch (e) { entry.reason = e.message; }
        registration.push(entry);
      }
    }
    function p32(d) { return firstDepth.get(d.topic)?.encoding === '32FC1'; }

    // ---- Writer + channels (registered lazily; refused topics never get a channel).
    handle = fileWriter(temporary);
    const writer = new McapWriter({writable: handle.writable, useStatistics: true, useChunks: true, useChunkIndex: true, useMessageIndex: true, useSummaryOffsets: true, chunkSize: 4 * 1024 * 1024});
    await writer.start({profile: 'arachnid', library: 'splat-studio/bag-to-mcap'});
    const schemaIds = new Map(), channels = new Map(), written = new Map(), sequences = new Map();
    const schemaId = async name => { if (!schemaIds.has(name)) schemaIds.set(name, await writer.registerSchema({name, encoding: 'jsonschema', data: Buffer.from(JSON.stringify({title: name, type: 'object', description: 'Canonical ARACHNID schema (packed-LE cdr layout for image channels, per reader/scan-viewer.js)'}))})); return schemaIds.get(name); };
    const channel = async (topic, schema, encoding, metadata) => {
      const key = topic + '\0' + encoding;
      if (!channels.has(key)) { channels.set(key, await writer.registerChannel({topic, schemaId: await schemaId(schema), messageEncoding: encoding, metadata: new Map(Object.entries({clock: CLOCK_NOTE, ...metadata}).map(([k, v]) => [k, String(v)]))})); written.set(topic, {topic, schema, encoding, count: 0, metadata}); }
      return channels.get(key);
    };
    const add = async (topic, schema, encoding, metadata, logTimeNs, data) => {
      const id = await channel(topic, schema, encoding, metadata), seq = sequences.get(topic) || 0;
      sequences.set(topic, seq + 1); written.get(topic).count++;
      const t = BigInt(logTimeNs);
      await writer.addMessage({channelId: id, sequence: seq, logTime: t, publishTime: t, data});
    };

    // Calibration first (stamped at the first message time of the bag), one per image stream.
    const t0 = BigInt(index.startTimeNs != null ? Math.max(0, Math.round(index.startTimeNs)) : 0);
    const firstRecordNs = chunks.length ? (await exactMessages(src, chunks[0].pos)).reduce((a, m) => { const t = BigInt(m.logTimeNs); return a == null || t < a ? t : a; }, null) ?? t0 : t0;
    const infoJson = (cam, frameId, sourceTopic, extra = {}) => exactJSON({timestamp_ns: firstRecordNs, frame_id: frameId, width: cam.width, height: cam.height, fx: cam.fx, fy: cam.fy, cx: cam.cx, cy: cam.cy, K: cam.K, D: cam.D,
      distortion_model: cam.D.every(v => v === 0) ? 'none' : cam.distortionModel, distortion_model_recorded: cam.distortionModel, source_topic: sourceTopic, ...extra});
    const frameIdOf = (topic, recorded) => isRealsenseStream(topic) ? streamRoot(topic) : (recorded || streamRoot(topic));
    for (const p of plan.values()) {
      if (p.role === 'info' && p.orphan && meta.has(p.topic)) { try { const cam = rosCameraInfo(meta.get(p.topic)); await add(p.topic, SCHEMA.info, 'json', {source_topic: p.topic, source_type: p.type}, firstRecordNs, infoJson(cam, cam.frameId, p.topic)); } catch (e) { skipped.push({topic: p.topic, type: p.type, reason: e.message}); } continue; }
      if (!['color', 'depth', 'thermal'].includes(p.role) || p.refused) continue;
      const cam = cameras.get(p.topic);
      if (cam) await add(p.topic + '/camera_info', SCHEMA.info, 'json', {source_topic: p.infoTopic, source_type: 'sensor_msgs/CameraInfo', image_topic: p.topic}, firstRecordNs, infoJson(cam, frameIdOf(p.topic, cam.frameId), p.infoTopic));
    }
    for (const a of aligners.values()) await add(a.alignedTopic + '/camera_info', SCHEMA.info, 'json', {source_topic: plan.get(a.colorTopic).infoTopic, image_topic: a.alignedTopic, note: 'colour camera calibration: the aligned depth is on the colour grid'}, firstRecordNs, infoJson(a.colorCamera, a.frameId, plan.get(a.colorTopic).infoTopic));

    // ---- Main pass, file order. Each message keeps its exact record time.
    const failures = new Map();
    const fail = (p, error) => { if (!failures.has(p.topic)) failures.set(p.topic, error.message); };
    for (let i = 0; i < chunks.length; i++) {
      signal?.throwIfAborted();
      for (const m of await exactMessages(src, chunks[i].pos)) {
        const conn = connections.get(m.conn), p = conn && plan.get(conn.topic);
        if (!p || p.refused || p.role === 'info' || failures.has(p.topic)) continue;
        try {
          const base = {source_topic: p.topic, source_type: p.type};
          if (p.role === 'color' || p.role === 'thermal') {
            if (p.type === 'sensor_msgs/CompressedImage') {
              const c = decodeCompressedExact(m.data), fmt = /compressedDepth/i.test(c.format) ? null : /jpe?g/i.test(c.format) ? 'jpeg' : /png/i.test(c.format) ? 'png' : null;
              if (!fmt) throw Error(`CompressedImage format "${c.format}" is not jpeg/png`);
              const fid = frameIdOf(p.topic, c.frameId);
              if (fmt === 'jpeg') await add(p.topic, SCHEMA.color, 'cdr', base, m.logTimeNs, encodeCdrColor({timestampNs: c.stampNs, frameId: fid, width: 0, height: 0, encoding: 'jpeg', data: Buffer.from(c.data)}));
              else await add(p.topic, SCHEMA.color, 'json', base, m.logTimeNs, exactJSON({timestamp_ns: c.stampNs, frame_id: fid, encoding: 'png', data: Buffer.from(c.data).toString('base64')}));
            } else {
              const img = decodeImageExact(m.data), out = colorPayload(img, img.stampNs, frameIdOf(p.topic, img.frameId));
              await add(p.topic, SCHEMA.color, out.encoding, base, m.logTimeNs, out.payload);
            }
          } else if (p.role === 'depth') {
            const img = decodeImageExact(m.data), fid = frameIdOf(p.topic, img.frameId);
            let data, scale = p.depthScaleM;
            if (img.encoding === '32FC1') {
              data = Buffer.alloc(img.width * img.height * 2);
              for (let y = 0; y < img.height; y++) for (let x = 0; x < img.width; x++) { const v = img.bigEndian ? img.data.readFloatBE(y * img.step + x * 4) : img.data.readFloatLE(y * img.step + x * 4), mm = Math.round(v * 1000); data.writeUInt16LE(Number.isFinite(v) && v > 0 && mm < 65535 ? mm : 0, (y * img.width + x) * 2); }
            } else {
              if (!['mono16', '16UC1', 'z16', 'Z16'].includes(img.encoding)) throw Error(`depth encoding changed to ${img.encoding}`);
              data = packDepthLE(img);
              if (p.perFrameUnits) { if (!(img.depthUnits > 0 && img.depthUnits < 1)) throw Error('a frame is missing its recorded depth_units'); scale = img.depthUnits; }
            }
            await add(p.topic, SCHEMA.depth, 'cdr', {...base, depth_scale_m: p.depthScaleM, depth_scale_source: p.depthScaleSource}, m.logTimeNs, encodeCdrDepth({timestampNs: img.stampNs, frameId: fid, width: img.width, height: img.height, depthScaleM: scale, data}));
            const a = aligners.get(p.topic);
            if (a && !a.error) {
              try {
                const unitM = p.perFrameUnits ? scale : a.unitM, reg = registerDepth({...img, encoding: img.encoding === 'Z16' ? 'z16' : img.encoding}, a.depthCamera, a.colorCamera, a.transform, unitM), q = Buffer.alloc(reg.values.length * 2);
                for (let k = 0; k < reg.values.length; k++) { const z = reg.values[k], n = Math.round(z / a.unitM); q.writeUInt16LE(z > 0 && n > 0 && n < 65535 ? n : 0, k * 2); }
                await add(a.alignedTopic, SCHEMA.depth, 'cdr', {source_topic: p.topic, source_type: p.type, depth_scale_m: a.unitM, depth_scale_source: p.depthScaleSource, registered_to: a.colorTopic,
                  registration: 'rig_bag_sample.registerDepth (recorded extrinsics, distortion-aware projection, nearest-Z occlusion, no hole fill)'}, m.logTimeNs,
                encodeCdrDepth({timestampNs: img.stampNs, frameId: a.frameId, width: reg.width, height: reg.height, depthScaleM: a.unitM, data: q}));
                a.count++;
              } catch (e) { a.error = e.message; }
            }
          } else if (p.role === 'pose') {
            const d = decodeRosPoseExact(p.type, m.data), [x, y, z] = d.t, [qx, qy, qz, qw] = d.q;
            await add(p.topic, SCHEMA.pose, 'json', {...base, camera_convention: ipad ? 'arkit (x right, y up, z back); camera->world' : 'as recorded (unknown camera axes)', pose_source: ipad ? 'arkit' : 'recorded', scale_source: ipad ? 'arkit' : 'recorded'}, m.logTimeNs,
              exactJSON({timestamp_ns: d.stampNs ?? BigInt(m.logTimeNs), frame_id: d.frameId || (ipad ? 'arkit_world' : ''), translation: {x, y, z}, rotation: {x: qx, y: qy, z: qz, w: qw},
                pose_source: ipad ? 'arkit' : 'recorded', scale_source: ipad ? 'arkit' : 'recorded', ...(ipad ? {camera_convention: 'arkit'} : {}), source_topic: p.topic}));
          } else if (p.role === 'imu') {
            const d = decodeImuExact(m.data);
            await add(p.topic, SCHEMA.imu, 'json', base, m.logTimeNs, exactJSON({timestamp_ns: d.stampNs, frame_id: d.frameId, linear_accel_mps2: d.accel, angular_vel_rps: d.gyro,
              ...(d.orientation ? {orientation: {x: d.orientation[0], y: d.orientation[1], z: d.orientation[2], w: d.orientation[3]}} : {})}));
          }
        } catch (e) { fail(p, e); }
      }
      onProgress({stage: `Converting rosbag to MCAP · ${i + 1}/${chunks.length}`, completed: i + 1, total: chunks.length});
    }
    for (const a of aligners.values()) {
      const r = registration.find(e => e.alignedTopic === a.alignedTopic);
      if (a.error || !a.count) { if (r) { r.reason = (r.reason ? r.reason + '; ' : '') + `registration onto colour failed: ${a.error || 'no frames'}`; delete r.alignedTopic; } }
      else if (r) r.alignedFrames = a.count;
    }
    await writer.addMetadata({name: 'arachnid.bag-mcap.provenance', metadata: new Map([['sourceBag', file], ['sourceBytes', String(stat.size)], ['clock', CLOCK_NOTE], ['converter', `splat-studio/bag-to-mcap v${BAG_MCAP_VERSION}`]])});
    await writer.end(); handle.close(); handle = null;
    signal?.throwIfAborted();

    // ---- Reopen and check counts against what was written.
    const opened = await openRecording(temporary);
    try {
      const stats = opened.reader.statistics;
      for (const w of written.values()) {
        const n = [...opened.reader.channelsById.values()].filter(c => c.topic === w.topic).reduce((s, c) => s + Number(stats?.channelMessageCounts.get(c.id) || 0n), 0);
        if (n !== w.count) throw Error(`converted ${w.topic} reopened with ${n} messages, wrote ${w.count}`);
      }
    } finally { await opened.close(); }
    const after = fs.statSync(file);
    if (after.size !== stat.size || after.mtimeMs !== stat.mtimeMs) throw Error('The rosbag changed during conversion');
    fs.renameSync(temporary, out); done = true;

    const topics = [...written.values()].map(w => ({topic: w.topic, schema: w.schema, encoding: w.encoding, count: w.count, sourceTopic: w.metadata.source_topic ?? null,
      role: w.schema === SCHEMA.info ? 'calibration' : w.schema === SCHEMA.depth ? 'depth' : w.schema === SCHEMA.color ? 'color' : w.schema === SCHEMA.pose ? 'pose' : w.schema === SCHEMA.imu ? 'imu' : 'data',
      ...(w.metadata.depth_scale_m != null ? {depthScaleM: Number(w.metadata.depth_scale_m), depthScaleSource: w.metadata.depth_scale_source} : {}),
      ...(w.metadata.registered_to ? {registeredTo: w.metadata.registered_to} : {}), ...(w.metadata.camera_convention ? {cameraConvention: w.metadata.camera_convention} : {})}));
    for (const p of plan.values()) {
      if (p.refused) skipped.push({topic: p.topic, type: p.type, reason: p.refused});
      else if (failures.has(p.topic)) skipped.push({topic: p.topic, type: p.type, reason: `conversion stopped at a malformed message: ${failures.get(p.topic)}`});
    }
    return {schema: BAG_MCAP_SCHEMA, version: BAG_MCAP_VERSION, out, source: {file, bytes: stat.size, mtimeMs: stat.mtimeMs}, device: ipad ? 'ipad-software-device' : null,
      clock: CLOCK_NOTE, topics, skipped, registration, seconds: (Date.now() - started) / 1000};
  } finally {
    if (handle) try { handle.close(); } catch {}
    src.close();
    if (!done) fs.rmSync(temporary, {force: true});
  }
}

// ---------------------------------------------------------------------------------------------
// Manifest queries — the specific reasons consumers report instead of "Choose an MCAP".
// ---------------------------------------------------------------------------------------------
/** The converted topic for a bag topic, or a thrown reason why the bag cannot serve it. */
export function convertedTopic(manifest, topic, {role} = {}) {
  const hit = manifest.topics.find(t => t.topic === topic);
  if (hit) { if (role && hit.role !== role) throw Error(`${topic} is a ${hit.role} stream in this rosbag, not ${role}`); return hit; }
  const skip = manifest.skipped.find(s => s.topic === topic);
  if (skip) throw Error(`${topic} could not be read from the rosbag: ${skip.reason}`);
  throw Error(`${topic} is not in this rosbag`);
}
/** RGB-D use of (colour, depth): {depthTopic, registered:true, aligned?} or a thrown specific reason. */
export function rgbdPair(manifest, colorTopic, depthTopic) {
  convertedTopic(manifest, colorTopic, {role: 'color'});
  const entry = manifest.registration.find(r => r.colorTopic === colorTopic && r.depthTopic === depthTopic);
  if (!entry) {
    convertedTopic(manifest, depthTopic, {role: 'depth'});
    throw Error(`${depthTopic} and ${colorTopic} come from different devices in this rosbag; depth is not registered to colour`);
  }
  if (entry.registered) return {depthTopic, registered: true, basis: entry.basis};
  if (entry.alignedTopic) return {depthTopic: entry.alignedTopic, registered: true, aligned: true, basis: entry.alignment, sourceDepthTopic: depthTopic};
  throw Error(`Depth is not registered to colour: ${entry.reason}`);
}

// ---------------------------------------------------------------------------------------------
// Clock bridge. Depth Enhance / grounding on a rosbag stamps its output with the colour HEADER clock
// (rig_bag_sample timestamp_ns), while the converted bag — and anything derived from it (the iPad
// Pose_0 track, RGB-D odometry poses) — keeps the bag RECORD clock. Every converted colour message
// carries both clocks exactly (logTime = record, cdr payload u64 = header), so a pose recorded with a
// colour frame maps onto the header clock through THAT frame: t_header = t_pose + (header − record)
// of the nearest colour record within maxDeltaMs. Nothing is interpolated; unmatched poses drop.
// ---------------------------------------------------------------------------------------------
/** Sorted colour clock pairs [{record, header}] from a converted bag's cdr colour topic. */
export async function colorClockPairs(mcapPath, colorTopic) {
  const opened = await openRecording(mcapPath), pairs = [];
  try {
    const ch = [...opened.reader.channelsById.values()].find(c => c.topic === colorTopic);
    if (!ch || ch.messageEncoding !== 'cdr') throw Error(`${colorTopic} is not a converted cdr colour stream`);
    for await (const m of opened.reader.readMessages({topics: [colorTopic]})) pairs.push({record: m.logTime, header: Buffer.from(m.data.buffer, m.data.byteOffset, 8).readBigUInt64LE(0)});
  } finally { await opened.close(); }
  return pairs.sort((a, b) => a.record < b.record ? -1 : a.record > b.record ? 1 : 0);
}
/** Which clock a stream's logTimes are on, judged against the colour clock pairs: 'record', 'header' or null. */
export function clockDomainOf(times, pairs) {
  const record = new Set(pairs.map(p => p.record)), header = new Set(pairs.map(p => p.header));
  let r = 0, h = 0; for (const t of times) { if (record.has(t)) r++; if (header.has(t)) h++; }
  return h > r && h > 0 ? 'header' : r > 0 ? 'record' : null;
}
export function recordToHeader(pairs, t, maxDeltaNs = 30_000_000n) {
  let lo = 0, hi = pairs.length - 1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (pairs[mid].record < t) lo = mid + 1; else hi = mid; }
  let best = null, gap = null;
  for (const i of [lo - 1, lo]) if (i >= 0 && i < pairs.length) { const d = pairs[i].record > t ? pairs[i].record - t : t - pairs[i].record; if (gap == null || d < gap) { best = pairs[i]; gap = d; } }
  return best && gap <= maxDeltaNs ? t + (best.header - best.record) : null;
}
/** Copy a JSON pose topic onto the colour header clock (payload bytes unchanged) → {out, kept, dropped}. */
export async function reclockPoseTopic({posePath, poseTopic, pairs, out, maxDeltaMs = 30}) {
  const opened = await openRecording(posePath), messages = [];
  let schemaName = 'arachnid.geometry.PoseStamped', metadata = new Map(), dropped = 0;
  try {
    const ch = [...opened.reader.channelsById.values()].find(c => c.topic === poseTopic);
    if (!ch) throw Error(`${poseTopic} is absent`);
    if (ch.messageEncoding !== 'json') throw Error(`${poseTopic} is ${ch.messageEncoding}; only JSON pose tracks are re-clocked`);
    schemaName = opened.reader.schemasById.get(ch.schemaId)?.name || schemaName; metadata = new Map(ch.metadata || []);
    const tol = BigInt(Math.round(maxDeltaMs * 1e6));
    for await (const m of opened.reader.readMessages({topics: [poseTopic]})) {
      const t = recordToHeader(pairs, m.logTime, tol);
      if (t == null || t < 0n) { dropped++; continue; }
      messages.push({t, data: Buffer.from(m.data)});
    }
  } finally { await opened.close(); }
  if (messages.length < 2) throw Error(`Only ${messages.length} poses on ${poseTopic} were recorded within ${maxDeltaMs} ms of a colour frame; the pose and grounded-depth clocks cannot be bridged`);
  messages.sort((a, b) => a.t < b.t ? -1 : a.t > b.t ? 1 : 0);
  const temporary = out + '.part-' + randomUUID(), handle = fileWriter(temporary);
  try {
    const writer = new McapWriter({writable: handle.writable, useStatistics: true, useChunks: true, useChunkIndex: true, useMessageIndex: true, useSummaryOffsets: true});
    await writer.start({profile: 'arachnid', library: 'splat-studio/bag-to-mcap-reclock'});
    const schemaId = await writer.registerSchema({name: schemaName, encoding: 'jsonschema', data: Buffer.from(JSON.stringify({title: schemaName, type: 'object'}))});
    metadata.set('clock', `colour header clock: record time + (header − record) of the colour frame recorded within ${maxDeltaMs} ms (payload unchanged)`);
    const channelId = await writer.registerChannel({topic: poseTopic, schemaId, messageEncoding: 'json', metadata});
    let seq = 0; for (const m of messages) await writer.addMessage({channelId, sequence: seq++, logTime: m.t, publishTime: m.t, data: m.data});
    await writer.end(); handle.close();
    fs.renameSync(temporary, out);
  } catch (e) { try { handle.close(); } catch {} fs.rmSync(temporary, {force: true}); throw e; }
  return {out, kept: messages.length, dropped};
}

// ---------------------------------------------------------------------------------------------
// Cache: one conversion per bag file signature, shared by every feature and concurrent caller.
// ---------------------------------------------------------------------------------------------
export function createBagMcapCache({root, fileSignature, register = () => null, convert = convertBagToMcap}) {
  if (!root || typeof fileSignature !== 'function') throw Error('root and fileSignature are required');
  const inflight = new Map();
  const keyFor = file => sha(path.resolve(file)).slice(0, 24);
  function readManifest(dir) { try { return JSON.parse(fs.readFileSync(path.join(dir, 'manifest.json'), 'utf8')); } catch { return null; } }
  function finished(capture, dir, sig) {
    const manifest = readManifest(dir), out = path.join(dir, 'recording.mcap');
    if (!manifest || manifest.version !== BAG_MCAP_VERSION || !sameFileSignature(manifest.sourceSignature, sig) || !fs.existsSync(out)) return null;
    try { if (manifest.outputSignature && !sameFileSignature(fileSignature(out),manifest.outputSignature)) return null; } catch { return null; }
    return manifest;
  }
  function derivedItem(capture, manifest) {
    const base = path.basename(capture.name || capture.path, path.extname(capture.name || capture.path));
    const item = {id: `bagmcap-${capture.id || keyFor(capture.path)}`, name: `${base}.bag.mcap`, path: manifest.out, kind: 'mcap', hidden: true, derived: 'bag-mcap',
      fileSignature: manifest.outputSignature, source: `Converted from rosbag ${capture.name || path.basename(capture.path)}`, sourceCaptureId: capture.id ?? null, bagMcap: {sourceSignature: manifest.sourceSignature}};
    return register(item) || item;
  }
  /** capture: catalog item {id?, name?, path, kind}. MCAP captures pass through unchanged. */
  async function mcapFor(capture, {signal, onProgress = () => {}} = {}) {
    if (!capture || capture.kind !== 'bag') return {capture, manifest: null, converted: false};
    const sig = fileSignature(capture.path), dir = path.join(root, keyFor(capture.path));
    let manifest = finished(capture, dir, sig);
    if (manifest) return {capture: derivedItem(capture, manifest), manifest, converted: true, cached: true};
    let job = inflight.get(dir);
    if (job && !sameFileSignature(job.sig, sig)) { await job.promise.catch(() => {}); job = inflight.get(dir); }
    if (!job) {
      const controller = new AbortController(), listeners = new Set();
      job = {sig, listeners, controller, waiters: 0, last: null};
      job.promise = (async () => {
        await null;   // job is fully assigned before the converter reports progress
        const staging = dir + '.part-' + randomUUID();
        fs.mkdirSync(staging, {recursive: true});
        try {
          const result = await convert({file: capture.path, out: path.join(staging, 'recording.mcap'), signal: controller.signal, onProgress: p => { job.last = p; for (const l of listeners) try { l(p); } catch {} }});
          if (!sameFileSignature(fileSignature(capture.path),sig)) throw Error('The rosbag changed during conversion');
          fs.rmSync(dir, {recursive: true, force: true});      // a previous signature of the same bag
          fs.renameSync(staging, dir);
          const out = path.join(dir, 'recording.mcap');
          const written = {...result, out, sourceSignature: sig, outputSignature: fileSignature(out), sourceCaptureId: capture.id ?? null, convertedAt: new Date().toISOString()};
          fs.writeFileSync(path.join(dir, 'manifest.json'), JSON.stringify(written, null, 1));
          return written;
        } finally { fs.rmSync(staging, {recursive: true, force: true}); }
      })();
      inflight.set(dir, job);
      job.promise.then(() => {}, () => {}).finally(() => { if (inflight.get(dir) === job) inflight.delete(dir); });
    }
    job.listeners.add(onProgress); job.waiters++;
    if (job.last) try { onProgress(job.last); } catch {}
    const onAbort = () => { if (--job.waiters <= 0) job.controller.abort(signal.reason); };
    signal?.addEventListener('abort', onAbort, {once: true});
    try {
      manifest = await (signal ? Promise.race([job.promise, new Promise((_, reject) => { if (signal.aborted) reject(signal.reason); signal.addEventListener('abort', () => reject(signal.reason || Error('Cancelled')), {once: true}); })]) : job.promise);
    } finally {
      job.listeners.delete(onProgress);
      if (!signal?.aborted) job.waiters--;
      signal?.removeEventListener('abort', onAbort);
    }
    return {capture: derivedItem(capture, manifest), manifest, converted: true, cached: false};
  }
  return {mcapFor, inflight, keyFor};
}

// A process-wide instance for library modules that only receive a file path (readPoseTrack);
// the server installs it at boot. Tests may install their own.
let defaultCache = null;
export function setDefaultBagMcapCache(cache) { defaultCache = cache; }
export function defaultBagMcapCache() { return defaultCache; }
