// ROS 2 CDR decoding for MCAP channels recorded by ros2 bag / Foxglove (schema encoding "ros2msg",
// message encoding "cdr"). Generic: the decoder is compiled from the schema's own .msg text (the
// main definition plus its "MSG: pkg/Type" dependency blocks), so any standard or custom type
// decodes; `ros2View()` then maps the common types onto the shapes the rest of Studio already
// renders (images, poses, GPS, markers).
//
// Wire format (OMG XCDR1 / "plain CDR", what rmw_fastrtps + rmw_cyclonedds write):
//   4-byte encapsulation header: 0x00 0x00 = CDR big endian, 0x00 0x01 = CDR little endian
//   (0x00 0x02 / 0x03 = PL_CDR, not used for ROS messages). Every primitive is aligned to its own
//   size (max 8) RELATIVE TO THE END OF THAT HEADER. string = u32 length INCLUDING the NUL + bytes;
//   sequences = u32 count + elements; fixed arrays have no count. bool = 1 byte.
//
// 64-bit integers decode as Number when exactly representable, else as a decimal string (no BigInt
// in the result, so every decoded message is JSON-serialisable). Message clocks are exact: header
// stamps are additionally exposed as a nanosecond decimal string by ros2View (`stampNs`).
// uint8[] / byte[] / char[] fields are zero-copy Uint8Array views into the message bytes.

const PRIM = {
  bool: 1, byte: 1, char: 1, int8: 1, uint8: 1,
  int16: 2, uint16: 2,
  int32: 4, uint32: 4, float32: 4,
  int64: 8, uint64: 8, float64: 8,
  string: 4, wstring: 4,
};
const BUILTIN_TIME = 'int32 sec\nuint32 nanosec';
const BUILTINS = {'builtin_interfaces/Time': BUILTIN_TIME, 'builtin_interfaces/Duration': BUILTIN_TIME};

const canonical = name => String(name || '').trim().replace('/msg/', '/');

/** Parse a ros2msg schema (main type + "=====\nMSG: pkg/Type" blocks) → Map<type, fields[]>. */
export function parseRos2Schema(schemaName, text) {
  const types = new Map();
  const blocks = String(text || '').split(/^={3,}\s*$/m);
  const main = canonical(schemaName);
  for (const [i, block] of blocks.entries()) {
    let body = block, name = main;
    if (i > 0) {
      const m = /^\s*MSG:\s*(\S+)\s*$/m.exec(block);
      if (!m) continue;
      name = canonical(m[1]);
      body = block.slice(m.index + m[0].length);
    }
    types.set(name, parseFields(body, name));
  }
  for (const [n, t] of Object.entries(BUILTINS)) if (!types.has(n)) types.set(n, parseFields(t, n));
  return types;
}

function parseFields(body, owner) {
  const pkg = owner.includes('/') ? owner.split('/')[0] : '';
  const fields = [];
  for (const raw of body.split('\n')) {
    const line = raw.replace(/#.*$/, '').trim();
    if (!line) continue;
    const m = /^([A-Za-z_][\w/]*)(<=\d+)?(\[(<=)?(\d*)\])?\s+([A-Za-z_]\w*)\s*(=)?/.exec(line);
    if (!m) continue;
    if (m[7]) continue;                              // constant (NAME = value)
    let type = m[1];
    const array = !!m[3], bounded = !!m[4], length = m[5] ? Number(m[5]) : null;
    if (type === 'Header') type = 'std_msgs/Header';
    const primitive = Object.hasOwn(PRIM, type);
    if (!primitive && !type.includes('/')) type = `${pkg}/${type}`;
    fields.push({name: m[6], type: canonical(type), primitive,
      array, fixed: array && !bounded && length != null ? length : null});
  }
  return fields;
}

class CdrReader {
  constructor(bytes) {
    this.bytes = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    if (this.bytes.byteLength < 4) throw Error('CDR message is shorter than its encapsulation header');
    const kind = this.bytes[1];
    if (this.bytes[0] !== 0 || kind > 1) throw Error(`Unsupported CDR encapsulation 0x${this.bytes[0].toString(16).padStart(2, '0')}${kind.toString(16).padStart(2, '0')} (only plain CDR is decoded)`);
    this.le = kind === 1;
    this.view = new DataView(this.bytes.buffer, this.bytes.byteOffset, this.bytes.byteLength);
    this.pos = 4;
  }
  align(n) { const r = (this.pos - 4) % n; if (r) this.pos += n - r; }
  need(n) { if (this.pos + n > this.bytes.byteLength) throw Error(`Truncated CDR message (need ${n} bytes at ${this.pos}, have ${this.bytes.byteLength})`); }
  prim(type) {
    const size = PRIM[type];
    this.align(size); this.need(size);
    const v = this.view, p = this.pos, le = this.le; this.pos += size;
    switch (type) {
      case 'bool': return v.getUint8(p) !== 0;
      case 'byte': case 'char': case 'uint8': return v.getUint8(p);
      case 'int8': return v.getInt8(p);
      case 'int16': return v.getInt16(p, le);
      case 'uint16': return v.getUint16(p, le);
      case 'int32': return v.getInt32(p, le);
      case 'uint32': return v.getUint32(p, le);
      case 'float32': return v.getFloat32(p, le);
      case 'float64': return v.getFloat64(p, le);
      case 'int64': { const b = v.getBigInt64(p, le); return exact64(b); }
      case 'uint64': { const b = v.getBigUint64(p, le); return exact64(b); }
      case 'string': case 'wstring': { this.pos -= size; return this.string(type === 'wstring'); }
      default: throw Error(`Unknown CDR primitive ${type}`);
    }
  }
  u32() { this.align(4); this.need(4); const n = this.view.getUint32(this.pos, this.le); this.pos += 4; return n; }
  string(wide = false) {
    const n = this.u32();
    if (wide) { this.need(n * 4); const s = []; for (let i = 0; i < n; i++) s.push(this.view.getUint32(this.pos + i * 4, this.le)); this.pos += n * 4; return String.fromCodePoint(...s.filter(Boolean)); }
    this.need(n);
    const end = n && this.bytes[this.pos + n - 1] === 0 ? n - 1 : n;
    const s = TEXT.decode(this.bytes.subarray(this.pos, this.pos + end)); this.pos += n; return s;
  }
  bytesOf(n) { this.need(n); const b = this.bytes.subarray(this.pos, this.pos + n); this.pos += n; return b; }
}
const TEXT = new TextDecoder();
function exact64(b) { const n = Number(b); return Number.isSafeInteger(n) ? n : b.toString(); }

function decodeType(r, types, type, depth = 0) {
  if (depth > 32) throw Error('ROS 2 message nesting is too deep');
  const fields = types.get(type);
  if (!fields) throw Error(`Schema has no definition for ${type}`);
  const out = {};
  for (const f of fields) out[f.name] = decodeField(r, types, f, depth);
  return out;
}
function decodeField(r, types, f, depth) {
  if (!f.array) return f.primitive ? r.prim(f.type) : decodeType(r, types, f.type, depth + 1);
  const n = f.fixed != null ? f.fixed : r.u32();
  if (f.primitive && ['uint8', 'byte', 'char'].includes(f.type)) return r.bytesOf(n);
  if (f.primitive && f.type === 'float64' && n > 0) {      // fast path: covariances, point arrays
    r.align(8); r.need(n * 8); const a = new Array(n);
    for (let i = 0; i < n; i++) a[i] = r.view.getFloat64(r.pos + i * 8, r.le);
    r.pos += n * 8; return a;
  }
  const a = new Array(n);
  for (let i = 0; i < n; i++) a[i] = f.primitive ? r.prim(f.type) : decodeType(r, types, f.type, depth + 1);
  return a;
}

const compiled = new Map();
/** Decoder for one schema (cached by name + text). Returns bytes → plain object. */
export function ros2Decoder(schemaName, schemaText) {
  const text = typeof schemaText === 'string' ? schemaText : schemaText ? TEXT.decode(schemaText) : '';
  const key = canonical(schemaName) + '\u0000' + text;
  let fn = compiled.get(key);
  if (!fn) {
    const types = parseRos2Schema(schemaName, text), main = canonical(schemaName);
    if (!types.get(main)?.length) { if (!KNOWN[main]) throw Error(`ROS 2 schema ${schemaName} has no field definitions`); types.delete(main); }
    for (const [n, t] of Object.entries(KNOWN)) if (!types.has(n)) for (const [m, f] of parseRos2Schema(n, t)) if (!types.has(m)) types.set(m, f);
    fn = bytes => { const r = new CdrReader(bytes); return decodeType(r, types, main); };
    compiled.set(key, fn);
  }
  return fn;
}

/** True when a channel carries ROS 2 CDR (schema `pkg/msg/Type` or a ros2msg/ros2idl schema). */
export function isRos2Channel(schemaName, messageEncoding, schemaEncoding) {
  if (String(messageEncoding || '') !== 'cdr') return false;
  if (/^ros2(msg|idl)$/.test(String(schemaEncoding || ''))) return true;
  return /^[A-Za-z_]\w*\/msg\/[A-Za-z_]\w*$/.test(String(schemaName || ''));
}

// Built-in definitions for the standard types, used when a channel's schema text is absent
// (schema id 0 / stripped summaries). The recorded schema text always wins when present.
const HEADER = 'builtin_interfaces/Time stamp\nstring frame_id';
const POSE = 'geometry_msgs/Point position\ngeometry_msgs/Quaternion orientation';
const KNOWN = {
  'std_msgs/Header': HEADER,
  'std_msgs/Float32': 'float32 data', 'std_msgs/Float64': 'float64 data', 'std_msgs/String': 'string data',
  'std_msgs/ColorRGBA': 'float32 r\nfloat32 g\nfloat32 b\nfloat32 a',
  'geometry_msgs/Point': 'float64 x\nfloat64 y\nfloat64 z',
  'geometry_msgs/Vector3': 'float64 x\nfloat64 y\nfloat64 z',
  'geometry_msgs/Quaternion': 'float64 x\nfloat64 y\nfloat64 z\nfloat64 w',
  'geometry_msgs/Pose': POSE,
  'geometry_msgs/Transform': 'geometry_msgs/Vector3 translation\ngeometry_msgs/Quaternion rotation',
  'geometry_msgs/TransformStamped': `std_msgs/Header header\nstring child_frame_id\ngeometry_msgs/Transform transform`,
  'geometry_msgs/PoseStamped': 'std_msgs/Header header\ngeometry_msgs/Pose pose',
  'geometry_msgs/PoseWithCovariance': 'geometry_msgs/Pose pose\nfloat64[36] covariance',
  'geometry_msgs/Twist': 'geometry_msgs/Vector3 linear\ngeometry_msgs/Vector3 angular',
  'geometry_msgs/TwistWithCovariance': 'geometry_msgs/Twist twist\nfloat64[36] covariance',
  'geometry_msgs/QuaternionStamped': 'std_msgs/Header header\ngeometry_msgs/Quaternion quaternion',
  'geometry_msgs/Vector3Stamped': 'std_msgs/Header header\ngeometry_msgs/Vector3 vector',
  'nav_msgs/Odometry': 'std_msgs/Header header\nstring child_frame_id\ngeometry_msgs/PoseWithCovariance pose\ngeometry_msgs/TwistWithCovariance twist',
  'nav_msgs/Path': 'std_msgs/Header header\ngeometry_msgs/PoseStamped[] poses',
  'tf2_msgs/TFMessage': 'geometry_msgs/TransformStamped[] transforms',
  'sensor_msgs/CompressedImage': 'std_msgs/Header header\nstring format\nuint8[] data',
  'sensor_msgs/Image': 'std_msgs/Header header\nuint32 height\nuint32 width\nstring encoding\nuint8 is_bigendian\nuint32 step\nuint8[] data',
  'sensor_msgs/NavSatStatus': 'int8 status\nuint16 service',
  'sensor_msgs/NavSatFix': 'std_msgs/Header header\nsensor_msgs/NavSatStatus status\nfloat64 latitude\nfloat64 longitude\nfloat64 altitude\nfloat64[9] position_covariance\nuint8 position_covariance_type',
  'sensor_msgs/Imu': 'std_msgs/Header header\ngeometry_msgs/Quaternion orientation\nfloat64[9] orientation_covariance\ngeometry_msgs/Vector3 angular_velocity\nfloat64[9] angular_velocity_covariance\ngeometry_msgs/Vector3 linear_acceleration\nfloat64[9] linear_acceleration_covariance',
  'sensor_msgs/CameraInfo': 'std_msgs/Header header\nuint32 height\nuint32 width\nstring distortion_model\nfloat64[] d\nfloat64[9] k\nfloat64[9] r\nfloat64[12] p\nuint32 binning_x\nuint32 binning_y\nsensor_msgs/RegionOfInterest roi',
  'sensor_msgs/RegionOfInterest': 'uint32 x_offset\nuint32 y_offset\nuint32 height\nuint32 width\nbool do_rectify',
  'visualization_msgs/Marker': 'std_msgs/Header header\nstring ns\nint32 id\nint32 type\nint32 action\ngeometry_msgs/Pose pose\ngeometry_msgs/Vector3 scale\nstd_msgs/ColorRGBA color\nbuiltin_interfaces/Duration lifetime\nbool frame_locked\ngeometry_msgs/Point[] points\nstd_msgs/ColorRGBA[] colors\nstring texture_resource\nsensor_msgs/CompressedImage texture\nvisualization_msgs/UVCoordinate[] uv_coordinates\nstring text\nstring mesh_resource\nvisualization_msgs/MeshFile mesh_file\nbool mesh_use_embedded_materials',
  'visualization_msgs/UVCoordinate': 'float32 u\nfloat32 v',
  'visualization_msgs/MeshFile': 'string filename\nuint8[] data',
  'visualization_msgs/MarkerArray': 'visualization_msgs/Marker[] markers',
};

/** Exact header stamp → nanoseconds as a decimal string. */
export function stampNs(stamp) {
  if (!stamp) return null;
  return (BigInt(stamp.sec) * 1_000_000_000n + BigInt(stamp.nanosec)).toString();
}
const vec = v => ({x: v.x, y: v.y, z: v.z});
const quat = q => ({x: q.x, y: q.y, z: q.z, w: q.w});
export const MARKER_TYPES = Object.freeze(['ARROW', 'CUBE', 'SPHERE', 'CYLINDER', 'LINE_STRIP', 'LINE_LIST', 'CUBE_LIST', 'SPHERE_LIST', 'POINTS', 'TEXT_VIEW_FACING', 'MESH_RESOURCE', 'TRIANGLE_LIST', 'ARROW_STRIP']);

/**
 * Decoded ROS 2 message → the shape Studio's viewers already consume:
 *   CompressedImage → {encoding:'jpeg'|'png', compressed, data, format}    (transport PRE pane)
 *   Image           → {width, height, encoding, step, data}                 (preview-pixels / depth)
 *   Odometry, PoseStamped, TransformStamped → {translation, rotation, frame_id, child_frame_id}
 *   NavSatFix       → {lat, lon, alt, status, fix}                           (telemetry / pose map)
 *   Marker          → {markerType, points:Float64Array xyz, colors, pose, scale, color}
 * Every view keeps `ros2Type`, `frame_id`, `stampNs` and the full decoded message as `msg`
 * (except the image views, whose bytes are already the payload).
 */
export function ros2View(schemaName, msg) {
  const type = canonical(schemaName), h = msg?.header, base = {ros2Type: type, frame_id: h?.frame_id ?? '', stampNs: stampNs(h?.stamp)};
  switch (type) {
    case 'sensor_msgs/CompressedImage': {
      const f = String(msg.format || '');
      const encoding = /compressedDepth/i.test(f) ? null : /jpe?g/i.test(f) ? 'jpeg' : /png/i.test(f) ? 'png' : sniffImage(msg.data);
      if (!encoding) return {...base, type, supported: false, format: f, bytes: msg.data.byteLength};
      return {...base, type, encoding, format: f, compressed: true, data: msg.data};
    }
    case 'sensor_msgs/Image':
      return {...base, type, width: msg.width, height: msg.height, encoding: msg.encoding, step: msg.step, is_bigendian: msg.is_bigendian, data: msg.data};
    case 'nav_msgs/Odometry':
      return {...base, child_frame_id: msg.child_frame_id, translation: vec(msg.pose.pose.position), rotation: quat(msg.pose.pose.orientation),
        twist: {linear: vec(msg.twist.twist.linear), angular: vec(msg.twist.twist.angular)}, scale_source: 'metric', msg};
    case 'geometry_msgs/PoseStamped':
      return {...base, translation: vec(msg.pose.position), rotation: quat(msg.pose.orientation), msg};
    case 'geometry_msgs/TransformStamped':
      return {...base, child_frame_id: msg.child_frame_id, translation: vec(msg.transform.translation), rotation: quat(msg.transform.rotation), msg};
    case 'geometry_msgs/QuaternionStamped':
      return {...base, rotation: quat(msg.quaternion), msg};
    case 'geometry_msgs/Vector3Stamped':
      return {...base, vector: vec(msg.vector), msg};
    case 'sensor_msgs/NavSatFix': {
      const fix = msg.status.status >= 0 && Number.isFinite(msg.latitude) && Number.isFinite(msg.longitude) && !(msg.latitude === 0 && msg.longitude === 0);
      return {...base, lat: msg.latitude, lon: msg.longitude, alt: msg.altitude, status: msg.status.status, service: msg.status.service, fix, msg};
    }
    case 'visualization_msgs/Marker': return {...base, ...markerView(msg)};
    case 'nav_msgs/Path':
      return {...base, poses: msg.poses.map(p => ({stampNs: stampNs(p.header.stamp), translation: vec(p.pose.position), rotation: quat(p.pose.orientation)}))};
    default: return {...base, msg};
  }
}
function sniffImage(b) {
  if (b?.[0] === 0xff && b[1] === 0xd8) return 'jpeg';
  if (b?.[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) return 'png';
  return null;
}
export function markerView(m) {
  const n = m.points.length, points = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) { const p = m.points[i]; points[i * 3] = p.x; points[i * 3 + 1] = p.y; points[i * 3 + 2] = p.z; }
  let colors = null;
  if (m.colors.length === n && n) { colors = new Float32Array(n * 4); for (let i = 0; i < n; i++) { const c = m.colors[i]; colors.set([c.r, c.g, c.b, c.a], i * 4); } }
  return {ns: m.ns, id: m.id, markerType: MARKER_TYPES[m.type] || `TYPE_${m.type}`, action: m.action === 0 ? 'ADD' : m.action === 2 ? 'DELETE' : m.action === 3 ? 'DELETEALL' : `ACTION_${m.action}`,
    pose: {translation: vec(m.pose.position), rotation: quat(m.pose.orientation)}, scale: vec(m.scale), color: {r: m.color.r, g: m.color.g, b: m.color.b, a: m.color.a},
    frameLocked: m.frame_locked, lifetimeNs: stampNs(m.lifetime), points, colors, text: m.text};
}

/** One-call decode for an MCAP channel: (schema {name, encoding, data}, channel, bytes) → view. */
export function decodeRos2Message(schema, bytes) {
  const decode = ros2Decoder(schema?.name, schema?.data);
  return ros2View(schema?.name, decode(bytes));
}
