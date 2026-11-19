import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {ros2Decoder, ros2View, decodeRos2Message, isRos2Channel, parseRos2Schema, stampNs} from './ros2-cdr.js';

import {CdrWriter} from './ros2-cdr-fixture.mjs';
const dec = (type, bytes, text = '') => ros2View(type, ros2Decoder(type, text)(bytes));

test('CompressedImage (jpeg, colour or mono) decodes to the PRE-pane image shape with an exact stamp', () => {
  const jpeg = [0xff, 0xd8, 0xff, 0xe0, 1, 2, 3, 0xff, 0xd9];
  const b = new CdrWriter().header(1795114708, 652849365, 'd455_infra1_optical_frame').str('jpeg').bytes(jpeg).out();
  const v = dec('sensor_msgs/msg/CompressedImage', b);
  assert.equal(v.encoding, 'jpeg'); assert.equal(v.compressed, true); assert.deepEqual([...v.data], jpeg);
  assert.equal(v.frame_id, 'd455_infra1_optical_frame'); assert.equal(v.stampNs, '1795114708652849365');
  // format string absent → sniffed from the bytes; compressedDepth refused as an image
  assert.equal(dec('sensor_msgs/msg/CompressedImage', new CdrWriter().header(0, 0, '').str('').bytes(jpeg).out()).encoding, 'jpeg');
  assert.equal(dec('sensor_msgs/msg/CompressedImage', new CdrWriter().header(0, 0, '').str('16UC1; compressedDepth').bytes([0x89, 0x50]).out()).supported, false);
});

test('NavSatFix: status int8 + uint16 then float64 alignment; NO_FIX and 0/0 are not fixes', () => {
  const nofix = new CdrWriter().header(5, 6, 'm210/gps').i8(-1).u16(1).f64(0).f64(0).f64(125.36); for (let i = 0; i < 9; i++) nofix.f64(0); nofix.u8(0);
  const v = dec('sensor_msgs/msg/NavSatFix', nofix.out());
  assert.equal(v.status, -1); assert.equal(v.service, 1); assert.equal(v.alt, 125.36); assert.equal(v.fix, false);
  const fix = new CdrWriter().header(5, 6, 'gps').i8(0).u16(1).f64(25.79).f64(-80.13).f64(3); for (let i = 0; i < 9; i++) fix.f64(i); fix.u8(2);
  const f = dec('sensor_msgs/msg/NavSatFix', fix.out());
  assert.equal(f.fix, true); assert.equal(f.lat, 25.79); assert.equal(f.lon, -80.13); assert.deepEqual(f.msg.position_covariance, [0, 1, 2, 3, 4, 5, 6, 7, 8]); assert.equal(f.msg.position_covariance_type, 2);
});

test('Imu, QuaternionStamped, Vector3Stamped, Float32', () => {
  const imu = new CdrWriter().header(1, 2, 'd455_imu_optical_frame').quat(0, 0, 0, 0); for (let i = 0; i < 9; i++) imu.f64(i === 0 ? -1 : 0);
  imu.vec(.1, .2, .3); for (let i = 0; i < 9; i++) imu.f64(.01); imu.vec(0.23, -9.21, -2.91); for (let i = 0; i < 9; i++) imu.f64(.01);
  const v = dec('sensor_msgs/msg/Imu', imu.out());
  assert.deepEqual(v.msg.linear_acceleration, {x: 0.23, y: -9.21, z: -2.91}); assert.equal(v.msg.orientation_covariance[0], -1);
  assert.deepEqual(dec('geometry_msgs/msg/QuaternionStamped', new CdrWriter().header(1, 2, 'm210/body_flu').quat(.1, .2, .3, .9).out()).rotation, {x: .1, y: .2, z: .3, w: .9});
  assert.deepEqual(dec('geometry_msgs/msg/Vector3Stamped', new CdrWriter().header(1, 2, 'm210/ground_enu').vec(1, 2, 3).out()).vector, {x: 1, y: 2, z: 3});
  assert.ok(Math.abs(dec('std_msgs/msg/Float32', new CdrWriter().f32(0.2893968).out()).msg.data - 0.2893968) < 1e-6);
});

test('Odometry → pose view (child frame kept, metric) and Path', () => {
  const o = new CdrWriter().header(10, 20, 'slam_odom').str('slam_cuvslam17_vio').vec(1, 2, 3).quat(0, 0, .7071, .7071);
  for (let i = 0; i < 36; i++) o.f64(0); o.vec(.5, 0, 0).vec(0, 0, .1); for (let i = 0; i < 36; i++) o.f64(0);
  const v = dec('nav_msgs/msg/Odometry', o.out());
  assert.equal(v.frame_id, 'slam_odom'); assert.equal(v.child_frame_id, 'slam_cuvslam17_vio');
  assert.deepEqual(v.translation, {x: 1, y: 2, z: 3}); assert.equal(v.rotation.w, .7071); assert.equal(v.twist.linear.x, .5); assert.equal(v.scale_source, 'metric');
  const p = new CdrWriter().header(10, 20, 'slam_odom').u32(2);
  p.header(10, 1, 'slam_odom').vec(0, 0, 0).quat(0, 0, 0, 1); p.header(10, 2, 'slam_odom').vec(1, 0, 0).quat(0, 0, 0, 1);
  const path = dec('nav_msgs/msg/Path', p.out());
  assert.equal(path.poses.length, 2); assert.equal(path.poses[1].translation.x, 1); assert.equal(path.poses[1].stampNs, '10000000002');
});

test('TFMessage: sequence of TransformStamped', () => {
  const w = new CdrWriter().u32(2);
  w.header(1, 0, 'slam_odom').str('cuvslam17_stereo_camera').vec(-.99, .21, -1.67).quat(-.05, .04, .001, .997);
  w.header(1, 0, 'slam_odom').str('cuvslam17_vio_camera').vec(0, 0, 0).quat(0, 0, 0, 1);
  const v = dec('tf2_msgs/msg/TFMessage', w.out());
  assert.deepEqual(v.msg.transforms.map(t => t.child_frame_id), ['cuvslam17_stereo_camera', 'cuvslam17_vio_camera']);
  assert.equal(v.msg.transforms[0].transform.translation.z, -1.67);
});

function marker(type, points, {colors = []} = {}) {
  const w = new CdrWriter().header(3, 4, 'slam_odom').str('cuvslam17_stereo').i32(0).i32(type).i32(0).vec(0, 0, 0).quat(0, 0, 0, 1).vec(.06, .06, .06)
    .f32(1).f32(.95).f32(.3).f32(1).i32(0).u32(0).u8(0).u32(points.length);
  for (const p of points) w.vec(...p);
  w.u32(colors.length); for (const c of colors) w.f32(c[0]).f32(c[1]).f32(c[2]).f32(c[3]);
  w.str('').header(0, 0, '').str('').bytes([]).u32(0).str('').str('').str('').bytes([]).u8(0);
  return w.out();
}
test('Marker: POINTS, LINE_STRIP, SPHERE_LIST, CUBE_LIST with per-point colours (full Iron/Jazzy layout)', () => {
  for (const [type, name] of [[8, 'POINTS'], [4, 'LINE_STRIP'], [7, 'SPHERE_LIST'], [6, 'CUBE_LIST'], [5, 'LINE_LIST']]) {
    const v = dec('visualization_msgs/msg/Marker', marker(type, [[1, 2, 3], [4, 5, 6]], {colors: type === 6 ? [[1, 0, 0, 1], [0, 1, 0, 1]] : []}));
    assert.equal(v.markerType, name); assert.equal(v.action, 'ADD'); assert.deepEqual([...v.points], [1, 2, 3, 4, 5, 6]);
    assert.equal(v.scale.x, .06); assert.ok(Math.abs(v.color.g - .95) < 1e-6);
    if (type === 6) assert.deepEqual([...v.colors], [1, 0, 0, 1, 0, 1, 0, 1]); else assert.equal(v.colors, null);
  }
});

test('the recorded ros2msg schema text drives the decoder (constants, defaults, MSG: blocks)', () => {
  const text = 'int8 STATUS_FIX = 0\nstd_msgs/Header header\nint8 status -2 # default\nfloat64 x 0\nuint8[4] tag\nstring<=8 name\n================================================================================\nMSG: std_msgs/Header\nbuiltin_interfaces/Time stamp\nstring frame_id\n';
  const types = parseRos2Schema('my_pkg/msg/Thing', text);
  assert.deepEqual(types.get('my_pkg/Thing').map(f => f.name), ['header', 'status', 'x', 'tag', 'name']);
  const b = new CdrWriter().header(1, 2, 'f').i8(-2).f64(7).u8(1).u8(2).u8(3).u8(4).str('abc').out();
  const v = ros2Decoder('my_pkg/msg/Thing', text)(b);
  assert.equal(v.status, -2); assert.equal(v.x, 7); assert.deepEqual([...v.tag], [1, 2, 3, 4]); assert.equal(v.name, 'abc');
});

test('big-endian CDR, truncated payloads and non-ROS channels', () => {
  const b = new CdrWriter({littleEndian: false}).header(1, 2, 'x').vec(1, 2, 3).out();
  assert.deepEqual(dec('geometry_msgs/msg/Vector3Stamped', b).vector, {x: 1, y: 2, z: 3});
  assert.throws(() => dec('geometry_msgs/msg/Vector3Stamped', b.subarray(0, b.length - 3)), /Truncated CDR/);
  assert.throws(() => dec('geometry_msgs/msg/Vector3Stamped', Uint8Array.of(0, 2, 0, 0)), /Unsupported CDR encapsulation/);
  assert.equal(isRos2Channel('sensor_msgs/msg/Imu', 'cdr', 'ros2msg'), true);
  assert.equal(isRos2Channel('arachnid.sensor.ColorImage', 'cdr', 'jsonschema'), false);
  assert.equal(isRos2Channel('sensor_msgs/Image', 'ros1', 'ros1msg'), false);
  assert.equal(stampNs({sec: 1795114708, nanosec: 652849365}), '1795114708652849365');
});

const REAL = process.env.ROS2_MCAP || '/Users/ben/Downloads/slam_playback.layout/wag5a3_playback.mcap';
test('real ROS 2 recording: the first message of every topic decodes with its recorded schema', {skip: !fs.existsSync(REAL) && 'recording not present'}, async () => {
  const {openSparseMcap} = await import('./mcap-sparse.mjs');
  const m = await openSparseMcap(REAL);
  try {
    const seen = {};
    for (const ch of m.channels.values()) {
      const tl = await m.timeline(ch.id); if (!tl.length) continue;
      const msg = await m.message(tl[0]), v = decodeRos2Message(m.schemas.get(ch.schemaId), msg.data);
      seen[ch.topic] = v.markerType || v.encoding || (v.translation ? 'pose' : v.lat !== undefined ? 'gps' : v.ros2Type);
      assert.equal(msg.logTime > 1_700_000_000_000_000_000n, true);
    }
    assert.equal(seen['/playback/ir_left/compressed'], 'jpeg');
    assert.equal(seen['/slam/cuvslam17_stereo/map'], 'POINTS');
    assert.equal(seen['/slam/cuvslam17_stereo/track'], 'LINE_STRIP');
    assert.equal(seen['/slam/cuvslam17_vio/odometry'], 'pose');
    assert.equal(seen['/m210/gps_position'], 'gps');
  } finally { await m.close(); }
});

test('Studio decodeMessage routes ROS 2 CDR channels to the generic decoder; GPS helpers', async () => {
  const {decodeMessage, navSatTrack, velocityTrack} = await import('./review-data.js');
  const src = {channels: new Map([[1, {topic: '/playback/ir_left/compressed', schemaId: 5, messageEncoding: 'cdr'}]]), schemas: new Map([[5, {name: 'sensor_msgs/msg/CompressedImage', encoding: 'ros2msg', data: new Uint8Array()}]])};
  const jpeg = [0xff, 0xd8, 0xff, 0xd9];
  const v = decodeMessage(src, 1, {data: new CdrWriter().header(1, 2, 'd455_infra1_optical_frame').str('jpeg').bytes(jpeg).out()});
  assert.equal(v.encoding, 'jpeg'); assert.deepEqual([...v.data], jpeg);
  const none = navSatTrack([{timeSec: 0, data: {fix: false, status: -1}}, {timeSec: 1, data: {fix: false, status: -1}}], '/m210/gps_position');
  assert.equal(none.frames.length, 0); assert.match(none.source, /no GPS fix in 2 messages/);
  const fix = navSatTrack([{timeSec: 0, data: {fix: true, lat: 25, lon: -80, alt: 5}}, {timeSec: 1, data: {fix: true, lat: 25.0001, lon: -80, alt: 6}}]);
  assert.equal(fix.frames.length, 2); assert.ok(Math.abs(fix.frames[1].enu[1] - 11.06) < .05);
  const dr = velocityTrack([{timeSec: 0, v: [1, 0, 0]}, {timeSec: 1, v: [1, 0, 0]}, {timeSec: 2, v: [0, 0, 0]}], [{timeSec: 0, value: 1}, {timeSec: 2, value: 3}]);
  assert.equal(dr.local, true); assert.equal(dr.deadReckoned, true); assert.deepEqual(dr.frames[2].enu, [2, 0, 2]);
});
