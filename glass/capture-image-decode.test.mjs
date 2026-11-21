import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {decodeCaptureImage, decodeCapturePayload, captureImageFamily, decodeRos1Image, decodeRos2Image} from './capture-image-decode.mjs';
import {readImageDimensions} from './depth-pipeline.mjs';
import {decodeRecoveryPayload} from './recovery-inputs.mjs';
import {CdrWriter} from './ros2-cdr-fixture.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
// A REAL message: the first /playback/color/compressed record of wag5a3_playback.mcap (ROS 2 CDR, ros2msg schema).
const REAL = fs.readFileSync(path.join(HERE, 'tests/wag5a3-color-compressed.cdr'));
const REAL_META = JSON.parse(fs.readFileSync(path.join(HERE, 'tests/wag5a3-color-compressed.schema.json'), 'utf8'));

test('a real ROS 2 CDR CompressedImage (wag5a3) decodes to a JPEG, not JSON.parse on binary', () => {
  assert.equal(captureImageFamily(REAL_META.schema, 'cdr'), 'ros2');
  const image = decodeCaptureImage(REAL_META.schema, REAL_META.messageEncoding, new Uint8Array(REAL));
  assert.equal(image.encoding, 'jpeg'); assert.equal(image.compressed, true);
  assert.deepEqual([...image.data.subarray(0, 3)], [0xff, 0xd8, 0xff]);
  const shape = readImageDimensions(Buffer.from(image.data));
  assert.ok(shape.width > 0 && shape.height > 0);
  // No schema text (stripped summary): the built-in definition still decodes it.
  assert.deepEqual(decodeCaptureImage({name: REAL_META.schema.name}, 'cdr', REAL).data, image.data);
  // COLMAP recovery shares the decoder.
  assert.equal(decodeRecoveryPayload(REAL_META.schema.name, 'cdr', REAL, REAL_META.schema).encoding, 'jpeg');
});

test('ROS 2 raw Image keeps width/height/step/encoding; rows must fit', () => {
  const px = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
  const raw = new CdrWriter().header(1, 2, 'cam').u32(2).u32(2).str('rgb8').u8(0).u32(6).bytes(px).out();
  const image = decodeCaptureImage({name: 'sensor_msgs/msg/Image'}, 'cdr', raw);
  assert.deepEqual({w: image.width, h: image.height, e: image.encoding, s: image.step}, {w: 2, h: 2, e: 'rgb8', s: 6});
  assert.deepEqual([...image.data], px);
  const short = new CdrWriter().header(1, 2, 'cam').u32(2).u32(2).str('rgb8').u8(0).u32(6).bytes(px.slice(0, 4)).out();
  assert.throws(() => decodeRos2Image('sensor_msgs/msg/Image', null, short), /Incomplete ROS 2 image rows/);
});

test('ROS 2 non-image or compressedDepth topics refuse with a reason', () => {
  assert.throws(() => decodeCaptureImage({name: 'nav_msgs/msg/Odometry'}, 'cdr', REAL), /not an image/);
  const depth = new CdrWriter().header(0, 0, '').str('16UC1; compressedDepth').bytes([0x89, 0x50, 0x4e, 0x47]).out();
  assert.throws(() => decodeCaptureImage({name: 'sensor_msgs/msg/CompressedImage'}, 'cdr', depth), /Unsupported ROS 2 compressed image format/);
  // Non-image ROS 2 payloads still decode through decodeCapturePayload.
  const f = new CdrWriter().f32(1.5).out();
  assert.equal(decodeCapturePayload({name: 'std_msgs/msg/Float32'}, 'cdr', f).data, 1.5);
});

function ros1Compressed(format, data, pad = 0) {
  const frame = Buffer.from('cam'), fmt = Buffer.from(format);
  const out = Buffer.alloc(12 + 4 + frame.length + 4 + fmt.length + 4 + data.length + pad);
  let o = 0; out.writeUInt32LE(7, o); o += 4; out.writeUInt32LE(5, o); o += 4; out.writeUInt32LE(6, o); o += 4;
  out.writeUInt32LE(frame.length, o); o += 4; frame.copy(out, o); o += frame.length;
  out.writeUInt32LE(fmt.length, o); o += 4; fmt.copy(out, o); o += fmt.length;
  out.writeUInt32LE(data.length, o); o += 4; Buffer.from(data).copy(out, o);
  return out;
}

test('ROS 1 CompressedImage (bag record or ros1 MCAP channel) decodes; writer padding is tolerated', () => {
  const jpeg = [0xff, 0xd8, 0xff, 0xe0, 1, 2, 0xff, 0xd9];
  assert.equal(captureImageFamily({name: 'sensor_msgs/CompressedImage'}, 'ros1'), 'ros1');
  assert.deepEqual([...decodeCaptureImage({name: 'sensor_msgs/CompressedImage'}, 'ros1', ros1Compressed('jpeg', jpeg)).data], jpeg);
  assert.equal(decodeRos1Image('sensor_msgs/CompressedImage', ros1Compressed('', jpeg, 3)).encoding, 'jpeg');
  assert.throws(() => decodeRos1Image('sensor_msgs/CompressedImage', ros1Compressed('jpeg', jpeg).subarray(0, 30)), /Truncated/);
});

test('Arachnid JSON payloads keep the existing decoder', () => {
  const body = Buffer.from(JSON.stringify({width: 1, height: 1, encoding: 'rgb8', step: 3, data: Buffer.from([1, 2, 3]).toString('base64')}));
  assert.equal(captureImageFamily({name: 'arachnid.sensor.Image', encoding: 'jsonschema'}, 'json'), 'arachnid');
  assert.equal(decodeCaptureImage({name: 'arachnid.sensor.Image', encoding: 'jsonschema'}, 'json', body).encoding, 'rgb8');
});
