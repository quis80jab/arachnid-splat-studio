// One decoder for a capture's IMAGE messages, whatever wrote the recording:
//
//   * Arachnid MCAP (JSON or Arachnid CDR schemas)      → reader/scan-viewer.js decodeArachnidPayload
//   * ROS 1 (bag records, or MCAP channels tagged ros1)  → app lib/rosbag.mjs, with bounded layout checks
//   * ROS 2 CDR (sensor_msgs/msg/CompressedImage, Image) → ros2-cdr.js (recorded schema text, else built-ins)
//
// Every branch returns the shape the model-node / recovery code already consumes:
//   compressed → {encoding:'jpeg'|'png', data, compressed:true}
//   raw        → {width, height, encoding, step, data, is_bigendian?}
// Anything that is not an image (or an unsupported compressed format) throws with a reason,
// instead of falling through to JSON.parse on binary bytes.
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {APP} from './weave.mjs';
import {decodeArachnidPayload} from './reader/scan-viewer.js';
import {isRos2Channel, ros2Decoder} from './ros2-cdr.js';

const ros = await import(pathToFileURL(path.join(APP, 'lib/rosbag.mjs')));
export const imageDecodeError = (message, status = 422) => Object.assign(Error(message), {status, statusCode: status});
const canonical = type => String(type || '').replace('/msg/', '/');
const IMAGE_TYPES = new Set(['sensor_msgs/Image', 'sensor_msgs/CompressedImage']);
const asBuffer = data => Buffer.isBuffer(data) ? data : Buffer.from(data.buffer ?? data, data.byteOffset ?? 0, data.byteLength ?? data.length);

function stringEnd(bytes, offset) {
  if (offset + 4 > bytes.length) throw imageDecodeError('Truncated ROS string');
  const end = offset + 4 + bytes.readUInt32LE(offset);
  if (end > bytes.length) throw imageDecodeError('Truncated ROS string data');
  return end;
}
function compressedEncoding(format, data) {
  const f = String(format || '');
  if (/compressedDepth/i.test(f)) return null;
  if (/jpe?g/i.test(f)) return 'jpeg';
  if (/png/i.test(f)) return 'png';
  // Some writers leave `format` empty: trust the magic bytes, never guess.
  if (data?.[0] === 0xff && data[1] === 0xd8) return 'jpeg';
  if (data?.[0] === 0x89 && data[1] === 0x50 && data[2] === 0x4e && data[3] === 0x47) return 'png';
  return null;
}

/** ROS 1 wire bytes (bag record or MCAP `ros1` channel) of sensor_msgs/Image or CompressedImage. */
export function decodeRos1Image(type, data) {
  const bytes = asBuffer(data), name = canonical(type);
  if (!IMAGE_TYPES.has(name)) throw imageDecodeError(`Selected ROS topic is not an image (${type || 'no schema'})`);
  if (bytes.length < 16) throw imageDecodeError('Truncated ROS image header');
  const headerEnd = stringEnd(bytes, 12);
  if (name === 'sensor_msgs/CompressedImage') {
    const offset = stringEnd(bytes, headerEnd);
    // iPad writers pad records past the declared fields; the declared data must still fit.
    if (offset + 4 > bytes.length || offset + 4 + bytes.readUInt32LE(offset) > bytes.length) throw imageDecodeError('Truncated ROS compressed image');
    const image = ros.decodeRosCompressedImage(bytes), encoding = compressedEncoding(image.format, image.data);
    if (!encoding) throw imageDecodeError(`Unsupported ROS compressed image format ${JSON.stringify(image.format)}`);
    return {encoding, data: image.data, compressed: true};
  }
  const offset = stringEnd(bytes, headerEnd + 8);
  if (offset + 9 > bytes.length || bytes[offset] > 1) throw imageDecodeError('Truncated or invalid ROS image layout');
  const length = bytes.readUInt32LE(offset + 5);
  if (offset + 9 + length > bytes.length) throw imageDecodeError('Truncated ROS image data');
  const image = ros.decodeRosImage(bytes);
  if (image.step * image.height > length) throw imageDecodeError('Incomplete ROS image rows');
  return {...image, is_bigendian: bytes[offset]};
}

/** ROS 2 CDR body (with its 4-byte encapsulation header) of sensor_msgs/msg/Image or CompressedImage. */
export function decodeRos2Image(schemaName, schemaText, data) {
  const name = canonical(schemaName);
  if (!IMAGE_TYPES.has(name)) throw imageDecodeError(`Selected ROS 2 topic is not an image (${schemaName || 'no schema'})`);
  let msg;
  try { msg = ros2Decoder(schemaName, schemaText)(data instanceof Uint8Array ? data : new Uint8Array(data)); }
  catch (error) { throw imageDecodeError(`Could not decode ROS 2 ${name}: ${error.message}`); }
  const payload = msg?.data instanceof Uint8Array ? Buffer.from(msg.data.buffer, msg.data.byteOffset, msg.data.byteLength) : null;
  if (!payload) throw imageDecodeError(`ROS 2 ${name} has no data`);
  if (name === 'sensor_msgs/CompressedImage') {
    const encoding = compressedEncoding(msg.format, payload);
    if (!encoding) throw imageDecodeError(`Unsupported ROS 2 compressed image format ${JSON.stringify(msg.format)}`);
    return {encoding, data: payload, compressed: true};
  }
  const {width, height, encoding, step} = msg;
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1 || !Number.isSafeInteger(step)) throw imageDecodeError('Invalid ROS 2 image dimensions');
  if (step * (height - 1) + width > payload.length) throw imageDecodeError('Incomplete ROS 2 image rows');
  return {width, height, encoding, step, data: payload, is_bigendian: msg.is_bigendian ? 1 : 0};
}

/** Which family a channel belongs to: 'ros1' | 'ros2' | 'arachnid'. */
export function captureImageFamily(schema, messageEncoding) {
  if (messageEncoding === 'ros1') return 'ros1';
  // Arachnid CDR schemas are dotted (arachnid.sensor.ColorImage) even when a writer tagged the schema ros2msg.
  if (/^arachnid\./.test(String(schema?.name || ''))) return 'arachnid';
  if (isRos2Channel(schema?.name, messageEncoding, schema?.encoding)) return 'ros2';
  return 'arachnid';
}

/**
 * Decode one image message from a capture channel.
 * `schema` = the MCAP schema record ({name, encoding, data}) or, for bags, {name}.
 * `messageEncoding` = the channel's message encoding ('ros1' for bags).
 */
export function decodeCaptureImage(schema, messageEncoding, data) {
  const family = captureImageFamily(schema, messageEncoding);
  if (family === 'ros1') return decodeRos1Image(schema?.name, data);
  if (family === 'ros2') return decodeRos2Image(schema?.name, schema?.data, data);
  return decodeArachnidPayload(schema?.name || '', messageEncoding, data);
}

/** Like decodeCaptureImage, but for any message (non-images pass through to the family's decoder):
 * ROS 1 CameraInfo is supported; ROS 2 non-image types return the decoded message. */
export function decodeCapturePayload(schema, messageEncoding, data) {
  const family = captureImageFamily(schema, messageEncoding), name = canonical(schema?.name);
  if (IMAGE_TYPES.has(name) && family !== 'arachnid') return decodeCaptureImage(schema, messageEncoding, data);
  if (family === 'ros1') {
    if (name === 'sensor_msgs/CameraInfo') return ros.decodeRosCameraInfo(asBuffer(data));
    throw imageDecodeError(`Unsupported ROS 1 message type ${schema?.name}`);
  }
  if (family === 'ros2') return ros2Decoder(schema?.name, schema?.data)(data instanceof Uint8Array ? data : new Uint8Array(data));
  return decodeArachnidPayload(schema?.name || '', messageEncoding, data);
}
