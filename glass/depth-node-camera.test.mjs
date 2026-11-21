import test from 'node:test';
import assert from 'node:assert/strict';
import {readTopicCameraInfo} from './depth-node-camera.mjs';

const fakeRecording = (decodedFor) => async () => ({
  topics: ['/device_0/sensor_1/Color_0/image/data', '/device_0/sensor_1/Color_0/info/camera_info'],
  count: () => 1,
  async *messages(topic, {decode}) { yield {decoded: decodedFor(topic, decode)}; },
  close: async () => {},
});

test('CameraInfo is read with the payload decoder, not the image decoder', async () => {
  const open = fakeRecording((topic, decode) => {
    if (decode !== 'payload') throw Error('Selected ROS topic is not an image (sensor_msgs/CameraInfo)');
    return {width: 640, height: 480, fx: 380, fy: 381, cx: 320, cy: 240};
  });
  const camera = await readTopicCameraInfo({}, '/device_0/sensor_1/Color_0/image/data', undefined, open);
  assert.equal(camera.topic, '/device_0/sensor_1/Color_0/info/camera_info');
  assert.equal(camera.fx, 380);
  assert.equal(camera.width, 640);
});

test('an undecodable calibration topic yields null instead of failing the run', async () => {
  const open = fakeRecording(() => { throw Error('Unsupported ROS 1 message type'); });
  assert.equal(await readTopicCameraInfo({}, '/device_0/sensor_1/Color_0/image/data', undefined, open), null);
});
