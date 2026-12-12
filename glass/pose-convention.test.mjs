import test from 'node:test';
import assert from 'node:assert/strict';
import {declaredPoseConvention, requestedPoseConvention, recordedPoseConvention, resolvePoseConvention} from './pose-convention.mjs';

const fakeOpen = channels => async () => ({reader: {channelsById: new Map(channels.map((c, i) => [i, {topic: c.topic, metadata: new Map(Object.entries(c.meta || {}))}]))}, close: async () => {}});

test('channel metadata text maps to a convention', () => {
  assert.equal(declaredPoseConvention('arkit (x right, y up, z back); camera->world'), 'arkit');
  assert.equal(declaredPoseConvention('optical'), 'optical');
  assert.equal(declaredPoseConvention(undefined), null);
  assert.equal(declaredPoseConvention('enu'), null);
});

test('only arkit/optical are accepted from the caller', () => {
  assert.equal(requestedPoseConvention(undefined), undefined);
  assert.equal(requestedPoseConvention('arkit'), 'arkit');
  assert.throws(() => requestedPoseConvention('ARKit'), /must be 'arkit' or 'optical'/);
});

test('wag5a3 case: ARKit track with no convention in the request resolves to arkit', async () => {
  const open = fakeOpen([{topic: '/arachnid/pose_color/colmap', meta: {camera_convention: 'arkit (x right, y up, z back); camera->world'}}]);
  const recorded = await recordedPoseConvention({kind: 'mcap', path: 'x'}, '/arachnid/pose_color/colmap', open);
  assert.equal(resolvePoseConvention(undefined, recorded, '/arachnid/pose_color/colmap'), 'arkit');
});

test('a request that contradicts the recording is refused', () => {
  assert.throws(() => resolvePoseConvention('optical', 'arkit', '/p'), /rotates every camera 180 degrees/);
});

test('no declaration and no request is refused instead of assuming optical', async () => {
  const recorded = await recordedPoseConvention({kind: 'mcap', path: 'x'}, '/arkit/pose', fakeOpen([{topic: '/arkit/pose'}]));
  assert.equal(recorded, null);
  assert.throws(() => resolvePoseConvention(undefined, recorded, '/arkit/pose'), /does not declare its camera axes/);
  assert.equal(await recordedPoseConvention({kind: 'bag', path: 'x'}, '/arkit/pose'), null);
});
