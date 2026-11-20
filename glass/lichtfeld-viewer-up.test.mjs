import {test} from 'node:test';
import assert from 'node:assert/strict';
import {worldUpFromCameras} from './lichtfeld-viewer.mjs';

// COLMAP qvec = world->camera [w,x,y,z]. Identity: camera up (-Y optical) is world -Y.
test('worldUpFromCameras reads the up axis from camera orientations', () => {
  assert.equal(worldUpFromCameras([{qvec: [1, 0, 0, 0]}, {qvec: [1, 0, 0, 0]}]), '-y');
  // 180° about X: camera up maps to world +Y (an upright camera in a Y-up world).
  assert.equal(worldUpFromCameras([{qvec: [0, 1, 0, 0]}, {qvec: [0, 1, 0, 0]}]), '+y');
  // 90° about X: camera up lies along world Z, so neither +Y nor -Y.
  const h = Math.SQRT1_2;
  assert.equal(worldUpFromCameras([{qvec: [h, h, 0, 0]}]), null);
});
