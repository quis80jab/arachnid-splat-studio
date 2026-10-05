import test from 'node:test';
import assert from 'node:assert/strict';
import {mergeModelLists} from './compute-client.js';

const builtIn = [{id: 'rfdetr-seg-2xl-fasteners', file: 'rfdetr-seg-2xl-fasteners-768.onnx', kind: 'rfdetr-seg', task: 'segment'}, {id: 'da3-small-280x504', task: 'depth', file: 'da3-small-280x504.onnx'}];
const up = (over = {}) => ({id: 'u-rust-2263731c670', file: 'u-rust-2263731c670.onnx', kind: 'rfdetr-seg', sha256: 'a'.repeat(64), input: [432, 432], classes: ['rust'], uploaded: {by: 'admin'}, ...over});

test('uploaded models append after built-ins; built-ins win on id or file collisions', () => {
  const merged = mergeModelLists(builtIn, [up(), up({id: 'rfdetr-seg-2xl-fasteners'}), up({id: 'u-x-000000000000', file: 'rfdetr-seg-2xl-fasteners-768.onnx'})]);
  assert.deepEqual(merged.map(m => m.id), ['rfdetr-seg-2xl-fasteners', 'da3-small-280x504', 'u-rust-2263731c670']);
  assert.equal(merged[2].task, 'segment');
  assert.equal(merged[0].uploaded, undefined);
});
test('malformed uploaded rows are dropped, never break the list', () => {
  const bad = [null, up({kind: 'depth'}), up({id: 'u-a-1', file: '../x.onnx'}), up({id: 'u-a-2', file: 'u-a-2.onnx', sha256: 'nope'}), up({id: 'u-a-3', file: 'u-a-3.onnx', input: [432]}), up({id: 'u-a-4', file: 'u-a-4.onnx', classes: []})];
  assert.deepEqual(mergeModelLists(builtIn, bad).map(m => m.id), builtIn.map(m => m.id));
  assert.deepEqual(mergeModelLists(builtIn, undefined).length, 2);
});
