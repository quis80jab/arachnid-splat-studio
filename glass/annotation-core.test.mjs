import test from 'node:test';
import assert from 'node:assert/strict';
import {
  rasterizePolygon, traceContour, simplifyPolygon, instancesFromPrediction, instancesFromSemantic, filterInstances, countByClass,
  trainingClasses, classIndexMask, binaryClassMask, renderColored, yoloSegLabel, cocoPolygon, countsCsv, normalizeAnnotationSettings,
  tarHeader, tarSize, classColor, countsText,
} from './annotation-core.mjs';

const square = (x0, y0, x1, y1) => ({segments: {x: [x0, x1, x1, x0], y: [y0, y0, y1, y1]}});

test('polygon rasterization samples pixel centres and crops to the filled pixels', () => {
  const m = rasterizePolygon([[2, 3], [6, 3], [6, 5], [2, 5]], 10, 10);
  assert.deepEqual([m.x0, m.y0, m.w, m.h, m.area], [2, 3, 4, 2, 8]);
  assert.equal(rasterizePolygon([[1.1, 1.1], [1.4, 1.1], [1.4, 1.4]], 10, 10), null, 'no pixel centre inside');
  const clipped = rasterizePolygon([[-5, -5], [3, -5], [3, 3], [-5, 3]], 10, 10);
  assert.deepEqual([clipped.x0, clipped.y0, clipped.w, clipped.h], [0, 0, 3, 3]);
});

test('contour tracing returns the outer boundary of a component and simplification keeps its corners', () => {
  const data = new Uint8Array(5 * 4).fill(1), mask = {x0: 10, y0: 20, w: 5, h: 4, data, area: 20};
  const contour = traceContour(mask);
  assert.equal(contour.length, 14, 'perimeter pixels of a 5x4 block');
  assert.ok(contour.every(([x, y]) => x >= 10.5 && x <= 14.5 && y >= 20.5 && y <= 23.5));
  const simple = simplifyPolygon(contour);
  assert.equal(simple.length, 4);
  assert.deepEqual(traceContour({x0: 0, y0: 0, w: 1, h: 1, data: new Uint8Array([1])}), [[0.5, 0.5]]);
});

test('instance predictions become masks with native geometry; boxes are used when there is no polygon', () => {
  const prediction = {predictions: [
    {class: 0, confidence: .9, ...square(0, 0, 4, 4)},
    {class: 1, confidence: .3, box: {x1: 5, y1: 5, x2: 9, y2: 7}},
  ]};
  const all = instancesFromPrediction(prediction, {width: 10, height: 10, classCount: 2});
  assert.deepEqual(all.map(i => [i.classId, i.geometry, i.area, i.bbox.join(',')]), [[0, 'polygon', 16, '0,0,4,4'], [1, 'box', 8, '5,5,4,2']]);
  assert.throws(() => instancesFromPrediction({predictions: [{class: 2, confidence: .5, ...square(0, 0, 2, 2)}]}, {width: 10, height: 10, classCount: 2}), /invalid class/);
  assert.throws(() => instancesFromPrediction({predictions: [{class: 0, confidence: .5, ...square(0, 0, 40, 2)}]}, {width: 10, height: 10, classCount: 2}), /outside/);
  assert.throws(() => instancesFromPrediction({}, {width: 10, height: 10, classCount: 2}), /no instance predictions/);
});

test('threshold, class filter and minimum area change the counts', () => {
  const all = instancesFromPrediction({predictions: [
    {class: 0, confidence: .9, ...square(0, 0, 4, 4)}, {class: 0, confidence: .2, ...square(5, 0, 6, 1)}, {class: 1, confidence: .6, ...square(0, 5, 3, 8)},
  ]}, {width: 10, height: 10, classCount: 2});
  const both = trainingClasses(['crack', 'corrosion'], null);
  assert.deepEqual(countByClass(filterInstances(all, {confidence: .1}), both), {0: 2, 1: 1});
  assert.deepEqual(countByClass(filterInstances(all, {confidence: .5}), both), {0: 1, 1: 1});
  const only = trainingClasses(['crack', 'corrosion'], [1]);
  assert.deepEqual(countByClass(filterInstances(all, {confidence: .1, classes: [1]}), only), {1: 1});
  assert.deepEqual(countByClass(filterInstances(all, {confidence: .1, minArea: 5}), both), {0: 1, 1: 1});
  assert.equal(countsText({0: 2, 1: 1}, both), 'crack 2 · corrosion 1');
});

test('semantic rasters become per-class 8-connected components above the pixel threshold', () => {
  const width = 8, height = 4, labels = new Uint8Array(width * height), confidence = new Uint8Array(width * height);
  const set = (x, y, c, p) => { labels[y * width + x] = c; confidence[y * width + x] = Math.round(p * 255); };
  // class 1: two blobs (one diagonal-connected pair); class 2: one weak blob
  set(0, 0, 1, .9); set(1, 1, 1, .9); set(5, 0, 1, .8); set(6, 0, 1, .8); set(3, 3, 2, .4); set(4, 3, 2, .4);
  const base = {labels, confidence, width, height, classCount: 3};
  const at = options => countByClass(instancesFromSemantic(base, options), trainingClasses(['bg', 'crack', 'rust'], [1, 2]));
  assert.deepEqual(at({confidence: .3, classes: [1, 2]}), {1: 2, 2: 1});
  assert.deepEqual(at({confidence: .5, classes: [1, 2]}), {1: 2, 2: 0});
  assert.deepEqual(at({confidence: .3, classes: [1, 2], minArea: 3}), {1: 0, 2: 0});
  const [first] = instancesFromSemantic(base, {confidence: .3, classes: [1]});
  assert.equal(first.area, 2); assert.equal(first.score, Math.round(230 / 255 * 1e6) / 1e6);
});

test('class-index masks remap selected classes to 1..K with the highest score winning overlaps', () => {
  const all = instancesFromPrediction({predictions: [{class: 0, confidence: .4, ...square(0, 0, 4, 4)}, {class: 2, confidence: .8, ...square(2, 2, 6, 6)}]}, {width: 8, height: 8, classCount: 3});
  const selected = trainingClasses(['a', 'b', 'c'], [0, 2]);
  assert.deepEqual(selected.map(c => [c.name, c.trainId, c.maskValue]), [['a', 0, 1], ['c', 1, 2]]);
  const mask = classIndexMask(8, 8, all, selected);
  assert.equal(mask[0], 1); assert.equal(mask[3 * 8 + 3], 2, 'overlap goes to the higher score'); assert.equal(mask[7 * 8 + 7], 0);
  const binary = binaryClassMask(8, 8, all, 2);
  assert.equal(binary[3 * 8 + 3], 255); assert.equal(binary[0], 0);
});

test('YOLO-seg labels are normalized into [0,1]; COCO polygons are clamped; counts.csv lists every class', () => {
  const all = instancesFromPrediction({predictions: [{class: 1, confidence: .7, segments: {x: [0, 10, 10], y: [0, 0, 5]}}]}, {width: 10, height: 5, classCount: 2});
  const selected = trainingClasses(['a', 'b'], [1]);
  const line = yoloSegLabel(all, 10, 5, selected).trim().split(' ');
  assert.equal(line[0], '0'); assert.ok(line.slice(1).every(v => Number(v) >= 0 && Number(v) <= 1));
  assert.equal(yoloSegLabel([], 10, 5, selected), '');
  assert.deepEqual(cocoPolygon({polygon: [[-1, 2], [12, 2], [5, 9]]}, 10, 5), [[0, 2, 10, 2, 5, 5]]);
  const csv = countsCsv([{frame: 1, sourceOrdinal: 4, timestampNs: '12', fileName: 'images/000004.png', counts: {1: 3}, total: 3}], selected);
  assert.equal(csv, 'frame,source_ordinal,timestamp_ns,file_name,b,total\n1,4,12,images/000004.png,3,3\n');
});

test('colored render fills instances in fixed class colours and draws the count legend', () => {
  const width = 64, height = 48, rgba = new Uint8Array(width * height * 4).fill(0);
  const all = instancesFromPrediction({predictions: [{class: 0, confidence: .9, ...square(30, 30, 50, 44)}]}, {width, height, classCount: 1});
  renderColored(rgba, width, height, all, trainingClasses(['crack'], null));
  const px = (x, y) => [...rgba.subarray((y * width + x) * 4, (y * width + x) * 4 + 3)];
  assert.deepEqual(px(30, 30), classColor(0), 'edge pixel is the class colour');
  const inside = px(40, 38); assert.ok(inside[1] > 90 && inside[0] === 0, 'interior is a translucent fill');
  assert.ok(rgba.subarray(0, width * 4 * 20).some((v, i) => i % 4 === 1 && v === 255), 'legend text / swatch drawn at the top');
});

test('settings validation rejects bad thresholds, filters and outputs', () => {
  assert.deepEqual(normalizeAnnotationSettings({}, 2), {confidence: .25, minArea: 0, classes: null, outputs: ['colored'], binaryMasks: false});
  assert.deepEqual(normalizeAnnotationSettings({classes: [1, 0, 1], outputs: ['json', 'colored']}, 2).classes, [0, 1]);
  assert.deepEqual(normalizeAnnotationSettings({outputs: ['json', 'colored']}, 2).outputs, ['colored', 'json']);
  for (const bad of [{confidence: 2}, {confidence: NaN}, {classes: [5]}, {outputs: []}, {outputs: ['png']}, {minArea: -1}, {binaryMasks: 'yes'}]) assert.throws(() => normalizeAnnotationSettings(bad, 2), e => e.status === 400);
});

test('ustar headers carry a valid checksum and long paths use the prefix field', () => {
  const header = tarHeader('annotations-1/images/000001.png', 1234);
  const stored = parseInt(header.subarray(148, 154).toString(), 8); header.fill(0x20, 148, 156);
  assert.equal(stored, header.reduce((a, b) => a + b, 0));
  assert.equal(parseInt(header.subarray(124, 135).toString(), 8), 1234);
  const long = tarHeader('a/' + 'b'.repeat(120) + '/file.png', 1);
  assert.equal(long.subarray(0, 8).toString(), 'file.png'); assert.ok(long.subarray(345, 500).toString().startsWith('a/bbb'));
  assert.equal(tarSize([{size: 1}, {size: 512}, {directory: true, size: 0}]), 512 + 512 + 512 + 512 + 512 + 1024);
});
