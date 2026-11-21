import {test} from 'node:test';
import assert from 'node:assert/strict';
import {NODE_TYPES, PALETTE, connectionProblem, outputSpec, classifySourceTopics, sourcePortsFor, mergeSourceResults, isRecording,
  maskOverlayPixels, frameCountRows, summaryFrameFor, hexToRgb, clampAggression, aggressionLabel, DA_SIZES, viewerPoseMode,
  serializeGraph, normalizeSavedGraph} from './studio-sketch-state.js';

test('palette lists the sketch nodes in order and every node has typed ports', () => {
  assert.deepEqual(PALETTE, ['nn', 'depth-anything', 'depth-enhance', 'slam', 'custom']);
  assert.deepEqual(NODE_TYPES.nn.outputs.map(p => p.port), ['raw', 'labels', 'json']);
  assert.deepEqual(NODE_TYPES['depth-anything'].inputs.map(p => p.port), ['depth', 'color']);
  assert.deepEqual(NODE_TYPES['depth-enhance'].inputs.map(p => p.port), ['sensor', 'da', 'color']);
  assert.deepEqual(NODE_TYPES.slam.inputs.map(p => p.port), ['color', 'depth', 'thermal', 'pose']);
});

test('wiring: any output to any compatible input, with a reason otherwise', () => {
  assert.equal(connectionProblem('image', 'nn', 'image'), '');
  assert.equal(connectionProblem('thermal', 'nn', 'image'), '');
  assert.equal(connectionProblem('depth', 'depth-enhance', 'sensor'), '');
  assert.equal(connectionProblem('reldepth', 'depth-enhance', 'da'), '');
  for (const dtype of ['depth', 'reldepth', 'metricdepth']) assert.equal(connectionProblem(dtype, 'slam', 'depth'), '');
  assert.equal(connectionProblem('pose', 'slam', 'pose'), '');
  assert.match(connectionProblem('pose', 'nn', 'image'), /cannot feed NN/);
  assert.match(connectionProblem('depth', 'depth-enhance', 'da'), /cannot feed Depth Enhance/);
  assert.match(connectionProblem('image', 'slam', 'nope'), /no "nope" input/);
  assert.equal(outputSpec('depth-enhance', 'depth').dtype, 'metricdepth');
  assert.equal(outputSpec('source', 'pose').dtype, 'pose');
});

test('source ports: only the topics the recording has, best candidate first', () => {
  const orin = classifySourceTopics([
    {topic: '/d455/color', schema: 'arachnid.sensor.ColorFrame', count: 167},
    {topic: '/d455/depth', schema: 'arachnid.sensor.DepthImage', count: 167},
    {topic: '/d455/color/camera_info', schema: 'arachnid.sensor.CameraInfo', count: 1},
    {topic: '/thermal/image', schema: 'arachnid.sensor.ThermalImage', count: 80},
    {topic: '/arkit/pose', schema: 'arachnid.sensor.PoseStamped', count: 300},
    {topic: '/imu', schema: 'sensor_msgs/Imu', count: 900},
  ]);
  assert.equal(orin.color, '/d455/color');
  assert.equal(orin.depth, '/d455/depth');
  assert.equal(orin.thermal, '/thermal/image');
  assert.equal(orin.pose, '/arkit/pose');
  assert.deepEqual(sourcePortsFor(orin).map(p => p.port), ['color', 'depth', 'thermal', 'pose']);
  const rgbOnly = classifySourceTopics([{topic: '/camera/image', schema: 'sensor_msgs/msg/Image', count: 4}, {topic: '/camera/depth', schema: 'sensor_msgs/msg/Image', count: 0}]);
  assert.deepEqual(sourcePortsFor(rgbOnly).map(p => p.port), ['color'], 'empty topics never get a port');
  const bag = classifySourceTopics([
    {topic: '/device_0/sensor_1/Color_0/image/data', schema: 'sensor_msgs/Image', count: 50},
    {topic: '/device_0/sensor_0/Depth_0/image/data', schema: 'sensor_msgs/Image', count: 50},
    {topic: '/arachnid/pose_refined', schema: 'arachnid.sensor.PoseStamped', count: 20},
    {topic: '/device_0/sensor_2/pose/transform/data', schema: 'geometry_msgs/Transform', count: 500},
  ]);
  assert.equal(bag.color, '/device_0/sensor_1/Color_0/image/data');
  assert.equal(bag.depth, '/device_0/sensor_0/Depth_0/image/data');
  assert.equal(bag.pose, '/device_0/sensor_2/pose/transform/data', 'recorded VIO pose beats COLMAP-refined');
  assert.equal(bag.thermal, null);
});

test('one search across Local / Drive / S3: recordings first, folders last, local filtered by query', () => {
  const merged = mergeSourceResults({
    catalog: {items: [{id: 'a', name: 'tank.mcap', kind: 'mcap', source: 'cached'}, {id: 'b', name: 'other.mcap', kind: 'mcap'}]},
    gdrive: {items: [{id: 'Folder', name: 'Folder', kind: 'folder'}, {id: 'g1', name: 'tank-drive.bag', kind: 'bag'}]},
    s3: {items: [{id: 'site', name: 'site', kind: 'folder'}, {id: 's1', name: 'tank.bag', kind: 'bag'}, {id: 's1', name: 'dupe', kind: 'bag'}]},
  }, {q: 'tank'});
  assert.deepEqual(merged.map(i => `${i.provider}:${i.id}`), ['catalog:a', 'gdrive:g1', 's3:s1', 'gdrive:Folder', 's3:site']);
  const many = mergeSourceResults({catalog: {items: Array.from({length: 50}, (_, i) => ({id: 'c' + i, name: `scan${i}.bag`, kind: 'bag'}))},
    s3: {items: [{id: 's3a', name: 'scan.bag', kind: 'bag'}]}, gdrive: {items: [{id: 'g', name: 'scan.mcap', kind: 'mcap'}]}}, {limit: 6});
  assert.deepEqual(many.map(i => i.provider), ['catalog', 'gdrive', 's3', 'catalog', 'catalog', 'catalog'], 'providers take turns before the limit');
  assert.ok(isRecording({name: 'x.mp4'}) && isRecording({kind: 'bag'}) && !isRecording({kind: 'srt', name: 'x.srt'}));
});

test('NN overlay: outline marks region edges, fill paints every pixel, invisible draws nothing', () => {
  const w = 5, h = 5, mask = new Uint8Array(w * h);
  for (let y = 1; y <= 3; y++) for (let x = 1; x <= 3; x++) mask[y * w + x] = 1;   // 3x3 class-1 square
  const colors = [[255, 0, 0]];
  const fill = maskOverlayPixels(mask, w, h, colors, {mode: 'fill', opacity: .5});
  const lit = px => [...Array(w * h).keys()].filter(i => px[i * 4 + 3] > 0);
  assert.equal(lit(fill).length, 9);
  assert.deepEqual([...fill.slice((2 * w + 2) * 4, (2 * w + 2) * 4 + 4)], [255, 0, 0, 128]);
  const outline = maskOverlayPixels(mask, w, h, colors, {mode: 'outline', opacity: 1});
  assert.equal(lit(outline).length, 8, 'the centre pixel is interior, not an edge');
  assert.equal(outline[(2 * w + 2) * 4 + 3], 0);
  assert.equal(maskOverlayPixels(mask, w, h, colors, {mode: 'invisible'}), null);
  assert.throws(() => maskOverlayPixels(new Uint8Array(3), w, h, colors), /Mask size/);
  assert.deepEqual(hexToRgb('#7aa5ff'), [122, 165, 255]);
});

test('per-frame counts keep every selected class and frames map by ordinal or nearby clock only', () => {
  const selected = [{modelClassId: 0, name: 'crack', color: '#f00'}, {modelClassId: 2, name: 'rust', color: '#0f0'}];
  assert.deepEqual(frameCountRows({counts: {0: 3}}, selected).map(r => r.count), [3, 0]);
  const frames = [{sourceOrdinal: 0, timestampNs: '1000000000'}, {sourceOrdinal: 12, timestampNs: '1400000000'}];
  assert.equal(summaryFrameFor(frames, {frameIndex: 12}), 1);
  assert.equal(summaryFrameFor(frames, {frameIndex: 5, timestampNs: '1420000000'}), 1, 'within 50 ms');
  assert.equal(summaryFrameFor(frames, {frameIndex: 5, timestampNs: '1200000000'}), -1, 'never borrow a far frame');
});

test('Depth Enhance aggression, DA sizes and SLAM pose mode helpers', () => {
  assert.equal(clampAggression(-1), 0);
  assert.equal(clampAggression(1.7), 1);
  assert.equal(clampAggression('x'), .5);
  assert.match(aggressionLabel(0), /keep sensor/);
  assert.match(aggressionLabel(1), /trust Depth Anything/);
  assert.match(aggressionLabel(.25), /sensor 75% \/ model 25%/);
  assert.deepEqual(DA_SIZES.filter(d => d.available).map(d => d.modelId), ['da3-small', 'da3-base', 'da3mono-large', 'da3metric-large', 'depthpro2-s', 'depthpro2-b', 'depthpro2-l']);
  assert.equal(viewerPoseMode('colmap', {hasRecordedPose: true}), 'colmap');
  assert.equal(viewerPoseMode('recorded', {hasRecordedPose: true}), 'vio');
});

test('graph persistence round-trips and drops dangling nodes / edges', () => {
  const g = serializeGraph({nodes: [{id: 's', type: 'source', x: 1.4, y: 2, captureId: 'cap'}, {id: 'n', type: 'nn', x: 3, y: 4, backing: {modelNodeId: 'm'}}],
    edges: [{from: {node: 's', port: 'color'}, to: {node: 'n', port: 'image'}}, {from: {node: 's', port: 'depth'}, to: {node: 'gone', port: 'x'}}]});
  const back = normalizeSavedGraph(JSON.parse(JSON.stringify(g)));
  assert.equal(back.nodes.length, 2);
  assert.equal(back.nodes[0].x, 1);
  assert.equal(back.edges.length, 1);
  assert.deepEqual(normalizeSavedGraph({version: 2}), {nodes: [], edges: []});
  assert.deepEqual(normalizeSavedGraph({version: 1, nodes: [{id: 'x', type: 'bogus', x: 0, y: 0}], edges: []}).nodes, []);
});

test('new nodes land in the visible canvas next to the anchor, never overlapping', async () => {
  const {placeNewNode} = await import('./studio-sketch-state.js');
  const src = {x: 24, y: 20, w: 236, h: 160}, view = {x: 0, y: 0, w: 900, h: 420};
  const a = placeNewNode({boxes: [src], size: {w: 200, h: 170}, view, anchor: src});
  assert.deepEqual([a.x, a.y, a.visible], [320, 20, true]);
  // The column right of the anchor is full in view: go below / elsewhere, still visible, no overlap.
  const b1 = {x: 320, y: 20, w: 200, h: 170}, b2 = {x: 320, y: 220, w: 200, h: 170};
  const b = placeNewNode({boxes: [src, b1, b2], size: {w: 200, h: 170}, view, anchor: src});
  assert.equal(b.visible, true);
  for (const box of [src, b1, b2]) assert.ok(b.x + 200 + 28 <= box.x || b.x >= box.x + box.w + 28 || b.y + 170 + 16 <= box.y || b.y >= box.y + box.h + 16, JSON.stringify(b));
  assert.ok(b.x >= 0 && b.x + 200 <= 900 && b.y + 170 <= 420);
  // Scrolled far right: the anchor is off-screen, the node still lands inside the viewport.
  const far = {x: 1200, y: 300, w: 900, h: 420};
  const c = placeNewNode({boxes: [src], size: {w: 200, h: 170}, view: far, anchor: src});
  assert.equal(c.visible, true); assert.ok(c.x >= 1200 && c.x + 200 <= 2100 && c.y >= 300 && c.y + 170 <= 720, JSON.stringify(c));
  // No room in view at all: a free spot is still returned, flagged for scrolling.
  const tiny = placeNewNode({boxes: [{x: 0, y: 0, w: 400, h: 300}], size: {w: 200, h: 170}, view: {x: 0, y: 0, w: 300, h: 200}});
  assert.equal(tiny.visible, false);
  // Sources keep to the left edge of the view.
  assert.equal(placeNewNode({boxes: [], size: {w: 236, h: 160}, view: {x: 400, y: 0, w: 900, h: 420}, source: true}).x, 416);
});

test('revealScroll pans (never zooms) just enough to show a box', async () => {
  const {revealScroll} = await import('./studio-sketch-state.js');
  const vp = {scrollLeft: 0, scrollTop: 0, width: 600, height: 300, zoom: 1};
  assert.equal(revealScroll({x: 20, y: 20, w: 200, h: 150}, vp), null);
  assert.deepEqual(revealScroll({x: 900, y: 20, w: 200, h: 150}, vp), {left: 524, top: 0});
  assert.deepEqual(revealScroll({x: 100, y: 500, w: 200, h: 150}, {...vp, zoom: .5}), {left: 0, top: 49});
  assert.deepEqual(revealScroll({x: 10, y: 10, w: 100, h: 100}, {...vp, scrollLeft: 400, scrollTop: 300}), {left: 0, top: 0});
});

test('feedsInto: wiring changes reach the selected node through any upstream chain', async () => {
  const {feedsInto} = await import('./studio-sketch-state.js');
  const e = (a, b) => ({from: {node: a}, to: {node: b}});
  const edges = [e('src', 'da'), e('da', 'de'), e('src', 'de'), e('de', 'slam'), e('src', 'nn')];
  assert.equal(feedsInto(edges, 'slam', 'slam'), true);
  assert.equal(feedsInto(edges, 'slam', 'de'), true);
  assert.equal(feedsInto(edges, 'slam', 'da'), true);
  assert.equal(feedsInto(edges, 'slam', 'nn'), false);
  assert.equal(feedsInto(edges, 'nn', 'slam'), false);
  assert.equal(feedsInto([...edges, e('slam', 'da')], 'slam', 'nn'), false, 'cycles terminate');
  assert.equal(feedsInto(edges, null, 'x'), false);
});
