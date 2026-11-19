import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {parseFoxgloveLayout, paneRects, topicToggles, orbitCameraPosition, parseColor, latestIndexAtOrBefore, latestRankAtOrBefore, indexAtRank, timeOrder, describePanel} from './foxglove-layout.js';

const PRESET = JSON.parse(fs.readFileSync(new URL('./layouts/slam_playback.layout.json', import.meta.url), 'utf8'));

test('bundled SLAM playback preset → 3D left 62 %, colour 34 % then IR and map stacked on the right', () => {
  const plan = parseFoxgloveLayout(PRESET, {name: 'SLAM playback (Foxglove layout)'});
  assert.deepEqual(Object.fromEntries(Object.entries(plan.panels).map(([k, p]) => [k, p.kind])), {'3D!slam': '3d', 'Image!color': 'image', 'Image!ir': 'image', 'map!gps': 'map'});
  const r = paneRects(plan.tree), close = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} vs ${b}`);
  close(r['3D!slam'].w, .62); close(r['3D!slam'].h, 1);
  close(r['Image!color'].x, .62); close(r['Image!color'].h, .34);
  close(r['Image!ir'].y, .34); close(r['Image!ir'].h, .66 * .5); close(r['map!gps'].y, .34 + .33);
  assert.equal(plan.playback.speed, 1); assert.deepEqual(plan.unsupported, []);
  assert.equal(plan.panels['Image!color'].config.topic, '/playback/color/compressed');
  assert.equal(plan.panels['Image!ir'].config.topic, '/playback/ir_left/compressed');
  const d = plan.panels['3D!slam'].config;
  assert.equal(d.followTf, 'slam_odom'); assert.equal(d.followMode, 'follow-none');
  assert.deepEqual(d.grid, {size: 60, divisions: 60, lineWidth: 1, color: '#248eff40', frameLocked: true});
  assert.equal(d.camera.distance, 35); assert.equal(d.camera.phi, 55); assert.equal(d.camera.thetaOffset, 45); assert.equal(d.camera.fovy, 45);
});

test('topic toggles follow the layout flags; unconfigured drawable topics start hidden; missing topics are listed', () => {
  const d = parseFoxgloveLayout(PRESET).panels['3D!slam'].config;
  const runs = ['cuvslam15_stereo', 'cuvslam17_stereo', 'cuvslam17_vio'], channels = [{topic: '/tf', schema: 'tf2_msgs/msg/TFMessage'}, {topic: '/playback/color/compressed', schema: 'sensor_msgs/msg/CompressedImage'}];
  for (const r of runs) { channels.push({topic: `/slam/${r}/odometry`, schema: 'nav_msgs/msg/Odometry'}, {topic: `/slam/${r}/path`, schema: 'nav_msgs/msg/Path'}, {topic: `/slam/${r}/track`, schema: 'visualization_msgs/msg/Marker'}); if (r !== 'cuvslam15_stereo') channels.push({topic: `/slam/${r}/visible`, schema: 'visualization_msgs/msg/Marker'}, {topic: `/slam/${r}/map`, schema: 'visualization_msgs/msg/Marker'}); }
  const t = Object.fromEntries(topicToggles(d, channels).map(x => [x.topic, x]));
  assert.deepEqual(Object.keys(t).filter(k => t[k].visible).sort(), ['/slam/cuvslam15_stereo/track', '/slam/cuvslam17_stereo/map', '/slam/cuvslam17_stereo/track', '/slam/cuvslam17_stereo/visible']);
  for (const k of ['/slam/cuvslam17_vio/track', '/slam/cuvslam17_vio/map', '/slam/cuvslam17_vio/visible', '/slam/cuvslam15_stereo/path', '/slam/cuvslam17_stereo/path', '/slam/cuvslam17_vio/path']) { assert.equal(t[k].visible, false); assert.equal(t[k].inLayout, true); }
  assert.equal(t['/slam/cuvslam17_vio/odometry'].inLayout, false);
  assert.ok(!t['/tf'] && !t['/playback/color/compressed'], 'non-drawable topics are not 3D toggles');
  const missing = topicToggles(d, channels.filter(c => c.topic !== '/slam/cuvslam17_vio/map'));
  assert.equal(missing.find(x => x.topic === '/slam/cuvslam17_vio/map').present, false);
});

test('generic import: wrapped {data}, unsupported panels get a placeholder, bad input says why', () => {
  const plan = parseFoxgloveLayout({name: 'x', data: {configById: {'Plot!a': {paths: []}, 'Image!b': {cameraTopic: '/cam'}}, layout: {first: 'Plot!a', second: 'Image!b', direction: 'column'}}});
  assert.equal(plan.panels['Plot!a'].kind, 'unsupported'); assert.match(plan.panels['Plot!a'].reason, /Plot/); assert.deepEqual(plan.unsupported, ['Plot!a']);
  assert.equal(plan.panels['Image!b'].config.topic, '/cam');
  assert.equal(paneRects(plan.tree)['Image!b'].y, .5);
  assert.deepEqual(Object.keys(paneRects(parseFoxgloveLayout({configById: {'3D!a': {}, 'map!b': {}}}).tree)), ['3D!a', 'map!b']);
  assert.throws(() => parseFoxgloveLayout('{not json'), /invalid JSON/);
  assert.throws(() => parseFoxgloveLayout({hello: 1}), /no "layout" tree/);
  assert.equal(describePanel('RawMessages!1').kind, 'unsupported');
});

test('Foxglove orbit camera (Z-up) and colours', () => {
  const {position, target} = orbitCameraPosition({distance: 35, phi: 55, thetaOffset: 45, target: [0, 0, 0], targetOffset: [0, 0, 0]});
  assert.deepEqual(target, [0, 0, 0]);
  assert.ok(Math.abs(Math.hypot(...position) - 35) < 1e-9);
  assert.ok(Math.abs(position[2] - 35 * Math.cos(55 * Math.PI / 180)) < 1e-9);
  assert.ok(Math.abs(position[0] - position[1]) < 1e-9, 'theta 45° → equal x and y');
  const c = parseColor('#248eff40'); assert.equal(c.a, 0x40 / 255); assert.equal(c.r, 0x24 / 255);
});

test('latest-at-or-before follows TIME order even when the channel index is not time-ordered (merged recording)', () => {
  const sorted = [1, 2, 3, 4].map(s => ({t: s * 1e9}));
  assert.equal(timeOrder(sorted), null); assert.equal(latestIndexAtOrBefore(sorted, 2.5), 1); assert.equal(latestIndexAtOrBefore(sorted, .5), -1);
  // three runs written one after another: [run A 0..2 s][run B 0..2 s] — (chunk, offset) order ≠ time order
  const merged = [0, 1, 2, 0.5, 1.5, 2.5].map(s => ({t: s * 1e9}));
  assert.deepEqual(timeOrder(merged), [0, 3, 1, 4, 2, 5]);
  assert.equal(latestIndexAtOrBefore(merged, 1.6), 4);
  const rank = latestRankAtOrBefore(merged, 1.6);
  assert.deepEqual([rank, rank - 1, rank - 2].map(r => indexAtRank(merged, r)), [4, 1, 3]);
});
