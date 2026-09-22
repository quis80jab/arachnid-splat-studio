// Focused tests for the advanced SLAM viewer's pure logic:
//  - Sim3 (Horn/Umeyama) pose fusion recovers a known similarity and fills gaps,
//  - nearestPose windowing,
//  - the workspace-state persistence round-trip for a 3-feed slam-viewer node (cross-capture
//    feeds allowed; per-port input uniqueness enforced).
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {randomUUID} from 'node:crypto';
import {similarityFromPairs, rotateByQuat, fusePoseTracks, nearestPose} from './slam-preview-data.js';
import {normalizeWorkspaceState} from './workspace-state.js';

const qn = q => { const n = Math.hypot(...q) || 1; return q.map(v => v / n); };
// A known camera->world rotation (≈37° about a tilted axis) and its inverse via rotateByQuat.
const Q0 = qn([0.2, -0.5, 0.3, 0.9]);

test('similarityFromPairs recovers a known scale, rotation and translation', () => {
  const s0 = 2.3, t0 = [1.5, -2.0, 0.75];
  const src = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 2, 3], [-2, 1, 0.5]];
  const dst = src.map(p => { const r = rotateByQuat(Q0, p); return [r[0] * s0 + t0[0], r[1] * s0 + t0[1], r[2] * s0 + t0[2]]; });
  const {s, q, t} = similarityFromPairs(src, dst);
  assert.ok(Math.abs(s - s0) < 1e-6, `scale ${s} != ${s0}`);
  for (let k = 0; k < src.length; k++) {
    const r = rotateByQuat(q, src[k]);
    for (let i = 0; i < 3; i++) assert.ok(Math.abs(r[i] * s + t[i] - dst[k][i]) < 1e-6, 'point residual too large');
  }
});

test('fusePoseTracks aligns the iPad track into COLMAP and fills COLMAP gaps', () => {
  const s0 = 1.7, t0 = [3, -1, 2];
  const ipad = [];   // the "native" track in its own frame
  for (let i = 0; i < 8; i++) ipad.push({tx: i * 0.5, ty: Math.sin(i), tz: 0.2 * i, qx: 0, qy: 0, qz: 0, qw: 1, timeMs: i * 100});
  // extra iPad poses at times COLMAP does not cover (gap fill).
  ipad.push({tx: 9, ty: 0.1, tz: 1.9, qx: 0, qy: 0, qz: 0, qw: 1, timeMs: 850});
  // COLMAP = iPad centres pushed through the known Sim3, only for the first 8 times.
  const colmap = ipad.slice(0, 8).map(p => { const r = rotateByQuat(Q0, [p.tx, p.ty, p.tz]);
    return {tx: r[0] * s0 + t0[0], ty: r[1] * s0 + t0[1], tz: r[2] * s0 + t0[2], qx: 0, qy: 0, qz: 0, qw: 1, timeMs: p.timeMs}; });
  const fused = fusePoseTracks(colmap, ipad, {windowMs: 10});
  assert.equal(fused.mode, 'fused');
  assert.ok(fused.fused);
  assert.ok(Math.abs(fused.scale - s0) < 1e-6, `fused scale ${fused.scale}`);
  assert.ok(fused.rmseModelUnits < 1e-5, `alignment rmse ${fused.rmseModelUnits}`);
  assert.equal(fused.matched, 8);
  assert.equal(fused.filled, 1);                    // the extra t=850 iPad pose
  assert.equal(fused.track.length, 9);              // 8 COLMAP + 1 filled
  // The filled pose is the aligned iPad pose, landing in COLMAP's metric frame.
  const filled = fused.track.find(p => p.timeMs === 850);
  const r = rotateByQuat(Q0, [9, 0.1, 1.9]);
  assert.ok(Math.abs(filled.tx - (r[0] * s0 + t0[0])) < 1e-5, 'filled pose not aligned into COLMAP frame');
});

test('fusePoseTracks falls back to a single source when it cannot align', () => {
  const c = [{tx: 0, ty: 0, tz: 0, qx: 0, qy: 0, qz: 0, qw: 1, timeMs: 0}];
  assert.equal(fusePoseTracks(c, []).mode, 'colmap');
  assert.equal(fusePoseTracks([], c).mode, 'ipad');
  // No time overlap -> not enough correspondences -> COLMAP alone, with a reason.
  const ipad = [{tx: 5, ty: 5, tz: 5, qx: 0, qy: 0, qz: 0, qw: 1, timeMs: 9e9}];
  const r = fusePoseTracks(c.concat([{...c[0], timeMs: 100}, {...c[0], timeMs: 200}]), ipad, {windowMs: 5});
  assert.equal(r.mode, 'colmap');
  assert.ok(!r.fused && r.reason);
});

test('nearestPose respects the matching window', () => {
  const track = [{tx: 0, ty: 0, tz: 0, timeMs: 0}, {tx: 1, ty: 0, tz: 0, timeMs: 100}];
  assert.equal(nearestPose(track, 40, 150)?.timeMs, 0);
  assert.equal(nearestPose(track, 90, 150)?.timeMs, 100);
  assert.equal(nearestPose(track, 400, 150), null);       // outside the window
  assert.equal(nearestPose([], 0), null);
});

const slamViewerState = (nodeId, edges, extra = {}) => ({
  version: 1,
  captures: [
    {captureId: 'capA', ref: {id: 'capA'}, identity: {name: 'a.bag', kind: 'bag'}, inFlow: true, topics: [{topic: '/device_0/sensor_0/Depth_0/image/data'}]},
    {captureId: 'capPose', ref: {id: 'capPose'}, identity: {name: 'recovered-poses.mcap', kind: 'mcap'}, inFlow: true, topics: [{topic: '/arachnid/pose_refined'}]},
    {captureId: 'capColor', ref: {id: 'capColor'}, identity: {name: 'c.mcap', kind: 'mcap'}, inFlow: true, topics: [{topic: '/color'}]}],
  models: [],
  graph: {version: 1, slam: [], slamViewers: [{id: nodeId, captureId: 'capA', box: {x: 10, y: 20}, poseMode: 'fused', poseFill: {captureId: 'capColor', topic: '/color'}, nn: {depth: false, color: true}, ...extra}], edges}});

test('workspace round-trip persists a 3-feed slam-viewer with cross-capture feeds', () => {
  const id = randomUUID();
  const edges = [
    {from: {kind: 'topic', captureId: 'capA', topic: '/device_0/sensor_0/Depth_0/image/data'}, to: {kind: 'slam-viewer', nodeId: id, port: 'depth'}},
    {from: {kind: 'topic', captureId: 'capPose', topic: '/arachnid/pose_refined'}, to: {kind: 'slam-viewer', nodeId: id, port: 'pose'}},
    {from: {kind: 'topic', captureId: 'capColor', topic: '/color'}, to: {kind: 'slam-viewer', nodeId: id, port: 'color'}}];
  const n = normalizeWorkspaceState(slamViewerState(id, edges));
  assert.equal(n.graph.slamViewers.length, 1);
  const node = n.graph.slamViewers[0];
  assert.equal(node.id, id);
  assert.equal(node.poseMode, 'fused');
  assert.deepEqual(node.poseFill, {captureId: 'capColor', topic: '/color'});
  assert.equal(node.nn.color, true);
  assert.equal(node.nn.depth, false);
  const feedEdges = n.graph.edges.filter(e => e.to.kind === 'slam-viewer' && e.to.nodeId === id);
  assert.equal(feedEdges.length, 3);
  assert.deepEqual(feedEdges.map(e => e.to.port).sort(), ['color', 'depth', 'pose']);
  // Cross-capture feeds (depth capA, pose capPose, colour capColor) are accepted.
  assert.notEqual(feedEdges.find(e => e.to.port === 'pose').from.captureId, feedEdges.find(e => e.to.port === 'depth').from.captureId);
  // Re-normalising is stable.
  const n2 = normalizeWorkspaceState(n);
  assert.deepEqual(n2.graph.slamViewers, n.graph.slamViewers);
  assert.equal(n2.graph.edges.filter(e => e.to.kind === 'slam-viewer').length, 3);
});

test('workspace rejects a duplicate feed on one slam-viewer port', () => {
  const id = randomUUID();
  const edges = [
    {from: {kind: 'topic', captureId: 'capA', topic: '/device_0/sensor_0/Depth_0/image/data'}, to: {kind: 'slam-viewer', nodeId: id, port: 'depth'}},
    {from: {kind: 'topic', captureId: 'capColor', topic: '/color'}, to: {kind: 'slam-viewer', nodeId: id, port: 'depth'}}];
  assert.throws(() => normalizeWorkspaceState(slamViewerState(id, edges)), /Input already connected/);
});

test('workspace rejects an unknown slam-viewer port', () => {
  const id = randomUUID();
  const edges = [{from: {kind: 'topic', captureId: 'capA', topic: '/device_0/sensor_0/Depth_0/image/data'}, to: {kind: 'slam-viewer', nodeId: id, port: 'normals'}}];
  assert.throws(() => normalizeWorkspaceState(slamViewerState(id, edges)), /Unknown SLAM viewer input port/);
});

test('workspace allows a model output feeding a slam-viewer depth port', () => {
  const id = randomUUID();
  const modelId = randomUUID();
  const state = slamViewerState(id, [
    {from: {kind: 'model', nodeId: modelId}, to: {kind: 'slam-viewer', nodeId: id, port: 'depth'}}]);
  state.models = [{nodeId: modelId, captureId: 'capA', topic: '/color', adapter: 'depth-anything', modelId: 'da3-small', output: 'depth', outputTopic: '/model/color'}];
  const n = normalizeWorkspaceState(state);
  const edge = n.graph.edges.find(e => e.to.kind === 'slam-viewer');
  assert.equal(edge.from.kind, 'model');
  assert.equal(edge.to.port, 'depth');
});
