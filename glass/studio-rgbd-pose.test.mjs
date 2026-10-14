// Studio SLAM node wiring for the "RGB-D odometry (metric)" pose source (studio-rgbd-pose.js):
// input resolution from the node graph, the stale-output key, and the pose feed handed to the viewer.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {RGBD_POSE_MODE, RGBD_TOPIC, rgbdInputs, rgbdKey, resolveRgbdPose} from './studio-rgbd-pose.js';

function graph({depthFrom = 'source', settings = {}, imported = new Set()} = {}) {
  const source = {type: 'source', captureId: 'orin-jun13', settings: {topics: {color: '/d455/color', depth: '/d455/depth', pose: '/arkit/pose'}}};
  const de = {type: 'depth-enhance', backing: {}, settings: {}};
  const da = {type: 'depth-anything', backing: {}, settings: {}};
  const slam = {type: 'slam', settings: {pose: 'rgbd', ...settings}, backing: {}};
  const edges = {color: {node: source, port: 'color'}, depth: depthFrom === 'source' ? {node: source, port: 'depth'} : depthFrom === 'enhance' ? {node: de, port: 'depth'} : {node: da, port: 'depth'}};
  const ctx = {
    api: {record: id => (imported.has(id) ? {item: {id}} : null)},
    upstream: (n, port) => (n === slam ? edges[port] || null : n === de && port === 'sensor' ? {node: source, port: 'depth'} : null),
    sourceTopic: (n, port) => { const u = ctx.upstream(n, port); return u?.node?.type === 'source' ? {captureId: u.node.captureId, topic: u.node.settings.topics[u.port]} : null; },
    sourceNodeOf: () => source,
    depthFeedFor: () => depthFrom === 'enhance' ? {feed: {type: 'topic', captureId: 'grounded-1', topic: '/arachnid/depth_grounded', grounded: true}}
      : depthFrom === 'da' ? {feed: {type: 'model', modelNodeId: 'm1'}} : {feed: {type: 'topic', captureId: 'orin-jun13', topic: '/d455/depth'}},
    queued: fn => fn(), save: () => {}};
  return {slam, ctx};
}

test('the pose option is labelled for the SLAM node', () => {
  assert.deepEqual([...RGBD_POSE_MODE], ['rgbd', 'RGB-D odometry (metric)']);
});

test('rgbdInputs: colour + sensor depth by default, also behind Depth Enhance', () => {
  for (const depthFrom of ['source', 'enhance', 'da']) {
    const {slam, ctx} = graph({depthFrom});
    const i = rgbdInputs(slam, ctx);
    assert.deepEqual(i.color, {captureId: 'orin-jun13', topic: '/d455/color'});
    assert.deepEqual(i.depth, {captureId: 'orin-jun13', topic: '/d455/depth', kind: 'sensor'}, depthFrom);
    assert.equal(i.stride, 1);
  }
});

test('rgbdInputs: the SLAM depth feed when chosen — grounded is metric, Depth Anything is refused', () => {
  const g = graph({depthFrom: 'enhance', settings: {rgbdDepth: 'feed', rgbdStride: 3}});
  assert.deepEqual(rgbdInputs(g.slam, g.ctx).depth, {captureId: 'grounded-1', topic: '/arachnid/depth_grounded', kind: 'grounded'});
  assert.equal(rgbdInputs(g.slam, g.ctx).stride, 3);
  const d = graph({depthFrom: 'da', settings: {rgbdDepth: 'feed'}});
  assert.throws(() => rgbdInputs(d.slam, d.ctx), /not metric/);
});

test('resolveRgbdPose: run when missing, metric topic feed when ready, re-run when inputs change', () => {
  const imported = new Set();
  const {slam, ctx} = graph({imported});
  let r = resolveRgbdPose(slam, ctx);
  assert.equal(r.feed, null);
  assert.equal(r.run, true);
  slam.rgbdRunning = Promise.resolve();
  assert.equal(resolveRgbdPose(slam, ctx).run, false, 'never starts a second job while one runs');
  slam.rgbdRunning = null;
  const key = rgbdKey(rgbdInputs(slam, ctx));
  slam.backing.rgbd = {key, captureId: 'rgbd-1', topic: RGBD_TOPIC, poses: 162, lengthM: 4.73, output: {id: 'rgbd-1'}};
  r = resolveRgbdPose(slam, ctx);
  assert.deepEqual(r.importOutput, {id: 'rgbd-1'}, 'saved output not imported yet → import it');
  imported.add('rgbd-1');
  r = resolveRgbdPose(slam, ctx);
  assert.deepEqual(r.feed, {type: 'topic', captureId: 'rgbd-1', topic: RGBD_TOPIC});
  assert.equal(r.mode, 'rgbd');
  assert.match(r.label, /162 poses · 4\.73 m/);
  slam.settings.rgbdStride = 2;
  assert.equal(resolveRgbdPose(slam, ctx).run, true, 'stride changed → stale output is not used');
  slam.rgbdFailed = 'boom';
  assert.match(resolveRgbdPose(slam, ctx).label, /failed · boom/);
  assert.equal(resolveRgbdPose(slam, ctx).run, undefined, 'no automatic retry loop after a failure');
});

test('shouldAutoRunRgbd: once, only on the rgbd choice with no current output, never over a running / failed job', async () => {
  const {shouldAutoRunRgbd} = await import('./studio-rgbd-pose.js');
  const {slam, ctx} = graph();
  assert.equal(shouldAutoRunRgbd(slam, ctx), true);
  slam.rgbdRunning = Promise.resolve(); assert.equal(shouldAutoRunRgbd(slam, ctx), false, 'no double start');
  slam.rgbdRunning = null; slam.rgbdFailed = 'boom'; assert.equal(shouldAutoRunRgbd(slam, ctx), false, 'failures need an explicit re-run');
  slam.rgbdFailed = null; slam.settings.pose = 'recorded'; assert.equal(shouldAutoRunRgbd(slam, ctx), false);
  slam.settings.pose = 'rgbd';
  const key = rgbdKey(rgbdInputs(slam, ctx));
  slam.backing.rgbd = {key, captureId: 'rgbd-1', topic: RGBD_TOPIC, poses: 10};
  const imported = graph({imported: new Set(['rgbd-1'])}); imported.slam.backing.rgbd = slam.backing.rgbd;
  assert.equal(shouldAutoRunRgbd(imported.slam, imported.ctx), false, 'output for these settings exists');
  imported.slam.settings.rgbdStride = 4;
  assert.equal(shouldAutoRunRgbd(imported.slam, imported.ctx), true, 'settings changed → run again');
});

test('runRgbdOdometry: the status paints only once the job is marked running (no stale "not run yet")', async () => {
  const {runRgbdOdometry} = await import('./studio-rgbd-pose.js');
  const {slam, ctx} = graph();
  let release; const gate = new Promise(r => { release = r; });
  ctx.queued = fn => gate.then(fn);   // another server job holds the queue
  const seen = [];
  const run = runRgbdOdometry(slam, ctx, {onStage: s => seen.push([s, !!slam.rgbdRunning])});
  assert.deepEqual(seen[0], ['RGB-D odometry · queued', true]);
  assert.equal(runRgbdOdometry(slam, ctx), run, 'second call joins the running job');
  globalThis.fetch = async () => ({ok: false, status: 500, json: async () => ({error: 'stop here'})});
  release(); await assert.rejects(run, /stop here/);
  assert.equal(slam.rgbdRunning, null); assert.equal(slam.rgbdFailed, 'stop here');
});
