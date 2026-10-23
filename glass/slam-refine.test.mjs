// SLAM drift tools: Node wiring (slam-refine.mjs, slam-refine-service.mjs, slam-drift-view.js).
// The Open3D math has its own synthetic suite: tools/test_slam_refine.py. The end-to-end test here
// spawns the real Python tools on a tiny synthetic grounded MCAP when an open3d python is present.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {writeGroundedMcap} from './depth-ground.mjs';
import {readDepthStream, readPoseStream, pairFrames, writeManifest, writePoseMcap, runSlamRefine, normalizeRefineOptions, slamRefinePython,
  compactReport, attachSensorDepth, ICP_POSE_TOPIC, OPTIMIZED_POSE_TOPIC} from './slam-refine.mjs';
import {createSlamRefineService} from './slam-refine-service.mjs';
import {driftRows, compareTable, gateText, jobProgressText, depthTermRows, DRIFT_POSE_MODES, DRIFT_TOPICS} from './slam-drift-view.js';
import {opticalToThreeCamera} from './slam-preview-data.js';

const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), 'slam-refine-test-'));
const W = 32, H = 24, CAMERA = {width: W, height: H, fx: 30, fy: 30, cx: 16, cy: 12};

/** A grounded-depth MCAP: a fronto-parallel wall at 2 m (+ a step) every 100 ms. */
async function groundedMcap(dir, n = 6) {
  const frames = [];
  for (let k = 0; k < n; k++) {
    const z = Buffer.alloc(W * H * 2);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) z.writeUInt16LE(x < W / 2 ? 2000 : 2400, (y * W + x) * 2);
    const file = path.join(dir, `f${k}.z16`); fs.writeFileSync(file, z);
    const t = 1_000_000_000_000n + BigInt(k) * 100_000_000n;
    frames.push({width: W, height: H, z16File: file, logTimeNs: String(t), name: `f${k}`});
  }
  const out = path.join(dir, 'depth_grounded.mcap');
  await writeGroundedMcap(out, {frames, camera: CAMERA});
  return {out, frames};
}
/** A COLMAP-like PoseStamped MCAP at the same clocks (unscaled, identity rotation, walking +x). */
async function poseMcap(dir, n = 6, topic = '/arachnid/pose_refined') {
  const out = path.join(dir, 'poses.mcap');
  const frames = Array.from({length: n}, (_, k) => ({timeNs: String(1_000_000_000_000n + BigInt(k) * 100_000_000n), pose: {t: [k * .1, 0, 0], q: [0, 0, 0, 1]}}));
  await writePoseMcap(out, {topic, frames, poseSource: 'colmap'});
  return out;
}

test('normalizeRefineOptions clamps numbers and drops unknown keys', () => {
  const o = normalizeRefineOptions({voxel: 9, pixelStride: 0, maxDepth: 'x', evil: 1, prune: .5});
  assert.equal(o.voxel, .2); assert.equal(o.pixel_stride, 1); assert.equal(o.max_depth, 6); assert.equal(o.prune, .5);
  assert.equal(o.evil, undefined);
  assert.equal(normalizeRefineOptions().map_frames, 8);
  assert.deepEqual(normalizeRefineOptions({revisitPairs: [[1, 9], [3, 2], ['a', 4], [0, 5, 6], [2, 8]]}).revisit_pairs, [[1, 9], [2, 8]]);
});

test('slamRefinePython prefers the env override, then the dedicated venv, then tsdf311', () => {
  assert.equal(slamRefinePython({SPLAT_STUDIO_SLAM_PYTHON: '/x/python'}, () => true), '/x/python');
  const p = slamRefinePython({}, f => /tsdf311/.test(f));
  assert.match(p, /tsdf311/);
  assert.match(slamRefinePython({}, f => /slam-refine/.test(f)), /slam-refine/);
});

test('depth + pose streams are read, paired like the viewer and written to a manifest', async () => {
  const dir = tmp();
  try {
    const {out} = await groundedMcap(dir);
    const poses = await poseMcap(dir);
    const d = await readDepthStream(out, '/arachnid/depth_grounded');
    assert.equal(d.frames.length, 6);
    assert.deepEqual([d.intrinsics.fx, d.intrinsics.cx, d.intrinsics.width], [30, 16, 32]);
    assert.equal(d.frames[0].z16.readUInt16LE(0), 2000);
    const track = await readPoseStream(poses, '/arachnid/pose_refined');
    assert.equal(track.length, 6);
    // Drop a pose: that depth frame is interpolated from its neighbours (≤ 500 ms), as poseAt does.
    const paired = pairFrames(d.frames, track.filter((_, i) => i !== 2));
    assert.equal(paired[2].poseSource, 'interpolated');
    assert.ok(Math.abs(paired[2].pose.t[0] - .2) < 1e-9);
    assert.equal(paired[0].poseSource, 'sample');
    const man = writeManifest(path.join(dir, 'job'), {intrinsics: d.intrinsics, frames: paired, scale: .5});
    const m = JSON.parse(fs.readFileSync(man, 'utf8'));
    assert.equal(m.scale, .5); assert.equal(m.frames.length, 6);
    assert.equal(fs.statSync(path.join(dir, 'job', m.frames[0].depthFile)).size, W * H * 2);
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
});

test('the refined pose MCAP is readable by the SLAM viewer as a COLMAP-convention track', async () => {
  const dir = tmp();
  try {
    const out = path.join(dir, 'pose_icp.mcap');
    const frames = [0, 1, 2].map(k => ({timeNs: String(5_000_000_000n + BigInt(k) * 100_000_000n), pose: {t: [k, 0, 0], q: [0, 0, 0, 1]}, status: 'refined'}));
    frames.push({timeNs: '6000000000', pose: null, status: 'dropped'});
    const w = await writePoseMcap(out, {topic: ICP_POSE_TOPIC, frames, poseSource: 'icp-frame-to-map'});
    assert.equal(w.poses, 3);
    const track = await readPoseStream(out, ICP_POSE_TOPIC);
    assert.deepEqual(track.map(p => Math.round(p.tx)), [0, 1, 2]);   // the origin anchor survives sanitizing
    assert.equal(track[1].timeMs, 5100);
    // Same camera convention as COLMAP: the viewer composes the optical→Three flip on load.
    assert.deepEqual(Object.values(opticalToThreeCamera(track[0])).slice(3, 7), [1, 0, 0, 0]);
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
});

test('runSlamRefine writes the manifest, runs the tool and registers a verified pose MCAP', async () => {
  const dir = tmp();
  try {
    const {out} = await groundedMcap(dir);
    const poses = await poseMcap(dir);
    const calls = [];
    const command = async (bin, args, {onProgress}) => {
      calls.push({bin, args});
      const man = JSON.parse(fs.readFileSync(args[args.indexOf('--manifest') + 1], 'utf8'));
      assert.equal(man.scale, .25); assert.equal(man.metric, false);
      onProgress({progress: true, stage: 'Refine · frame-to-map ICP', completed: 1, total: 5});
      const rep = {summary: {revisitCorrectionM: {n: 1, median: .1}}, loop: {}, local: [1], revisit: [1, 2]};
      fs.writeFileSync(args[args.indexOf('--out') + 1], JSON.stringify({mode: 'refine', scale: .25, seconds: 1.5, refine: {refined: 5},
        frames: man.frames.map(f => ({index: f.index, timeNs: f.timeNs, pose: f.pose && {t: f.pose.t.map(v => v * .25), q: f.pose.q}, status: 'refined'})),
        before: rep, after: rep, gate: {passed: true, worse: [], better: []}}));
    };
    const stages = [];
    const r = await runSlamRefine({mode: 'refine', depth: {path: out, topic: '/arachnid/depth_grounded'}, pose: {path: poses, topic: '/arachnid/pose_refined', scale: .25},
      outDir: path.join(dir, 'job'), command, python: '/fake/python', onProgress: p => p.stage && stages.push(p.stage)});
    assert.equal(calls.length, 1);
    assert.match(calls[0].args[0], /tools\/slam_refine\.py$/);
    assert.equal(calls[0].args[1], 'refine');
    assert.equal(r.topic, ICP_POSE_TOPIC); assert.equal(r.poses, 6);
    assert.deepEqual(r.before.pairs, {local: 1, revisit: 2});
    assert.equal(r.before.local, undefined);
    assert.ok(stages.some(s => /frame-to-map/.test(s)));
    const track = await readPoseStream(r.out, ICP_POSE_TOPIC);
    assert.ok(Math.abs(track[4].tx - .4 * .25) < 1e-12);
    assert.ok(!fs.existsSync(path.join(dir, 'job', 'depth')), 'temporary depth frames are removed');
    await assert.rejects(runSlamRefine({mode: 'nope'}), /Unknown/);
    await assert.rejects(runSlamRefine({mode: 'drift', depth: {path: out, topic: '/arachnid/depth_grounded'}, pose: {path: poses, topic: '/missing'}, outDir: path.join(dir, 'j2'), command}), /no \/missing topic/);
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
});

test('the job service registers the output capture, reports progress and cancels', async () => {
  const dir = tmp();
  try {
    const catalog = new Map([['d', {id: 'd', name: 'scan-grounded.mcap', path: path.join(dir, 'd.mcap'), kind: 'mcap', sourceCaptureId: 'orin'}], ['p', {id: 'p', name: 'p.mcap', path: path.join(dir, 'p.mcap'), kind: 'mcap'}], ['b', {id: 'b', name: 'x.bag', path: '/x.bag', kind: 'bag'}]]);
    fs.writeFileSync(path.join(dir, 'd.mcap'), 'd'); fs.writeFileSync(path.join(dir, 'p.mcap'), 'p');
    const jobs = new Map(); let saved = 0, release;
    const gateOpen = new Promise(r => { release = r; });
    const svc = createSlamRefineService({workRoot: dir, jobs, catalog, save: () => saved++, getCapture: id => { const c = catalog.get(id); if (!c) throw Error('Unknown source'); return c; },
      publicItem: i => ({id: i.id, name: i.name, kind: i.kind, url: '/api/content/' + i.id}), fileSignature: f => fs.existsSync(f) ? String(fs.statSync(f).size) : 'none',
      run: async ({mode, outDir, onProgress, signal}) => {
        onProgress({stage: 'working', completed: 2, total: 4});
        await Promise.race([gateOpen, new Promise((_, rej) => signal.addEventListener('abort', () => rej(Error('SLAM refinement cancelled'))))]);
        fs.mkdirSync(outDir, {recursive: true});
        if (mode === 'drift') return {mode, report: {summary: {}}};
        const out = path.join(outDir, 'pose_icp.mcap'); fs.writeFileSync(out, 'x');
        return {mode, out, topic: ICP_POSE_TOPIC, poses: 10, gate: {passed: false, worse: ['x'], better: []}, before: {}, after: {}};
      }});
    assert.throws(() => svc.start({mode: 'refine', depth: {id: 'b', topic: '/d'}, pose: {id: 'p', topic: '/p'}}), /rosbag and this server has no rosbag converter/);
    assert.throws(() => svc.start({mode: 'bogus'}), /mode must be/);
    const job = svc.start({mode: 'refine', depth: {id: 'd', topic: '/arachnid/depth_grounded'}, pose: {id: 'p', topic: '/arachnid/pose_refined', scale: .275}});
    await new Promise(r => setTimeout(r, 10));
    assert.equal(job.state, 'processing'); assert.equal(job.completed, 2); assert.equal(job.total, 4);
    release();
    await new Promise(r => setTimeout(r, 30));
    assert.equal(job.state, 'done', job.error);
    assert.equal(job.output.id, `slampose-${job.id}`);
    const entry = catalog.get(job.output.id);
    assert.equal(entry.sourceCaptureId, 'orin'); assert.equal(entry.slamPose.topic, ICP_POSE_TOPIC);
    assert.match(entry.source, /Refined \(ICP\) · 10 metric poses · gate: worse/);
    assert.equal(entry.name, 'scan-pose-icp.mcap');
    assert.equal(saved, 1);
    // Cancellation
    let rel2; const g2 = new Promise(r => { rel2 = r; }); void g2;
    const svc2 = createSlamRefineService({workRoot: dir, jobs, catalog, save() {}, getCapture: id => catalog.get(id), publicItem: i => i, fileSignature: () => 's',
      run: ({signal}) => new Promise((_, rej) => signal.addEventListener('abort', () => rej(Error('cancelled'))))});
    const j2 = svc2.start({mode: 'drift', depth: {id: 'd', topic: '/arachnid/depth_grounded'}, pose: {id: 'p', topic: '/p'}});
    assert.deepEqual(svc2.cancel(j2.id), {id: j2.id, state: 'cancelling'});
    await new Promise(r => setTimeout(r, 10));
    assert.equal(j2.state, 'cancelled');
    assert.throws(() => svc2.cancel(j2.id), /not processing/);
    void rel2;
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
});

test('drift view helpers format reports, before/after and the gate', () => {
  const rep = (m, l) => ({summary: {revisitCorrectionM: {n: 4, median: m}, revisitCorrectionDeg: {n: 4, median: 2}, revisitHoldoutCorrectionM: {n: 2, median: m}, localCorrectionM: {n: 9, median: l}, localResidualM: {n: 9, median: .02},
    revisitVerified: 4, revisitCandidates: 6, localVerified: 9, localPairs: 10}, loop: {pathLengthM: 4.5, endToStartM: 2.8, returnsToStart: false}});
  const rows = driftRows(rep(.138, .033));
  assert.equal(rows[0].value, '13.8 cm · 2.00°'); assert.match(rows[0].detail, /4\/6/);
  assert.match(rows.at(-1).value, /no loop \(ends 2\.80 m/);
  const t = compareTable([{title: 'Input', report: rep(.138, .033)}, {title: 'ICP', report: rep(.09, .04)}, {title: 'nothing'}]);
  assert.deepEqual(t.titles, ['Input', 'ICP']);
  assert.ok(t.rows[0].cells[1].better); assert.ok(t.rows[2].cells[1].worse);
  assert.equal(t.rows[0].cells[0].text, '13.8 cm'); assert.equal(t.rows[0].cells[0].sub, '2.00°'); assert.equal(t.rows.at(-1).cells[0].text, 'no loop');
  assert.match(gateText({passed: false, worse: ['a'], better: ['b']}), /Worse than its input: a \(better: b\)/);
  assert.equal(jobProgressText({state: 'processing', stage: 'Refine', completed: 3, total: 10}), 'Refine · 3/10');
  assert.deepEqual(DRIFT_POSE_MODES.map(m => m[0]), ['icp', 'optimized']);
  const dt = depthTermRows({depthCheck: {sensorTopic: '/d455/depth', terms: {revisitCorrectionM: {enhanced: .1297, sensor: .0446, depthTerm: .0851}},
    agreement: {absDiffM: {n: 56, median: .051, p90: .181}, ratio: {n: 56, median: 1.003}, ratioSpread: .024, ratioStep: {n: 55, p90: .016}}}});
  assert.deepEqual(dt.rows[0], {label: 'Revisit drift', enhanced: '13.0 cm', sensor: '4.5 cm', depthTerm: '+8.5 cm'});
  assert.match(dt.warn, /5\.1 cm median \(p90 18\.1 cm\).*aggression 0/);
  assert.equal(depthTermRows({summary: {}}), null);
  const att = attachSensorDepth([{timeNs: '1000000000', width: 2, height: 1}, {timeNs: '2000000000', width: 2, height: 1}],
    [{timeNs: '1005000000', width: 2, height: 1, z16: Buffer.alloc(4), depthScaleM: .001}, {timeNs: '2100000000', width: 2, height: 1, z16: Buffer.alloc(4)}]);
  assert.equal(att.attached, 1); assert.ok(att.frames[0].sensor); assert.equal(att.frames[1].sensor, undefined);
  assert.equal(DRIFT_TOPICS.optimized, OPTIMIZED_POSE_TOPIC);
  assert.deepEqual(compactReport({a: 1, local: [1, 2], revisit: [{i: 1, j: 7}]}), {a: 1, pairs: {local: 2, revisit: 1}, revisitPairs: [[1, 7]]});
});

const python = slamRefinePython();
const hasOpen3d = fs.existsSync(python) && spawnSync(python, ['-c', 'import open3d, numpy'], {encoding: 'utf8'}).status === 0;
test('end to end: real Python drift check + refinement on a synthetic grounded MCAP', {skip: !hasOpen3d && 'no open3d python'}, async () => {
  const dir = tmp();
  try {
    const {out} = await groundedMcap(dir, 8);
    const poses = await poseMcap(dir, 8);
    // Wall + step seen head-on; the poses walk 0.1 m (unscaled, metric scale 0.05 → 5 mm/frame).
    const drift = await runSlamRefine({mode: 'drift', depth: {path: out, topic: '/arachnid/depth_grounded'}, pose: {path: poses, topic: '/arachnid/pose_refined', scale: .05},
      outDir: path.join(dir, 'drift'), options: {pixelStride: 1, voxel: .05}});
    assert.equal(drift.mode, 'drift'); assert.equal(drift.report.scale, .05); assert.ok(drift.report.summary.localPairs >= 7);
    const r = await runSlamRefine({mode: 'refine', depth: {path: out, topic: '/arachnid/depth_grounded'}, pose: {path: poses, topic: '/arachnid/pose_refined', scale: .05},
      outDir: path.join(dir, 'refine'), options: {pixelStride: 1, voxel: .05}});
    assert.equal(r.topic, ICP_POSE_TOPIC); assert.ok(r.poses >= 2); assert.ok(r.gate);
    assert.equal((await readPoseStream(r.out, ICP_POSE_TOPIC)).length, r.poses);
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
});

test('arkitToOptical equals R_arkit · diag(1,-1,-1) (ARKit camera axes → optical axes)', async () => {
  const {arkitToOptical} = await import('./slam-refine.mjs');
  const R = ({x, y, z, w}) => [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]];
  for (const raw of [[0, 0, 0, 1], [.1, .3, -.2, .92], [.5, -.5, .5, .5], [-.3, .1, .8, .2]]) {
    const n = Math.hypot(...raw), q = {x: raw[0] / n, y: raw[1] / n, z: raw[2] / n, w: raw[3] / n};
    const want = R(q).map(r => [r[0], -r[1], -r[2]]).flat(), got = R(arkitToOptical(q)).flat();
    for (let i = 0; i < 9; i++) assert.ok(Math.abs(want[i] - got[i]) < 1e-12, `element ${i}`);
  }
});

test('rosbag feeds are read from the shared bag→MCAP conversion; an unusable bag topic fails with its reason', async () => {
  const dir = tmp();
  try {
    fs.writeFileSync(path.join(dir, 'scan.bag'), 'bag'); fs.writeFileSync(path.join(dir, 'conv.mcap'), 'mcap');
    const catalog = new Map([['b', {id: 'b', name: 'scan.bag', path: path.join(dir, 'scan.bag'), kind: 'bag'}]]);
    const manifest = {topics: [{topic: '/depth', role: 'depth'}, {topic: '/pose', role: 'pose'}], skipped: [{topic: '/raw', reason: 'no metric depth scale: Depth_Units is not recorded'}], registration: []};
    const converted = []; const seen = [];
    const svc = createSlamRefineService({workRoot: dir, jobs: new Map(), catalog, save: () => {}, getCapture: id => catalog.get(id),
      publicItem: i => i, fileSignature: f => String(fs.statSync(f).size),
      mcapFor: async (capture, {onProgress}) => { converted.push(capture.id); onProgress({stage: 'Converting rosbag to MCAP · 1/1'}); return {capture: {id: 'bagmcap-b', kind: 'mcap', path: path.join(dir, 'conv.mcap')}, manifest}; },
      run: async ({depth, pose, outDir}) => { fs.mkdirSync(outDir, {recursive: true}); seen.push(depth, pose); return {mode: 'drift', report: {summary: {}}}; }});
    const job = svc.start({mode: 'drift', depth: {id: 'b', topic: '/depth'}, pose: {id: 'b', topic: '/pose', metric: true, convention: 'arkit'}});
    for (let i = 0; i < 50 && job.state === 'processing'; i++) await new Promise(r => setTimeout(r, 5));
    assert.equal(job.state, 'done', job.error);
    assert.deepEqual(seen.map(s => [s.path, s.topic]), [[path.join(dir, 'conv.mcap'), '/depth'], [path.join(dir, 'conv.mcap'), '/pose']]);
    assert.deepEqual(converted, ['b', 'b']);
    const bad = svc.start({mode: 'drift', depth: {id: 'b', topic: '/raw'}, pose: {id: 'b', topic: '/pose', metric: true}});
    for (let i = 0; i < 50 && bad.state === 'processing'; i++) await new Promise(r => setTimeout(r, 5));
    assert.equal(bad.state, 'failed'); assert.match(bad.error, /\/raw could not be read from the rosbag: no metric depth scale/);
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
});
