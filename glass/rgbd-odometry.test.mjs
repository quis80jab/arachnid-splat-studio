// RGB-D odometry pose source:
//  - opticalToArkitPose() converts the tool's optical camera→world poses to the viewer's metric
//    (ARKit/Three) convention,
//  - writeRgbdPoseMcap() emits a verified /arachnid/pose_rgbd MCAP that readExternalPoseTrack()
//    (the SLAM viewer's pose-feed reader) accepts as a moving metric track — no pose dropped,
//  - runRgbdOdometry() drives tools/rgbd_odometry.py with the request and wraps its report,
//  - the Python synthetic suite (skipped when the slam-refine venv is absent).
import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {opticalToArkitPose, writeRgbdPoseMcap, runRgbdOdometry, normalizeRgbdRequest, RGBD_POSE_TOPIC, RGBD_PYTHON} from './rgbd-odometry.mjs';
import {openRecording} from './weave.mjs';
import {readExternalPoseTrack} from './slam-preview-data.js';
import {IndexedMcapSource} from './reader/scan-viewer.js';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const PYTHON = process.env.SPLAT_STUDIO_SLAM_REFINE_PYTHON || RGBD_PYTHON;

test('opticalToArkitPose flips world and camera about X', () => {
  const id = opticalToArkitPose({translation: [1, 2, 3], rotation: [0, 0, 0, 1]});
  assert.deepEqual(id.translation, [1, -2, -3]);
  assert.deepEqual(id.rotation.map(v => +v.toFixed(12)), [0, 0, 0, 1]);
  // 90° yaw about optical +y (down) is a yaw about -y in the flipped frame: same axis, opposite sign.
  const s = Math.SQRT1_2, r = opticalToArkitPose({translation: [0, 0, 0], rotation: [0, s, 0, s]});
  assert.deepEqual(r.rotation.map(v => +v.toFixed(9)), [0, -s, 0, s].map(v => +v.toFixed(9)));
  assert.throws(() => opticalToArkitPose({translation: [0, 0], rotation: [0, 0, 0, 1]}), /three finite/);
});

test('normalizeRgbdRequest validates topics and clamps knobs', () => {
  const r = normalizeRgbdRequest({id: 'cap', colorTopic: '/c', depthTopic: '/d', stride: 0, maxWidth: 99999});
  assert.equal(r.depthId, 'cap');
  assert.equal(r.stride, 1);
  assert.equal(r.maxWidth, 1920);
  assert.throws(() => normalizeRgbdRequest({id: 'cap', colorTopic: '/c'}), /metric depth topic/);
  assert.throws(() => normalizeRgbdRequest({id: 'cap', colorTopic: 'c', depthTopic: '/d'}), /colour topic/);
  assert.throws(() => normalizeRgbdRequest({id: 'cap', colorTopic: '/c', depthTopic: '/d', startSec: 5, endSec: 2}), /end after/);
});

// Range-serving fetch over a local file (IndexedMcapSource reads MCAPs by HTTP Range in the app).
const fileFetch = file => async (_url, {headers} = {}) => {
  const buf = fs.readFileSync(file), size = buf.length, spec = /bytes=(\d*)-(\d*)/.exec(headers?.Range || '');
  let a, b;
  if (spec[1] === '') { a = Math.max(0, size - Number(spec[2])); b = size - 1; } else { a = Number(spec[1]); b = spec[2] === '' ? size - 1 : Math.min(size - 1, Number(spec[2])); }
  return new Response(buf.subarray(a, b + 1), {status: 206, headers: {'Content-Range': `bytes ${a}-${b}/${size}`}});
};

function poses(n) {
  // A camera walking +z (forward, optical) 5 cm per frame and yawing 1°/frame; frame 0 = identity.
  return Array.from({length: n}, (_, i) => {
    const a = i * Math.PI / 360;
    return {index: i, logTimeNs: String(1_700_000_000_000_000_000n + BigInt(i) * 100_000_000n), ok: i !== 3,
      translation: [0.01 * i, 0, 0.05 * i], rotation: [0, Math.sin(a), 0, Math.cos(a)], keyframe: i % 4 === 0};
  });
}

test('writeRgbdPoseMcap emits a verified metric pose MCAP the SLAM pose reader accepts', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'rgbd-pose-'));
  try {
    const out = path.join(dir, 'pose_rgbd.mcap');
    const written = await writeRgbdPoseMcap(out, {poses: poses(12), provenance: {colorTopic: '/c', depthTopic: '/d'}});
    assert.equal(written.poses, 11, 'the lost frame (ok:false) is not written');
    assert.equal(written.verified.ok, true);
    const opened = await openRecording(out);
    try {
      const ch = [...opened.reader.channelsById.values()].find(c => c.topic === RGBD_POSE_TOPIC);
      assert.equal(ch.metadata.get('metric'), 'true');
      assert.match(ch.metadata.get('camera_convention'), /^arkit/);
    } finally { await opened.close(); }
    const source = await IndexedMcapSource.open('file://pose_rgbd.mcap', {fetchImpl: fileFetch(out)});
    const track = await readExternalPoseTrack(source, RGBD_POSE_TOPIC);
    assert.equal(track.length, 11, 'no pose dropped by the sanitizer (the origin is the centroid, never an exact 0,0,0)');
    assert.equal(track.health.valid, true);
    // Metric: consecutive spacing preserved (√(0.01²+0.05²) per frame; frame 3 is absent).
    const d = (a, b) => Math.hypot(a.tx - b.tx, a.ty - b.ty, a.tz - b.tz);
    assert.ok(Math.abs(d(track[0], track[1]) - Math.hypot(0.01, 0.05)) < 1e-9);
    // Forward motion is optical +z, i.e. -z in the ARKit convention.
    assert.ok(track.at(-1).tz < track[0].tz);
    await assert.rejects(writeRgbdPoseMcap(path.join(dir, 'x.mcap'), {poses: poses(2).map(p => ({...p, ok: false}))}), /lost track/);
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
});

test('runRgbdOdometry passes the request to rgbd_odometry.py and wraps its report', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'rgbd-run-'));
  try {
    const fakePython = path.join(dir, 'python');
    fs.writeFileSync(fakePython, '#!/bin/sh\nexit 0\n', {mode: 0o755});
    const capture = {id: 'cap', kind: 'mcap', path: path.join(dir, 'in.mcap')};
    let seen;
    const stages = [];
    const result = await runRgbdOdometry({colorCapture: capture, depthCapture: {...capture, id: 'ground'},
      request: {id: 'cap', colorTopic: '/d455/color', depthTopic: '/arachnid/depth_grounded', stride: 2, startSec: 1, endSec: 4},
      outDir: path.join(dir, 'out'), pythonPath: fakePython, onProgress: p => p.stage && stages.push(p.stage),
      command: async (bin, args, opts) => {
        seen = {bin, args, opts};
        const runDir = args[args.indexOf('--out') + 1];
        fs.mkdirSync(runDir, {recursive: true});
        fs.writeFileSync(path.join(runDir, 'report.json'), JSON.stringify({poses: poses(6), stats: {trajectoryLengthM: 0.25, lost: 1}}));
        return {code: 0};
      }});
    assert.equal(seen.bin, fakePython);
    assert.ok(seen.args[0].endsWith(path.join('tools', 'rgbd_odometry.py')));
    for (const [flag, value] of [['--color-topic', '/d455/color'], ['--depth-topic', '/arachnid/depth_grounded'], ['--stride', '2'], ['--start-sec', '1'], ['--end-sec', '4']])
      assert.equal(seen.args[seen.args.indexOf(flag) + 1], value, flag);
    assert.equal(result.topic, RGBD_POSE_TOPIC);
    assert.equal(result.poses, 5);
    assert.ok(fs.existsSync(result.out));
    assert.ok(stages.some(s => /verifying metric pose MCAP/.test(s)));
    await assert.rejects(runRgbdOdometry({colorCapture: {...capture, kind: 'bag'}, depthCapture: capture, request: {id: 'cap', colorTopic: '/c', depthTopic: '/d'},
      outDir: path.join(dir, 'o2'), pythonPath: fakePython, mcapFor: null}), /no rosbag converter/);
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
});

test('rgbd_odometry_test.py: synthetic RGB-D trajectory recovered in metres', {skip: !fs.existsSync(PYTHON) ? 'no slam-refine venv' : false, timeout: 600000}, () => {
  const run = spawnSync(PYTHON, ['-m', 'unittest', 'rgbd_odometry_test.py'], {cwd: path.join(ROOT, 'tools'), encoding: 'utf8', timeout: 600000});
  assert.equal(run.status, 0, run.stderr.slice(-3000));
});

test('rosbag inputs resolve through the bag→MCAP conversion and refuse unregistered depth with its reason', async () => {
  const {resolveRgbdInputs} = await import('./rgbd-odometry.mjs');
  const C = '/device_0/sensor_1/Color_0/image/data', D = '/device_0/sensor_0/Depth_0/image/data';
  const manifest = registration => ({topics: [{topic: C, role: 'color'}, {topic: D, role: 'depth'}, {topic: D + '/aligned_to_color', role: 'depth'}], skipped: [], registration: [{colorTopic: C, depthTopic: D, ...registration}]});
  const bag = {id: 'b', name: 'scan.bag', path: '/x/scan.bag', kind: 'bag'};
  const request = {colorTopic: C, depthTopic: D};
  let calls = 0;
  const mcapFor = m => async () => { calls++; return {capture: {id: 'bagmcap-b', kind: 'mcap', path: '/x/conv.mcap'}, manifest: m}; };
  const same = await resolveRgbdInputs({colorCapture: bag, depthCapture: bag, request, mcapFor: mcapFor(manifest({registered: true, basis: 'identical recorded pinhole calibration'}))});
  assert.equal(calls, 1); assert.equal(same.colorCapture.path, '/x/conv.mcap'); assert.equal(same.colorCapture.id, 'b'); assert.equal(same.request.depthTopic, D);
  const aligned = await resolveRgbdInputs({colorCapture: bag, depthCapture: bag, request, mcapFor: mcapFor(manifest({registered: false, reason: 'different cameras', alignedTopic: D + '/aligned_to_color', alignment: 'registerDepth'}))});
  assert.equal(aligned.request.depthTopic, D + '/aligned_to_color'); assert.equal(aligned.request.depthInfoTopic, D + '/aligned_to_color/camera_info');
  await assert.rejects(resolveRgbdInputs({colorCapture: bag, depthCapture: bag, request, mcapFor: mcapFor(manifest({registered: false, reason: 'depth 848x480 and colour 1280x720 are different cameras; no shared recorded extrinsic'}))}),
    /Depth is not registered to colour: depth 848x480 and colour 1280x720 are different cameras/);
  await assert.rejects(resolveRgbdInputs({colorCapture: bag, depthCapture: bag, request, mcapFor: null}), /no rosbag converter/);
  await assert.rejects(resolveRgbdInputs({colorCapture: {kind: 'video', name: 'a.mp4'}, depthCapture: bag, request, mcapFor: null}), /a.mp4 is a video source/);
});
