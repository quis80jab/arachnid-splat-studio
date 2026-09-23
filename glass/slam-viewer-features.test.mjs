// Focused tests for the advanced SLAM viewer extensions:
//   A) per-frame registered sensor depth from an MCAP (identity registration) + rig-bag clock-offset
//   B) VIO pose-track decode (Transform + PoseStamped) and the 3-way (COLMAP/iPad/VIO) fusion
//   C) metric SLAM dataset making that inspectPreparedDataset accepts
// Heavy real-data tests skip cleanly when the tank MCAP or ffmpeg is unavailable.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const TANK = '/Users/ben/work/splat-glass-mockup/workspace/tank-test/ipad-may27-256-split/tank-real.mcap';
const FFMPEG = process.env.FFMPEG_BIN || '/opt/homebrew/bin/ffmpeg';
const haveData = () => { try { return fs.existsSync(TANK) && fs.existsSync(FFMPEG); } catch { return false; } };

// ---------------------------------------------------------------- B: pose decode
test('B: previewPose decodes native Transform, PoseStamped and nested pose shapes', async () => {
  const {previewPose} = await import('./slam-preview-data.js');
  const {decodeTransform} = await import('./reader/scan-viewer.js');
  const buf = Buffer.alloc(56); [1.5, -2, 0.25, 0, 0, 0, 1].forEach((v, i) => buf.writeDoubleLE(v, i * 8));
  const p = previewPose(decodeTransform(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength)), 100);
  assert.deepEqual([p.tx, p.ty, p.tz, p.qw], [1.5, -2, 0.25, 1]);                       // bag T265 VIO
  assert.equal(previewPose({translation: {x: 1, y: 2, z: 3}, rotation: {x: 0, y: 0, z: 0, w: 1}}, 1).tx, 1); // ARKit PoseStamped
  assert.equal(previewPose({pose: {pose: {position: {x: 4, y: 5, z: 6}, orientation: {x: 0, y: 0, z: 0, w: 1}}}}, 1).tz, 6); // ROS Odometry
  assert.equal(previewPose({translation: {x: 1, y: 2, z: 3}}, 1), null);                // no rotation → rejected
});

// ---------------------------------------------------------------- B: 3-way fusion
test('B: fusePoseTracks fuses COLMAP + iPad + VIO, recovers scale and fills gaps', async () => {
  const {fusePoseTracks} = await import('./slam-preview-data.js');
  const mk = (n, f) => Array.from({length: n}, (_, k) => ({tx: f(k), ty: 0, tz: 0, qx: 0, qy: 0, qz: 0, qw: 1, timeMs: k * 100}));
  const fused = fusePoseTracks(mk(6, k => k * 0.5), mk(10, k => k + 0.01), mk(10, k => k));  // colmap half-scale
  assert.equal(fused.mode, 'fused');
  assert.equal(fused.fused, true);
  assert.ok(Math.abs(fused.scale - 0.5) < 1e-6, 'recovers COLMAP scale');
  assert.equal(fused.track.length, 10, '6 COLMAP + 4 VIO-filled');
  assert.equal(fused.contributions.vio.fused, true);
  assert.equal(fusePoseTracks([], [], mk(10, k => k)).mode, 'vio');   // no COLMAP → metric VIO preferred
  assert.equal(fusePoseTracks(mk(8, k => k), []).mode, 'colmap');     // back-compat 2-arg
});

// ---------------------------------------------------------------- A: rig-bag clock offset
test('A: estimateClockOffsetNs finds a constant colour↔depth clock skew', async () => {
  const {estimateClockOffsetNs} = await import('./tools/rig_bag_sample.mjs');
  const color = Array.from({length: 12}, (_, k) => BigInt(k) * 1_000_000_000n);          // 1 fps colour, big gaps
  const depth = Array.from({length: 12}, (_, k) => BigInt(k) * 1_000_000_000n + 300_000_000n); // +300 ms into the gap
  const e = estimateClockOffsetNs(color, depth, 30);
  assert.equal(e.applied, true, 'a constant offset is found');
  assert.equal(e.eligibleAtZero, 0, 'no pairs at offset 0');
  assert.ok(e.eligible >= 12, 'all frames pair after applying the offset');
  assert.ok(Math.abs(Number(e.offsetNs)) >= 250_000_000 && Math.abs(Number(e.offsetNs)) <= 350_000_000, 'offset magnitude ~300 ms');
  assert.ok(e.medianResidualNs != null && Number(e.medianResidualNs) < 1_000_000, 'residual < 1 ms after offset');
});

// ---------------------------------------------------------------- A: mcap sensor depth
test('A: sampleMcapColor emits per-frame registered sensor depth (identity)', async (t) => {
  if (!haveData()) return t.skip('tank mcap or ffmpeg unavailable');
  const {sampleMcapColor} = await import('./depth-pipeline.mjs');
  const out = path.join(os.tmpdir(), 'a-mcap-' + Date.now());
  const {report, frames} = await sampleMcapColor({file: TANK, topic: '/d455/color', outDir: out, maxFrames: 3, maxDeltaMs: 30});
  try {
    assert.equal(report.schema, 'arachnid.rig-depth-sample/v1');
    assert.equal(report.registration.registered, true);
    assert.ok(['Global Time', 'System Time'].includes(report.registration.clockDomain));
    assert.equal(report.counts.registered, 3);
    assert.ok(report.camera && Number.isFinite(report.camera.fx), 'colour camera_info resolved');
    for (const f of frames) {
      assert.equal(f.depthRegistered, true);
      assert.ok(f.sensorDepth && Array.isArray(f.sensorShape));
      assert.equal(fs.statSync(path.join(out, f.sensorDepth)).size, f.sensorShape[0] * f.sensorShape[1] * 4);
      // exactly the fields compare_depth.validate_pair recomputes and requires
      assert.equal(f.timestamp_ns, f.color.timestampNs);
      assert.equal(String(BigInt(f.depth.timestampNs) - BigInt(f.timestamp_ns)), f.depth.deltaNs);
      assert.ok(Math.abs(f.depth.deltaMs) <= report.registration.maxDeltaMs);
    }
  } finally { fs.rmSync(out, {recursive: true, force: true}); }
});

// ---------------------------------------------------------------- C: dataset accepted
test('C: prepareSlamViewerDataset builds a metric dataset inspectPreparedDataset accepts', async (t) => {
  if (!haveData()) return t.skip('tank mcap or ffmpeg unavailable');
  const {openRecording} = await import('./weave.mjs');
  const {writeGroundedMcap} = await import('./depth-ground.mjs');
  const {decodeArachnidPayload} = await import('./reader/scan-viewer.js');
  const {prepareSlamViewerDataset} = await import('./slam-viewer-dataset.mjs');
  const {inspectPreparedDataset} = await import('./reconstruct-request.mjs');
  const work = path.join(os.tmpdir(), 'c-' + Date.now()); fs.mkdirSync(work, {recursive: true});
  try {
    // Build a small grounded-depth MCAP at the tank colour times with a constant metric depth
    // (exercises the C producer + validator without needing the Depth-Anything model).
    const rec = await openRecording(TANK); const times = []; let cam = null;
    try {
      const chans = [...rec.reader.channelsById.values()], sn = c => rec.reader.schemasById.get(c?.schemaId)?.name;
      const ci = chans.find(c => c.topic === '/d455/color/camera_info');
      for await (const m of rec.reader.readMessages({topics: ['/d455/color/camera_info']})) { cam = decodeArachnidPayload(sn(ci), ci.messageEncoding, m.data); break; }
      for await (const m of rec.reader.readMessages({topics: ['/d455/color']})) { times.push(String(m.logTime)); if (times.length >= 8) break; }
    } finally { await rec.close(); }
    const W = cam.width, H = cam.height, z16dir = path.join(work, 'z16'); fs.mkdirSync(z16dir);
    const z16 = Buffer.alloc(W * H * 2); for (let i = 0; i < W * H; i++) z16.writeUInt16LE(2000, i * 2);   // 2.0 m
    const gframes = times.map((tstamp, i) => { const f = path.join(z16dir, i + '.z16'); fs.writeFileSync(f, z16); return {z16File: f, width: W, height: H, logTimeNs: tstamp, timestamp_ns: tstamp, sequence: i}; });
    const grounded = path.join(work, 'grounded.mcap');
    await writeGroundedMcap(grounded, {frames: gframes, camera: cam});
    const outDir = path.join(work, 'ds');
    const r = await prepareSlamViewerDataset({colorCapture: {path: TANK, kind: 'mcap', id: 'tank'}, colorTopic: '/d455/color',
      depthCapture: {path: grounded}, depthTopic: '/arachnid/depth_grounded', poseCapture: {path: TANK, kind: 'mcap'}, poseTopic: '/arkit/pose',
      poseMode: 'vio', poseMetric: true, outDir, maxFrames: 8, seedStride: 8});
    const insp = await inspectPreparedDataset(r.dataset);
    assert.ok(insp.frames >= 8, 'frames > 0');
    assert.equal(insp.summary.cameras, 1);
    assert.ok(insp.summary.points3D > 0, 'points3D > 0');
    assert.equal(insp.scaleSource, 'vio');
    assert.equal(insp.scale.units, 'meters', 'metric scale');
    assert.equal(r.mode, 'slam-metric');
    assert.ok(r.maxSelfProjectionResidualPx < 1, 'metric deprojection self-consistent');
  } finally { fs.rmSync(work, {recursive: true, force: true}); }
});
