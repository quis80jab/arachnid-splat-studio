// Focused tests for the metric-grounding producer:
//  - groundedCameraInfo() derives / scales pinhole intrinsics and refuses uncalibrated input,
//  - writeGroundedMcap() emits a verifiable /arachnid/depth_grounded MCAP whose depth payload
//    satisfies normalizeDepth() and whose topic naming satisfies previewChannels(),
//  - tools/depth_ground.py's grounding math (spawned; skipped when no numpy python is present).
import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {writeGroundedMcap, groundedCameraInfo, GROUNDED_DEPTH_TOPIC, GROUNDED_INFO_TOPIC} from './depth-ground.mjs';
import {openRecording} from './weave.mjs';
import {decodeArachnidPayload} from './reader/scan-viewer.js';
import {normalizeDepth, previewChannels} from './slam-preview-data.js';

const ROOT = path.dirname(fileURLToPath(import.meta.url));

test('groundedCameraInfo derives, scales and refuses intrinsics', () => {
  const a = groundedCameraInfo({width: 640, height: 480, fx: 600, fy: 600, cx: 320, cy: 240}, 640, 480);
  assert.deepEqual([a.fx, a.fy, a.cx, a.cy], [600, 600, 320, 240]);
  assert.equal(a.distortion_model, 'none');
  assert.deepEqual(a.K, [600, 0, 320, 0, 600, 240, 0, 0, 1]);
  // Calibration at a different resolution is scaled to the grounded frame size.
  const s = groundedCameraInfo({width: 320, height: 240, K: [300, 0, 160, 0, 300, 120, 0, 0, 1]}, 640, 480);
  assert.deepEqual([s.fx, s.fy, s.cx, s.cy], [600, 600, 320, 240]);
  assert.throws(() => groundedCameraInfo({width: 10, height: 10}, 10, 10), /calibration cannot be invented/);
});

test('writeGroundedMcap emits a verified Z16 depth MCAP that satisfies the SLAM depth contract', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'grounded-'));
  try {
    const w = 4, h = 3;
    const frames = [0, 1].map(i => {
      const z16 = Buffer.alloc(w * h * 2);
      for (let p = 0; p < w * h; p++) z16.writeUInt16LE((p + 1) * 100 + i, p * 2);  // millimetres
      const file = path.join(dir, `f${i}.z16`);
      fs.writeFileSync(file, z16);
      return {z16File: file, width: w, height: h, logTimeNs: String(1000 + i * 1000), publishTimeNs: String(1000 + i * 1000),
        sequence: i, timestamp_ns: String(1000 + i * 1000), name: `${i}.png`, fit: {a: 2, b: 0.5}};
    });
    const camera = {width: w, height: h, fx: 2.0, fy: 2.0, cx: 2.0, cy: 1.5};
    const out = path.join(dir, 'depth_grounded.mcap');
    const result = await writeGroundedMcap(out, {frames, camera});
    assert.equal(result.verified.ok, true);
    assert.equal(result.verified.frameCount, 2);
    assert.equal(result.depthTopic, GROUNDED_DEPTH_TOPIC);
    assert.ok(fs.existsSync(out));

    // Reopen and confirm the depth payload passes the viewer's normalizeDepth().
    const rec = await openRecording(out);
    try {
      const chans = [...rec.reader.channelsById.values()];
      const depthCh = chans.find(c => c.topic === GROUNDED_DEPTH_TOPIC);
      const infoCh = chans.find(c => c.topic === GROUNDED_INFO_TOPIC);
      assert.ok(depthCh && infoCh, 'grounded MCAP must carry depth + camera_info channels');
      assert.equal(rec.reader.schemasById.get(depthCh.schemaId)?.name, 'arachnid.sensor.DepthImage');
      assert.equal(rec.reader.schemasById.get(infoCh.schemaId)?.name, 'arachnid.sensor.CameraInfo');
      let checked = 0;
      for await (const m of rec.reader.readMessages({topics: [GROUNDED_DEPTH_TOPIC]})) {
        const payload = decodeArachnidPayload('arachnid.sensor.DepthImage', 'json', m.data);
        assert.equal(payload.encoding, 'mono16');
        assert.equal(payload.depth_scale_m, 0.001);
        const nd = normalizeDepth(payload);
        assert.equal(nd.data.length, w * h * 2, 'normalizeDepth must yield tightly packed Z16');
        assert.equal(nd.depthScaleM, 0.001);
        checked++;
      }
      assert.equal(checked, 2);
    } finally { await rec.close(); }

    // The grounded topic naming resolves as depth+CameraInfo for the SLAM previewer.
    const fakeSource = {
      channels: new Map([[1, {topic: GROUNDED_DEPTH_TOPIC, schemaId: 10, messageEncoding: 'json'}], [2, {topic: GROUNDED_INFO_TOPIC, schemaId: 11, messageEncoding: 'json'}]]),
      schemas: new Map([[10, {name: 'arachnid.sensor.DepthImage'}], [11, {name: 'arachnid.sensor.CameraInfo'}]]),
      chanTimeline: new Map([[1, [{}]], [2, [{}]]])};
    const ch = previewChannels(fakeSource, GROUNDED_DEPTH_TOPIC);
    assert.equal(ch.depth.topic, GROUNDED_DEPTH_TOPIC);
    assert.equal(ch.info.topic, GROUNDED_INFO_TOPIC);
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
});

const PYTHON = process.env.SPLAT_STUDIO_DEPTH_ANYTHING_PYTHON || path.join(os.homedir(), '.venvs', 'depth-anything', 'bin', 'python');
test('depth_ground.py grounding math (robust affine + full-frame apply + Z16)', {skip: !fs.existsSync(PYTHON) ? 'no numpy python' : false}, () => {
  const r = spawnSync(PYTHON, [path.join(ROOT, 'tools', 'depth_ground_test.py')], {encoding: 'utf8'});
  assert.equal(r.status, 0, `depth_ground_test.py failed:\n${r.stdout}\n${r.stderr}`);
  assert.match(r.stdout, /depth_ground_test: PASS/);
});
