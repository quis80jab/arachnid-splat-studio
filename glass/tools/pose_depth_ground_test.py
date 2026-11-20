#!/usr/bin/env python3
"""Focused test for pose_depth_ground.py.

Synthesises DA3-like windows: each window of 4 frames shares one arbitrary relative scale k_w,
true metric depth Z, relative = Z / k_w. Sparse anchors carry 5 % multiplicative noise and 10 %
gross outliers. Asserts that
  1. every frame's grounded scale is within 1.5 % of its window's true k_w (robust window fit),
  2. the per-frame correction never exceeds the bound,
  3. the Z16 output round-trips to metres (mm) and leaves invalid prediction pixels at 0,
  4. a distorted source is undistorted (output camera says distortion none),
  5. an existing output directory is refused.

Run: ~/.venvs/slam-refine/bin/python tools/pose_depth_ground_test.py
"""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    rng = np.random.default_rng(7)
    W, H = 96, 72
    K = [[80.0, 0, 48.0], [0, 80.0, 36.0], [0, 0, 1]]
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); pred = t / 'pred'; (pred / 'raw').mkdir(parents=True)
        frames, anchors, truth = [], {}, {}
        for i in range(12):
            win = i // 4; k = [0.4, 2.5, 7.0][win]
            yy, xx = np.mgrid[0:H, 0:W]
            Z = 1.5 + 2.0 * (xx / W) + 0.5 * np.sin(yy / 9.0) + 0.1 * i
            rel = (Z / k).astype(np.float32); rel[0:3, 0:3] = 0          # invalid prediction pixels
            name = f'{i:05d}.jpg'; np.save(pred / 'raw' / f'{i:05d}.npy', rel)
            frames.append({'name': name, 'rawDepthPath': f'raw/{i:05d}.npy', 'windowIndex': win})
            u = rng.uniform(4, W - 5, 300); v = rng.uniform(4, H - 5, 300)
            z = Z[v.astype(int), u.astype(int)] * np.exp(rng.normal(0, 0.05, 300))
            bad = rng.random(300) < 0.1; z[bad] *= rng.uniform(0.3, 3.0, bad.sum())
            anchors[name] = {'anchors': np.c_[u, v, z].tolist(), 'logTimeNs': str(10**18 + i * 66_000_000)}
            truth[name] = k
        (pred / 'report.json').write_text(json.dumps({'model': 'synthetic', 'settings': {'windowSize': 4}, 'frames': frames}))
        a = t / 'anchors.json'
        a.write_text(json.dumps({'K': K, 'dist': [0.0, 0.0, 0.0, 0.0], 'width': W, 'height': H, 'frames': anchors}))
        out = t / 'out'
        run = lambda *x: subprocess.run([sys.executable, str(HERE / 'pose_depth_ground.py'), *x], capture_output=True, text=True)
        r = run('--prediction', str(pred), '--anchors', str(a), '--out', str(out))
        assert r.returncode == 0, r.stdout + r.stderr
        rep = json.loads((out / 'report.json').read_text())
        for f in rep['frames']:
            k = truth[f['name']]
            assert abs(f['scale'] / k - 1) < 0.015, (f['name'], f['scale'], k)
            assert abs(f['frameCorrection']) <= rep['frameBound'] + 1e-12
            z16 = np.frombuffer((out / f['z16Path']).read_bytes(), '<u2').reshape(H, W)
            assert (z16[0:3, 0:3] == 0).all()
            rel = np.load(pred / 'raw' / (Path(f['name']).stem + '.npy'))
            assert np.allclose(z16[10:, 10:] * 1e-3, rel[10:, 10:] * f['scale'], atol=6e-4)
        assert rep['heldOut']['relMedian'] < 0.06, rep['heldOut']
        # distorted source: undistorted output camera
        a.write_text(json.dumps({'K': K, 'dist': [-0.05, 0.02, 0, 0], 'width': W, 'height': H, 'frames': anchors}))
        out2 = t / 'out2'; r = run('--prediction', str(pred), '--anchors', str(a), '--out', str(out2))
        assert r.returncode == 0, r.stdout + r.stderr
        assert json.loads((out2 / 'report.json').read_text())['camera']['distortion_model'] == 'none'
        r = run('--prediction', str(pred), '--anchors', str(a), '--out', str(out2))
        assert r.returncode == 2 and 'exists' in r.stdout
    print('pose_depth_ground_test: ok')


if __name__ == '__main__':
    main()
