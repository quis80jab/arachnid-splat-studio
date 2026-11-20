#!/usr/bin/env python3
"""Ground relative Depth-Anything depth to METRIC depth from sparse metric anchors (no depth sensor).

For recordings that have colour + metric poses + sparse metric 3D points (VSLAM landmarks, or a
COLMAP model scaled to metres) but no depth topic. depth_ground.py needs a dense registered sensor
depth; this tool needs only a few hundred metric points per frame.

Inputs
  --prediction DIR   depth_anything_export.py output (report.json, raw/*.npy, windowIndex per frame)
  --anchors FILE     {"K":3x3, "dist":[k1,k2,p1,p2] (optional), "width", "height",
                      "frames": {"<image name>": {"anchors": [[u,v,z_m],...],
                                                  "validation": [[u,v,z_m],...] (optional),
                                                  "logTimeNs": "..."}}}
                     Anchor pixels are in the UNDISTORTED pinhole domain of K. z is camera-axial metres.
  --images DIR       (optional) source colour images; written undistorted to OUT/images/
  --out NEW_DIR

Model (why not a per-frame affine): Depth Anything 3 predicts each window of frames (default 4)
with ONE shared but arbitrary scale; scales of different windows are independent. A free affine per
frame fits anchor noise and wobbles frame to frame, which smears an accumulated map. So:
  1. one robust scale per DA3 window, fitted in log space (IRLS, Cauchy-like) on every anchor of the
     window's frames (scale-only by default: z = s * rel; --mode affine adds a shift);
  2. a per-frame correction, shrunk toward the window scale (n/(n+n0)) and clipped to ±bound
     (default 3 %), so a frame can only move a little away from its window;
  3. optional cross-window smoothing (--smooth-windows K, off by default) only if the relative
     depth is known to be temporally consistent; DA3 windows are not, so the default is off.
20 % of each frame's anchors are held out of every fit (fixed seed) and scored, and the optional
`validation` points (an independent metric source) are scored too.

Outputs  OUT/z16/<stem>.z16 (uint16 LE, mm, depth_scale_m 0.001, 0 = invalid), OUT/images/<name>
(undistorted JPEG q95, when --images), OUT/report.json (per-frame scales, errors, stability).
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

Z16_MAX = 65534
DEPTH_SCALE_M = 0.001


class Refusal(Exception):
    pass


def bilinear(img, uv):
    u, v = uv[:, 0], uv[:, 1]
    h, w = img.shape
    u0 = np.clip(np.floor(u).astype(int), 0, w - 2); v0 = np.clip(np.floor(v).astype(int), 0, h - 2)
    du, dv = np.clip(u - u0, 0, 1), np.clip(v - v0, 0, 1)
    return (img[v0, u0] * (1 - du) * (1 - dv) + img[v0, u0 + 1] * du * (1 - dv)
            + img[v0 + 1, u0] * (1 - du) * dv + img[v0 + 1, u0 + 1] * du * dv)


def robust_log_scale(x, y, iters=20, c=0.1):
    """Robust s minimising rho(log(y) - log(s x)); Cauchy weights, c in log units (~10 %)."""
    ok = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    r = np.log(y[ok]) - np.log(x[ok])
    if r.size < 8:
        raise Refusal('fewer than 8 valid anchors')
    m = np.median(r)
    for _ in range(iters):
        w = 1.0 / (1.0 + ((r - m) / c) ** 2)
        m_new = float(np.sum(w * r) / np.sum(w))
        if abs(m_new - m) < 1e-7:
            m = m_new; break
        m = m_new
    w = 1.0 / (1.0 + ((r - m) / c) ** 2)
    return math.exp(m), int(r.size), float(np.sum(w)), float(1.4826 * np.median(np.abs(r - m)))


def robust_affine(x, y, iters=25):
    """Huber IRLS z = a x + b (the depth_ground.py fit), for --mode affine."""
    w = np.ones_like(x); a, b = 1.0, 0.0
    for _ in range(iters):
        sw = w.sum(); mx, my = (w * x).sum() / sw, (w * y).sum() / sw
        vx = (w * (x - mx) ** 2).sum()
        if vx < 1e-12:
            raise Refusal('affine design is singular')
        a = (w * (x - mx) * (y - my)).sum() / vx; b = my - a * mx
        res = a * x + b - y; sig = max(1.4826 * np.median(np.abs(res - np.median(res))), 0.005)
        w = np.minimum(1.0, 1.345 * sig / np.maximum(np.abs(res), 1e-12))
    if a <= 0:
        raise Refusal('nonpositive affine scale')
    return float(a), float(b)


def errors(pred, z):
    e = np.abs(pred - z); r = e / z
    return e, r


def summarise(e, r):
    if not len(e):
        return None
    return {'n': int(len(e)), 'absMedianM': float(np.median(e)), 'absP90M': float(np.percentile(e, 90)),
            'relMedian': float(np.median(r)), 'relP90': float(np.percentile(r, 90))}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--prediction', required=True); p.add_argument('--anchors', required=True)
    p.add_argument('--images'); p.add_argument('--out', required=True)
    p.add_argument('--mode', choices=('scale', 'affine'), default='scale')
    p.add_argument('--frame-bound', type=float, default=0.03, help='max |per-frame log-scale correction| (0.03 = 3 %%)')
    p.add_argument('--shrink-n0', type=float, default=400.0, help='per-frame correction weight n/(n+n0)')
    p.add_argument('--smooth-windows', type=int, default=0)
    p.add_argument('--holdout', type=float, default=0.2); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--min-depth', type=float, default=0.1); p.add_argument('--max-depth', type=float, default=40.0)
    a = p.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise Refusal('output already exists')
    pred_dir = Path(a.prediction); rep = json.loads((pred_dir / 'report.json').read_text())
    anc = json.loads(Path(a.anchors).read_text())
    K = np.array(anc['K'], float); dist = np.array(anc.get('dist') or [0, 0, 0, 0], float)
    W, H = int(anc['width']), int(anc['height'])
    undistort = bool(np.any(np.abs(dist) > 0))
    if undistort and cv2 is None:
        raise Refusal('OpenCV is needed to undistort')
    if undistort:
        m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, K, (W, H), cv2.CV_32FC1)
    frames = [f for f in rep['frames'] if f['name'] in anc['frames']]
    if not frames:
        raise Refusal('no prediction frame has anchors')
    rng = np.random.default_rng(a.seed)
    # ---- load relative depth (undistorted) + anchor samples
    rel, samp = {}, {}
    for f in frames:
        d = np.load(pred_dir / f['rawDepthPath']).astype(np.float32)
        if d.shape != (H, W):
            raise Refusal(f"{f['name']}: prediction {d.shape} differs from {W}x{H}")
        if undistort:
            d = cv2.remap(d, m1, m2, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        rel[f['name']] = d
        A = np.asarray(anc['frames'][f['name']].get('anchors') or [], float).reshape(-1, 3)
        A = A[(A[:, 0] >= 0) & (A[:, 0] <= W - 1) & (A[:, 1] >= 0) & (A[:, 1] <= H - 1) & (A[:, 2] > 0)]
        x = bilinear(d, A[:, :2]); keep = x > 0
        A, x = A[keep], x[keep]
        ho = rng.random(len(A)) < a.holdout
        V = np.asarray(anc['frames'][f['name']].get('validation') or [], float).reshape(-1, 3)
        V = V[(V[:, 0] >= 0) & (V[:, 0] <= W - 1) & (V[:, 1] >= 0) & (V[:, 1] <= H - 1) & (V[:, 2] > 0)]
        xv = bilinear(d, V[:, :2]) if len(V) else np.zeros(0); kv = xv > 0
        samp[f['name']] = dict(x=x, z=A[:, 2], ho=ho, xv=xv[kv], zv=V[kv, 2] if len(V) else np.zeros(0), win=f.get('windowIndex', 0))
    # ---- window fits (train anchors only)
    wins = {}
    for n, s in samp.items():
        wins.setdefault(s['win'], []).append(n)
    win_fit = {}
    for w, names in wins.items():
        x = np.concatenate([samp[n]['x'][~samp[n]['ho']] for n in names]); z = np.concatenate([samp[n]['z'][~samp[n]['ho']] for n in names])
        try:
            if a.mode == 'scale':
                sc, n_, nw, mad = robust_log_scale(x, z); win_fit[w] = dict(a=sc, b=0.0, n=n_, inlierWeight=nw, logMad=mad)
            else:
                aa, bb = robust_affine(x, z); win_fit[w] = dict(a=aa, b=bb, n=int(len(x)))
        except Refusal as e:
            win_fit[w] = dict(error=str(e))
    if a.smooth_windows > 0:
        ks = sorted(k for k in win_fit if 'a' in win_fit[k]); la = np.log([win_fit[k]['a'] for k in ks])
        for i, k in enumerate(ks):
            lo, hi = max(0, i - a.smooth_windows), min(len(ks), i + a.smooth_windows + 1)
            win_fit[k]['aRaw'] = win_fit[k]['a']; win_fit[k]['a'] = float(np.exp(np.median(la[lo:hi])))
    # ---- per-frame bounded correction + outputs
    (out / 'z16').mkdir(parents=True)
    if a.images:
        (out / 'images').mkdir()
    recs, ho_e, ho_r, v_e, v_r, ho_e_free, ho_r_free = [], [], [], [], [], [], []
    for f in frames:
        n, s = f['name'], samp[f['name']]; wf = win_fit.get(s['win'], {})
        if 'a' not in wf:
            recs.append(dict(name=n, refused=wf.get('error', 'no window fit'))); continue
        tr = ~s['ho']; corr = 0.0; free = None
        if a.mode == 'scale' and tr.sum() >= 8:
            fs, nn, _, _ = robust_log_scale(s['x'][tr], s['z'][tr]); free = fs
            raw = math.log(fs / wf['a']); corr = float(np.clip(raw * nn / (nn + a.shrink_n0), -a.frame_bound, a.frame_bound))
        scale = wf['a'] * math.exp(corr); shift = wf['b']
        metric = rel[n] * scale + shift
        valid = (rel[n] > 0) & np.isfinite(metric) & (metric >= a.min_depth) & (metric <= a.max_depth)
        z16 = np.where(valid, np.clip(np.round(metric / DEPTH_SCALE_M), 1, Z16_MAX), 0).astype('<u2')
        stem = Path(n).stem; (out / 'z16' / f'{stem}.z16').write_bytes(z16.tobytes())
        if a.images:
            img = cv2.imread(str(Path(a.images) / n), cv2.IMREAD_COLOR)
            if undistort:
                img = cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            cv2.imwrite(str(out / 'images' / n), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        e, r = errors(s['x'][s['ho']] * scale + shift, s['z'][s['ho']]); ho_e.append(e); ho_r.append(r)
        if free is not None:
            e2, r2 = errors(s['x'][s['ho']] * free, s['z'][s['ho']]); ho_e_free.append(e2); ho_r_free.append(r2)
        if len(s['zv']):
            e, r = errors(s['xv'] * scale + shift, s['zv']); v_e.append(e); v_r.append(r)
        recs.append(dict(name=n, logTimeNs=anc['frames'][n].get('logTimeNs'), z16Path=f'z16/{stem}.z16', width=W, height=H,
                         window=int(s['win']), scale=scale, shift=shift, windowScale=wf['a'], frameCorrection=corr,
                         freeFrameScale=free, anchors=int(len(s['z'])), heldOut=int(s['ho'].sum()), validFraction=float(valid.mean()),
                         medianDepthM=float(np.median(metric[valid])) if valid.any() else None))
    ok = [r for r in recs if 'scale' in r]
    if not ok:
        raise Refusal('no frame could be grounded')
    sc = np.array([r['scale'] for r in ok]); fr = np.array([r['freeFrameScale'] for r in ok if r['freeFrameScale']])
    wsc = np.array([r['windowScale'] for r in ok if r['freeFrameScale']])
    cat = lambda L: np.concatenate(L) if L else np.zeros(0)
    report = dict(schema='arachnid.pose-depth-ground/v1', mode=a.mode, frameBound=a.frame_bound, shrinkN0=a.shrink_n0,
                  smoothWindows=a.smooth_windows, depthScaleM=DEPTH_SCALE_M, width=W, height=H,
                  camera=dict(width=W, height=H, fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2], distortion_model='none',
                              note='images and depth are undistorted to this pinhole' if undistort else 'source was already pinhole'),
                  sourceDistortion=dist.tolist(), anchorSource=anc.get('anchorSource'), validationSource=anc.get('validationSource'),
                  prediction=dict(model=rep.get('model'), windowSize=rep.get('settings', {}).get('windowSize')),
                  counts=dict(frames=len(frames), grounded=len(ok), windows=len(win_fit)),
                  scaleStats=dict(median=float(np.median(sc)), p10=float(np.percentile(sc, 10)), p90=float(np.percentile(sc, 90))),
                  frameCorrectionPct=dict(median=float(np.median(np.abs([r['frameCorrection'] for r in ok])) * 100),
                                          max=float(np.max(np.abs([r['frameCorrection'] for r in ok])) * 100)),
                  freeFrameVsWindowScalePct=dict(median=float(np.median(np.abs(np.log(fr / wsc))) * 100), p90=float(np.percentile(np.abs(np.log(fr / wsc)), 90) * 100)) if len(fr) else None,
                  heldOut=summarise(cat(ho_e), cat(ho_r)), heldOutFreePerFrame=summarise(cat(ho_e_free), cat(ho_r_free)),
                  validation=summarise(cat(v_e), cat(v_r)), frames=recs)
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != 'frames'}, indent=1))


if __name__ == '__main__':
    try:
        main()
    except Refusal as e:
        print(json.dumps({'refused': str(e)})); sys.exit(2)
