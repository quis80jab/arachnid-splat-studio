"""Map coherence check: depth reprojection consistency between frames (short and revisit pairs)
and a fused top-down density image, for the vio colour poses vs COLMAP colour poses."""
import sys, json; sys.path.insert(0, '/Users/ben/work/wag5a3-depth/scripts'); from common import *
import cv2
W = '/Users/ben/work/wag5a3-depth/'
g = json.load(open(W + 'ground/report.json')); cam = g['camera']; fx, fy, cx, cy = cam['fx'], cam['fy'], cam['cx'], cam['cy']
tr = json.load(open(W + 'pose_tracks.json'))
D_ = {f['logTimeNs']: f for f in g['frames']}
def depth(f): return np.frombuffer(open(W + 'ground/' + f['z16Path'], 'rb').read(), '<u2').reshape(480, 640).astype(np.float32) * 1e-3
F = np.diag([1, -1, -1.])
def poses(name):  # arkit cam->world -> optical cam->world
    return {s['logTimeNs']: (Rot.from_quat(s['rotation']).as_matrix() @ F, np.array(s['translation'])) for s in tr[name]['samples']}
uu, vv = np.meshgrid(np.arange(0, 640, 4), np.arange(0, 480, 4))
def consistency(P, pairs):
    out = []
    for a, b in pairs:
        da, db = depth(D_[a]), depth(D_[b]); (Ra, Ca), (Rb, Cb) = P[a], P[b]
        z = da[vv, uu]; ok = z > 0
        X = np.stack([(uu[ok] - cx) / fx * z[ok], (vv[ok] - cy) / fy * z[ok], z[ok]], 1)
        Xw = X @ Ra.T + Ca; Xb = (Xw - Cb) @ Rb
        m = Xb[:, 2] > 0.2; Xb = Xb[m]; u = fx * Xb[:, 0] / Xb[:, 2] + cx; v = fy * Xb[:, 1] / Xb[:, 2] + cy
        ins = (u >= 0) & (u < 639) & (v >= 0) & (v < 479)
        if ins.sum() < 500: continue
        zb = cv2.remap(db, u[ins].astype(np.float32)[None], v[ins].astype(np.float32)[None], cv2.INTER_NEAREST)[0]
        k = zb > 0; r = np.log(Xb[ins, 2][k] / zb[k])
        out.append((np.median(np.abs(r)), np.mean(np.abs(r) < 0.05), np.median(r)))
    o = np.array(out); return dict(pairs=len(o), medAbsLogDepth=float(np.median(o[:, 0])), p90AbsLogDepth=float(np.percentile(o[:, 0], 90)), inlier5pct=float(np.median(o[:, 1])), medSigned=float(np.median(o[:, 2])))
Pv, Pc = poses('cuvslam17_vio'), poses('colmap')
common = sorted(set(Pc) & set(Pv) & set(D_), key=int)   # 242-ish colmap frames with depth
print('frames with depth + both poses', len(common))
short = [(common[i], common[i + 1]) for i in range(len(common) - 1)] + [(common[i], common[i + 3]) for i in range(len(common) - 3)]
# revisit pairs: >15 s apart, centres < 1.0 m, optical axes < 30 deg (judged on COLMAP poses)
rev = []
for i, a in enumerate(common):
    for b in common[i + 1:]:
        if (int(b) - int(a)) < 15e9: continue
        (Ra, Ca), (Rb, Cb) = Pc[a], Pc[b]
        if np.linalg.norm(Ca - Cb) < 1.0 and Ra[:, 2] @ Rb[:, 2] > np.cos(np.radians(30)): rev.append((a, b))
rev = rev[::max(1, len(rev) // 150)]
print('revisit pairs', len(rev))
res = {}
for name, P in [('vio', Pv), ('colmap', Pc)]:
    res[name] = dict(short=consistency(P, short), revisit=consistency(P, rev) if rev else None)
    print(name, json.dumps(res[name]))
json.dump(res, open(W + 'mapcheck.json', 'w'), indent=1)
# top-down density images (world Y up in arkit): project points of every 2nd depth frame
def topdown(P, keys, fn):
    pts = []
    for k in keys[::2]:
        d = depth(D_[k]); R, C = P[k]; z = d[::6, ::6]; ok = (z > 0) & (z < 6)
        u, v = np.meshgrid(np.arange(0, 640, 6), np.arange(0, 480, 6)); X = np.stack([(u[ok] - cx) / fx * z[ok], (v[ok] - cy) / fy * z[ok], z[ok]], 1)
        pts.append(X @ R.T + C)
    X = np.concatenate(pts); y = X[:, 1]; band = (y > np.percentile(y, 30)) & (y < np.percentile(y, 70))   # mid-height slice: walls
    X = X[band]; res_ = 0.03; lo = np.percentile(X[:, [0, 2]], 0.5, 0) - .5; hi = np.percentile(X[:, [0, 2]], 99.5, 0) + .5
    n = np.ceil((hi - lo) / res_).astype(int); H = np.zeros((n[1], n[0]))
    ij = ((X[:, [0, 2]] - lo) / res_).astype(int); ok = (ij >= 0).all(1) & (ij[:, 0] < n[0]) & (ij[:, 1] < n[1])
    np.add.at(H, (ij[ok, 1], ij[ok, 0]), 1)
    img = (255 * np.clip(np.log1p(H) / np.log1p(np.percentile(H[H > 0], 99)), 0, 1)).astype(np.uint8)
    img = cv2.applyColorMap(img, cv2.COLORMAP_INFERNO); img[H == 0] = 0
    for k in keys:
        c = ((P[k][1][[0, 2]] - lo) / res_).astype(int); cv2.circle(img, tuple(int(x) for x in c), 1, (255, 200, 0), -1)
    cv2.putText(img, fn, (10, 25), 0, 0.7, (255, 255, 255), 2); return img
a = topdown(Pv, common, 'vio colour poses'); b = topdown(Pc, common, 'COLMAP poses (metric)')
h = max(a.shape[0], b.shape[0]); pad = lambda im: cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 10, cv2.BORDER_CONSTANT)
cv2.imwrite(W + 'mapcheck_topdown.png', np.hstack([pad(a), pad(b)]))
