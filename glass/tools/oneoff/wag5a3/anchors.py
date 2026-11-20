"""Per colour frame: cuVSLAM visible landmarks (metric, slam_odom) -> colour camera pixel + metric Z,
and COLMAP sparse points (scaled to metres) -> colour pixel + Z (independent validation set)."""
import sys, json; sys.path.insert(0, '/Users/ben/work/wag5a3-depth/scripts'); from common import *
import cv2
W = '/Users/ben/work/wag5a3-depth/'
run = 'cuvslam17_vio'
he = json.load(open(W + f'handeye_relx_all_{run}.json'))
RX = np.array(he['R_ir_col']); tX = np.array(he['t_ir_col_m']); dt = he['dt_s']; s_col = he['scale_colmap_to_m']
cam = open(W + 'colmap_color/txt/cameras.txt').read().split('\n'); cam = [l for l in cam if l and not l.startswith('#')][0].split()
fx, fy, cx, cy, k1, k2, p1, p2 = map(float, cam[4:12]); K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]); dist = np.array([k1, k2, p1, p2])
t, p, q = load_odom(run)
vis = json.load(open(D + 'visible.json'))[run]; vt = np.array([int(v['logTimeNs']) for v in vis])
col = json.load(open(D + 'color.json'))
frames = range(56, 1032)
ctimes = np.array([int(col[i]['logTimeNs']) for i in frames])
R, P = odom_interp(t, p, q, ctimes + dt * 1e9)
Rwc = R @ M_OPT_IN_FLU @ RX; Cwc = P + np.einsum('nij,j->ni', R @ M_OPT_IN_FLU, tX)
def project(Xw, Rwc_, C_):
    Xc = (Xw - C_) @ Rwc_; Xc = Xc[Xc[:, 2] > 0.15]
    uv = np.c_[fx * Xc[:, 0] / Xc[:, 2] + cx, fy * Xc[:, 1] / Xc[:, 2] + cy]   # pinhole: anchors live in the UNDISTORTED domain
    ok = (uv[:, 0] >= 1) & (uv[:, 0] < 638) & (uv[:, 1] >= 1) & (uv[:, 1] < 478)
    return np.c_[uv[ok], Xc[ok, 2]]
# COLMAP points per image (observations) scaled to metres in the colmap colour camera frame
pts = {}
for l in open(W + 'colmap_all/txt/points3D.txt'):
    if l.startswith('#'): continue
    a = l.split(); pts[int(a[0])] = np.array(list(map(float, a[1:4])))
colmap_obs = {}
L = [l for l in open(W + 'colmap_all/txt/images.txt') if not l.startswith('#')]
for hdr, obs in zip(L[0::2], L[1::2]):
    a = hdr.split(); qw, qx, qy, qz, tx, ty, tz = map(float, a[1:8]); name = a[9]
    Rcw = Rot.from_quat([qx, qy, qz, qw]).as_matrix(); tcw = np.array([tx, ty, tz])
    o = obs.split(); rows = []
    for j in range(0, len(o), 3):
        pid = int(o[j + 2])
        if pid < 0: continue
        z = (Rcw @ pts[pid] + tcw)[2]
        if z > 0: rows.append((float(o[j]), float(o[j + 1]), z * s_col))
    rows = np.array(rows)
    if len(rows): rows[:, :2] = cv2.undistortPoints(rows[:, None, :2], K, dist, P=K).reshape(-1, 2)
    colmap_obs[int(name[:5])] = rows
out = {}
for n, i in enumerate(frames):
    near = np.where(np.abs(vt - ctimes[n]) <= 50e6)[0]
    X = np.concatenate([np.array(vis[k]['pts']).reshape(-1, 3) for k in near]) if len(near) else np.zeros((0, 3))
    X = np.unique(X.round(4), axis=0)
    an = project(X, Rwc[n], Cwc[n]) if len(X) else np.zeros((0, 3))
    out[i] = dict(slam=an.tolist(), colmap=colmap_obs.get(i, np.zeros((0, 3))).tolist(), logTimeNs=str(ctimes[n]),
                  Rwc=Rwc[n].tolist(), C=Cwc[n].tolist())
json.dump(dict(K=K.tolist(), dist=dist.tolist(), width=640, height=480, domain='undistorted pinhole', frames=out), open(W + 'anchors.json', 'w'))
# grounding-tool format: per DA3 frame name
g = {'width': 640, 'height': 480, 'domain': 'undistorted pinhole (K below, distortion removed)', 'K': K.tolist(), 'dist': dist.tolist(),
     'anchorSource': 'cuVSLAM /slam/cuvslam17_vio/visible landmarks (metric, slam_odom) within +-50 ms, through the vio colour pose (hand-eye extrinsic)',
     'validationSource': 'COLMAP SfM points observed in the frame, scaled to metres by the hand-eye scale (independent of cuVSLAM)',
     'frames': {f'{i:05d}.jpg': {'anchors': v['slam'], 'validation': v['colmap'], 'logTimeNs': v['logTimeNs']} for i, v in out.items()}}
json.dump(g, open(W + 'ground_anchors.json', 'w'))
c = [len(v['slam']) for v in out.values()]; print('slam anchors / frame: median', np.median(c), 'p10', np.percentile(c, 10), 'min', min(c), ' colmap-frames', sum(1 for v in out.values() if v['colmap']))
