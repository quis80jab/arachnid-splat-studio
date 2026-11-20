"""Colour-camera pose tracks (ARKit camera->world, metres) at exact colour clocks + undistorted colour frames."""
import sys, json, os; sys.path.insert(0, '/Users/ben/work/wag5a3-depth/scripts'); from common import *
import cv2
W = '/Users/ben/work/wag5a3-depth/'
ARKIT_IN_FLU = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)
WA = ARKIT_IN_FLU.T          # FLU world -> Studio arkit (Y-up) world
col = json.load(open(D + 'color.json')); ct = np.array([int(c['logTimeNs']) for c in col])
def to_arkit(Ropt, C):       # optical cam->world (slam_odom FLU world) -> arkit
    Rb = Ropt @ M_OPT_IN_FLU.T                    # optical -> FLU-camera axes
    return C @ WA.T, WA @ Rb @ ARKIT_IN_FLU
tracks = {}; vio_centroid = None
for run in ['cuvslam17_vio', 'cuvslam17_stereo', 'cuvslam15_stereo']:
    he = json.load(open(W + f'handeye_relx_all_{run}.json')); RX = np.array(he['R_ir_col']); tX = np.array(he['t_ir_col_m']); dt = he['dt_s']
    t, p, q = load_odom(run); first = t[np.argmax(np.any(p != 0, 1))]
    keep = (ct + dt * 1e9 >= first) & (ct + dt * 1e9 <= t[-1])
    R, P = odom_interp(t, p, q, ct[keep] + dt * 1e9); Ri = R @ M_OPT_IN_FLU
    Ropt = Ri @ RX; C = P + np.einsum('nij,j->ni', Ri, tX)
    Ca, Ra = to_arkit(Ropt, C)
    if vio_centroid is None: vio_centroid = Ca.mean(0)
    Ca = Ca - vio_centroid if run == 'cuvslam17_vio' else Ca - Ca.mean(0)
    tracks[run] = dict(topic=f'/arachnid/pose_color/{run}', source=f'/slam/{run}/odometry', handeye=f'handeye_relx_all_{run}.json',
                       extrinsic=dict(t_ir_col_m=tX.tolist(), R_ir_col=RX.tolist(), dt_s=dt), worldOrigin='centroid of this track' if run != 'cuvslam17_vio' else 'centroid of the vio colour track',
                       samples=[dict(logTimeNs=str(ct[k]), translation=Ca[n].tolist(), rotation=Rot.from_matrix(Ra[n]).as_quat().tolist()) for n, k in enumerate(np.where(keep)[0])])
    if run == 'cuvslam17_vio': vio = dict(ct=ct[keep], Ropt=Ropt, C=C)
# COLMAP colour poses -> vio world (scale from the relative hand-eye, R/t by Kabsch of centres)
he = json.load(open(W + 'handeye_relx_all_cuvslam17_vio.json')); s = he['scale_colmap_to_m']
L = [l for l in open(W + 'colmap_all/txt/images.txt') if not l.startswith('#')]
B = []
for l in L[0::2]:
    a = l.split(); qw, qx, qy, qz, tx, ty, tz = map(float, a[1:8]); i = int(a[9][:5])
    Rcw = Rot.from_quat([qx, qy, qz, qw]).as_matrix(); B.append((i, Rcw.T, -Rcw.T @ np.array([tx, ty, tz])))
B.sort(key=lambda b: b[0]); idx = np.array([b[0] for b in B]); RB = np.array([b[1] for b in B]); cB = np.array([b[2] for b in B]) * s
vi = {int(t_): n for n, t_ in enumerate(vio['ct'])}; has = np.array([int(ct[i]) in vi for i in idx]); m = [vi[int(ct[i])] for i in idx[has]]
cA = vio['C'][m]; mx, my = cB[has].mean(0), cA.mean(0); U, _, Vt = np.linalg.svd((cA - my).T @ (cB[has] - mx)); E = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); RG = U @ E @ Vt
Cc = (cB - mx) @ RG.T + my; Rc = RG @ RB
res = np.linalg.norm(Cc[has] - cA, axis=1); rr = np.degrees([Rot.from_matrix(a.T @ b).magnitude() for a, b in zip(vio['Ropt'][m], Rc[has])])
print('COLMAP vs vio colour track (after fixed-scale Kabsch): centre diff median %.3f p90 %.3f max %.3f m; rot median %.2f p90 %.2f deg' % (np.median(res), np.percentile(res, 90), res.max(), np.median(rr), np.percentile(rr, 90)))
Ca, Ra = to_arkit(Rc, Cc); Ca = Ca - vio_centroid
tracks['colmap'] = dict(topic='/arachnid/pose_color/colmap', source='COLMAP SfM (OPENCV self-calibrated) on 976 colour frames (242 exhaustive + 734 registered, BA 0.52 px), scaled by hand-eye s=%.5f, Kabsch-aligned to the vio colour track' % s,
                        samples=[dict(logTimeNs=str(ct[i]), translation=Ca[n].tolist(), rotation=Rot.from_matrix(Ra[n]).as_quat().tolist()) for n, i in enumerate(idx)],
                        alignment=dict(scale=s, centreDiffM=dict(median=float(np.median(res)), p90=float(np.percentile(res, 90))), rotDiffDeg=dict(median=float(np.median(rr)), p90=float(np.percentile(rr, 90)))))
json.dump(tracks, open(W + 'pose_tracks.json', 'w'))
for k, v in tracks.items(): print(k, v['topic'], len(v['samples']))
# undistort every colour frame (pinhole K, same as depth)
cam = [l for l in open(W + 'colmap_color/txt/cameras.txt') if l.strip() and not l.startswith('#')][0].split()
fx, fy, cx, cy, k1, k2, p1, p2 = map(float, cam[4:12]); K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
m1, m2 = cv2.initUndistortRectifyMap(K, np.array([k1, k2, p1, p2]), None, K, (640, 480), cv2.CV_32FC1)
os.makedirs(W + 'color_undist', exist_ok=True)
for c in col:
    o = W + 'color_undist/' + c['name']
    if os.path.exists(o): continue
    g = W + 'ground/images/' + c['name']
    if os.path.exists(g): os.link(g, o); continue
    cv2.imwrite(o, cv2.remap(cv2.imread(D + 'color/' + c['name']), m1, m2, cv2.INTER_LINEAR), [cv2.IMWRITE_JPEG_QUALITY, 95])
print('undistorted', len(os.listdir(W + 'color_undist')))
