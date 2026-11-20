"""Relative-motion hand-eye (AX = XB) over short intervals: robust to VIO drift."""
import sys, json; sys.path.insert(0, '/Users/ben/work/wag5a3-depth/scripts'); from common import *
from scipy.optimize import least_squares
run = sys.argv[1] if len(sys.argv) > 1 else 'cuvslam17_vio'
import os; model = os.environ.get('COLMAP_TXT', '/Users/ben/work/wag5a3-depth/colmap_color/txt')
t, p, q = load_odom(run)
col = json.load(open(D + 'color.json')); ct = {x['name']: int(x['logTimeNs']) for x in col}
B = []
L = [l for l in open(model + '/images.txt') if not l.startswith('#')]
for l in L[0::2]:
    a = l.split(); qw, qx, qy, qz, tx, ty, tz = map(float, a[1:8])
    Rcw = Rot.from_quat([qx, qy, qz, qw]).as_matrix(); tcw = np.array([tx, ty, tz]); B.append((ct[a[9]], Rcw.T, -Rcw.T @ tcw))
B.sort(key=lambda b: b[0]); tb = np.array([b[0] for b in B]); RB = np.array([b[1] for b in B]); cB = np.array([b[2] for b in B])
pairs = [(i, i + k) for k in (1, 2, 3) for i in range(len(B) - k)]
I = np.array([a for a, _ in pairs]); J = np.array([b for _, b in pairs])
RBij = np.einsum('nji,njk->nik', RB[I], RB[J]); tBij = np.einsum('nji,nj->ni', RB[I], cB[J] - cB[I])
def A_at(dt):
    R, P = odom_interp(t, p, q, tb + dt * 1e9); R = R @ M_OPT_IN_FLU
    return np.einsum('nji,njk->nik', R[I], R[J]), np.einsum('nji,nj->ni', R[I], P[J] - P[I])
def unpack(z): return np.exp(z[0]), Rot.from_rotvec(z[1:4]).as_matrix(), np.array([z[4],0,0]), z[7]
def resid(z):
    s, RX, tX, dt = unpack(z); RAij, tAij = A_at(dt)
    rr = Rot.from_matrix(np.einsum('nij,jk->nik', RAij, RX).transpose(0, 2, 1) @ (RX @ RBij)).as_rotvec()
    rt = (np.einsum('nij,j->ni', RAij, tX) + tAij) - (s * tBij @ RX.T + tX)
    return np.r_[rt.ravel(), (rr * 0.5).ravel()]   # 1 deg ~ 0.0087 m weight
best = None
for dt0 in np.arange(-0.1, 0.101, 0.02):
    z0 = np.r_[np.log(0.97), 0, 0, 0, 0, 0, 0, dt0]
    r = least_squares(resid, z0, loss='soft_l1', f_scale=0.01, diff_step=1e-4)
    if best is None or r.cost < best.cost: best = r
s, RX, tX, dt = unpack(best.x)
RAij, tAij = A_at(dt)
rr = np.degrees(np.linalg.norm(Rot.from_matrix(np.einsum('nij,jk->nik', RAij, RX).transpose(0, 2, 1) @ (RX @ RBij)).as_rotvec(), axis=1))
rt = np.linalg.norm((np.einsum('nij,j->ni', RAij, tX) + tAij) - (s * tBij @ RX.T + tX), axis=1)
# uncertainty of tX: bootstrap over pairs
J_ = best.jac; cov = np.linalg.pinv(J_.T @ J_) * (2 * best.cost / max(1, len(best.fun) - len(best.x)))
sd = np.sqrt(np.diag(cov))
# dt profile (rotation-only fixed others)
prof = {}
for d in np.arange(-0.12, 0.121, 0.02):
    z = best.x.copy(); z[7] = d; prof[round(float(d), 2)] = round(float(np.sum(np.minimum(resid(z) ** 2, 1e-3))), 4)
out = dict(method='relative-motion hand-eye AX=XB, pairs of COLMAP colour images 1-3 apart (0.27-0.8 s), soft-L1',
           run=run, pairs=len(pairs), scale_colmap_to_m=s, dt_s=dt, t_ir_col_m=tX.tolist(), t_sd_m=sd[4:7].tolist(),
           R_ir_col=RX.tolist(), R_ir_col_rotvec_deg=np.degrees(Rot.from_matrix(RX).as_rotvec()).tolist(), R_sd_deg=np.degrees(sd[1:4]).tolist(),
           rel_rot_resid_deg=dict(median=float(np.median(rr)), p90=float(np.percentile(rr, 90))),
           rel_trans_resid_m=dict(median=float(np.median(rt)), p90=float(np.percentile(rt, 90))), dt_profile=prof)
print(json.dumps({k: v for k, v in out.items() if k != 'R_ir_col'}, indent=1))
json.dump(out, open(f'/Users/ben/work/wag5a3-depth/handeye_relx{os.environ.get("HE_TAG","")}_{run}.json', 'w'), indent=1)
