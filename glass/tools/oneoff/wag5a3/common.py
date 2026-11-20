import json, numpy as np
from scipy.spatial.transform import Rotation as Rot
D = '/Users/ben/work/wag5a3-depth/dump/'
# optical axes expressed in FLU body: columns = x_opt, y_opt, z_opt
M_OPT_IN_FLU = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
def load_odom(run):
    o = json.load(open(D + 'odom.json'))[run]
    t = np.array([int(x['logTimeNs']) for x in o]); p = np.array([x['p'] for x in o]); q = np.array([x['q'] for x in o])
    return t, p, q
def odom_interp(t, p, q, tq):
    """body FLU pose in slam_odom at times tq (ns ints) -> R (n,3,3), p (n,3); slerp."""
    from scipy.spatial.transform import Slerp
    tf = (t - t[0]) / 1e9; tqf = (np.asarray(tq) - t[0]) / 1e9
    tqf = np.clip(tqf, tf[0], tf[-1])
    sl = Slerp(tf, Rot.from_quat(q)); R = sl(tqf).as_matrix()
    P = np.stack([np.interp(tqf, tf, p[:, k]) for k in range(3)], 1)
    return R, P
