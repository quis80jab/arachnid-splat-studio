import sys, struct, numpy as np
from scipy.spatial.transform import Rotation as Rot
d = sys.argv[1] + '/dataset/sparse/0/'
def images(f):
    b = open(f, 'rb').read(); n = struct.unpack_from('<Q', b, 0)[0]; o = 8; out = []
    for _ in range(n):
        iid, = struct.unpack_from('<I', b, o); o += 4; q = struct.unpack_from('<4d', b, o); o += 32; t = struct.unpack_from('<3d', b, o); o += 24; cid, = struct.unpack_from('<I', b, o); o += 4
        e = b.index(b'\0', o); name = b[o:e].decode(); o = e + 1; np2, = struct.unpack_from('<Q', b, o); o += 8 + np2 * 24
        out.append((name, np.array(q), np.array(t)))
    return out
def points(f):
    b = open(f, 'rb').read(); n = struct.unpack_from('<Q', b, 0)[0]; o = 8; X = np.zeros((n, 3))
    for i in range(n):
        o += 8; X[i] = struct.unpack_from('<3d', b, o); o += 24 + 3 + 8; tl, = struct.unpack_from('<Q', b, o); o += 8 + tl * 8
    return X
I = images(d + 'images.bin'); X = points(d + 'points3D.bin')
centre = np.median(X, 0); dots = []; fr = []
for name, q, t in I:
    R = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(); C = -R.T @ t; fwd = R.T @ np.array([0, 0, 1.])
    v = centre - C; dots.append(fwd @ v / np.linalg.norm(v))
    # fraction of seeds in front within 6 m
    Xc = (X[::50] - C) @ R.T; fr.append(np.mean(Xc[:, 2] > 0))
dots = np.array(dots); print(sys.argv[1].split('/')[-1], 'images', len(I), 'seeds', len(X), 'forward·(centre-C): min %.2f p10 %.2f median %.2f; negative %d' % (dots.min(), np.percentile(dots, 10), np.median(dots), (dots < 0).sum()), 'seed extent', np.percentile(X, [2, 98], 0).round(1).tolist())
