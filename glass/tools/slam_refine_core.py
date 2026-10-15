"""Shared math for the SLAM drift metric, frame-to-map ICP refinement and pose-graph loop closure.

Conventions (match the Studio SLAM viewer's COLMAP feed, /arachnid/pose_refined):
  * poses are camera->world 4x4 matrices, OpenCV optical camera axes (x right, y down, z forward),
    translations in METRES (the caller has already applied the metric scale);
  * depth frames are metric Z16 (uint16 * depth_scale_m) at the grounded-depth resolution, with
    one pinhole calibration (fx, fy, cx, cy) for the stream.

Inputs come from a frames manifest written by glass/slam-refine.mjs:
  {"intrinsics": {fx, fy, cx, cy, width, height},
   "frames": [{"index", "timeNs", "depthFile", "width", "height", "depthScaleM",
               "pose": {"t": [x, y, z], "q": [x, y, z, w]} | null, "poseSource": str | null}]}

Everything here is deterministic CPU Open3D + numpy.
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np

try:
    import open3d as o3d
except ImportError as exc:  # pragma: no cover - environment problem, reported to the job
    raise SystemExit(f"open3d is required (pip install -r tools/slam_refine_requirements.txt): {exc}")

REG = o3d.pipelines.registration

# ----------------------------------------------------------------------------- SE(3) helpers

def quat_to_rot(q):
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rot_to_quat(R):
    """Rotation matrix -> [x, y, z, w] (w >= 0)."""
    R = np.asarray(R, dtype=float)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    q /= np.linalg.norm(q)
    return (q if q[3] >= 0 else -q).tolist()


def pose_to_T(pose):
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(pose["q"])
    T[:3, 3] = pose["t"]
    return T


def T_to_pose(T):
    return {"t": [float(v) for v in T[:3, 3]], "q": rot_to_quat(T[:3, :3])}


def inv(T):
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def rot_angle_deg(R):
    c = (np.trace(R[:3, :3]) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def delta_magnitude(T):
    """(translation metres, rotation degrees) of a relative transform."""
    return float(np.linalg.norm(T[:3, 3])), float(rot_angle_deg(T))


def exp_so3(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(w) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def make_T(rotvec=(0, 0, 0), t=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3] = exp_so3(rotvec)
    T[:3, 3] = t
    return T

# ----------------------------------------------------------------------------- frames + clouds

@dataclass
class Frame:
    index: int
    time_ns: int
    depth: np.ndarray  # float32 metres, HxW
    pose: np.ndarray | None  # 4x4 camera->world (metric) prior, or None
    pose_source: str | None = None
    extra: dict = field(default_factory=dict)
    imu_R: np.ndarray | None = None  # IMU orientation (body->world) at this frame, rotation prior only


@dataclass
class Params:
    pixel_stride: int = 4        # back-projection subsampling
    min_depth: float = 0.15
    max_depth: float = 6.0
    voxel: float = 0.03           # base voxel (finest ICP level)
    levels: tuple = (4.0, 2.0, 1.0)   # coarse-to-fine multipliers of `voxel`
    max_corr_mult: float = 2.5    # max correspondence distance = voxel level * mult
    robust_k: float = 0.05        # Tukey kernel width (m)
    min_fitness: float = 0.35     # rejection gate
    max_rmse: float = 0.06
    max_step_t: float = 0.30      # a refinement may not move a pose further than this (m) ...
    max_step_r: float = 10.0      # ... or rotate it more than this (deg) away from its prior
    min_conditioning: float = 0.003  # degenerate geometry gate (single plane / wall + floor)
    max_imu_disagree_deg: float = 10.0  # reject an ICP/loop rotation whose angle disagrees with the IMU's
    map_frames: int = 8           # K previous frames in the local map
    map_voxel: float = 0.03
    # Pose graph (optimize). Odometry: an ICP edge between consecutive frames is trusted only when it
    # agrees with the input track's relative pose within these bounds; otherwise (and for every pair
    # ICP rejects) the input track's relative motion is the edge, as strong as a typical ICP edge.
    odo_max_t: float = 0.15
    odo_max_r: float = 5.0
    prior_info_scale: float = 1.0  # prior (device / input track) odometry information = scale × median ICP information
    # Odometry source. "auto": estimate the per-pair noise of the input track (from the verified loops)
    # and of frame-to-frame ICP (from the consecutive corrections); if ICP is the noisier one, chain every
    # pair by the input track's motion (a VIO track), else use ICP where it verifies (COLMAP / RGB-D
    # odometry inputs). "icp" / "prior" force one.
    odometry_weighting: str = "auto"
    companion_info_scale: float = 0.0  # pairs ICP verified ALSO keep the input track's motion, at this × prior information (0 = off)
    # Loop closures: the ICP transform may differ from the input track's relative pose by at most the
    # drift the track can have accumulated between the two frames (grows with the path walked).
    loop_budget_t0: float = 0.30
    loop_budget_t_per_m: float = 0.03
    loop_budget_t_max: float = 1.5
    loop_budget_r0: float = 6.0
    loop_budget_r_per_m: float = 1.0
    loop_budget_r_max: float = 15.0
    loop_fb_t: float = 0.10           # forward/backward ICP agreement (i->j vs j->i)
    loop_fb_r: float = 3.0
    loop_cluster_t: float = 0.15      # neighbouring loops must imply the same drift correction
    loop_cluster_r: float = 4.0
    loop_residual_t: float = 0.10     # after optimising, loops the graph cannot satisfy are dropped
    loop_residual_r: float = 3.0
    preference_loop_closure: float = 1.0
    edge_prune: float = 0.25

    @staticmethod
    def from_dict(d):
        p = Params()
        for k, v in (d or {}).items():
            if hasattr(p, k) and v is not None:
                setattr(p, k, tuple(v) if k == "levels" else type(getattr(p, k))(v))
        return p


def load_manifest(path):
    with open(path, "r", encoding="utf8") as f:
        m = json.load(f)
    base = os.path.dirname(os.path.abspath(path))
    K = m["intrinsics"]
    frames = []
    for fr in m["frames"]:
        file = fr["depthFile"] if os.path.isabs(fr["depthFile"]) else os.path.join(base, fr["depthFile"])
        raw = np.fromfile(file, dtype="<u2")
        w, h = int(fr["width"]), int(fr["height"])
        if raw.size != w * h:
            raise ValueError(f"depth frame {fr['index']}: {raw.size} samples, expected {w}x{h}")
        depth = raw.reshape(h, w).astype(np.float32) * float(fr.get("depthScaleM", 0.001))
        pose = pose_to_T(fr["pose"]) if fr.get("pose") else None
        imu = quat_to_rot(fr["imuQ"]) if fr.get("imuQ") else None
        f = Frame(int(fr["index"]), int(fr["timeNs"]), depth, pose, fr.get("poseSource"), imu_R=imu)
        if fr.get("sensorDepthFile"):  # raw sensor depth at the same clock, same calibration/resolution
            sf = fr["sensorDepthFile"] if os.path.isabs(fr["sensorDepthFile"]) else os.path.join(base, fr["sensorDepthFile"])
            sraw = np.fromfile(sf, dtype="<u2")
            if sraw.size == w * h:
                f.extra["sensor"] = sraw.reshape(h, w).astype(np.float32) * float(fr.get("sensorDepthScaleM", 0.001))
        if fr.get("fit"):
            f.extra["fit"] = fr["fit"]
        frames.append(f)
    frames.sort(key=lambda f: f.time_ns)
    return K, frames, m


def backproject(depth, K, params: Params):
    s = max(1, int(params.pixel_stride))
    d = depth[::s, ::s]
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    u = u * s
    v = v * s
    ok = np.isfinite(d) & (d > params.min_depth) & (d < params.max_depth)
    z = d[ok]
    x = (u[ok] - K["cx"]) * z / K["fx"]
    y = (v[ok] - K["cy"]) * z / K["fy"]
    return np.stack([x, y, z], axis=1).astype(np.float64)


def to_pcd(points, voxel, normals=True):
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    if voxel > 0:
        pcd = pcd.voxel_down_sample(voxel)
    if normals and len(pcd.points) >= 10:
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 3, max_nn=30))
        # Camera-frame clouds: orient normals toward the camera so point-to-plane is well posed.
        pcd.orient_normals_towards_camera_location(np.zeros(3))
    return pcd


class CloudCache:
    """Per-frame camera-frame clouds at each ICP level (built lazily)."""

    def __init__(self, frames, K, params: Params):
        self.frames, self.K, self.p = frames, K, params
        self._raw, self._lvl = {}, {}

    def raw(self, i):
        if i not in self._raw:
            self._raw[i] = backproject(self.frames[i].depth, self.K, self.p)
        return self._raw[i]

    def level(self, i, voxel):
        key = (i, round(voxel, 5))
        if key not in self._lvl:
            self._lvl[key] = to_pcd(self.raw(i), voxel)
        return self._lvl[key]

# ----------------------------------------------------------------------------- ICP

@dataclass
class IcpResult:
    T: np.ndarray
    fitness: float
    rmse: float
    information: np.ndarray | None = None
    conditioning: float | None = None  # weakest point-to-plane translation constraint per match (0 = degenerate)


def icp(source_by_level, target_by_level, init, params: Params, information=True):
    """Coarse-to-fine point-to-plane ICP with a Tukey robust kernel.
    source_by_level / target_by_level: callables voxel -> PointCloud (target must carry normals).
    Returns IcpResult with T mapping source coordinates into the target frame."""
    T = np.array(init, dtype=float)
    result = None
    for mult in params.levels:
        vox = params.voxel * mult
        src, tgt = source_by_level(vox), target_by_level(vox)
        if len(src.points) < 30 or len(tgt.points) < 30:
            return IcpResult(T, 0.0, float("inf"))
        loss = REG.TukeyLoss(k=max(params.robust_k, vox))
        est = REG.TransformationEstimationPointToPlane(loss)
        result = REG.registration_icp(src, tgt, vox * params.max_corr_mult, T, est,
                                      REG.ICPConvergenceCriteria(relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=40))
        T = result.transformation
    fine = params.voxel * params.levels[-1]
    info, cond = None, None
    if information:
        src, tgt = source_by_level(fine), target_by_level(fine)
        info = np.asarray(REG.get_information_matrix_from_point_clouds(src, tgt, fine * params.max_corr_mult, T))
        cond = plane_conditioning(np.asarray(src.points), tgt, T, fine * params.max_corr_mult)
    return IcpResult(np.array(T), float(result.fitness), float(result.inlier_rmse) if result.fitness > 0 else float("inf"), info, cond)


def plane_conditioning(src_pts, tgt_pcd, T, max_dist, sample=2000):
    """How well point-to-plane constrains translation: λmin of Σ n nᵀ / matches over the target normals
    matched by the placed source points (0 = degenerate). A wall + floor alone leaves sliding along
    their intersection free, and ICP then 'converges' anywhere along it with high fitness."""
    if len(src_pts) == 0 or not tgt_pcd.has_normals():
        return 0.0
    if len(src_pts) > sample:
        src_pts = src_pts[np.linspace(0, len(src_pts) - 1, sample).astype(int)]
    P = (T[:3, :3] @ src_pts.T).T + T[:3, 3]
    tree = o3d.geometry.KDTreeFlann(tgt_pcd)
    N = np.asarray(tgt_pcd.normals)
    A, n_match = np.zeros((3, 3)), 0
    for p in P:
        k, idx, d2 = tree.search_knn_vector_3d(p, 1)
        if k and d2[0] <= max_dist * max_dist:
            n = N[idx[0]]
            A += np.outer(n, n)
            n_match += 1
    if not n_match:
        return 0.0
    # λmin per matched point: the share of correspondences whose normal constrains the weakest
    # translation direction (a cube corner = 1/3; wall + floor ≈ 0).
    return float(max(np.linalg.eigvalsh(A)[0], 0.0) / n_match)

def point_to_plane_residual(src_pts, tgt_pcd, T, max_dist):
    """Median |point-to-plane| distance of `src_pts` (Nx3, source frame) placed with T against the
    target cloud (with normals), counting only points with a neighbour within max_dist. Also returns
    the overlap fraction. No optimisation: this measures the pose as given."""
    if len(tgt_pcd.points) < 10 or len(src_pts) == 0:
        return float("nan"), 0.0
    tree = o3d.geometry.KDTreeFlann(tgt_pcd)
    P = (T[:3, :3] @ src_pts.T).T + T[:3, 3]
    tp, tn = np.asarray(tgt_pcd.points), np.asarray(tgt_pcd.normals)
    res = []
    for p in P:
        k, idx, d2 = tree.search_knn_vector_3d(p, 1)
        if k and d2[0] <= max_dist * max_dist:
            j = idx[0]
            res.append(abs(float(np.dot(p - tp[j], tn[j]))))
    if not res:
        return float("nan"), 0.0
    return float(np.median(res)), len(res) / len(P)


def pair_check(cache, i, j, T_i, T_j, params: Params, sample=1500):
    """Consistency of frames i, j as placed by world poses T_i, T_j. ICP registers frame j into
    frame i starting from the prior relative pose; the correction (prior -> ICP) is what the pose
    track got wrong for this pair. Returns a dict (T = the ICP j->i transform)."""
    prior = inv(T_i) @ T_j  # j camera -> i camera
    res = icp(lambda v: cache.level(j, v), lambda v: cache.level(i, v), prior, params, information=False)
    fine = params.voxel * params.levels[-1]
    src = np.asarray(cache.level(j, fine).points)
    if len(src) > sample:
        src = src[np.linspace(0, len(src) - 1, sample).astype(int)]
    before, overlap = point_to_plane_residual(src, cache.level(i, fine), prior, fine * params.max_corr_mult)
    after, _ = point_to_plane_residual(src, cache.level(i, fine), res.T, fine * params.max_corr_mult)
    corr = inv(prior) @ res.T
    dt, dr = delta_magnitude(corr)
    ok = res.fitness >= params.min_fitness and res.rmse <= params.max_rmse
    return {"i": i, "j": j, "fitness": res.fitness, "rmse": res.rmse, "overlap": overlap,
            "residualBeforeM": before, "residualAfterM": after, "correctionM": dt, "correctionDeg": dr,
            "verified": bool(ok), "T": res.T}

def imu_disagreement_deg(frames, i, j, R_rel):
    """|angle(R_rel) - angle(IMU relative rotation i->j)| in degrees, or None without IMU at both.
    Rotation angle is invariant to conjugation, so the unknown IMU<->camera hand-eye rotation (a fixed
    ~5° on the Orin rig) drops out: this checks the magnitude of the rotation, not its axis."""
    a, b = frames[i].imu_R, frames[j].imu_R
    if a is None or b is None:
        return None
    return abs(rot_angle_deg(R_rel) - rot_angle_deg(a.T @ b))


# ----------------------------------------------------------------------------- candidates

def centers(poses):
    return np.array([T[:3, 3] if T is not None else [np.nan] * 3 for T in poses])


def path_length(poses):
    c = [T[:3, 3] for T in poses if T is not None]
    return float(sum(np.linalg.norm(b - a) for a, b in zip(c, c[1:])))


def drift_budget(path_m, params: Params):
    """(metres, degrees) the input track may plausibly have drifted over `path_m` of walking."""
    return (min(params.loop_budget_t_max, params.loop_budget_t0 + params.loop_budget_t_per_m * path_m),
            min(params.loop_budget_r_max, params.loop_budget_r0 + params.loop_budget_r_per_m * path_m))


def relative_deviation(A, B):
    """Per consecutive posed pair: how much track B's relative motion differs from track A's
    (metres, degrees). Independent of depth and ICP: it measures bending of B against A."""
    ids = [i for i in range(len(A)) if A[i] is not None and B[i] is not None]
    out = []
    for i, j in zip(ids, ids[1:]):
        dt, dr = delta_magnitude(inv(inv(A[i]) @ A[j]) @ (inv(B[i]) @ B[j]))
        out.append({"i": i, "j": j, "m": dt, "deg": dr})
    return out


def revisit_candidates(frames, poses, *, min_gap_frames=None, min_gap_s=2.0, radius=1.0, max_angle=50.0, max_pairs=60):
    """Pairs far apart in time whose cameras are close in space and look the same way."""
    n = len(frames)
    if min_gap_frames is None:
        min_gap_frames = max(3, n // 8)
    out = []
    for i in range(n):
        if poses[i] is None:
            continue
        for j in range(i + min_gap_frames, n):
            if poses[j] is None:
                continue
            if (frames[j].time_ns - frames[i].time_ns) / 1e9 < min_gap_s:
                continue
            d = float(np.linalg.norm(poses[i][:3, 3] - poses[j][:3, 3]))
            if d > radius:
                continue
            ang = rot_angle_deg(poses[i][:3, :3].T @ poses[j][:3, :3])
            if ang > max_angle:
                continue
            out.append((d + 0.01 * ang, i, j))
    out.sort()
    # Spread the chosen pairs: avoid many near-duplicate pairs from the same pass.
    chosen, used = [], set()
    for _, i, j in out:
        key = (i // 2, j // 2)
        if key in used:
            continue
        used.add(key)
        chosen.append((i, j))
        if len(chosen) >= max_pairs:
            break
    return chosen


def is_holdout(i, j):
    """Pairs the loop-closure optimiser never sees; the drift metric reports them separately so the
    AFTER revisit numbers are not only measured on constraints the optimiser was fitted to."""
    return (i + j) % 3 == 0

# ----------------------------------------------------------------------------- reporting

def stats(values):
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if not v.size:
        return {"n": 0}
    return {"n": int(v.size), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(v.max()), "mean": float(v.mean())}


def progress(stage, completed=None, total=None):
    """One JSON line on stdout per progress event (runDepthCommand-style consumers parse it)."""
    msg = {"progress": True, "stage": stage}
    if completed is not None:
        msg["completed"] = int(completed)
    if total is not None:
        msg["total"] = int(total)
    print(json.dumps(msg), flush=True)


def finite_json(obj):
    """JSON-safe copy: numpy arrays/scalars → lists/floats, and inf/NaN → None. A failed ICP pair
    reports rmse=inf; JSON has no Infinity, and the Node side must be able to parse the report."""
    if hasattr(obj, "tolist"):
        obj = obj.tolist()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite_json(v) for v in obj]
    return obj


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(finite_json(obj), f, indent=1, allow_nan=False, default=str)
    os.replace(tmp, path)


def estimate_scale(frames, cache_unscaled_poses, K, params: Params, pairs=6, voxel=0.05):
    """Port of glass/pose-scale.js: metric scale for an unscaled pose track from how frame pairs'
    back-projected metric clouds overlap. Used only when the caller supplies no scale."""
    posed = [i for i, T in enumerate(cache_unscaled_poses) if T is not None]
    if len(posed) < 2:
        return None, "fewer than two posed frames"
    gap = max(1, round(len(posed) / 8))
    step = max(gap, len(posed) // 6)
    sel = []
    k = 0
    while k + gap < len(posed) and len(sel) < pairs:
        sel.append((posed[k], posed[k + gap]))
        k += step
    sub = Params(**{**params.__dict__, "pixel_stride": max(params.pixel_stride, 8)})
    clouds = {i: backproject(frames[i].depth, K, sub) for pr in sel for i in pr}

    def score(s):
        tot = 0.0
        for a, b in sel:
            Ta, Tb = cache_unscaled_poses[a], cache_unscaled_poses[b]
            pa = (Ta[:3, :3] @ clouds[a].T).T + s * Ta[:3, 3]
            pb = (Tb[:3, :3] @ clouds[b].T).T + s * Tb[:3, 3]
            occ = set(map(tuple, np.floor(pa / voxel).astype(np.int64)))
            kb = np.floor(pb / voxel).astype(np.int64)
            tot += sum(1 for r in map(tuple, kb) if r in occ) / max(1, len(kb))
        return tot / len(sel)

    grid = np.exp(np.linspace(math.log(1e-3), math.log(1e3), 49))
    vals = [score(s) for s in grid]
    best = int(np.argmax(vals))
    lo, hi = math.log(grid[max(0, best - 1)]), math.log(grid[min(len(grid) - 1, best + 1)])
    bs, bv = grid[best], vals[best]
    for _ in range(24):
        m1, m2 = lo + (hi - lo) * .382, lo + (hi - lo) * .618
        v1, v2 = score(math.exp(m1)), score(math.exp(m2))
        if v1 >= v2:
            hi = m2
            if v1 > bv:
                bs, bv = math.exp(m1), v1
        else:
            lo = m1
            if v2 > bv:
                bs, bv = math.exp(m2), v2
    if bv <= score(0.0) * 1.05 + 0.01:
        return None, "translation does not change the depth overlap"
    return float(bs), None


def fail(message, code=2):
    print(json.dumps({"error": message}), flush=True)
    sys.exit(code)
