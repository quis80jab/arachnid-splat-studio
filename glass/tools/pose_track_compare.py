#!/usr/bin/env python3
"""Compare two camera pose tracks against the same recorded metric depth.

Used to judge the RGB-D odometry track (/arachnid/pose_rgbd) against the COLMAP track
(/arachnid/pose_refined) scaled the way the SLAM viewer scales it (pose-scale.js, depth overlap).

Metrics (all on the frames both tracks pose, matched by colour timestamp):
  * trajectory length (m) of each track over the common frames, and in full;
  * scale ratio: length(A) / length(B), and the Umeyama Sim(3) scale that best maps B onto A;
  * consecutive-frame consistency: frame k+1's depth cloud placed into frame k by each track's
    relative pose, point-to-plane residual against frame k's cloud (normals from frame k) —
    median |r| over points with a neighbour within --nn-max-m, plus that overlap fraction;
  * loop gap: end-to-start distance, and whether the track ever comes back near its start.

Poses are read from arachnid JSON PoseStamped MCAPs (translation = camera centre, rotation
camera->world). The camera convention (optical vs ARKit/three) is taken from channel metadata
`camera_convention` (default optical); ARKit-convention tracks are converted to optical here.

CLI: pose_track_compare.py --depth-mcap F --depth-topic T --a MCAP:TOPIC[:LABEL] --b MCAP:TOPIC[:LABEL]
     [--b-scale pose-scale|none|<float>] [--intrinsics-topic T] [--out report.json]
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rgbd_odometry import Refusal, _messages, camera_info, decode_depth, matrix_from_quat  # noqa: E402

FLIP = np.diag([1.0, -1.0, -1.0])


def read_track(path, topic):
    if str(path).endswith(".json"):  # rgbd_odometry.py report.json (optical, camera->world)
        out = []
        for r in json.loads(Path(path).read_text())["poses"]:
            T = np.eye(4)
            T[:3, :3] = matrix_from_quat(r["rotation"])
            T[:3, 3] = r["translation"]
            out.append((int(r["logTimeNs"]), int(r["logTimeNs"]), T))
        return out
    from mcap.reader import make_reader
    convention = "optical"
    with open(path, "rb") as f:
        summary = make_reader(f).get_summary()
        for ch in summary.channels.values():
            if ch.topic == topic:
                convention = dict(ch.metadata).get("camera_convention", "optical")
    out = []
    for t, msg in _messages(path, topic):
        tr, ro = msg.get("translation") or {}, msg.get("rotation") or {}
        T = np.eye(4)
        T[:3, :3] = matrix_from_quat([ro["x"], ro["y"], ro["z"], ro["w"]])
        T[:3, 3] = [tr["x"], tr["y"], tr["z"]]
        if convention.startswith("arkit"):
            # world and camera both in the three/ARKit convention -> optical camera, optical-like world.
            T[:3, :3] = FLIP @ T[:3, :3] @ FLIP
            T[:3, 3] = FLIP @ T[:3, 3]
        ts = int(msg.get("timestamp_ns") or t)
        out.append((int(t), ts, T))
    out.sort(key=lambda r: r[0])
    return out


def associate(a, b, max_dt_ms=5.0):
    """Pairs (ia, ib) with |t_a - t_b| <= max_dt_ms, one-to-one, in time order."""
    tb = np.array([r[0] for r in b], dtype=np.int64)
    pairs, used = [], set()
    for ia, (t, _ts, _T) in enumerate(a):
        j = int(np.searchsorted(tb, t))
        cand = [c for c in (j - 1, j) if 0 <= c < len(tb)]
        if not cand:
            continue
        c = min(cand, key=lambda k: abs(int(tb[k]) - t))
        if abs(int(tb[c]) - t) / 1e6 <= max_dt_ms and c not in used:
            used.add(c)
            pairs.append((ia, c))
    return pairs


def path_length(Ts):
    c = np.array([T[:3, 3] for T in Ts])
    return float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum()) if len(c) > 1 else 0.0


def umeyama_scale(src, dst):
    """Sim(3) s, R, t minimising |dst - (s R src + t)|. Returns (s, rmse)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    var = (xs ** 2).sum() / len(src)
    if var <= 0:
        return None, None
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / var)
    t = md - s * R @ ms
    rmse = float(np.sqrt(((dst - (s * (R @ src.T)).T - t) ** 2).sum(1).mean()))
    return s, rmse


def loop_gap(Ts):
    c = np.array([T[:3, 3] for T in Ts])
    length = path_length(Ts)
    end_to_start = float(np.linalg.norm(c[-1] - c[0]))
    d0 = np.linalg.norm(c - c[0], axis=1)
    far = int(np.argmax(d0))
    back = float(d0[far:].min()) if far < len(c) else end_to_start
    returns = bool(length > 0 and d0[far] > 0.5 and back < 0.25 * d0[far])
    return {"endToStartM": end_to_start, "maxExcursionM": float(d0[far]), "closestReturnM": back, "returnsNearStart": returns,
            "loopGapM": back if returns else None}


def backproject(depth, intr, stride=4, dmax=6.0):
    h, w = depth.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride]
    ok = (z > 0.15) & (z < dmax)
    x = (u[ok] - intr["cx"]) * z[ok] / intr["fx"]
    y = (v[ok] - intr["cy"]) * z[ok] / intr["fy"]
    return np.stack([x, y, z[ok]], 1)


def point_to_plane(cloud_a, cloud_b_in_a, nn_max_m=0.1, voxel=0.02):
    import open3d as o3d
    pa = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cloud_a)).voxel_down_sample(voxel)
    pa.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 4, max_nn=30))
    pb = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cloud_b_in_a)).voxel_down_sample(voxel)
    A, N, B = np.asarray(pa.points), np.asarray(pa.normals), np.asarray(pb.points)
    tree = o3d.geometry.KDTreeFlann(pa)
    res = []
    for p in B:
        k, idx, d2 = tree.search_knn_vector_3d(p, 1)
        if k and d2[0] <= nn_max_m ** 2:
            res.append(abs(float(np.dot(p - A[idx[0]], N[idx[0]]))))
    res = np.array(res)
    return {"medianM": float(np.median(res)) if len(res) else None, "meanM": float(res.mean()) if len(res) else None,
            "overlap": float(len(res) / max(1, len(B)))}


def load_depths(path, topic, times):
    want, out = set(times), {}
    for t, msg in _messages(path, topic):
        if t in want and t not in out:
            out[t] = decode_depth(msg)
    return out


def nearest_depth_times(depth_path, depth_topic, times, max_dt_ms=30.0):
    from mcap.reader import make_reader
    with open(depth_path, "rb") as f:
        dts = np.array(sorted(int(m.log_time) for _s, _c, m in make_reader(f).iter_messages(topics=[depth_topic])), dtype=np.int64)
    out = []
    for t in times:
        j = int(np.searchsorted(dts, t))
        cand = [c for c in (j - 1, j) if 0 <= c < len(dts)]
        c = min(cand, key=lambda k: abs(int(dts[k]) - t))
        out.append(int(dts[c]) if abs(int(dts[c]) - t) / 1e6 <= max_dt_ms else None)
    return out


def pose_scale_js(track, depth_by_time, depth_time_of, intr, pose_scale_path, node="node"):
    """The SLAM viewer's metric scale for an unscaled track: the same pair selection as
    slam-preview-data.estimateColmapScale (≤6 pairs, ~1/8 of the posed frames apart, 2500 points),
    scored by pose-scale.js estimateScaleFromDepth itself (run under node)."""
    posed = [i for i, r in enumerate(track) if depth_time_of[i] is not None]
    if len(posed) < 2:
        return {"scale": None, "reason": "fewer than two posed depth frames"}
    gap = max(1, round(len(posed) / 8))
    pairs, k = [], 0
    while k + gap < len(posed) and len(pairs) < 6:
        pairs.append((posed[k], posed[k + gap]))
        k += max(gap, len(posed) // 6)

    def frame(i):
        pts = backproject(depth_by_time[depth_time_of[i]], intr, stride=1)
        if len(pts) > 2500:
            pts = pts[np.linspace(0, len(pts) - 1, 2500).astype(int)]
        T = track[i][2]
        from rgbd_odometry import quat_from_matrix
        return {"q": quat_from_matrix(T[:3, :3]), "t": T[:3, 3].tolist(), "points": np.round(pts, 4).tolist()}

    payload = json.dumps([[frame(a), frame(b)] for a, b in pairs])
    script = ("import(process.argv[1]).then(m=>{let s='';process.stdin.on('data',d=>s+=d);process.stdin.on('end',()=>"
              "{process.stdout.write(JSON.stringify(m.estimateScaleFromDepth(JSON.parse(s))))})})")
    out = subprocess.run([node, "--input-type=module", "-e", script, Path(pose_scale_path).resolve().as_uri()],
                         input=payload, capture_output=True, text=True, timeout=600)
    if out.returncode:
        raise Refusal("pose-scale.js failed: " + out.stderr[-400:])
    return {**json.loads(out.stdout), "pairs": len(pairs)}


def compare(depth_mcap, depth_topic, intr, a, b, *, b_scale=None, nn_max_m=0.1, pose_scale_path=None, max_dt_ms=5.0):
    pairs = associate(a, b, max_dt_ms=max_dt_ms)
    if len(pairs) < 3:
        raise Refusal("The two tracks share fewer than three frames")
    times = [a[ia][0] for ia, _ in pairs]
    dtimes = nearest_depth_times(depth_mcap, depth_topic, times)
    depth_by_time = load_depths(depth_mcap, depth_topic, [t for t in dtimes if t is not None])
    scale_info = None
    if b_scale == "pose-scale":
        sub = [b[ib] for _, ib in pairs]
        scale_info = pose_scale_js(sub, depth_by_time, dtimes, intr, pose_scale_path)
        s = scale_info.get("scale")
        if not s:
            raise Refusal("pose-scale.js found no scale: " + str(scale_info.get("reason")))
    elif b_scale in (None, "none"):
        s = 1.0
    else:
        s = float(b_scale)

    def scaled(T):
        T = T.copy()
        T[:3, 3] *= s
        return T

    A = [a[ia][2] for ia, _ in pairs]
    B = [scaled(b[ib][2]) for _, ib in pairs]
    sim_s, sim_rmse = umeyama_scale([T[:3, 3] for T in B], [T[:3, 3] for T in A])
    clouds = {}

    def cloud(t):
        if t not in clouds:
            clouds[t] = backproject(depth_by_time[t], intr)
        return clouds[t]

    def residuals(gap):
        out = {"a": [], "b": []}
        for k in range(len(pairs) - gap):
            t0, t1 = dtimes[k], dtimes[k + gap]
            if t0 is None or t1 is None:
                continue
            for key, Ts in (("a", A), ("b", B)):
                rel = np.linalg.inv(Ts[k]) @ Ts[k + gap]
                out[key].append(point_to_plane(cloud(t0), (rel[:3, :3] @ cloud(t1).T).T + rel[:3, 3], nn_max_m=nn_max_m))
        return out

    cons, cons5 = residuals(1), residuals(5)

    def summarise(rs):
        med = [r["medianM"] for r in rs if r["medianM"] is not None]
        ov = [r["overlap"] for r in rs]
        return {"pairs": len(rs), "medianOfMediansM": float(np.median(med)) if med else None, "meanOfMediansM": float(np.mean(med)) if med else None,
                "p90OfMediansM": float(np.percentile(med, 90)) if med else None, "meanOverlap": float(np.mean(ov)) if ov else None}

    return {"commonFrames": len(pairs), "bScale": s, "bScaleInfo": scale_info,
            "lengthCommonM": {"a": path_length(A), "b": path_length(B)},
            "lengthFullM": {"a": path_length([r[2] for r in a]), "b": path_length([scaled(r[2]) for r in b])},
            "scaleRatioLengthAoverB": path_length(A) / path_length(B) if path_length(B) else None,
            "sim3ScaleBtoA": sim_s, "sim3RmseM": sim_rmse,
            "consecutivePointToPlane": {"a": summarise(cons["a"]), "b": summarise(cons["b"])},
            "gap5PointToPlane": {"a": summarise(cons5["a"]), "b": summarise(cons5["b"])},
            "loop": {"a": loop_gap([r[2] for r in a]), "b": loop_gap([scaled(r[2]) for r in b])}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--depth-mcap", required=True)
    ap.add_argument("--depth-topic", required=True)
    ap.add_argument("--intrinsics-mcap")
    ap.add_argument("--intrinsics-topic")
    ap.add_argument("--a", required=True, help="MCAP:TOPIC[:LABEL]")
    ap.add_argument("--b", required=True, help="MCAP:TOPIC[:LABEL]")
    ap.add_argument("--b-scale", default="none")
    ap.add_argument("--pose-scale-js", default=str(Path(__file__).resolve().parent.parent / "pose-scale.js"))
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    def spec(s):
        parts = s.split(":")
        return parts[0], parts[1], (parts[2] if len(parts) > 2 else parts[1])

    (am, at, al), (bm, bt, bl) = spec(args.a), spec(args.b)
    intr = camera_info(args.intrinsics_mcap or args.depth_mcap, args.intrinsics_topic or args.depth_topic.rstrip("/") + "/camera_info")
    result = compare(args.depth_mcap, args.depth_topic, intr, read_track(am, at), read_track(bm, bt), b_scale=args.b_scale,
                     pose_scale_path=args.pose_scale_js)
    result = {"a": al, "b": bl, "depthTopic": args.depth_topic, **result}
    text = json.dumps(result, indent=1)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    try:
        main()
    except Refusal as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        sys.exit(2)
