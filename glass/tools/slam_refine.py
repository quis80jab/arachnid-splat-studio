#!/usr/bin/env python3
"""Drift correction for the Studio SLAM pose track.

  python tools/slam_refine.py refine   --manifest frames.json --out result.json [--params '{...}']
  python tools/slam_refine.py optimize --manifest frames.json --out result.json [--params '{...}']

refine   frame-to-map ICP: every depth frame is registered (coarse-to-fine point-to-plane, Tukey
         kernel) against a voxelised map of the previous K accepted frames, starting from its prior
         pose with the running correction carried forward. Low fitness / high rmse / an implausibly
         large step is rejected: the frame keeps its (carried) prior pose and is flagged.
         Frames with no prior pose (gaps in COLMAP's sampled track) are tracked from the previous
         frame (constant velocity) and dropped when the gate rejects them.
optimize pose graph over the (refined) track: odometry edges from consecutive ICP with information
         matrices, loop-closure edges from revisit candidates verified by ICP (uncertain edges),
         Levenberg-Marquardt global optimisation with line-process pruning of bad loops.

Both write {frames:[{index,timeNs,pose|null,status,...}], before, after, gate} where before/after are
slam_drift_metric reports for the input and output tracks.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import slam_refine_core as core
from slam_drift_metric import drift_report, scaled_poses, with_sensor_depth

REG = core.REG


def world_map(cache, ids, poses, voxel):
    pts = [(poses[k][:3, :3] @ cache.raw(k).T).T + poses[k][:3, 3] for k in ids]
    if not pts:
        return None
    pcd = core.to_pcd(np.concatenate(pts), voxel, normals=False)
    if len(pcd.points) >= 10:
        pcd.estimate_normals(core.o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 3, max_nn=30))
    return pcd


def refine_track(frames, priors, K, params, progress=core.progress):
    n = len(frames)
    cache = core.CloudCache(frames, K, params)
    out = [None] * n
    status = [{"status": "unposed"} for _ in range(n)]
    start = next((i for i, T in enumerate(priors) if T is not None), None)
    if start is None:
        raise ValueError("no frame has a prior pose")
    out[start] = priors[start].copy()
    status[start] = {"status": "anchor"}
    accepted = [start]
    last_prior = start  # last frame that had a prior pose (its correction is carried forward)
    for i in range(start + 1, n):
        progress("Refine · frame-to-map ICP", i - start, n - start - 1)
        has_prior = priors[i] is not None
        if has_prior:
            init = out[last_prior] @ core.inv(priors[last_prior]) @ priors[i]
        else:
            prev = [k for k in range(i - 1, start - 1, -1) if out[k] is not None][:2]
            if not prev:
                continue
            init = out[prev[0]] if len(prev) < 2 else out[prev[0]] @ core.inv(out[prev[1]]) @ out[prev[0]]
        ids = accepted[-params.map_frames:]
        maps = {}

        def target(v):
            key = round(v, 5)
            if key not in maps:
                maps[key] = world_map(cache, ids, out, max(v, params.map_voxel))
            return maps[key]

        res = core.icp(lambda v: cache.level(i, v), target, init, params, information=True)
        step_t, step_r = core.delta_magnitude(core.inv(init) @ res.T)
        reasons = []
        if res.fitness < params.min_fitness:
            reasons.append(f"fitness {res.fitness:.2f} < {params.min_fitness}")
        if res.rmse > params.max_rmse:
            reasons.append(f"rmse {res.rmse:.3f} > {params.max_rmse}")
        if res.conditioning is not None and res.conditioning < params.min_conditioning:
            reasons.append(f"degenerate geometry (conditioning {res.conditioning:.3f})")
        ref = accepted[-1]
        imu_dis = core.imu_disagreement_deg(frames, ref, i, (core.inv(out[ref]) @ res.T)[:3, :3])
        if imu_dis is not None and imu_dis > params.max_imu_disagree_deg:
            reasons.append(f"rotation disagrees with the IMU by {imu_dis:.1f}°")
        if step_t > params.max_step_t or step_r > params.max_step_r:
            reasons.append(f"step {step_t:.2f} m / {step_r:.1f}° beyond the gate")
        info = {"fitness": res.fitness, "rmse": res.rmse, "stepM": step_t, "stepDeg": step_r, "conditioning": res.conditioning, "imuDisagreeDeg": imu_dis, "prior": "pose" if has_prior else "tracked"}
        if not reasons:
            out[i] = res.T
            accepted.append(i)
            status[i] = {"status": "refined", **info}
        elif has_prior:
            out[i] = init
            status[i] = {"status": "rejected-kept-prior", "reason": "; ".join(reasons), **info}
        else:
            status[i] = {"status": "dropped", "reason": "; ".join(reasons), **info}
        if has_prior:
            last_prior = i
    return out, status


def optimize_track(frames, poses, K, params, progress=core.progress, revisit_opts=None, prune=0.25):
    cache = core.CloudCache(frames, K, params)
    ids = [i for i, T in enumerate(poses) if T is not None]
    if len(ids) < 3:
        raise ValueError("fewer than three posed frames for a pose graph")
    node_of = {i: k for k, i in enumerate(ids)}
    graph = REG.PoseGraph()
    for i in ids:
        graph.nodes.append(REG.PoseGraphNode(poses[i].copy()))
    weak = np.eye(6) * 10.0
    odo_ok = 0
    pairs = list(zip(ids, ids[1:]))
    for k, (i, j) in enumerate(pairs):
        progress("Optimise · odometry edges", k, len(pairs))
        r = core.pair_check(cache, i, j, poses[i], poses[j], params)
        prior_rel = core.inv(poses[i]) @ poses[j]
        if r["verified"]:
            fine = params.voxel * params.levels[-1]
            info = REG.get_information_matrix_from_point_clouds(cache.level(j, fine), cache.level(i, fine), fine * params.max_corr_mult, r["T"])
            graph.edges.append(REG.PoseGraphEdge(node_of[j], node_of[i], r["T"], info, uncertain=False))
            odo_ok += 1
        else:
            graph.edges.append(REG.PoseGraphEdge(node_of[j], node_of[i], prior_rel, weak, uncertain=False))
    cands = [(i, j) for i, j in core.revisit_candidates(frames, poses, **(revisit_opts or {})) if not core.is_holdout(i, j)]
    loops, imu_rejected = [], 0
    for k, (i, j) in enumerate(cands):
        progress("Optimise · loop-closure candidates", k, len(cands))
        r = core.pair_check(cache, i, j, poses[i], poses[j], params)
        if not r["verified"]:
            continue
        dis = core.imu_disagreement_deg(frames, i, j, r["T"][:3, :3])
        if dis is not None and dis > params.max_imu_disagree_deg:
            imu_rejected += 1
            continue
        fine = params.voxel * params.levels[-1]
        info = REG.get_information_matrix_from_point_clouds(cache.level(j, fine), cache.level(i, fine), fine * params.max_corr_mult, r["T"])
        graph.edges.append(REG.PoseGraphEdge(node_of[j], node_of[i], r["T"], info, uncertain=True))
        loops.append({"i": i, "j": j, "correctionM": r["correctionM"], "correctionDeg": r["correctionDeg"], "fitness": r["fitness"]})
    edges_before = len(graph.edges)
    progress("Optimise · Levenberg-Marquardt", 0, 1)
    option = REG.GlobalOptimizationOption(max_correspondence_distance=params.voxel * params.levels[-1] * params.max_corr_mult,
                                          edge_prune_threshold=prune, preference_loop_closure=1.0, reference_node=0)
    core.o3d.utility.set_verbosity_level(core.o3d.utility.VerbosityLevel.Error)
    REG.global_optimization(graph, REG.GlobalOptimizationLevenbergMarquardt(), REG.GlobalOptimizationConvergenceCriteria(), option)
    kept_loops = sum(1 for e in graph.edges if e.uncertain)
    out = [None] * len(frames)
    for i in ids:
        out[i] = np.array(graph.nodes[node_of[i]].pose)
    summary = {"nodes": len(ids), "odometryEdges": len(pairs), "odometryVerified": odo_ok,
               "loopCandidates": len(cands), "loopVerified": len(loops), "loopKept": kept_loops,
               "loopPruned": len(loops) - kept_loops, "loopImuRejected": imu_rejected, "edgesBefore": edges_before, "edgesAfter": len(graph.edges),
               "loops": loops}
    return out, summary


def gate(before, after):
    """Is the output at least as consistent as the input? Compares the drift indicators that do not
    reward fitting: revisit (all and held-out) corrections and the local residual."""
    reasons, better = [], []

    def cmp(name, key, tol=1.10):  # within ±10 % is "unchanged" (held-out sets are small)
        b, a = before["summary"].get(key, {}), after["summary"].get(key, {})
        if not b.get("n") or not a.get("n"):
            return
        if a["median"] > b["median"] * tol + 1e-4:
            reasons.append(f"{name} median {b['median']:.3f} → {a['median']:.3f}")
        elif a["median"] < b["median"] * 0.95:
            better.append(f"{name} median {b['median']:.3f} → {a['median']:.3f}")
    cmp("revisit correction (m)", "revisitCorrectionM")
    cmp("held-out revisit correction (m)", "revisitHoldoutCorrectionM")
    cmp("local residual (m)", "localResidualM")
    cmp("IMU rotation gap (deg)", "imuRevisitRotDeg")
    lb, la = before.get("loop", {}), after.get("loop", {})
    if lb.get("gapM") is not None and la.get("gapM") is not None:
        if la["gapM"] > lb["gapM"] * 1.10 + 1e-3:
            reasons.append(f"loop gap {lb['gapM']:.3f} → {la['gapM']:.3f} m")
        elif la["gapM"] < lb["gapM"] * 0.95:
            better.append(f"loop gap {lb['gapM']:.3f} → {la['gapM']:.3f} m")
    if after["summary"].get("revisitVerified", 0) < before["summary"].get("revisitVerified", 0) * 0.8:
        reasons.append(f"verified revisits {before['summary']['revisitVerified']} → {after['summary']['revisitVerified']}")
    return {"passed": not reasons, "worse": reasons, "better": better}


def strip(report):
    return {k: v for k, v in report.items() if k not in ("local", "revisit")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["refine", "optimize"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", default="{}")
    ap.add_argument("--no-metric", action="store_true", help="skip the before/after drift reports")
    a = ap.parse_args()
    opts = json.loads(a.params)
    params = core.Params.from_dict(opts)
    K, frames, manifest = core.load_manifest(a.manifest)
    # Register on the raw sensor depth when the manifest carries it. Measured on orin-jun13: with
    # Depth Enhance depth (aggression 0.5, ~5 cm median / 18 cm p90 disagreement with the D455) ICP and
    # the pose graph bend the trajectory to fit depth errors — consistent on enhanced depth, 3-4x worse
    # on sensor depth. Enhanced depth stays the display/densification layer.
    sensor_frames = with_sensor_depth(frames) if opts.get("register_on", "sensor") == "sensor" else None
    registered_on = "sensor" if sensor_frames else "enhanced"
    frames = sensor_frames or frames
    priors, scale, note = scaled_poses(frames, manifest, K, params)
    t0 = time.time()
    try:
        given = opts.get("revisit_pairs")
        given = [tuple(p) for p in given if max(p) < len(frames)] if given else None
        before = None if a.no_metric else drift_report(frames, priors, K, params, label=" · input", revisit_pairs=given)
        if a.mode == "refine":
            poses, status = refine_track(frames, priors, K, params)
            extra = {"refine": {s: sum(1 for x in status if x["status"] == s) for s in ("anchor", "refined", "rejected-kept-prior", "dropped", "unposed")}}
        else:
            poses, extra_opt = optimize_track(frames, priors, K, params, prune=float(opts.get("prune", 0.25)))
            status = [{"status": "optimized" if T is not None else "unposed"} for T in poses]
            extra = {"optimize": extra_opt}
        # Same revisit pairs as the input report, so before/after compare like with like (candidate
        # selection from the output track would change the pair set and the verified count).
        after = None if a.no_metric else drift_report(frames, poses, K, params, label=" · output",
                                                      revisit_pairs=[(r["i"], r["j"]) for r in before["revisit"]])
    except ValueError as e:
        core.fail(str(e))
    result = {"mode": a.mode, "registeredOn": registered_on, "scale": scale, "scaleNote": note, "seconds": round(time.time() - t0, 2), **extra,
              "frames": [{"index": f.index, "timeNs": str(f.time_ns), "pose": core.T_to_pose(T) if T is not None else None, **s}
                         for f, T, s in zip(frames, poses, status)],
              "before": before, "after": after, "gate": gate(before, after) if before and after else None,
              "params": params.__dict__}
    core.write_json(a.out, result)
    print(json.dumps(core.finite_json({"done": True, "mode": a.mode, "gate": result["gate"], "seconds": result["seconds"], **extra}), default=str), flush=True)


if __name__ == "__main__":
    main()
