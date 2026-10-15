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
import math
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


def _icp_information(cache, i, j, T, params):
    fine = params.voxel * params.levels[-1]
    return np.asarray(REG.get_information_matrix_from_point_clouds(cache.level(j, fine), cache.level(i, fine), fine * params.max_corr_mult, T))


def _solve(poses, ids, odometry, loops, params, prune):
    """One Levenberg-Marquardt pose-graph solve from the INPUT poses. Returns (poses, kept loop count)."""
    node_of = {i: k for k, i in enumerate(ids)}
    graph = REG.PoseGraph()
    for i in ids:
        graph.nodes.append(REG.PoseGraphNode(poses[i].copy()))
    for e in odometry:
        graph.edges.append(REG.PoseGraphEdge(node_of[e["j"]], node_of[e["i"]], e["T"], e["info"], uncertain=False))
    for e in loops:
        graph.edges.append(REG.PoseGraphEdge(node_of[e["j"]], node_of[e["i"]], e["T"], e["info"], uncertain=True))
    option = REG.GlobalOptimizationOption(max_correspondence_distance=params.voxel * params.levels[-1] * params.max_corr_mult,
                                          edge_prune_threshold=prune, preference_loop_closure=params.preference_loop_closure, reference_node=0)
    core.o3d.utility.set_verbosity_level(core.o3d.utility.VerbosityLevel.Error)
    REG.global_optimization(graph, REG.GlobalOptimizationLevenbergMarquardt(), REG.GlobalOptimizationConvergenceCriteria(), option)
    out = [None] * len(poses)
    for i in ids:
        out[i] = np.array(graph.nodes[node_of[i]].pose)
    kept = {(ids[e.target_node_id], ids[e.source_node_id]) for e in graph.edges if e.uncertain}
    return out, kept


def _loop_residual(out, e):
    """How far the solved poses are from satisfying loop edge e (metres, degrees)."""
    return core.delta_magnitude(core.inv(e["T"]) @ (core.inv(out[e["i"]]) @ out[e["j"]]))


def _cluster_reject(loops, poses, params, window):
    """Neighbouring loops (both ends within `window` frames) must imply the same world correction of
    the later frame; a loop that disagrees with most of its (>= 2) neighbours is an outlier. Drift is
    smooth along the track, a false match on repetitive structure is not."""
    def placed(e):  # where the loop puts frame j's camera centre, and the world correction rotation
        W = poses[e["i"]] @ e["T"] @ core.inv(poses[e["j"]])
        return W
    Ws = [placed(e) for e in loops]
    bad = set()
    for a, ea in enumerate(loops):
        nb = [b for b, eb in enumerate(loops) if b != a and abs(eb["i"] - ea["i"]) <= window and abs(eb["j"] - ea["j"]) <= window]
        if len(nb) < 2:
            continue
        c = poses[ea["j"]][:3, 3]
        disagree = 0
        for b in nb:
            dt = float(np.linalg.norm((Ws[a][:3, :3] @ c + Ws[a][:3, 3]) - (Ws[b][:3, :3] @ c + Ws[b][:3, 3])))
            dr = core.rot_angle_deg(Ws[a][:3, :3].T @ Ws[b][:3, :3])
            if dt > params.loop_cluster_t or dr > params.loop_cluster_r:
                disagree += 1
        if disagree * 2 > len(nb):
            bad.add(a)
    return bad


def _calibrate(odometry, loops, poses, ids, params):
    """Per-pair noise (metres, radians) of the input track and of frame-to-frame ICP, from this recording.
    Input track: a verified loop's correction is the drift accumulated over the n pairs between its
    frames; for a random walk that is sigma * sqrt(n), so sigma = median(correction / sqrt(n)).
    ICP: a consecutive correction holds the ICP error plus one pair of input-track error, so
    sigma_icp^2 = median(correction)^2 - sigma_prior^2. Measured on the tank (iPad ARKit, raw LiDAR):
    track 2.1 cm / 0.21° per pair, ICP 2.3 cm / 0.90°. None with fewer than two loops (no evidence)."""
    if len(loops) < 2:
        return None
    icp = [e for e in odometry if e["source"] == "icp"]
    if not icp:
        return None
    pos = {i: k for k, i in enumerate(ids)}
    n = [max(1, pos[e["j"]] - pos[e["i"]]) for e in loops]
    pt = float(np.median([e["row"]["correctionM"] / math.sqrt(k) for e, k in zip(loops, n)]))
    pr = float(np.median([math.radians(e["row"]["correctionDeg"]) / math.sqrt(k) for e, k in zip(loops, n)]))
    ct = float(np.median([e["correctionM"] for e in icp]))
    cr = float(np.median([math.radians(e["correctionDeg"]) for e in icp]))
    it, ir = math.sqrt(max(ct * ct - pt * pt, 0.0)), math.sqrt(max(cr * cr - pr * pr, 0.0))
    return {"priorM": pt, "priorRad": pr, "icpM": it, "icpRad": ir, "priorDeg": math.degrees(pr), "icpDeg": math.degrees(ir)}


def optimize_track(frames, poses, K, params, progress=core.progress, revisit_opts=None, prune=None):
    """Pose graph over the input track.

    Odometry: every consecutive posed pair gets an edge. ICP's transform is used when ICP verifies AND
    agrees with the input track's relative motion (odo_max_t / odo_max_r) AND the IMU; otherwise the
    input track's own relative motion is the edge, with an information matrix as strong as a typical
    ICP edge (a frame ICP could not register is still rigidly chained by the device's motion).
    Loops: revisit candidates verified by ICP, then rejected when the correction exceeds the drift the
    track can have accumulated over the path between the two frames, when forward and backward ICP
    disagree, or when neighbouring loops imply a different correction. After solving, the loop the
    graph satisfies worst is dropped and the graph re-solved from the input until every remaining loop
    is within loop_residual_t / loop_residual_r (switchable-constraint style, two or more passes)."""
    prune = params.edge_prune if prune is None else prune
    cache = core.CloudCache(frames, K, params)
    ids = [i for i, T in enumerate(poses) if T is not None]
    if len(ids) < 3:
        raise ValueError("fewer than three posed frames for a pose graph")
    odometry, icp_infos = [], []
    pairs = list(zip(ids, ids[1:]))
    odo_counts = {"icp": 0, "prior": 0, "priorIcpFailed": 0, "priorIcpDisagrees": 0, "priorImu": 0}
    for k, (i, j) in enumerate(pairs):
        progress("Optimise · odometry edges", k, len(pairs))
        r = core.pair_check(cache, i, j, poses[i], poses[j], params)
        prior_rel = core.inv(poses[i]) @ poses[j]
        e = {"i": i, "j": j, "correctionM": r["correctionM"], "correctionDeg": r["correctionDeg"], "fitness": r["fitness"]}
        if not r["verified"]:
            e.update(source="prior", reason="icp")
            odo_counts["priorIcpFailed"] += 1
        elif r["correctionM"] > params.odo_max_t or r["correctionDeg"] > params.odo_max_r:
            e.update(source="prior", reason="disagrees")
            odo_counts["priorIcpDisagrees"] += 1
        else:
            dis = core.imu_disagreement_deg(frames, i, j, r["T"][:3, :3])
            if dis is not None and dis > params.max_imu_disagree_deg:
                e.update(source="prior", reason="imu")
                odo_counts["priorImu"] += 1
            else:
                info = _icp_information(cache, i, j, r["T"], params)
                icp_infos.append(np.diag(info))
                e.update(source="icp", T=r["T"], info=info)
                odo_counts["icp"] += 1
        if e["source"] == "prior":
            e["T"] = prior_rel
            odo_counts["prior"] += 1
        odometry.append(e)
    # Prior odometry information: diagonal, the median of the accepted ICP edges' (so a device-motion
    # edge weighs as much as a typical registered pair), never the near-zero weight that lets loops
    # fold the chain at every frame ICP could not register.
    diag = np.median(np.array(icp_infos), axis=0) if icp_infos else np.array([1e4, 1e4, 1e4, 1e3, 1e3, 1e3])
    prior_info = np.diag(np.maximum(diag, 1.0) * params.prior_info_scale)
    for e in list(odometry):
        if e["source"] == "prior":
            e["info"] = prior_info
        elif params.companion_info_scale > 0:
            # Optional: also keep the device motion beside a verified ICP edge (weighted by
            # companion_info_scale). Off by default: on orin-jun13 it halves what the loops can correct.
            odometry.append({"i": e["i"], "j": e["j"], "source": "prior-companion", "T": core.inv(poses[e["i"]]) @ poses[e["j"]], "info": prior_info * params.companion_info_scale})

    cands = [(i, j) for i, j in core.revisit_candidates(frames, poses, **(revisit_opts or {})) if not core.is_holdout(i, j)]
    loops, rejected = [], {"icp": 0, "imu": 0, "budget": 0, "forwardBackward": 0, "cluster": 0}
    report = []
    for k, (i, j) in enumerate(cands):
        progress("Optimise · loop-closure candidates", k, len(cands))
        r = core.pair_check(cache, i, j, poses[i], poses[j], params)
        plen = core.path_length([poses[x] for x in range(i, j + 1)])
        bt, br = core.drift_budget(plen, params)
        row = {"i": i, "j": j, "correctionM": r["correctionM"], "correctionDeg": r["correctionDeg"], "fitness": r["fitness"], "rmse": r["rmse"],
               "overlap": r["overlap"], "pathM": plen, "budgetM": bt, "budgetDeg": br}
        report.append(row)
        if not r["verified"]:
            row["status"] = "rejected-icp"
            rejected["icp"] += 1
            continue
        if r["correctionM"] > bt or r["correctionDeg"] > br:
            row["status"] = "rejected-budget"
            rejected["budget"] += 1
            continue
        dis = core.imu_disagreement_deg(frames, i, j, r["T"][:3, :3])
        if dis is not None and dis > params.max_imu_disagree_deg:
            row["status"] = "rejected-imu"
            rejected["imu"] += 1
            continue
        back = core.pair_check(cache, j, i, poses[j], poses[i], params)
        fb_t, fb_r = core.delta_magnitude(back["T"] @ r["T"])
        row.update(fbM=fb_t, fbDeg=fb_r)
        # Agreement of the two directions, not the backward fitness gate: fitness is the share of the
        # SOURCE frame matched, so it is asymmetric when one view sees more than the other.
        if not np.isfinite(back["rmse"]) or fb_t > params.loop_fb_t or fb_r > params.loop_fb_r:
            row["status"] = "rejected-forward-backward"
            rejected["forwardBackward"] += 1
            continue
        row["status"] = "verified"
        loops.append({"i": i, "j": j, "T": r["T"], "info": _icp_information(cache, i, j, r["T"], params), "row": row})
    for a in sorted(_cluster_reject(loops, poses, params, window=max(3, len(ids) // 20)), reverse=True):
        loops[a]["row"]["status"] = "rejected-cluster"
        rejected["cluster"] += 1
        del loops[a]
    verified = len(loops)
    noise = _calibrate(odometry, loops, poses, ids, params) if params.odometry_weighting == "auto" else None
    odometry_mode = "icp"
    if params.odometry_weighting == "prior" or (noise and (noise["icpRad"] > noise["priorRad"] or noise["icpM"] > noise["priorM"])):
        # Frame-to-frame ICP is noisier per pair than the input track's own motion (a VIO track such as
        # iPad ARKit): its edges would replace good relative motion with worse, and over a few hundred
        # pairs that walks further than the drift the loops remove. Chain every pair by the input track.
        odometry_mode = "prior"
        for e in odometry:
            if e["source"] == "icp":
                e.update(source="prior", reason="icp-noisier", T=core.inv(poses[e["i"]]) @ poses[e["j"]], info=prior_info)
                odo_counts["icp"] -= 1
                odo_counts["prior"] += 1
                odo_counts["priorIcpNoisier"] = odo_counts.get("priorIcpNoisier", 0) + 1

    progress("Optimise · Levenberg-Marquardt", 0, 1)
    active, dropped, passes = list(loops), [], 0
    while True:
        passes += 1
        out, kept = _solve(poses, ids, odometry, active, params, prune)
        res = [(_loop_residual(out, e), e) for e in active if (e["i"], e["j"]) in kept]
        worst = max(res, key=lambda x: max(x[0][0] / params.loop_residual_t, x[0][1] / params.loop_residual_r), default=None)
        if worst is None or (worst[0][0] <= params.loop_residual_t and worst[0][1] <= params.loop_residual_r):
            break
        e = worst[1]
        e["row"].update(status="dropped-residual", residualM=worst[0][0], residualDeg=worst[0][1])
        dropped.append(e)
        active = [x for x in active if x is not e]
    for e in active:
        if (e["i"], e["j"]) in kept:
            rm, rd = _loop_residual(out, e)
            e["row"].update(status="kept", residualM=rm, residualDeg=rd)
        else:
            e["row"]["status"] = "pruned-line-process"
    dev = core.relative_deviation(poses, out)
    # Fold check: how far the solved chain is from the odometry edges it was given. Loops spread a
    # drift correction thinly over many pairs; a false loop folds the chain at a few pairs instead.
    odo_res = [core.delta_magnitude(core.inv(e["T"]) @ (core.inv(out[e["i"]]) @ out[e["j"]])) for e in odometry if e["source"] != "prior-companion"]
    summary = {"nodes": len(ids), "odometryEdges": len(pairs), "odometryVerified": odo_counts["icp"], "odometry": odo_counts,
               "priorInformationDiag": np.diag(prior_info).tolist(), "noise": noise, "odometryMode": odometry_mode,
               "loopCandidates": len(cands), "loopVerified": verified, "loopKept": len(kept), "loopPruned": len(active) - len(kept),
               "loopDropped": len(dropped), "loopRejected": rejected, "loopImuRejected": rejected["imu"], "passes": passes,
               "edgesBefore": len(odometry) + verified, "edgesAfter": len(odometry) + len(kept),
               # Bending vs the input track, per consecutive pair (no ICP involved).
               "bendM": core.stats([d["m"] for d in dev]), "bendDeg": core.stats([d["deg"] for d in dev]),
               "odometryResidualM": core.stats([r[0] for r in odo_res]), "odometryResidualDeg": core.stats([r[1] for r in odo_res]),
               "loops": report}
    return out, summary


def gate(before, after, fold=None, params=None):
    """Is the output at least as consistent as the input? Compares the drift indicators that do not
    reward fitting: revisit (all and held-out) corrections, the local residual and the start/end loop
    gap (only when that pair actually registers: an unverified ICP correction is not a measurement).
    fold = per-odometry-edge residual of the solved graph (optimise): one consecutive pair pulled past
    the odometry bound away from its own odometry measurement means loops folded the chain there."""
    reasons, better, notes = [], [], []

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
        if lb.get("verified") and la.get("verified"):
            if la["gapM"] > lb["gapM"] * 1.10 + 1e-3:
                reasons.append(f"loop gap {lb['gapM']:.3f} → {la['gapM']:.3f} m")
            elif la["gapM"] < lb["gapM"] * 0.95:
                better.append(f"loop gap {lb['gapM']:.3f} → {la['gapM']:.3f} m")
        elif lb.get("verified"):
            reasons.append(f"loop pair {lb.get('i')}–{lb.get('j')} no longer registers (fitness {lb.get('fitness', 0):.2f} → {la.get('fitness', 0):.2f})")
        else:
            notes.append(f"loop gap not compared: start/end pair {lb.get('i')}–{lb.get('j')} does not register (fitness {lb.get('fitness', 0):.2f})")
    if after["summary"].get("revisitVerified", 0) < before["summary"].get("revisitVerified", 0) * 0.8:
        reasons.append(f"verified revisits {before['summary']['revisitVerified']} → {after['summary']['revisitVerified']}")
    if fold and fold["m"].get("n"):
        p = params or core.Params()
        if fold["m"]["max"] > p.odo_max_t or fold["deg"]["max"] > p.odo_max_r:
            reasons.append(f"chain folded: a consecutive pair ends {fold['m']['max']:.3f} m / {fold['deg']['max']:.1f}° from its odometry edge")
    return {"passed": not reasons, "worse": reasons, "better": better, "notes": notes}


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
            poses, extra_opt = optimize_track(frames, priors, K, params, prune=float(opts["prune"]) if opts.get("prune") is not None else None)
            status = [{"status": "optimized" if T is not None else "unposed"} for T in poses]
            extra = {"optimize": extra_opt}
        # Same revisit pairs as the input report, so before/after compare like with like (candidate
        # selection from the output track would change the pair set and the verified count).
        after = None if a.no_metric else drift_report(frames, poses, K, params, label=" · output",
                                                      revisit_pairs=[(r["i"], r["j"]) for r in before["revisit"]],
                                                      loop_pair=(before["loop"]["i"], before["loop"]["j"]) if "i" in before["loop"] else None)
    except ValueError as e:
        core.fail(str(e))
    result = {"mode": a.mode, "registeredOn": registered_on, "scale": scale, "scaleNote": note, "seconds": round(time.time() - t0, 2), **extra,
              "frames": [{"index": f.index, "timeNs": str(f.time_ns), "pose": core.T_to_pose(T) if T is not None else None, **s}
                         for f, T, s in zip(frames, poses, status)],
              "before": before, "after": after,
              "gate": gate(before, after, fold=extra.get("optimize") and {"m": extra["optimize"]["odometryResidualM"], "deg": extra["optimize"]["odometryResidualDeg"]}, params=params) if before and after else None,
              "params": params.__dict__}
    core.write_json(a.out, result)
    print(json.dumps(core.finite_json({"done": True, "mode": a.mode, "gate": result["gate"], "seconds": result["seconds"], **extra}), default=str), flush=True)


if __name__ == "__main__":
    main()
