#!/usr/bin/env python3
"""Objective SLAM drift indicators for a pose track + metric depth frames.

  python tools/slam_drift_metric.py --manifest frames.json --out drift.json [--params '{...}']

Reports (metres / degrees):
  local    consecutive posed frames: ICP correction of the prior relative pose and the
           point-to-plane residual before/after (frame-to-frame consistency);
  revisit  frame pairs far apart in time whose cameras are near each other and look the same way:
           the ICP correction between their clouds as placed by the track (this is drift);
           `revisitHoldout` = the subset the loop-closure optimiser never uses;
  loop     when the trajectory returns near its start: the gap ICP finds between first and last.

The manifest's poses may be unscaled (COLMAP); `scale` in the manifest (or estimated here from
depth overlap, the pose-scale.js method) puts them in metres first.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import slam_refine_core as core


def scaled_poses(frames, manifest, K, params):
    raw = [f.pose for f in frames]
    scale = manifest.get("scale")
    note = None
    if scale is None and not manifest.get("metric"):
        scale, note = core.estimate_scale(frames, raw, K, params)
        if scale is None:
            core.fail("No metric scale for this pose track: " + note)
    scale = 1.0 if scale is None else float(scale)
    out = []
    for T in raw:
        if T is None:
            out.append(None)
            continue
        S = T.copy()
        S[:3, 3] *= scale
        out.append(S)
    return out, scale, note


def drift_report(frames, poses, K, params, *, label="", progress=core.progress, revisit_opts=None, revisit_pairs=None, loop_pair=None):
    """revisit_pairs: evaluate exactly these (i, j) pairs instead of selecting candidates from this
    track — used to compare an output track with its input on the SAME revisits. loop_pair: likewise
    for the start/end loop-gap pair."""
    cache = core.CloudCache(frames, K, params)
    posed = [i for i, T in enumerate(poses) if T is not None]
    if len(posed) < 2:
        raise ValueError("fewer than two posed depth frames")
    t0 = time.time()
    local = []
    pairs = list(zip(posed, posed[1:]))
    for k, (i, j) in enumerate(pairs):
        progress(f"Drift check{label} · consecutive frames", k, len(pairs))
        r = core.pair_check(cache, i, j, poses[i], poses[j], params)
        r.pop("T")
        r["imuDisagreeDeg"] = core.imu_disagreement_deg(frames, i, j, (core.inv(poses[i]) @ poses[j])[:3, :3])
        local.append(r)
    revisit = []
    cands = [(i, j) for i, j in revisit_pairs if poses[i] is not None and poses[j] is not None] if revisit_pairs is not None \
        else core.revisit_candidates(frames, poses, **(revisit_opts or {}))
    for k, (i, j) in enumerate(cands):
        progress(f"Drift check{label} · revisits", k, len(cands))
        r = core.pair_check(cache, i, j, poses[i], poses[j], params)
        r.pop("T")
        r["holdout"] = core.is_holdout(i, j)
        r["imuDisagreeDeg"] = core.imu_disagreement_deg(frames, i, j, (core.inv(poses[i]) @ poses[j])[:3, :3])
        r["dtS"] = (frames[j].time_ns - frames[i].time_ns) / 1e9
        revisit.append(r)
    ver = [r for r in revisit if r["verified"]]
    c = core.centers(poses)
    first, last = posed[0], posed[-1]
    plen = core.path_length(poses)
    end_gap = float(np.linalg.norm(c[last] - c[first]))
    loop = {"pathLengthM": plen, "endToStartM": end_gap, "returnsToStart": bool(plen > 0 and end_gap < max(0.5, 0.2 * plen))}
    if loop["returnsToStart"]:
        # Not blindly first vs last: the start and end frames may look at different things. Pick the
        # closest start/end pair (first and last 10 % of the track) as placed by this track, or the
        # given pair, so before/after compare the same frames. Only a verified pair is a measurement.
        if loop_pair is not None and poses[loop_pair[0]] is not None and poses[loop_pair[1]] is not None:
            a, b = loop_pair
        else:
            span = max(3, len(posed) // 10)
            half = len(posed) // 2
            a, b = min(((x, y) for x in posed[:min(span, half)] for y in posed[max(-span, -half):] if y > x),
                       key=lambda p: float(np.linalg.norm(c[p[0]] - c[p[1]])) + 0.01 * core.rot_angle_deg(poses[p[0]][:3, :3].T @ poses[p[1]][:3, :3]))
        r = core.pair_check(cache, a, b, poses[a], poses[b], params)
        r.pop("T")
        loop.update({"i": a, "j": b, "pairDistanceM": float(np.linalg.norm(c[a] - c[b])), "gapM": r["correctionM"], "gapDeg": r["correctionDeg"],
                     "fitness": r["fitness"], "overlap": r["overlap"], "verified": r["verified"]})
    lv = [r for r in local if r["verified"]]
    summary = {
        "localCorrectionM": core.stats([r["correctionM"] for r in lv]),
        "localCorrectionDeg": core.stats([r["correctionDeg"] for r in lv]),
        "localResidualM": core.stats([r["residualBeforeM"] for r in lv]),
        "revisitCorrectionM": core.stats([r["correctionM"] for r in ver]),
        "revisitCorrectionDeg": core.stats([r["correctionDeg"] for r in ver]),
        "revisitResidualM": core.stats([r["residualBeforeM"] for r in ver]),
        "revisitHoldoutCorrectionM": core.stats([r["correctionM"] for r in ver if r["holdout"]]),
        "revisitHoldoutCorrectionDeg": core.stats([r["correctionDeg"] for r in ver if r["holdout"]]),
        # Independent of depth/ICP: how far the track's relative rotation angle is from the IMU's.
        "imuLocalRotDeg": core.stats([r["imuDisagreeDeg"] for r in local]),
        "imuRevisitRotDeg": core.stats([r["imuDisagreeDeg"] for r in revisit]),
        "localVerified": len(lv), "localPairs": len(local),
        "revisitVerified": len(ver), "revisitCandidates": len(revisit),
    }
    return {"framesPosed": len(posed), "frames": len(frames), "summary": summary, "loop": loop,
            "local": local, "revisit": revisit, "seconds": round(time.time() - t0, 2)}


def depth_agreement(frames, params):
    """Per-frame agreement of the (enhanced) depth with the raw sensor depth on sensor-valid pixels:
    median ratio depth/sensor (a metric-scale wobble shows up here), median |difference|, and the
    per-frame Depth Enhance affine fit (a, b) when the manifest carries it."""
    rows = []
    for k, f in enumerate(frames):
        s = f.extra.get("sensor")
        if s is None:
            continue
        ok = (s > params.min_depth) & (s < params.max_depth) & (f.depth > 0)
        if ok.sum() < 100:
            continue
        ratio = f.depth[ok] / s[ok]
        fit = f.extra.get("fit") or {}
        rows.append({"k": k, "ratio": float(np.median(ratio)), "absDiffM": float(np.median(np.abs(f.depth[ok] - s[ok]))),
                     "a": fit.get("a"), "b": fit.get("b"), "fitRmseM": fit.get("weightedTrainingRmseM")})
    if not rows:
        return None
    r = np.array([x["ratio"] for x in rows])
    step = np.abs(np.diff(r)) if len(r) > 1 else np.array([0.0])
    out = {"frames": len(rows), "ratio": core.stats(r.tolist()), "ratioSpread": float(np.percentile(r, 90) - np.percentile(r, 10)),
           "ratioStep": core.stats(step.tolist()), "absDiffM": core.stats([x["absDiffM"] for x in rows])}
    for key in ("a", "b", "fitRmseM"):
        v = [x[key] for x in rows if isinstance(x.get(key), (int, float))]
        if v:
            out["fit_" + key] = {**core.stats(v), "std": float(np.std(v)), "cv": float(np.std(v) / abs(np.mean(v))) if np.mean(v) else None}
    out["perFrame"] = rows
    return out


def with_sensor_depth(frames):
    """The same frames with their depth replaced by the raw sensor depth (None when absent)."""
    if not all("sensor" in f.extra for f in frames):
        return None
    return [core.Frame(f.index, f.time_ns, f.extra["sensor"], f.pose, f.pose_source, imu_R=f.imu_R) for f in frames]


def split_terms(frames, poses, K, params, rep, progress=core.progress):
    """Pose term vs depth term: re-run the drift indicators with the raw SENSOR depth under the same
    poses and the same revisit pairs. Sensor-depth numbers measure the poses; the difference to the
    enhanced-depth numbers is what the depth itself adds (scale wobble, hallucinated geometry)."""
    sf = with_sensor_depth(frames)
    if sf is None:
        return None
    sensor = drift_report(sf, poses, K, params, label=" · sensor depth", progress=progress,
                          revisit_pairs=[(r["i"], r["j"]) for r in rep["revisit"]])
    s, e = sensor["summary"], rep["summary"]
    med = lambda d, k: d.get(k, {}).get("median") if d.get(k, {}).get("n") else None
    terms = {}
    for k in ("localResidualM", "revisitResidualM", "localCorrectionM", "revisitCorrectionM", "revisitHoldoutCorrectionM"):
        a, b = med(e, k), med(s, k)
        terms[k] = {"enhanced": a, "sensor": b, "depthTerm": (a - b) if a is not None and b is not None else None}
    return {"sensorSummary": s, "terms": terms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", default="{}")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    params = core.Params.from_dict(json.loads(a.params))
    K, frames, manifest = core.load_manifest(a.manifest)
    poses, scale, note = scaled_poses(frames, manifest, K, params)
    try:
        given = json.loads(a.params).get("revisit_pairs")
        rep = drift_report(frames, poses, K, params, label=(" · " + a.label) if a.label else "",
                           revisit_pairs=[tuple(p) for p in given if max(p) < len(frames)] if given else None)
    except ValueError as e:
        core.fail(str(e))
    try:
        split = split_terms(frames, poses, K, params, rep)
    except ValueError:
        split = None
    agreement = depth_agreement(frames, params)
    if split or agreement:
        rep["depthCheck"] = {**(split or {}), "agreement": agreement, "sensorTopic": manifest.get("sensorTopic")}
    rep.update({"track": manifest.get("track") or a.label or "input", "scale": scale, "scaleNote": note,
                "params": params.__dict__, "units": {"translation": "m", "rotation": "deg"}})
    core.write_json(a.out, rep)
    print(json.dumps(core.finite_json({"done": True, "summary": rep["summary"], "loop": rep["loop"]})), flush=True)


if __name__ == "__main__":
    main()
