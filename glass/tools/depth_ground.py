#!/usr/bin/env python3
"""Ground relative Depth-Anything depth into dense metric Z16 using the registered sensor depth topic.

This is PRODUCTION grounding, not the diagnostic 16x16 holdout in compare_depth.py: for each
frame we fit a single affine (scale a, shift b) on ALL jointly-valid sensor∩prediction pixels via
robust Huber IRLS (reused from compare_depth.robust_affine), then apply

    metric = relative * a + b

to the FULL dense Depth-Anything frame (every predicted pixel, including those the sparse sensor
never observed) and encode uint16 millimetres with depth_scale_m = 0.001. The result is dense
metric depth at full colour/DA resolution that satisfies normalizeDepth() in slam-preview-data.js
(mono16 / Z16 + depth_scale_m).

The affine is fitted per frame against the recorded metric depth topic (LiDAR / D455), so the
sensor stays the metric anchor and the model only fills geometry the sensor is too sparse to give.
Nothing is invented: a frame is refused if the relative depth does not agree with the sensor Z
(nonpositive scale), or there are too few jointly-valid pixels.

Metric predictions (DA3-Metric-Large, Depth Pro 2): the model output is already metres, so a
full relative->metric fit is not needed. Instead a LIGHT correction is applied: one robust log-space
scale per frame against the sensor (Cauchy IRLS, as pose_depth_ground.py), temporally smoothed by a
running median over neighbouring frames and clipped to +/- --metric-bound (default 15 %). The
report's metricCorrection block records how much correction was needed (raw and applied scale stats,
clipped frames) as a quality signal for the model. Aggression semantics are unchanged.

CLI: --sample-report FILE --prediction DIR --out NEW_DIR
Emits <out>/report.json + <out>/z16/<stem>.z16 (little-endian uint16, H*W). No MCAP is written
here; the Node service (depth-ground.mjs) wraps these frames into a verified
/arachnid/depth_grounded MCAP + CameraInfo and registers it as a catalog item.
"""
import argparse
import json
import math
import signal
import sys
import tempfile
from pathlib import Path

import numpy as np

# Reuse the exact robust affine (Huber IRLS) and the provenance-checked pair loader.
from compare_depth import Refusal, load_json, robust_affine, sha256_file, validate_pair

# normalizeDepth()/_autoRange() in the viewer treat 0 as "no measurement" and skip 65535, so keep
# valid codes inside [1, 65534]. 65534 * 0.001 m = 65.534 m covers LiDAR/D455 metric range.
Z16_MAX = 65534
DEPTH_SCALE_M = 0.001


def check_aggression(aggression):
    """Depth Enhance aggression in [0, 1]; None means the original grounding (model everywhere)."""
    if aggression is None:
        return None
    try:
        value = float(aggression)
    except (TypeError, ValueError) as exc:
        raise Refusal("aggression must be a number from 0 to 1") from exc
    if not math.isfinite(value) or value < 0 or value > 1:
        raise Refusal("aggression must be from 0 to 1")
    return value


def enhance_blend(grounded, sensor, aggression):
    """Depth Enhance: fuse SENSOR metric depth with the grounded (metric-scaled) model depth.

    Where the sensor measured a valid depth:  lerp(sensor, grounded, aggression)
      aggression 0 -> keep the sensor value exactly (the model only fills holes)
      aggression 1 -> trust the grounded model everywhere (the original grounding output)
    Where the sensor has a hole (0 / non-finite): the grounded model depth (hole fill).
    Where the model has no valid prediction but the sensor does, the sensor value is kept.
    Returns (metric float64 HxW, stats dict). Invalid output pixels are 0.
    """
    grounded = np.asarray(grounded, dtype=np.float64)
    sensor = np.asarray(sensor, dtype=np.float64)
    if grounded.shape != sensor.shape:
        raise Refusal("grounded and sensor depth shapes differ")
    a = check_aggression(aggression)
    sensor_ok = np.isfinite(sensor) & (sensor > 0)
    model_ok = np.isfinite(grounded) & (grounded > 0)
    both = sensor_ok & model_ok
    out = np.zeros(grounded.shape, dtype=np.float64)
    out[both] = sensor[both] + (grounded[both] - sensor[both]) * a
    only_sensor = sensor_ok & ~model_ok
    out[only_sensor] = sensor[only_sensor]
    holes = ~sensor_ok & model_ok
    out[holes] = grounded[holes]
    keep = np.isfinite(out) & (out > 0)
    out[~keep] = 0.0
    stats = {"aggression": a, "sensorKeptPixels": int(np.count_nonzero(sensor_ok)),
             "holeFilledPixels": int(np.count_nonzero(holes & keep)),
             "holeFillFraction": float(np.count_nonzero(holes & keep) / max(1, out.size)),
             "outputValidFraction": float(np.count_nonzero(keep) / max(1, out.size))}
    return out, stats


def ground_frame(relative, sensor, min_pixels=256, aggression=None):
    """Fit metric = relative*a + b on ALL valid sensor∩prediction pixels, apply to the full dense
    relative frame, and encode Z16.

    With ``aggression`` (Depth Enhance, 0..1) the grounded model depth is then fused with the
    sensor depth by enhance_blend(): sensor-valid pixels lerp(sensor, grounded, aggression), holes
    take the grounded model depth. aggression=None keeps the original grounding (model everywhere).

    Returns (fit, z16, metric):
      fit    - robust_affine() result dict augmented with grounding coverage stats
      z16    - uint16 HxW little-endian-ready array (millimetres; 0 where invalid)
      metric - float32 HxW metres (0 where invalid), the dense grounded depth before quantisation
    """
    aggression = check_aggression(aggression)
    relative = np.asarray(relative, dtype=np.float64)
    sensor = np.asarray(sensor, dtype=np.float64)
    if relative.shape != sensor.shape or relative.ndim != 2:
        raise Refusal("prediction and sensor shapes differ")
    pred_valid = np.isfinite(relative) & (relative > 0)
    sensor_valid = np.isfinite(sensor) & (sensor > 0)
    observed = pred_valid & sensor_valid
    observed_count = int(np.count_nonzero(observed))
    if observed_count < min_pixels:
        raise Refusal("too few jointly-valid sensor and prediction pixels to ground this frame")
    # Every valid pixel participates (production grounding), unlike the spatial holdout diagnostic.
    fit = robust_affine(relative[observed], sensor[observed], min_pixels=min_pixels)
    a, b = fit["a"], fit["b"]
    metric = relative * a + b                                   # full dense frame
    keep = pred_valid & np.isfinite(metric) & (metric > 0)
    metric = np.where(keep, metric, 0.0)
    enhance = None
    if aggression is not None:
        metric, enhance = enhance_blend(metric, sensor, aggression)
        keep = metric > 0
    mm = np.clip(np.rint(metric * 1000.0), 0, Z16_MAX).astype(np.uint16)
    mm[~keep] = 0
    fit = {**fit, "groundingPixels": observed_count, "method": "Huber IRLS, all valid pixels",
           "denseValidFraction": float(np.count_nonzero(keep) / keep.size),
           "sensorObservedFraction": float(sensor_valid.mean()),
           "metricMinM": float(metric[keep].min()) if keep.any() else 0.0,
           "metricMaxM": float(metric[keep].max()) if keep.any() else 0.0}
    if enhance is not None:
        fit["enhance"] = enhance
        fit["method"] += f"; Depth Enhance blend aggression {aggression:g}"
    return fit, mm, metric.astype(np.float32)


METRIC_BOUND = 0.15        # max |applied log-scale| for a metric model (~ +/-15 %)
METRIC_SMOOTH_FRAMES = 2   # running-median half window over neighbouring frames (in frame order)
METRIC_MAX_SAMPLES = 200000


def robust_log_scale(prediction, sensor, c=0.1, iters=30):
    """Robust scale s minimising rho(log(sensor) - log(s*prediction)), Cauchy weights (c ~ 10 %).
    Returns (s, n, mad) where mad is the robust spread of the log residual."""
    ok = np.isfinite(prediction) & np.isfinite(sensor) & (prediction > 0) & (sensor > 0)
    r = np.log(sensor[ok]) - np.log(prediction[ok])
    if r.size < 256:
        raise Refusal("too few jointly-valid sensor and prediction pixels to check the metric scale")
    if r.size > METRIC_MAX_SAMPLES:
        r = r[np.linspace(0, r.size - 1, METRIC_MAX_SAMPLES).astype(np.int64)]
    m = float(np.median(r))
    for _ in range(iters):
        w = 1.0 / (1.0 + ((r - m) / c) ** 2)
        m_new = float(np.sum(w * r) / np.sum(w))
        if abs(m_new - m) < 1e-8:
            m = m_new
            break
        m = m_new
    return math.exp(m), int(r.size), float(1.4826 * np.median(np.abs(r - m)))


def smooth_bound_scales(raw_log_scales, half_window=METRIC_SMOOTH_FRAMES, bound=METRIC_BOUND):
    """Running median over +/- half_window neighbouring frames, then clip to +/- bound (log units)."""
    raw = np.asarray(raw_log_scales, dtype=np.float64)
    smoothed = np.array([np.median(raw[max(0, i - half_window): i + half_window + 1]) for i in range(raw.size)])
    applied = np.clip(smoothed, -bound, bound)
    return smoothed, applied


def metric_correct_frame(prediction, sensor, log_scale, aggression=None):
    """Apply a (bounded) scale to metric model depth, then the Depth Enhance blend; Z16 encode."""
    aggression = check_aggression(aggression)
    prediction = np.asarray(prediction, dtype=np.float64)
    sensor = np.asarray(sensor, dtype=np.float64)
    if prediction.shape != sensor.shape or prediction.ndim != 2:
        raise Refusal("prediction and sensor shapes differ")
    pred_valid = np.isfinite(prediction) & (prediction > 0)
    metric = np.where(pred_valid, prediction * math.exp(log_scale), 0.0)
    keep = pred_valid & np.isfinite(metric) & (metric > 0)
    enhance = None
    if aggression is not None:
        metric, enhance = enhance_blend(metric, sensor, aggression)
        keep = metric > 0
    mm = np.clip(np.rint(metric * 1000.0), 0, Z16_MAX).astype(np.uint16)
    mm[~keep] = 0
    fit = {"a": math.exp(log_scale), "b": 0.0, "method": "metric model; bounded smoothed log-scale correction",
           "denseValidFraction": float(np.count_nonzero(keep) / keep.size),
           "sensorObservedFraction": float((np.isfinite(sensor) & (sensor > 0)).mean()),
           "metricMinM": float(metric[keep].min()) if keep.any() else 0.0,
           "metricMaxM": float(metric[keep].max()) if keep.any() else 0.0}
    if enhance is not None:
        fit["enhance"] = enhance
        fit["method"] += f"; Depth Enhance blend aggression {aggression:g}"
    return fit, mm, metric.astype(np.float32)


def _stats(values):
    v = np.asarray(values, dtype=np.float64)
    return {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
            "min": float(v.min()), "max": float(v.max())}


def ground(sample_report_path, prediction_dir, out_dir, aggression=None, metric_bound=METRIC_BOUND,
           metric_smooth=METRIC_SMOOTH_FRAMES):
    sample_report_path = Path(sample_report_path).resolve()
    prediction_dir = Path(prediction_dir).resolve()
    target = Path(out_dir).resolve()
    aggression = check_aggression(aggression)
    if target.exists():
        raise Refusal("grounding output already exists")
    sample_root = sample_report_path.parent
    sample_report = load_json(sample_report_path)
    prediction_report = load_json(prediction_dir / "report.json")
    registration = sample_report.get("registration", {})
    if not registration.get("registered"):
        raise Refusal("sensor registration is not verified; a metric depth topic (LiDAR/D455) "
                      "registered to the colour camera is required to ground the relative depth")
    units = prediction_report.get("units")
    metric_model = units == "metres" and prediction_report.get("isMetric") is True
    if prediction_report.get("representation") != "depth" or not (units == "relative" or metric_model):
        raise Refusal("grounding requires relative or metric axial-depth predictions")
    if not 0 < metric_bound <= 1 or not 0 <= int(metric_smooth) <= 50:
        raise Refusal("metric bound must be in (0, 1] and smoothing 0..50 frames")
    samples = sample_report.get("frames", [])
    predicted = prediction_report.get("frames", [])
    if not samples or not predicted:
        raise Refusal("empty sample or prediction report")
    by_name = {f["name"]: f for f in predicted}
    if not set(by_name).issubset({f["name"] for f in samples}):
        raise Refusal("prediction names do not belong to the sample report")

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.part-", dir=target.parent))
    installed = False
    try:
        (staging / "z16").mkdir()
        frames, skipped, pairs = [], [], []
        for sample in samples:
            name = sample["name"]
            if name not in by_name or not sample.get("depthRegistered"):
                skipped.append({"name": name, "reason": "no prediction or registered sensor depth"})
                continue
            pairs.append(sample)
        correction = None
        if metric_model and pairs:
            # Pass 1: how far is the metric model from the sensor, frame by frame (in frame order)?
            raw = []
            for sample in pairs:
                _, sensor, predicted = validate_pair(sample_report, sample, by_name[sample["name"]], sample_root, prediction_dir)
                raw.append(robust_log_scale(predicted, sensor))
            raw_log = [math.log(s) for s, _, _ in raw]
            smoothed, applied = smooth_bound_scales(raw_log, int(metric_smooth), float(metric_bound))
            clipped = int(np.count_nonzero(np.abs(smoothed) > metric_bound + 1e-12))
            raw_pct = np.abs(np.expm1(np.asarray(raw_log))) * 100
            correction = {"mode": "scale-only, log-space Cauchy IRLS per frame; running median over "
                                  f"+/-{int(metric_smooth)} frames; clipped to +/-{metric_bound:g} log units",
                          "bound": float(metric_bound), "smoothFrames": int(metric_smooth),
                          "rawScale": _stats([s for s, _, _ in raw]),
                          "appliedScale": _stats(np.exp(applied)),
                          "rawCorrectionPct": {"median": float(np.median(raw_pct)), "p90": float(np.percentile(raw_pct, 90))},
                          "logResidualSpread": _stats([m for _, _, m in raw]),
                          "clippedFrames": clipped, "frames": len(pairs),
                          "verdict": ("light" if np.median(raw_pct) <= 5 else "moderate" if np.median(raw_pct) <= 15
                                      else "heavy (the metric model disagrees with the sensor; bound applied)")}
        for index, sample in enumerate(pairs):
            name = sample["name"]
            image_path, sensor, relative = validate_pair(
                sample_report, sample, by_name[name], sample_root, prediction_dir)
            if metric_model:
                fit, mm, _metric = metric_correct_frame(relative, sensor, float(applied[index]), aggression=aggression)
                fit.update(rawScale=raw[index][0], smoothedScale=math.exp(smoothed[index]), groundingPixels=raw[index][1],
                           logResidualSpread=raw[index][2])
            else:
                fit, mm, _metric = ground_frame(relative, sensor, aggression=aggression)
            height, width = mm.shape
            rel = f"z16/{Path(name).stem}.z16"
            mm.astype("<u2").tofile(staging / rel)
            frames.append({
                "name": name,
                "timestamp_ns": sample["timestamp_ns"],
                "sourceSha256": sample["sourceSha256"],
                "sequence": sample.get("sequence"),
                "logTimeNs": sample.get("log_time_ns", sample["timestamp_ns"]),
                "publishTimeNs": sample.get("publish_time_ns", sample["timestamp_ns"]),
                "width": int(width), "height": int(height),
                "z16Path": rel, "encoding": "mono16", "depth_scale_m": DEPTH_SCALE_M,
                "step": int(width) * 2, "fit": fit})
            print(json.dumps({"stage": "grounding", "frame": len(frames), "name": name,
                              "a": fit["a"], "b": fit["b"], "validFraction": fit["denseValidFraction"]}),
                  flush=True)
        if not frames:
            raise Refusal("no registered prediction pairs could be grounded")

        camera = sample_report.get("camera") or prediction_report.get("camera")
        report = {
            "schema": "arachnid.depth-grounded/v1",
            "source": sample_report.get("source"),
            "sampleReport": str(sample_report_path),
            "sampleReportSha256": sha256_file(sample_report_path),
            "predictionReport": str(prediction_dir / "report.json"),
            "predictionReportSha256": sha256_file(prediction_dir / "report.json"),
            "model": {k: prediction_report.get(k) for k in
                      ["model", "modelRepository", "modelRevision", "checkpointSha256", "license",
                       "researchOnly", "isMetric", "units", "focalSource"]},
            "license": prediction_report.get("license"),
            "registration": registration,
            "depthTopic": "/arachnid/depth_grounded",
            "cameraInfoTopic": "/arachnid/depth_grounded/camera_info",
            "encoding": "mono16", "depth_scale_m": DEPTH_SCALE_M, "isBigendian": False,
            "camera": camera,
            "metricCorrection": correction,
            "grounding": {"method": ("metric model: bounded, temporally smoothed scale correction" if metric_model
                                     else "per-frame robust affine on all valid sensor pixels"),
                          "metricAnchor": "recorded sensor depth topic (LiDAR/D455)",
                          "applied": ("metric = model_metres * s (s bounded, smoothed) over the full dense frame" if metric_model
                                      else "metric = relative*a + b over the full dense Depth-Anything frame")
                                     + ("" if aggression is None else
                                        f"; Depth Enhance: sensor-valid pixels lerp(sensor, grounded, {aggression:g}),"
                                        " sensor holes = grounded model depth"),
                          "aggression": aggression},
            "frames": frames, "skipped": skipped,
            "limitations": [
                "The affine scale/shift is fitted per frame; global metric consistency across frames "
                "is only as good as the recorded sensor depth and the per-frame agreement.",
                "Pixels the sensor never observed are extrapolated by the model under the fitted "
                "affine; they are dense predictions, not measured metric depth.",
                "Grounding does not validate poses or reconstruction quality."]}
        (staging / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if target.exists():
            raise Refusal("grounding output appeared during execution")
        staging.rename(target)
        installed = True
        return report
    finally:
        if not installed:
            import shutil
            shutil.rmtree(staging, ignore_errors=True)


def main():
    def stop(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample-report", required=True)
    p.add_argument("--prediction", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--aggression", type=float, default=None,
                   help="Depth Enhance 0..1: 0 keeps sensor depth wherever valid and only fills holes, "
                        "1 trusts the grounded model everywhere. Omit for plain grounding.")
    p.add_argument("--metric-bound", type=float, default=METRIC_BOUND,
                   help="metric models: max |log-scale correction| (0.15 ~ 15 %%)")
    p.add_argument("--metric-smooth", type=int, default=METRIC_SMOOTH_FRAMES,
                   help="metric models: running-median half window over neighbouring frames")
    args = p.parse_args()
    try:
        report = ground(args.sample_report, args.prediction, args.out, aggression=args.aggression,
                        metric_bound=args.metric_bound, metric_smooth=args.metric_smooth)
        print(json.dumps({"stage": "grounding", "status": "complete",
                          "report": str(Path(args.out) / "report.json"),
                          "frames": len(report["frames"]), "skipped": len(report["skipped"])}))
        return 0
    except (Refusal, ValueError, OSError, KeyError) as exc:
        print(f"depth_ground.py: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
