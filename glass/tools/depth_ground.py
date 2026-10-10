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


def ground(sample_report_path, prediction_dir, out_dir, aggression=None):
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
    if prediction_report.get("representation") != "depth" or prediction_report.get("units") != "relative":
        raise Refusal("grounding requires relative axial-depth predictions from Depth Anything")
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
        frames, skipped = [], []
        for sample in samples:
            name = sample["name"]
            if name not in by_name or not sample.get("depthRegistered"):
                skipped.append({"name": name, "reason": "no prediction or registered sensor depth"})
                continue
            image_path, sensor, relative = validate_pair(
                sample_report, sample, by_name[name], sample_root, prediction_dir)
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
                      ["model", "modelRepository", "modelRevision", "checkpointSha256"]},
            "registration": registration,
            "depthTopic": "/arachnid/depth_grounded",
            "cameraInfoTopic": "/arachnid/depth_grounded/camera_info",
            "encoding": "mono16", "depth_scale_m": DEPTH_SCALE_M, "isBigendian": False,
            "camera": camera,
            "grounding": {"method": "per-frame robust affine on all valid sensor pixels",
                          "metricAnchor": "recorded sensor depth topic (LiDAR/D455)",
                          "applied": "metric = relative*a + b over the full dense Depth-Anything frame"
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
    args = p.parse_args()
    try:
        report = ground(args.sample_report, args.prediction, args.out, aggression=args.aggression)
        print(json.dumps({"stage": "grounding", "status": "complete",
                          "report": str(Path(args.out) / "report.json"),
                          "frames": len(report["frames"]), "skipped": len(report["skipped"])}))
        return 0
    except (Refusal, ValueError, OSError, KeyError) as exc:
        print(f"depth_ground.py: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
