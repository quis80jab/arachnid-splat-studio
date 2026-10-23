#!/usr/bin/env python3
"""Compare relative predicted depth with calibrated, synchronized D455 samples.

CLI: --sample-report FILE --prediction DIR --out NEW_DIR
No model inference, training, upload, completion sentinel, or hole accuracy claim.
Outputs are diagnostic evidence; fitting an affine does not validate poses/mesh.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw


class Refusal(ValueError):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def contained(root, rel):
    if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
        raise Refusal("artifact path must be relative")
    target = (root / rel).resolve(strict=True)
    if not target.is_relative_to(root.resolve()) or not target.is_file():
        raise Refusal("artifact escapes its report directory")
    return target


def spatial_holdout(shape, block_size=16):
    """One in seven spatial tiles held out; no sample from test enters fit."""
    y, x = np.indices(shape)
    test = ((x // block_size * 3 + y // block_size * 5) % 7) == 0
    return ~test, test


def metrics(predicted, target):
    x, y = np.asarray(predicted, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if x.size == 0:
        return {"pixels": 0, "rmseM": None, "absRel": None, "maeM": None,
                "medianAbsErrorM": None, "delta1": None}
    err = x-y
    ratio = np.maximum(x/y, y/np.maximum(x, 1e-12))
    return {"pixels": int(x.size), "rmseM": float(np.sqrt(np.mean(err*err))),
            "absRel": float(np.mean(np.abs(err)/y)), "maeM": float(np.mean(np.abs(err))),
            "medianAbsErrorM": float(np.median(np.abs(err))),
            "delta1": float(np.mean((x > 0) & (ratio < 1.25)))}


def robust_affine(x, y, min_pixels=256):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.size < min_pixels or y.shape != x.shape:
        raise Refusal("insufficient independent training pixels for affine fit")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise Refusal("nonfinite affine training samples")
    if np.std(x) < 1e-8 or np.std(y) < 1e-8:
        raise Refusal("degenerate depth variation cannot establish scale")
    weights = np.ones_like(x)
    a, b = 0.0, 0.0
    for iteration in range(25):
        sw = weights.sum()
        if sw < min_pixels/2:
            raise Refusal("too few robust affine inliers")
        mx, my = np.sum(weights*x)/sw, np.sum(weights*y)/sw
        vx = np.sum(weights*(x-mx)**2)
        if vx < 1e-12:
            raise Refusal("affine design is singular")
        new_a = np.sum(weights*(x-mx)*(y-my))/vx
        new_b = my-new_a*mx
        residual = new_a*x+new_b-y
        median = np.median(residual)
        sigma = max(1.4826*np.median(np.abs(residual-median)), 0.005)
        # Huber influence retains all pixels while reducing large sensor outliers.
        weights = np.minimum(1.0, 1.345*sigma/np.maximum(np.abs(residual), 1e-12))
        converged = abs(new_a-a)+abs(new_b-b) < 1e-9
        a, b = float(new_a), float(new_b)
        if converged:
            break
    if not math.isfinite(a) or not math.isfinite(b) or a <= 0:
        raise Refusal("nonpositive affine scale: relative depth does not agree with sensor Z")
    sw = weights.sum()
    mx, my = np.sum(weights*x)/sw, np.sum(weights*y)/sw
    cov = np.sum(weights*(x-mx)*(y-my))
    denom = np.sqrt(np.sum(weights*(x-mx)**2)*np.sum(weights*(y-my)**2))
    correlation = float(cov/denom) if denom else 0.0
    robust_rmse = float(np.sqrt(np.sum(weights*(a*x+b-y)**2)/sw))
    nonpositive = float(np.mean(a*x+b <= 0))
    return {"a": a, "b": b, "method": "Huber IRLS, train tiles only", "iterations": iteration+1,
            "trainingPixels": int(x.size), "weightedCorrelation": correlation,
            "weightedTrainingRmseM": robust_rmse,
            "nonpositiveTrainingFraction": nonpositive, "state": "estimated"}


def validate_pair(sample_report, sample, prediction, sample_root, prediction_root):
    registration = sample_report.get("registration", {})
    # "Shared Capture Stamps": colour resampled onto the depth grid at capture (iPad ARKit bags) — every
    # paired colour/depth frame carries the IDENTICAL header stamp (rig_bag_sample.mjs verifies it).
    if not registration.get("registered") or registration.get("clockDomain") not in ("Global Time", "System Time", "Shared Capture Stamps"):
        raise Refusal("sensor registration/common capture clock is not verified")
    if not sample.get("depthRegistered") or not sample.get("sensorDepth"):
        raise Refusal("sample has no registered sensor depth")
    if sample.get("name") != prediction.get("name"):
        raise Refusal("image names do not match")
    t = sample.get("timestamp_ns")
    if not isinstance(t, str) or not t.isdigit() or t != sample.get("color", {}).get("timestampNs"):
        raise Refusal("missing or mismatched exact color timestamp")
    if prediction.get("timestamp_ns") is not None and prediction["timestamp_ns"] != t:
        raise Refusal("prediction timestamp differs from input frame")
    d = sample.get("depth", {})
    try:
        delta = int(d["timestampNs"])-int(t)
        max_delta = round(registration["maxDeltaMs"]*1e6)
        if abs(delta) > max_delta or str(delta) != d.get("deltaNs"):
            raise Refusal("sensor timestamp registration differs from declared tolerance")
    except (KeyError, TypeError, ValueError) as exc:
        raise Refusal("invalid sensor timestamp registration") from exc
    image_path = contained(sample_root, sample["image"])
    actual_hash = sha256_file(image_path)
    if not sample.get("sourceSha256") or sample["sourceSha256"] != actual_hash or prediction.get("sourceSha256") != actual_hash:
        raise Refusal("sourceSha256 mismatch: prediction does not belong to this exact image")
    sensor_file = contained(sample_root, sample["sensorDepth"])
    h, w = sample.get("sensorShape", [0, 0])
    if not isinstance(h, int) or not isinstance(w, int) or not 0 < h*w <= 32000000:
        raise Refusal("invalid sensor depth shape")
    if sensor_file.stat().st_size != h*w*4:
        raise Refusal("truncated registered sensor float32")
    sensor = np.fromfile(sensor_file, dtype="<f4").reshape(h, w)
    relative = np.load(contained(prediction_root, prediction["rawDepthPath"]), allow_pickle=False)
    if relative.shape != sensor.shape or (prediction.get("height"), prediction.get("width")) != sensor.shape:
        raise Refusal("prediction and registered sensor resolutions differ")
    with Image.open(image_path) as im:
        if im.size != (w, h):
            raise Refusal("image and registered sensor resolutions differ")
    return image_path, sensor, np.asarray(relative, dtype=np.float32)


def evaluate_frame(relative, sensor):
    sensor_valid = np.isfinite(sensor) & (sensor > 0)
    pred_valid = np.isfinite(relative) & (relative > 0)
    observed = sensor_valid & pred_valid
    train_tiles, test_tiles = spatial_holdout(sensor.shape)
    train, test = observed & train_tiles, observed & test_tiles
    if np.count_nonzero(test) < 128:
        raise Refusal("too few sensor-observed held-out pixels")
    affine = robust_affine(relative[train], sensor[train])
    aligned = relative*affine["a"]+affine["b"]
    aligned[~pred_valid] = 0
    scale_only = float(np.median(sensor[train]/relative[train]))
    raw = metrics(relative[test], sensor[test])
    raw["unitsWarning"] = "Raw relative values versus metres: numerical diagnostic only, not metric accuracy."
    after = metrics(aligned[test], sensor[test])
    bands = []
    for label, lower, upper in [("under-3m", 0, 3), ("3-to-8m", 3, 8), ("8m-and-over", 8, None)]:
        selected = test & (sensor >= lower)
        if upper is not None:
            selected &= sensor < upper
        bands.append({"band": label, "minM": lower, "maxM": upper,
                      **metrics(aligned[selected], sensor[selected])})
    return {"fit": affine, "comparisonState": "measured", "qualityVerdict": "not-assessed",
            "split": {"trainingPixels": int(train.sum()), "heldoutPixels": int(test.sum()),
                      "rule": "16x16 tiles; (tileX*3 + tileY*5) % 7 == 0 held out"},
            "validity": {"pixels": int(sensor.size), "sensorObserved": int(sensor_valid.sum()),
                         "sensorObservedFraction": float(sensor_valid.mean()),
                         "predictionValid": int(pred_valid.sum()), "predictionValidFraction": float(pred_valid.mean()),
                         "jointValid": int(observed.sum()), "unobservedBySensor": int((~sensor_valid).sum()),
                         "sensorMinM": float(sensor[sensor_valid].min()), "sensorMaxM": float(sensor[sensor_valid].max()),
                         "alignedNonpositiveFractionOnObserved": float(np.mean(aligned[observed] <= 0))},
            "heldout": {"rawUnalignedDiagnostic": raw,
                        "scaleOnly": {"scale": scale_only, **metrics(relative[test]*scale_only, sensor[test])},
                        "affineAligned": after, "bySensorZ": bands},
            "unobservedRegions": {"evaluated": False, "reason": "D455 has no measurements there; prediction density is not accuracy evidence"}}, aligned


def colorize(values, maximum, valid=None):
    v = np.asarray(values)
    valid = (np.isfinite(v) & (v > 0)) if valid is None else valid
    t = np.clip(np.nan_to_num(v/maximum), 0, 1)
    stops = np.array([[31, 22, 87], [37, 83, 164], [29, 153, 162], [148, 208, 69], [255, 218, 80]], dtype=float)
    a = np.minimum((t*4).astype(int), 3)
    f = (t*4-a)[..., None]
    out = (stops[a]*(1-f)+stops[a+1]*f).astype(np.uint8)
    out[~valid] = 0
    return Image.fromarray(out)


def contact_sheet(rows, target):
    width, image_h, head, row_h = 280, 158, 78, 204
    sheet = Image.new("RGB", (width*5, head+len(rows)*row_h+54), "#151b24")
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 8), "Rig Orin: sensor-observed depth agreement (not a reconstruction quality gate)", fill="white")
    for i, label in enumerate(["COLOR / exact source", "D455 registered Z / 0-8m", "DA3 relative / own p99", "Affine diagnostic Z / 0-8m", "Abs. error / 0-1m, observed"]):
        draw.text((i*width+10, 41), label, fill="#cdd7e4")
    for i, row in enumerate(rows):
        y = head+i*row_h
        sensor, relative, aligned = row["sensor"], row["relative"], row["aligned"]
        valid = np.isfinite(sensor) & (sensor > 0) & np.isfinite(relative) & (relative > 0)
        images = [Image.open(row["image"]).convert("RGB"), colorize(sensor, 8),
                  colorize(relative, max(float(np.percentile(relative[relative > 0], 99)), 1e-6)),
                  colorize(aligned, 8), colorize(np.abs(aligned-sensor), 1, valid)]
        for j, im in enumerate(images):
            sheet.paste(im.resize((width-12, image_h), Image.Resampling.NEAREST if j else Image.Resampling.LANCZOS), (j*width+6, y))
        result = row["result"]
        score = result["heldout"]["affineAligned"]
        draw.text((12, y+image_h+7), f'{row["name"]}  dt={row["deltaMs"]:.4f}ms  heldout RMSE={score["rmseM"]:.3f}m  AbsRel={score["absRel"]:.3f}  delta1={score["delta1"]:.3f}  MEASURED', fill="#cdd7e4")
    draw.text((12, sheet.height-37), "Black = no measurement/invalid. Color scales clip for viewing only; metrics use every valid held-out measurement.", fill="#abb9c9")
    draw.text((12, sheet.height-20), "Affine fitted on disjoint tiles. Sensor outliers, projection holes, temporal motion and per-frame scale remain limitations.", fill="#abb9c9")
    sheet.save(target)


def compare(sample_report_path, prediction_dir, out_dir):
    sample_report_path, prediction_dir, target = Path(sample_report_path).resolve(), Path(prediction_dir).resolve(), Path(out_dir).resolve()
    if target.exists():
        raise Refusal("comparison output already exists")
    sample_root = sample_report_path.parent
    sample_report, prediction_report = load_json(sample_report_path), load_json(prediction_dir/"report.json")
    if not sample_report.get("registration", {}).get("registered"):
        raise Refusal("sensor registration is not verified")
    if prediction_report.get("representation") != "depth" or prediction_report.get("units") != "relative":
        raise Refusal("this comparator requires relative axial-depth predictions")
    samples = sample_report.get("frames", [])
    predicted = prediction_report.get("frames", [])
    if not samples or not predicted or len({f["name"] for f in samples}) != len(samples) or len({f["name"] for f in predicted}) != len(predicted):
        raise Refusal("empty or duplicate image identities")
    by_name = {f["name"]: f for f in predicted}
    if not set(by_name).issubset({f["name"] for f in samples}):
        raise Refusal("prediction names do not belong to sample report")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.part-", dir=target.parent))
    installed = False
    try:
        rows, frames, skipped = [], [], []
        (staging/"diagnostic-affine").mkdir()
        for sample in samples:
            name = sample["name"]
            if name not in by_name or not sample.get("depthRegistered"):
                skipped.append({"name": name, "reason": "no prediction or synchronized registered sensor frame"})
                continue
            image, sensor, relative = validate_pair(sample_report, sample, by_name[name], sample_root, prediction_dir)
            result, aligned = evaluate_frame(relative, sensor)
            rel = f"diagnostic-affine/{Path(name).stem}.npy"
            np.save(staging/rel, aligned, allow_pickle=False)
            result.update(name=name, timestamp_ns=sample["timestamp_ns"], sourceSha256=sample["sourceSha256"],
                          deltaMs=sample["depth"]["deltaMs"], rawSensorSaturated=sample.get("rawSaturated"),
                          rawSensorValid=sample.get("rawValid"),
                          rawSensorPixels=sample.get("depth", {}).get("width", 0)*sample.get("depth", {}).get("height", 0),
                          sensorPngClipped=sample.get("pngClipped"), diagnosticAffinePath=rel)
            frames.append(result)
            rows.append(dict(name=name, image=image, sensor=sensor, relative=relative, aligned=aligned,
                             result=result, deltaMs=sample["depth"]["deltaMs"]))
            print(json.dumps({"stage": "comparison", "frame": len(frames), "name": name,
                              "rmseM": result["heldout"]["affineAligned"]["rmseM"]}), flush=True)
        if not frames:
            raise Refusal("no registered prediction pairs can be compared")
        contact_sheet(rows, staging/"comparison.png")
        n = sum(f["heldout"]["affineAligned"]["pixels"] for f in frames)
        aggregate = {"frames": len(frames), "heldoutPixels": n,
                     "rmseM": math.sqrt(sum(f["heldout"]["affineAligned"]["rmseM"]**2*f["heldout"]["affineAligned"]["pixels"] for f in frames)/n),
                     "absRel": sum(f["heldout"]["affineAligned"]["absRel"]*f["heldout"]["affineAligned"]["pixels"] for f in frames)/n,
                     "delta1": sum(f["heldout"]["affineAligned"]["delta1"]*f["heldout"]["affineAligned"]["pixels"] for f in frames)/n}
        aggregate["bySensorZ"] = []
        for label, lower, upper in [("under-3m", 0, 3), ("3-to-8m", 3, 8), ("8m-and-over", 8, None)]:
            predictions, sensors = [], []
            for row in rows:
                sensor, relative = row["sensor"], row["relative"]
                selected = spatial_holdout(sensor.shape)[1] & np.isfinite(sensor) & (sensor > 0) & np.isfinite(relative) & (relative > 0) & (sensor >= lower)
                if upper is not None:
                    selected &= sensor < upper
                predictions.append(row["aligned"][selected])
                sensors.append(sensor[selected])
            aggregate["bySensorZ"].append({"band": label, "minM": lower, "maxM": upper,
                **metrics(np.concatenate(predictions), np.concatenate(sensors))})
        report = {"schema": "arachnid.depth-comparison/v1", "source": sample_report["source"],
                  "sampleReport": str(sample_report_path), "sampleReportSha256": sha256_file(sample_report_path),
                  "predictionReport": str(prediction_dir/"report.json"), "predictionReportSha256": sha256_file(prediction_dir/"report.json"),
                  "model": {k: prediction_report.get(k) for k in ["model", "modelRepository", "modelRevision", "checkpointSha256"]},
                  "registration": sample_report["registration"], "comparisonState": "measured", "qualityVerdict": "not-assessed", "aggregate": aggregate, "frames": frames, "skipped": skipped,
                  "contactSheet": "comparison.png", "metricScaleVerified": False, "reconstructionImproved": None,
                  "limitations": ["Agreement is measured against recorded D455 depth, not independent ground truth.",
                                  "Per-frame affine alignment is fitted using disjoint 16x16 tiles; it does not establish globally consistent scale.",
                                  "Raw unaligned diagnostics mix relative units and metres, so their numerical improvement is not an accuracy gain.",
                                  "All valid held-out sensor pixels contribute, including sensor outliers. Missing sensor regions are not evaluated.",
                                  "Independent neighboring tiles are spatially held out, not independent captures; this is a smoke evaluation.",
                                  "Color-camera center projection is sparse and uses no hole filling. It is not a claim of exact SDK rs.align rasterization parity.",
                                  "sensorObservedFraction is coverage after sparse projection; it is not the native sensor valid-pixel fraction.",
                                  "diagnostic-affine files must not be installed as accepted training/metric poses depth."]}
        (staging/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        if target.exists():
            raise Refusal("comparison output appeared during execution")
        staging.rename(target)
        installed = True
        return report
    finally:
        if not installed:
            shutil.rmtree(staging, ignore_errors=True)


def main():
    def stop(signum, _frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample-report", required=True)
    p.add_argument("--prediction", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    try:
        r = compare(args.sample_report, args.prediction, args.out)
        print(json.dumps({"stage": "comparison", "status": "complete", "report": str(Path(args.out)/"report.json"), **r["aggregate"]}))
        return 0
    except (Refusal, ValueError, OSError, KeyError) as exc:
        print(f"compare_depth.py: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
