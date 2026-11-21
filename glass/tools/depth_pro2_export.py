#!/usr/bin/env python3
"""Pinned Apple Depth Pro 2 metric-depth producer (runs in ~/.venvs/depthpro2).

RESEARCH USE ONLY. The weights are under the Apple Machine Learning Research Model license:
non-commercial scientific research and academic development. This tool refuses to load them
without --acknowledge-research-only (the Studio passes it only after the workspace's explicit
acknowledgement), and every report it writes carries license = apple-amlr-research-only.

Output contract = depth_anything_export.py (report.json + depth/raw/preview per frame,
arachnid.depth-producer/v1) with units = metres. Focal length: the recorded CameraInfo fx
(scaled to the frames passed) when --camera-json is given, else the pinned Depth Pro 2 focal
estimator; the report records which one was used and the estimate either way when available.

--video processes the frames in order as one clip with model.infer_video (overlapping windows,
one focal length for the clip) for temporally consistent depth; otherwise each frame is
inferred on its own.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import time

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import depth_models  # noqa: E402
from depth_anything_export import (Cancelled, Refusal, choose_images, progress, read_camera,  # noqa: E402
                                   sha256_file, write_frame)

FAMILY = "depthpro2"
MODELS = depth_models.models_for(FAMILY)
FOCAL_ID = "depthpro2-focal"
DEFAULT_PYTHON = Path.home() / ".venvs/depthpro2/bin/python"


def _refuse(error):
    return Refusal(str(error))


def snapshot_for(repo_id, revision, offline, download=None):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    download = download or snapshot_download
    options = dict(revision=revision, allow_patterns=["config.json", "model.safetensors", "README.md", "LICENSE"])
    try:
        snapshot = Path(download(repo_id, **options, local_files_only=True))
    except LocalEntryNotFoundError:
        snapshot = None
    if snapshot is not None and (snapshot / "model.safetensors").is_file():
        return snapshot
    if offline:
        raise Refusal(f"Pinned {repo_id}@{revision} model.safetensors is not cached; offline inference cannot download it")
    snapshot = Path(download(repo_id, **options, local_files_only=False))
    if not (snapshot / "model.safetensors").is_file():
        raise Refusal(f"Pinned {repo_id}@{revision} snapshot has no model.safetensors")
    return snapshot


def resolve_device(torch, device):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise Refusal("CUDA requested but unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise Refusal("MPS requested but unavailable")
    return device


def load_model(args, *, need_focal_estimator=True):
    """Pinned + sha-verified Depth Pro 2 (and, when cached or needed, its focal estimator)."""
    try:
        depth_models.require_research_ack(args.model, args.acknowledge_research_only)
        entry = depth_models.profile(args.model, FAMILY)
    except depth_models.ProfileRefusal as error:
        raise _refuse(error) from error
    try:
        import torch
        from safetensors.torch import load_file
        from depth_pro_2 import DepthPro2
        from depth_pro_2.model import to_normalized_tensor
        from depth_pro_2.network.fov import FOVEstimator
    except ModuleNotFoundError as error:
        raise Refusal(f"Depth Pro 2 dependency {error.name!r} is missing from {sys.executable}; use "
                      f"SPLAT_STUDIO_DEPTH_PRO2_PYTHON={DEFAULT_PYTHON} (tools/requirements-depthpro2.txt)") from error
    device = resolve_device(torch, args.device)
    precision = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.precision]
    if device == "cpu" and precision != torch.float32:
        precision = torch.float32  # upstream: bf16 autocast on the CPU is much slower
    torch.set_num_threads(args.threads)
    pin = entry["provenance"]
    progress("model", message=f"Loading pinned {args.model} checkpoint (research use only)", model=args.model, device=device)
    snapshot = snapshot_for(pin["modelRepository"], pin["modelRevision"], args.offline)
    try:
        depth_models.verify_checkpoint(snapshot / "model.safetensors", pin)
    except depth_models.ProfileRefusal as error:
        raise _refuse(error) from error
    model = DepthPro2.from_pretrained(str(snapshot), precision=precision)
    focal = None
    fpin = depth_models.FOCAL_ESTIMATORS[FOCAL_ID]["provenance"]
    try:
        fsnap = snapshot_for(fpin["modelRepository"], fpin["modelRevision"], True)
    except Refusal:
        fsnap = None
        if need_focal_estimator:
            fsnap = snapshot_for(fpin["modelRepository"], fpin["modelRevision"], args.offline)
    if fsnap is not None:
        try:
            depth_models.verify_checkpoint(fsnap / "model.safetensors", fpin)
        except depth_models.ProfileRefusal as error:
            raise _refuse(error) from error
        model.fov = FOVEstimator(precision)
        model.fov.load_state_dict(load_file(str(fsnap / "model.safetensors")), strict=True)
        focal = dict(fpin, model=FOCAL_ID)
    model = model.to(device).eval()
    transform = lambda image: to_normalized_tensor(image, torch.device(device))  # noqa: E731
    import depth_pro_2
    runtime = {"python": sys.version.split()[0], "executable": sys.executable, "torch": torch.__version__,
               "numpy": np.__version__, "device": device, "precision": str(precision).replace("torch.", ""),
               "package": getattr(depth_pro_2, "__version__", "0.1"),
               "checkpointPath": str(snapshot / "model.safetensors"), "checkpointSha256": pin["checkpointSha256"],
               "focalEstimator": focal}
    return model, transform, runtime


def scaled_rgb(path, max_side):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    width, height = rgb.size
    scale = 1.0
    if max_side and max(width, height) > max_side:
        scale = max_side / max(width, height)
        rgb = rgb.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.BICUBIC)
    return np.array(rgb, dtype=np.uint8), scale


def run(args, model_loader=load_model):
    try:
        depth_models.require_research_ack(args.model, args.acknowledge_research_only)
        entry = depth_models.profile(args.model, FAMILY)
    except depth_models.ProfileRefusal as error:
        raise _refuse(error) from error
    images = choose_images(args.images, args.max_frames)
    if args.window < 2 or args.window > 32 or not 0 <= args.overlap < args.window:
        raise Refusal("--window must be 2..32 and --overlap 0..window-1")
    if args.max_side and not 128 <= args.max_side <= 4096:
        raise Refusal("--max-side must be 0 (native) or 128..4096")
    camera = read_camera(args.camera_json)
    target = Path(args.out).expanduser().absolute()
    if target.exists() or target.is_symlink():
        raise Refusal("--out already exists; choose a new staging directory")
    sizes = set()
    for image in images:
        with Image.open(image) as rgb:
            rgb.verify()
        with Image.open(image) as rgb:
            sizes.add(rgb.size)
    if len(sizes) != 1:
        raise Refusal("mixed image dimensions: export one camera/dimension group per job")
    (width, height), = sizes
    hashes = {p.name: sha256_file(p) for p in images}
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.part-", dir=target.parent))
    start = time.monotonic()
    try:
        progress("depth", completed=0, total=len(images), message="Source images validated")
        with contextlib.redirect_stdout(sys.stderr):
            model, transform, runtime = model_loader(args, need_focal_estimator=camera is None)
        import torch

        _, scale = scaled_rgb(images[0], args.max_side)
        proc_w, proc_h = round(width * scale), round(height * scale)
        camera_fx = None
        if camera is not None:
            try:
                camera_fx = depth_models.camera_focal(camera, proc_w, proc_h)[0]
            except depth_models.ProfileRefusal as error:
                raise _refuse(error) from error
        focal_source = "camera_info" if camera_fx is not None else "depthpro2-focal-estimator"
        if camera_fx is None and model.fov is None:
            raise Refusal("no CameraInfo focal and the pinned Depth Pro 2 focal estimator is not available")
        frames, windows, focals_used, estimates = [], [], [], []

        def frame_tensors():
            for path in images:
                rgb, _ = scaled_rgb(path, args.max_side)
                yield transform(rgb)

        def emit(index, prediction, seconds):
            path = images[index]
            depth = prediction["depth"]
            if depth is None:
                raise Refusal("Depth Pro 2 returned no metric depth (no focal length)")
            depth = depth.float().cpu().numpy()
            used = float(prediction["focallength_px"])
            focals_used.append(used)
            if sha256_file(path) != hashes[path.name]:
                raise Refusal(f"source image changed during inference: {path.name}")
            row = write_frame(staging, path, depth, None, len(windows) - 1 if windows else 0, hashes[path.name], "metres")
            row.update(focalPx=used, focalPxAtSource=used / scale, inferenceSeconds=seconds)
            if row["validFraction"] < args.min_valid_fraction:
                raise Refusal(f"insufficient valid depth for {path.name}: {row['validFraction']:.3f}")
            frames.append(row)
            progress("export", completed=len(frames), total=len(images), name=path.name,
                     validFraction=row["validFraction"], message="Depth verified from disk")

        with contextlib.redirect_stdout(sys.stderr), torch.inference_mode():
            # Diagnostic focal estimate even when CameraInfo is used: how far the estimator is from calibration.
            if model.fov is not None:
                head = torch.stack([t for _, t in zip(range(min(args.window, len(images))), frame_tensors())])
                estimates.append(float(model.fov.focal_length_px(head)))
                del head
            if args.video and len(images) > 1:
                windows.append({"index": 0, "names": [p.name for p in images], "mode": "infer_video",
                                "window": args.window, "overlap": args.overlap})
                begin = last = time.monotonic()
                for index, prediction in enumerate(model.infer_video(frame_tensors(), window=args.window,
                                                                     overlap=args.overlap, f_px=camera_fx)):
                    now = time.monotonic()
                    progress("inference", completed=index, total=len(images), message="Depth Pro 2 video windows")
                    emit(index, prediction, now - last)
                    last = time.monotonic()
                windows[0]["inferenceSeconds"] = time.monotonic() - begin
            else:
                for index, tensor in enumerate(frame_tensors()):
                    windows.append({"index": index, "names": [images[index].name], "mode": "infer"})
                    progress("inference", completed=index, total=len(images), message="Depth Pro 2 per frame")
                    begin = time.monotonic()
                    prediction = model.infer(tensor, f_px=camera_fx)
                    if runtime["device"] == "mps":
                        torch.mps.synchronize()
                    seconds = time.monotonic() - begin
                    windows[-1]["inferenceSeconds"] = seconds
                    emit(index, prediction, seconds)
            if len(frames) != len(images):
                raise Refusal("Depth Pro 2 returned a different number of frames than images")
        if any(sha256_file(p) != hashes[p.name] for p in images):
            raise Refusal("source image changed before output installation")
        pin = entry["provenance"]
        fpin = runtime.get("focalEstimator")
        report = {"schema": "arachnid.depth-producer/v1", "model": args.model, **pin,
                  "representation": "depth", "units": "metres", "isMetric": True,
                  "researchOnly": True, "licenseNotice": depth_models.RESEARCH_NOTICE,
                  "focalSource": focal_source,
                  "focal": {"source": focal_source, "cameraFxPx": camera_fx, "usedPx": float(np.median(focals_used)),
                            "estimatorPx": estimates[0] if estimates else None,
                            "estimatorVsCamera": (estimates[0] / camera_fx - 1) if estimates and camera_fx else None,
                            "grid": [proc_w, proc_h],
                            "estimator": fpin if focal_source != "camera_info" or estimates else None},
                  "lichtfeldDepthMode": "ssi-depth", "runtime": runtime,
                  "imagesDirectory": str(Path(args.images).expanduser().resolve()),
                  "selection": "sorted-prefix" if args.max_frames else "all-sorted",
                  "settings": {"maxFrames": args.max_frames, "mode": "video" if args.video else "image",
                               "window": args.window, "overlap": args.overlap, "maxSide": args.max_side,
                               "precision": runtime["precision"], "minValidFraction": args.min_valid_fraction},
                  "frames": frames, "windows": windows, "elapsedSeconds": time.monotonic() - start,
                  "secondsPerFrame": sum(f["inferenceSeconds"] for f in frames) / len(frames),
                  "quality": {"verdict": "prediction-produced", "metricScaleVerified": False,
                              "sensorAlignmentVerified": False, "reconstructionImproved": None,
                              "minValidFraction": min(f["validFraction"] for f in frames),
                              "warnings": [depth_models.RESEARCH_NOTICE,
                                           "Metric depth is a monocular estimate; depth scales with the focal length used.",
                                           "Infinitely far pixels (sky) are invalid (0)."]}}
        (staging / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if target.exists() or target.is_symlink():
            raise Refusal("output appeared during inference; refusing replacement")
        staging.rename(target)
        progress("depth", "complete", completed=len(frames), total=len(images), report=str(target / "report.json"),
                 elapsedSeconds=report["elapsedSeconds"], message="Depth Pro 2 metric depth exported (research use only)")
        return report
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def probe(args):
    with contextlib.redirect_stdout(sys.stderr):
        model, _, runtime = load_model(args, need_focal_estimator=False)
    del model
    pin = depth_models.profile(args.model, FAMILY)["provenance"]
    return {"stage": "runtime", "status": "complete", "ready": True, "model": args.model, **pin,
            "units": "metres", "isMetric": True, "researchOnly": True, "runtime": runtime,
            "check": "checkpoint-loaded", "inferenceVerified": False}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images")
    p.add_argument("--out")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--model", choices=MODELS, required=True, help="no default: research-only weights are never chosen silently")
    p.add_argument("--acknowledge-research-only", action="store_true",
                   help="the workspace acknowledged: " + depth_models.RESEARCH_NOTICE)
    p.add_argument("--camera-json", help="recorded CameraInfo or a sample report with .camera (fx used as f_px)")
    p.add_argument("--video", action="store_true", help="frames are ordered: infer_video windows for temporal consistency")
    p.add_argument("--window", type=int, default=8)
    p.add_argument("--overlap", type=int, default=2)
    p.add_argument("--max-frames", type=int, default=0, help="0 processes all images")
    p.add_argument("--max-side", type=int, default=0, help="0 = native resolution; else downscale the long side")
    p.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--min-valid-fraction", type=float, default=0.5)
    p.add_argument("--offline", action="store_true")
    return p


def main():
    p = parser()
    args = p.parse_args()
    if not args.probe and (not args.images or not args.out):
        p.error("--images and --out are required unless --probe is used")

    def cancel(signum, _frame):
        raise Cancelled(signum)
    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        if args.probe:
            print(json.dumps(probe(args), allow_nan=False), flush=True)
        else:
            run(args)
        return 0
    except Cancelled as error:
        progress("depth", "cancelled", message=f"Signal {error.signum}; incomplete staging removed")
        return 128 + error.signum
    except Exception as error:
        print(f"depth_pro2_export.py: {type(error).__name__}: {error}", file=sys.stderr)
        progress("runtime" if args.probe else "depth", "failed", message=str(error))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
