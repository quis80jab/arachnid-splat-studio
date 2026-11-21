#!/usr/bin/env python3
"""Pinned DA3 depth producer; see depth_anything_contract.md.

Relative profiles (da3-small/base, da3mono-large) make no metric claim. The metric profile
(da3metric-large) converts the network output to metres with focal_px * net / 300, using the
recorded CameraInfo focal scaled to the network grid (--camera-json); it refuses without one.
Every checkpoint is verified against its pinned sha256 before it loads (depth_models.py).
Native float predictions and explicit PNG decoding affines are kept separate from metric
poses/depth trees.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import shlex
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import depth_models  # noqa: E402  (stdlib-only pinned profile registry)

CODE_REPOSITORY = "https://github.com/ByteDance-Seed/Depth-Anything-3"
CODE_REVISION = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
MODEL_REPOSITORY = "depth-anything/DA3-SMALL"
MODEL_REVISION = "e08cab65ca0ec38e7826075418411ab90cab4da3"
# Apache-2.0 DA3 profiles only (DA3-LARGE/GIANT are CC BY-NC and are not offered).
# da3-small, da3-base, da3mono-large (relative) and da3metric-large (metric); pins live in
# depth_model_profiles.json, shared with depth-pipeline.mjs.
MODELS = depth_models.models_for("da3")
assert MODELS["da3-small"] == (MODEL_REPOSITORY, MODEL_REVISION)


def is_metric_model(model):
    return bool(depth_models.profile(model, "da3")["metric"])


def read_camera(path):
    """A recorded CameraInfo dict, or a sample report ({"camera": {...}}) carrying one."""
    if not path:
        return None
    data = json.loads(Path(path).expanduser().read_text())
    camera = data.get("camera") if isinstance(data, dict) and "camera" in data else data
    if not isinstance(camera, dict):
        raise Refusal(f"--camera-json has no camera object: {path}")
    return camera


def metric_from_network(model, net_depth, camera):
    """da3metric-large: metres = focal_px * net / 300, focal at the network output grid.

    Returns (depth_m, conversion). Relative profiles return the input unchanged and None."""
    if not is_metric_model(model):
        return net_depth, None
    net = np.asarray(net_depth, dtype=np.float32)
    if net.ndim != 2:
        raise Refusal("metric conversion needs one HxW network output")
    if camera is None:
        raise Refusal(f"{model} produces metric depth only with the recording's CameraInfo focal length; "
                      "this topic has no camera_info (pass --camera-json)")
    try:
        fx, fy = depth_models.camera_focal(camera, net.shape[1], net.shape[0])
    except depth_models.ProfileRefusal as error:
        raise Refusal(str(error)) from error
    focal = (fx + fy) / 2
    depth = depth_models.da3_metric_depth(net, focal).astype(np.float32)
    return depth, {"formula": "metric_depth_m = focal_px * net_output / 300", "canonicalFocalPx": 300.0,
                   "focalPx": focal, "focalGrid": [int(net.shape[1]), int(net.shape[0])],
                   "focalSource": "camera_info", "cameraFx": float(camera.get("fx") or camera["K"][0]),
                   "cameraFy": float(camera.get("fy") or camera["K"][4]),
                   "cameraWidth": camera.get("width"), "cameraHeight": camera.get("height")}
# Pinned model.safetensors sha256 per profile (depth_model_profiles.json). The loader refuses any other
# checkpoint, locally and on the Run-on-max host.
CHECKPOINT_SHA256 = {k: depth_models.profile(k, "da3")["provenance"]["checkpointSha256"] for k in MODELS}
# A source tree without .git (the Run-on-max host has no git) carries this manifest, written by the
# Studio from a clean checkout at CODE_REVISION: every tracked file under src/ with its sha256.
SOURCE_MANIFEST = "ARACHNID-SOURCE.json"


class Refusal(ValueError):
    pass


class Cancelled(BaseException):
    def __init__(self, signum):
        self.signum = signum


def progress(stage, status="running", **fields):
    print(json.dumps({"stage": stage, "status": status, **fields}, allow_nan=False), flush=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def choose_images(directory, max_frames=0):
    root = Path(directory).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise Refusal("--images must name a directory")
    if max_frames < 0:
        raise Refusal("--max-frames must be nonnegative; 0 means all images")
    images = sorted((p for p in root.iterdir() if p.is_file() and
                     p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.name.startswith(".")),
                    key=lambda p: p.name)
    if not images:
        raise Refusal("no JPG/JPEG/PNG images found")
    names = set()
    for image in images:
        # Case-folded stems prevent PNG collisions on case-insensitive macOS.
        stem = image.stem.casefold()
        if stem in names:
            raise Refusal(f"duplicate image stem would overwrite output: {image.name}")
        names.add(stem)
    return images[:max_frames] if max_frames else images


def measure_depth(depth):
    a = np.asarray(depth, dtype=np.float32)
    if a.ndim != 2 or not a.size:
        raise Refusal("depth prediction must be a nonempty HxW array")
    valid = np.isfinite(a) & (a > 0)
    values = a[valid]
    return {"validFraction": float(valid.mean()), "validPixels": int(valid.sum()),
            "pixels": int(a.size), "nonfinitePixels": int((~np.isfinite(a)).sum()),
            "nonpositivePixels": int((np.isfinite(a) & (a <= 0)).sum()),
            "min": float(values.min()) if values.size else None,
            "max": float(values.max()) if values.size else None,
            "median": float(np.median(values)) if values.size else None,
            "std": float(values.std(dtype=np.float64)) if values.size else None}


def quantize_depth(depth, units="relative"):
    """All valid values fit 1..65534; no clipping at a guessed metric range."""
    values = np.asarray(depth, dtype=np.float32)
    stats = measure_depth(values)
    if stats["validPixels"] == 0:
        raise Refusal("model produced no positive finite depth pixels")
    if stats["max"] <= stats["min"]:
        raise Refusal("model produced constant depth; refusing an unusable prior")
    valid = np.isfinite(values) & (values > 0)
    scale = (stats["max"] - stats["min"]) / 65533.0
    offset = stats["min"] - scale
    out = np.zeros(values.shape, dtype=np.uint16)
    out[valid] = np.rint((values[valid].astype(np.float64) - offset) / scale).clip(1, 65534).astype(np.uint16)
    metric = units == "metres"
    enc = {"type": "uint16-affine-metric-depth" if metric else "uint16-affine-relative-depth",
           "units": "metres" if metric else "relative", "invalid": 0,
           "reserved": 65535, "validCodeMin": 1, "validCodeMax": 65534,
           "decode": ("depth_m" if metric else "relative_depth") + " = code * scale + offset; code 0 is invalid",
           "scale": scale, "offset": offset, "maxQuantizationError": scale / 2,
           "clippedPixels": 0, "reservedCodePixels": int((out == 65535).sum()),
           "codeStd": float(out[valid].std(dtype=np.float64))}
    return out, enc, stats


def resize_prediction(array, width, height, *, positive=True):
    """Mask-aware bilinear full-frame resize; holes stay invalid, never interpolated in."""
    a = np.asarray(array, dtype=np.float32)
    if a.ndim != 2:
        raise Refusal("prediction must have two spatial dimensions")
    if width < 1 or height < 1:
        raise Refusal("invalid image dimensions")
    valid = np.isfinite(a) & ((a > 0) if positive else True)
    if a.shape == (height, width):
        return np.where(valid, a, 0).astype(np.float32)
    src = Image.fromarray(np.where(valid, a, 0).astype(np.float32))
    numerator = np.asarray(src.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32)
    weights = np.asarray(Image.fromarray(valid.astype(np.float32)).resize(
        (width, height), Image.Resampling.BILINEAR), dtype=np.float32)
    # All contributing source samples must be valid; preserve invalid boundaries.
    mask = weights >= 1 - 1e-6
    result = np.zeros((height, width), dtype=np.float32)
    np.divide(numerator, weights, out=result, where=mask)
    return result


def confidence_rank(confidence, valid):
    """Visualize real model scores; ranks are explicitly not probabilities."""
    a = np.asarray(confidence, dtype=np.float32)
    if a.shape != valid.shape:
        raise Refusal("confidence/depth shape mismatch")
    mask = np.isfinite(a) & valid
    result = np.zeros(a.shape, dtype=np.uint8)
    scores = np.sort(a[mask])
    if not scores.size:
        raise Refusal("model confidence contains no finite scores")
    # Equal scores receive equal ranks; all-equal confidence is reported, not rejected.
    rank = np.searchsorted(scores, a[mask], side="right") / scores.size
    result[mask] = np.maximum(1, np.rint(rank * 255)).astype(np.uint8)
    return result, {"type": "empirical-rank", "isProbability": False,
                    "invalid": 0, "rawMin": float(scores[0]), "rawMax": float(scores[-1]),
                    "constant": bool(scores[0] == scores[-1])}


def make_preview(depth, units="relative"):
    """Scientific false-colour preview, 2nd..98th percentiles; raw arrays unaffected."""
    valid = np.isfinite(depth) & (depth > 0)
    values = depth[valid]
    lo, hi = np.percentile(values, [2, 98])
    if hi <= lo:
        lo, hi = float(values.min()), float(values.max())
    t = np.clip((np.where(valid, depth, lo) - lo) / max(hi - lo, 1e-12), 0, 1)
    # Fixed blue -> cyan -> yellow palette, near dark, far bright.
    anchors = np.array([[14, 22, 65], [30, 97, 148], [54, 169, 162], [195, 217, 105], [253, 245, 170]])
    rgba = np.stack([np.interp(t, np.linspace(0, 1, len(anchors)), anchors[:, c]) for c in range(3)], -1)
    rgba[~valid] = 0
    return rgba.astype(np.uint8), {"near": float(lo), "far": float(hi),
                                    "units": units, "invalid": "black"}


def write_frame(root, image, depth, conf=None, window_index=0, source_sha=None, units="relative"):
    image = Path(image)
    with Image.open(image) as rgb:
        width, height = rgb.size
    native = np.asarray(depth, dtype=np.float32)
    predicted_height, predicted_width = native.shape
    full = resize_prediction(native, width, height)
    codes, encoding, stats = quantize_depth(full, units)
    paths = {"depthPath": f"depth/{image.stem}.png", "rawDepthPath": f"raw/{image.stem}.npy",
             "previewPath": f"preview/{image.stem}.png"}
    for rel in paths.values():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(codes).save(root / paths["depthPath"])
    np.save(root / paths["rawDepthPath"], full, allow_pickle=False)
    preview, preview_encoding = make_preview(full, units)
    Image.fromarray(preview).save(root / paths["previewPath"])
    # Reopen outputs before reporting success, including exact sample dimensions.
    with Image.open(root / paths["depthPath"]) as png:
        recovered_codes = np.asarray(png)
        if recovered_codes.shape != full.shape or not np.array_equal(recovered_codes, codes):
            raise Refusal("PNG verification failed")
    if not np.array_equal(np.load(root / paths["rawDepthPath"], allow_pickle=False), full):
        raise Refusal("NPY verification failed")
    row = {"name": image.name, "sourceSha256": source_sha or sha256_file(image),
           **paths, "width": width, "height": height, "validFraction": stats["validFraction"],
           "encoding": encoding, "statistics": stats, "previewEncoding": preview_encoding,
           "windowIndex": window_index,
           "resize": {"method": "upper_bound_resize", "crop": False,
                      "predictionWidth": predicted_width, "predictionHeight": predicted_height,
                      "outputWidth": width, "outputHeight": height,
                      "scaleX": width / predicted_width, "scaleY": height / predicted_height,
                      "interpolation": "mask-aware-bilinear",
                      "intrinsicsMapping": "fx,cx times scaleX; fy,cy times scaleY"}}
    if conf is not None:
        confidence = resize_prediction(conf, width, height, positive=False)
        conf_valid = resize_prediction(np.isfinite(conf).astype(np.float32), width, height) >= 1 - 1e-6
        ranking, conf_enc = confidence_rank(confidence, (full > 0) & conf_valid)
        row.update(confidencePath=f"conf/{image.stem}.png", rawConfidencePath=f"raw-confidence/{image.stem}.npy",
                   confidenceEncoding=conf_enc)
        for rel in (row["confidencePath"], row["rawConfidencePath"]):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(ranking).save(root / row["confidencePath"])
        np.save(root / row["rawConfidencePath"], confidence, allow_pickle=False)
    return row


def verify_source(repo):
    repo = Path(repo).expanduser().resolve(strict=True)
    if not (repo / ".git").exists() and (repo / SOURCE_MANIFEST).is_file():
        return verify_source_manifest(repo)
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != CODE_REVISION:
        raise Refusal(f"DA3 code revision differs from pinned {CODE_REVISION}: {revision}")
    dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    if dirty:
        raise Refusal("DA3 tracked source is modified; restore or review and explicitly repin the producer")
    return repo


def verify_source_manifest(repo):
    """A staged (git-less) DA3 tree: the manifest's revision is the pinned one, every listed file
    matches its sha256, and no unlisted Python module sits in the importable package."""
    manifest = json.loads((repo / SOURCE_MANIFEST).read_text())
    if manifest.get("schema") != "arachnid.da3-source/v1" or manifest.get("codeRevision") != CODE_REVISION:
        raise Refusal(f"DA3 source manifest is not for the pinned revision {CODE_REVISION}")
    files = manifest.get("files") or {}
    if not files:
        raise Refusal("DA3 source manifest lists no files")
    for name, digest in files.items():
        path = (repo / name).resolve()
        if repo not in path.parents or not path.is_file():
            raise Refusal(f"DA3 staged source is missing {name}")
        if sha256_file(path) != digest:
            raise Refusal(f"DA3 staged source {name} differs from the pinned revision")
    listed = {Path(name).as_posix() for name in files}
    for path in (repo / "src").rglob("*.py"):
        if path.relative_to(repo).as_posix() not in listed:
            raise Refusal(f"DA3 staged source has an unlisted module {path.relative_to(repo).as_posix()}")
    return repo


def resolve_checkpoint(model, offline, *, download=None):
    """Use the pinned local weights before attempting any Hub request."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    staged = os.environ.get("DEPTH_ANYTHING_SNAPSHOT")
    if staged:
        # Run on max: the Studio staged the pinned model.safetensors (sha256-addressed); no Hub cache.
        snapshot = Path(staged)
        if not (snapshot / "model.safetensors").is_file():
            raise Refusal(f"DEPTH_ANYTHING_SNAPSHOT {snapshot} has no model.safetensors")
        return snapshot
    download = download or snapshot_download
    repo_id, revision = MODELS[model]
    options = dict(revision=revision, allow_patterns=["config.json", "model.safetensors", "README.md"])
    try:
        snapshot = Path(download(repo_id, **options, local_files_only=True))
    except LocalEntryNotFoundError:
        snapshot = None
    # snapshot_download can return an existing but incomplete snapshot offline.
    if snapshot is not None and (snapshot / "model.safetensors").is_file():
        return snapshot
    if offline:
        raise Refusal(f"Pinned {repo_id}@{revision} model.safetensors is not cached; "
                      "offline inference cannot download missing weights")
    snapshot = Path(download(repo_id, **options, local_files_only=False))
    if not (snapshot / "model.safetensors").is_file():
        raise Refusal(f"Pinned {repo_id}@{revision} snapshot has no model.safetensors")
    return snapshot


def load_model(args):
    try:
        return _load_model(args)
    except ModuleNotFoundError as error:
        dedicated = Path.home() / ".venvs/depth-anything/bin/python"
        raise Refusal(f"Depth Anything dependency {error.name!r} is missing from {sys.executable}. "
                      f"Use SPLAT_STUDIO_DEPTH_ANYTHING_PYTHON={shlex.quote(str(dedicated))}; "
                      "the segmentation environment is separate. "
                      f"Verify with {shlex.quote(str(dedicated))} "
                      f"{shlex.quote(str(Path(__file__).resolve()))} --probe --offline") from error


def _load_model(args):
    repo = verify_source(args.repo)
    sys.path.insert(0, str(repo / "src"))
    import torch
    from safetensors.torch import load_model as load_safetensors_model
    from depth_anything_3.cfg import create_object, load_config
    from depth_anything_3.registry import MODEL_REGISTRY
    from depth_anything_3.utils.io.input_processor import InputProcessor
    from depth_anything_3.utils.io.output_processor import OutputProcessor
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise Refusal("CUDA requested but unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise Refusal("MPS requested but unavailable")
    torch.set_num_threads(args.threads)
    progress("model", message=f"Loading pinned {args.model} checkpoint", model=args.model, device=device)
    snapshot = resolve_checkpoint(args.model, args.offline)
    # Same network and processors as api.py, but skip its eager, unused exporter
    # imports. In particular pycolmap + torch load conflicting libomp copies on Mac.
    # This adapter performs only the no-input-poses branch of api.py inference().
    model = create_object(load_config(MODEL_REGISTRY[depth_models.profile(args.model, "da3")["config"]]))
    # Match api.py's `model.` prefix and use the same safetensors loader as the
    # HF mixin: shared auxiliary-head tensors are intentionally deduplicated.
    container = torch.nn.Module()
    container.model = model
    checkpoint_sha256 = sha256_file(snapshot / "model.safetensors")
    if checkpoint_sha256 != CHECKPOINT_SHA256[args.model]:
        raise Refusal(f"{args.model} model.safetensors sha256 {checkpoint_sha256[:12]} differs from the pinned "
                      f"{CHECKPOINT_SHA256[args.model][:12]}; refusing an unpinned checkpoint")
    load_safetensors_model(container, str(snapshot / "model.safetensors"), strict=True, device="cpu")
    model = model.to(device=device).eval()
    del container
    class DepthOnlyAdapter:
        def __init__(self):
            self.input = InputProcessor()
            self.output = OutputProcessor()

        @torch.inference_mode()
        def inference(self, paths, process_res=504, process_res_method="upper_bound_resize",
                      infer_gs=False, use_ray_pose=False, ref_view_strategy="middle", export_dir=None):
            if infer_gs or use_ray_pose or export_dir is not None:
                raise Refusal("depth-only adapter refuses GS, ray-pose, and export side effects")
            rgb, _, _ = self.input(paths, process_res=process_res,
                                   process_res_method=process_res_method, num_workers=2)
            tensor = rgb.to(device)[None].float()
            # FP32 on CPU/MPS avoids the API's CUDA-derived autocast heuristic.
            with torch.autocast(device_type=device, enabled=False):
                raw = model(tensor, None, None, [], False, False, ref_view_strategy)
            return self.output(raw)
    adapter = DepthOnlyAdapter()
    runtime = {"python": sys.version.split()[0], "executable": sys.executable,
               "torch": torch.__version__, "numpy": np.__version__, "device": device,
               "precision": "float32", "adapter": "official-network-and-processors-depth-only",
               "sourcePath": str(repo), "checkpointPath": str(snapshot / "model.safetensors"),
               "checkpointSha256": checkpoint_sha256,
               "xformers": False, "gaussianHead": False}
    return adapter, runtime


def probe(args, model_loader=load_model):
    """Exercise the real loader offline, without images; use CPU by default."""
    from copy import copy

    args = copy(args)
    args.offline = True
    if args.device == "auto":
        args.device = "cpu"
    with contextlib.redirect_stdout(sys.stderr):
        model, runtime = model_loader(args)
    del model
    return {"stage": "runtime", "status": "complete", "ready": True,
            "model": args.model, "modelRepository": MODELS[args.model][0],
            "modelRevision": MODELS[args.model][1], "codeRevision": CODE_REVISION,
            "units": "metres" if is_metric_model(args.model) else "relative",
            "isMetric": is_metric_model(args.model), "runtime": runtime,
            "license": depth_models.profile(args.model, "da3")["provenance"]["license"],
            "check": "checkpoint-loaded", "inferenceVerified": False}


def run(args, model_loader=load_model):
    images = choose_images(args.images, args.max_frames)
    if args.window_size < 1 or args.window_size > 16:
        raise Refusal("--window-size must be between 1 and 16")
    if args.process_res < 140 or args.process_res > 1008 or args.process_res % 14:
        raise Refusal("--process-res must be a multiple of 14 between 140 and 1008")
    if args.threads < 1 or args.threads > 16:
        raise Refusal("--threads must be between 1 and 16")
    if not 0 < args.min_valid_fraction <= 1:
        raise Refusal("--min-valid-fraction must be above 0 and at most 1")
    metric = is_metric_model(args.model)
    camera = read_camera(getattr(args, "camera_json", None))
    if metric and camera is None:
        raise Refusal(f"{args.model} produces metric depth only with the recording's CameraInfo (--camera-json)")
    units = "metres" if metric else "relative"
    target = Path(args.out).expanduser().absolute()
    if target.exists() or target.is_symlink():
        raise Refusal("--out already exists; choose a new staging directory")
    # Same dimensions avoid upstream batch shape unification's center crop.
    sizes = set()
    for image in images:
        with Image.open(image) as rgb:
            rgb.verify()
        with Image.open(image) as rgb:
            sizes.add(rgb.size)
    if len(sizes) != 1:
        raise Refusal("mixed image dimensions: export one camera/dimension group per job")
    original_hashes = {p.name: sha256_file(p) for p in images}
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.part-", dir=target.parent))
    start = time.monotonic()
    try:
        progress("depth", completed=0, total=len(images), message="Source images validated")
        # Keep producer stdout strictly JSON; third-party prints are diagnostics.
        with contextlib.redirect_stdout(sys.stderr):
            model, runtime = model_loader(args)
        frames, windows = [], []
        for offset in range(0, len(images), args.window_size):
            window = images[offset:offset + args.window_size]
            window_index = len(windows)
            progress("inference", completed=offset, total=len(images), window=window_index,
                     message=f"Predicting {len(window)} RGB frames")
            begin = time.monotonic()
            with contextlib.redirect_stdout(sys.stderr):
                prediction = model.inference([str(p) for p in window], process_res=args.process_res,
                       process_res_method="upper_bound_resize", infer_gs=False, use_ray_pose=False,
                       ref_view_strategy="middle", export_dir=None)
            if len(prediction.depth) != len(window):
                raise Refusal("model returned a different number of depths than images")
            if prediction.conf is not None and len(prediction.conf) != len(window):
                raise Refusal("model returned a different confidence frame count")
            if bool(prediction.is_metric):
                raise Refusal("unexpected metric flag from the network; DA3 metric conversion is applied here")
            elapsed = time.monotonic() - begin
            windows.append({"index": window_index, "names": [p.name for p in window],
                            "inferenceSeconds": elapsed,
                            "scale": "metric-focal-conversion" if metric else "relative-independent-window"})
            for index, image in enumerate(window):
                if sha256_file(image) != original_hashes[image.name]:
                    raise Refusal(f"source image changed during inference: {image.name}")
                depth, conversion = metric_from_network(args.model, prediction.depth[index], camera)
                row = write_frame(staging, image, depth,
                    prediction.conf[index] if prediction.conf is not None else None,
                    window_index, original_hashes[image.name], units)
                if conversion:
                    row["metricConversion"] = conversion
                if row["validFraction"] < args.min_valid_fraction:
                    raise Refusal(f"insufficient valid depth for {image.name}: "
                                  f"{row['validFraction']:.3f} < {args.min_valid_fraction:.3f}")
                frames.append(row)
                progress("export", completed=len(frames), total=len(images), name=image.name,
                         validFraction=row["validFraction"], message="Depth verified from disk")
            # Release batch before the next MPS allocation.
            del prediction
        repo_id, revision = MODELS[args.model]
        if any(sha256_file(p) != original_hashes[p.name] for p in images):
            raise Refusal("source image changed before output installation")
        pin = depth_models.profile(args.model, "da3")
        report = {"schema": "arachnid.depth-producer/v1", "producer": "depth-anything-3",
                  "model": args.model, "modelRepository": repo_id, "modelRevision": revision,
                  "codeRepository": CODE_REPOSITORY, "codeRevision": CODE_REVISION,
                  "representation": "depth", "units": units, "isMetric": metric,
                  "license": pin["provenance"]["license"], "researchOnly": False,
                  "focalSource": "camera_info" if metric else None,
                  "metricConversion": pin.get("metricConversion") if metric else None,
                  "lichtfeldDepthMode": "ssi-depth", "runtime": runtime,
                  "checkpointSha256": runtime["checkpointSha256"],
                  "imagesDirectory": str(Path(args.images).expanduser().resolve()),
                  "selection": "sorted-prefix" if args.max_frames else "all-sorted",
                  "settings": {"maxFrames": args.max_frames, "windowSize": args.window_size,
                               "processResolution": args.process_res, "poseConditioned": False,
                               "distortionCorrected": False,
                               "minValidFraction": args.min_valid_fraction,
                               "confidenceFiltering": "none"},
                  "frames": frames, "windows": windows, "elapsedSeconds": time.monotonic() - start,
                  "quality": {"verdict": "prediction-produced", "metricScaleVerified": False,
                              "sensorAlignmentVerified": False, "reconstructionImproved": None,
                              "minValidFraction": min(f["validFraction"] for f in frames),
                              "warnings": (["Metric depth is a monocular estimate scaled by the recorded focal "
                                            "length; it is not measured depth.",
                                            "Depth PNG codes decode to metres via the per-frame affine."] if metric else
                                           ["Relative depth PNGs are not millimetres.",
                                            "Separate windows have independent relative scales."]) +
                                          ["Confidence rank is not calibrated probability.",
                                           "Full-resolution output is resized from lower-resolution inference."]}}
        (staging / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if target.exists() or target.is_symlink():
            raise Refusal("output appeared during inference; refusing replacement")
        staging.rename(target)
        progress("depth", "complete", completed=len(frames), total=len(images),
                 report=str(target / "report.json"), elapsedSeconds=report["elapsedSeconds"],
                 message="Relative depth exported and verified; metric/reconstruction gates pending")
        return report
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images")
    p.add_argument("--out")
    p.add_argument("--probe", action="store_true",
                   help="check the actual offline model loader; CPU by default; no inference or output files")
    p.add_argument("--model", choices=MODELS, default="da3-small")
    p.add_argument("--max-frames", type=int, default=8, help="0 processes all images")
    p.add_argument("--window-size", type=int, default=4)
    p.add_argument("--process-res", type=int, default=504)
    p.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--min-valid-fraction", type=float, default=0.5)
    p.add_argument("--camera-json", help="recorded CameraInfo (or a sample report with .camera); "
                   "required by da3metric-large for focal_px * net / 300")
    p.add_argument("--repo", default=os.environ.get("DEPTH_ANYTHING_REPO", str(Path.home() / "dev/depth-anything-3")))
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
    try:
        if args.probe:
            print(json.dumps(probe(args), allow_nan=False), flush=True)
            return 0
        run(args)
        return 0
    except Cancelled as error:
        progress("depth", "cancelled", message=f"Signal {error.signum}; incomplete staging removed")
        return 128 + error.signum
    except Exception as error:
        print(f"depth_anything_export.py: {type(error).__name__}: {error}", file=sys.stderr)
        if args.probe:
            progress("runtime", "failed", ready=False, error=type(error).__name__, message=str(error))
        else:
            progress("depth", "failed", message=str(error))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
