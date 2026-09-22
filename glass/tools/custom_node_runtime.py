#!/usr/bin/env python3
"""Custom-node runtime: hosts a user-authored Python adapter script.

CLI: python tools/custom_node_runtime.py --request /abs/request.json

The request/event/result protocol is the one in MODEL-ADAPTERS.md and
model_node_runtime.py: one JSON request, NDJSON stage events on stdout, and a
`result.json` written last inside a private staging directory that is then
installed atomically. Predictions are never printed to stdout.

The user script is LOCAL USER CODE. It runs in this interpreter, with this
user's permissions, exactly like the built-in adapters. The runtime applies
best-effort bounds (address-space and file-size rlimits, a socket guard, an
offline environment); those are guard rails, not a security sandbox. See
CUSTOM-NODES.md.

Adapter contract (the whole interface):

    def load(weights_path: str | None, options: dict) -> object
    def infer(model, image_rgb: "np.ndarray[H, W, 3] uint8") -> dict

`infer` returns a dict whose keys depend on the node's output kind:
    overlay     {"image": HxWx3 uint8 (or float 0..1, or HxW gray)}
    labels      {"labels": HxW int class ids (255 = no prediction),
                 "confidence": HxW float 0..1 (optional)}
    confidence  {"confidence": HxW float 0..1}
    depth       {"depth": HxW float, positive relative depth}
    json        {"json": <JSON-serialisable object>, "image": optional preview}
Arrays of any size are resized to the native frame size (nearest for labels,
bilinear otherwise). Nothing is fabricated: a missing required key refuses.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

sys.dont_write_bytecode = True

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_node_runtime as base  # noqa: E402  (protocol helpers are reused, never reimplemented)

SCHEMA = base.SCHEMA
FRAMEWORK = "custom-adapter"
LABEL = "custom adapter · user code"
MODEL_ID = re.compile(r"custom:[a-z0-9][a-z0-9-]{1,63}")
OUTPUT_TASK = {"overlay": "image", "labels": "segment", "confidence": "segment", "depth": "depth", "json": "tensor"}
MAX_CLASSES = 256
MAX_OPTIONS_BYTES = 64 * 1024
DEFAULT_MEMORY_MB = 4096
DEFAULT_FILE_MB = 512
Refusal, require = base.Refusal, base.require


# ---------------------------------------------------------------- request

def validate_custom_request(raw):
    """Own validation: the base validator refuses `.py` weights and unknown adapters."""
    require(isinstance(raw, dict), "request must be a JSON object")
    require(raw.get("adapter") == "custom", "adapter must be 'custom' for this runtime")
    kind = raw.get("output", "overlay")
    require(kind in OUTPUT_TASK, "unsupported output kind")
    size = base.integer(raw.get("imgsz", 512), "imgsz", 32, 2048)
    conf = base.number(raw.get("confidence", 0.25), "confidence", 0, 1)
    device = raw.get("device", "cpu")
    require(isinstance(device, str) and re.fullmatch(r"auto|cpu|mps|cuda(?::[0-9]+)?", device), "invalid device")
    model_id = raw.get("modelId")
    require(isinstance(model_id, str) and MODEL_ID.fullmatch(model_id), "modelId must look like custom:<slug>")
    script = base.absolute_path(raw.get("script"), "script", file=True, cap=1024 * 1024)
    require(script.suffix == ".py", "custom adapter script must be a .py file")
    weights = raw.get("weights")
    weights_path = base.absolute_path(weights, "weights", file=True, cap=base.MAX_WEIGHTS_BYTES) if weights else None
    out_dir = base.absolute_path(raw.get("outDir"), "outDir")
    require(not Path(raw["outDir"]).is_symlink(), "outDir must not be a symlink")
    base.output_available(out_dir)
    custom = raw.get("custom", {})
    require(isinstance(custom, dict), "custom must be an object")
    classes = custom.get("classes", [])
    require(isinstance(classes, list) and len(classes) <= MAX_CLASSES and all(isinstance(c, str) and 0 < len(c) <= 80 for c in classes),
            f"classes must be a list of at most {MAX_CLASSES} short strings")
    if kind in ("labels",):
        require(len(classes) >= 1, "labels output needs at least one class name")
    options = custom.get("options", {})
    require(isinstance(options, dict), "custom.options must be an object")
    require(len(json.dumps(options, allow_nan=False)) <= MAX_OPTIONS_BYTES, "custom.options exceeds 64 KiB")
    sandbox = custom.get("sandbox", {})
    require(isinstance(sandbox, dict), "custom.sandbox must be an object")
    memory_mb = base.integer(sandbox.get("memoryMb", DEFAULT_MEMORY_MB), "sandbox.memoryMb", 256, 1024 * 1024)
    file_mb = base.integer(sandbox.get("fileMb", DEFAULT_FILE_MB), "sandbox.fileMb", 16, 1024 * 64)
    entries = raw.get("frames")
    require(isinstance(entries, list) and 1 <= len(entries) <= base.MAX_FRAMES, f"frames must contain 1..{base.MAX_FRAMES} entries")
    frames, reserved, total_pixels = [], {"result.json"}, 0
    for entry in entries:
        require(isinstance(entry, dict), "each frame must be an object")
        key = entry.get("key")
        require(isinstance(key, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", key), "invalid frame key")
        names = {name.casefold() for name in base.output_names(key)}
        require(not names & reserved, f"duplicate/colliding frame key: {key}")
        reserved.update(names)
        path = base.absolute_path(entry.get("input"), f"frame {key} input", file=True)
        require(not path.is_relative_to(out_dir), "outDir would overwrite or contain an input")
        source_hash = base.sha256(path)
        with Image.open(path) as image:
            require(image.format in ("PNG", "JPEG", "WEBP", "BMP", "TIFF"), f"frame {key}: unsupported image format")
            require(getattr(image, "n_frames", 1) == 1, f"frame {key}: animated inputs are refused")
            width, height = image.size
            require(0 < width <= 16384 and 0 < height <= 16384 and width * height <= base.MAX_PIXELS, f"frame {key}: dimensions exceed the image cap")
            image.verify()
        total_pixels += width * height
        require(total_pixels <= base.MAX_TOTAL_PIXELS, "batch exceeds 4 billion native pixels")
        frames.append(base.Frame(key, path, width, height, source_hash))
    return dict(kind=kind, imgsz=size, confidence=conf, device=device, model_id=model_id, script=script,
                script_sha256=base.sha256(script), weights=weights_path,
                weights_sha256=base.sha256(weights_path) if weights_path else None, out_dir=out_dir,
                name=str(custom.get("name", model_id))[:120], classes=list(classes), options=options,
                sandbox=dict(memoryMb=memory_mb, fileMb=file_mb, network=bool(sandbox.get("network", False))),
                frames=tuple(frames))


# ---------------------------------------------------------------- guard rails

def apply_guards(sandbox):
    """Best-effort bounds. Reported honestly; failures to apply are recorded, not hidden."""
    applied = dict(memoryLimitMb=None, fileLimitMb=None, networkGuard=False, offlineEnv=True, note="best-effort; local user code")
    try:
        import resource
        for name, mb, key in (("RLIMIT_AS", sandbox["memoryMb"], "memoryLimitMb"), ("RLIMIT_FSIZE", sandbox["fileMb"], "fileLimitMb")):
            limit = getattr(resource, name, None)
            if limit is None:
                continue
            try:
                soft, hard = resource.getrlimit(limit)
                wanted = mb * 1024 * 1024
                if hard != resource.RLIM_INFINITY and wanted > hard:
                    wanted = hard
                resource.setrlimit(limit, (wanted, hard))
                applied[key] = wanted // (1024 * 1024)
            except (ValueError, OSError):
                applied[key] = None
    except ImportError:
        pass
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "NO_PROXY", "no_proxy"):
        os.environ[key] = "1" if "OFFLINE" in key else "*"
    if not sandbox["network"]:
        import socket

        def refuse(*_args, **_kwargs):
            raise Refusal("custom node scripts run offline: network access is disabled")

        socket.socket.__init__ = refuse  # type: ignore[assignment]
        socket.create_connection = refuse
        socket.getaddrinfo = refuse
        applied["networkGuard"] = True
    return applied


def load_script(script, weights, options):
    spec = importlib.util.spec_from_file_location("arachnid_custom_adapter", str(script))
    require(spec is not None and spec.loader is not None, "custom adapter script could not be loaded")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(script.parent))  # helper modules next to the script are allowed
    try:
        spec.loader.exec_module(module)
    except Refusal:
        raise
    except Exception as error:
        raise Refusal(f"custom adapter failed to import: {type(error).__name__}: {error}") from error
    for name in ("load", "infer"):
        require(callable(getattr(module, name, None)), f"custom adapter must define a callable {name}()")
    try:
        model = module.load(str(weights) if weights else None, dict(options))
    except Refusal:
        raise
    except Exception as error:
        raise Refusal(f"custom adapter load() failed: {type(error).__name__}: {error}") from error
    return module, model


# ---------------------------------------------------------------- products

def _as_array(value, name):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    a = np.asarray(value)
    require(a.dtype.kind in "fiub", f"{name}: expected a numeric array")
    require(a.size > 0 and a.size <= base.MAX_ELEMENTS, f"{name}: empty array or element cap exceeded")
    if a.dtype.kind == "b":
        a = a.astype(np.uint8)
    require(np.isfinite(a).all(), f"{name}: non-finite values")
    return a


def _to_uint8_image(value, name):
    a = _as_array(value, name)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    require(a.ndim == 3 and a.shape[-1] in (3, 4), f"{name}: expected HxWx3 (or HxW) image data")
    a = a[..., :3]
    if a.dtype.kind == "f":
        require(float(a.min()) >= 0 and float(a.max()) <= 1.0 + 1e-6, f"{name}: float images must be in 0..1")
        a = np.clip(np.rint(a * 255), 0, 255)
    else:
        require(int(a.min()) >= 0 and int(a.max()) <= 255, f"{name}: integer images must be in 0..255")
    return a.astype(np.uint8)


def _plane(value, name, width, height, *, nearest=False, dtype=np.float32):
    a = _as_array(value, name)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    require(a.ndim == 2, f"{name}: expected an HxW plane")
    if a.shape != (height, width):
        image = Image.fromarray(a.astype(np.float32))
        a = np.asarray(image.resize((width, height), Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR))
    return np.ascontiguousarray(a.astype(dtype))


def _palette(count):
    rng = np.random.default_rng(7)
    colors = rng.integers(40, 235, size=(max(count, 1), 3), dtype=np.uint8)
    colors[0] = (46, 204, 113)
    return colors


def _false_color(plane):
    lo, hi = float(np.percentile(plane, 2)), float(np.percentile(plane, 98))
    t = np.clip((plane - lo) / (hi - lo if hi > lo else 1.0), 0, 1)
    r = np.clip(1.5 - np.abs(4 * t - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * t - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * t - 1), 0, 1)
    return Image.fromarray((np.stack([r, g, b], axis=-1) * 255).astype(np.uint8))


def product_from_result(result, request, image):
    """Translate the user's dict into the base runtime's product dict. Nothing is invented."""
    require(isinstance(result, dict), "infer() must return a dict")
    kind, width, height = request["kind"], image.width, image.height
    classes = request["classes"]
    report = dict(adapterKeys=sorted(str(k) for k in result.keys()))
    if kind == "overlay":
        value = result.get("image", result.get("overlay"))
        require(value is not None, "overlay output needs an 'image' array")
        rgb = _to_uint8_image(value, "image")
        preview = Image.fromarray(rgb)
        if preview.size != (width, height):
            report["resizedFrom"] = [int(rgb.shape[1]), int(rgb.shape[0])]
            preview = preview.resize((width, height), Image.Resampling.BILINEAR)
        return dict(preview=preview, report=report)
    if kind == "labels":
        require("labels" in result, "labels output needs a 'labels' array")
        labels = _plane(result["labels"], "labels", width, height, nearest=True, dtype=np.int64)
        valid = (labels == 255) | ((labels >= 0) & (labels < len(classes)))
        require(bool(valid.all()), f"labels must be class indices 0..{len(classes) - 1} or 255 (no prediction)")
        labels = labels.astype(np.uint8)
        product = dict(labels=labels, report=report)
        if "confidence" in result:
            confidence = _plane(result["confidence"], "confidence", width, height)
            require(float(confidence.min()) >= 0 and float(confidence.max()) <= 1.0 + 1e-6, "confidence must be in 0..1")
            product["confidence"] = np.clip(np.rint(confidence * 255), 0, 255).astype(np.uint8)
        colors = _palette(len(classes))
        overlay = np.asarray(image).astype(np.float32)
        mask = labels != 255
        overlay[mask] = overlay[mask] * 0.45 + colors[labels[mask]].astype(np.float32) * 0.55
        product["preview"] = Image.fromarray(overlay.astype(np.uint8))
        report["coverage"] = float(mask.mean())
        return product
    if kind == "confidence":
        require("confidence" in result, "confidence output needs a 'confidence' array")
        confidence = _plane(result["confidence"], "confidence", width, height)
        require(float(confidence.min()) >= 0 and float(confidence.max()) <= 1.0 + 1e-6, "confidence must be in 0..1")
        scores = np.clip(np.rint(confidence * 255), 0, 255).astype(np.uint8)
        return dict(confidence=scores, preview=_false_color(confidence), report=report)
    if kind == "depth":
        require("depth" in result, "depth output needs a 'depth' array")
        depth = _plane(result["depth"], "depth", width, height)
        positive = depth > 0
        require(float(positive.mean()) >= 0.5, "depth has less than 50% positive samples; refusing invalid prediction")
        depth = np.where(positive, depth, 0).astype(np.float32)
        report.update(units="relative", metric=False, validFraction=float(positive.mean()),
                      resize=dict(outputWidth=width, outputHeight=height, method="bilinear"))
        return dict(depth=depth, preview=_false_color(depth), report=report)
    require("json" in result, "json output needs a 'json' value")
    payload = result["json"]
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise Refusal(f"json output is not JSON-serialisable: {error}") from error
    preview = Image.fromarray(_to_uint8_image(result["image"], "image")).resize((width, height)) if "image" in result else image.copy()
    report["previewMeaning"] = "adapter image" if "image" in result else "source RGB; structured output has no configured spatial meaning"
    return dict(preview=preview, payload=dict(prediction=payload), report=report)


# ---------------------------------------------------------------- run

def run(raw, *, emit=None, load=load_script, guards=apply_guards):
    emit = emit or (lambda stage, **fields: None)
    start = time.monotonic()
    request = validate_custom_request(raw)
    emit("validate", status="running", completed=0, total=len(request["frames"]))
    request["out_dir"].parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{request['out_dir'].name}.part-", dir=request["out_dir"].parent))
    try:
        applied = guards(request["sandbox"])
        emit("model", status="running", adapter="custom", script=request["script"].name)
        options = dict(request["options"], output=request["kind"], imgsz=request["imgsz"], confidence=request["confidence"],
                       device=request["device"], classes=list(request["classes"]))
        with redirect_stdout(sys.stderr):
            module, model = load(request["script"], request["weights"], options)
        task = OUTPUT_TASK[request["kind"]]
        info = dict(framework=FRAMEWORK, task=task, architecture=f"user script · {request['name']}", classes=list(request["classes"]),
                    device=request["device"] if request["device"] != "auto" else "cpu", adapter="custom", label=LABEL,
                    provenance=dict(script=dict(path=str(request["script"]), sha256=request["script_sha256"]),
                                    weights=dict(path=str(request["weights"]), sha256=request["weights_sha256"]) if request["weights"] else None),
                    scriptSha256=request["script_sha256"], userWeightsSha256=request["weights_sha256"], guards=applied,
                    assumptions=["Predictions come from user-authored code; the runtime only checks shapes, ranges and hashes."])
        rows = []
        for frame in request["frames"]:
            emit("inference", status="running", completed=len(rows), total=len(request["frames"]), key=frame.key)
            require(base.sha256(frame.input) == frame.source_sha256, f"frame {frame.key}: source changed after validation")
            with Image.open(frame.input) as source:
                require(source.size == (frame.width, frame.height), "source image dimensions changed")
                image = source.convert("RGB")
            pixels = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
            try:
                with redirect_stdout(sys.stderr):
                    result = module.infer(model, pixels)
            except Refusal:
                raise
            except Exception as error:
                raise Refusal(f"custom adapter infer() failed on frame {frame.key}: {type(error).__name__}: {error}") from error
            product = product_from_result(result, request, image)
            fake = type("R", (), dict(output=request["kind"], confidence=request["confidence"]))()
            rows.append(base.write_product(staging, frame, product, fake, info))
            del product, result, pixels, image
            emit("progress", status="running", completed=len(rows), total=len(request["frames"]), key=frame.key)
        require(len(rows) == len(request["frames"]), "not all requested frames produced predictions")
        for frame in request["frames"]:
            require(base.sha256(frame.input) == frame.source_sha256, f"frame {frame.key}: source changed during inference")
        require(base.sha256(request["script"]) == request["script_sha256"], "adapter script changed during inference")
        if request["weights"]:
            require(base.sha256(request["weights"]) == request["weights_sha256"], "weights changed during inference")
        # The service treats the script as the model revision; report its hash as the checkpoint identity.
        info = dict(info, modelId=request["model_id"], requestedDevice=request["device"], imgsz=request["imgsz"],
                    weightsSha256=request["script_sha256"], checkpointSha256=request["script_sha256"],
                    checkpointKey=f"sha256:{request['script_sha256']}", batchSize=1)
        result = dict(schema=SCHEMA, model=info, output=base.output_contract(request["kind"], task), frames=rows,
                      seconds=round(time.monotonic() - start, 6))
        with (staging / "result.json").open("xb") as stream:
            stream.write(base.json_bytes(result))
        base.output_available(request["out_dir"])
        staging.rename(request["out_dir"])
        emit("complete", status="complete", completed=len(rows), total=len(request["frames"]), result="result.json")
        return result
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    args = parser.parse_args(argv)
    protocol = sys.stdout

    def emit(stage, **fields):
        protocol.write(json.dumps(dict(stage=stage, **fields), allow_nan=False) + "\n")
        protocol.flush()

    try:
        path = base.absolute_path(args.request, "request", file=True, cap=base.MAX_JSON_BYTES)
        raw = json.loads(path.read_text(), parse_constant=lambda value: (_ for _ in ()).throw(Refusal(f"non-finite JSON constant {value}")))
        run(raw, emit=emit)
        return 0
    except KeyboardInterrupt:
        emit("error", status="cancelled", message="Inference interrupted; no new result published")
        return 130
    except BaseException as error:  # noqa: BLE001  user code may raise anything, including SystemExit
        emit("error", status="failed", error=type(error).__name__, message=str(error)[:4000])
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
