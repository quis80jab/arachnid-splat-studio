#!/usr/bin/env python3
"""Batch model adapters. CLI: python tools/model_node_runtime.py --request /abs/request.json.

Stdout is NDJSON progress, never predictions. A verified result.json is the last
file written in staging, then the complete directory is published atomically.
See MODEL-ADAPTERS.md for output meanings, supported shapes, and resource caps.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nn_tiling as tiles  # noqa: E402  (pure numpy; tile geometry, seam merge, semantic stitching)

SCHEMA = "arachnid.model-node/v1"
MAX_FRAMES = 4096
MAX_PIXELS = 16_777_216
MAX_ELEMENTS = 33_554_432
MAX_JSON_ELEMENTS = 65_536
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_FILE_BYTES = 128 * 1024 * 1024
MAX_WEIGHTS_BYTES = 4 * 1024 ** 3
MAX_TOTAL_PIXELS = 4_000_000_000
MAX_INSTANCES = 300
MAX_TILED_INSTANCES = 3000     # after cross-tile merge; the 8 MiB JSON cap still bounds the payload
TILE_BATCH = 4                 # tiles per forward pass (bounds retina-mask memory)
KINDS = {"overlay", "labels", "confidence", "depth", "json"}
TASK_OUTPUTS = {
    "segment": {"overlay", "labels", "confidence", "json"},
    "detect": {"overlay", "json"}, "classify": {"overlay", "json"},
    "pose": {"overlay", "json"}, "depth": {"depth", "overlay", "confidence", "json"},
    "image": {"overlay", "json"}, "tensor": {"json"},
}


class Refusal(ValueError):
    """An unsupported or invalid request/prediction; no completion marker."""


def require(condition, message):
    if not condition:
        raise Refusal(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_bytes(value):
    data = (json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
    require(len(data) <= MAX_JSON_BYTES, "JSON artifact exceeds 8 MiB; use a raster output or specialized adapter")
    return data


def finite_array(value, name, *, empty=False, limit=MAX_ELEMENTS):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    a = np.asarray(value)
    require(a.dtype.kind in "fiu" and a.ndim <= 8, f"{name}: expected a real numeric tensor of rank <=8")
    require((empty or a.size > 0) and a.size <= limit, f"{name}: empty tensor or element cap exceeded ({limit})")
    require(np.isfinite(a).all(), f"{name}: non-finite values")
    return a


def integer(value, name, low, high):
    require(type(value) is int and low <= value <= high, f"{name} must be an integer in [{low},{high}]")
    return value


def number(value, name, low=None, high=None):
    require(type(value) in (int, float) and math.isfinite(value), f"{name} must be finite")
    require((low is None or value >= low) and (high is None or value <= high), f"{name} is outside its allowed range")
    return float(value)


def absolute_path(value, name, *, file=False, cap=MAX_FILE_BYTES):
    require(isinstance(value, str) and value and Path(value).is_absolute(), f"{name} must be an absolute path")
    path = Path(value).resolve()
    if file:
        require(path.is_file(), f"{name} is not an existing file: {path}")
        require(0 < path.stat().st_size <= cap, f"{name} is empty or exceeds its {cap}-byte cap")
    return path


def output_available(path):
    require(not path.is_symlink(), "outDir must not be a symlink")
    require(not path.exists() or (path.is_dir() and not any(path.iterdir())),
            "outDir must be new or empty; refusing to replace existing files or a previous result")


def output_names(key):
    # Reserve all possible sidecars, even when the selected output needs fewer.
    return {f"{key}{suffix}.{ext}" for suffix, ext in (
        ("", "png"), ("", "bin"), ("", "json"), ("-preview", "png"),
        ("-labels", "png"), ("-confidence", "png"), ("-depth", "bin"),
        ("-raw-confidence", "bin"), ("-image", "png"))}


@dataclass(frozen=True)
class Frame:
    key: str
    input: Path
    width: int
    height: int
    source_sha256: str


@dataclass(frozen=True)
class Request:
    adapter: str
    model_id: str | None
    weights: Path | None
    weights_sha256: str | None
    output: str
    imgsz: int
    confidence: float
    device: str
    frames: tuple[Frame, ...]
    out_dir: Path
    onnx: dict
    tiling: dict | None = None
    depth: dict | None = None  # depth profiles: {"camera": CameraInfo, "acknowledgeResearchOnly": bool}


def validate_request(raw):
    require(isinstance(raw, dict), "request must be a JSON object")
    adapter = raw.get("adapter", "auto")
    require(adapter in ("auto", "depth-anything", "onnx", "rfdetr"), "adapter must be auto, depth-anything, onnx, or rfdetr")
    kind = raw.get("output", "overlay")
    require(kind in KINDS, "unsupported output kind")
    size = integer(raw.get("imgsz", 512), "imgsz", 32, 2048)
    conf = number(raw.get("confidence", 0.25), "confidence", 0, 1)
    device = raw.get("device", "auto")
    require(isinstance(device, str) and re.fullmatch(r"auto|cpu|mps|cuda(?::[0-9]+)?|[0-9]+", device),
            "device must be auto, cpu, mps, cuda, or a CUDA index")
    model_id = raw.get("modelId")
    require(model_id is None or (isinstance(model_id, str) and 0 < len(model_id) <= 256), "invalid modelId")
    out_dir = absolute_path(raw.get("outDir"), "outDir")
    require(not Path(raw["outDir"]).is_symlink(), "outDir must not be a symlink")
    output_available(out_dir)
    weights = None
    if adapter == "depth-anything":
        require(not raw.get("weights"), "Depth Anything uses the pinned cached checkpoint; omit weights")
    else:
        weights = absolute_path(raw.get("weights"), "weights", file=True, cap=MAX_WEIGHTS_BYTES)
        if adapter == "onnx":
            require(weights.suffix.lower() == ".onnx", "onnx adapter requires an .onnx file")
        elif adapter == "auto" and weights.suffix.lower() == ".onnx":
            adapter = "onnx"
        else:
            require(weights.suffix.lower() in (".pt", ".pth"), "Unknown weights format; provide an explicit model adapter")
    entries = raw.get("frames")
    require(isinstance(entries, list) and 1 <= len(entries) <= MAX_FRAMES, f"frames must contain 1..{MAX_FRAMES} entries")
    frames, reserved, total_pixels = [], {"result.json"}, 0
    for entry in entries:
        require(isinstance(entry, dict), "each frame must be an object")
        key = entry.get("key")
        require(isinstance(key, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", key),
                "frame key must contain 1..80 ASCII letters, digits, underscores or hyphens; start with a letter/digit")
        names = {name.casefold() for name in output_names(key)}
        require(not names & reserved, f"duplicate/colliding frame key: {key}")
        reserved.update(names)
        path = absolute_path(entry.get("input"), f"frame {key} input", file=True)
        require(not path.is_relative_to(out_dir), "outDir would overwrite or contain an input")
        source_hash = sha256(path)
        with Image.open(path) as image:
            require(image.format in ("PNG", "JPEG", "WEBP", "BMP", "TIFF"), f"frame {key}: unsupported image format")
            require(getattr(image, "n_frames", 1) == 1, f"frame {key}: animated/multipage inputs require explicit frames")
            width, height = image.size
            require(0 < width <= 16384 and 0 < height <= 16384 and width * height <= MAX_PIXELS,
                    f"frame {key}: native dimensions exceed the image cap")
            image.verify()
        total_pixels += width * height
        require(total_pixels <= MAX_TOTAL_PIXELS, "batch exceeds 4 billion native pixels; split the request")
        frames.append(Frame(key, path, width, height, source_hash))
    options = raw.get("onnx", {})
    require(isinstance(options, dict), "onnx must be an object")
    if adapter == "onnx":
        options = validate_onnx_options(options)
    try:
        tiling = tiles.parse_tiling(raw.get("tiling"))
    except tiles.TilingRefusal as error:
        raise Refusal(str(error)) from error
    require(tiling is None or adapter != "depth-anything", "tiling applies to detection/segmentation models, not Depth Anything")
    depth = raw.get("depth")
    require(depth is None or (isinstance(depth, dict) and not depth.keys() - {"camera", "acknowledgeResearchOnly"}),
            "depth options must be an object with camera / acknowledgeResearchOnly")
    return Request(adapter, model_id, weights, sha256(weights) if weights else None,
                   kind, size, conf, device, tuple(frames), out_dir, options, tiling, depth)


def validate_onnx_options(options):
    allowed = {"task", "layout", "outputLayout", "scale", "mean", "std", "inputName", "outputName"}
    require(not options.keys() - allowed, "Unknown ONNX options; multiinput models require an adapter with compatible per-input configuration")
    require(options.get("task") in ("segmentation", "depth", "image", "tensor"), "onnx.task must be explicitly configured")
    for key in ("layout", "outputLayout"):
        require(options.get(key) in ("NCHW", "NHWC"), f"onnx.{key} must explicitly be NCHW or NHWC")
    result = dict(options)
    result["scale"] = number(options.get("scale", 1 / 255), "onnx.scale", -1e6, 1e6)
    require(result["scale"] != 0, "onnx.scale must be nonzero")
    for key, default in (("mean", [0, 0, 0]), ("std", [1, 1, 1])):
        values = options.get(key, default)
        require(isinstance(values, list) and len(values) == 3, f"onnx.{key} requires three RGB values")
        result[key] = [number(v, f"onnx.{key}", -1e6, 1e6) for v in values]
    require(all(v > 0 for v in result["std"]), "onnx.std entries must be positive")
    for key in ("inputName", "outputName"):
        result[key] = options.get(key, "")
        require(isinstance(result[key], str) and len(result[key]) <= 1024, f"invalid onnx.{key}")
    return result


def check_kind(task, kind, *, has_confidence=True):
    require(task in TASK_OUTPUTS and kind in TASK_OUTPUTS[task],
            f"output {kind!r} is unsupported for task {task!r}; labels/confidence rasters require segmentation or actual depth confidence")
    require(not (task == "depth" and kind == "confidence" and not has_confidence),
            "Depth output has no configured/actual confidence; refusing fabricated confidence")


def semantic_product(logits, image, confidence, classes):
    import segmentation_runtime as segmentation

    width, height = image.size
    require(width * height * len(classes) <= MAX_ELEMENTS, "native segmentation logits exceed element cap; use smaller frames")
    finite_array(logits, "segmentation logits")
    mask, labels, report = segmentation.postprocess_logits(logits, width, height, confidence, classes)
    preview = segmentation.semantic_overlay(image, labels, mask, len(classes))
    return dict(preview=preview, labels=labels, confidence=mask, report=report)


def native_probabilities(logits, size):
    """(1,C,h,w) logits -> (C,H,W) float32 softmax at (W,H), resized before softmax like postprocess_logits."""
    import torch
    import torch.nn.functional as functional

    width, height = size
    with torch.inference_mode():
        native = functional.interpolate(logits.detach().float().cpu(), size=(height, width), mode="bilinear", align_corners=False)
        probs = native.softmax(dim=1)[0].numpy()
    finite_array(probs, "tile class probabilities")
    return probs


def resize_plane(value, width, height):
    a = finite_array(value, "spatial prediction")
    require(a.ndim == 2, "spatial prediction must be HxW")
    with np.errstate(over="ignore", invalid="ignore"):
        a = a.astype(np.float32)
    finite_array(a, "float32 spatial prediction")
    if a.shape == (height, width):
        return a.copy()
    return np.asarray(Image.fromarray(a).resize((width, height), Image.Resampling.BILINEAR)).copy()


def onnx_chw(output, layout, name):
    a = finite_array(output, name)
    require(a.ndim == 4 and a.shape[0] == 1 and min(a.shape) > 0,
            f"{name} must be rank 4 with batch 1 in configured outputLayout; got {a.shape}")
    return a[0] if layout == "NCHW" else np.moveaxis(a[0], -1, 0)


def onnx_segmentation(output, layout, image, confidence):
    import torch

    chw = onnx_chw(output, layout, "ONNX segmentation logits")
    require(chw.dtype.kind == "f" and 1 <= chw.shape[0] <= 256,
            "ONNX segmentation requires floating logits with 1..256 channels; label maps need a dedicated adapter")
    # A single logit is an explicit binary profile: sigmoid(z) == softmax([0,z]).
    if chw.shape[0] == 1:
        chw = np.concatenate((np.zeros_like(chw), chw), axis=0)
    classes = [f"class {i}" for i in range(len(chw))]
    product = semantic_product(torch.from_numpy(np.array(chw, dtype=np.float32, copy=True))[None], image, confidence, classes)
    product["report"]["logitsShape"] = list(np.shape(output))
    return product, classes


def depth_product(depth, image, confidence=None):
    import depth_anything_export as depth_runtime

    raw = finite_array(depth, "depth prediction")
    require(raw.ndim == 2, "depth must be an HxW array")
    width, height = image.size
    require(depth_runtime.measure_depth(raw)["validFraction"] >= 0.5,
            "depth has less than 50% finite positive samples; refusing invalid prediction")
    full = depth_runtime.resize_prediction(raw, width, height)
    finite_array(full, "native depth")
    stats = depth_runtime.measure_depth(full)
    require(stats["validFraction"] >= 0.5, "native depth has less than 50% valid positive pixels")
    preview, encoding = depth_runtime.make_preview(full)
    report = dict(statistics=stats, previewEncoding=encoding, units="relative", metric=False,
                  resize=dict(predictionWidth=int(raw.shape[1]), predictionHeight=int(raw.shape[0]),
                              outputWidth=width, outputHeight=height, method="mask-aware-bilinear", crop=False),
                  invalidDepth=0, confidenceFiltering="none")
    product = dict(depth=full, preview=Image.fromarray(preview), report=report)
    if confidence is not None:
        raw_confidence = finite_array(confidence, "depth confidence")
        require(raw_confidence.shape == raw.shape, "depth/confidence shape mismatch")
        native_confidence = depth_runtime.resize_prediction(raw_confidence, width, height, positive=False)
        finite_array(native_confidence, "native depth confidence")
        ranks, conf_encoding = depth_runtime.confidence_rank(native_confidence, full > 0)
        product.update(confidence=ranks, raw_confidence=native_confidence)
        report["confidenceEncoding"] = conf_encoding
    return product


class SegformerAdapter:
    def __init__(self, request, candidate):
        import segmentation_runtime as segmentation
        import torch
        from transformers import SegformerImageProcessor

        check_kind("segment", request.output)
        self.request = request
        self.device = segmentation.select_device(request.device)
        self.model, info = segmentation.load_segformer(*candidate, device=self.device, smoke_size=32)
        torch.set_num_threads(2)
        self.processor = SegformerImageProcessor(size={"height": request.imgsz, "width": request.imgsz},
                                                do_convert_rgb=True, do_reduce_labels=False)
        self.info = dict(info, framework="transformers", task="segment", device=self.device,
                         preprocessing=segmentation.preprocessing_card(request.imgsz), adapter="segformer")
        self.info["assumptions"] = list(info["assumptions"])
        if request.confidence <= 1 / len(info["classes"]):
            self.info["assumptions"].append("confidence <= 1/classes accepts every softmax winner; coverage is not foreground/defect coverage.")

    def predict(self, frame, image):
        import torch
        import segmentation_runtime as segmentation

        pixels = self.processor(images=image, return_tensors="pt")["pixel_values"]
        require(tuple(pixels.shape) == (1, 3, self.request.imgsz, self.request.imgsz), "unexpected SegFormer processor shape")
        finite_array(pixels, "SegFormer processor pixels")
        with torch.inference_mode():
            logits = self.model(pixel_values=pixels.to(self.device)).logits
        segmentation.validate_logits(logits, len(self.info["classes"]), ((self.request.imgsz + 3) // 4,) * 2)
        product = semantic_product(logits, image, self.request.confidence, self.info["classes"])
        product["report"]["logitsShape"] = list(logits.shape)
        return product

    def tile_probabilities(self, crops):
        """Per-tile softmax at tile pixel size; tiles are batched through one processor/forward call."""
        import torch
        import segmentation_runtime as segmentation

        for start in range(0, len(crops), TILE_BATCH):
            chunk = crops[start:start + TILE_BATCH]
            pixels = self.processor(images=chunk, return_tensors="pt")["pixel_values"]
            require(tuple(pixels.shape) == (len(chunk), 3, self.request.imgsz, self.request.imgsz), "unexpected SegFormer processor shape")
            finite_array(pixels, "SegFormer processor pixels")
            with torch.inference_mode():
                logits = self.model(pixel_values=pixels.to(self.device)).logits
            for i, crop in enumerate(chunk):
                one = logits[i:i + 1]
                segmentation.validate_logits(one, len(self.info["classes"]), ((self.request.imgsz + 3) // 4,) * 2)
                yield native_probabilities(one, crop.size)


def yolo_arrays(result, task, width, height, classes, threshold):
    require(tuple(result.orig_shape) == (height, width), "YOLO result has different native dimensions")
    report = dict(coordinates="native-pixels", normalized=False)
    if task == "classify":
        require(result.probs is not None, "YOLO classification returned no probabilities")
        scores = finite_array(result.probs.data, "YOLO class probabilities", limit=4096)
        require(scores.shape == (len(classes),) and np.all((scores >= 0) & (scores <= 1))
                and abs(float(scores.sum()) - 1) < 1e-3, "invalid YOLO classification probabilities")
        return dict(scores=scores.tolist()), report
    require(result.boxes is not None, "YOLO returned no boxes object (an empty boxes tensor is valid)")
    boxes = finite_array(result.boxes.xyxy, "YOLO boxes", empty=True)
    scores = finite_array(result.boxes.conf, "YOLO scores", empty=True)
    ids = finite_array(result.boxes.cls, "YOLO class IDs", empty=True)
    count = len(boxes)
    require(boxes.shape == (count, 4) and scores.shape == ids.shape == (count,) and count <= MAX_INSTANCES,
            "YOLO boxes/scores/classes shape mismatch or instance cap exceeded")
    require(np.all((scores >= threshold) & (scores <= 1) & (scores >= 0)), "invalid YOLO confidence values")
    require(np.all((ids >= 0) & (ids < len(classes)) & (ids == np.floor(ids))), "invalid YOLO class indices")
    require(np.all(boxes[:, 2:] >= boxes[:, :2]) and np.all(boxes >= -1e-3)
            and np.all(boxes <= np.array([width, height, width, height]) + 1e-3), "invalid YOLO box coordinates")
    data = dict(boxes=boxes, scores=scores, ids=ids)
    report["instances"] = count
    if task == "pose":
        require(result.keypoints is not None or count == 0, "YOLO pose returned detections without keypoints")
        if result.keypoints is not None:
            points = finite_array(result.keypoints.data, "YOLO keypoints", empty=count == 0)
            require(points.ndim == 3 and points.shape[0] == count and 1 <= points.shape[1] <= 1024
                    and points.shape[2] in (2, 3), "invalid YOLO keypoint shape")
            if points.shape[2] == 3:
                require(np.all((points[..., 2] >= 0) & (points[..., 2] <= 1)), "invalid keypoint confidence")
            require(np.all(points[..., :2] >= -1e-3) and np.all(points[..., :2] <= np.array([width, height]) + 1e-3),
                    "YOLO keypoints must use native image coordinates")
            data["keypoints"] = points
    if task == "segment":
        masks = getattr(result, "masks", None)
        require(masks is not None or count == 0, "YOLO segment returned detections without masks; refusing fabricated segmentation")
        data["masks"] = None if masks is None else finite_array(masks.data, "YOLO masks", empty=count == 0)
        if data["masks"] is not None:
            require(data["masks"].shape == (count, height, width), "YOLO masks must be native HxW and match box count (retina_masks=True)")
            require(np.all((data["masks"] >= 0) & (data["masks"] <= 1)), "invalid YOLO mask values")
    return data, report


def yolo_segmentation(data, width, height, classes):
    import segmentation_runtime as segmentation

    require(1 <= len(classes) <= 255, "YOLO label rasters allow 1..255 classes; 255 is no prediction")
    labels = np.full((height, width), 255, dtype=np.uint8)
    best = np.zeros((height, width), dtype=np.float32)
    if data["masks"] is not None:
        for mask, score, class_id in zip(data["masks"], data["scores"], data["ids"]):
            selected = (mask > 0.5) & ((score > best) | (labels == 255))
            labels[selected] = int(class_id)
            best[selected] = score
    confidence = np.where(labels != 255, np.maximum(1, np.rint(best * 255)), 0).astype(np.uint8)
    report = segmentation.coverage(labels, confidence, classes)
    report.update(segmentationType="instance", labelsNoPrediction=255,
                  labelsMeaning="Highest-confidence covering instance; ties keep first; 255 means no prediction",
                  maskMeaning="Maximum accepted instance confidence per native pixel, rounded *255; zero means no prediction")
    return labels, confidence, report


def yolo_preview(image, data, task, classes):
    # Pillow's bundled font keeps previews offline; no Ultralytics font download.
    result = image.copy()
    draw = ImageDraw.Draw(result)
    if task == "classify":
        scores = data["scores"]
        text = "\n".join(f"{classes[i]} {scores[i]:.3f}" for i in np.argsort(scores)[-5:][::-1])
        draw.text((4, 4), text, fill="white", stroke_width=1, stroke_fill="black")
        return result
    for box, score, class_id in zip(data["boxes"], data["scores"], data["ids"]):
        draw.rectangle(tuple(box), outline=(40, 230, 170), width=2)
        draw.text((float(box[0]), float(box[1])), f"{classes[int(class_id)]} {score:.3f}",
                  fill="white", stroke_width=1, stroke_fill="black")
    for points in data.get("keypoints", []):
        for point in points:
            if len(point) == 3 and point[2] < 0.5:
                continue
            x, y = float(point[0]), float(point[1])
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(255, 185, 40))
    return result


@contextmanager
def yolo_training_compatibility(weights):
    """Scoped additions for known YOLOv8 checkpoints retaining their criterion.

    Ultralytics 8.4.135 scans model/nn namespaces, omitting these training-only
    types. Their installed implementations have no custom unpickle hooks. Import
    only these exact classes; never resolve/import a checkpoint-supplied name or
    retry with weights_only=False. Other globals remain subject to the installed
    restricted Ultralytics loader. This CLI owns one sequential load per process.
    """
    import torch
    from ultralytics.utils.loss import BboxLoss, v8SegmentationLoss
    from ultralytics.utils.tal import TaskAlignedAssigner

    known = {
        "ultralytics.utils.loss.BboxLoss": BboxLoss,
        "ultralytics.utils.loss.v8SegmentationLoss": v8SegmentationLoss,
        "ultralytics.utils.tal.TaskAlignedAssigner": TaskAlignedAssigner,
    }
    needed = set(torch.serialization.get_unsafe_globals_in_checkpoint(str(weights)))
    names = sorted(needed & known.keys())
    with torch.serialization.safe_globals([known[name] for name in names]):
        yield dict(weightsOnly=True, compatibilityPolicy="yolov8-retained-criterion/v1", compatibilityGlobals=names)


@contextmanager
def yolo_checkpoint_path(weights):
    """Byte-identical private .pt copy for Ultralytics' suffix dispatch, never a conversion.

    Architecture admission occurs before this helper. Original weights stay
    unchanged; no unrestricted pickle fallback or checkpoint-selected import.
    """
    weights = Path(weights)
    require(weights.suffix.lower() in (".pt", ".pth"), "YOLO requires a recognized .pt/.pth checkpoint")
    if weights.suffix == ".pt":
        yield weights
        return
    with private_checkpoint_copy(weights, "checkpoint.pt") as target:
        yield target


@contextmanager
def private_checkpoint_copy(weights, name):
    """Byte-identical private copy under a neutral filename in a 0700 directory.

    Used for suffix dispatch (YOLO) and to keep a loader from matching a user's
    filename against any download/registry table (RF-DETR). Never a conversion.
    """
    weights = Path(weights)
    before = weights.stat()
    require(0 < before.st_size <= MAX_WEIGHTS_BYTES, "Checkpoint exceeds copy size limit")
    with tempfile.TemporaryDirectory(prefix="glass-checkpoint-") as root:
        target = Path(root) / name
        digest, copied = hashlib.sha256(), 0
        with weights.open("rb") as source, target.open("xb") as destination:
            while block := source.read(1024 * 1024):
                copied += len(block)
                require(copied <= before.st_size, "Checkpoint changed during compatibility copy")
                digest.update(block)
                destination.write(block)
        after = weights.stat()
        require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
                (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) and copied == before.st_size,
                "Checkpoint changed during compatibility copy")
        require(digest.hexdigest() == sha256(weights), "Checkpoint changed during compatibility copy")
        yield target


class YoloAdapter:
    def __init__(self, request):
        # Must precede import; never fall back to unrestricted pickle loading.
        os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", ULTRALYTICS_SAFE_LOAD="true")
        import torch
        import ultralytics
        import ultralytics.nn.tasks as tasks
        import segmentation_runtime as segmentation

        require(getattr(tasks, "SAFE_LOAD", False) and getattr(getattr(tasks, "_SafeLoad", None), "SUPPORTED", False),
                "installed Ultralytics/PyTorch must support safe checkpoint loading; use an explicit adapter")
        self.request = request
        self.device = segmentation.select_device(request.device)
        torch.set_num_threads(2)
        with yolo_checkpoint_path(request.weights) as load_path:
            with yolo_training_compatibility(load_path) as safe_load:
                self.model = ultralytics.YOLO(str(load_path), verbose=False)
        architecture = type(self.model.model).__name__
        supported = {"DetectionModel": "detect", "SegmentationModel": "segment",
                     "ClassificationModel": "classify", "PoseModel": "pose"}
        require(architecture in supported and self.model.task == supported[architecture],
                f"Unsupported Ultralytics architecture/task {architecture}/{self.model.task}; explicit adapter required")
        check_kind(self.model.task, request.output)
        names = self.model.names
        names = dict(enumerate(names)) if isinstance(names, (list, tuple)) else names
        require(isinstance(names, dict), "YOLO class names must be a contiguous mapping")
        names = {int(k): str(v) for k, v in names.items()}
        require(set(names) == set(range(len(names))) and 1 <= len(names) <= 4096, "invalid YOLO classes")
        classes = [names[i] for i in range(len(names))]
        if self.model.task == "segment":
            require(len(classes) <= 255, "YOLO segmentation supports at most 255 classes; label 255 is reserved")
        self.info = dict(framework="ultralytics", task=self.model.task, architecture=architecture,
                         classes=classes, device=self.device, adapter="ultralytics", version=ultralytics.__version__,
                         safeLoad=safe_load,
                         preprocessing="Ultralytics checkpoint/runtime; RGB PIL input; retina masks for segmentation",
                         assumptions=["Class names and task come from the supported checkpoint class and Ultralytics runtime.",
                                      "Instance overlap keeps the highest confidence, ties keep first; confidence is an instance score.",
                                      "Pose preview draws keypoints above 0.5 confidence, without assuming a skeleton; JSON retains all keypoints."])

    def predict(self, frame, image):
        import segmentation_runtime as segmentation

        maximum = min(MAX_INSTANCES, MAX_ELEMENTS // (frame.width * frame.height))
        results = self.model.predict(source=image, imgsz=self.request.imgsz, conf=self.request.confidence,
                                     device=self.device, batch=1, max_det=maximum, retina_masks=True,
                                     verbose=False, save=False, save_txt=False, save_crop=False, show=False)
        require(len(results) == 1, "YOLO must return exactly one result per input frame")
        result = results[0].cpu()
        task, classes = self.info["task"], self.info["classes"]
        data, report = yolo_arrays(result, task, frame.width, frame.height, classes, self.request.confidence)
        payload = dict(predictions=result.summary(normalize=False, decimals=8))
        if task == "classify":
            payload["classScores"] = data["scores"]
            report["confidenceThreshold"] = "not applied to classification scores"
        report["maxDet"] = maximum
        report["detectionsMayBeCapped"] = task != "classify" and report.get("instances", 0) >= maximum
        json_bytes(payload)
        if task == "segment":
            labels, mask, stats = yolo_segmentation(data, frame.width, frame.height, classes)
            report.update(stats)
            return dict(labels=labels, confidence=mask, preview=segmentation.semantic_overlay(image, labels, mask, len(classes)),
                        payload=payload, report=report)
        return dict(preview=yolo_preview(image, data, task, classes), payload=payload, report=report)


    def tile_instances(self, crops, threshold):
        """Detections per tile in tile pixels, with the tile's Ultralytics summary rows."""
        task, classes = self.info["task"], self.info["classes"]
        require(task in ("segment", "detect"), f"tiling supports YOLO detection/segmentation, not {task}")
        maximum = min(MAX_INSTANCES, MAX_ELEMENTS // max(c.size[0] * c.size[1] for c in crops))
        out = []
        for start in range(0, len(crops), TILE_BATCH):
            chunk = crops[start:start + TILE_BATCH]
            results = self.model.predict(source=chunk, imgsz=self.request.imgsz, conf=threshold, device=self.device,
                                         batch=len(chunk), max_det=maximum, retina_masks=True, verbose=False,
                                         save=False, save_txt=False, save_crop=False, show=False)
            require(len(results) == len(chunk), "YOLO must return one result per tile")
            for crop, result in zip(chunk, results):
                width, height = crop.size
                result = result.cpu()
                data, report = yolo_arrays(result, task, width, height, classes, threshold)
                rows = result.summary(normalize=False, decimals=8)
                require(len(rows) == len(data["boxes"]), "YOLO summary rows differ from its boxes")
                out.append(dict(boxes=data["boxes"], scores=data["scores"], ids=data["ids"], masks=data.get("masks"),
                                rows=rows, capped=report["instances"] >= maximum))
        return out


class DepthAnythingAdapter:
    def __init__(self, request):
        import depth_anything_export as depth_runtime

        check_kind("depth", request.output)
        profile = request.model_id or depth_runtime.parser().get_default("model")
        require(profile in depth_runtime.MODELS, f"unsupported pinned Depth Anything modelId {profile!r}; choose da3-small")
        require(request.device in ("auto", "cpu", "cuda", "mps"), "pinned Depth Anything loader does not accept indexed devices")
        # The official transformer requires patch-size multiples; 512 becomes 504.
        # Larger requests (e.g. the shared 1024 px model-resolution choice) clamp to the 1008 ceiling.
        resolution = min(request.imgsz, 1008) // 14 * 14
        require(resolution >= 140, "Depth Anything imgsz must be at least 140 (a multiple of 14 up to 1008)")
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        args = SimpleNamespace(repo=depth_runtime.parser().get_default("repo"), model=profile,
                               device=request.device, threads=2, offline=True)
        self.model, runtime = depth_runtime.load_model(args)
        self.resolution = resolution
        self.info = dict(framework="depth-anything-3", task="depth", architecture=profile, classes=[],
                         device=runtime["device"], adapter="depth-anything", runtime=runtime,
                         modelId=profile, checkpointSha256=runtime["checkpointSha256"],
                         checkpointKey="@".join(depth_runtime.MODELS[profile]),
                         modelRepository=depth_runtime.MODELS[profile][0], modelRevision=depth_runtime.MODELS[profile][1],
                         codeRevision=depth_runtime.CODE_REVISION, processResolution=resolution, offline=True,
                         windowSize=1, units="relative", metric=False,
                         assumptions=["Pinned official network and processors, offline cached weights only.",
                                      "Single-frame windows avoid mixed-size center crops; each frame has an independent relative scale.",
                                      "imgsz rounds down to a multiple of 14; native output uses mask-aware bilinear resize.",
                                      "Raw confidence is a model score, not a probability; PNG confidence is empirical rank.",
                                      "No confidence filtering or metric calibration is applied."])

    def predict(self, frame, image):
        prediction = self.model.inference([str(frame.input)], process_res=self.resolution,
                                         process_res_method="upper_bound_resize", infer_gs=False,
                                         use_ray_pose=False, ref_view_strategy="middle", export_dir=None)
        depths = finite_array(prediction.depth, "Depth Anything output")
        require(depths.ndim == 3 and depths.shape[0] == 1, "Depth Anything returned a different frame count/shape")
        require(not bool(prediction.is_metric), "unexpected metric prediction from relative Depth Anything profile")
        confidences = prediction.conf
        if confidences is not None:
            confidences = finite_array(confidences, "Depth Anything confidence output")
            require(confidences.shape == depths.shape, "Depth Anything confidence frame count/shape mismatch")
        product = depth_product(depths[0], image, None if confidences is None else confidences[0])
        product["report"]["windowIndex"] = frame.key
        return product


def onnx_input_shape(shape, layout, size):
    require(len(shape) == 4, f"ONNX input requires rank 4 RGB, got {shape}")
    channel_axis = 1 if layout == "NCHW" else 3
    spatial_axes = (2, 3) if layout == "NCHW" else (1, 2)
    result = []
    for i, dim in enumerate(shape):
        fixed = isinstance(dim, int)
        require(not fixed or dim > 0, f"ONNX input has invalid dimension {dim}")
        if i == 0:
            require(not fixed or dim == 1, "ONNX input fixed batch must be 1; multi-frame batches need an adapter")
            result.append(1)
        elif i == channel_axis:
            require(not fixed or dim == 3, "ONNX configured input layout requires exactly three RGB channels")
            result.append(3)
        else:
            result.append(dim if fixed else size)
    require(all(1 <= result[i] <= 2048 for i in spatial_axes), "ONNX input spatial dimensions exceed 2048")
    return tuple(result), result[spatial_axes[1]], result[spatial_axes[0]]


def normalize_onnx(image, options, width, height, dtype):
    rgb = np.asarray(image.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float64)
    values = (rgb * options["scale"] - np.asarray(options["mean"])) / np.asarray(options["std"])
    finite_array(values, "normalized ONNX input")
    if np.dtype(dtype).kind in "ui":
        limits = np.iinfo(dtype)
        require(np.all((values >= limits.min) & (values <= limits.max)) and np.all(np.abs(values - np.rint(values)) < 1e-6),
                "integer ONNX input normalization must produce representable integers; configure scale/mean/std explicitly")
        values = np.rint(values)
    with np.errstate(over="ignore", invalid="ignore"):
        values = values.astype(dtype)
    finite_array(values, "cast ONNX input")
    if options["layout"] == "NCHW":
        values = np.moveaxis(values, -1, 0)
    return np.ascontiguousarray(values[None])


def check_onnx_output_shape(shape, task, layout):
    require(len(shape) <= 8 and all(not isinstance(n, int) or n > 0 for n in shape), "invalid ONNX output shape")
    if all(isinstance(n, int) for n in shape):
        require(math.prod(shape) <= (MAX_JSON_ELEMENTS if task == "tensor" else MAX_ELEMENTS), "ONNX declared output exceeds element cap")
    if task == "tensor":
        return
    require(len(shape) in ((2, 3, 4) if task == "depth" else (4,)),
            f"ONNX {task} declared output has unsupported rank {len(shape)}")
    if len(shape) >= 3:
        require(not isinstance(shape[0], int) or shape[0] == 1, "ONNX declared output batch must be 1")
    if len(shape) == 4:
        channels = shape[1 if layout == "NCHW" else 3]
        allowed = range(1, 257) if task == "segment" else (1, 3) if task == "image" else (1,)
        require(not isinstance(channels, int) or channels in allowed, f"ONNX {task} output channel count is incompatible with outputLayout")


class OnnxAdapter:
    def __init__(self, request):
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise Refusal("onnxruntime is missing; install it in the selected Python environment") from error
        self.request, self.options = request, request.onnx
        task = "segment" if self.options["task"] == "segmentation" else self.options["task"]
        check_kind(task, request.output, has_confidence=False)
        device = request.device
        if device in ("auto", "cpu"):
            providers, actual = ["CPUExecutionProvider"], "cpu"
        elif device == "cuda" or device.startswith("cuda:") or device.isdigit():
            require("CUDAExecutionProvider" in ort.get_available_providers(), "ONNX CUDA provider is unavailable")
            index = int(device.split(":")[-1]) if device != "cuda" else 0
            providers, actual = [("CUDAExecutionProvider", {"device_id": index}), "CPUExecutionProvider"], f"cuda:{index}"
        else:
            raise Refusal("ONNX device must be auto/cpu or an available CUDA provider; MPS is unsupported")
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 2
        settings.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(request.weights), sess_options=settings, providers=providers)
        self.session.disable_fallback()
        if actual.startswith("cuda"):
            require(self.session.get_providers()[0] == "CUDAExecutionProvider", "ONNX CUDA provider failed to initialize")
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        require(len(inputs) == 1, "ONNX multiinput model requires configured compatible values for every input; v1 supports one RGB input only")
        require(not self.session.get_overridable_initializers(), "ONNX overridable initializer inputs need an explicit compatible-input adapter")
        self.input = inputs[0]
        require(not self.options["inputName"] or self.options["inputName"] == self.input.name, "onnx.inputName does not name the sole input")
        name = self.options["outputName"]
        require(bool(name) or len(outputs) == 1, "ONNX has multiple outputs; configure onnx.outputName")
        selected = [out for out in outputs if out.name == name] if name else outputs
        require(len(selected) == 1, "onnx.outputName does not name a model output")
        self.output = selected[0]
        dtypes = {"tensor(float)": np.float32, "tensor(float16)": np.float16,
                  "tensor(double)": np.float64, "tensor(uint8)": np.uint8, "tensor(int8)": np.int8}
        require(self.input.type in dtypes, f"unsupported ONNX input dtype {self.input.type}")
        require(self.output.type.startswith("tensor("), "ONNX output must be a numeric tensor")
        self.dtype = dtypes[self.input.type]
        self.shape, self.width, self.height = onnx_input_shape(self.input.shape, self.options["layout"], request.imgsz)
        output_shape = self.output.shape
        check_onnx_output_shape(output_shape, task, self.options["outputLayout"])
        self.info = dict(framework="onnxruntime", task=task, architecture="configured-onnx-graph", classes=[],
                         device=actual, adapter="onnx", version=ort.__version__, providers=self.session.get_providers(),
                         preprocessing=dict(self.options, resize="bilinear-stretch", color="RGB", effectiveInputShape=list(self.shape)),
                         input=dict(name=self.input.name, shape=self.input.shape, dtype=self.input.type),
                         selectedOutput=dict(name=self.output.name, shape=output_shape, dtype=self.output.type),
                         assumptions=["Task, RGB normalization and layouts are caller configuration, not inferred training metadata.",
                                      "Fixed model input sizes override imgsz; dynamic spatial axes use imgsz. Batch is always 1.",
                                      "Segmentation means logits: softmax for multiple channels, sigmoid for one channel. Class names are numeric.",
                                      "Depth means positive relative depth; metric scale and inverse-depth interpretation are not inferred.",
                                      "Image outputs mean RGB/gray uint8 or floating [0,1]; tensor outputs have no spatial semantics.",
                                      "Auto uses CPU; CUDA sessions may place unsupported operators on CPU. No external input values are guessed."])

    def predict(self, frame, image):
        pixels = normalize_onnx(image, self.options, self.width, self.height, self.dtype)
        require(pixels.shape == self.shape, "ONNX preprocessed input shape mismatch")
        results = self.session.run([self.output.name], {self.input.name: pixels})
        require(len(results) == 1, "ONNX returned a different output count")
        output = finite_array(results[0], "ONNX output")
        require(output.ndim == len(self.output.shape) and all(not isinstance(n, int) or n == got
                for n, got in zip(self.output.shape, output.shape)), "ONNX actual output conflicts with declared shape")
        task, layout = self.info["task"], self.options["outputLayout"]
        if task == "segment":
            product, classes = onnx_segmentation(output, layout, image, self.request.confidence)
            require(not self.info["classes"] or self.info["classes"] == classes, "ONNX class count changed across frames")
            self.info["classes"] = classes
            return product
        if task == "depth":
            if output.ndim == 2:
                depth = output
            elif output.ndim == 3:
                require(output.shape[0] == 1, "ONNX depth rank 3 must be [1,H,W]")
                depth = output[0]
            else:
                chw = onnx_chw(output, layout, "ONNX depth")
                require(chw.shape[0] == 1, "ONNX depth requires one output channel")
                depth = chw[0]
            return depth_product(depth, image)
        if task == "image":
            chw = onnx_chw(output, layout, "ONNX image")
            require(chw.shape[0] in (1, 3), "ONNX image output must have one or three channels")
            if output.dtype == np.uint8:
                codes = np.moveaxis(chw, 0, -1)
            else:
                require(output.dtype.kind == "f" and np.all((chw >= 0) & (chw <= 1)),
                        "ONNX floating image output must be in [0,1]; configure an explicit decoding adapter")
                codes = np.rint(np.moveaxis(chw, 0, -1) * 255).astype(np.uint8)
            native = Image.fromarray(codes[..., 0] if codes.shape[-1] == 1 else codes).convert("RGB")
            native = native.resize(image.size, Image.Resampling.BILINEAR)
            return dict(preview=native, image=native, report=dict(outputShape=list(output.shape), resize="bilinear", channels="RGB"))
        require(output.size <= MAX_JSON_ELEMENTS, f"JSON tensor exceeds {MAX_JSON_ELEMENTS} elements; specialized adapter required")
        return dict(preview=image.copy(), payload=dict(tensor=dict(shape=list(output.shape), dtype=str(output.dtype),
                    data=output.tolist())), report=dict(previewMeaning="source RGB; tensor has no spatial preview", outputShape=list(output.shape)))

    def tile_probabilities(self, crops):
        """ONNX segmentation logits per tile (batch 1), resized to tile pixels before softmax."""
        import torch

        require(self.info["task"] == "segment", "tiling supports ONNX segmentation only")
        for crop in crops:
            pixels = normalize_onnx(crop, self.options, self.width, self.height, self.dtype)
            require(pixels.shape == self.shape, "ONNX preprocessed input shape mismatch")
            output = finite_array(self.session.run([self.output.name], {self.input.name: pixels})[0], "ONNX output")
            chw = onnx_chw(output, self.options["outputLayout"], "ONNX segmentation logits")
            require(chw.dtype.kind == "f" and 1 <= chw.shape[0] <= 256,
                    "ONNX segmentation requires floating logits with 1..256 channels; label maps need a dedicated adapter")
            if chw.shape[0] == 1:
                chw = np.concatenate((np.zeros_like(chw), chw), axis=0)
            classes = [f"class {i}" for i in range(len(chw))]
            require(not self.info["classes"] or self.info["classes"] == classes, "ONNX class count changed across tiles")
            self.info["classes"] = classes
            yield native_probabilities(torch.from_numpy(np.array(chw, dtype=np.float32, copy=True))[None], crop.size)


RFDETR_SAFE_LOAD_POLICY = "rfdetr-lightning-container/v1"
RFDETR_POSITION_KEY = "backbone.0.encoder.encoder.embeddings.position_embeddings"


class RfdetrUnavailable(Refusal):
    """A recognized RF-DETR checkpoint whose runtime is absent from this interpreter."""

    def __init__(self, signature, message):
        super().__init__(message)
        self.signature = signature


def rfdetr_container(weights):
    """Strict weights_only load of a PyTorch-Lightning RF-DETR container, or None.

    Supported containers (rfdetr >= 1.7 training stack) hold only tensors, dicts,
    lists and scalars, so the static scanner must report no unsafe globals. No
    class is ever added to the allow-list and there is no unrestricted retry;
    a container that needs one is refused here, before any loader sees it.
    """
    import torch

    try:
        needed = sorted(torch.serialization.get_unsafe_globals_in_checkpoint(str(weights)))
    except Exception as error:
        raise Refusal("Unrecognized .pt/.pth checkpoint; provide an explicit architecture adapter") from error
    require(not needed, f"RF-DETR containers must load with weights_only=True and no added globals; checkpoint references {needed[:5]}")
    blob = torch.load(str(weights), map_location="cpu", weights_only=True)
    if not (isinstance(blob, Mapping) and isinstance(blob.get("rfdetr_version"), str)
            and isinstance(blob.get("model_name"), str) and blob["model_name"].strip()):
        return None
    return blob, dict(weightsOnly=True, compatibilityPolicy=RFDETR_SAFE_LOAD_POLICY, compatibilityGlobals=[])


def rfdetr_weights(blob):
    """Network tensors and their origin: `model` (EMA when best_total_source says so) or `state_dict`."""
    state, key = blob.get("model"), "model"
    if not (isinstance(state, Mapping) and state):
        raw, prefix = blob.get("state_dict"), "model."
        require(isinstance(raw, Mapping) and raw, "RF-DETR checkpoint has neither model nor state_dict tensors")
        state, key = {k[len(prefix):]: v for k, v in raw.items() if isinstance(k, str) and k.startswith(prefix)}, "state_dict"
        require(state, "RF-DETR state_dict has no model.-prefixed tensors")
    require(all(isinstance(k, str) and hasattr(v, "shape") and hasattr(v, "dtype") for k, v in state.items()),
            "RF-DETR weights must be a mapping of named tensors")
    source = blob.get("best_total_source")
    return dict(state), key, source if isinstance(source, str) else None


def rfdetr_signature(blob, state):
    """Checkpoint-declared identity; never inferred from the filename."""
    args = blob.get("args") if isinstance(blob.get("args"), Mapping) else {}
    names = args.get("class_names")
    names = [n for n in names if isinstance(n, str)] if isinstance(names, (list, tuple)) else None
    head = state.get("class_embed.weight")
    slots = int(head.shape[0]) if getattr(head, "ndim", 0) == 2 else None
    step, lightning = blob.get("global_step"), blob.get("pytorch-lightning_version")
    return dict(modelName=blob["model_name"].strip(), version=blob["rfdetr_version"], classNames=names, classSlots=slots,
                task="segment" if any(k.startswith("segmentation_head.") for k in state) else "detect",
                globalStep=step if type(step) is int else None, lightningVersion=lightning if isinstance(lightning, str) else None)


def rfdetr_checkpoint_resolution(blob):
    """Square input size the checkpoint was trained at (rfdetr >= 1.11 saves model_config), or None."""
    config = blob.get("model_config")
    value = config.get("resolution") if isinstance(config, Mapping) else None
    return value if type(value) is int and value > 0 else None


def rfdetr_line(version):
    """(major, minor) of an rfdetr version string such as 1.11.2 or 1.10.1-double, or None."""
    match = re.match(r"\s*(\d+)\.(\d+)(?:\D|$)", version) if isinstance(version, str) else None
    return (int(match.group(1)), int(match.group(2))) if match else None


def rfdetr_handoff_card(error):
    signature = error.signature
    names = signature["classNames"]
    slots = signature["classSlots"]
    classes = names if names and slots and len(names) == slots - 1 else [f"class {i}" for i in range(slots - 1)] if slots and slots > 1 else None
    return dict(ok=False, supported=False, framework="rfdetr", task=signature["task"], architecture=signature["modelName"],
                version=signature["version"], classes=classes, requiresInterpreter="rfdetr", reason=str(error)[:4000])


class RfdetrAdapter:
    def __init__(self, request, container=None):
        # Offline: the backbone constructor may otherwise consult the Hugging Face hub.
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        import torch
        import segmentation_runtime as segmentation

        loaded = container if container is not None else rfdetr_container(request.weights)
        require(loaded is not None, "Not an RF-DETR checkpoint: expected rfdetr_version and model_name keys")
        blob, safe_load = loaded
        state, weights_key, weights_source = rfdetr_weights(blob)
        signature = rfdetr_signature(blob, state)
        model_name = signature["modelName"]
        try:
            import importlib.metadata as metadata
            import rfdetr.variants as variants
            from rfdetr.detr import RFDETR
        except ImportError as error:
            raise RfdetrUnavailable(signature, f"RF-DETR checkpoint recognized ({model_name}, rfdetr {signature['version']}); "
                                    "the rfdetr package is not installed in this interpreter. Probe and run it with the "
                                    "RF-DETR interpreter (SPLAT_STUDIO_RFDETR_PYTHON).") from error
        runtime_version = metadata.version("rfdetr")
        # Each rfdetr minor line runs in its own interpreter (the Studio picks it from the
        # checkpoint's rfdetr_version). An older line may build the network but decode it
        # differently, so a checkpoint never silently runs on a release older than its own.
        have, need = rfdetr_line(runtime_version), rfdetr_line(signature["version"])
        if have and need and have < need:
            line = "%d.%d" % need
            raise Refusal(f"{model_name} was written by rfdetr {signature['version']}; this interpreter has rfdetr {runtime_version}. "
                          f"Run it with the rfdetr {line} interpreter (~/.venvs/rfdetr-{line}, SPLAT_STUDIO_RFDETR_PYTHON_{line.replace('.', '_')}).")
        require(model_name in getattr(variants, "__all__", ()) and hasattr(variants, model_name),
                f"Unknown RF-DETR variant {model_name!r} for installed rfdetr {runtime_version}; a filename is not an architecture")
        require(signature["classSlots"] is not None and signature["classSlots"] >= 2,
                "RF-DETR checkpoint lacks a class_embed head; cannot determine its classes")
        extra = {}
        position = state.get(RFDETR_POSITION_KEY)
        if getattr(position, "ndim", 0) == 3:
            grid = math.isqrt(int(position.shape[1]) - 1)
            require(grid * grid + 1 == int(position.shape[1]), "RF-DETR positional embeddings are not a square grid")
            extra["positional_encoding_size"] = grid  # Load the trained grid exactly; no resampling of weights.
        self.request = request
        self.device = segmentation.select_device(request.device)
        torch.set_num_threads(2)
        # A neutral filename keeps rfdetr's download/MD5 registry lookups inert; the
        # bytes were already verified to need no unsafe globals, so rfdetr's own
        # loader succeeds on its strict weights_only=True attempt (trust_checkpoint=False).
        with private_checkpoint_copy(request.weights, "checkpoint.pth") as load_path:
            try:
                self.wrapper = RFDETR.from_checkpoint(str(load_path), trust_checkpoint=False, device=self.device, **extra)
            except Refusal:
                raise
            except Exception as error:
                raise Refusal(f"rfdetr {runtime_version} could not build {model_name} from the checkpoint: {str(error)[:1500]}") from error
        module = self.wrapper.model.model
        current = module.state_dict()
        missing, unexpected = sorted(set(state) - set(current)), sorted(set(current) - set(state))
        require(not missing and not unexpected,
                f"RF-DETR strict state-dict check failed: missing {missing[:5]}, unexpected {unexpected[:5]}")
        mismatched = [k for k in state if tuple(current[k].shape) != tuple(state[k].shape)
                      or not torch.equal(current[k].detach().cpu(), state[k])]
        require(not mismatched, f"rfdetr adapted {len(mismatched)} tensors while loading (e.g. {mismatched[:3]}); refusing inexact weights")
        config = self.wrapper.model_config
        task = "segment" if bool(getattr(config, "segmentation_head", False)) else "detect"
        require(not getattr(config, "use_grouppose_keypoints", False)
                and not any(getattr(config, "num_keypoints_per_class", None) or []),
                "RF-DETR keypoint variants are not supported by this adapter (KeyPoints output)")
        check_kind(task, request.output)
        num_classes = int(config.num_classes)
        require(signature["classSlots"] == num_classes + 1, "RF-DETR class head does not match the constructed configuration")
        names = signature["classNames"]
        if names and len(names) == num_classes:
            classes, names_source = list(names), "args.class_names"
        else:
            classes, names_source = [f"class {i}" for i in range(num_classes)], "generated (checkpoint args carry no matching class_names)"
        self.wrapper.model.class_names = list(classes)
        if task == "segment":
            require(num_classes <= 255, "RF-DETR segmentation supports at most 255 classes; label 255 is reserved")
        patch, windows = int(config.patch_size), int(getattr(config, "num_windows", 1) or 1)
        block = patch * windows
        trained = rfdetr_checkpoint_resolution(blob)
        if trained is not None:
            # The checkpoint records the resolution it was trained at; run there, not at the node's imgsz.
            require(trained % block == 0 and trained >= 96,
                    f"checkpoint model_config.resolution {trained} is not a multiple of {block} that is at least 96")
            self.resolution, resolution_source = trained, "checkpoint model_config.resolution"
        else:
            self.resolution, resolution_source = request.imgsz // block * block, "request imgsz rounded down to the block size"
        require(self.resolution >= 96, f"imgsz must round down to a multiple of {block} that is at least 96 for {model_name}")
        self.num_select = int(getattr(config, "num_select", MAX_INSTANCES))
        self.info = dict(framework="rfdetr", task=task, architecture=model_name, classes=classes, device=self.device,
                         adapter="rfdetr", version=signature["version"], rfdetrVersion=runtime_version, safeLoad=safe_load,
                         weightsKey=weights_key, weightsSource=weights_source, checkpointGlobalStep=signature["globalStep"],
                         lightningVersion=signature["lightningVersion"], classNamesSource=names_source,
                         stateDict=dict(strict=True, tensors=len(state), missing=[], unexpected=[], mismatched=[]),
                         nativeResolution=int(config.resolution), processResolution=self.resolution, blockSize=block,
                         checkpointResolution=trained, resolutionSource=resolution_source, requestedImgsz=request.imgsz,
                         positionalEncodingSize=int(config.positional_encoding_size),
                         checkpointPositionalGrid=extra.get("positional_encoding_size"),
                         numQueries=int(config.num_queries), numSelect=self.num_select, offline=True,
                         preprocessing=f"rfdetr predict: RGB PIL input, bilinear resize to {self.resolution}x{self.resolution} without antialias, ImageNet mean/std; boxes and masks mapped to native size by rfdetr",
                         assumptions=["Architecture comes from the checkpoint's model_name and rfdetr's own variant construction; class count from the class_embed head; class names from args.class_names when they match.",
                                      "Every network tensor equals the checkpoint tensor (strict, exact); the trained positional grid is loaded as-is.",
                                      "rfdetr keeps detections with score > confidence among its top num_select (query, class) pairs; one query may yield several class instances.",
                                      "Instance overlap keeps the highest confidence, ties keep first; confidence is an instance score, not a semantic softmax.",
                                      ("The checkpoint's recorded training resolution is used; the node's imgsz is ignored for this model." if trained is not None else
                                       "imgsz rounds down to a multiple of patch_size*num_windows; results depend on the chosen resolution relative to training.")])
        del state, blob, current

    def predict(self, frame, image):
        import segmentation_runtime as segmentation

        detections = self.wrapper.predict(image, threshold=self.request.confidence, shape=(self.resolution, self.resolution),
                                          include_source_image=False)
        task, classes = self.info["task"], self.info["classes"]
        data, report = rfdetr_arrays(detections, task, frame.width, frame.height, classes, self.request.confidence)
        report.update(maxDet=self.num_select, detectionsMayBeCapped=report["selected"] >= self.num_select,
                      processResolution=self.resolution, coordinates="native-pixels", normalized=False)
        payload = dict(predictions=rfdetr_predictions(data, task, classes))
        json_bytes(payload)
        if task == "segment":
            labels, mask, stats = yolo_segmentation(data, frame.width, frame.height, classes)
            report.update(stats, maskReference="report.assets.labels and report.assets.confidence hold the merged instance rasters; per-instance masks are summarized in predictions")
            return dict(labels=labels, confidence=mask, preview=segmentation.semantic_overlay(image, labels, mask, len(classes)),
                        payload=payload, report=report)
        return dict(preview=yolo_preview(image, data, task, classes), payload=payload, report=report)


def rfdetr_tile_instances(adapter, crops, threshold):
    """RF-DETR detections per tile (tile pixels) with the same rows untiled runs emit."""
    task, classes = adapter.info["task"], adapter.info["classes"]
    out = []
    for start in range(0, len(crops), TILE_BATCH):
        chunk = crops[start:start + TILE_BATCH]
        detections = adapter.wrapper.predict(chunk if len(chunk) > 1 else chunk[0], threshold=threshold,
                                             shape=(adapter.resolution, adapter.resolution), include_source_image=False)
        detections = detections if isinstance(detections, list) else [detections]
        require(len(detections) == len(chunk), "RF-DETR must return one result per tile")
        for crop, found in zip(chunk, detections):
            data, report = rfdetr_arrays(found, task, crop.size[0], crop.size[1], classes, threshold)
            out.append(dict(boxes=data["boxes"], scores=data["scores"], ids=data["ids"], masks=data.get("masks"),
                            rows=rfdetr_predictions(data, task, classes), capped=report["selected"] >= adapter.num_select))
    return out


def rfdetr_arrays(detections, task, width, height, classes, threshold):
    """Validate supervision Detections in native pixels; drop the no-object slot; clip boxes."""
    boxes = np.asarray(detections.xyxy, dtype=np.float64)
    scores = np.asarray(detections.confidence if detections.confidence is not None else [], dtype=np.float64)
    ids = np.asarray(detections.class_id if detections.class_id is not None else [], dtype=np.float64)
    selected = len(boxes)
    require(boxes.shape == (selected, 4) and scores.shape == ids.shape == (selected,), "RF-DETR boxes/scores/classes shape mismatch")
    for value, name in ((boxes, "RF-DETR boxes"), (scores, "RF-DETR scores"), (ids, "RF-DETR class IDs")):
        finite_array(value, name, empty=True)
    require(np.all(ids == np.floor(ids)) and np.all(ids >= 0) and np.all(ids <= len(classes)), "invalid RF-DETR class indices")
    masks = None
    if task == "segment":
        masks = getattr(detections, "mask", None)
        require(masks is not None or selected == 0, "RF-DETR segment returned detections without masks; refusing fabricated segmentation")
        if masks is not None:
            masks = np.asarray(masks)
            require(masks.shape == (selected, height, width), "RF-DETR masks must be native HxW and match the detection count")
            if masks.dtype != np.bool_:
                finite_array(masks, "RF-DETR masks", empty=selected == 0)
                require(np.all((masks >= 0) & (masks <= 1)), "invalid RF-DETR mask values")
    keep = ids < len(classes)  # index == len(classes) is rfdetr's no-object slot
    background = int(selected - np.count_nonzero(keep))
    boxes, scores, ids = boxes[keep], scores[keep], ids[keep]
    if masks is not None:
        masks = masks[keep]
    count = len(boxes)
    require(count <= MAX_INSTANCES, "RF-DETR instance cap exceeded")
    require(np.all((scores >= threshold) & (scores <= 1) & (scores >= 0)), "invalid RF-DETR confidence values")
    limits = np.array([width, height, width, height], dtype=np.float64)
    clipped = np.clip(boxes, 0, limits)
    clipped_count = int(np.count_nonzero(np.any(np.abs(clipped - boxes) > 1e-3, axis=1)))
    require(np.all(clipped[:, 2:] >= clipped[:, :2]), "invalid RF-DETR box coordinates")
    data = dict(boxes=clipped, scores=scores, ids=ids)
    if task == "segment":
        data["masks"] = masks
    report = dict(selected=int(selected), instances=count, backgroundSlotDropped=background, boxesClipped=clipped_count,
                  thresholdSemantics="rfdetr keeps score > confidence")
    return data, report


def rfdetr_predictions(data, task, classes):
    rows = []
    for index, (box, score, class_id) in enumerate(zip(data["boxes"], data["scores"], data["ids"])):
        row = dict(name=classes[int(class_id)], **{"class": int(class_id)}, confidence=round(float(score), 8),
                   box=dict(x1=round(float(box[0]), 3), y1=round(float(box[1]), 3), x2=round(float(box[2]), 3), y2=round(float(box[3]), 3)))
        if task == "segment" and data.get("masks") is not None:
            row["maskPixels"] = int(np.count_nonzero(data["masks"][index] > 0.5))
        rows.append(row)
    return rows


def tiled_predict(adapter, frame, image, request):
    """Tiled inference with the same product contract as adapter.predict (native-frame coordinates).

    Instance models run per tile at the model input size, map boxes/masks/polygons into frame
    pixels, apply per-class gates, drop seam-cut duplicates the neighbouring overlap covers,
    then class-aware NMS (or stitch) across tiles. Semantic models blend per-tile softmax
    over the overlaps (no hard seams) before argmax.
    """
    import segmentation_runtime as segmentation

    tiling = request.tiling
    width, height = frame.width, frame.height
    grid = tiles.tile_grid(width, height, *tiling["grid"], tiling["overlap"])
    card = tiles.grid_card(grid, width, height, tiling)
    crops = [image.crop((t.x0, t.y0, t.x1, t.y1)) for t in grid]
    task = adapter.info["task"]
    if hasattr(adapter, "tile_probabilities") and task == "segment":
        stitcher = None
        for tile, probs in zip(grid, adapter.tile_probabilities(crops)):
            if stitcher is None:
                classes = adapter.info["classes"]
                require(width * height * len(classes) <= MAX_ELEMENTS, "native segmentation probabilities exceed element cap; use smaller frames")
                stitcher = tiles.SemanticStitcher(grid, width, height, len(classes), tiles.effective_merge(tiling["merge"], "semantic"))
            stitcher.add(tile, probs)
        classes = adapter.info["classes"]
        labels, confidence = stitcher.result()
        mask = tiles.semantic_mask(labels, confidence, classes, request.confidence, tiling)
        report = segmentation.coverage(labels, mask, classes)
        report.update(confidence=dict(min=float(confidence.min()), max=float(confidence.max()), mean=float(confidence.mean())),
                      maskMeaning="uint8 winning blended softmax confidence (rounded probability*255); 0 means below the (per-class) threshold",
                      labelsMeaning="All native-resolution argmax class indices of overlap-blended tile probabilities; threshold never erases labels",
                      labelsNoPrediction=None, segmentationType="semantic",
                      tiling=dict(card, effectiveMerge=stitcher.mode,
                                  stitch={"stitch": "feathered linear overlap blend of per-tile softmax, then argmax",
                                          "mean": "unweighted mean of per-tile softmax, then argmax",
                                          "max": "per-pixel max of per-tile softmax, then argmax"}[stitcher.mode]))
        return dict(preview=segmentation.semantic_overlay(image, labels, mask, len(classes)), labels=labels, confidence=mask, report=report)
    if task not in ("segment", "detect") or not (isinstance(adapter, (YoloAdapter, RfdetrAdapter)) or hasattr(adapter, "tile_instances")):
        raise Refusal(f"Tiling supports YOLO / RF-DETR detection and segmentation, SegFormer and ONNX segmentation; this model is {adapter.info.get('adapter')} {task}")
    classes = adapter.info["classes"]
    base = tiles.model_threshold(tiling, request.confidence)
    raw = rfdetr_tile_instances(adapter, crops, base) if isinstance(adapter, RfdetrAdapter) else adapter.tile_instances(crops, base)
    require(len(raw) == len(grid), "tiled model returned a different tile count")
    found, capped = [], 0
    for tile, r in zip(grid, raw):
        found += tiles.instances_from_tile(tile, width, height, r["boxes"], r["scores"], r["ids"],
                                           r["masks"] if task == "segment" else None, r["rows"])
        capped += bool(r["capped"])
    raw_count = len(found)
    mode = tiles.effective_merge(tiling["merge"], "instance")
    gated = [i for i in found if i.score >= tiles.class_threshold(tiling, classes, i.cls, request.confidence)]
    kept, dropped = tiles.drop_seam_cut(gated, grid, width, height) if mode == "stitch" else (gated, 0)
    merged, suppressed = tiles.merge_instances(kept, mode, tiling["nmsIou"], grid)
    require(len(merged) <= MAX_TILED_INSTANCES, f"tiled instances exceed {MAX_TILED_INSTANCES} after merging")
    rows = tiles.finalize_rows(merged, polygon=tiles.mask_outline)
    payload = dict(predictions=rows)
    json_bytes(payload)
    report = dict(coordinates="native-pixels", normalized=False, instances=len(merged), maxDet=None,
                  detectionsMayBeCapped=capped > 0,
                  tiling=dict(card, effectiveMerge=mode, rawInstances=raw_count, belowClassGate=raw_count - len(gated), seamCutDropped=dropped,
                              mergedAway=suppressed, tilesAtDetectionCap=capped, modelThreshold=base))
    if task == "segment":
        labels, confidence = tiles.rasterize_instances(merged, width, height, len(classes))
        report.update(segmentation.coverage(labels, confidence, classes), segmentationType="instance", labelsNoPrediction=255,
                      labelsMeaning="Highest-confidence covering instance after cross-tile merge; ties keep first; 255 means no prediction",
                      maskMeaning="Maximum accepted instance confidence per native pixel, rounded *255; zero means no prediction")
        return dict(labels=labels, confidence=confidence, preview=segmentation.semantic_overlay(image, labels, confidence, len(classes)),
                    payload=payload, report=report)
    data = dict(boxes=np.array([i.box for i in merged]).reshape(-1, 4), scores=np.array([i.score for i in merged]),
                ids=np.array([i.cls for i in merged]))
    return dict(preview=yolo_preview(image, data, task, classes), payload=payload, report=report)


def load_adapter(request):
    if request.adapter == "depth-anything":
        # Larger / metric / research-only depth profiles live in depth_node_adapters.py.
        import depth_node_adapters
        return depth_node_adapters.adapter_for(request, DepthAnythingAdapter, depth_product, require, finite_array)
    if request.adapter == "onnx":
        return OnnxAdapter(request)
    if request.adapter == "rfdetr":
        return RfdetrAdapter(request)
    import segmentation_runtime as segmentation
    import torch

    try:
        candidate = segmentation.read_candidate(request.weights)
    except segmentation.RuntimeRefusal as error:
        raise Refusal(f"Unrecognized checkpoint; explicit architecture adapter required: {error}") from error
    if candidate is not None:
        return SegformerAdapter(request, candidate)
    try:
        globals_ = torch.serialization.get_unsafe_globals_in_checkpoint(str(request.weights))
    except Exception as error:
        raise Refusal("Unrecognized .pt/.pth checkpoint; provide an explicit architecture adapter") from error
    supported = {f"ultralytics.nn.tasks.{name}" for name in
                 ("DetectionModel", "SegmentationModel", "ClassificationModel", "PoseModel")}
    if set(globals_) & supported:
        return YoloAdapter(request)
    # RF-DETR containers declare themselves (rfdetr_version + model_name) and need no globals.
    container = rfdetr_container(request.weights) if not globals_ else None
    if container is not None:
        return RfdetrAdapter(request, container)
    raise Refusal("Unrecognized .pt/.pth architecture or tensor shape: expected a recognized Ultralytics checkpoint, an RF-DETR training checkpoint, or a supported SegFormer state dictionary. Bare YOLO state dictionaries require an explicit architecture/config adapter; a file extension is not an architecture.")


def probe_checkpoint(weights):
    """Registry protocol using the same restricted adapters as model-node inference."""
    card = dict(ok=False, supported=False, framework=None, task=None, classes=None,
                imgsz=None, reason=None, format=Path(weights).suffix.lower(),
                probePolicy="glass-safe-checkpoint-v1", runtimeVersion="segformer-v1")
    try:
        path = absolute_path(str(Path(weights).expanduser().absolute()), "weights", file=True, cap=MAX_WEIGHTS_BYTES)
        before = sha256(path)
        if path.suffix.lower() == ".onnx":
            import onnx
            model = onnx.load(str(path), load_external_data=False)
            require(not any(t.external_data for t in model.graph.initializer), "ONNX external tensor data requires an explicit self-contained adapter")
            onnx.checker.check_model(model)
            card.update(ok=True, framework="onnx", reason="ONNX graph stored; configure task, input/output layout and preprocessing in a model node.")
        else:
            require(path.suffix.lower() in (".pt", ".pth"), "Choose .pt, .pth or .onnx")
            request = SimpleNamespace(adapter="auto", weights=path, device="cpu", imgsz=512, confidence=.25, output="overlay")
            try:
                adapter = load_adapter(request)
            except RfdetrUnavailable as error:
                # Honest, structured handoff: the registry re-probes with the RF-DETR interpreter.
                card.update(rfdetr_handoff_card(error))
            else:
                card.update(adapter.info, ok=True, supported=True, imgsz=adapter.info.get("checkpointResolution") or request.imgsz)
        require(sha256(path) == before, "Checkpoint changed during validation")
        card["sha256"] = before
    except Exception as error:
        card.update(ok=False, supported=False, reason=str(error)[:4000])
    return card


def write_png(path, value, width, height):
    image = value if isinstance(value, Image.Image) else Image.fromarray(value)
    require(image.size == (width, height) and image.mode in ("L", "RGB", "RGBA"), "PNG artifact must have native dimensions and uint8 pixels")
    with path.open("xb") as stream:
        image.save(stream, format="PNG")
    with Image.open(path) as recovered:
        require(recovered.size == image.size and np.array_equal(np.asarray(recovered), np.asarray(image)), "PNG disk verification failed")


def write_float(path, value, width, height):
    raw = finite_array(value, "float artifact")
    require(raw.shape == (height, width), "float artifact must have native HxW dimensions")
    with np.errstate(over="ignore", invalid="ignore"):
        a = np.asarray(raw, dtype="<f4")
    finite_array(a, "float32 artifact")
    with path.open("xb") as stream:
        stream.write(a.tobytes(order="C"))
    require(path.stat().st_size == width * height * 4 and np.array_equal(np.fromfile(path, dtype="<f4").reshape(height, width), a),
            "32FC1 disk verification failed")


def write_product(root, frame, product, request, model):
    width, height, key, kind = frame.width, frame.height, frame.key, request.output
    check_kind(model["task"], kind, has_confidence="confidence" in product)
    report = dict(product.get("report", {}), sourceSha256=frame.source_sha256,
                  sourceDimensions=dict(width=width, height=height), requestedConfidence=request.confidence)
    preview = product.get("preview")
    require(isinstance(preview, Image.Image), f"frame {key}: missing prediction preview")
    preview_name = f"{key}-preview.png"
    write_png(root / preview_name, preview, width, height)
    report["previewSha256"] = sha256(root / preview_name)
    assets = {}
    # Preserve actual depth and uncalibrated confidence even for overlay/JSON jobs.
    for field, suffix, encoding in (("depth", "-depth.bin", "32FC1"),
                                    ("raw_confidence", "-raw-confidence.bin", "32FC1"),
                                    ("labels", "-labels.png", "png"), ("confidence", "-confidence.png", "png"),
                                    ("image", "-image.png", "png")):
        if field not in product:
            continue
        if field in ("labels", "confidence", "image") and kind != "json" and model["task"] != "depth":
            continue
        name = f"{key}{suffix}"
        writer = write_float if encoding == "32FC1" else write_png
        writer(root / name, product[field], width, height)
        assets[field] = dict(data=name, encoding=encoding, sha256=sha256(root / name))
        if encoding == "32FC1":
            metric = field == "depth" and bool(model.get("metric"))
            assets[field].update(byteOrder="little", shape=[height, width],
                                 units=("metres" if metric else "relative") if field == "depth" else "model-score", metric=metric)
    if assets:
        report["assets"] = assets
    extension = "json" if kind == "json" else "bin" if kind == "depth" else "png"
    name = f"{key}.{extension}"
    if kind == "json":
        payload = dict(schema=SCHEMA, key=key, width=width, height=height, task=model["task"],
                       classes=model["classes"], **product.get("payload", {}), report=report)
        data = json_bytes(payload)
        with (root / name).open("xb") as stream:
            stream.write(data)
        require(json.loads((root / name).read_bytes()) == payload, "JSON disk verification failed")
    elif kind == "depth":
        require("depth" in product, f"frame {key}: missing depth prediction")
        # Reuse the already-verified native depth bytes without requantization.
        os.link(root / assets["depth"]["data"], root / name)
    else:
        value = preview if kind == "overlay" else product.get(kind)
        require(value is not None, f"frame {key}: missing {kind} prediction")
        if kind == "confidence" and model["task"] == "depth":
            # Preview was already written. Keep its depth meaning explicit.
            report["previewMeaning"] = "depth false-color; data is actual confidence empirical rank"
        write_png(root / name, value, width, height)
    return dict(key=key, width=width, height=height, data=name, preview=preview_name,
                sha256=sha256(root / name), report=report)


def output_contract(kind, task):
    units = "relative" if task == "depth" and kind in ("depth", "overlay", "json") else "rgb" if kind == "overlay" else "unitless"
    if kind == "labels":
        units = "class-index"
    elif kind == "confidence":
        units = "empirical-rank" if task == "depth" else "probability"
    result = dict(kind=kind, encoding="32FC1" if kind == "depth" else "json" if kind == "json" else "png", units=units, metric=False)
    if kind == "depth":
        result.update(byteOrder="little", channels=1, dtype="float32", order="row-major")
    if kind == "confidence":
        result.update(scale=1 / 255, invalid=0)
    return result


def run(raw, *, emit=None, adapter_factory=None):
    emit = emit or (lambda stage, **fields: None)
    adapter_factory = adapter_factory or load_adapter
    start = time.monotonic()
    request = validate_request(raw)
    emit("validate", status="running", completed=0, total=len(request.frames))
    request.out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{request.out_dir.name}.part-", dir=request.out_dir.parent))
    try:
        emit("model", status="running", adapter=request.adapter)
        with redirect_stdout(sys.stderr):
            adapter = adapter_factory(request)
        check_kind(adapter.info["task"], request.output)
        rows = []
        for frame in request.frames:
            emit("inference", status="running", completed=len(rows), total=len(request.frames), key=frame.key)
            require(sha256(frame.input) == frame.source_sha256, f"frame {frame.key}: source changed after validation")
            with Image.open(frame.input) as source:
                require(source.size == (frame.width, frame.height), "source image dimensions changed")
                image = source.convert("RGB")
            with redirect_stdout(sys.stderr):
                product = tiled_predict(adapter, frame, image, request) if request.tiling else adapter.predict(frame, image)
            require(isinstance(product, dict), f"frame {frame.key}: missing prediction")
            rows.append(write_product(staging, frame, product, request, adapter.info))
            del product, image
            emit("progress", status="running", completed=len(rows), total=len(request.frames), key=frame.key)
        require(len(rows) == len(request.frames), "not all requested frames produced predictions")
        for frame in request.frames:
            require(sha256(frame.input) == frame.source_sha256, f"frame {frame.key}: source changed during inference")
        if request.weights:
            require(sha256(request.weights) == request.weights_sha256, "weights changed during inference")
        checkpoint_hash = adapter.info.get("checkpointSha256", request.weights_sha256)
        require(isinstance(checkpoint_hash, str) and re.fullmatch(r"[a-f0-9]{64}", checkpoint_hash),
                "adapter did not identify its checkpoint SHA-256")
        info = dict(adapter.info, modelId=adapter.info.get("modelId", request.model_id),
                    requestedDevice=request.device, imgsz=request.imgsz, tiling=request.tiling,
                    weightsSha256=checkpoint_hash, checkpointSha256=checkpoint_hash,
                    checkpointKey=adapter.info.get("checkpointKey", f"sha256:{checkpoint_hash}"), batchSize=1)
        info.setdefault("assumptions", [])
        info["assumptions"] = list(info["assumptions"]) + ["Output dimensions use encoded RGB orientation without EXIF transpose. Preprocessing is adapter-specific; image/depth outputs map back to native dimensions."]
        output = output_contract(request.output, info["task"])
        if info["task"] == "depth" and info.get("metric") and output["units"] == "relative":
            output.update(units="metres", metric=True)
        result = dict(schema=SCHEMA, model=info, output=output,
                      frames=rows, seconds=round(time.monotonic() - start, 6))
        # No writes inside staging occur after the completion marker.
        with (staging / "result.json").open("xb") as stream:
            stream.write(json_bytes(result))
        output_available(request.out_dir)
        staging.rename(request.out_dir)
        emit("complete", status="complete", completed=len(rows), total=len(request.frames), result="result.json")
        return result
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--request")
    operation.add_argument("--probe")
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 1 and not argv[0].startswith("-"):
        argv = ["--probe", argv[0]]  # Existing registry's [tool, modelPath] contract.
    args = parser.parse_args(argv)
    protocol = sys.stdout
    if args.probe:
        with redirect_stdout(sys.stderr):
            report = probe_checkpoint(args.probe)
        protocol.write(json.dumps(report, allow_nan=False) + "\n")
        return 0  # A structured unsupported/refused probe is not a process failure.

    def emit(stage, **fields):
        protocol.write(json.dumps(dict(stage=stage, **fields), allow_nan=False) + "\n")
        protocol.flush()

    try:
        path = absolute_path(args.request, "request", file=True, cap=MAX_JSON_BYTES)
        raw = json.loads(path.read_text(), parse_constant=lambda value: (_ for _ in ()).throw(Refusal(f"non-finite JSON constant {value}")))
        run(raw, emit=emit)
        return 0
    except Exception as error:
        emit("error", status="failed", error=type(error).__name__, message=str(error)[:4000])
        return 2
    except KeyboardInterrupt:
        emit("error", status="cancelled", message="Inference interrupted; no new result published")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
