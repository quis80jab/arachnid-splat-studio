#!/usr/bin/env python3
"""Local SegFormer/Ultralytics adapter; stdout is exactly one final JSON object.

    python segmentation_runtime.py probe --weights model.pt
    python segmentation_runtime.py model.pt
    python segmentation_runtime.py infer --weights model.pt --image frame.png --out output

SegFormer uses weights_only=True, a shape-checked config, strict loading, and
an actual forward pass. It never calls from_pretrained or downloads weights.
Only the current HF stages/blocks key layout is accepted. Non-tensor settings
cannot be recovered from a bare state dict; the canonical MiT assumptions are
reported explicitly. Class indices have no inferred semantic meaning.

HF reference: https://huggingface.co/docs/transformers/model_doc/segformer
Verified against transformers 5.17.0. Legacy probes and YOLO mask accumulation
are imported from SPLAT_STUDIO_APP/tools (the same APP default as weave.mjs).
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import redirect_stdout
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time

# Importing the external app must not create/edit files in its tools directory.
sys.dont_write_bytecode = True
RUNTIME_VERSION = "segformer-v1"
DEFAULT_APP = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs/ARACHNID/Development/arachnid-splat-studio/app"
DEFAULT_SIZE = 512
MIT_VARIANTS = {
    "b0": ([32, 64, 160, 256], [2, 2, 2, 2]),
    "b1": ([64, 128, 320, 512], [2, 2, 2, 2]),
    "b2": ([64, 128, 320, 512], [3, 4, 6, 3]),
    "b3": ([64, 128, 320, 512], [3, 4, 18, 3]),
    "b4": ([64, 128, 320, 512], [3, 8, 27, 3]),
    "b5": ([64, 128, 320, 512], [3, 6, 40, 3]),
}


class RuntimeRefusal(ValueError):
    pass


def import_app_tool(name):
    path = Path(os.environ.get("SPLAT_STUDIO_APP", str(DEFAULT_APP))) / "tools" / f"{name}.py"
    if not path.is_file():
        raise RuntimeRefusal(f"Existing app helper not found: {path}; set SPLAT_STUDIO_APP")
    spec = importlib.util.spec_from_file_location(f"_segmentation_legacy_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def blank_card(weights):
    return dict(ok=False, supported=False, path=str(weights), framework=None,
                task=None, classes=None, imgsz=None, reason=None, architecture=None,
                assumptions=[], runtimeVersion=RUNTIME_VERSION, format=Path(weights).suffix.lower())


def read_candidate(weights):
    """Return a SegFormer state/metadata pair or None for the legacy adapter.

Do not retry a refused pickle with unrestricted torch.load. Full Ultralytics
pickles are identified with torch's static global scanner, then delegated to
the existing app loader, whose trust policy remains the legacy app's policy.
"""
    import torch

    path = Path(weights)
    if not path.is_file():
        raise RuntimeRefusal(f"Weights not on disk: {path}")
    if path.suffix.lower() not in (".pt", ".pth"):
        return None
    try:
        blob = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as error:
        try:
            globals_ = torch.serialization.get_unsafe_globals_in_checkpoint(str(path))
        except Exception:
            globals_ = []
        if any(name.startswith("ultralytics.") for name in globals_):
            return None
        raise RuntimeRefusal(f"Safe checkpoint load failed: {error}") from error
    if not isinstance(blob, Mapping):
        return None
    state, metadata = blob, {}
    for key in ("state_dict", "model_state_dict", "model"):
        if isinstance(blob.get(key), Mapping):
            state = blob[key]
            metadata = {k: v for k, v in blob.items() if k != key}
            break
    if not any("segformer" in str(k).lower() or "decode_head" in str(k).lower() for k in state):
        return None
    return state, metadata


def _shape(state, key, rank):
    value = state.get(key)
    shape = tuple(getattr(value, "shape", ()))
    if len(shape) != rank or any(n <= 0 for n in shape):
        raise RuntimeRefusal(f"Missing or invalid tensor {key}; expected rank {rank}, got {shape}")
    return shape


def recover_config(state, metadata=None):
    """Recover structural dimensions, refusing unknown or inconsistent layouts.

The full installed-model schema is checked separately in load_segformer;
matching just the headline sizes is never sufficient for supported=True.
"""
    metadata = metadata or {}
    stages = sorted({int(m[1]) for k in state if (m := re.match(r"^segformer\.stages\.(\d+)\.", str(k)))})
    if stages != [0, 1, 2, 3]:
        raise RuntimeRefusal("Expected four contiguous HF v5 segformer.stages (0..3); unsupported key layout")
    hidden, depths, patches, sr_ratios, mlp_ratios = [], [], [], [], []
    for i in stages:
        prefix = f"segformer.stages.{i}."
        out_ch, in_ch, ph, pw = _shape(state, prefix + "patch_embeddings.proj.weight", 4)
        if ph != pw or in_ch != (hidden[-1] if hidden else 3):
            raise RuntimeRefusal(f"Inconsistent RGB patch embedding at stage {i}")
        hidden.append(out_ch)
        patches.append(ph)
        block_ids = sorted({int(m[1]) for k in state if (m := re.match(re.escape(prefix) + r"blocks\.(\d+)\.", str(k)))})
        if not block_ids or block_ids != list(range(len(block_ids))):
            raise RuntimeRefusal(f"Missing/non-contiguous blocks at stage {i}")
        depths.append(len(block_ids))
        stage_sr, stage_mlp = set(), set()
        for j in block_ids:
            block = prefix + f"blocks.{j}."
            expanded, channels = _shape(state, block + "mlp.fc1.weight", 2)
            if channels != out_ch or expanded % out_ch:
                raise RuntimeRefusal(f"Inconsistent MLP dimensions at stage {i}, block {j}")
            stage_mlp.add(expanded // out_ch)
            sr_key = block + "attention.sequence_reduction.sequence_reduction.weight"
            if sr_key in state:
                a, b, sh, sw = _shape(state, sr_key, 4)
                if (a, b) != (out_ch, out_ch) or sh != sw:
                    raise RuntimeRefusal(f"Inconsistent sequence reduction at stage {i}, block {j}")
                stage_sr.add(sh)
            else:
                stage_sr.add(1)
        if len(stage_sr) != 1 or len(stage_mlp) != 1:
            raise RuntimeRefusal(f"Inconsistent blocks within stage {i}")
        sr_ratios.append(stage_sr.pop())
        mlp_ratios.append(stage_mlp.pop())
    variant = next((k for k, (h, d) in MIT_VARIANTS.items() if h == hidden and d == depths), None)
    if not variant or patches != [7, 3, 3, 3] or sr_ratios != [8, 4, 2, 1] or mlp_ratios != [4] * 4:
        raise RuntimeRefusal("Tensor dimensions do not match a canonical MiT b0-b5; cannot safely infer configuration")
    count, decoder, kh, kw = _shape(state, "decode_head.classifier.weight", 4)
    if not 2 <= count <= 256 or (kh, kw) != (1, 1) or decoder > 4096:
        raise RuntimeRefusal("Expected a multiclass 1x1 classifier with 2..256 classes and decoder width <=4096")
    for i, channels in enumerate(hidden):
        if _shape(state, f"decode_head.linear_projections.{i}.proj.weight", 2) != (decoder, channels):
            raise RuntimeRefusal(f"Decoder projection {i} conflicts with encoder/classifier dimensions")
    config = dict(num_channels=3, num_encoder_blocks=4, hidden_sizes=hidden,
                  depths=depths, patch_sizes=patches, sr_ratios=sr_ratios,
                  mlp_ratios=mlp_ratios, decoder_hidden_size=decoder, num_labels=count,
                  num_attention_heads=[1, 2, 5, 8], strides=[4, 2, 2, 2],
                  hidden_act="gelu", layer_norm_eps=1e-6, reshape_last_stage=True)
    supplied = metadata.get("config", {})
    if not isinstance(supplied, Mapping):
        raise RuntimeRefusal("Checkpoint config metadata must be a mapping")
    for key, value in config.items():
        other = supplied.get(key, value)
        if isinstance(value, list) and isinstance(other, (list, tuple)):
            other = list(other)
        if other != value:
            raise RuntimeRefusal(f"Checkpoint config.{key} conflicts with recovered/canonical config")
    for container in (metadata, supplied):
        for key in ("num_classes", "num_labels"):
            if key in container and container[key] != count:
                raise RuntimeRefusal(f"Checkpoint {key} conflicts with classifier channels")
    names = None
    for container in (metadata, supplied):
        if "id2label" in container:
            labels = container["id2label"]
            try:
                labels = {int(k): v for k, v in labels.items()}
            except (AttributeError, ValueError, TypeError) as error:
                raise RuntimeRefusal("id2label must map every class index to a name") from error
            if set(labels) != set(range(count)) or not all(isinstance(v, str) and v.strip() for v in labels.values()):
                raise RuntimeRefusal("id2label must map every class index to a nonempty name")
            candidate_names = [labels[i] for i in range(count)]
            if names is not None and names != candidate_names:
                raise RuntimeRefusal("Conflicting id2label metadata")
            names = candidate_names
    assumptions = [
        "MiT variant inferred from tensor shapes; attention heads [1,2,5,8], strides [4,2,2,2], GELU, layer_norm_eps=1e-6 and reshape_last_stage=True use canonical HF settings where metadata is absent. These settings are not identifiable from weights alone.",
        "Training preprocessing is not established by these weights. Use inferred HF defaults: RGB, bilinear square 512 resize, rescale 1/255, ImageNet mean [0.485,0.456,0.406], std [0.229,0.224,0.225]; --imgsz explicitly overrides the resize. No label reduction.",
        "All classes, including class 0, contribute to confidence coverage and the overlay; no background class is assumed.",
    ]
    # Refuse conflicting preprocessing metadata instead of silently disregarding it.
    for container in (metadata, supplied):
        for key in ("image_size", "imgsz"):
            if key in container and container[key] not in (512, [512, 512], (512, 512)):
                raise RuntimeRefusal(f"Non-default preprocessing metadata {key}; provide a supported processor configuration")
        if any(k in container for k in ("image_processor", "preprocessor_config", "image_mean", "image_std", "preprocessing")):
            raise RuntimeRefusal("Checkpoint contains preprocessing metadata; automatic processor recovery is not supported")
    source = "checkpoint.id2label" if names is not None else "indices-only"
    if names is None:
        names = [f"class {i}" for i in range(count)]
        assumptions.append("No class names supplied by checkpoint metadata; class 0/1/etc. are numeric labels with unknown semantics.")
    return config, dict(architecture=f"SegformerForSemanticSegmentation / MiT-{variant}",
                        architectureSource="tensor-shapes-with-canonical-assumptions",
                        config=config, classes=names, nclasses=count, classNamesSource=source,
                        backgroundClass=None, assumptions=assumptions)


def validate_logits(logits, classes, expected_hw=None):
    import torch

    if logits.ndim != 4 or logits.shape[0] != 1 or logits.shape[1] != classes or min(logits.shape[2:]) <= 0:
        raise RuntimeRefusal(f"Invalid logits dimensions: {tuple(logits.shape)}; expected (1,{classes},H,W)")
    if expected_hw is not None and tuple(logits.shape[2:]) != tuple(expected_hw):
        raise RuntimeRefusal(f"Unexpected logits spatial dimensions: {tuple(logits.shape[2:])}, expected {expected_hw}")
    if not torch.isfinite(logits).all().item():
        raise RuntimeRefusal("Non-finite logits; refusing inference/support")


def load_segformer(state, metadata, device="cpu", smoke_size=DEFAULT_SIZE):
    import torch
    import transformers
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    config, info = recover_config(state, metadata)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    # Construct only a shape schema. No base weights or random initialized
    # parameters can survive strict=True + assign=True below.
    with torch.device("meta"):
        model = SegformerForSemanticSegmentation(SegformerConfig(**config))
    expected = model.state_dict()
    missing, extra = sorted(expected.keys() - state.keys()), sorted(state.keys() - expected.keys())
    if missing or extra:
        raise RuntimeRefusal(f"Strict state schema mismatch: missing={missing[:8]}, unexpected={extra[:8]}")
    for key, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.shape != expected[key].shape:
            raise RuntimeRefusal(f"Strict tensor shape/layout mismatch for {key}")
        if tensor.is_floating_point() != expected[key].is_floating_point() or tensor.is_complex():
            raise RuntimeRefusal(f"Invalid tensor dtype for {key}: {tensor.dtype}")
        if not torch.isfinite(tensor).all().item():
            raise RuntimeRefusal(f"Non-finite checkpoint tensor: {key}")
    model.load_state_dict(state, strict=True, assign=True)
    model = model.float().to(device).eval()
    with torch.inference_mode():
        logits = model(pixel_values=torch.zeros(1, 3, smoke_size, smoke_size, device=device)).logits
    validate_logits(logits, config["num_labels"], ((smoke_size + 3) // 4,) * 2)
    info.update(tensorCount=len(state), parameters=sum(p.numel() for p in model.parameters()),
                transformersVersion=transformers.__version__, torchVersion=torch.__version__,
                strictLoad=True, smokeTest=dict(ok=True, device=str(device),
                    inputShape=[1, 3, smoke_size, smoke_size], logitsShape=list(logits.shape), finite=True),
                preprocessing=preprocessing_card(DEFAULT_SIZE))
    return model, info


def preprocessing_card(imgsz):
    return dict(source="inferred-HF-defaults-not-training-metadata", color="RGB",
                size=dict(height=imgsz, width=imgsz), resize="bilinear-square",
                rescaleFactor=1 / 255, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225],
                doReduceLabels=False, exifTranspose=False)


def probe(weights):
    weights = Path(weights).expanduser().resolve()
    card = blank_card(weights)
    started = time.perf_counter()
    try:
        candidate = read_candidate(weights)
        if candidate is None:
            card.update(import_app_tool("model_probe").probe(str(weights)))
            card.update(runtimeVersion=RUNTIME_VERSION, adapter="existing-app-model_probe")
        else:
            card.update(framework="transformers", task="segment", imgsz=DEFAULT_SIZE)
            model, info = load_segformer(*candidate)
            card.update(info, ok=True, supported=True)
            del model
    except Exception as error:
        card.update(ok=False, supported=False, reason=str(error))
    card["seconds"] = round(time.perf_counter() - started, 4)
    return card


def select_device(requested="auto"):
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if requested.isdigit():
        requested = f"cuda:{requested}"
    device = torch.device(requested)
    if device.type not in ("cpu", "mps", "cuda"):
        raise RuntimeRefusal(f"Unsupported device {requested}")
    if device.type == "cuda" and (not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count()):
        raise RuntimeRefusal(f"Requested device {requested} is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeRefusal("Requested MPS device is unavailable")
    return str(device)


def validate_options(conf, imgsz):
    if not math.isfinite(conf) or not 0 <= conf <= 1:
        raise RuntimeRefusal("--conf must be finite and in [0,1]")
    if imgsz is not None and (isinstance(imgsz, bool) or not isinstance(imgsz, int) or not 32 <= imgsz <= 2048):
        raise RuntimeRefusal("--imgsz must be an integer in [32,2048]")


def palette(count):
    import colorsys
    # Class 0 deliberately gets a visible color, too.
    return [tuple(round(v * 255) for v in colorsys.hsv_to_rgb((0.57 + i * 0.61803398875) % 1, 0.78, 1)) for i in range(count)]


def coverage(labels, mask, classes):
    import numpy as np

    total = labels.size
    colors = palette(len(classes))
    by_class = {}
    for i, name in enumerate(classes):
        predicted = labels == i
        pixels = int(np.count_nonzero(predicted & (mask > 0)))
        predicted_pixels = int(np.count_nonzero(predicted))
        by_class[str(i)] = dict(classId=i, name=name, pixels=pixels, fraction=pixels / total,
                               predictedPixels=predicted_pixels, predictedFraction=predicted_pixels / total,
                               color=list(colors[i]))
    return dict(byClass=by_class, pixels=int(np.count_nonzero(mask)),
                pixelFraction=float(np.count_nonzero(mask) / total),
                coverageMeaning="Fraction of native pixels accepted by confidence threshold across all classes")


def postprocess_logits(logits, width, height, conf, classes):
    """Interpolate logits first, then softmax + argmax at native dimensions.

mask: winning confidence quantized to uint8; zero only when below threshold.
labels: every predicted index, including predictions below threshold.
byClass.pixels/fraction count confident pixels; predicted* count all argmaxes.
"""
    import numpy as np
    import torch
    import torch.nn.functional as functional

    validate_options(conf, None)
    if width <= 0 or height <= 0 or not 2 <= len(classes) <= 256:
        raise RuntimeRefusal("Invalid native dimensions or class count")
    validate_logits(logits, len(classes))
    with torch.inference_mode():
        native = functional.interpolate(logits.detach().float().cpu(), size=(height, width), mode="bilinear", align_corners=False)
        validate_logits(native, len(classes), (height, width))
        confidence, labels = native.softmax(dim=1).max(dim=1)
        confidence = confidence[0].numpy()
        labels = labels[0].numpy().astype(np.uint8)
    accepted = confidence >= conf
    mask = np.where(accepted, np.maximum(1, np.rint(confidence * 255)), 0).astype(np.uint8)
    stats = coverage(labels, mask, classes)
    stats.update(confidence=dict(min=float(confidence.min()), max=float(confidence.max()), mean=float(confidence.mean())),
                 maskMeaning="uint8 winning softmax confidence (rounded probability*255); 0 means below threshold",
                 labelsMeaning="All native-resolution argmax class indices; threshold never erases labels",
                 labelsNoPrediction=None, segmentationType="semantic")
    return mask, labels, stats


def semantic_overlay(image, labels, mask, class_count):
    import numpy as np
    from PIL import Image

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    colors = np.asarray(palette(class_count), dtype=np.float32)
    valid = (mask > 0) & (labels < class_count)
    alpha = np.where(valid, mask.astype(np.float32) / 255 * 0.55, 0)[..., None]
    color = colors[np.minimum(labels, class_count - 1)]
    return Image.fromarray(np.clip(np.rint(rgb * (1 - alpha) + color * alpha), 0, 255).astype(np.uint8))


def infer_yolo(weights, image, conf, imgsz, device):
    """Reuse the existing confidence accumulator; add an explicit label raster."""
    import numpy as np
    from ultralytics import YOLO

    helper = import_app_tool("segment_run")
    model = YOLO(str(weights))
    if model.task != "segment":
        raise RuntimeRefusal(f"Ultralytics task {model.task!r} is not segment")
    names = model.names
    names = dict(enumerate(names)) if not isinstance(names, dict) else {int(k): str(v) for k, v in names.items()}
    if set(names) != set(range(len(names))) or not 1 <= len(names) <= 255:
        raise RuntimeRefusal("YOLO labels require 1..255 contiguous classes (255 reserved for no prediction)")
    classes = [str(names[i]) for i in range(len(names))]
    options = dict(conf=conf, device=device, verbose=False, retina_masks=True, save=False)
    if imgsz is not None:
        options["imgsz"] = imgsz
    result = model.predict(source=image, **options)[0]
    width, height = image.size
    mask = np.zeros((height, width), dtype=np.uint8)
    labels = np.full((height, width), 255, dtype=np.uint8)
    best = np.zeros((height, width), dtype=np.float32)
    masks, boxes = result.masks, result.boxes
    if masks is not None and len(masks.data):
        data = masks.data.detach().cpu().numpy()
        if data.shape[1:] != (height, width) or boxes is None or len(boxes) != len(data):
            raise RuntimeRefusal("YOLO did not return native-sized masks with corresponding boxes")
        scores = boxes.conf.detach().cpu().numpy()
        ids = boxes.cls.detach().cpu().numpy()
        if not np.isfinite(data).all() or not np.isfinite(scores).all() or not np.isfinite(ids).all():
            raise RuntimeRefusal("YOLO returned non-finite predictions")
        if np.any((scores < 0) | (scores > 1) | (scores < conf)) or np.any((ids < 0) | (ids >= len(classes)) | (ids != np.floor(ids))):
            raise RuntimeRefusal("YOLO returned invalid class indices or confidence values")
        for binary, score, class_id in zip(data > 0.5, scores, ids):
            take = binary & ((score > best) | (labels == 255))
            labels[take] = int(class_id)
            best[take] = score
    counts, confs = {}, []
    instances, _ = helper.accumulate(result, mask, (0, 0), names, counts, confs)
    # Reserve zero strictly for no accepted prediction, including at --conf 0.
    mask[(labels != 255) & (mask == 0)] = 1
    stats = coverage(labels, mask, classes)
    stats.update(framework="ultralytics", task="segment", classes=classes, nclasses=len(classes),
                 segmentationType="instance", instances=instances, instancesByClass=counts,
                 labelsNoPrediction=255, imgsz=imgsz or int(model.predictor.args.imgsz),
                 architecture=type(model.model).__name__,
                 maskMeaning="Maximum accepted instance confidence per pixel, uint8; 0 means no accepted prediction",
                 labelsMeaning="Class of highest-confidence covering instance; ties keep the first; 255 means no prediction",
                 assumptions=["Uses existing app segment_run.accumulate with native retina masks; confidence is instance score, not semantic softmax.",
                              "Per-class coverage resolves overlapping instances to the highest confidence; no background class is assumed.",
                              "Class names and preprocessing come from the Ultralytics checkpoint/runtime."],
                 adapter="existing-app-segment_run.accumulate")
    return mask, labels, stats


def infer(weights, image_path, out, conf=0.25, imgsz=None, device="auto"):
    import torch
    from PIL import Image

    started = time.perf_counter()
    validate_options(conf, imgsz)
    weights = Path(weights).expanduser().resolve()
    image_path = Path(image_path).expanduser().resolve()
    out = Path(out).expanduser().resolve()
    for filename in ("mask.png", "labels.png", "overlay.png", "result.json"):
        if (out / filename).resolve() in (weights, image_path):
            raise RuntimeRefusal("Output would overwrite an input file")
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    width, height = image.size
    selected_device = select_device(device)
    candidate = read_candidate(weights)
    if candidate is None:
        card = import_app_tool("model_probe").probe(str(weights))
        if not card.get("supported") or card.get("framework") != "ultralytics" or card.get("task") != "segment":
            raise RuntimeRefusal(card.get("reason") or "Model is not supported for segmentation")
        mask, labels, info = infer_yolo(weights, image, conf, imgsz, selected_device)
    else:
        from transformers import SegformerImageProcessor

        size = imgsz or DEFAULT_SIZE
        model, info = load_segformer(*candidate, device=selected_device, smoke_size=size)
        processor = SegformerImageProcessor(size={"height": size, "width": size},
                                           do_convert_rgb=True, do_reduce_labels=False)
        pixels = processor(images=image, return_tensors="pt")["pixel_values"]
        if tuple(pixels.shape) != (1, 3, size, size) or not torch.isfinite(pixels).all().item():
            raise RuntimeRefusal("Invalid preprocessed dimensions or non-finite pixels")
        with torch.inference_mode():
            logits = model(pixel_values=pixels.to(selected_device)).logits
        validate_logits(logits, info["nclasses"], ((size + 3) // 4,) * 2)
        mask, labels, stats = postprocess_logits(logits, width, height, conf, info["classes"])
        info.update(stats, framework="transformers", task="segment", imgsz=size,
                    preprocessing=preprocessing_card(size), logitsShape=list(logits.shape))
        if conf <= 1 / info["nclasses"]:
            info["assumptions"].append("The threshold is <=1/number_of_classes, so every finite multiclass softmax winner is accepted. pixelFraction is not defect/foreground coverage.")
    overlay = semantic_overlay(image, labels, mask, len(info["classes"]))
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(out / "mask.png", "PNG")
    Image.fromarray(labels).save(out / "labels.png", "PNG")
    overlay.save(out / "overlay.png", "PNG")
    report = dict(info, ok=True, supported=True, runtimeVersion=RUNTIME_VERSION,
                  width=width, height=height, weights=str(weights), image=str(image_path),
                  conf=conf, device=selected_device, requestedDevice=device,
                  seconds=round(time.perf_counter() - started, 4),
                  mask=str(out / "mask.png"), labels=str(out / "labels.png"),
                  overlay=str(out / "overlay.png"), result=str(out / "result.json"))
    # The completion report is written last; consumers should require it.
    (out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def parse_args(argv):
    if len(argv) == 1 and argv[0] not in ("probe", "infer") and not argv[0].startswith("-"):
        argv = ["probe", "--weights", argv[0]]
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("probe")
    check.add_argument("--weights", required=True)
    run = commands.add_parser("infer")
    run.add_argument("--weights", required=True)
    run.add_argument("--image", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--conf", type=float, default=0.25)
    run.add_argument("--imgsz", type=int, default=None)
    run.add_argument("--device", default="auto")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    # Library logging and legacy helper chatter must not corrupt the protocol.
    with redirect_stdout(sys.stderr):
        try:
            if args.command == "probe":
                report = probe(args.weights)
            else:
                report = infer(args.weights, args.image, args.out, args.conf, args.imgsz, args.device)
        except Exception as error:
            report = dict(blank_card(args.weights), reason=str(error))
    print(json.dumps(report, allow_nan=False), flush=True)
    # Legacy probeModel expects a JSON refusal with a successful probe process.
    return 0 if args.command == "probe" or report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
