#!/usr/bin/env python3
"""Probe one weights file and print what it actually is.

Exactly one JSON object goes to stdout; diagnostics go to stderr. A file that
cannot be loaded is still described — `{"ok": false, "supported": false,
"reason": "..."}` — because a model card this app cannot back with a real load
would be a fabrication.

    model_probe.py /path/to/CrackSeg-YoloV8n-best.pt

Supported means: the `segment` stage can drive it. Today that is an
ultralytics checkpoint whose task is `segment`. Everything else is listed with
the reason it is not usable, not hidden.

Import policy: torch / ultralytics are imported lazily inside the load path so
that the pure classification helpers below stay testable on a bare
interpreter.
"""
from __future__ import annotations

import json
import os
import sys

SUPPORTED_TASK = "segment"

# ---------------------------------------------------------------------------
# Pure helpers — no torch, no ultralytics.
# ---------------------------------------------------------------------------


def extension_of(path):
    """Lowercase extension, with `.mlpackage` recognised as a bundle dir."""
    lowered = str(path).rstrip("/").lower()
    for ext in (".mlpackage", ".onnx", ".pt", ".pth"):
        if lowered.endswith(ext):
            return ext
    return os.path.splitext(lowered)[1]


def unsupported_extension_reason(ext):
    """Why a non-`.pt` weights file cannot be driven, or None if it might be."""
    if ext in (".pt", ".pth"):
        return None
    if ext == ".onnx":
        return "unsupported: ONNX graph — the segment runner loads ultralytics .pt weights"
    if ext == ".mlpackage":
        return "unsupported: Core ML package — the segment runner loads ultralytics .pt weights"
    return f"unsupported: unknown weights format {ext or '(none)'}"


def classify_state_dict(keys):
    """Name the architecture behind a bare state dict.

    Returns `(framework, reason)`. `reason` is None only when the keys look
    like something this app can drive, which a bare state dict never is —
    ultralytics checkpoints are full pickles, not state dicts.
    """
    joined = " ".join(str(key).lower() for key in keys)
    if "segformer" in joined or "decode_head" in joined:
        return (
            "transformers",
            "unsupported: SegFormer semantic-segmentation weights — needs a "
            "transformers runner, not ultralytics",
        )
    if "backbone" in joined and "cls_token" in joined:
        return ("transformers", "unsupported: transformer backbone state dict, no ultralytics head")
    return ("torch", "unsupported: bare torch state dict with no ultralytics metadata")


def normalize_names(names):
    """ultralytics' class map ({index: label} or a sequence) → ordered list."""
    if names is None:
        return None
    if isinstance(names, dict):
        try:
            return [str(names[key]) for key in sorted(names, key=lambda k: int(k))]
        except (TypeError, ValueError):
            return [str(value) for value in names.values()]
    try:
        return [str(value) for value in names]
    except TypeError:
        return None


def first_int(*candidates):
    """First candidate that is a positive int (or a [w, h] pair's first entry)."""
    for candidate in candidates:
        if isinstance(candidate, (list, tuple)) and candidate:
            candidate = candidate[0]
        if isinstance(candidate, bool):
            continue
        if isinstance(candidate, int) and candidate > 0:
            return candidate
        if isinstance(candidate, float) and candidate > 0 and candidate.is_integer():
            return int(candidate)
    return None


def blank_card(path):
    return {
        "ok": False,
        "supported": False,
        "path": str(path),
        "framework": None,
        "task": None,
        "classes": None,
        "imgsz": None,
        "reason": None,
    }


# ---------------------------------------------------------------------------
# Load path.
# ---------------------------------------------------------------------------


def probe(path):
    card = blank_card(path)
    if not os.path.exists(path):
        card["reason"] = f"not on disk: {path}"
        return card

    ext = extension_of(path)
    card["format"] = ext
    reason = unsupported_extension_reason(ext)
    if reason:
        card["framework"] = "coreml" if ext == ".mlpackage" else "onnx" if ext == ".onnx" else None
        card["reason"] = reason
        # The file is readable and identified; it just is not drivable here.
        card["ok"] = True
        return card

    try:
        import torch  # noqa: F401
    except Exception as error:  # pragma: no cover - depends on the interpreter
        card["reason"] = f"probe interpreter has no torch ({error})"
        return card

    try:
        from ultralytics import YOLO
    except Exception as error:  # pragma: no cover - depends on the interpreter
        card["reason"] = f"probe interpreter has no ultralytics ({error})"
        return card

    try:
        model = YOLO(str(path))
    except Exception as error:
        card.update(describe_unloadable(path, error))
        return card

    ckpt = getattr(model, "ckpt", None) or {}
    train_args = ckpt.get("train_args") if isinstance(ckpt, dict) else None
    train_args = train_args if isinstance(train_args, dict) else {}
    overrides = getattr(model, "overrides", None)
    overrides = overrides if isinstance(overrides, dict) else {}

    names = normalize_names(getattr(model, "names", None))
    task = str(getattr(model, "task", "") or "") or None
    card.update(
        {
            "ok": True,
            "framework": "ultralytics",
            "task": task,
            "classes": names,
            "nclasses": len(names) if names else None,
            "imgsz": first_int(overrides.get("imgsz"), train_args.get("imgsz")),
            "ultralytics_version": str(ckpt.get("version")) if isinstance(ckpt, dict) else None,
            "trained_on": str(train_args.get("data")) if train_args.get("data") else None,
            "supported": task == SUPPORTED_TASK,
        }
    )
    if not card["supported"]:
        card["reason"] = (
            f"unsupported: ultralytics task is {task!r} — the segment stage needs a "
            f"{SUPPORTED_TASK!r} model"
        )
    return card


def checkpoint_metadata(blob):
    """Whatever a training checkpoint says about itself, read not guessed.

    Hand-rolled checkpoints (the RustSeg SegFormer is one) carry `id2label`,
    `num_classes`, and a `config` dict. None of it makes the file drivable
    here, but reporting it beats calling the model unknown.
    """
    meta = {}
    if not isinstance(blob, dict):
        return meta
    names = normalize_names(blob.get("id2label"))
    if names:
        meta["classes"] = names
        meta["nclasses"] = len(names)
    config = blob.get("config") if isinstance(blob.get("config"), dict) else {}
    count = first_int(blob.get("num_classes"), config.get("num_classes"))
    if count and "nclasses" not in meta:
        meta["nclasses"] = count
    size = first_int(config.get("image_size"), config.get("imgsz"))
    if size:
        meta["imgsz"] = size
    if config.get("model_name"):
        meta["architecture"] = str(config["model_name"])
    return meta


def state_dict_of(blob):
    """The tensor dict inside a checkpoint, whatever the author called it."""
    if not isinstance(blob, dict):
        return {}
    for key in ("model_state_dict", "state_dict", "model"):
        inner = blob.get(key)
        if isinstance(inner, dict):
            return inner
    return blob


def describe_unloadable(path, error):
    """ultralytics refused the file — say what it is instead."""
    out = {"reason": f"ultralytics could not load it: {error}"}
    try:
        import torch

        blob = torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception as load_error:
        out["reason"] = f"neither ultralytics nor torch could load it: {load_error}"
        return out

    if isinstance(blob, dict):
        framework, reason = classify_state_dict(list(state_dict_of(blob).keys())[:400])
        out["framework"] = framework
        out["reason"] = reason
        out["ok"] = True
        out.update(checkpoint_metadata(blob))
        return out

    out["framework"] = type(blob).__module__.split(".")[0] or None
    out["reason"] = f"unsupported: loaded a {type(blob).__name__}, not an ultralytics checkpoint"
    out["ok"] = True
    return out


def main(argv):
    if len(argv) != 1:
        print("usage: model_probe.py <weights>", file=sys.stderr)
        return 2
    card = probe(argv[0])
    print(json.dumps(card))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
