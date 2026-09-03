#!/usr/bin/env python3
"""Run an ultralytics segmentation model over a site's ingested frames.

Writes, under `--out` (normally `<site>/seg`):

    masks/%04d.png     mono8 confidence mask, 0 = nothing found
    overlay/%04d.jpg   the source frame with the mask drawn on it
    summary.json       per-frame instances / pixel fraction / max conf + totals

Progress is one JSON object per line on stdout, the same shape the depth and
mesh tools use, so the studio's runner can stream it.

Refusals exit 2 with a `segment_run.py: ` line on stderr and write nothing:
missing weights, missing frames, no torch/ultralytics, or a model whose task
is not `segment`. A half-written `seg/` never earns `.segment.done` — the
studio validates the artifacts itself before the marker exists.

    segment_run.py --site SITE --weights W.pt --out SITE/seg \
        --conf 0.15 --stride 24
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

TOOL = "segment_run.py"
IMAGE_EXT = (".jpg", ".jpeg", ".png")
SUPPORTED_TASK = "segment"


# ---------------------------------------------------------------------------
# Pure helpers — importable and testable without torch, numpy, or PIL.
# ---------------------------------------------------------------------------


def build_parser():
    parser = argparse.ArgumentParser(prog=TOOL, description="ultralytics segmentation over a site's frames")
    parser.add_argument("--site", required=True, help="site directory (paths in summary.json are relative to it)")
    parser.add_argument("--weights", required=True, help="ultralytics segmentation .pt")
    parser.add_argument("--out", required=True, help="output directory, normally <site>/seg")
    parser.add_argument("--images", default=None, help="frames directory (default <site>/images)")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    parser.add_argument("--stride", type=int, default=1, help="use every Nth frame")
    parser.add_argument("--max-frames", type=int, default=0, help="cap on frames processed (0 = no cap)")
    parser.add_argument("--imgsz", type=int, default=0, help="inference size (0 = the model's own)")
    parser.add_argument("--tile", type=int, default=0, help="tile size in px (0 = whole frame in one pass)")
    parser.add_argument("--tile-overlap", type=float, default=0.2, help="tile overlap fraction")
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    return parser


def parse_args(argv):
    args = build_parser().parse_args(argv)
    if not 0.0 < args.conf <= 1.0:
        build_parser().error(f"--conf must be in (0, 1]; got {args.conf}")
    if args.stride < 1:
        build_parser().error(f"--stride must be >= 1; got {args.stride}")
    if args.tile < 0:
        build_parser().error(f"--tile must be >= 0; got {args.tile}")
    if not 0.0 <= args.tile_overlap < 1.0:
        build_parser().error(f"--tile-overlap must be in [0, 1); got {args.tile_overlap}")
    args.site = os.path.abspath(os.path.expanduser(args.site))
    args.weights = os.path.abspath(os.path.expanduser(args.weights))
    args.out = os.path.abspath(os.path.expanduser(args.out))
    args.images = os.path.abspath(os.path.expanduser(args.images)) if args.images else os.path.join(args.site, "images")
    return args


def list_frames(images_dir):
    """Frame file names in a directory, sorted. Not recursive: `images/` holds
    the primary camera and `images/thermal/` is a different camera."""
    if not os.path.isdir(images_dir):
        return []
    return sorted(
        name
        for name in os.listdir(images_dir)
        if not name.startswith(".") and name.lower().endswith(IMAGE_EXT)
    )


def select_frames(names, stride=1, max_frames=0):
    """(output index, name) for the frames a strided run touches."""
    stride = max(1, int(stride or 1))
    picked = list(names)[::stride]
    if max_frames and max_frames > 0:
        picked = picked[:max_frames]
    return list(enumerate(picked))


def tile_windows(width, height, tile, overlap=0.2):
    """Left-to-right, top-to-bottom windows covering the frame.

    A tile of 0 (or one at least as large as the frame) means one window: the
    whole frame. Windows are clamped to the frame, so the right and bottom
    edges are covered without running past them.
    """
    if not tile or tile <= 0 or (tile >= width and tile >= height):
        return [(0, 0, width, height)]
    step = max(1, int(round(tile * (1.0 - float(overlap)))))
    xs = list(range(0, max(1, width - tile + 1), step))
    ys = list(range(0, max(1, height - tile + 1), step))
    if not xs or xs[-1] + tile < width:
        xs.append(max(0, width - tile))
    if not ys or ys[-1] + tile < height:
        ys.append(max(0, height - tile))
    windows = []
    for y0 in sorted(set(ys)):
        for x0 in sorted(set(xs)):
            windows.append((x0, y0, min(width, x0 + tile), min(height, y0 + tile)))
    return windows


def summarize(records, seconds):
    """Per-frame records → the totals block in summary.json."""
    frames = len(records)
    instances = sum(int(record.get("instances", 0)) for record in records)
    hits = sum(1 for record in records if record.get("instances"))
    fractions = [float(record.get("pixel_fraction", 0.0)) for record in records]
    confs = [record.get("max_conf") for record in records if record.get("max_conf") is not None]
    per_class = {}
    for record in records:
        for label, count in (record.get("by_class") or {}).items():
            per_class[label] = per_class.get(label, 0) + int(count)
    return {
        "frames": frames,
        "instances": instances,
        "frames_with_detections": hits,
        "pixel_fraction_mean": round(sum(fractions) / frames, 6) if frames else 0.0,
        "pixel_fraction_max": round(max(fractions), 6) if fractions else 0.0,
        "max_conf": round(max(confs), 4) if confs else None,
        "by_class": per_class,
        "seconds": round(seconds, 3),
        "ms_per_frame": round(1000.0 * seconds / frames, 1) if frames else None,
    }


def relative_to(site, path):
    try:
        return os.path.relpath(path, site).replace(os.sep, "/")
    except ValueError:
        return path


def emit(record):
    sys.stdout.write(json.dumps(record) + "\n")
    sys.stdout.flush()


def refuse(message):
    sys.stderr.write(f"{TOOL}: {message}\n")
    sys.stderr.flush()
    return 2


def select_device(requested="auto"):
    requested = (requested or "auto").lower()
    if requested != "auto":
        return requested
    try:
        import torch
    except Exception:
        return "cpu"
    try:
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


# ---------------------------------------------------------------------------
# Inference.
# ---------------------------------------------------------------------------


def accumulate(result, canvas, offset, names, counts, confs):
    """Fold one ultralytics result into the frame-sized confidence canvas.

    Each instance mask is written as its own confidence (0-255), keeping the
    maximum where instances overlap, so the mono8 PNG is a confidence field
    rather than a flat stencil. Returns the number of instances folded in.
    """
    import numpy as np

    masks = getattr(result, "masks", None)
    boxes = getattr(result, "boxes", None)
    if masks is None or masks.data is None or len(masks.data) == 0:
        return 0, []
    data = masks.data.cpu().numpy()
    scores = boxes.conf.cpu().numpy() if boxes is not None and boxes.conf is not None else np.ones(len(data))
    classes = boxes.cls.cpu().numpy().astype(int) if boxes is not None and boxes.cls is not None else np.zeros(len(data), int)
    x0, y0 = offset
    height, width = data.shape[1], data.shape[2]
    found = []
    for index in range(len(data)):
        score = float(scores[index]) if index < len(scores) else 1.0
        label = names.get(int(classes[index]), str(classes[index])) if names else str(classes[index])
        counts[label] = counts.get(label, 0) + 1
        confs.append(score)
        binary = data[index] > 0.5
        if not binary.any():
            continue
        value = np.uint8(round(max(0.0, min(1.0, score)) * 255))
        window = canvas[y0 : y0 + height, x0 : x0 + width]
        np.maximum(window, np.where(binary, value, 0).astype("uint8"), out=window)
        ys, xs = np.nonzero(binary)
        found.append(
            {
                "label": label,
                "conf": round(score, 4),
                "box": [int(xs.min()) + x0, int(ys.min()) + y0, int(xs.max()) + x0, int(ys.max()) + y0],
            }
        )
    return len(data), found


def draw_overlay(image, mask, instances, out_path):
    """Source frame + red mask wash + per-instance box and label."""
    import numpy as np
    from PIL import Image, ImageDraw

    rgb = np.asarray(image.convert("RGB")).astype("float32")
    alpha = (mask.astype("float32") / 255.0)[:, :, None] * 0.55
    wash = np.zeros_like(rgb)
    wash[:, :, 0] = 255.0
    wash[:, :, 1] = 34.0
    blended = np.clip(rgb * (1.0 - alpha) + wash * alpha, 0, 255).astype("uint8")
    canvas = Image.fromarray(blended)
    draw = ImageDraw.Draw(canvas)
    for instance in instances:
        x0, y0, x1, y1 = instance["box"]
        draw.rectangle([x0, y0, x1, y1], outline=(255, 34, 0), width=2)
        draw.text((x0 + 3, max(0, y0 - 12)), f"{instance['label']} {instance['conf']:.2f}", fill=(255, 220, 200))
    canvas.save(out_path, "JPEG", quality=88)


def run(args):
    if not os.path.exists(args.weights):
        return refuse(f"weights not on disk: {args.weights}")
    names = list_frames(args.images)
    if not names:
        return refuse(f"no frames in {args.images} — run video-ingest first")
    selection = select_frames(names, args.stride, args.max_frames)
    if not selection:
        return refuse(f"stride {args.stride} selected 0 of {len(names)} frames")

    try:
        import numpy as np
        from PIL import Image
    except Exception as error:
        return refuse(f"probe interpreter has no numpy/Pillow ({error})")
    try:
        from ultralytics import YOLO
    except Exception as error:
        return refuse(f"no ultralytics in {sys.executable} ({error}) — set SPLAT_STUDIO_SEGMENT_PYTHON")

    emit(
        {
            "stage": "segment",
            "event": "select",
            "total": len(names),
            "processed": len(selection),
            "skipped": len(names) - len(selection),
            "stride": args.stride,
        }
    )

    device = select_device(args.device)
    try:
        model = YOLO(args.weights)
    except Exception as error:
        return refuse(f"ultralytics could not load {os.path.basename(args.weights)}: {error}")
    task = str(getattr(model, "task", "") or "")
    if task != SUPPORTED_TASK:
        return refuse(
            f"{os.path.basename(args.weights)} is an ultralytics {task or 'unknown'} model — "
            f"the segment stage needs a {SUPPORTED_TASK} model"
        )
    class_names = getattr(model, "names", None) or {}
    if not isinstance(class_names, dict):
        class_names = dict(enumerate(class_names))
    emit(
        {
            "stage": "segment",
            "event": "model-loaded",
            "device": device,
            "task": task,
            "classes": [str(value) for value in class_names.values()],
            "weights": os.path.basename(args.weights),
        }
    )

    masks_dir = os.path.join(args.out, "masks")
    overlay_dir = os.path.join(args.out, "overlay")
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(overlay_dir, exist_ok=True)

    predict_kwargs = {"conf": args.conf, "device": device, "verbose": False, "retina_masks": True}
    if args.imgsz:
        predict_kwargs["imgsz"] = args.imgsz

    records = []
    started = time.time()
    for out_index, name in selection:
        frame_started = time.time()
        source = os.path.join(args.images, name)
        image = Image.open(source)
        width, height = image.size
        canvas = np.zeros((height, width), dtype="uint8")
        counts = {}
        confs = []
        instances = []
        total = 0
        for x0, y0, x1, y1 in tile_windows(width, height, args.tile, args.tile_overlap):
            crop = image.crop((x0, y0, x1, y1)) if (x1 - x0, y1 - y0) != (width, height) else image
            result = model.predict(source=crop, **predict_kwargs)[0]
            count, found = accumulate(result, canvas, (x0, y0), class_names, counts, confs)
            total += count
            instances.extend(found)

        mask_path = os.path.join(masks_dir, f"{out_index:04d}.png")
        overlay_path = os.path.join(overlay_dir, f"{out_index:04d}.jpg")
        Image.fromarray(canvas, mode="L").save(mask_path, "PNG")
        draw_overlay(image, canvas, instances, overlay_path)

        elapsed_ms = round(1000.0 * (time.time() - frame_started), 1)
        record = {
            "index": out_index,
            "image": relative_to(args.site, source),
            "mask": relative_to(args.site, mask_path),
            "overlay": relative_to(args.site, overlay_path),
            "instances": total,
            "pixel_fraction": round(float((canvas > 0).sum()) / float(width * height), 6),
            "max_conf": round(max(confs), 4) if confs else None,
            "by_class": counts,
            "ms": elapsed_ms,
        }
        records.append(record)
        emit(
            {
                "stage": "segment",
                "event": "frame",
                "name": name,
                "index": out_index,
                "instances": total,
                "pixel_fraction": record["pixel_fraction"],
                "max_conf": record["max_conf"],
                "ms": elapsed_ms,
            }
        )

    totals = summarize(records, time.time() - started)
    summary = {
        "version": 1,
        "stage": "segment",
        "createdAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {
            "weights": args.weights,
            "name": os.path.basename(args.weights),
            "task": task,
            "classes": [str(value) for value in class_names.values()],
        },
        "params": {
            "conf": args.conf,
            "stride": args.stride,
            "tile": args.tile,
            "imgsz": args.imgsz or None,
            "maxFrames": args.max_frames or None,
        },
        "device": device,
        "images_dir": relative_to(args.site, args.images),
        "totals": totals,
        "frames": records,
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    emit({"stage": "segment", "event": "done", **totals})
    return 0


def main(argv):
    args = parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
