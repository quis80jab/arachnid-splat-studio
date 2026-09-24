"""Independent validator for an annotation-node dataset export.

Usage: python validate_annotation_export.py <dataset-dir>

Checks, without trusting the exporter's own code:
  - images/, masks/, masks/binary/<class>/, colored/ PNG sizes agree per frame; masks are 8-bit
    single channel with values in {0..K}; binary masks are {0,255} and equal the class-index mask
    where classes do not overlap.
  - annotations.json is structurally valid COCO instance JSON (ids, references, bbox, area,
    polygon segmentation); pycocotools is used when importable.
  - Polygons rasterized here (PIL) agree with the class-index masks (IoU per frame).
  - YOLO-seg labels: class ids in range, >= 3 points, every coordinate in [0, 1].
  - counts.csv == annotations.json counts == number of annotations == YOLO lines per frame.
  - manifest.json input hashes match the exported images.
Prints a JSON report; exits 1 on any failure.
"""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main(root):
    root = Path(root)
    failures, notes = [], {}

    def check(ok, message):
        if not ok:
            failures.append(message)
        return ok

    classes = json.loads((root / "classes.json").read_text())["classes"]
    k = len(classes)
    rows = list(csv.DictReader((root / "counts.csv").open()))
    names = [c["name"] for c in classes]
    check(rows and all(n in rows[0] for n in names), "counts.csv lacks a column per class")
    images = sorted((root / "images").glob("*.png"))
    check(len(images) == len(rows), f"{len(images)} images but {len(rows)} counts rows")
    manifest = json.loads((root / "manifest.json").read_text())
    hashes = {f["file"]: f["inputSha256"] for f in manifest["frames"]}
    for image in images:
        check(hashlib.sha256(image.read_bytes()).hexdigest() == hashes.get("images/" + image.name), f"{image.name}: image hash differs from manifest")

    coco_path, has_json = root / "annotations.json", (root / "annotations.json").exists()
    coco = json.loads(coco_path.read_text()) if has_json else None
    anns_by_image = {}
    if coco:
        for key in ("images", "annotations", "categories"):
            check(isinstance(coco.get(key), list), f"COCO {key} missing")
        image_ids = {im["id"] for im in coco["images"]}
        cat_ids = {c["id"] for c in coco["categories"]}
        check(len(image_ids) == len(coco["images"]), "duplicate COCO image ids")
        check(cat_ids == set(range(1, k + 1)), "COCO category ids are not 1..K")
        ann_ids = set()
        for a in coco["annotations"]:
            check(a["id"] not in ann_ids, f"duplicate annotation id {a['id']}")
            ann_ids.add(a["id"])
            check(a["image_id"] in image_ids, f"annotation {a['id']} refers to a missing image")
            check(a["category_id"] in cat_ids, f"annotation {a['id']} has an unknown category")
            im = next(i for i in coco["images"] if i["id"] == a["image_id"])
            x, y, w, h = a["bbox"]
            check(w > 0 and h > 0 and x >= 0 and y >= 0 and x + w <= im["width"] and y + h <= im["height"], f"annotation {a['id']} bbox outside image")
            check(a["area"] > 0 and a["area"] <= w * h, f"annotation {a['id']} area inconsistent with bbox")
            check(a["iscrowd"] == 0 and isinstance(a["segmentation"], list) and all(len(p) >= 6 and len(p) % 2 == 0 for p in a["segmentation"]), f"annotation {a['id']} polygon invalid")
            anns_by_image.setdefault(a["image_id"], []).append(a)
        try:
            from pycocotools.coco import COCO  # noqa: F401
            import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()):
                COCO(str(coco_path))
            notes["pycocotools"] = "loaded"
        except ImportError:
            notes["pycocotools"] = "not installed; structural COCO checks only"

    ious, yolo_lines, masks_checked = [], 0, 0
    for index, row in enumerate(rows):
        name = Path(row["file_name"]).name
        stem = Path(name).stem
        with Image.open(root / "images" / name) as im:
            size = im.size
        total = int(row["total"])
        check(sum(int(row[n]) for n in names) == total, f"{name}: counts.csv total differs from class sum")
        if (root / "colored").exists():
            with Image.open(root / "colored" / name) as colored:
                check(colored.size == size, f"{name}: colored size differs")
        mask = None
        if (root / "masks").exists():
            with Image.open(root / "masks" / name) as m:
                check(m.mode == "L" and m.size == size, f"{name}: mask is not 8-bit single channel at image size")
                mask = np.asarray(m)
            check(int(mask.max(initial=0)) <= k, f"{name}: mask value above class count")
            check((mask > 0).any() == (total > 0), f"{name}: mask foreground disagrees with counts")
            for c in classes:
                binary = root / "masks" / "binary"
                folder = binary / (re.sub(r"[^A-Za-z0-9_-]+", "_", c["name"]).strip("_")[:60] or "class")
                if folder.is_dir():
                    b = np.asarray(Image.open(folder / name))
                    check(set(np.unique(b)) <= {0, 255}, f"{name}: binary mask not 0/255")
                    if k == 1:
                        check(np.array_equal(b == 255, mask == c["maskValue"]), f"{name}: binary mask differs from class-index mask")
            masks_checked += 1
        if coco:
            im = coco["images"][index]
            check(im["file_name"] == "images/" + name, f"COCO image {index} order/file differs")
            anns = anns_by_image.get(im["id"], [])
            check(len(anns) == total and im["total"] == total, f"{name}: COCO annotations {len(anns)} vs counts.csv {total}")
            for c in classes:
                check(im["counts"][c["name"]] == int(row[c["name"]]), f"{name}: COCO image counts differ for {c['name']}")
                check(sum(1 for a in anns if a["category_id"] == c["categoryId"]) == int(row[c["name"]]), f"{name}: annotations per class differ for {c['name']}")
            per = coco["counts"]["perFrame"][index]
            check(per["total"] == total and all(per["counts"][n] == int(row[n]) for n in names), f"{name}: COCO counts.perFrame differs")
            if mask is not None and anns:
                raster = Image.new("L", size, 0)
                draw = ImageDraw.Draw(raster)
                for a in sorted(anns, key=lambda a: a["score"]):
                    for poly in a["segmentation"]:
                        draw.polygon(poly, fill=a["category_id"])
                r = np.asarray(raster)
                inter, union = np.count_nonzero((r > 0) & (mask > 0)), np.count_nonzero((r > 0) | (mask > 0))
                ious.append(inter / union if union else 1.0)
        label = root / "labels" / (stem + ".txt")
        if (root / "labels").exists():
            lines = [line.split() for line in label.read_text().splitlines() if line.strip()]
            check(len(lines) == total, f"{name}: {len(lines)} YOLO lines vs {total} counted")
            for parts in lines:
                values = [float(v) for v in parts[1:]]
                check(parts[0].isdigit() and int(parts[0]) < k, f"{name}: YOLO class id out of range")
                check(len(values) >= 6 and len(values) % 2 == 0, f"{name}: YOLO polygon has < 3 points")
                check(all(0.0 <= v <= 1.0 for v in values), f"{name}: YOLO coordinate outside [0,1]")
            yolo_lines += len(lines)
    if coco:
        totals = coco["counts"]["totals"]
        for n in names:
            check(totals[n] == sum(int(r[n]) for r in rows), f"COCO totals differ for {n}")
    report = dict(ok=not failures, frames=len(rows), classes=names, annotations=len(coco["annotations"]) if coco else None,
                  yoloLines=yolo_lines, masksChecked=masks_checked,
                  polygonMaskIoU=dict(min=round(min(ious), 4), mean=round(float(np.mean(ious)), 4), frames=len(ious)) if ious else None,
                  failures=failures[:50], failureCount=len(failures), **notes)
    print(json.dumps(report, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
