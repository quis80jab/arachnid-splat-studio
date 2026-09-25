"""Tiled NN inference: tile geometry, coordinate mapping, seam de-duplication and semantic stitching.

Pure numpy (no torch/model imports) so the geometry and merge rules are unit-tested
without weights. `model_node_runtime.py` calls these around its adapters; the
same request field is used by the in-browser runner:

    tiling: {grid: [cols, rows] | null, overlap: [0, 0.5), merge: nms | concat | mean | max | stitch,
             nmsIou: (0, 1], perClassConf?: {className: conf}}

Tile placement is the web shim's tileRects() (web/sw/model-runs.js) exactly, so the Mac
backend, the RTX 2080 and the browser/WebGPU runners cut identical tiles. Defaults match the
shim (overlap 0, merge nms, nmsIou 0.5). Merges that do not fit the model type fall back to
its default: instances nms (nms | concat | stitch), semantic stitch (stitch | mean | max).
  nms     plain class-aware box NMS, IoU > nmsIou, highest score first (browser parity)
  concat  keep every tile detection
  stitch  instances: seam-aware — drop seam-cut partials a neighbour saw whole, reassemble
          objects larger than the overlap across seams, then union remaining duplicates;
          semantic: feathered (linear overlap ramp) probability blend
  mean    semantic: unweighted mean of tile probabilities
  max     semantic: per-pixel max of tile probabilities

Lineage: the L4 worker's modelaseg / rustseg tiled passes (NxN overlapping crops,
overlap 0.2, per-class gates {screws 0.20, water 0.60, rest 0.35}) and the labeler's
`infer_tiled` (points offset to full-image coords, per-class NMS on seams).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

SCHEMA = "arachnid.nn-tiling/v1"
MAX_GRID = 16
MAX_TILES = 256
CUT_EPS = 2.0          # px: a box this close to an internal tile edge is "cut" by it
CUT_IOS = 0.7          # intersection / smaller area that marks a seam duplicate of a cut detection
MERGES = ("nms", "concat", "mean", "max", "stitch")
INSTANCE_MERGES = ("nms", "concat", "stitch")
SEMANTIC_MERGES = ("stitch", "mean", "max")


def effective_merge(merge, kind):
    """The merge actually applied for a model type ('instance' | 'semantic')."""
    if kind == "semantic":
        return merge if merge in SEMANTIC_MERGES else "stitch"
    return merge if merge in INSTANCE_MERGES else "nms"


def js_round(v):
    """Math.round (half up), so tile edges equal the browser's."""
    return int(math.floor(v + 0.5))


class TilingRefusal(ValueError):
    pass


def _require(condition, message):
    if not condition:
        raise TilingRefusal(message)


def parse_tiling(raw):
    """Validate the request field. None, absent, or a 1x1 grid means untiled (current behaviour)."""
    if raw is None:
        return None
    _require(isinstance(raw, dict), "tiling must be an object or null")
    _require(not set(raw) - {"grid", "overlap", "merge", "nmsIou", "perClassConf"}, "unknown tiling fields")
    grid = raw.get("grid")
    if grid is None:
        return None
    _require(isinstance(grid, (list, tuple)) and len(grid) == 2 and all(type(v) is int for v in grid),
             "tiling.grid must be [cols, rows] integers or null")
    cols, rows = grid
    _require(1 <= cols <= MAX_GRID and 1 <= rows <= MAX_GRID, f"tiling.grid must be [cols, rows] with whole numbers from 1 to {MAX_GRID}")
    if cols == rows == 1:
        return None
    overlap = raw.get("overlap", 0.0)
    _require(type(overlap) in (int, float) and math.isfinite(overlap) and 0 <= overlap < 0.5, "tiling.overlap must be a fraction from 0 up to (not including) 0.5")
    merge = raw.get("merge", "nms")
    _require(merge in MERGES, f"tiling.merge must be one of {', '.join(MERGES)}")
    iou = raw.get("nmsIou", 0.5)
    _require(type(iou) in (int, float) and math.isfinite(iou) and 0 < iou <= 1, "tiling.nmsIou must be in (0, 1]")
    per = raw.get("perClassConf") or {}
    _require(isinstance(per, dict) and len(per) <= 256, "tiling.perClassConf must be a {class: confidence} map")
    clean = {}
    for name, value in per.items():
        _require(isinstance(name, str) and 0 < len(name) <= 128, "perClassConf keys must be class names")
        _require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1, f"perClassConf[{name}] must be 0..1")
        clean[name] = float(value)
    return dict(grid=[cols, rows], overlap=float(overlap), merge=merge, nmsIou=float(iou), perClassConf=clean)


@dataclass(frozen=True)
class Tile:
    index: int
    col: int
    row: int
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def height(self):
        return self.y1 - self.y0

    def internal(self, width, height):
        """Sides that are tile seams (not the image border): left, top, right, bottom."""
        return (self.x0 > 0, self.y0 > 0, self.x1 < width, self.y1 < height)

    def card(self):
        return dict(index=self.index, col=self.col, row=self.row, x0=self.x0, y0=self.y0, x1=self.x1, y1=self.y1)


def tile_grid(width, height, cols, rows, overlap):
    """Row-major tiles, the web shim's tileRects() exactly: tile size W / (cols - (cols-1)·overlap)
    (float), origin round(col · tw · (1 - overlap)), extent min(W, round(x + tw)) - x."""
    _require(type(width) is int and type(height) is int and width > 0 and height > 0, "invalid image size")
    _require(cols <= width and rows <= height, "grid is finer than the image")
    tw = width / (cols - (cols - 1) * overlap)
    th = height / (rows - (rows - 1) * overlap)
    tiles = []
    for r in range(rows):
        for c in range(cols):
            x, y = js_round(c * tw * (1 - overlap)), js_round(r * th * (1 - overlap))
            tiles.append(Tile(len(tiles), c, r, x, y, min(width, js_round(x + tw)), min(height, js_round(y + th))))
    return tiles


def grid_card(tiles, width, height, tiling):
    xs = sorted({(t.x0, t.x1) for t in tiles})
    ys = sorted({(t.y0, t.y1) for t in tiles})
    ox = min((a[1] - b[0] for a, b in zip(xs, xs[1:])), default=0)
    oy = min((a[1] - b[0] for a, b in zip(ys, ys[1:])), default=0)
    return dict(schema=SCHEMA, grid=list(tiling["grid"]), overlap=tiling["overlap"], merge=tiling["merge"],
                nmsIou=tiling["nmsIou"], perClassConf=dict(tiling["perClassConf"]), tiles=len(tiles),
                tileWidth=tiles[0].width, tileHeight=tiles[0].height, overlapPixels=[int(ox), int(oy)],
                imageWidth=width, imageHeight=height, placement="web/sw/model-runs.js tileRects()")


def class_threshold(tiling, classes, class_id, base):
    per = tiling.get("perClassConf") or {}
    name = classes[int(class_id)] if 0 <= int(class_id) < len(classes) else None
    return per.get(name, base)


def model_threshold(tiling, base):
    """The model runs at the lowest gate; per-class gates are applied after mapping."""
    per = (tiling or {}).get("perClassConf") or {}
    return min([base, *per.values()])


# ----------------------------------------------------------------------------- instances

@dataclass
class Instance:
    box: np.ndarray            # float64 [x1,y1,x2,y2] full-frame pixels
    score: float
    cls: int
    tile: int
    mask: np.ndarray | None = None   # bool crop, full-frame origin (mx, my)
    mx: int = 0
    my: int = 0
    row: dict | None = None    # payload row, already in frame coordinates
    cut: tuple = ()            # internal sides of its tile the box touches
    members: list = field(default_factory=list)
    parts: list = field(default_factory=list)   # [(tile, cut)] of every partial merged into it

    @property
    def area(self):
        if self.mask is not None:
            return int(self.mask.sum())
        w, h = self.box[2] - self.box[0], self.box[3] - self.box[1]
        return float(max(w, 0) * max(h, 0))


def shift_row(row, dx, dy):
    """Map one prediction row (Ultralytics summary / RF-DETR row) from tile to frame pixels."""
    out = dict(row)
    box = row.get("box")
    if isinstance(box, dict):
        out["box"] = {k: (round(float(v) + (dx if k.startswith("x") else dy), 3) if k in ("x1", "x2", "y1", "y2") else v)
                      for k, v in box.items()}
    seg = row.get("segments")
    if isinstance(seg, dict) and isinstance(seg.get("x"), list) and isinstance(seg.get("y"), list):
        out["segments"] = dict(seg, x=[round(float(v) + dx, 3) for v in seg["x"]], y=[round(float(v) + dy, 3) for v in seg["y"]])
    kp = row.get("keypoints")
    if isinstance(kp, dict) and isinstance(kp.get("x"), list):
        out["keypoints"] = dict(kp, x=[round(float(v) + dx, 3) for v in kp["x"]], y=[round(float(v) + dy, 3) for v in kp["y"]])
    return out


def crop_mask(mask):
    """Tight bool crop of a tile mask plus its tile-local origin; None for an empty mask."""
    m = np.asarray(mask) > 0.5
    ys, xs = np.nonzero(m)
    if not len(xs):
        return None, 0, 0
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    return m[y0:y1, x0:x1].copy(), int(x0), int(y0)


def instances_from_tile(tile, width, height, boxes, scores, ids, masks=None, rows=None):
    """Tile-local detections → frame-coordinate Instances, tagged with the seams they touch."""
    out = []
    sides = tile.internal(width, height)
    for i in range(len(boxes)):
        b = np.asarray(boxes[i], dtype=np.float64)
        box = b + np.array([tile.x0, tile.y0, tile.x0, tile.y0], dtype=np.float64)
        mask, mx, my = (None, 0, 0)
        if masks is not None:
            mask, lx, ly = crop_mask(masks[i])
            if mask is None:
                continue        # an accepted instance whose mask has no pixel above 0.5 draws nothing
            mx, my = tile.x0 + lx, tile.y0 + ly
        cut = tuple(name for name, internal, near in (
            ("left", sides[0], b[0] <= CUT_EPS), ("top", sides[1], b[1] <= CUT_EPS),
            ("right", sides[2], b[2] >= tile.width - CUT_EPS), ("bottom", sides[3], b[3] >= tile.height - CUT_EPS))
            if internal and near)
        row = shift_row(rows[i], tile.x0, tile.y0) if rows is not None else None
        out.append(Instance(box=box, score=float(scores[i]), cls=int(ids[i]), tile=tile.index, mask=mask, mx=mx, my=my, row=row, cut=cut))
    return out


def _interior(tile, width, height, box):
    """Box lies inside the tile and clear of the tile's own seams (image borders are fine)."""
    left, top, right, bottom = tile.internal(width, height)
    return ((box[0] >= tile.x0 + (CUT_EPS if left else 0)) and (box[1] >= tile.y0 + (CUT_EPS if top else 0))
            and (box[2] <= tile.x1 - (CUT_EPS if right else 0)) and (box[3] <= tile.y1 - (CUT_EPS if bottom else 0)))


def drop_seam_cut(instances, tiles, width, height):
    """Drop detections truncated by an internal seam when a neighbouring tile's overlap covers them.

    A truncated box that sits entirely in a neighbour's interior was seen whole (with
    context) by that neighbour; the neighbour's own detection is kept. Objects larger
    than the overlap stay (both halves) and are resolved by the merge step.
    """
    kept, dropped = [], 0
    for inst in instances:
        if inst.cut and any(t.index != inst.tile and _interior(t, width, height, inst.box) for t in tiles):
            dropped += 1
            continue
        kept.append(inst)
    return kept, dropped


def box_iou_ios(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = aa + ab - inter
    small = min(aa, ab)
    return (inter / union if union > 0 else 0.0), (inter / small if small > 0 else 0.0)


def mask_iou_ios(a, b):
    """IoU / IoS of two cropped masks in frame coordinates (only their overlap window is touched)."""
    x0, y0 = max(a.mx, b.mx), max(a.my, b.my)
    x1 = min(a.mx + a.mask.shape[1], b.mx + b.mask.shape[1])
    y1 = min(a.my + a.mask.shape[0], b.my + b.mask.shape[0])
    inter = 0
    if x1 > x0 and y1 > y0:
        wa = a.mask[y0 - a.my:y1 - a.my, x0 - a.mx:x1 - a.mx]
        wb = b.mask[y0 - b.my:y1 - b.my, x0 - b.mx:x1 - b.mx]
        inter = int(np.count_nonzero(wa & wb))
    sa, sb = int(a.mask.sum()), int(b.mask.sum())
    union = sa + sb - inter
    return (inter / union if union else 0.0), (inter / min(sa, sb) if min(sa, sb) else 0.0)


def overlap(a, b):
    if a.mask is not None and b.mask is not None:
        return mask_iou_ios(a, b)
    return box_iou_ios(a.box, b.box)


def union_into(keep, other):
    """Stitch `other` into `keep`: mask OR, box union, max score."""
    keep.box = np.array([min(keep.box[0], other.box[0]), min(keep.box[1], other.box[1]),
                         max(keep.box[2], other.box[2]), max(keep.box[3], other.box[3])])
    if keep.mask is not None and other.mask is not None:
        x0, y0 = min(keep.mx, other.mx), min(keep.my, other.my)
        x1 = max(keep.mx + keep.mask.shape[1], other.mx + other.mask.shape[1])
        y1 = max(keep.my + keep.mask.shape[0], other.my + other.mask.shape[0])
        merged = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        for m in (keep, other):
            merged[m.my - y0:m.my - y0 + m.mask.shape[0], m.mx - x0:m.mx - x0 + m.mask.shape[1]] |= m.mask
        keep.mask, keep.mx, keep.my = merged, x0, y0
    keep.score = max(keep.score, other.score)
    keep.members.append(other.tile)


def _clip_iou(a, b, region):
    """IoU of two instances restricted to `region` (x0, y0, x1, y1) — pixels when both have masks."""
    x0, y0, x1, y1 = region
    if a.mask is not None and b.mask is not None:
        def window(m):
            out = np.zeros((y1 - y0, x1 - x0), dtype=bool)
            sx0, sy0 = max(x0, m.mx), max(y0, m.my)
            sx1, sy1 = min(x1, m.mx + m.mask.shape[1]), min(y1, m.my + m.mask.shape[0])
            if sx1 > sx0 and sy1 > sy0:
                out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = m.mask[sy0 - m.my:sy1 - m.my, sx0 - m.mx:sx1 - m.mx]
            return out
        wa, wb = window(a), window(b)
        union = np.count_nonzero(wa | wb)
        return np.count_nonzero(wa & wb) / union if union else 0.0
    clip = lambda box: np.array([max(box[0], x0), max(box[1], y0), min(box[2], x1), min(box[3], y1)])
    return box_iou_ios(clip(a.box), clip(b.box))[0]


def _parts(inst):
    return inst.parts if inst.parts else [(inst.tile, inst.cut)]


def seam_partners(a, b, by_index, iou):
    """Two partials of ONE object cut by the same seam from its two sides: tile A's detection
    touches the seam shared with neighbour B, B's touches the matching seam, and inside the
    A∩B overlap strip their footprints agree (IoU >= iou)."""
    for ta, ca in _parts(a):
        for tb, cb in _parts(b):
            A, B = by_index[ta], by_index[tb]
            if A.row == B.row and abs(A.col - B.col) == 1:
                first, second = ((A, ca), (B, cb)) if A.col < B.col else ((B, cb), (A, ca))
                paired = "right" in first[1] and "left" in second[1]
            elif A.col == B.col and abs(A.row - B.row) == 1:
                first, second = ((A, ca), (B, cb)) if A.row < B.row else ((B, cb), (A, ca))
                paired = "bottom" in first[1] and "top" in second[1]
            else:
                continue
            region = (max(A.x0, B.x0), max(A.y0, B.y0), min(A.x1, B.x1), min(A.y1, B.y1))
            if paired and region[2] > region[0] and region[3] > region[1] and _clip_iou(a, b, region) >= iou:
                return True
    return False


def plain_nms(instances, iou):
    """Class-aware box NMS, highest score first, suppress IoU > iou (the browser runners' rule)."""
    kept = []
    for inst in sorted(instances, key=lambda i: -i.score):
        if not any(k.cls == inst.cls and box_iou_ios(k.box, inst.box)[0] > iou for k in kept):
            kept.append(inst)
    return kept, len(instances) - len(kept)


def merge_instances(instances, mode="nms", iou=0.5, grid=None):
    """Cross-tile merge of frame-coordinate instances (see module doc for the modes)."""
    if mode == "concat":
        return sorted(instances, key=lambda i: -i.score), 0
    if mode != "stitch":
        return plain_nms(instances, iou)
    return seam_merge(instances, iou, grid)


def seam_merge(instances, iou=0.5, grid=None):
    """Seam-aware stitch, highest score first. Seam partials (an object larger than the overlap,
    cut by one seam from both sides) are reassembled into one instance; other same-class
    duplicates (IoU >= iou, or intersection-over-smaller >= CUT_IOS when either was cut by a
    seam) are unioned into the kept instance (mask OR, box union, max score)."""
    by_index = {t.index: t for t in grid or []}
    order = sorted(instances, key=lambda i: (-i.score, i.tile))
    kept, suppressed = [], 0
    for inst in order:
        target = None
        for k in kept:
            if k.cls != inst.cls:
                continue
            if k.box[0] >= inst.box[2] or inst.box[0] >= k.box[2] or k.box[1] >= inst.box[3] or inst.box[1] >= k.box[3]:
                continue
            if by_index and (k.cut or k.parts) and inst.cut and seam_partners(k, inst, by_index, iou):
                target = k
                break
            u, s = overlap(k, inst)
            if u >= iou or ((k.cut or inst.cut) and s >= CUT_IOS):
                target = k
                break
        if target is None:
            kept.append(inst)
            continue
        suppressed += 1
        target.parts = _parts(target) + _parts(inst)
        union_into(target, inst)
    return kept, suppressed


def finalize_rows(instances, polygon=None):
    """Payload rows for merged instances, in frame pixels. Stitched rows get the union box
    (and, when `polygon(mask, mx, my)` is available, the union outline)."""
    rows = []
    for inst in instances:
        row = dict(inst.row or {})
        row["confidence"] = round(float(inst.score), 8)
        box = row.get("box")
        if isinstance(box, dict) or box is None:
            row["box"] = dict(x1=round(float(inst.box[0]), 3), y1=round(float(inst.box[1]), 3),
                              x2=round(float(inst.box[2]), 3), y2=round(float(inst.box[3]), 3))
        if inst.members and inst.mask is not None and polygon is not None and isinstance(row.get("segments"), dict):
            outline = polygon(inst.mask, inst.mx, inst.my)
            if outline is not None:
                row["segments"] = outline
        if inst.members:
            row["stitchedTiles"] = sorted({inst.tile, *inst.members})
        if "maskPixels" in row and inst.mask is not None:
            row["maskPixels"] = int(inst.mask.sum())
        rows.append(row)
    return rows


def rasterize_instances(instances, width, height, class_count):
    """Label/confidence rasters: highest score wins overlaps, ties keep first; 255 = no prediction."""
    labels = np.full((height, width), 255, dtype=np.uint8)
    best = np.zeros((height, width), dtype=np.float32)
    for inst in instances:
        if inst.mask is None:
            continue
        h, w = inst.mask.shape
        region_l = labels[inst.my:inst.my + h, inst.mx:inst.mx + w]
        region_b = best[inst.my:inst.my + h, inst.mx:inst.mx + w]
        selected = inst.mask & ((inst.score > region_b) | (region_l == 255))
        region_l[selected] = inst.cls
        region_b[selected] = inst.score
    confidence = np.where(labels != 255, np.maximum(1, np.rint(best * 255)), 0).astype(np.uint8)
    return labels, confidence


# ----------------------------------------------------------------------------- semantic

def ramp(length, taper_start, taper_end):
    """1 in the body, tapering linearly toward a seam across its overlap; never 0, so every
    pixel keeps a defined weight. A zero taper (image border / no neighbour) stays at 1."""
    w = np.ones(length, dtype=np.float32)
    if taper_start > 0:
        n = min(taper_start, length)
        w[:n] = np.minimum(w[:n], (np.arange(n, dtype=np.float32) + 0.5) / taper_start)
    if taper_end > 0:
        n = min(taper_end, length)
        w[length - n:] = np.minimum(w[length - n:], ((np.arange(n, dtype=np.float32) + 0.5) / taper_end)[::-1])
    return w


def overlap_extents(tiles):
    """Per tile: pixels shared with the left/top/right/bottom neighbour."""
    by = {(t.col, t.row): t for t in tiles}
    out = {}
    for t in tiles:
        left = by.get((t.col - 1, t.row)); right = by.get((t.col + 1, t.row))
        top = by.get((t.col, t.row - 1)); bottom = by.get((t.col, t.row + 1))
        out[t.index] = (max(0, left.x1 - t.x0) if left else 0, max(0, top.y1 - t.y0) if top else 0,
                        max(0, t.x1 - right.x0) if right else 0, max(0, t.y1 - bottom.y0) if bottom else 0)
    return out


def tile_weight(tile, extents):
    """Separable blend weight of one tile (tapers only toward neighbouring tiles)."""
    left, top, right, bottom = extents[tile.index]
    return ramp(tile.height, top, bottom)[:, None] * ramp(tile.width, left, right)[None, :]


class SemanticStitcher:
    """Accumulate per-tile class probabilities (C x th x tw, already at tile pixel size), then read
    out argmax labels and winning probability at native size. mode: stitch (feathered overlap
    blend, no hard seams), mean (unweighted average) or max (per-pixel max)."""

    def __init__(self, tiles, width, height, classes, mode="stitch"):
        _require(mode in SEMANTIC_MERGES, f"semantic merge must be one of {SEMANTIC_MERGES}")
        self.tiles, self.width, self.height, self.mode = tiles, width, height, mode
        self.extents = overlap_extents(tiles)
        self.acc = np.zeros((classes, height, width), dtype=np.float32)
        self.wsum = np.zeros((height, width), dtype=np.float32)

    def add(self, tile, probs):
        probs = np.asarray(probs, dtype=np.float32)
        _require(probs.shape == (self.acc.shape[0], tile.height, tile.width), "tile probabilities have the wrong shape")
        _require(np.isfinite(probs).all(), "tile probabilities are not finite")
        region = (slice(None), slice(tile.y0, tile.y1), slice(tile.x0, tile.x1))
        if self.mode == "max":
            np.maximum(self.acc[region], probs, out=self.acc[region])
            self.wsum[tile.y0:tile.y1, tile.x0:tile.x1] = 1
            return
        w = tile_weight(tile, self.extents) if self.mode == "stitch" else np.ones((tile.height, tile.width), dtype=np.float32)
        self.acc[region] += probs * w[None]
        self.wsum[tile.y0:tile.y1, tile.x0:tile.x1] += w

    def result(self):
        _require(bool((self.wsum > 0).all()), "tiles do not cover the image")
        probs = self.acc / self.wsum[None]
        return probs.argmax(axis=0).astype(np.uint8), probs.max(axis=0)


def semantic_mask(labels, confidence, classes, base, tiling):
    """uint8 winning-probability mask; zero below the (per-class) threshold. Labels are never erased."""
    per = (tiling or {}).get("perClassConf") or {}
    thresholds = np.array([per.get(name, base) for name in classes], dtype=np.float32)
    accepted = confidence >= thresholds[np.minimum(labels, len(classes) - 1)]
    return np.where(accepted, np.maximum(1, np.rint(confidence * 255)), 0).astype(np.uint8)


def mask_outline(mask, mx, my):
    """Largest external contour of a frame-origin bool crop as Ultralytics-style segments
    ({x: [...], y: [...]} in frame pixels), or None when OpenCV is unavailable/degenerate."""
    try:
        import cv2
    except ImportError:
        return None
    contours, _ = cv2.findContours(np.ascontiguousarray(mask, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    best = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(best) < 3:
        return None
    return dict(x=[round(float(x) + mx, 3) for x in best[:, 0]], y=[round(float(y) + my, 3) for y in best[:, 1]])
