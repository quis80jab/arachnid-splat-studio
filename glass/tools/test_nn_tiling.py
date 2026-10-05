"""Tiled NN inference: geometry, coordinate mapping, seam de-duplication, semantic stitching.

CPU-only, synthetic images and fake adapters; no weights, captures or servers.

PYTHONDONTWRITEBYTECODE=1 ~/.venvs/crackseg/bin/python -B -m pytest \
    -q -p no:cacheprovider tools/test_nn_tiling.py
"""
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
from PIL import Image
import pytest

import nn_tiling as tiles
import model_node_runtime as runtime

T3 = dict(grid=[3, 3], overlap=0.2, merge="nms", nmsIou=0.5)
S3 = dict(T3, merge="stitch")
# web/sw/model-runs.js tileRects() for the same inputs (captured with node from the shim).
SHIM_RECTS = {
    (1280, 720, 3, 3, 0.2): [[0, 0, 492, 277], [394, 0, 492, 277], [788, 0, 492, 277], [0, 222, 492, 277], [394, 222, 492, 277],
                             [788, 222, 492, 277], [0, 443, 492, 277], [394, 443, 492, 277], [788, 443, 492, 277]],
    (1280, 720, 2, 2, 0.2): [[0, 0, 711, 400], [569, 0, 711, 400], [0, 320, 711, 400], [569, 320, 711, 400]],
    (641, 479, 3, 2, 0.25): [[0, 0, 256, 274], [192, 0, 256, 274], [385, 0, 256, 274], [0, 205, 256, 274], [192, 205, 256, 274], [385, 205, 256, 274]],
    (1920, 1440, 4, 3, 0.1): [[0, 0, 519, 514], [467, 0, 519, 514], [934, 0, 519, 514], [1401, 0, 519, 514], [0, 463, 519, 514], [467, 463, 519, 514],
                              [934, 463, 519, 514], [1401, 463, 519, 514], [0, 926, 519, 514], [467, 926, 519, 514], [934, 926, 519, 514], [1401, 926, 519, 514]],
}


# ----------------------------------------------------------------------------- request field

def test_parse_tiling_off_defaults_and_refusals():
    assert tiles.parse_tiling(None) is None
    assert tiles.parse_tiling({"grid": None}) is None
    assert tiles.parse_tiling({"grid": [1, 1], "overlap": 0.3}) is None
    got = tiles.parse_tiling({"grid": [3, 2]})
    assert got == dict(grid=[3, 2], overlap=0.0, merge="nms", nmsIou=0.5, perClassConf={}), "defaults match the web shim"
    for merge in ("nms", "concat", "mean", "max", "stitch"):
        assert tiles.parse_tiling({"grid": [2, 2], "merge": merge})["merge"] == merge
    assert tiles.parse_tiling({"grid": [16, 16]})["grid"] == [16, 16]
    got = tiles.parse_tiling({"grid": [2, 2], "overlap": 0.25, "merge": "stitch", "nmsIou": 0.4, "perClassConf": {"screws": 0.2, "water": 0.6}})
    assert got["perClassConf"] == {"screws": 0.2, "water": 0.6} and got["merge"] == "stitch"
    for bad in ({"grid": [0, 2]}, {"grid": [17, 1]}, {"grid": [2, 2], "overlap": 0.5}, {"grid": [2, 2], "merge": "feather"},
                {"grid": [2, 2], "nmsIou": 0}, {"grid": [2, 2], "perClassConf": {"a": 2}}, {"grid": [2.0, 2]},
                {"grid": [2, 2], "extra": 1}, "3x3"):
        with pytest.raises(tiles.TilingRefusal):
            tiles.parse_tiling(bad)


# ----------------------------------------------------------------------------- geometry

@pytest.mark.parametrize("key", sorted(SHIM_RECTS))
def test_tile_grid_is_the_web_shim_tile_rects(key):
    width, height, cols, rows, overlap = key
    grid = tiles.tile_grid(width, height, cols, rows, overlap)
    assert [[t.x0, t.y0, t.width, t.height] for t in grid] == SHIM_RECTS[key]


@pytest.mark.parametrize("width,height,cols,rows,overlap", [
    (1920, 1440, 3, 3, 0.2), (1920, 1080, 2, 2, 0.0), (641, 479, 3, 2, 0.45), (100, 100, 16, 16, 0.1), (1000, 300, 4, 1, 0.25)])
def test_tile_grid_covers_the_frame_and_overlaps(width, height, cols, rows, overlap):
    grid = tiles.tile_grid(width, height, cols, rows, overlap)
    assert len(grid) == cols * rows
    assert max(t.width for t in grid) - min(t.width for t in grid) <= 1 and max(t.height for t in grid) - min(t.height for t in grid) <= 1
    covered = np.zeros((height, width), dtype=int)
    for t in grid:
        assert 0 <= t.x0 < t.x1 <= width and 0 <= t.y0 < t.y1 <= height
        covered[t.y0:t.y1, t.x0:t.x1] += 1
    assert covered.min() >= 1
    assert min(t.x0 for t in grid) == 0 and max(t.x1 for t in grid) == width
    assert min(t.y0 for t in grid) == 0 and max(t.y1 for t in grid) == height
    card = tiles.grid_card(grid, width, height, dict(grid=[cols, rows], overlap=overlap, merge="nms", nmsIou=0.5, perClassConf={}))
    if cols > 1:
        assert card["overlapPixels"][0] >= int(overlap * grid[0].width) - 1
    assert grid[0].internal(width, height) == (False, False, cols > 1, rows > 1)


def test_coordinate_mapping_shifts_boxes_masks_and_polygons():
    grid = tiles.tile_grid(300, 200, 3, 2, 0.2)
    tile = grid[4]  # middle column, bottom row
    mask = np.zeros((tile.height, tile.width), dtype=np.float32)
    mask[10:20, 30:45] = 1
    row = dict(name="screw", **{"class": 1}, confidence=0.9, box=dict(x1=30, y1=10, x2=45, y2=20),
               segments=dict(x=[30, 45, 45, 30], y=[10, 10, 20, 20]))
    [inst] = tiles.instances_from_tile(tile, 300, 200, [[30, 10, 45, 20]], [0.9], [1], [mask], [row])
    assert inst.box.tolist() == [tile.x0 + 30, tile.y0 + 10, tile.x0 + 45, tile.y0 + 20]
    assert (inst.mx, inst.my) == (tile.x0 + 30, tile.y0 + 10) and inst.mask.shape == (10, 15)
    assert inst.row["box"] == dict(x1=tile.x0 + 30, y1=tile.y0 + 10, x2=tile.x0 + 45, y2=tile.y0 + 20)
    assert inst.row["segments"]["x"][0] == tile.x0 + 30 and inst.row["segments"]["y"][2] == tile.y0 + 20
    assert inst.cut == ()
    edge = tiles.instances_from_tile(tile, 300, 200, [[0, 10, 12, 20]], [0.5], [1])[0]
    assert edge.cut == ("left",), "touching an internal seam marks the detection as cut"
    border = tiles.instances_from_tile(grid[0], 300, 200, [[0, 0, 12, 20]], [0.5], [1])[0]
    assert border.cut == (), "the image border is not a seam"


# ----------------------------------------------------------------------------- seam de-dup

def _square_detector(crop, threshold=0.25):
    """Fake instance model: every connected white blob in the tile is one instance (score by size)."""
    import cv2
    a = (np.asarray(crop.convert("L")) > 127).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(a, connectivity=8)
    boxes, scores, ids, masks, rows = [], [], [], [], []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        m = (labels == k).astype(np.float32)
        score = min(0.99, 0.5 + area / 4000)
        boxes.append([x, y, x + w, y + h]); scores.append(score); ids.append(0); masks.append(m)
        ys, xs = np.nonzero(m)
        rows.append(dict(name="blob", **{"class": 0}, confidence=score, box=dict(x1=float(x), y1=float(y), x2=float(x + w), y2=float(y + h)),
                         segments=dict(x=[float(x), float(x + w), float(x + w), float(x)], y=[float(y), float(y), float(y + h), float(y + h)])))
    h, w = a.shape
    return dict(boxes=np.array(boxes, dtype=float).reshape(-1, 4), scores=np.array(scores), ids=np.array(ids),
                masks=np.array(masks).reshape(-1, h, w), rows=rows, capped=False)


def _instances(image, tiling):
    w, h = image.size
    grid = tiles.tile_grid(w, h, *tiling["grid"], tiling["overlap"])
    found = []
    for t in grid:
        r = _square_detector(image.crop((t.x0, t.y0, t.x1, t.y1)))
        found += tiles.instances_from_tile(t, w, h, r["boxes"], r["scores"], r["ids"], r["masks"], r["rows"])
    kept, dropped = tiles.drop_seam_cut(found, grid, w, h) if tiling["merge"] == "stitch" else (found, 0)
    merged, suppressed = tiles.merge_instances(kept, tiling["merge"], tiling["nmsIou"], grid)
    return grid, found, merged, dropped, suppressed


def _canvas(w, h, rects):
    a = np.zeros((h, w, 3), dtype=np.uint8)
    for x0, y0, x1, y1 in rects:
        a[y0:y1, x0:x1] = 255
    return Image.fromarray(a)


def test_object_inside_an_overlap_is_counted_once():
    grid = tiles.tile_grid(600, 300, 3, 1, 0.3)
    seam = (grid[1].x0 + grid[0].x1) // 2          # centre of the 0/1 overlap
    image = _canvas(600, 300, [(seam - 6, 140, seam + 6, 152)])
    for merge in ("nms", "stitch"):
        _, found, merged, _, _ = _instances(image, dict(T3, grid=[3, 1], overlap=0.3, merge=merge))
        assert len(found) == 2, "both overlapping tiles see it"
        assert len(merged) == 1, merge
    _, _, merged, _, _ = _instances(image, dict(T3, grid=[3, 1], overlap=0.3, merge="concat"))
    assert len(merged) == 2, "concat keeps every tile detection"


def test_object_straddling_a_seam_is_not_duplicated():
    grid = tiles.tile_grid(600, 300, 3, 1, 0.2)
    edge = grid[0].x1                                # tile 0's right seam lies inside tile 1
    image = _canvas(600, 300, [(edge - 10, 100, edge + 10, 120)])
    _, found, merged, dropped, _ = _instances(image, dict(S3, grid=[3, 1], overlap=0.2))
    assert len(found) == 2 and dropped == 1, "tile 0's truncated half is dropped; tile 1 saw it whole"
    assert len(merged) == 1
    assert merged[0].box.tolist() == [edge - 10, 100, edge + 10, 120]
    # Plain NMS (browser parity) cannot join a half box with IoU exactly 0.5: the seam duplicate stays.
    _, _, merged, _, _ = _instances(image, dict(T3, grid=[3, 1], overlap=0.2))
    assert len(merged) == 2


def test_large_object_across_seams_is_reassembled_in_both_modes():
    grid = tiles.tile_grid(600, 300, 3, 1, 0.1)
    x0, x1 = grid[0].x1 - 120, grid[1].x0 + 120                                  # wider than the overlap
    for merge in ("nms", "stitch"):
        _, found, merged, dropped, suppressed = _instances(_canvas(600, 300, [(x0, 100, x1, 130)]), dict(T3, grid=[3, 1], overlap=0.1, merge=merge))
        assert len(found) == 2 and dropped == 0
        if merge == "nms":
            assert len(merged) == 2, "plain NMS keeps both halves of an object wider than the overlap"
            continue
        assert suppressed == 1 and len(merged) == 1
        assert merged[0].box.tolist() == [x0, 100, x1, 130] and merged[0].mask.sum() == (x1 - x0) * 30
    # A bar across all three tiles (two seams) is still one instance.
    _, found, merged, _, _ = _instances(_canvas(600, 300, [(20, 200, 580, 210)]), dict(S3, grid=[3, 1], overlap=0.1))
    assert len(found) == 3 and len(merged) == 1 and merged[0].box.tolist() == [20, 200, 580, 210]
    # 2-D: a blob over the centre of a 2x2 grid is cut by both seams in all four tiles.
    grid = tiles.tile_grid(400, 400, 2, 2, 0.1)
    _, found, merged, _, _ = _instances(_canvas(400, 400, [(120, 120, 280, 280)]), dict(S3, grid=[2, 2], overlap=0.1))
    assert len(found) == 4 and len(merged) == 1 and merged[0].box.tolist() == [120, 120, 280, 280]


def test_neighbouring_objects_and_other_classes_are_kept():
    a = tiles.Instance(box=np.array([0., 0, 10, 10]), score=0.9, cls=0, tile=0)
    b = tiles.Instance(box=np.array([12., 0, 22, 10]), score=0.8, cls=0, tile=1)
    c = tiles.Instance(box=np.array([0., 0, 10, 10]), score=0.7, cls=1, tile=1)
    d = tiles.Instance(box=np.array([1., 0, 11, 10]), score=0.6, cls=0, tile=1)
    for mode in ("nms", "stitch"):
        merged, suppressed = tiles.merge_instances([a, b, c, d], mode, 0.5)
        assert {(m.cls, m.score) for m in merged} == {(0, 0.9), (0, 0.8), (1, 0.7)} and suppressed == 1, mode


def test_mask_iou_uses_pixels_not_boxes():
    ring = np.ones((20, 20), dtype=bool); ring[3:17, 3:17] = False
    dot = np.zeros((20, 20), dtype=bool); dot[8:12, 8:12] = True
    a = tiles.Instance(box=np.array([0., 0, 20, 20]), score=0.9, cls=0, tile=0, mask=ring)
    b = tiles.Instance(box=np.array([0., 0, 20, 20]), score=0.8, cls=0, tile=1, mask=dot)
    assert tiles.overlap(a, b) == (0.0, 0.0)
    merged, _ = tiles.merge_instances([a, b], "stitch", 0.5)
    assert len(merged) == 2, "stitch compares pixels: same box, disjoint pixels are two instances"
    merged, _ = tiles.merge_instances([a, b], "nms", 0.5)
    assert len(merged) == 1, "nms is box NMS, like the browser runner"


def test_rasterize_highest_score_wins_and_255_is_empty():
    m = np.ones((4, 4), dtype=bool)
    a = tiles.Instance(box=np.array([0., 0, 4, 4]), score=0.4, cls=1, tile=0, mask=m, mx=0, my=0)
    b = tiles.Instance(box=np.array([2., 2, 6, 6]), score=0.8, cls=2, tile=0, mask=m, mx=2, my=2)
    labels, conf = tiles.rasterize_instances([a, b], 8, 8, 3)
    assert labels[0, 0] == 1 and labels[3, 3] == 2 and labels[7, 7] == 255
    assert conf[3, 3] == round(0.8 * 255) and conf[7, 7] == 0


# ----------------------------------------------------------------------------- semantic

def test_semantic_stitching_is_exact_for_consistent_tiles_and_smooth_across_seams():
    w, h, classes = 300, 200, 3
    grid = tiles.tile_grid(w, h, 3, 2, 0.25)
    truth = np.random.default_rng(0).random((classes, h, w)).astype(np.float32)
    truth /= truth.sum(0, keepdims=True)
    s = tiles.SemanticStitcher(grid, w, h, classes)
    for t in grid:
        s.add(t, truth[:, t.y0:t.y1, t.x0:t.x1])
    labels, conf = s.result()
    assert np.array_equal(labels, truth.argmax(0)) and np.allclose(conf, truth.max(0), atol=1e-5)
    # Tiles that disagree: left tile says class 0, right tile says class 1. The blend ramps
    # across the overlap instead of flipping at a hard seam.
    grid = tiles.tile_grid(200, 50, 2, 1, 0.4)
    s = tiles.SemanticStitcher(grid, 200, 50, 2)
    for t, cls in zip(grid, (0, 1)):
        p = np.zeros((2, t.height, t.width), dtype=np.float32); p[cls] = 1
        s.add(t, p)
    labels, conf = s.result()
    row = s.acc[1, 25] / s.wsum[25]
    overlap = slice(grid[1].x0, grid[0].x1)
    assert labels[25, 0] == 0 and labels[25, -1] == 1
    assert np.all(np.diff(row[overlap]) >= -1e-6) and 0 < row[overlap].min() < 0.1 and 0.9 < row[overlap].max() < 1 and len(np.unique(np.round(row[overlap], 3))) > 10
    assert conf.min() >= 0.5


def test_semantic_mean_and_max_merges():
    grid = tiles.tile_grid(200, 50, 2, 1, 0.4)
    for mode, expect in (("mean", 0.5), ("max", 1.0)):
        s = tiles.SemanticStitcher(grid, 200, 50, 2, mode)
        for t, cls in zip(grid, (0, 1)):
            p = np.zeros((2, t.height, t.width), dtype=np.float32); p[cls] = 1
            s.add(t, p)
        labels, conf = s.result()
        middle = (grid[1].x0 + grid[0].x1) // 2
        assert conf[25, middle] == pytest.approx(expect) and labels[25, 0] == 0 and labels[25, -1] == 1
    assert tiles.effective_merge("nms", "semantic") == "stitch" and tiles.effective_merge("mean", "instance") == "nms"


def test_semantic_mask_per_class_threshold_never_erases_labels():
    labels = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    conf = np.array([[0.5, 0.5], [0.7, 0.3]], dtype=np.float32)
    mask = tiles.semantic_mask(labels, conf, ["sky", "water"], 0.4, dict(perClassConf={"water": 0.6}))
    assert mask.tolist() == [[128, 0], [178, 0]]


# ----------------------------------------------------------------------------- runtime end to end

class FakeTiledInstanceAdapter:
    def __init__(self, task="segment"):
        self.info = dict(framework="synthetic", task=task, architecture="blob", classes=["blob"], device="cpu", adapter="synthetic")
        self.tile_batches = []

    def predict(self, frame, image):
        raise AssertionError("tiled run must not call the untiled path")

    def tile_instances(self, crops, threshold):
        self.tile_batches.append(len(crops))
        return [_square_detector(c, threshold) for c in crops]


def _request(tmp_path, image, tiling, kind="json"):
    path = tmp_path / "frame.png"
    image.save(path)
    weights = tmp_path / "synthetic.pt"
    weights.write_bytes(b"not loaded by fake adapter")
    return dict(adapter="auto", modelId="synthetic", weights=str(weights), output=kind, imgsz=64, confidence=0.25,
                device="cpu", frames=[dict(key="000001", input=str(path))], outDir=str(tmp_path / "prediction"), tiling=tiling)


def test_runtime_tiled_json_is_frame_coordinates_and_deduplicated(tmp_path):
    grid = tiles.tile_grid(600, 300, 3, 3, 0.2)
    edge = grid[0].x1
    blobs = [(edge - 10, 20, edge + 10, 40), (300, 150, 306, 156), (10, 250, 16, 256)]
    adapter = FakeTiledInstanceAdapter()
    result = runtime.run(_request(tmp_path, _canvas(600, 300, blobs), S3), adapter_factory=lambda _: adapter)
    assert adapter.tile_batches == [9]
    frame = json.loads((tmp_path / "prediction" / result["frames"][0]["data"]).read_text())
    boxes = sorted((p["box"]["x1"], p["box"]["y1"], p["box"]["x2"], p["box"]["y2"]) for p in frame["predictions"])
    assert boxes == sorted(tuple(float(v) for v in b) for b in blobs)
    report = frame["report"]["tiling"]
    assert report["tiles"] == 9 and report["grid"] == [3, 3] and report["seamCutDropped"] >= 1
    assert result["model"]["tiling"]["grid"] == [3, 3]
    labels = np.asarray(Image.open(tmp_path / "prediction" / frame["report"]["assets"]["labels"]["data"]))
    assert labels.shape == (300, 600) and labels[25, edge] == 0 and labels[0, 0] == 255


class FakeClassifier:
    info = dict(framework="synthetic", task="classify", architecture="c", classes=["a", "b"], device="cpu", adapter="synthetic")

    def predict(self, frame, image):
        raise AssertionError("tiling must refuse before predicting")


def test_runtime_refuses_tiling_for_unsupported_tasks(tmp_path):
    with pytest.raises(runtime.Refusal, match="Tiling supports"):
        runtime.run(_request(tmp_path, _canvas(64, 64, []), T3, kind="overlay"), adapter_factory=lambda _: FakeClassifier())
    raw = _request(tmp_path, _canvas(64, 64, []), dict(T3, grid=[17, 9]))
    with pytest.raises(runtime.Refusal, match="grid"):
        runtime.run(raw, adapter_factory=lambda _: pytest.fail("validation must precede load"))


class FakeSemanticAdapter:
    def __init__(self):
        self.info = dict(framework="synthetic", task="segment", architecture="halves", classes=["dark", "bright"], device="cpu", adapter="synthetic")

    def predict(self, frame, image):
        raise AssertionError("tiled run must not call the untiled path")

    def tile_probabilities(self, crops):
        for crop in crops:
            v = np.asarray(crop.convert("L"), dtype=np.float32) / 255
            yield np.stack([1 - v * 0.8 - 0.1, v * 0.8 + 0.1]).astype(np.float32)


def test_runtime_semantic_tiling_stitches_labels(tmp_path):
    image = _canvas(300, 200, [(150, 0, 300, 200)])
    result = runtime.run(_request(tmp_path, image, dict(T3, grid=[2, 2]), kind="labels"), adapter_factory=lambda _: FakeSemanticAdapter())
    labels = np.asarray(Image.open(tmp_path / "prediction" / result["frames"][0]["data"]))
    assert labels[:, :150].max() == 0 and labels[:, 150:].min() == 1
    assert result["frames"][0]["report"]["tiling"]["tiles"] == 4
