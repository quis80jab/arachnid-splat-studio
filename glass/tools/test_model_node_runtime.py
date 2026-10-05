"""CPU-only synthetic/ONNX tests; no user weights, captures, downloads or servers.

PYTHONDONTWRITEBYTECODE=1 ~/.venvs/crackseg/bin/python -B -m pytest \
    -q -p no:cacheprovider tools/test_model_node_runtime.py
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True

import numpy as np
from PIL import Image
import pytest

import model_node_runtime as runtime


def request_at(tmp_path, *, count=2, kind="overlay", adapter="auto", size=(7, 5)):
    frames = []
    for i in range(count):
        path = tmp_path / f"source-{i}.png"
        Image.new("RGB", size, (64 + i, 128, 192)).save(path)
        frames.append(dict(key=f"{i:06}", input=str(path)))
    weights = tmp_path / "synthetic.pt"
    weights.write_bytes(b"not loaded by fake adapter")
    return dict(adapter=adapter, modelId="synthetic", weights=str(weights), output=kind,
                imgsz=32, confidence=0.25, device="cpu", frames=frames, outDir=str(tmp_path / "prediction"))


class FakeAdapter:
    def __init__(self, *, task="segment", fail=None):
        self.calls = 0
        self.fail = fail
        self.info = dict(framework="synthetic", task=task, architecture="test", classes=["a", "b"], device="cpu")

    def predict(self, frame, image):
        self.calls += 1
        if self.calls == self.fail:
            raise runtime.Refusal("synthetic later-frame failure")
        return dict(preview=image.copy(), labels=np.zeros((frame.height, frame.width), np.uint8),
                    confidence=np.full((frame.height, frame.width), 128, np.uint8), report={})


def test_load_once_complete_batch_native_images_hashes_and_last_marker(tmp_path, monkeypatch):
    raw = request_at(tmp_path)
    adapter, loaded, events, writes = FakeAdapter(), [], [], []
    original_open = Path.open

    def tracked_open(path, mode="r", *args, **kwargs):
        if "x" in mode and ".part-" in str(path):
            writes.append(path.name)
        return original_open(path, mode, *args, **kwargs)

    def factory(request):
        loaded.append(request)
        return adapter

    def emit(stage, **fields):
        events.append(dict(stage=stage, **fields))
        if stage != "complete":
            assert not (Path(raw["outDir"]) / "result.json").exists()

    monkeypatch.setattr(Path, "open", tracked_open)
    result = runtime.run(raw, adapter_factory=factory, emit=emit)
    assert len(loaded) == 1 and adapter.calls == 2
    assert result["schema"] == "arachnid.model-node/v1"
    assert result["output"] == dict(kind="overlay", encoding="png", units="rgb", metric=False)
    assert writes[-1] == "result.json"
    root = Path(raw["outDir"])
    assert json.loads((root / "result.json").read_bytes()) == result
    for row in result["frames"]:
        assert row["width"] == 7 and row["height"] == 5
        assert not Path(row["data"]).is_absolute()
        assert Image.open(root / row["data"]).size == (7, 5)
        assert Image.open(root / row["preview"]).size == (7, 5)
        assert row["sha256"] == hashlib.sha256((root / row["data"]).read_bytes()).hexdigest()
    assert events[-1]["stage"] == "complete" and events[-1]["completed"] == 2
    assert not list(tmp_path.glob(".prediction.part-*"))


@pytest.mark.parametrize("existing_empty", [False, True])
def test_late_failure_never_publishes_partial_batch(tmp_path, existing_empty):
    raw = request_at(tmp_path)
    root = Path(raw["outDir"])
    if existing_empty:
        root.mkdir()
    with pytest.raises(runtime.Refusal, match="later-frame"):
        runtime.run(raw, adapter_factory=lambda _: FakeAdapter(fail=2))
    assert not (root / "result.json").exists()
    assert not root.exists() or not list(root.iterdir())
    assert not list(tmp_path.glob(".prediction.part-*"))


def test_service_precreated_empty_outdir_accepted_and_checkpoint_hash_exposed(tmp_path):
    raw = request_at(tmp_path, count=1)
    Path(raw["outDir"]).mkdir()
    result = runtime.run(raw, adapter_factory=lambda _: FakeAdapter())
    assert (Path(raw["outDir"]) / "result.json").exists()
    digest = runtime.sha256(raw["weights"])
    assert result["model"]["weightsSha256"] == result["model"]["checkpointSha256"] == digest
    assert result["model"]["checkpointKey"] == f"sha256:{digest}"


@pytest.mark.parametrize("mutation,reason", [
    ("empty", "1..4096"), ("missing", "existing file"), ("duplicate", "colliding"),
    ("case", "colliding"), ("traversal", "frame key"), ("preview_collision", "colliding"),
    ("result_collision", "colliding"), ("relative", "absolute"),
    ("nan", "finite"), ("confidence", "range"), ("size", "integer"),
    ("boolean_size", "integer"), ("device", "device must"),
])
def test_request_boundaries_before_model_load(tmp_path, mutation, reason):
    raw = request_at(tmp_path)
    if mutation == "empty":
        raw["frames"] = []
    elif mutation == "missing":
        raw["frames"][1]["input"] += ".missing"
    elif mutation == "duplicate":
        raw["frames"][1]["key"] = raw["frames"][0]["key"]
    elif mutation == "case":
        raw["frames"][0]["key"], raw["frames"][1]["key"] = "a", "A"
    elif mutation == "traversal":
        raw["frames"][0]["key"] = "../escaped"
    elif mutation == "preview_collision":
        raw["frames"][1]["key"] = raw["frames"][0]["key"] + "-preview"
    elif mutation == "result_collision":
        raw["frames"][0]["key"] = "result"
    elif mutation == "relative":
        raw["frames"][0]["input"] = "relative.png"
    elif mutation in ("nan", "confidence"):
        raw["confidence"] = float("nan") if mutation == "nan" else -0.01
    elif mutation in ("size", "boolean_size"):
        raw["imgsz"] = 2049 if mutation == "size" else True
    else:
        raw["device"] = "tpu"
    with pytest.raises(runtime.Refusal, match=reason):
        runtime.run(raw, adapter_factory=lambda _: pytest.fail("validation must precede load"))
    assert not Path(raw["outDir"]).exists()


def test_no_input_overwrite_existing_output_or_symlink(tmp_path):
    raw = request_at(tmp_path)
    before = Path(raw["frames"][0]["input"]).read_bytes()
    raw["outDir"] = str(tmp_path)
    with pytest.raises(runtime.Refusal, match="new or empty"):
        runtime.run(raw)
    assert Path(raw["frames"][0]["input"]).read_bytes() == before
    root = tmp_path / "empty"
    root.mkdir()
    link = tmp_path / "link"
    link.symlink_to(root, target_is_directory=True)
    raw["outDir"] = str(link)
    with pytest.raises(runtime.Refusal, match="symlink"):
        runtime.run(raw)


def test_output_appears_during_inference_preserve_it(tmp_path):
    raw = request_at(tmp_path, count=1)
    adapter = FakeAdapter()
    predict = adapter.predict

    def competing_output(frame, image):
        root = Path(raw["outDir"])
        root.mkdir()
        (root / "other-job.txt").write_text("keep")
        return predict(frame, image)

    adapter.predict = competing_output
    with pytest.raises(runtime.Refusal, match="new or empty"):
        runtime.run(raw, adapter_factory=lambda _: adapter)
    assert (Path(raw["outDir"]) / "other-job.txt").read_text() == "keep"
    assert not (Path(raw["outDir"]) / "result.json").exists()


@pytest.mark.parametrize("target", ["image", "weights"])
def test_source_changes_during_inference_refused(tmp_path, target):
    raw = request_at(tmp_path, count=1)
    adapter = FakeAdapter()
    predict = adapter.predict

    def mutated(frame, image):
        if target == "image":
            Image.new("RGB", image.size, "red").save(frame.input)
        else:
            Path(raw["weights"]).write_bytes(b"changed")
        return predict(frame, image)

    adapter.predict = mutated
    with pytest.raises(runtime.Refusal, match="changed"):
        runtime.run(raw, adapter_factory=lambda _: adapter)
    assert not Path(raw["outDir"]).exists()


@pytest.mark.parametrize("value", [np.array([np.nan]), np.array([np.inf]), np.array([1j]), np.array([]), np.array(["a"])])
def test_nonfinite_nonreal_and_empty_tensors_refused(value):
    with pytest.raises(runtime.Refusal):
        runtime.finite_array(value, "test")


def test_cap_checks(tmp_path, monkeypatch):
    raw = request_at(tmp_path)
    monkeypatch.setattr(runtime, "MAX_PIXELS", 34)
    with pytest.raises(runtime.Refusal, match="image cap"):
        runtime.validate_request(raw)
    with pytest.raises(runtime.Refusal, match="element cap"):
        runtime.finite_array(np.ones(3), "test", limit=2)
    with pytest.raises(runtime.Refusal, match="JSON artifact"):
        runtime.json_bytes("a" * runtime.MAX_JSON_BYTES)


def test_segformer_reuses_loader_processor_and_postprocess_once(tmp_path, monkeypatch):
    import segmentation_runtime as segmentation
    import torch

    raw = request_at(tmp_path, kind="labels")
    loaded, forwards = [], []

    class Network:
        def __call__(self, *, pixel_values):
            assert tuple(pixel_values.shape) == (1, 3, 32, 32)
            assert pixel_values.device.type == "cpu"
            forwards.append(1)
            logits = torch.zeros(1, 2, 8, 8)
            logits[:, 1] = 2
            return SimpleNamespace(logits=logits)

    def load(state, metadata, device, smoke_size):
        loaded.append((device, smoke_size))
        return Network(), dict(classes=["a", "b"], architecture="synthetic-segformer", assumptions=[])

    monkeypatch.setattr(segmentation, "read_candidate", lambda _: ({}, {}))
    monkeypatch.setattr(segmentation, "load_segformer", load)
    result = runtime.run(raw)
    assert loaded == [("cpu", 32)] and len(forwards) == 2
    assert result["model"]["framework"] == "transformers"
    for frame in result["frames"]:
        assert np.asarray(Image.open(Path(raw["outDir"]) / frame["data"])).tolist() == [[1] * 7] * 5


def test_segmentation_native_softmax_threshold_and_one_channel_sigmoid():
    image = Image.new("RGB", (3, 1), "gray")
    logits = np.zeros((1, 2, 1, 3), np.float32)
    product, classes = runtime.onnx_segmentation(logits, "NCHW", image, 0.5)
    assert classes == ["class 0", "class 1"]
    np.testing.assert_array_equal(product["labels"], [[0, 0, 0]])
    np.testing.assert_array_equal(product["confidence"], [[128, 128, 128]])
    product, _ = runtime.onnx_segmentation(logits, "NCHW", image, 0.5001)
    assert not product["confidence"].any()
    single = np.array([[[[-100.0], [0.0], [100.0]]]], dtype=np.float32)
    product, _ = runtime.onnx_segmentation(single, "NHWC", image, 0)
    np.testing.assert_array_equal(product["labels"], [[0, 0, 1]])
    assert np.isfinite(product["confidence"]).all()


def test_segmentation_resizes_logits_before_argmax():
    import torch
    image = Image.new("RGB", (11, 7))
    logits = np.array([[[[9., 0.], [0., 2.]], [[0., 8.], [0., 0.]], [[0., 0.], [7., 0.]]]], np.float32)
    product, _ = runtime.onnx_segmentation(logits, "NCHW", image, 0.25)
    expected = torch.nn.functional.interpolate(torch.tensor(logits), size=(7, 11), mode="bilinear", align_corners=False).softmax(1)
    np.testing.assert_array_equal(product["labels"], expected.argmax(1)[0].numpy())


@pytest.mark.parametrize("bad", [np.zeros((2, 2, 4, 4)), np.zeros((1, 257, 1, 1)), np.zeros((1, 2, 4, 4), np.int64), np.ones((4, 4))])
def test_segmentation_shape_dtype_gates(bad):
    with pytest.raises(runtime.Refusal):
        runtime.onnx_segmentation(bad, "NCHW", Image.new("RGB", (2, 2)), 0.25)


def yolo_result(*, count=2, masks=True, size=(3, 2)):
    width, height = size
    boxes = SimpleNamespace(xyxy=np.tile([0, 0, width, height], (count, 1)).astype(np.float32),
                            conf=np.array([0.8] * count, np.float32), cls=np.arange(count, dtype=np.float32) % 2)
    planes = np.ones((count, height, width), np.float32)
    if count > 1:
        planes[0, :, -1] = 0
    return SimpleNamespace(orig_shape=(height, width), boxes=boxes, masks=SimpleNamespace(data=planes) if masks else None,
                           keypoints=None, probs=None)


def test_yolo_overlap_ties_and_empty_predictions():
    result = yolo_result()
    data, _ = runtime.yolo_arrays(result, "segment", 3, 2, ["a", "b"], 0.25)
    labels, scores, report = runtime.yolo_segmentation(data, 3, 2, ["a", "b"])
    np.testing.assert_array_equal(labels, [[0, 0, 1], [0, 0, 1]])
    assert scores.min() == 204 and report["labelsNoPrediction"] == 255
    empty = yolo_result(count=0, masks=False)
    data, _ = runtime.yolo_arrays(empty, "segment", 3, 2, ["a", "b"], 0)
    labels, scores, _ = runtime.yolo_segmentation(data, 3, 2, ["a", "b"])
    assert (labels == 255).all() and not scores.any()


def test_yolo_zero_confidence_and_actual_mask_required():
    result = yolo_result(count=1)
    result.boxes.conf[0] = 0
    data, _ = runtime.yolo_arrays(result, "segment", 3, 2, ["a", "b"], 0)
    labels, scores, _ = runtime.yolo_segmentation(data, 3, 2, ["a", "b"])
    assert not labels.any() and (scores == 1).all()
    with pytest.raises(runtime.Refusal, match="without masks"):
        runtime.yolo_arrays(yolo_result(masks=False), "segment", 3, 2, ["a", "b"], 0.25)
    result.boxes.conf[0] = float("nan")
    with pytest.raises(runtime.Refusal, match="non-finite"):
        runtime.yolo_arrays(result, "segment", 3, 2, ["a", "b"], 0)


@pytest.mark.parametrize("task", ["detect", "classify", "pose"])
@pytest.mark.parametrize("kind", ["labels", "confidence", "depth"])
def test_nonsegment_yolo_cannot_fabricate_rasters(task, kind):
    with pytest.raises(runtime.Refusal, match="unsupported"):
        runtime.check_kind(task, kind)


def test_yolo_pose_and_classification_boundary_validation():
    result = yolo_result(count=1, masks=False)
    with pytest.raises(runtime.Refusal, match="without keypoints"):
        runtime.yolo_arrays(result, "pose", 3, 2, ["a", "b"], 0)
    result.keypoints = SimpleNamespace(data=np.array([[[1., 1., 0.9], [2., 1., 0.3]]]))
    data, _ = runtime.yolo_arrays(result, "pose", 3, 2, ["a", "b"], 0)
    assert data["keypoints"].shape == (1, 2, 3)
    result.probs = SimpleNamespace(data=np.array([0.25, 0.75]))
    data, _ = runtime.yolo_arrays(result, "classify", 3, 2, ["a", "b"], 0.9)
    assert data["scores"] == [0.25, 0.75]
    result.probs.data = np.array([0.5, 0.75])
    with pytest.raises(runtime.Refusal, match="probabilities"):
        runtime.yolo_arrays(result, "classify", 3, 2, ["a", "b"], 0)


@pytest.mark.parametrize("extension", [".pt", ".pth", ".PTH"])
def test_unknown_pt_refuses_without_yolo_loader(tmp_path, monkeypatch, extension):
    import torch
    raw = request_at(tmp_path, count=1)
    raw["weights"] = str(tmp_path / ("unknown" + extension))
    torch.save({"unknown.weight": torch.ones(2, 2)}, raw["weights"])
    monkeypatch.setattr(runtime, "YoloAdapter", lambda _: pytest.fail("must not guess YOLO architecture"))
    with pytest.raises(runtime.Refusal, match="explicit architecture"):
        runtime.run(raw)


class UnlistedCheckpointCallable:
    def __reduce__(self):
        # Harmless expression; the callable itself must still be refused.
        return eval, ("40 + 2",)


@pytest.mark.parametrize("extension", [".pt", ".pth"])
@pytest.mark.parametrize("unlisted", [False, True])
def test_yolo_retained_training_types_scoped_and_other_globals_still_refused(tmp_path, monkeypatch, unlisted, extension):
    import torch

    monkeypatch.setenv("ULTRALYTICS_SAFE_LOAD", "true")
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    monkeypatch.setenv("YOLO_AUTOINSTALL", "false")
    import ultralytics
    from ultralytics.nn.tasks import _SafeLoad
    from ultralytics.utils.loss import BboxLoss, v8SegmentationLoss
    from ultralytics.utils.tal import TaskAlignedAssigner

    raw = request_at(tmp_path, count=1, kind="labels")
    raw["weights"] = str(tmp_path / ("retained-criterion" + extension))
    # Simulate the saved criterion without constructing or running a network.
    criterion = v8SegmentationLoss.__new__(v8SegmentationLoss)
    criterion.bbox_loss = BboxLoss(reg_max=1)
    criterion.assigner = TaskAlignedAssigner(num_classes=1)
    checkpoint = dict(criterion=criterion)
    if unlisted:
        checkpoint["unlisted"] = UnlistedCheckpointCallable()
    torch.save(checkpoint, raw["weights"])
    request = runtime.validate_request(raw)
    needed = set(torch.serialization.get_unsafe_globals_in_checkpoint(request.weights))
    names = {"ultralytics.utils.loss.BboxLoss", "ultralytics.utils.loss.v8SegmentationLoss",
             "ultralytics.utils.tal.TaskAlignedAssigner"}
    assert names <= needed
    saved_globals = set(torch.serialization.get_safe_globals())
    original_load, load_calls, model_calls = torch.load, [], []

    def checked_load(*args, **kwargs):
        assert kwargs.get("weights_only") is True, "unrestricted fallback is forbidden"
        load_calls.append(1)
        return original_load(*args, **kwargs)

    def model_factory(weights, **kwargs):
        assert Path(weights).suffix == ".pt"
        assert Path(weights).read_bytes() == Path(raw["weights"]).read_bytes()
        model_calls.append(1)
        # Exercise the same installed restricted loading context as real YOLO.
        with _SafeLoad.loading(weights):
            loaded = torch.load(weights, map_location="cpu", weights_only=True)
        assert type(loaded["criterion"]) is v8SegmentationLoss
        assert type(loaded["criterion"].bbox_loss) is BboxLoss
        assert type(loaded["criterion"].assigner) is TaskAlignedAssigner
        return SimpleNamespace(model=type("SegmentationModel", (), {})(), task="segment", names={0: "crack"})

    monkeypatch.setattr(torch, "load", checked_load)
    monkeypatch.setattr(ultralytics, "YOLO", model_factory)
    if unlisted:
        import pickle
        with pytest.raises(pickle.UnpicklingError, match=r"Unsupported global: GLOBAL (?:builtins\.)?eval"):
            runtime.YoloAdapter(request)
    else:
        adapter = runtime.YoloAdapter(request)
        assert adapter.info["safeLoad"] == dict(weightsOnly=True,
            compatibilityPolicy="yolov8-retained-criterion/v1", compatibilityGlobals=sorted(names))
    assert len(model_calls) == len(load_calls) == 1
    # Our additions disappear on success AND refusal; existing caller entries survive.
    remaining = set(torch.serialization.get_safe_globals())
    assert not ({BboxLoss, v8SegmentationLoss, TaskAlignedAssigner} & (remaining - saved_globals))
    assert saved_globals <= remaining


def test_yolo_compatibility_does_not_allow_unreferenced_training_types(tmp_path):
    import torch
    path = tmp_path / "plain.pt"
    torch.save({"value": torch.ones(1)}, path)
    original = set(torch.serialization.get_safe_globals())
    with runtime.yolo_training_compatibility(path) as report:
        assert report["compatibilityGlobals"] == []
        assert set(torch.serialization.get_safe_globals()) == original
    assert set(torch.serialization.get_safe_globals()) == original


@pytest.mark.parametrize("extension", [".pth", ".PTH", ".PT"])
@pytest.mark.parametrize("refuse", [False, True])
def test_pth_compatibility_copy_identity_cleanup_and_original_preservation(tmp_path, extension, refuse):
    weights = tmp_path / ("original" + extension)
    original = bytes(range(256)) * 8193  # More than two streaming chunks.
    weights.write_bytes(original)
    before = weights.stat()
    copy = None
    try:
        with runtime.yolo_checkpoint_path(weights) as copy:
            assert copy != weights and copy.suffix == ".pt"
            assert copy.read_bytes() == original
            assert copy.parent.stat().st_mode & 0o077 == 0
            if refuse:
                raise runtime.Refusal("model refused")
    except runtime.Refusal:
        assert refuse
    assert copy is not None and not copy.exists() and not copy.parent.exists()
    assert weights.read_bytes() == original
    assert (weights.stat().st_ino, weights.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_pth_compatibility_size_and_change_refused(tmp_path, monkeypatch):
    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"checkpoint")
    monkeypatch.setattr(runtime, "MAX_WEIGHTS_BYTES", 1)
    with pytest.raises(runtime.Refusal, match="size limit"):
        with runtime.yolo_checkpoint_path(weights):
            pytest.fail("oversize load")
    monkeypatch.setattr(runtime, "MAX_WEIGHTS_BYTES", 100)
    monkeypatch.setattr(runtime, "sha256", lambda _: "changed")
    with pytest.raises(runtime.Refusal, match="changed during"):
        with runtime.yolo_checkpoint_path(weights):
            pytest.fail("changed load")
    assert weights.read_bytes() == b"checkpoint"


def test_pth_real_segformer_key_and_shape_refusal(tmp_path, monkeypatch):
    import torch
    import segmentation_runtime as segmentation
    path = tmp_path / "incomplete-segformer.pth"
    torch.save({"state_dict": {"segformer.stages.0.patch_embeddings.proj.weight": torch.ones(1)},
                "classes": ["crack"]}, path)
    state, metadata = segmentation.read_candidate(path)
    assert metadata["classes"] == ["crack"] and len(state) == 1
    monkeypatch.setattr(runtime, "YoloAdapter", lambda _: pytest.fail("not a YOLO checkpoint"))
    # Fail through the real shape-recovery implementation, before a network exists.
    def checked_adapter(request, candidate):
        segmentation.recover_config(*candidate)
        pytest.fail("incomplete shape admitted")
    monkeypatch.setattr(runtime, "SegformerAdapter", checked_adapter)
    report = runtime.probe_checkpoint(path)
    assert report["ok"] is False and report["supported"] is False
    assert "four contiguous" in report["reason"] and "unsupported key layout" in report["reason"]


def test_pth_recognized_yolo_routes_to_same_restricted_adapter(tmp_path, monkeypatch):
    import torch
    import segmentation_runtime as segmentation
    raw = request_at(tmp_path, count=1)
    raw["weights"] = str(tmp_path / "recognized.pth")
    Path(raw["weights"]).write_bytes(b"synthetic scanner boundary fixture")
    monkeypatch.setattr(segmentation, "read_candidate", lambda _: None)
    monkeypatch.setattr(torch.serialization, "get_unsafe_globals_in_checkpoint",
                        lambda _: ["ultralytics.nn.tasks.SegmentationModel"])
    loaded = []
    def factory(request):
        loaded.append(request.weights)
        return FakeAdapter()
    monkeypatch.setattr(runtime, "YoloAdapter", factory)
    result = runtime.run(raw)
    assert loaded == [Path(raw["weights"])]
    assert result["frames"][0]["sha256"]
    assert result["model"]["framework"] == "synthetic"  # Never call this a real model run.


def test_pth_probe_policy_identity_change_and_cli_protocol(tmp_path, monkeypatch, capsys):
    path = tmp_path / "known.pth"
    path.write_bytes(b"synthetic probe adapter fixture")
    def factory(request):
        assert request.device == "cpu" and request.weights == path
        print("incidental loader output")
        return FakeAdapter()
    monkeypatch.setattr(runtime, "load_adapter", factory)
    assert runtime.main([str(path)]) == 0
    output = capsys.readouterr()
    report = json.loads(output.out)
    assert report["probePolicy"] == "glass-safe-checkpoint-v1"
    assert report["ok"] is True and report["supported"] is True
    assert report["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["format"] == ".pth" and "incidental" in output.err
    def changed(_):
        path.write_bytes(b"changed")
        return FakeAdapter()
    monkeypatch.setattr(runtime, "load_adapter", changed)
    report = runtime.probe_checkpoint(path)
    assert report["ok"] is False and "changed during validation" in report["reason"]


def test_pth_actual_cli_refuses_unknown_and_arbitrary_pickle_without_execution(tmp_path):
    import torch
    for name, value, expected in [
        ("unknown", {"some.weight": torch.ones(1)}, "explicit architecture"),
        ("callable", {"unsafe": UnlistedCheckpointCallable()}, "Safe checkpoint load failed"),
    ]:
        path = tmp_path / (name + ".pth")
        torch.save(value, path)
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "YOLO_OFFLINE": "true",
               "YOLO_AUTOINSTALL": "false", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        result = subprocess.run([sys.executable, "-B", str(Path(runtime.__file__)), str(path)],
                                env=env, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0
        report = json.loads(result.stdout)
        assert report["ok"] is False and report["supported"] is False
        assert expected in report["reason"] and report["probePolicy"] == "glass-safe-checkpoint-v1"


def test_depth_actual_float_confidence_native_resize_units_and_disk(tmp_path):
    raw = request_at(tmp_path, count=1, kind="depth")
    adapter = FakeAdapter(task="depth")
    values = np.array([[1.125, 2.25], [3.5, 7.75]], dtype=np.float32)
    conf = np.array([[-2., 10.], [40., 100.]], dtype=np.float32)
    adapter.predict = lambda frame, image: runtime.depth_product(values, image, conf)
    result = runtime.run(raw, adapter_factory=lambda _: adapter)
    assert result["output"]["encoding"] == "32FC1"
    assert result["output"]["metric"] is False and result["output"]["units"] == "relative"
    root, row = Path(raw["outDir"]), result["frames"][0]
    expected = runtime.resize_plane(values, 7, 5)
    payload = (root / row["data"]).read_bytes()
    assert payload == expected.astype("<f4").tobytes()
    assert len(payload) == 7 * 5 * 4
    confidence = row["report"]["assets"]["raw_confidence"]
    np.testing.assert_allclose(np.fromfile(root / confidence["data"], dtype="<f4").reshape(5, 7), runtime.resize_plane(conf, 7, 5))
    assert row["report"]["confidenceEncoding"]["isProbability"] is False


@pytest.mark.parametrize("values", [np.zeros((2, 2)), np.full((2, 2), np.nan), np.full((2, 2), -1), np.ones((1, 2, 2))])
def test_invalid_depth_refused(values):
    with pytest.raises(runtime.Refusal):
        runtime.depth_product(values, Image.new("RGB", (7, 5)))


def test_depth_constant_scores_not_probabilities_and_no_fake_confidence():
    product = runtime.depth_product(np.ones((2, 2)), Image.new("RGB", (3, 4)), np.full((2, 2), 50.))
    assert product["report"]["confidenceEncoding"]["constant"] is True
    assert (product["confidence"] == 255).all()
    with pytest.raises(runtime.Refusal, match="fabricated"):
        runtime.check_kind("depth", "confidence", has_confidence=False)


def test_depth_pinned_offline_loader_once_and_bounded_windows(tmp_path, monkeypatch):
    import depth_anything_export as depth_runtime
    raw = request_at(tmp_path, adapter="depth-anything", kind="confidence")
    raw.pop("weights")
    raw.update(modelId="da3-small", imgsz=512)
    calls, loads = [], []

    class DepthModel:
        def inference(self, paths, **options):
            calls.append((paths, options))
            return SimpleNamespace(depth=np.ones((1, 2, 3), np.float32), conf=np.full((1, 2, 3), 9.), is_metric=False)

    def loader(args):
        loads.append(args)
        return DepthModel(), dict(device="cpu", checkpointSha256="a" * 64)

    monkeypatch.setattr(depth_runtime, "load_model", loader)
    result = runtime.run(raw)
    assert len(loads) == 1 and loads[0].offline is True and loads[0].model == "da3-small"
    assert loads[0].repo == depth_runtime.parser().get_default("repo")
    assert len(calls) == 2 and all(len(paths) == 1 for paths, _ in calls)
    assert all(options["process_res"] == 504 and options["process_res_method"] == "upper_bound_resize" for _, options in calls)
    assert result["model"]["windowSize"] == 1
    assert result["model"]["codeRevision"] == depth_runtime.CODE_REVISION
    assert result["model"]["checkpointSha256"] == result["model"]["weightsSha256"] == "a" * 64
    assert result["model"]["checkpointKey"] == "@".join(depth_runtime.MODELS["da3-small"])
    assert result["output"]["units"] == "empirical-rank"


def test_depth_missing_prediction_frame_refused(tmp_path, monkeypatch):
    import depth_anything_export as depth_runtime
    raw = request_at(tmp_path, adapter="depth-anything", count=1, kind="depth")
    raw.pop("weights")
    raw.update(modelId="da3-small", imgsz=512)
    model = SimpleNamespace(inference=lambda *a, **kw: SimpleNamespace(depth=np.ones((2, 2, 3)), conf=None, is_metric=False))
    monkeypatch.setattr(depth_runtime, "load_model", lambda _: (model, dict(device="cpu", checkpointSha256="a" * 64)))
    with pytest.raises(runtime.Refusal, match="frame count"):
        runtime.run(raw)


def onnx_model(path, *, task="segmentation", layout="NCHW", output_layout="NCHW", multiinput=False,
               multiple_outputs=False, fixed_batch=1, channels=3, bad_output=False):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto as T, helper, numpy_helper

    input_shape = [fixed_batch, channels, 4, 6] if layout == "NCHW" else [fixed_batch, 4, 6, channels]
    inputs = [helper.make_tensor_value_info("rgb", T.FLOAT, input_shape)]
    if multiinput:
        inputs.append(helper.make_tensor_value_info("extra", T.FLOAT, input_shape))
    nodes, initializers = [], []
    if task == "image":
        nodes.append(helper.make_node("Identity", ["rgb"], ["prediction"]))
        output_shape = input_shape
    elif task == "tensor":
        nodes.append(helper.make_node("ReduceMean", ["rgb"], ["prediction"], keepdims=0))
        output_shape = []
    else:
        planes = 2 if task == "segmentation" else 1
        output_shape = [1, planes, 2, 3] if output_layout == "NCHW" else [1, 2, 3, planes]
        values = np.full(output_shape, np.nan if bad_output else 2.125, np.float32)
        if task == "segmentation" and not bad_output:
            if output_layout == "NCHW":
                values[:, 0] = -1
            else:
                values[..., 0] = -1
        initializers.append(numpy_helper.from_array(values, name="constant"))
        nodes.append(helper.make_node("Identity", ["constant"], ["prediction"]))
    outputs = [helper.make_tensor_value_info("prediction", T.FLOAT, output_shape)]
    if multiple_outputs:
        nodes.append(helper.make_node("Identity", ["prediction"], ["other"]))
        outputs.append(helper.make_tensor_value_info("other", T.FLOAT, output_shape))
    graph = helper.make_graph(nodes, "tiny-cpu-adapter-test", inputs, outputs, initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save_model(model, path)


def onnx_request(tmp_path, *, task="segmentation", kind="labels", layout="NCHW", output_layout="NCHW", **options):
    raw = request_at(tmp_path, adapter="onnx", kind=kind)
    raw["weights"] = str(tmp_path / "tiny.onnx")
    onnx_model(raw["weights"], task=task, layout=layout, output_layout=output_layout, **options)
    raw["onnx"] = dict(task=task, layout=layout, outputLayout=output_layout, scale=1 / 255,
                       mean=[0, 0, 0], std=[1, 1, 1], inputName="rgb", outputName="prediction")
    return raw


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("output_layout", ["NCHW", "NHWC"])
def test_real_onnx_segmentation_native_and_one_session(tmp_path, monkeypatch, layout, output_layout):
    ort = pytest.importorskip("onnxruntime")
    raw = onnx_request(tmp_path, layout=layout, output_layout=output_layout)
    original, sessions = ort.InferenceSession, []

    def factory(*args, **kwargs):
        sessions.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", factory)
    result = runtime.run(raw)
    assert len(sessions) == 1 and len(result["frames"]) == 2
    assert result["model"]["device"] == "cpu"
    assert result["model"]["classes"] == ["class 0", "class 1"]
    assert result["model"]["preprocessing"]["effectiveInputShape"] == ([1, 3, 4, 6] if layout == "NCHW" else [1, 4, 6, 3])
    for row in result["frames"]:
        assert np.all(np.asarray(Image.open(Path(raw["outDir"]) / row["data"])) == 1)


@pytest.mark.parametrize("task,kind", [("depth", "depth"), ("image", "overlay"), ("tensor", "json"), ("segmentation", "json")])
def test_real_onnx_depth_image_tensor_and_json(tmp_path, task, kind):
    raw = onnx_request(tmp_path, task=task, kind=kind)
    result = runtime.run(raw)
    root, row = Path(raw["outDir"]), result["frames"][0]
    if task == "depth":
        assert (root / row["data"]).read_bytes() == np.full((5, 7), 2.125, dtype="<f4").tobytes()
    elif task == "image":
        assert np.asarray(Image.open(root / row["data"]))[0, 0].tolist() == [64, 128, 192]
    else:
        payload = json.loads((root / row["data"]).read_bytes())
        if task == "tensor":
            assert payload["tensor"]["shape"] == []
            assert payload["tensor"]["data"] == pytest.approx(128 / 255, abs=1e-6)
        else:
            assert payload["report"]["assets"]["labels"]["encoding"] == "png"


@pytest.mark.parametrize("options,match", [({"multiinput": True}, "multiinput"), ({"fixed_batch": 2}, "batch must"),
                                          ({"channels": 1}, "three RGB"), ({"bad_output": True}, "non-finite")])
def test_real_onnx_shape_and_finite_refusals(tmp_path, options, match):
    raw = onnx_request(tmp_path, **options)
    with pytest.raises(runtime.Refusal, match=match):
        runtime.run(raw)
    assert not Path(raw["outDir"]).exists()


def test_real_onnx_multiple_outputs_require_explicit_name(tmp_path):
    raw = onnx_request(tmp_path, multiple_outputs=True)
    raw["onnx"]["outputName"] = ""
    with pytest.raises(runtime.Refusal, match="multiple outputs"):
        runtime.run(raw)
    raw["onnx"]["outputName"] = "other"
    assert runtime.run(raw)["model"]["selectedOutput"]["name"] == "other"


@pytest.mark.parametrize("key,value,match", [("layout", "guess", "explicitly"), ("outputLayout", "guess", "explicitly"),
                                          ("std", [1, 0, 1], "positive"), ("mean", [1, 2], "three RGB"),
                                          ("scale", float("inf"), "finite"), ("scale", 0, "nonzero")])
def test_onnx_explicit_normalization_options(key, value, match):
    options = dict(task="image", layout="NCHW", outputLayout="NCHW")
    options[key] = value
    with pytest.raises(runtime.Refusal, match=match):
        runtime.validate_onnx_options(options)


def test_onnx_normalization_rgb_layout_and_integer_gates():
    image = Image.new("RGB", (2, 3), (255, 128, 0))
    options = runtime.validate_onnx_options(dict(task="image", layout="NHWC", outputLayout="NHWC",
                                               scale=1 / 255, mean=[1, 0, 0], std=[1, 2, 1]))
    values = runtime.normalize_onnx(image, options, 4, 5, np.float32)
    assert values.shape == (1, 5, 4, 3)
    np.testing.assert_allclose(values[0, 0, 0], [0, 128 / 510, 0])
    with pytest.raises(runtime.Refusal, match="representable integers"):
        runtime.normalize_onnx(image, options, 4, 5, np.uint8)
    options.update(scale=1, mean=[0, 0, 0], std=[1, 1, 1])
    assert runtime.normalize_onnx(image, options, 4, 5, np.uint8)[0, 0, 0].tolist() == [255, 128, 0]


def test_onnx_dynamic_dimensions_and_fixed_shape():
    assert runtime.onnx_input_shape(["N", 3, "H", None], "NCHW", 512) == ((1, 3, 512, 512), 512, 512)
    assert runtime.onnx_input_shape([1, 240, 320, 3], "NHWC", 512) == ((1, 240, 320, 3), 320, 240)
    with pytest.raises(runtime.Refusal, match="invalid dimension"):
        runtime.onnx_input_shape([1, 3, 0, 12], "NCHW", 512)


@pytest.mark.parametrize("shape,task,layout", [([2, 1, 3, 4], "depth", "NCHW"),
    ([1, 3, 4, 5], "depth", "NCHW"), ([1, 4, 5, 3], "depth", "NHWC"),
    ([1, 4, 5], "segment", "NCHW"), ([1, 4, 5, 4], "image", "NHWC"),
    ([1, 65537], "tensor", "NCHW")])
def test_declared_onnx_output_shapes_refused_before_inference(shape, task, layout):
    with pytest.raises(runtime.Refusal):
        runtime.check_onnx_output_shape(shape, task, layout)


def test_real_cli_cpu_onnx_ndjson_and_failure_protocol(tmp_path):
    raw = onnx_request(tmp_path, task="tensor", kind="json")
    path = tmp_path / "request.json"
    path.write_text(json.dumps(raw))
    command = [sys.executable, "-B", str(Path(runtime.__file__).resolve()), "--request", str(path)]
    completed = subprocess.run(command, text=True, capture_output=True, timeout=60,
                               env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"})
    assert completed.returncode == 0, completed.stderr + completed.stdout
    events = [json.loads(line) for line in completed.stdout.splitlines()]
    assert events[-1]["status"] == "complete"
    assert all("tensor" not in event and "frames" not in event for event in events)
    assert len(completed.stdout) < 4096
    raw["outDir"] += "-failure"
    raw["frames"][1]["input"] += ".missing"
    path.write_text(json.dumps(raw))
    failed = subprocess.run(command, text=True, capture_output=True, timeout=60)
    assert failed.returncode == 2
    event = json.loads(failed.stdout)
    assert event["stage"] == "error" and event["status"] == "failed"
    assert not Path(raw["outDir"]).exists()


# ----------------------------------------------------------------- RF-DETR --
def rfdetr_checkpoint(tmp_path, *, names=("bolt", "rivet"), grid=5, segment=True, model_name="RFDETRSegSmall",
                      args_names=None, name="rfdetr.pth", version="1.10.1", model_config=None):
    """A PyTorch-Lightning style rfdetr container: tensors, dicts, lists and scalars only."""
    import torch
    slots = len(names) + 1
    state = {"class_embed.weight": torch.arange(slots * 4, dtype=torch.float32).reshape(slots, 4),
             "class_embed.bias": torch.zeros(slots),
             runtime.RFDETR_POSITION_KEY: torch.arange(grid * grid + 1, dtype=torch.float32).reshape(1, -1, 1).repeat(1, 1, 2) / 7,
             "transformer.decoder.w": torch.ones(2, 3), "_kp_active_mask": torch.zeros(len(names), 0, dtype=torch.bool)}
    if segment:
        state["segmentation_head.proj.weight"] = torch.ones(1)
    blob = dict(model=state, state_dict={"model." + k: v for k, v in state.items()},
                args=dict(class_names=list(names if args_names is None else args_names), dataset_file="roboflow"),
                model_name=model_name, rfdetr_version=version, global_step=7, best_total_source="ema",
                loops=dict(fit_loop=dict(total=1)), callbacks={}, **{"pytorch-lightning_version": "2.6.6"})
    if model_config is not None:  # rfdetr >= 1.11 also saves its model_config
        blob["model_config"] = dict(model_config)
    path = tmp_path / name
    torch.save(blob, path)
    return path, state


class FakeDetections:
    def __init__(self, xyxy, confidence, class_id, mask=None):
        self.xyxy = np.asarray(xyxy, np.float32).reshape(-1, 4)
        self.confidence = np.asarray(confidence, np.float32)
        self.class_id = np.asarray(class_id, np.int64)
        self.mask = mask


def fake_rfdetr(monkeypatch, state, *, weights_bytes, segment=True, adapt=None, detections=None, keypoints=False, block=(12, 2)):
    """Install an rfdetr package double: variant lookup, from_checkpoint and predict only."""
    import importlib.metadata as metadata
    import types
    calls = []
    module = SimpleNamespace(state_dict=lambda: {k: (adapt(k, v) if adapt else v.clone()) for k, v in state.items()})

    class FakeRFDETR:
        @classmethod
        def from_checkpoint(cls, path, *, trust_checkpoint, device, **kwargs):
            assert trust_checkpoint is False and Path(path).name == "checkpoint.pth"
            assert Path(path).read_bytes() == weights_bytes and Path(path).parent.stat().st_mode & 0o077 == 0
            assert os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("TRANSFORMERS_OFFLINE") == "1"
            calls.append(dict(path=str(path), device=device, kwargs=dict(kwargs)))
            self = cls()
            self.model_config = SimpleNamespace(
                segmentation_head=segment, use_grouppose_keypoints=keypoints, num_keypoints_per_class=[],
                num_classes=int(state["class_embed.weight"].shape[0]) - 1, patch_size=block[0], num_windows=block[1],
                resolution=384, positional_encoding_size=kwargs.get("positional_encoding_size", 32), num_queries=300, num_select=300)
            self.model = SimpleNamespace(model=module, class_names=None)
            return self

        def predict(self, image, *, threshold, shape, include_source_image):
            assert include_source_image is False
            calls.append(dict(predict=shape, threshold=threshold, size=image.size))
            return detections(image, threshold)

    variants = types.ModuleType("rfdetr.variants")
    variants.__all__ = ["RFDETRSegSmall", "RFDETRSmall"]
    variants.RFDETRSegSmall = variants.RFDETRSmall = FakeRFDETR
    detr = types.ModuleType("rfdetr.detr")
    detr.RFDETR = FakeRFDETR
    package = types.ModuleType("rfdetr")
    package.variants, package.detr = variants, detr
    for name, value in (("rfdetr", package), ("rfdetr.variants", variants), ("rfdetr.detr", detr)):
        monkeypatch.setitem(sys.modules, name, value)
    original = metadata.version
    monkeypatch.setattr(metadata, "version", lambda name: "1.10.1-double" if name == "rfdetr" else original(name))
    return calls


def rfdetr_request(tmp_path, kind, **changes):
    raw = request_at(tmp_path, count=1, kind=kind, size=(6, 4))
    raw.update({"imgsz": 140, **changes})
    return raw


def test_rfdetr_auto_recognizes_container_by_its_own_keys_and_routes_once(tmp_path, monkeypatch):
    raw = request_at(tmp_path, count=1)
    raw["weights"] = str(rfdetr_checkpoint(tmp_path)[0])
    routed = []
    monkeypatch.setattr(runtime, "YoloAdapter", lambda _: pytest.fail("RF-DETR container must not reach YOLO"))

    def factory(request, container=None):
        routed.append(container)
        return FakeAdapter()
    monkeypatch.setattr(runtime, "RfdetrAdapter", factory)
    result = runtime.run(raw)
    assert result["model"]["framework"] == "synthetic" and len(routed) == 1
    blob, safe_load = routed[0]
    assert blob["model_name"] == "RFDETRSegSmall" and blob["rfdetr_version"] == "1.10.1"
    assert safe_load == dict(weightsOnly=True, compatibilityPolicy="rfdetr-lightning-container/v1", compatibilityGlobals=[])


def test_rfdetr_container_policy_adds_no_globals_and_never_guesses(tmp_path, monkeypatch):
    import torch
    loads, original = [], torch.load
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: loads.append(dict(kwargs)) or original(*args, **kwargs))
    unsafe = tmp_path / "unsafe.pth"
    torch.save(dict(model_name="RFDETRSegSmall", rfdetr_version="1.10.1", model={"w": torch.ones(1)}, unlisted=UnlistedCheckpointCallable()), unsafe)
    with pytest.raises(runtime.Refusal, match="no added globals"):
        runtime.rfdetr_container(unsafe)
    assert loads == []  # refused by the static scan; nothing was unpickled
    legacy = tmp_path / "legacy.pth"  # pre-Lightning rfdetr stored argparse namespaces; still not allowed
    torch.save(dict(model_name="RFDETRSegSmall", rfdetr_version="1.6.0", model={"w": torch.ones(1)}, args=argparse.Namespace(a=1)), legacy)
    with pytest.raises(runtime.Refusal, match="no added globals"):
        runtime.rfdetr_container(legacy)
    assert loads == []
    plain = tmp_path / "plain.pth"
    torch.save({"w": torch.ones(1)}, plain)
    assert runtime.rfdetr_container(plain) is None
    assert loads and all(call.get("weights_only") is True for call in loads)
    raw = request_at(tmp_path, count=1, adapter="rfdetr")
    raw["weights"] = str(plain)
    with pytest.raises(runtime.Refusal, match="Not an RF-DETR checkpoint"):
        runtime.run(raw)
    raw["adapter"] = "auto"
    with pytest.raises(runtime.Refusal, match="explicit architecture"):
        runtime.run(raw)
    named = tmp_path / "rf-detr-seg-2xlarge.pth"  # a filename is not an architecture
    torch.save({"w": torch.ones(1)}, named)
    raw["weights"], raw["adapter"] = str(named), "rfdetr"
    with pytest.raises(runtime.Refusal, match="Not an RF-DETR checkpoint"):
        runtime.run(raw)
    assert all(call.get("weights_only") is True for call in loads)


def test_rfdetr_probe_handoff_without_runtime_and_cli_protocol(tmp_path, monkeypatch, capsys):
    path, _ = rfdetr_checkpoint(tmp_path, names=("bolt", "rivet", "screw"))
    for name in ("rfdetr", "rfdetr.variants", "rfdetr.detr"):
        monkeypatch.setitem(sys.modules, name, None)  # import fails, as in the default interpreter
    assert runtime.main([str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False and report["supported"] is False
    assert report["framework"] == "rfdetr" and report["requiresInterpreter"] == "rfdetr"
    assert report["architecture"] == "RFDETRSegSmall" and report["version"] == "1.10.1" and report["task"] == "segment"
    assert report["classes"] == ["bolt", "rivet", "screw"] and "SPLAT_STUDIO_RFDETR_PYTHON" in report["reason"]
    assert report["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["probePolicy"] == "glass-safe-checkpoint-v1" and report["format"] == ".pth"


def test_rfdetr_adapter_double_exact_weights_resolution_and_instance_outputs(tmp_path, monkeypatch):
    path, state = rfdetr_checkpoint(tmp_path, names=("bolt", "rivet"), grid=5)

    def detections(image, threshold):
        width, height = image.size
        mask = np.zeros((3, height, width), dtype=bool)
        mask[0, :, :3] = True   # rivet 0.9 covers the left three columns
        mask[1, :, 1:5] = True  # bolt 0.6 overlaps columns 1..4
        mask[2] = True          # rfdetr's no-object slot: dropped, never painted
        return FakeDetections([[0, 0, 3, 4], [1, 0, 5, 4], [0, 0, 6, 4]], [0.9, 0.6, 0.5], [1, 0, 2], mask)
    calls = fake_rfdetr(monkeypatch, state, weights_bytes=path.read_bytes(), detections=detections)
    raw = rfdetr_request(tmp_path, "json")
    raw["weights"] = str(path)
    result = runtime.run(raw)
    model = result["model"]
    assert model["framework"] == "rfdetr" and model["task"] == "segment" and model["architecture"] == "RFDETRSegSmall"
    assert model["classes"] == ["bolt", "rivet"] and model["classNamesSource"] == "args.class_names"
    assert model["safeLoad"] == dict(weightsOnly=True, compatibilityPolicy="rfdetr-lightning-container/v1", compatibilityGlobals=[])
    assert model["weightsKey"] == "model" and model["weightsSource"] == "ema" and model["checkpointGlobalStep"] == 7
    assert model["stateDict"] == dict(strict=True, tensors=len(state), missing=[], unexpected=[], mismatched=[])
    assert model["processResolution"] == 120 and model["blockSize"] == 24 and model["checkpointPositionalGrid"] == 5
    assert model["device"] == "cpu" and model["rfdetrVersion"] == "1.10.1-double" and model["version"] == "1.10.1"
    assert model["checkpointSha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert calls[0]["device"] == "cpu" and calls[0]["kwargs"] == dict(positional_encoding_size=5)
    assert calls[1]["predict"] == (120, 120) and calls[1]["threshold"] == 0.25 and calls[1]["size"] == (6, 4)
    root, frame = Path(raw["outDir"]), result["frames"][0]
    payload = json.loads((root / frame["data"]).read_bytes())
    assert [p["name"] for p in payload["predictions"]] == ["rivet", "bolt"] and payload["predictions"][0]["maskPixels"] == 12
    assert payload["predictions"][1]["box"] == dict(x1=1, y1=0, x2=5, y2=4) and payload["classes"] == ["bolt", "rivet"]
    report = frame["report"]
    assert report["instances"] == 2 and report["selected"] == 3 and report["backgroundSlotDropped"] == 1 and report["boxesClipped"] == 0
    assert report["labelsNoPrediction"] == 255 and report["detectionsMayBeCapped"] is False and report["maxDet"] == 300
    labels = np.asarray(Image.open(root / report["assets"]["labels"]["data"]))
    assert labels.tolist()[0] == [1, 1, 1, 0, 0, 255]  # highest confidence wins overlap; 255 = no prediction
    confidence = np.asarray(Image.open(root / report["assets"]["confidence"]["data"]))
    assert confidence.tolist()[0] == [230, 230, 230, 153, 153, 0]
    for kind, expected in (("labels", labels), ("confidence", confidence)):
        again = rfdetr_request(tmp_path, kind, weights=str(path), outDir=str(tmp_path / ("prediction-" + kind)))
        row = runtime.run(again)["frames"][0]
        assert np.array_equal(np.asarray(Image.open(tmp_path / ("prediction-" + kind) / row["data"])), expected)
    assert all(call.get("device") == "cpu" for call in calls if "device" in call)


def test_rfdetr_adapter_refuses_inexact_or_incomplete_weights(tmp_path, monkeypatch):
    path, state = rfdetr_checkpoint(tmp_path)
    raw = rfdetr_request(tmp_path, "overlay", weights=str(path))
    fake_rfdetr(monkeypatch, state, weights_bytes=path.read_bytes(),
                adapt=lambda key, value: value * 2 if key == "transformer.decoder.w" else value.clone())
    with pytest.raises(runtime.Refusal, match="inexact weights"):
        runtime.run(raw)
    fake_rfdetr(monkeypatch, {k: v for k, v in state.items() if k != "transformer.decoder.w"}, weights_bytes=path.read_bytes())
    with pytest.raises(runtime.Refusal, match="strict state-dict"):
        runtime.run(raw)
    assert not Path(raw["outDir"]).exists()


def test_rfdetr_generated_class_names_detection_variant_and_gates(tmp_path, monkeypatch):
    path, state = rfdetr_checkpoint(tmp_path, names=("a", "b"), segment=False, model_name="RFDETRSmall", args_names=["only-one"])

    def detections(image, threshold):
        return FakeDetections([[-1, 0, 2, 9], [0, 0, 1, 1]], [0.7, 0.3], [0, 1])
    fake_rfdetr(monkeypatch, state, weights_bytes=path.read_bytes(), segment=False, detections=detections)
    raw = rfdetr_request(tmp_path, "json", weights=str(path))
    result = runtime.run(raw)
    model = result["model"]
    assert model["task"] == "detect" and model["classes"] == ["class 0", "class 1"] and model["classNamesSource"].startswith("generated")
    frame = result["frames"][0]
    assert frame["report"]["boxesClipped"] == 1 and "assets" not in frame["report"]
    payload = json.loads((Path(raw["outDir"]) / frame["data"]).read_bytes())
    assert payload["predictions"][0]["box"] == dict(x1=0, y1=0, x2=2, y2=4) and "maskPixels" not in payload["predictions"][0]
    for kind in ("labels", "confidence"):
        with pytest.raises(runtime.Refusal, match="unsupported for task"):
            runtime.run(rfdetr_request(tmp_path, kind, weights=str(path), outDir=str(tmp_path / ("prediction-" + kind))))
    fake_rfdetr(monkeypatch, state, weights_bytes=path.read_bytes(), segment=False, keypoints=True, detections=detections)
    with pytest.raises(runtime.Refusal, match="keypoint"):
        runtime.run(rfdetr_request(tmp_path, "overlay", weights=str(path), outDir=str(tmp_path / "prediction-kp")))
    unknown, _ = rfdetr_checkpoint(tmp_path, model_name="RFDETRFromTheFuture", name="unknown-variant.pth")
    with pytest.raises(runtime.Refusal, match="Unknown RF-DETR variant"):
        runtime.run(rfdetr_request(tmp_path, "overlay", weights=str(unknown), outDir=str(tmp_path / "prediction-unknown")))
    fake_rfdetr(monkeypatch, state, weights_bytes=path.read_bytes(), segment=False, detections=detections)
    with pytest.raises(runtime.Refusal, match="multiple of 24"):
        runtime.run(rfdetr_request(tmp_path, "overlay", weights=str(path), imgsz=64, outDir=str(tmp_path / "prediction-small")))
    for name in ("prediction-labels", "prediction-confidence", "prediction-kp", "prediction-unknown", "prediction-small"):
        assert not (tmp_path / name).exists()


def test_rfdetr_arrays_require_native_masks_and_valid_scores():
    det = FakeDetections([[0, 0, 1, 1]], [0.5], [0], None)
    with pytest.raises(runtime.Refusal, match="without masks"):
        runtime.rfdetr_arrays(det, "segment", 4, 3, ["a"], 0.25)
    det.mask = np.zeros((1, 2, 2), dtype=bool)
    with pytest.raises(runtime.Refusal, match="native HxW"):
        runtime.rfdetr_arrays(det, "segment", 4, 3, ["a"], 0.25)
    det.mask = np.zeros((1, 3, 4), dtype=bool)
    det.confidence = np.array([0.1], np.float32)
    with pytest.raises(runtime.Refusal, match="confidence values"):
        runtime.rfdetr_arrays(det, "segment", 4, 3, ["a"], 0.25)
    det.confidence, det.class_id = np.array([0.5], np.float32), np.array([7])
    with pytest.raises(runtime.Refusal, match="class indices"):
        runtime.rfdetr_arrays(det, "segment", 4, 3, ["a"], 0.25)
    empty = FakeDetections(np.zeros((0, 4)), [], [], np.zeros((0, 3, 4), dtype=bool))
    data, report = runtime.rfdetr_arrays(empty, "segment", 4, 3, ["a"], 0.25)
    assert report["instances"] == 0 and data["masks"].shape == (0, 3, 4)
    labels, confidence, _ = runtime.yolo_segmentation(data, 4, 3, ["a"])
    assert labels.min() == 255 and confidence.max() == 0


def test_rfdetr_line_parses_release_versions():
    assert runtime.rfdetr_line("1.11.2") == (1, 11) and runtime.rfdetr_line("1.10.1-double") == (1, 10)
    assert runtime.rfdetr_line("2.0") == (2, 0) and runtime.rfdetr_line("x1.2") is None and runtime.rfdetr_line(None) is None
    assert runtime.rfdetr_checkpoint_resolution(dict(model_config=dict(resolution=432))) == 432
    for blob in ({}, dict(model_config=None), dict(model_config=dict(resolution="432")), dict(model_config=dict(resolution=0))):
        assert runtime.rfdetr_checkpoint_resolution(blob) is None


def test_rfdetr_uses_checkpoint_training_resolution_over_imgsz(tmp_path, monkeypatch):
    path, state = rfdetr_checkpoint(tmp_path, names=("rust",), grid=5, model_name="RFDETRSegSmall",
                                    version="1.10.1", model_config=dict(resolution=96, model_name="RFDETRSegSmall"))
    calls = fake_rfdetr(monkeypatch, state, weights_bytes=path.read_bytes(),
                        detections=lambda image, threshold: FakeDetections([], [], [], np.zeros((0, image.size[1], image.size[0]), bool)))
    raw = rfdetr_request(tmp_path, "json", weights=str(path), imgsz=512)
    model = runtime.run(raw)["model"]
    assert model["processResolution"] == 96 and model["checkpointResolution"] == 96 and model["requestedImgsz"] == 512
    assert model["resolutionSource"] == "checkpoint model_config.resolution"
    assert calls[1]["predict"] == (96, 96)
    card = runtime.probe_checkpoint(path)
    assert card["ok"] is True and card["imgsz"] == 96 and card["processResolution"] == 96
    bad, bad_state = rfdetr_checkpoint(tmp_path, names=("rust",), name="odd.pth", model_config=dict(resolution=100))
    fake_rfdetr(monkeypatch, bad_state, weights_bytes=bad.read_bytes(), detections=lambda image, threshold: None)
    with pytest.raises(runtime.Refusal, match="not a multiple of 24"):
        runtime.run(rfdetr_request(tmp_path, "json", weights=str(bad), outDir=str(tmp_path / "odd-out")))


def test_rfdetr_without_recorded_resolution_keeps_imgsz(tmp_path, monkeypatch):
    path, state = rfdetr_checkpoint(tmp_path, grid=5)
    fake_rfdetr(monkeypatch, state, weights_bytes=path.read_bytes(),
                detections=lambda image, threshold: FakeDetections([], [], [], np.zeros((0, image.size[1], image.size[0]), bool)))
    model = runtime.run(rfdetr_request(tmp_path, "json", weights=str(path), imgsz=512))["model"]
    assert model["processResolution"] == 504 and model["checkpointResolution"] is None
    assert model["resolutionSource"].startswith("request imgsz")


def test_rfdetr_refuses_checkpoint_newer_than_the_interpreter(tmp_path, monkeypatch):
    path, state = rfdetr_checkpoint(tmp_path, version="1.11.2", model_config=dict(resolution=96))
    calls = fake_rfdetr(monkeypatch, state, weights_bytes=path.read_bytes(), detections=lambda image, threshold: None)
    with pytest.raises(runtime.Refusal, match=r"rfdetr 1\.11 interpreter \(~/\.venvs/rfdetr-1\.11, SPLAT_STUDIO_RFDETR_PYTHON_1_11\)"):
        runtime.run(rfdetr_request(tmp_path, "json", weights=str(path)))
    assert calls == []  # refused before rfdetr built anything
    older, older_state = rfdetr_checkpoint(tmp_path, version="1.9.0", name="older.pth")
    fake_rfdetr(monkeypatch, older_state, weights_bytes=older.read_bytes(),
                detections=lambda image, threshold: FakeDetections([], [], [], np.zeros((0, image.size[1], image.size[0]), bool)))
    assert runtime.run(rfdetr_request(tmp_path, "json", weights=str(older), outDir=str(tmp_path / "older-out")))["model"]["version"] == "1.9.0"
