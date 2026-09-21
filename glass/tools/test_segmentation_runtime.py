"""Run with the crackseg interpreter; no model downloads or external app edits.

Real-checkpoint tests use SEGFORMER_TEST_WEIGHTS or Ben's supplied checkpoint.
If unavailable, only those tests skip; tiny postprocessing/protocol tests run.
"""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import numpy as np
from PIL import Image
import pytest
import torch

import segmentation_runtime as runtime


@pytest.fixture(scope="module")
def real_state():
    weights = Path(os.environ.get("SEGFORMER_TEST_WEIGHTS", "/Users/ben/Downloads/segformer_best_weights.pt"))
    if not weights.is_file():
        pytest.skip(f"Real checkpoint unavailable: {weights}")
    return torch.load(weights, map_location="cpu", weights_only=True)


def test_real_shape_recovery(real_state):
    config, info = runtime.recover_config(real_state)
    assert len(real_state) == 380
    assert config["hidden_sizes"] == [64, 128, 320, 512]
    assert config["depths"] == [3, 4, 6, 3]
    assert config["sr_ratios"] == [8, 4, 2, 1]
    assert config["decoder_hidden_size"] == 768
    assert config["num_labels"] == 3
    assert info["classes"] == ["class 0", "class 1", "class 2"]
    assert info["backgroundClass"] is None
    assert info["classNamesSource"] == "indices-only"
    assert "MiT-b2" in info["architecture"]
    assert any("not identifiable" in s for s in info["assumptions"])


def test_real_strict_load_and_forward_without_pretrained(real_state, monkeypatch):
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    def no_download(*args, **kwargs):
        pytest.fail("Must never request pretrained model/config weights")

    monkeypatch.setattr(SegformerConfig, "from_pretrained", no_download)
    monkeypatch.setattr(SegformerForSemanticSegmentation, "from_pretrained", no_download)
    model, info = runtime.load_segformer(real_state, {}, smoke_size=64)
    assert not model.training
    assert info["strictLoad"] is True
    assert info["smokeTest"] == dict(ok=True, device="cpu", inputShape=[1, 3, 64, 64],
                                     logitsShape=[1, 3, 16, 16], finite=True)
    assert torch.equal(model.decode_head.classifier.weight, real_state["decode_head.classifier.weight"])


@pytest.mark.parametrize("mutation,reason", [
    ("missing", "schema mismatch"), ("extra", "schema mismatch"),
    ("shape", "shape/layout mismatch"), ("nan", "Non-finite checkpoint"),
    ("complex", "dtype"),
])
def test_real_strict_refusal(real_state, mutation, reason):
    state = dict(real_state)
    key = "segformer.stages.0.blocks.0.attention.q_proj.weight"
    if mutation == "missing":
        del state[key]
    elif mutation == "extra":
        state["unexpected.weight"] = torch.zeros(1)
    elif mutation == "shape":
        state[key] = torch.zeros(63, 64)
    elif mutation == "complex":
        state[key] = state[key].to(torch.complex64)
    else:
        state[key] = state[key].clone()
        state[key][0, 0] = float("nan")
    with pytest.raises(runtime.RuntimeRefusal, match=reason):
        runtime.load_segformer(state, {}, smoke_size=32)


def test_refuses_unknown_shapes_and_discontinuous_blocks(real_state):
    state = dict(real_state)
    state["segformer.stages.0.blocks.9.layernorm_before.weight"] = torch.zeros(64)
    with pytest.raises(runtime.RuntimeRefusal, match="non-contiguous"):
        runtime.recover_config(state)
    state = dict(real_state)
    state["decode_head.linear_projections.0.proj.weight"] = torch.zeros(767, 64)
    with pytest.raises(runtime.RuntimeRefusal, match="projection 0"):
        runtime.recover_config(state)
    state = {k.replace("segformer.stages", "segformer.encoder"): v for k, v in real_state.items()}
    with pytest.raises(runtime.RuntimeRefusal, match="unsupported key layout"):
        runtime.recover_config(state)


def test_metadata_names_are_only_used_when_complete_and_consistent(real_state):
    config, info = runtime.recover_config(real_state, {"id2label": {"2": "c", "0": "a", "1": "b"}})
    assert info["classes"] == ["a", "b", "c"]
    assert info["classNamesSource"] == "checkpoint.id2label"
    assert info["backgroundClass"] is None
    with pytest.raises(runtime.RuntimeRefusal, match="every class"):
        runtime.recover_config(real_state, {"id2label": {0: "a"}})
    with pytest.raises(runtime.RuntimeRefusal, match="config.num_attention_heads"):
        runtime.recover_config(real_state, {"config": {"num_attention_heads": [2, 2, 5, 8]}})
    with pytest.raises(runtime.RuntimeRefusal, match="preprocessing metadata"):
        runtime.recover_config(real_state, {"config": {"image_mean": [0, 0, 0]}})


def test_smoke_failure_cannot_report_supported(real_state, monkeypatch, tmp_path):
    from transformers import SegformerForSemanticSegmentation

    weights = tmp_path / "candidate.pt"
    monkeypatch.setattr(runtime, "read_candidate", lambda _: (real_state, {}))
    monkeypatch.setattr(SegformerForSemanticSegmentation, "forward", lambda *a, **k: SimpleNamespace(logits=torch.full((1, 3, 128, 128), float("nan"))))
    card = runtime.probe(weights)
    assert card["ok"] is False and card["supported"] is False
    assert card["framework"] == "transformers"
    assert "Non-finite logits" in card["reason"]


def test_tiny_softmax_threshold_keeps_all_labels_and_counts_class_zero():
    probabilities = torch.tensor([[[[0.8, 0.1, 0.2, 0.34]],
                                   [[0.1, 0.8, 0.2, 0.33]],
                                   [[0.1, 0.1, 0.6, 0.33]]]])
    mask, labels, stats = runtime.postprocess_logits(probabilities.log(), 4, 1, 0.5, ["class 0", "class 1", "class 2"])
    np.testing.assert_array_equal(labels, [[0, 1, 2, 0]])
    np.testing.assert_array_equal(mask, [[204, 204, 153, 0]])
    assert mask.dtype == np.uint8 and labels.dtype == np.uint8
    assert stats["pixelFraction"] == 0.75
    assert [s["pixels"] for s in stats["byClass"].values()] == [1, 1, 1]
    assert stats["byClass"]["0"]["predictedPixels"] == 2
    assert stats["byClass"]["0"]["fraction"] == 0.25
    assert "instances" not in stats


def test_native_dimensions_interpolate_logits_before_softmax():
    logits = torch.tensor([[[[9.0, 0.0], [0.0, 2.0]], [[0.0, 8.0], [0.0, 0.0]], [[0.0, 0.0], [7.0, 0.0]]]])
    expected = torch.nn.functional.interpolate(logits, size=(7, 11), mode="bilinear", align_corners=False).softmax(1)
    mask, labels, stats = runtime.postprocess_logits(logits, 11, 7, 0.25, ["0", "1", "2"])
    np.testing.assert_array_equal(labels, expected.argmax(1)[0].numpy())
    np.testing.assert_array_equal(mask, (expected.max(1).values[0] * 255).round().numpy().astype(np.uint8))
    assert labels.shape == mask.shape == (7, 11)
    assert stats["pixelFraction"] == 1
    assert sum(v["pixels"] for v in stats["byClass"].values()) == 77


def test_threshold_inclusive_and_ties_keep_lowest_index():
    logits = torch.zeros(1, 2, 1, 2)
    mask, labels, stats = runtime.postprocess_logits(logits, 2, 1, 0.5, ["0", "1"])
    assert mask.tolist() == [[128, 128]]
    assert labels.tolist() == [[0, 0]]
    mask, labels, stats = runtime.postprocess_logits(logits, 2, 1, 0.51, ["0", "1"])
    assert not mask.any() and not labels.any()
    assert stats["byClass"]["0"]["predictedPixels"] == 2


@pytest.mark.parametrize("logits", [torch.zeros(3, 2, 2), torch.zeros(2, 3, 2, 2),
                                   torch.zeros(1, 2, 2, 2), torch.full((1, 3, 2, 2), float("nan")),
                                   torch.full((1, 3, 2, 2), float("inf"))])
def test_invalid_logits_refused(logits):
    with pytest.raises(runtime.RuntimeRefusal):
        runtime.postprocess_logits(logits, 4, 3, 0.25, ["0", "1", "2"])


def test_spatial_smoke_dimension_mismatch_refused():
    with pytest.raises(runtime.RuntimeRefusal, match="spatial dimensions"):
        runtime.validate_logits(torch.zeros(1, 3, 16, 15), 3, (16, 16))


def test_overlay_colors_all_confident_classes_and_leaves_rejected_pixels():
    image = Image.new("RGB", (4, 1), (100, 100, 100))
    labels = np.array([[0, 1, 2, 0]], dtype=np.uint8)
    mask = np.array([[255, 255, 255, 0]], dtype=np.uint8)
    overlay = np.asarray(runtime.semantic_overlay(image, labels, mask, 3))
    assert len({tuple(p) for p in overlay[0, :3]}) == 3
    assert all(not np.array_equal(pixel, [100, 100, 100]) for pixel in overlay[0, :3])
    np.testing.assert_array_equal(overlay[0, 3], [100, 100, 100])


@pytest.mark.parametrize("conf,imgsz", [(float("nan"), 512), (float("inf"), 512),
                                      (-0.1, 512), (1.1, 512), (0.25, 0), (0.25, 16), (0.25, 2049)])
def test_invalid_options_refused(conf, imgsz):
    with pytest.raises(runtime.RuntimeRefusal):
        runtime.validate_options(conf, imgsz)


def test_safe_load_and_wrapper_detection(tmp_path, monkeypatch):
    weights = tmp_path / "tiny.pt"
    torch.save({"state_dict": {"segformer.invalid": torch.zeros(1)}, "num_classes": 3}, weights)
    original = torch.load
    calls = []

    def checked(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "load", checked)
    state, meta = runtime.read_candidate(weights)
    assert meta == {"num_classes": 3} and "segformer.invalid" in state
    assert calls == [{"map_location": "cpu", "weights_only": True}]
    card = runtime.probe(weights)
    assert card["framework"] == "transformers" and card["supported"] is False


def test_unrecognized_unsafe_pickle_not_retried_unrestricted(tmp_path, monkeypatch):
    weights = tmp_path / "unsafe.pt"
    torch.save(Path("unknown-model-object"), weights)
    monkeypatch.setattr(runtime, "import_app_tool", lambda _: pytest.fail("Unsafe unknown pickle must not be delegated"))
    card = runtime.probe(weights)
    assert card["ok"] is False and "Safe checkpoint load failed" in card["reason"]


def test_legacy_probe_delegation_and_positional_json_protocol(tmp_path, monkeypatch, capsys):
    weights = tmp_path / "legacy.pt"
    torch.save({"other.weight": torch.zeros(1)}, weights)
    calls = []

    def legacy_probe(path):
        calls.append(path)
        print("legacy library diagnostic")
        return dict(ok=True, supported=True, framework="ultralytics", task="segment", classes=["known"], imgsz=640)

    monkeypatch.setattr(runtime, "import_app_tool", lambda name: SimpleNamespace(probe=legacy_probe))
    assert runtime.main([str(weights)]) == 0
    captured = capsys.readouterr()
    assert len(captured.out.strip().splitlines()) == 1
    report = json.loads(captured.out)
    assert report["supported"] and report["runtimeVersion"] == "segformer-v1"
    assert report["framework"] == "ultralytics"
    assert "diagnostic" in captured.err
    assert calls == [str(weights)]


def test_inference_refusal_json_and_exit_code(tmp_path, capsys):
    assert runtime.main(["infer", "--weights", str(tmp_path / "absent.pt"), "--image", str(tmp_path / "no.png"), "--out", str(tmp_path / "out"), "--conf", "nan"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False and "finite" in report["reason"]
    assert not (tmp_path / "out").exists()


def test_hf_preprocessing_defaults_are_explicit_and_correct():
    from transformers import SegformerImageProcessor

    image = Image.new("RGB", (13, 7), (255, 0, 0))
    pixels = SegformerImageProcessor(size={"height": 32, "width": 32}, do_convert_rgb=True, do_reduce_labels=False)(images=image, return_tensors="pt")["pixel_values"]
    assert pixels.shape == (1, 3, 32, 32)
    torch.testing.assert_close(pixels[0, :, 10, 10], torch.tensor([(1 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225]))
    assert runtime.preprocessing_card(32)["source"] == "inferred-HF-defaults-not-training-metadata"


class FakeBoxes:
    def __init__(self, scores, classes):
        self.conf = torch.tensor(scores)
        self.cls = torch.tensor(classes)

    def __len__(self):
        return len(self.conf)


@pytest.mark.parametrize("empty", [False, True])
def test_yolo_reuses_real_accumulator_and_resolves_overlaps(monkeypatch, empty):
    import ultralytics

    result = SimpleNamespace(masks=None if empty else SimpleNamespace(data=torch.tensor([[[1, 1, 0]], [[0, 1, 0]]])),
                             boxes=FakeBoxes([], []) if empty else FakeBoxes([0.8, 0.9], [0, 1]))
    model = SimpleNamespace(task="segment", names={0: "known a", 1: "known b"}, model=SimpleNamespace(),
                            predict=lambda **kwargs: [result], predictor=SimpleNamespace(args=SimpleNamespace(imgsz=640)))
    monkeypatch.setattr(ultralytics, "YOLO", lambda _: model)
    mask, labels, info = runtime.infer_yolo("existing.pt", Image.new("RGB", (3, 1)), 0.25, None, "cpu")
    assert info["adapter"] == "existing-app-segment_run.accumulate"
    assert labels.tolist() == ([[255, 255, 255]] if empty else [[0, 1, 255]])
    assert info["instances"] == (0 if empty else 2)
    assert info["pixelFraction"] == (0 if empty else 2 / 3)
    assert mask[0, 2] == 0
    if not empty:
        assert info["byClass"]["0"]["pixels"] == 1
        assert info["byClass"]["1"]["pixels"] == 1
