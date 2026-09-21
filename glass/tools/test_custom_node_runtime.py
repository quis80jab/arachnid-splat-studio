"""Custom-node runtime tests with a synthetic user script. CPU-only; no network.

PYTHONDONTWRITEBYTECODE=1 ~/.venvs/crackseg/bin/python -B -m pytest \
    -q -p no:cacheprovider tools/test_custom_node_runtime.py
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import textwrap

sys.dont_write_bytecode = True

import numpy as np
from PIL import Image
import pytest

import custom_node_runtime as runtime

INVERT = textwrap.dedent('''
    import numpy as np
    def load(weights_path, options):
        return {"weights": weights_path, "options": dict(options)}
    def infer(model, image_rgb):
        kind = model["options"]["output"]
        h, w = image_rgb.shape[:2]
        if kind == "overlay":
            return {"image": 255 - image_rgb}
        if kind == "labels":
            labels = (image_rgb[..., 0] > 127).astype(np.uint8)
            return {"labels": labels, "confidence": np.full((h, w), 0.5)}
        if kind == "confidence":
            return {"confidence": image_rgb[..., 1] / 255.0}
        if kind == "depth":
            return {"depth": np.linspace(1, 2, h * w, dtype=np.float32).reshape(h, w)}
        return {"json": {"mean": float(image_rgb.mean()), "shape": list(image_rgb.shape)}}
''')


def request_at(tmp_path, *, script=INVERT, kind="overlay", count=2, classes=("dark", "bright"), size=(7, 5), custom=None):
    frames = []
    for i in range(count):
        path = tmp_path / f"source-{i}.png"
        Image.new("RGB", size, (64 + i, 128, 192)).save(path)
        frames.append(dict(key=f"{i:06}", input=str(path)))
    adapter = tmp_path / "adapter.py"
    adapter.write_text(script)
    return dict(adapter="custom", modelId="custom:invert", script=str(adapter), output=kind, imgsz=64, confidence=0.25,
                device="cpu", frames=frames, outDir=str(tmp_path / "prediction"),
                custom=dict(name="Invert", classes=list(classes), options={"gain": 1}, **(custom or {})))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def no_guards(_sandbox):
    return dict(memoryLimitMb=None, fileLimitMb=None, networkGuard=False, offlineEnv=False, note="disabled in tests")


def test_overlay_batch_is_native_size_hashed_and_script_is_the_checkpoint(tmp_path):
    raw = request_at(tmp_path)
    events = []
    result = runtime.run(raw, emit=lambda stage, **f: events.append(stage), guards=no_guards)
    root = Path(raw["outDir"])
    assert events[-1] == "complete" and events[0] == "validate"
    assert result["schema"] == "arachnid.model-node/v1"
    assert result["model"]["framework"] == "custom-adapter" and result["model"]["label"] == "custom adapter · user code"
    assert result["model"]["modelId"] == "custom:invert" and result["model"]["task"] == "image"
    assert result["model"]["checkpointSha256"] == sha(raw["script"]) == result["model"]["provenance"]["script"]["sha256"]
    assert result["model"]["userWeightsSha256"] is None
    assert result["output"] == dict(kind="overlay", encoding="png", units="rgb", metric=False)
    assert json.loads((root / "result.json").read_bytes()) == result
    assert len(result["frames"]) == 2
    for i, row in enumerate(result["frames"]):
        data = np.asarray(Image.open(root / row["data"]).convert("RGB"))
        assert data.shape == (5, 7, 3) and tuple(data[0, 0]) == (255 - 64 - i, 127, 63)
        assert row["sha256"] == sha(root / row["data"]) and row["report"]["sourceSha256"] == sha(raw["frames"][i]["input"])
        assert Image.open(root / row["preview"]).size == (7, 5)


@pytest.mark.parametrize("kind,expected", [
    ("labels", dict(kind="labels", encoding="png", units="class-index", metric=False)),
    ("confidence", dict(kind="confidence", encoding="png", units="probability", metric=False, scale=1 / 255, invalid=0)),
    ("json", dict(kind="json", encoding="json", units="unitless", metric=False)),
])
def test_other_output_kinds_follow_the_result_contract(tmp_path, kind, expected):
    raw = request_at(tmp_path, kind=kind, count=1)
    result = runtime.run(raw, guards=no_guards)
    root = Path(raw["outDir"])
    assert result["output"] == expected
    row = result["frames"][0]
    if kind == "json":
        payload = json.loads((root / row["data"]).read_bytes())
        assert payload["prediction"]["shape"] == [5, 7, 3] and payload["classes"] == ["dark", "bright"]
    else:
        image = Image.open(root / row["data"])
        assert image.mode == "L" and image.size == (7, 5)
        if kind == "labels":
            assert set(np.asarray(image).flatten().tolist()) <= {0, 1}
        else:
            assert int(np.asarray(image)[0, 0]) == 128


def test_depth_output_is_native_float32_and_resized(tmp_path):
    script = INVERT.replace('np.linspace(1, 2, h * w, dtype=np.float32).reshape(h, w)', 'np.linspace(1, 2, 12, dtype=np.float32).reshape(3, 4)')
    raw = request_at(tmp_path, kind="depth", count=1, script=script)
    result = runtime.run(raw, guards=no_guards)
    root = Path(raw["outDir"])
    assert result["output"]["encoding"] == "32FC1" and result["output"]["units"] == "relative" and result["output"]["metric"] is False
    row = result["frames"][0]
    depth = np.fromfile(root / row["data"], dtype="<f4")
    assert depth.shape == (35,) and (depth > 0).all()
    assert row["report"]["assets"]["depth"]["shape"] == [5, 7]


@pytest.mark.parametrize("script,reason", [
    ("def load(w, o):\n    return 1\n", "callable infer"),
    ("import nothing_here\n", "failed to import"),
    ("def load(w, o):\n    raise RuntimeError('boom')\ndef infer(m, i):\n    return {}\n", "load\\(\\) failed"),
    ("def load(w, o):\n    return 1\ndef infer(m, i):\n    return {'labels': i[..., 0]}\n", "needs an 'image'"),
    ("def load(w, o):\n    return 1\ndef infer(m, i):\n    return 5\n", "must return a dict"),
])
def test_user_script_failures_refuse_and_publish_nothing(tmp_path, script, reason):
    raw = request_at(tmp_path, script=script, count=1)
    with pytest.raises(runtime.Refusal, match=reason):
        runtime.run(raw, guards=no_guards)
    assert not Path(raw["outDir"]).exists()
    assert not [p for p in tmp_path.iterdir() if ".part-" in p.name]


def test_labels_out_of_range_and_bad_confidence_refuse(tmp_path):
    bad_labels = "import numpy as np\ndef load(w, o):\n    return 1\ndef infer(m, i):\n    return {'labels': np.full(i.shape[:2], 7)}\n"
    with pytest.raises(runtime.Refusal, match="class indices"):
        runtime.run(request_at(tmp_path, script=bad_labels, kind="labels", count=1), guards=no_guards)
    bad_conf = "import numpy as np\ndef load(w, o):\n    return 1\ndef infer(m, i):\n    return {'confidence': np.full(i.shape[:2], 2.0)}\n"
    other = tmp_path / "b"
    other.mkdir()
    with pytest.raises(runtime.Refusal, match="0..1"):
        runtime.run(request_at(other, script=bad_conf, kind="confidence", count=1), guards=no_guards)


def test_request_validation_happens_before_the_script_loads(tmp_path):
    loaded = []

    def load(*args):
        loaded.append(args)
        raise AssertionError("must not load")

    for mutate, reason in (
        (lambda r: r.update(adapter="auto"), "adapter must be 'custom'"),
        (lambda r: r.update(modelId="local/weights.pt"), "custom:<slug>"),
        (lambda r: r.update(script=str(tmp_path / "missing.py")), "script is not an existing file"),
        (lambda r: r["custom"].update(classes=[]), "at least one class"),
        (lambda r: r.update(frames=[]), "frames must contain"),
    ):
        raw = request_at(tmp_path, kind="labels", count=1)
        mutate(raw)
        with pytest.raises(runtime.Refusal, match=reason):
            runtime.run(raw, load=load, guards=no_guards)
    assert loaded == []


def test_weights_file_hash_is_reported_separately_from_the_script(tmp_path):
    weights = tmp_path / "model.bin"
    weights.write_bytes(b"synthetic weights")
    raw = request_at(tmp_path, count=1)
    raw["weights"] = str(weights)
    result = runtime.run(raw, guards=no_guards)
    assert result["model"]["userWeightsSha256"] == sha(weights)
    assert result["model"]["checkpointSha256"] == sha(raw["script"]) != sha(weights)
    assert result["model"]["provenance"]["weights"]["sha256"] == sha(weights)


def test_network_guard_blocks_sockets_inside_the_script(tmp_path):
    script = "import socket\ndef load(w, o):\n    socket.create_connection(('127.0.0.1', 9))\n    return 1\ndef infer(m, i):\n    return {'image': i}\n"
    raw = request_at(tmp_path, script=script, count=1)
    with pytest.raises(runtime.Refusal, match="network access is disabled"):
        runtime.run(raw)


def test_cli_emits_ndjson_and_never_prints_predictions(tmp_path):
    raw = request_at(tmp_path, count=1)
    raw["custom"]["sandbox"] = dict(memoryMb=2048, fileMb=64)
    request = tmp_path / "request.json"
    request.write_text(json.dumps(raw))
    completed = subprocess.run([sys.executable, "-B", str(Path(runtime.__file__)), "--request", str(request)],
                               capture_output=True, text=True, timeout=120, cwd=str(tmp_path))
    assert completed.returncode == 0, completed.stderr[-2000:]
    events = [json.loads(line) for line in completed.stdout.splitlines()]
    assert [e["stage"] for e in events] == ["validate", "model", "inference", "progress", "complete"]
    assert events[1]["script"] == "adapter.py"
    assert "prediction" not in completed.stdout and (Path(raw["outDir"]) / "result.json").exists()
    model = json.loads((Path(raw["outDir"]) / "result.json").read_bytes())["model"]
    assert model["guards"]["networkGuard"] is True and model["guards"]["note"].startswith("best-effort")


def test_cli_failure_exits_2_with_an_error_event(tmp_path):
    raw = request_at(tmp_path, script="def load(w, o):\n    import sys\n    sys.exit(3)\ndef infer(m, i):\n    return {}\n", count=1)
    request = tmp_path / "request.json"
    request.write_text(json.dumps(raw))
    completed = subprocess.run([sys.executable, "-B", str(Path(runtime.__file__)), "--request", str(request)],
                               capture_output=True, text=True, timeout=120, cwd=str(tmp_path))
    assert completed.returncode == 2
    last = json.loads(completed.stdout.splitlines()[-1])
    assert last["stage"] == "error" and last["status"] == "failed"
    assert not Path(raw["outDir"]).exists()
