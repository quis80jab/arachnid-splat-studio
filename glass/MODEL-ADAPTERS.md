# Batch model adapters

```sh
~/.venvs/crackseg/bin/python -B tools/model_node_runtime.py --request /absolute/request.json
# Use ~/.venvs/depth-anything/bin/python for adapter=depth-anything.
```

The Node service in `model-node-service.mjs` calls this runtime after decoding
the selected image topic. Existing model loaders are reused; this document
describes the runtime boundary and the artifacts it returns to the service.

## Request and completion protocol

The shared request is unchanged:

```json
{
  "adapter": "auto",
  "modelId": "registry-model-id",
  "weights": "/absolute/model.pt",
  "output": "overlay",
  "imgsz": 512,
  "confidence": 0.25,
  "device": "auto",
  "frames": [{"key": "000001", "input": "/absolute/frame.png"}],
  "outDir": "/absolute/prediction"
}
```

`adapter`: `auto`, `depth-anything`, `onnx`. `device`: `auto`, `cpu`, `mps`,
`cuda`, or a CUDA index where supported. The Node service chooses Python.
`frames` order and keys are preserved exactly. Every frame is required.
`outDir` may be absent or an **existing empty directory**. Nonempty destinations,
symlink destinations, colliding keys, and input overwrites are refused.

Stdout contains one JSON event per line: `stage` is `validate`, `model`,
`inference`, `progress`, `complete`, or `error`. Progress includes `completed`,
`total`, and the current `key` where applicable. Model/library logging goes to
stderr. Exit 0 means complete; exit 2 means refused/failed; interrupt exits 130.
No tensors or per-frame predictions are printed to stdout.

Files are written and reopened in a private sibling staging directory.
`result.json` is written **last**, then the directory is atomically installed.
A late failure removes staging and leaves an existing empty destination empty.
An externally killed process may leave a `.part-*` directory; it has no published
completion marker. A nonempty destination from another run is never replaced.

```json
{
  "schema": "arachnid.model-node/v1",
  "model": {
    "modelId": "registry-model-id",
    "framework": "transformers",
    "task": "segment",
    "architecture": "SegformerForSemanticSegmentation / MiT-b2",
    "classes": ["class 0", "class 1", "class 2"],
    "device": "cpu",
    "checkpointKey": "sha256:<64-hex-checkpoint-digest>",
    "checkpointSha256": "<64-hex-checkpoint-digest>",
    "weightsSha256": "<same-64-hex-checkpoint-digest>",
    "batchSize": 1,
    "assumptions": []
  },
  "output": {"kind": "overlay", "encoding": "png", "units": "rgb", "metric": false},
  "frames": [{
    "key": "000001", "width": 1920, "height": 1080,
    "data": "000001.png", "preview": "000001-preview.png",
    "sha256": "<64-hex-data-digest>",
    "report": {"sourceSha256": "<64-hex-source-digest>", "previewSha256": "<64-hex-preview-digest>"}
  }]
}
```

All artifact paths are relative to `outDir`. `sha256` hashes the **data file**;
`report.sourceSha256` hashes the input image. `classes` is always an array; depth,
generic images and tensors use `[]`. Model task names are `segment`, `detect`,
`classify`, `pose`, `depth`, `image`, `tensor`.

| Output kind | Encoding | Units | Representation |
| --- | --- | --- | --- |
| `overlay` | `png` | `rgb` (depth: `relative`) | Native RGB image/overlay or depth false color |
| `labels` | `png` | `class-index` | Native uint8 class IDs |
| `confidence` | `png` | `probability` (DA3: `empirical-rank`) | Native uint8 scores; divide by 255; zero is unaccepted/invalid |
| `depth` | `32FC1` | `relative` | Exactly width × height × 4 bytes; float32 little-endian row-major H×W |
| `json` | `json` | `unitless` (depth: `relative`) | A bounded per-frame JSON object |

`metric` is always false. JSON segmentation references labels/confidence PNG
sidecars in `report.assets`; YOLO JSON retains actual instance/class/keypoint
results; depth JSON references native float arrays; generic tensor JSON contains
`tensor: {shape, dtype, data}`. Tensor previews explicitly show source RGB because
the tensor has no configured spatial meaning. Preview and data are always distinct
paths. All image/depth artifacts retain encoded source dimensions, without EXIF
rotation. Model-specific resizes are reported.

## Adapter and output map

| Adapter / task | Supported outputs | Default UI choice |
| --- | --- | --- |
| `auto`: recognized SegFormer | `overlay`, `labels`, `confidence`, `json` | `overlay` |
| `auto`: YOLO segmentation | `overlay`, `labels`, `confidence`, `json` | `overlay` |
| `auto`: YOLO detection/classification/pose | `overlay`, `json` | `overlay` |
| `depth-anything`: `da3-small` | `depth`, `overlay`, `json`, `confidence` when returned | `depth` |
| `onnx`: `segmentation` | `overlay`, `labels`, `confidence`, `json` | `overlay` |
| `onnx`: `depth` | `depth`, `overlay`, `json` | `depth` |
| `onnx`: `image` | `overlay`, `json` | `overlay` |
| `onnx`: `tensor` | `json` | `json` |

There is one model/session load per request, followed by sequential single-frame
inference. No capture or registry probing reloads a model per frame.

### SegFormer and YOLO

SegFormer calls `segmentation_runtime.read_candidate`, `load_segformer`, its
installed `SegformerImageProcessor` configuration, `validate_logits`,
`postprocess_logits`, and semantic overlay helpers. Strict checkpoint shape
loading and the existing MiT/preprocessing assumptions remain intact. A 32px
loader smoke pass bounds initial validation. Native logits are resized before
softmax and argmax. Thresholds mask confidence/overlay, never erase semantic
labels; class 0 is not presumed background.

YOLO is selected by a static supported Ultralytics checkpoint class, then loaded
once by installed Ultralytics with safe loading and offline mode. Supported
classes are `DetectionModel`, `SegmentationModel`, `ClassificationModel`,
`PoseModel`. Missing modules do not trigger installation. Unknown `.pt`/`.pth`,
arbitrary state dictionaries, TorchScript, and unsupported architectures require
an explicit adapter; no architecture is guessed from a filename.

Some trained YOLOv8 checkpoints retain their training criterion. Installed
Ultralytics 8.4.135's restricted registry omits three types found in the local
CrackSeg checkpoint: `ultralytics.utils.loss.v8SegmentationLoss`,
`ultralytics.utils.loss.BboxLoss`, and `ultralytics.utils.tal.TaskAlignedAssigner`.
The adapter adds only these exact installed classes, only when referenced, using
a scoped `torch.serialization.safe_globals` context around its single model
load. `weights_only=True` remains enabled; there is no unrestricted retry or
checkpoint-driven class import. Other unlisted types still refuse. The additions
are removed after loading or failure and recorded in `model.safeLoad` with policy
`yolov8-retained-criterion/v1`. The saved checkpoint is not modified.

YOLO native masks require `retina_masks=True`. Highest confidence wins instance
overlap; ties keep the first instance; label 255 means no prediction. Confidence
is the instance score, not semantic softmax. Accepted zero-score instances at
threshold 0 receive code 1 so code 0 stays reserved. Empty detections are valid;
detections with missing segmentation masks are refused. Detection/classification/
pose never produce segmentation rasters. Pose JSON keeps keypoint scores; its
preview shows points >=0.5 without assuming a skeleton. Classification retains
all class scores in JSON; the detection threshold does not filter class scores.
Pillow previews use its bundled font and do not download fonts.

### Pinned Depth Anything 3

Request `adapter:"depth-anything"`, `modelId:"da3-small"`, **omit `weights`**, and
use the depth-anything interpreter. The runtime imports
`tools/depth_anything_export.py` and calls its `load_model` with the existing
`--repo` default (`DEPTH_ANYTHING_REPO` or `~/dev/depth-anything-3`), pinned model
and revision, `offline=True`, and two threads. No new checkpoints are downloaded.

`imgsz:512` becomes `processResolution:504`, by rounding down to a multiple of 14;
the resulting resolution must be 140..1008. Window size is **one**. Mixed native
dimensions therefore do not trigger the official processor's batch center crop.
Frames have independent relative scales. The runtime reuses mask-aware native
resize and preview logic, requires finite predictions and >=50% positive depth,
and keeps invalid/nonpositive depths as zero. It applies no confidence filtering.

`model.checkpointKey` is `<pinned-hub-repository>@<pinned-model-revision>`.
`model.checkpointSha256` and `model.weightsSha256` are the actual cached
safetensors digest from the official loader. Code/model revisions, selected
profile, effective process resolution, and runtime details are included on model.

Every depth output variant retains native float depth under `report.assets.depth`.
Actual raw confidence, when present, is native float32LE at
`report.assets.raw_confidence`; `report.assets.confidence` is its empirical-rank
PNG. Negative or >1 model confidence scores are preserved. Rank previews do not
claim calibrated probability. Depth primary data are linked to the same verified
float bytes, without PNG quantization. Confidence-only requests fail if the model
does not return confidence. `preview` remains depth false color, explicitly
described in the confidence result report.

### Generic ONNX

Use `adapter:"onnx"` with `.onnx` weights (`auto` also recognizes the suffix).
The task and two layouts must be supplied explicitly. Suggested UI defaults:

```json
{
  "onnx": {
    "task": "segmentation",
    "layout": "NCHW",
    "outputLayout": "NCHW",
    "scale": 0.00392156862745,
    "mean": [0, 0, 0], "std": [1, 1, 1],
    "inputName": "", "outputName": ""
  }
}
```

Normalization is **(RGB × scale − mean) / std**. Resize stretches RGB bilinearly
to the fixed graph input H/W; dynamic H/W uses `imgsz`. Input must be rank 4,
batch 1, three channels in configured `layout`. Float32/16/64 and uint8/int8
inputs are supported; integer inputs require normalization that produces exact,
representable integers (commonly scale=1, mean=0, std=1). Silent truncation and
overflow are refused.

There must be exactly one non-initializer input. Multiinput graphs and overridable
initializer inputs require a separate adapter with compatible per-input values;
v1 never guesses auxiliary feeds. `inputName` may be empty for the sole input.
`outputName` may be empty only for a single output. Only the selected output is
evaluated. Unrecognized ONNX option keys are refused instead of ignored.

Output profiles are explicit:

- `segmentation`: rank-4 floating logits, batch 1, 1..256 channels. Multiple
  channels use softmax; one channel uses sigmoid with class 0/1. Integer label
  maps and probability-specific decoding need another adapter.
- `depth`: H×W, 1×H×W, or rank-4 batch-1/channel-1 in configured output layout.
  Positive relative depth is assumed and reported; there is no inferred metric
  or inverse-depth calibration and no fabricated confidence.
- `image`: rank-4 batch-1, one or three channels, uint8 or float in [0,1]. The
  decoded RGB image is resized to native dimensions. Other image scales require
  an explicit decoding adapter.
- `tensor`: finite numeric scalar/tensor, rank <=8, JSON only. Data are retained
  in the artifact, never printed; no classification or segmentation is inferred.

`device:auto` selects CPU. `device:cpu` is supported. CUDA requires an installed
CUDA provider and successful initialization; providers are reported. `mps` is
refused clearly by ONNX Runtime. ONNX does not use the PyTorch MPS backend.

Installed for this implementation in `~/.venvs/crackseg`: `onnxruntime 1.30.0`
and test model authoring dependency `onnx 1.22.0`.

## Validation caps and test evidence

- 1..4096 frames; safe ASCII keys (1..80 chars), no case-insensitive collisions.
- `imgsz` integer 32..2048; confidence finite in [0,1].
- Each image <=128 MiB encoded, <=16,777,216 pixels, <=16,384 per axis; batch
  <=4 billion native pixels. Weights <=4 GiB. Animated/multipage images refuse.
- Tensor/native-logit cap: 33,554,432 elements. Generic JSON tensor cap: 65,536
  elements. JSON request, per-frame artifact and completion manifest <=8 MiB each.
- YOLO `max_det` is min(300, tensor cap/native pixels), reported per frame,
  including whether detections may have been capped.
- These validation limits do not sandbox arbitrary ONNX graphs or preempt their
  internal allocations. Process timeout/memory/cancellation belongs to the service.

Tests use synthetic logits/tensors and small CPU ONNX graphs only. SegFormer and
DA3 loader reuse are tested with synthetic model doubles; no user weights or
captures are inferred in the automated suite. The parent owns the full service
and MCAP smoke flow.
Validation on 2026-09-10: **86 passed in 3.18s** with the crackseg interpreter,
including scoped training-type compatibility, refusal of an unlisted callable,
and an assertion that every tested load retains `weights_only=True`.
The CLI also imports and displays its usage in the depth-anything interpreter.

Separate real compatibility smoke: the existing frame/weights from failed job
`030ac23a-1ac4-45f7-a7d9-3f5f6efcb660` were rerun through the CLI on CPU (the
original request file remains unchanged). It completed in 1.52288 seconds with
`CrackSeg-YoloV8n-best.pt`, SHA-256
`cce8b30758621622a03119677709d172f2ec1a2f0452279bda37732fcffb00af`, using
Ultralytics 8.4.135 and PyTorch 2.13.0. The native 256x192 labels PNG contains only
255 because there were zero detections at confidence 0.25. Source, weights, data,
and preview hashes were independently rechecked. Direct runtime proof is at
`workspace/model-node-runs/030ac23a-1ac4-45f7-a7d9-3f5f6efcb660/prediction/result.json`;
the service job's previously failed status was not rewritten.

The subsequent service retry `73e41e6d-0f02-4bca-a6a4-940f144865db` reached
`Verified`. The complete parent smoke also passed: SegFormer 64 frames, CrackSeg
YOLO 1 frame, DA3 1 frame, and woven MCAP verification of 197 messages with all
131 untouched original payloads/clocks and all model outputs/clocks preserved.
This was confirmed from
`workspace/model-node-smoke/2026-09-11T03-11-45-213Z/verification.json`.
Final focused compatibility rerun: **4 passed, 82 deselected in 1.33s**. The
complete runtime suite remains **86 tests passed**; the focused rerun is a subset.

```sh
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  ~/.venvs/crackseg/bin/python -B -m pytest -q -p no:cacheprovider \
  tools/test_model_node_runtime.py
```
