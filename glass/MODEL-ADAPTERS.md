# Batch model adapters

```sh
~/.venvs/crackseg/bin/python -B tools/model_node_runtime.py --request /absolute/request.json
# Use ~/.venvs/depth-anything/bin/python for adapter=depth-anything.
# RF-DETR checkpoints run in the interpreter of their own rfdetr line (rfdetr-interpreters.mjs):
#   rfdetr_version 1.10.x and older -> ~/.venvs/rfdetr/bin/python      (SPLAT_STUDIO_RFDETR_PYTHON)
#   rfdetr_version 1.11.x           -> ~/.venvs/rfdetr-1.11/bin/python (SPLAT_STUDIO_RFDETR_PYTHON_1_11)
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

Optional `"tiling": {"grid": [cols, rows], "overlap": 0.2, "merge": "stitch", "nmsIou": 0.5,
"perClassConf": {"screws": 0.2}}` runs each frame as overlapping tiles (see *Tiled inference*).
`null`, absent or a 1×1 grid is the untiled behaviour, unchanged.

`adapter`: `auto`, `depth-anything`, `onnx`, `rfdetr`. `device`: `auto`, `cpu`, `mps`,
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
| `auto` / `rfdetr`: RF-DETR segmentation variant | `overlay`, `labels`, `confidence`, `json` | `overlay` |
| `auto` / `rfdetr`: RF-DETR detection variant | `overlay`, `json` | `overlay` |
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

### RF-DETR training checkpoints

Request `adapter:"rfdetr"` (or `auto`) with a `.pth`/`.pt` written by the
`rfdetr` package's PyTorch-Lightning training stack (rfdetr >= 1.7). The Node
service runs these in a dedicated interpreter, chosen when the node adapter is
`rfdetr` or when the registry probe of the selected weights reported
`framework:"rfdetr"`. Which interpreter follows the checkpoint's recorded
`rfdetr_version` (see *One interpreter per rfdetr line* below); 1.10.x checkpoints
keep `SPLAT_STUDIO_RFDETR_PYTHON`, default `~/.venvs/rfdetr/bin/python`.
The verified `crackseg` interpreter is not modified (its `pip freeze` digest and
site-packages mtime were rechecked after this work).

Recognition uses the checkpoint's own keys, never the filename: a top-level
mapping with string `rfdetr_version` and `model_name`. `auto` reaches this check
only after the SegFormer and static Ultralytics checks decline. Anything else
keeps the existing "explicit architecture adapter" refusal, and `adapter:"rfdetr"`
on a non-container refuses with "Not an RF-DETR checkpoint".

Loading policy (`model.safeLoad`, policy `rfdetr-lightning-container/v1`):
`torch.serialization.get_unsafe_globals_in_checkpoint` must report **nothing**.
Supported containers hold tensors, dicts, lists and scalars only (the local
example, including its Lightning `loops`/`callbacks` dicts and dict `args`,
needs no globals). No class is ever added to the allow-list, so
`compatibilityGlobals` is always `[]`; a container that references any global,
including the legacy `argparse.Namespace` args of pre-Lightning rfdetr files, is
refused by the static scan before anything is unpickled. `weights_only=True`
stays enabled everywhere. rfdetr's own loader is then handed a byte-identical
private copy named `checkpoint.pth` (so its download/MD5 registry lookups stay
inert) with `trust_checkpoint=False`; because the bytes were already verified to
need no globals, its strict first attempt succeeds and its scoped-namespace retry
and trusted-pickle fallback are never reached.

Construction is rfdetr's own: `RFDETR.from_checkpoint` resolves the variant class
from `model_name` (which must be exported by `rfdetr.variants`; plus-only
detection XLarge/2XLarge classes need `rfdetr_plus` and refuse with rfdetr's
message), infers the class count from the `class_embed` head and keypoint schema
from `_kp_active_mask`, and builds the network with the variant's configuration.
The adapter additionally passes `positional_encoding_size` taken from the
checkpoint's own backbone position-embedding tensor when it is a square grid, so
the trained grid is loaded as-is instead of being resampled to the variant
default. The network weights are then compared tensor-by-tensor with the
checkpoint's `model` mapping (EMA weights when `best_total_source` is `ema`;
`state_dict` with the `model.` prefix stripped is the fallback): every key must
be present on both sides and every tensor must be exactly equal, otherwise the
load is refused as inexact. `model.stateDict`, `weightsKey`, `weightsSource`,
`checkpointGlobalStep`, `lightningVersion`, `version` (checkpoint) and
`rfdetrVersion` (installed) are reported. Class names come from
`args.class_names` when their count matches the head, else `class 0..N-1`
(`classNamesSource` says which). Keypoint variants are refused.

Task is `segment` when the variant has a segmentation head, else `detect`.
`imgsz` rounds down to a multiple of `patch_size * num_windows` (24 for the
segmentation variants; 512 becomes 504) and must stay >= 96; the checkpoint's
`nativeResolution` and the effective `processResolution` are both reported, and
results depend on that choice. Inference is rfdetr's `predict` (RGB, bilinear
resize without antialias, ImageNet normalization, masks and boxes mapped back to
native size by rfdetr). rfdetr keeps detections with score **>** confidence
among its top `num_select` (query, class) pairs, so one query may yield several
class instances and `detectionsMayBeCapped` is true at `num_select`. Rows whose
class index is rfdetr's no-object slot are dropped and counted
(`backgroundSlotDropped`); boxes are clipped to the image and counted
(`boxesClipped`). Segmentation rasters reuse the YOLO instance conventions:
highest confidence wins overlap, ties keep first, label 255 means no prediction,
confidence is the instance score (`round(score*255)`, at least 1 when accepted).
JSON carries `predictions` (name, class, confidence, native `box`, `maskPixels`)
and, for segmentation, references the merged labels/confidence PNG sidecars in
`report.assets`; per-instance masks are not stored. Detection variants draw
boxes with the Pillow bundled font and never produce rasters. `device:auto`
selects MPS when available, else CPU; `cpu` and `mps` are supported.

The probe is honest about interpreters. Under the default interpreter (no
`rfdetr` package) `probe_checkpoint` returns a structured handoff:
`ok:false, supported:false, framework:"rfdetr", requiresInterpreter:"rfdetr"`,
with architecture, version, task (by the presence of `segmentation_head.*`
tensors) and classes read from the container. `segmentation-models.mjs` then
re-probes with the RF-DETR interpreter (or reports its absence). RF-DETR models
are never `selectable` in the YOLO/SegFormer segmentation picker; their card says
to use a model node, and the external app's registry cache receives
`supported:false` while the Glass-only cache keeps the capability, as for
SegFormer.

#### One interpreter per rfdetr line; the checkpoint's own resolution

An RF-DETR checkpoint records the rfdetr release that wrote it (`rfdetr_version`).
Each minor line runs in its own isolated environment so a checkpoint is decoded by
the release that trained it, and the 1.10 environments the fastener 2XL checkpoint
was verified with are never upgraded in place. `rfdetr-interpreters.mjs` maps the
version the registry probe read from the checkpoint (`probe.version`):

| Checkpoint `rfdetr_version` | Mac interpreter | scanstation2 venv |
| --- | --- | --- |
| 1.10.x, older, or unknown | `SPLAT_STUDIO_RFDETR_PYTHON` or `~/.venvs/rfdetr/bin/python` | `Q:\lfs-ref\nn\venv` |
| 1.11.x | `SPLAT_STUDIO_RFDETR_PYTHON_1_11` or `~/.venvs/rfdetr-1.11/bin/python` | `Q:\lfs-ref\nn\venv-rfdetr-1.11` |
| any newer line `X.Y` | `SPLAT_STUDIO_RFDETR_PYTHON_X_Y` or `~/.venvs/rfdetr-X.Y/bin/python` | `Q:\lfs-ref\nn\venv-rfdetr-X.Y` |

The same choice is used by the registry re-probe (`segmentation-models.mjs`), local
model-node runs (`model-node-service.mjs`) and Run on max (`model-node-remote.mjs`,
which writes the chosen venv into `run.cmd`, refuses with
`setup-venv-rfdetr-X.Y.cmd` when the host lacks it, and records `provenance.venv`).
A missing interpreter is an explicit error naming its path and env variable; there
is no fallback to another line. The runtime also refuses a checkpoint whose line is
newer than the installed rfdetr (a 1.11 checkpoint never silently runs on 1.10);
an older checkpoint in a newer interpreter is allowed (rfdetr loads its own older
files). In practice rfdetr 1.10.1 *does* build the 1.11.2 rust checkpoint with
exact tensors, but at the wrong default input size, which is why the line and the
resolution are both pinned.

rfdetr >= 1.11 also saves `model_config`, including the square training
`resolution`. When present, the adapter runs at exactly that size
(`processResolution`, `checkpointResolution`, `resolutionSource:"checkpoint
model_config.resolution"`, `requestedImgsz` for the ignored node value) and the
probe card reports it as `imgsz`, so the picker shows e.g. "432px input". It must be
a multiple of `patch_size * num_windows`. Checkpoints without it (1.10.x such as
the fastener 2XL) keep the node's imgsz rounded down to the block size, unchanged.

`~/.venvs/rfdetr-1.11` (uv CPython 3.12.13): `rfdetr 1.11.2`, `torch 2.13.0`,
`torchvision 0.28.0`, `transformers 5.18.0`, `supervision 0.30.7`, `numpy 2.5.3`,
`pillow 12.3.0` (+ `onnxruntime`, used by the web-build export work). scanstation2
`Q:\lfs-ref\nn\venv-rfdetr-1.11` is created by
`tools/scanstation2/setup-venv-rfdetr-1.11.cmd` (CPython 3.12.10 user install,
`torch 2.11.0+cu128` / `torchvision 0.26.0+cu128` as in `venv`, `rfdetr 1.11.2`,
`transformers 5.17.0`, rosbags, mcap; pip cache and TEMP under `Q:\lfs-ref\nn\`).

Verified 2026-10-06 with `RF-DETR-Mixed-7K-October5-Rust.pth` (SHA-256
`2196966772f6bd527d1358f541a9b9636e7621d11d74adf66909363d7ac66927`, rfdetr 1.11.2,
`RFDETRSegMedium`, EMA, 573 tensors exact, class `rust`, training resolution 432)
on a private server (port 8907, scratch model root): the upload probe ran in rfdetr
1.11.2 and reported `imgsz:432`. On a 6 s clip of DJI_0016 (rusted bridge girder,
ingested video, 1280x720, 10 fps), confidence 0.25, json output:

| Run | Mac (MPS) | RTX 2080 (CUDA, venv-rfdetr-1.11) |
| --- | --- | --- |
| frame 0, whole | 7 rust, max 0.891 | 8 rust, max 0.731 (same 7 boxes within ~2 px + one 0.342) |
| frame 0, 3x3 tiles | 19, max 0.978 | 19, max 0.979 |
| 30 frames, whole | 510 (17.0/frame) | 536 (17.9/frame); remote running 32 s |
| 30 frames, 3x3 tiles | 798 (26.6/frame) | 776 (25.9/frame); remote running 43 s |

The two sides decode the same JPEG frames with different decoders (ffmpeg vs PIL;
source PNG hashes differ) and run MPS vs CUDA, so scores differ slightly; detections
agree. These are timing/consistency evidence only, not accuracy.

Installed in `~/.venvs/rfdetr` (uv CPython 3.12.13, the same build as
`crackseg`): `rfdetr 1.10.1`, `torch 2.13.0`, `torchvision 0.28.0`,
`transformers 5.17.0`, `supervision 0.30.4`, `numpy 2.5.3`, `pillow 12.3.0`,
`scipy 1.18.1`; plus `ultralytics 8.4.135`, `onnx 1.22.0`, `onnxruntime 1.30.0`
and `pytest 9.1.1` so the complete runtime suite runs there too. No `rfdetr_plus`.

Verified on 2026-09-21 with `/Users/ben/Downloads/checkpoint_best_total.pth`
(SHA-256 `aa50f5de397f3b08d082a8e94de55fa6a42433f74d24adcbf7df72f271e64c00`,
rfdetr 1.10.1, `RFDETRSeg2XLarge`, Lightning 2.6.6, global step 33600, EMA
`model` weights, 601 tensors all exactly equal after loading, trained positional
grid 106 vs variant default 64, classes `bolt`, `rivet`, `screw` from
`args.class_names`): the crackseg probe returns the handoff card and the rfdetr
probe returns `ok:true, supported:true, task:"segment"`. Two real 1280x720 RGB
frames from `labeler-pwa/images` (rig-orin-01 captures) at imgsz 768,
confidence 0.25: `json` output on `auto` -> MPS completed in 6.91 s including
model load (1 and 3 instances; labels/confidence sidecars written); `overlay`
output on CPU completed in 16.43 s. Those numbers are timing evidence only;
nothing here evaluates the model's accuracy, and the user's checkpoint classes
are known solely because the checkpoint says so. The registry route was also
exercised end to end on a private Studio server (port 8799, scratch model roots,
never the live 8798 instance): `POST /api/segmentation/models/upload` answered
201 in 9.1 s with `framework:"rfdetr", supported:true, task:"segment",
selectable:false`, `POST /api/segmentation/models/probe` re-validated it, and
the Glass probe cache recorded the capability while the external registry copy
was marked unsupported for the legacy app.

Automated tests use synthetic containers and an rfdetr package double (variant
lookup, `from_checkpoint`, `predict`); no real weights are loaded in the suite.
They cover auto recognition by container keys, the no-globals policy (unlisted
callable and namespace args refused before unpickling; filename ignored), the
handoff card and CLI protocol, exact-weight verification (inexact and missing
tensors refused), imgsz rounding, background-slot dropping, box clipping,
highest-confidence-wins rasters, JSON/labels/confidence artifacts, detection
variants, and keypoint/unknown-variant refusals. Not verified: real RF-DETR
detection or keypoint checkpoints, plus-only variants, CUDA, and the service's
MCAP weave with an RF-DETR node (the Node service tests use the fixture runtime;
interpreter selection for `rfdetr` is unit-tested).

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
Validation on 2026-09-21 after the RF-DETR adapter: **108 passed** with the
crackseg interpreter and **108 passed** with the rfdetr interpreter (same file).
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

## Tiled inference

`tools/nn_tiling.py` (pure numpy) + `tiled_predict` in the runtime. Small defects that
vanish when a large frame is downscaled to the model input are found at tile scale.

- **Placement** is the web shim's `tileRects()` (`web/sw/model-runs.js`) exactly — tile size
  `W / (cols − (cols−1)·overlap)`, origin `round(col·tw·(1−overlap))`, extent
  `min(W, round(x+tw)) − x` (Math.round semantics) — so the Mac backend, the RTX 2080 and the
  browser runners cut identical tiles. `grid` 1–16 per axis, `overlap` in [0, 0.5); absent
  fields take the shim's defaults (overlap 0, merge nms, nmsIou 0.5).
- **Instances** (YOLO detect/segment, RF-DETR detect/segment): tiles are batched (4 per
  forward pass) at `imgsz`, boxes/masks/polygons are shifted to frame pixels, per-class gates
  (`perClassConf`, else `confidence`) applied, then merged:
  `nms` — class-aware box NMS, IoU > nmsIou, highest score first (browser parity);
  `concat` — keep every tile detection;
  `stitch` — drop a detection cut by an internal seam when a neighbouring tile saw it whole,
  reassemble objects larger than the overlap across seams (both partials cut by the same seam
  and agreeing inside the shared strip), union remaining duplicates (mask IoU, or
  intersection-over-smaller for seam-cut ones). `mean`/`max` fall back to `nms`.
- **Semantic** (SegFormer, ONNX segmentation): per-tile softmax at tile pixel size, then
  `stitch` (feathered linear ramp across each overlap, no hard seams), `mean` or `max`;
  argmax and the (per-class) confidence mask as untiled. `nms`/`concat` fall back to `stitch`.
- Refused for classification, pose and depth.
- Output is the same prediction JSON / rasters / preview in full-frame coordinates; each frame
  report carries `tiling` (tiles, tile size, overlap pixels, effective merge, raw instances,
  seam-cut drops, merged-away count), and `model.tiling` records the request.
- RF-DETR Seg 2XL trains at 768: the NN node switches its input size to 768 for RF-DETR
  checkpoints (512 → 504 loses detections).

Tests: `tools/test_nn_tiling.py` (shim placement, coverage, coordinate mapping, seam
straddling / inside-overlap / multi-seam objects, NMS vs stitch vs concat, mask IoU,
rasters, semantic stitch/mean/max, runtime end to end with fake adapters).
