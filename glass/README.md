# ARACHNID Studio — professional workspace

Run `npm install` once, then `npm start` from this directory and open **http://127.0.0.1:8798/**.
Opening `index.html` from Finder redirects to that local service. The service
listens only on loopback. This is the separate UI study; the parked Electron
project is unchanged.

**View splats** on a recording node opens its verified results. Under
**LichtFeld · This Mac**, choose a recorded camera and **Render in Studio** for
an actual native Mac render, or **Open native viewer** to orbit the same splat.
This is local rendering; training still uses the configured CUDA worker.
See [local LichtFeld integration](LOCAL-LICHTFELD.md).

## Workspaces and windows

**File** provides New, Open / recent, Save, Save as, Share workspace, and Import
shared workspace. Cmd/Ctrl+N, O, S and Shift+S are supported. Named workspace
files live in `workspace/workspaces/`; source recordings and model weights stay
in their existing registries. Saves include recording/topic nodes, model
settings and connections, WEAVE selection/routing, node positions, notes,
playhead, markers, map mode, canvas zoom and pane preferences. A recoverable
browser draft records unsaved changes. Opening a workspace never starts compute.
Conflicting saves from another window are refused; use Save as or reopen.

**Window** offers Editing, Review and Compact presets, individual pane
visibility, maximize/restore and Reset layout. Drag dividers to resize Sources,
the review dock, and PRE/POST/map widths. Arrow keys resize focused dividers;
double-click resets them. Escape restores a maximized pane. These are docked
panes in the current window, not detached native OS windows.

**Window → Text & readability** changes interface text (12–18 px) and file
browser text (12–20 px) independently. Comfortable/Compact spacing and full
filename wrapping are adjustable. Changes apply immediately and persist in
this browser across workspaces; they are personal settings, not part of a shared
workspace recipe. Reset text settings restores 13 px interface / 14 px filenames.
Source cards show file type, full name, origin and size with stronger contrast;
long names wrap by default and their full text is also available on hover.
Keyboard resizing and text sliders preserve the frame in view; Cmd/Ctrl+S also
works while a divider is focused. See [readability verification](READABILITY.md).

**Share workspace** downloads an `.arachnid-workspace.json` recipe. The receiver
imports it through File and explicitly relinks local recordings and selects
model weights. The recipe includes media filenames, processing settings, notes
and markers; it excludes registry paths, signed URLs, environment credentials
and trusted completed-run IDs. Media, weights and outputs are not bundled;
this is file-based sharing, not simultaneous cloud editing.

Non-visual pose, calibration and metadata topics start folded into **Data
feeds**. Expand the group, then a topic's disclosure arrow for schema/count
information, or **Inspect at playhead** for decoded content. Folding only changes
the view; it does not remove topics from the recording or WEAVE.

The previous shell is retained in `workspace/backups/pro-workspace-20260911/`.
See [implementation and verification](WORKSPACE-OVERHAUL.md) and the
[on-device research](research/ON-DEVICE-2026-09-11.md).

Local compatibility experiments are now recorded in
[CUDA-to-Metal results](research/CUDA-EXPERIMENTS-2026-09-11.md): CuMetal and
CUDApple pass selected GPU kernel probes; CUDAM remains blocked as a translator.
The scripts and patches are isolated under `research/experiments/` and are not
production inference or training backends.

## Review layout

- Flow workspace: import a recording → connected topic nodes → **Weave MCAP collector**.
- Click a topic to review it. Topic edges converge into the collector;
  Configure collector selects channels and adds other recordings or videos.
- Playback sits between the workspace and the bottom dock. Scrub, play, step,
  or leave named markers. Markers persist locally per recording and topic.
- Bottom dock: **PRE / POST / synchronized 2D–3D pose map**. Drag its top
  handle to resize; expand the map to the workspace and return with Flow.
- PRE is decoded from the actual indexed recording. POST appears only for a
  completed result matching its source frame, model and confidence. **Run frame**
  performs real Ultralytics or SegFormer inference on the displayed color image.
- IBM Plex Mono, a neutral dark editing surface, docked panes, movable nodes and smooth edge routing.

## Direct recording imports

**Sources → Drive** browses the local Google Drive Desktop mount, configured by
`SPLAT_STUDIO_GDRIVE_ROOT`. Studio verifies that it can open and read the folder;
folder existence alone does not count as a connection. If macOS denies access,
the source panel offers Retry connection, Open Google Drive, Open Drive folder,
and Folder access settings. It never changes permissions automatically. See
[Drive access diagnosis and verification](DRIVE-ACCESS.md).

A new workspace starts empty. Startup restores the last explicitly saved
workspace or offers an unsaved draft. Cached recordings remain in Sources; no
default MCAP is automatically selected. Click a source, use its **＋**, or drop one or several
files into Flow. Each import immediately creates its own recording node, then
exposes its indexed topics. Importing another recording retains the existing
nodes and collector selections. Import progress and errors live on the node;
failed imports have a Retry action.

Select any topic to decode its frame or inspect its message metadata in PRE.
The **Recording in view** selector switches between imported recordings. Each
recording retains its review clock while its topics share the same playhead.
Identically named topics from different recordings keep separate identities.
Reconstruction and COLMAP recovery are explicit actions on the recording node;
importing does not open their dialogs or start compute jobs.

S3 rosbag recordings also open as topic nodes, using bounded index reads and
lazy chunk decoding. Image pixels preserve their recorded row stride and
endianness. Unsupported ROS schemas show metadata rather than fabricated
frames; the bag adapter does not claim a georeferenced pose track. Bag-to-MCAP
weaving still requires conversion. File → New clears the current graph and review after resolving unsaved changes;
it does not delete recordings, favorites, folders, or saved workspace files.

Verified 2026-09-09: 202 Node tests pass. Browser checks used both real iPad
tank MCAPs (64 and 256 frames) together: 12 topic nodes remained present, no
dialog opened, and switching back restored 03:18.136. The cached July 15 Orin
rosbag exposed 100 topics / 17,888 messages; color (1,112 frames, 1280×720)
and depth (1,109 frames, 848×480) both decoded and retained the same scrub time.
Its 3.98 GB file needed 999,886 index bytes, then individual chunks for review.

## Real recording

One available real input is the cached **Orin** recording `orin-2026-06-13T00-24-52Z`:

`/Users/ben/Library/Application Support/arachnid-splat-studio-app/samples/inputs/scan.mcap`

391,218,705 bytes; 335 indexed chunks. Recorder metadata identifies
`orin_recorder/2.0.0+mcap`, host `dog-station`, site `drone-orin-01`.
It contains D455 RGB/depth and camera information, ARKit pose, thermal, relay
metadata and an empty declared IMU channel. Reads use HTTP byte ranges and
decompress chunks as needed. `flight.mcap` is an older assembled fixture;
neither file is loaded automatically.

The S3 presign broker is live in the current check: it reports 8 sites and the
`ipad-pro-m4` site lists 52 captures. Large S3 imports use a separate
long-lived download deadline instead of the short listing timeout, and the UI
labels them as active downloads.
Local MCAP, video and SRT imports are stored under `workspace/inputs/`.

## COLMAP recovery → collector

The native ARKit poses have zero translation throughout and changing
orientation. Their original local view remains available in the recording.
The color feed has a recovery branch: color → COLMAP →
`/arachnid/pose_refined` → Weave. No original pose channel is overwritten.

`recover-pose.mjs` decodes sampled color frames, keeps exact capture clocks,
uses recorded intrinsics when applicable, and runs actual COLMAP 4.1.1 CPU
feature extraction, sequential matching and low-parallax mapping. It reuses
the initialization settings from `slam_aerial.sh` and the production binary
pose reader. Jobs use two threads and run in separate output directories.

Publication requires ≥90% registration, ≥8 registered frames, ≤1.5 px mean
reprojection error and ≥30 sparse points. Failed jobs do not become collector
inputs. These are reconstruction checks, not a proof of metric accuracy.

Verified real run, 2026-09-07:

- 32 / 32 sampled frames registered.
- Mean reprojection error **0.521114 px**, 15,785 sparse points.
- Recovered MCAP: 32 poses, 13,655 bytes, indexed and reopened successfully.
- `scale_source: none`; the map explicitly uses **model units**. Neither
  metric scale nor a GPS origin is invented. Pure rotation, inadequate
  overlap or poor texture can still prevent usable reconstruction.
- Saved under `workspace/recovery/8cf6785b-8ea9-4b4d-9d8b-830fe6e8e377/`.
  Includes extracted images, sparse model, per-stage logs, frame associations,
  gate, result and recovered MCAP. Stored recovery remains available in Sources
  and the reconstruction inspector; it is not automatically added on import.

## Weaving real feeds

Recording mode copies selected schema/channel definitions and message bytes
into an indexed MCAP, preserving exact u64 logTime/publishTime and sequence.
Duplicate timestamps do not collapse distinct frames. Streams are merged in
capture-time order. One shared trim window is measured from the earliest
connected recording; unrelated device clocks are not silently synchronized.
Empty selected channels remain declared and are reported with zero messages.
Duplicate output topic names require a prefix. Outputs are reopened and
checked before being marked complete.

Video mode delegates to the project's real multi-video + thermal + SRT
assembler. Add multiple files, set each camera role and choose the SRT.

Real UI round trip (all 9 topics connected, start 1.5 s, duration 2 s):

| Topic | Messages |
| --- | ---: |
| `/d455/color` | 28 |
| `/d455/depth` | 28 |
| `/d455/color/camera_info` | 1 |
| `/d455/depth/camera_info` | 1 |
| `/arkit/pose` | 41 |
| `/thermal/image` | 8 |
| `/arachnid/meta/relay_info` | 1 |
| `/arachnid/pose_refined` | 6 |
| `/d455/imu` | 0 |

**114 messages, 29 chunks, 164.2 MiB**. Output is intentionally uncompressed.
Opened through the same topic viewer; real RGB, thermal and recovered pose
review were verified after reopening. All 114 payload hashes, exact nanosecond
timestamps and sequence numbers were checked against the input messages;
see `round-trip-verification.json` beside the output. Artifact:
`workspace/outputs/d5f6a4c9-ea1e-400f-b37c-2eecf0519d9b/woven.mcap`.

## Reused implementation

Production app root defaults to:
`/Users/ben/Library/Mobile Documents/com~apple~CloudDocs/ARACHNID/Development/arachnid-splat-studio/app`.
Override with `SPLAT_STUDIO_APP` when starting the server.

- `app/lib/assembler.mjs`: video assembly and MCAP reopen verification.
- `app/lib/sources.mjs`: credential-free S3 broker adapter.
- `app/lib/colmap-bin.mjs`: binary poses, camera centres and quaternions.
- `app/public/geo-view.js`: reference for one map scene / two camera modes.
- `reused/geo-frame.js`, `reused/osm-map.js`, `reused/segment-summary.js`:
  copied from the corresponding production modules.
- `reader/scan-viewer.js`: existing indexed MCAP reader and payload decoders.

`COLMAP_BIN` and `FFMPEG_BIN` override the default Homebrew tool paths.
No cloud keys or model weights are embedded in this directory.

## Checks

`node --test review.test.mjs` — eight passing tests covering exact duplicate
timestamps, shared time windows, output collision/empty-window refusal,
reconstruction sampling and gates, map time matching and PRE/POST provenance.
Browser checks include native decoding, map 2D/3D expansion, scrubbing,
markers and reload, collector execution and reopening its result.
# LichtFeld reconstruction connection — 2026-09-08

Every imported recording node has **Build dataset** and **Run LichtFeld** actions.
They read the selected MCAP/bag's camera/depth/thermal/pose metadata and report fixed pose translations,
and reuses the integrated SplatStudio COLMAP parser and conformance gate. A cached
successful recovery can be copied into a portable **RGB baseline** under
`workspace/reconstruction/<id>/dataset`, with exact capture timestamps and hashes.
Preparation is explicitly distinct from training; no GPU job or `.train.done` is made.

`request.json` pins the audited LichtFeld source profile and includes the required
`project.licht → PLY/SOG/SPZ/HTML` conversion steps. Depth supervision, metric anchoring,
thermal projection and current-fork CUDA deployment have separate outstanding gates.
Read [the worker integration design](http://127.0.0.1:8798/WORKER-V2-INTEGRATION.md).
`SPLAT_STUDIO_FRONTEND` can override the integrated front-end module path.

Verification: `node --test review.test.mjs reconstruction.test.mjs` (20 tests).
Real Orin: 32 registered RGB frames copied, 35 image/model hashes checked; all 255
recorded pose translations are zero. First depth frame: 72.48% usable pixels,
0.696–17.948 m. This is a sample audit, not a complete depth quality gate.
# Depth Anything and real CUDA reconstruction

Click **Run LichtFeld** on the recording node.
The panel lists verified CUDA results for the current capture and runs a real
Depth Anything 3 Small study on 1–32 color frames. Imported `.bag` recordings open
the workspace as topic nodes; use their **Run LichtFeld** action and expand **Recorded topics, depth and thermal review**.

- `depth-pipeline.mjs` decodes MCAP frames, or reuses the indexed rosbag reader
  through `tools/rig_bag_sample.mjs`. Exact source clocks and image hashes stay in
  the input report. Raw RealSense depth is projected into the color camera using
  recorded calibration, with nearest-Z occlusion handling and no hole filling.
- `tools/depth_anything_export.py` runs a pinned official DA3 Small checkpoint.
  Its PNGs are **affine-encoded relative depth**, stored under a study's
  `prediction/`, never installed as metric `poses/depth/`. Original float depth
  and confidence are retained. Confidence previews are ranks, not probabilities.
- `tools/compare_depth.py` measures agreement with synchronized recorded D455
  depth on spatially held-out pixels. Its fitted affine is diagnostic; missing
  sensor pixels are not evidence of accurate predictions.
- PRE/POST use one frame index. Jobs expose processing, failure and cancellation;
  outputs are checked against source hashes, dimensions and decoded PNG pixels
  before the predicted-depth result becomes ready.
- Verified CUDA artifacts appear in **LichtFeld results**, including the original
  PLY, final-step evaluation images and the run report. **View Gaussian splat**
  loads LichtFeld's existing SuperSplat bundle with a real COLMAP camera. This
  renders the full Gaussian scene, including SH color, in an isolated iframe;
  closing the review releases it. **Open full splat viewer** opens it separately.
  The bundle is served read-only from the LichtFeld fork (override
  `SPLAT_STUDIO_LICHTFELD_VIEWER`). A small served-template adapter preserves
  Y-up when dataset metadata explicitly declares an ARKit world; the renderer
  bundle and PLY bytes remain unchanged.

**V2.1 Run on CUDA** now submits an immutable request to the pinned LichtFeld 0.5.3
worker on `scanstation2`. Select a prepared dataset, iterations and Gaussian cap;
the panel shows real progress, cancellation and verified output. Processing is
orange, verified completion green, failure red. Reopening resumes saved job status.
RGB loss is enabled; depth and thermal supervision remain separate experiments.
The L4 and current-fork profiles are unavailable until their runtimes are deployed
and verified. See [V2.1 operation and validation](research/V2.1-WORKER.md).

Runtime: `~/.venvs/depth-anything/bin/python`, override with
`SPLAT_STUDIO_DEPTH_ANYTHING_PYTHON`. The model/code pins and installation details
are in [the producer contract](tools/depth_anything_contract.md).
Results are under `workspace/depth-studies/` and `workspace/lichtfeld-test/`.
The actual S3 test source is `rig-orin-01/orin-2026-06-13T00-24-52Z/scan.bag`.
The [v2 review and implementation plan](VERSION2-PLAN.md) maps the existing code,
the real capture results, and all nine supplied research references into an ordered backlog.

Checks:

```bash
node --test *.test.mjs tools/rig_bag_sample.test.mjs tools/tank_capture_prepare.test.mjs
~/.venvs/depth-anything/bin/python -m unittest discover -s tests -p 'depth_anything_test.py'
~/.venvs/depth-anything/bin/python -m unittest discover -s tools -p 'test_compare_depth.py'
~/.venvs/depth-anything/bin/python -m unittest discover -s tools -p 'tank_capture_prepare_diagnostic_test.py'
```


## Dataset and GPU workflow — 2026-09-09

1. Import a recording into Flow. **Build dataset** opens preparation for that recording.
2. Select its color topic and 8–120 sampled frames (32 by default). The local runner decodes
   real MCAP/ROS bag pixels, runs COLMAP, and checks at least 90% registration, eight poses,
   30 sparse points, and mean reprojection ≤1.5 px. Current matching recovery can be reused.
3. The completed dataset is selected automatically. **Run LichtFeld** submits it to
   **scanstation2 / RTX 2080**. The toolbar's GPU indicator probes the worker independently
   of imports and audit results. **Check GPU / retry** refreshes connectivity.
4. Follow progress or cancel. Completion exposes **View Gaussian splat**, the PLY, and final
   evaluation in the same dialog. Closing/reopening preserves backend job status.

Preparation is stored under `workspace/reconstruction/<id>/dataset`; durable preparation
jobs live in `workspace/preparation-jobs/`. Cancellation stops the owned process group.
New imports receive unique storage names; display names and provider identity are retained.
Older catalog rows whose shared filename was overwritten refuse with a reimport message.

Browser verification: the real Orin MCAP produced/selected a 32-frame dataset (28 train,
4 heldout), then launched `v2-284ade4e-8880-4cff-b29b-938013f29c3d` on the RTX 2080.
The 1,000-step connectivity test returned 22,135 Gaussians, final PSNR 18.311474 and
SSIM 0.606009; its real Gaussian viewer rendered. This short run checks the complete
workflow, not production reconstruction quality. The current 192 MB F-15 bag decoded
correctly but COLMAP registered only 7/32 frames with 14 points; no dataset was published.
Using that bag's recorded ARKit poses for direct RGB-D initialization remains a separate
integration task. The existing Tank RGB-D dataset remains selectable for its own capture.

Regression suite: 290 tests, 289 passed, 1 optional large-capture probe skipped. The old
3.98 GB July 15 rig bag was overwritten before this fix; set
`SPLAT_STUDIO_LARGE_BAG_FIXTURE` to its retained original to run that exact fixture probe.

## Segmentation model uploads — 2026-09-09

In the bottom review bar, open **Segmentation → Upload model…**, or drop a model onto
the dialog's drop zone. Uploads accept `.pt` and `.onnx` files up to 1 GB and show
transfer progress followed by model validation. Valid Ultralytics segmentation
and SegFormer checkpoints are added to the shared model registry and selected automatically;
the selection survives a page reload. The card shows the detected task and classes.
ONNX and unsupported architectures can be stored but remain unselectable, with a reason.

Weights stay outside this prototype under
`~/Library/Application Support/arachnid-splat-studio-app/models/`. Existing Local,
Drive and site models appear in the same selector. Uploads stream to staging and
invalid checkpoints are removed. Identical files are reused; a different checkpoint
with the same filename receives a hash suffix rather than overwriting earlier weights.

Choose an uploaded model, then use **Run frame** in the bottom bar or **Run this frame**
in the model dialog. Saved PRE/POST output retains its original model identity;
selecting another model cannot relabel a previous overlay as a new result.

Verified with the real `CrackSeg-YoloV8n-best.pt`: upload returned the validated
`ultralytics / segment / crack / 640px` model; a malformed checkpoint returned HTTP 422.
Regression suite: 303 tests, 302 passed, no failures, one optional large-capture skip.


## SegFormer frame inference — 2026-09-09

`segformer_best_weights.pt` now loads through the Transformers runner. All 380 tensors
match the inferred MiT-b2 architecture strictly and pass a finite-logit forward check.
No pretrained base weights are downloaded. This checkpoint contains three output classes
without names; the viewer labels them **class 0 / class 1 / class 2** and shows a color
legend. These classes are not interpreted as defects or background.

The default 512px input uses the [Hugging Face SegFormer preprocessing defaults](https://huggingface.co/docs/transformers/model_doc/segformer).
Training preprocessing is absent from the checkpoint, so this is an explicit assumption,
recorded in every report. Change input size and confidence in the model dialog. The output
is resized to the source image dimensions. The mask stores winning confidence, while the
class PNG preserves all argmax class indices. The class coverage percentages describe
segmentation coverage, not defect area; at 0.25 confidence all winners of a three-class
softmax are accepted. YOLO remains supported with its instance-confidence semantics.

The current color frame is sent as a lossless PNG to the local service. Results live in
`workspace/segmentation-runs/<job>/`: `input.png`, `mask.png`, `labels.png`, `overlay.png`,
`result.json`, and `job.json`. Reports retain source identity, exact capture u64 timestamp,
input hash, model hash, runtime/preprocessing and class coverage. The backend resolves any
browser timestamp rounding against the recording's index. Finished results expose Mask,
Classes and Report links beneath POST. New frames have no POST until run; returning to a
processed frame restores its result in the session. A running job can be cancelled, and
reloading reconnects to its saved job id. Failure, cancellation, changed source/model or
mismatched output dimensions cannot publish a completed result.

Runtime: `~/.venvs/crackseg/bin/python`, with Transformers 5.17.0 and safetensors 0.8.0
added to its existing torch/Ultralytics installation. Override `SPLAT_STUDIO_SEGMENT_PYTHON`
(and `SPLAT_STUDIO_MODEL_PROBE_PYTHON` if different). Glass capabilities are cached in
`.glass-probes.json` beside the shared weights; the parked YOLO-only app does not inherit
a promise that it can run SegFormer.

Real browser verification: the iPad `tank-real.mcap` color frame rendered PRE/POST with
all three class colors and native 256×192 output, using MPS in 3.70 seconds. Mask/class
PNGs and the final report passed the artifact checks. Frame 2 correctly had no reused
POST. An additional real 1280×720 image ran in 4.09 seconds; existing YOLO inference was
also exercised. Source record `0855b222-1ccc-4b45-ada7-9b4b9072bd34` predates exact-clock
recovery; `0acc3643-5575-4d3a-b36a-f171d82f7e42` verifies the final clock path.

Validation: 316 JS tests (315 pass, one optional large-bag skip), plus 34 Python tests.
Run `npm test` and `~/.venvs/crackseg/bin/python -m pytest tools/test_segmentation_runtime.py`.

## NN / Transformer topic nodes

Use **NN＋** on an image topic, or **＋ Add → NN / Transformer node**.
The node has model upload/settings, a one-frame preview, a whole-topic run,
and an output port. Right-click the node for settings. Completed outputs can
be added to WEAVE or replace their source topic. The collector keeps all
other selected topics and their original capture clocks.

- **Checkpoint**: supported SegFormer weights and Ultralytics YOLO models.
  Choose an image overlay, class raster, confidence or prediction JSON as
  appropriate to the task. Detection models do not produce segmentation masks.
- **Depth Anything 3 Small**: the existing pinned, cached transformer produces
  float32 relative depth, with a native-size display preview. It does not
  claim metric scale. Each image is processed independently.
- **Custom ONNX**: configure the image network's task, input/output layouts,
  pixel scale, normalization and named tensors. Unsupported input shapes or
  checkpoint architectures refuse explicitly.

Inference currently runs on this computer (MPS/CPU for PyTorch; installed ONNX
providers as reported by the runtime). The separate RTX connection is for
LichtFeld reconstruction. Uploading a checkpoint does not deploy it remotely.

**Preview frame** uses the exact selected source ordinal. **Run topic** defaults
to every frame; range and sampling are optional. Partial runs may become new
topics. A replacement must cover every source frame in the collector's selected
capture-time window. No timestamp is fabricated and a failed job exposes no
MCAP output. PRE/POST pairs are matched by recording, topic, ordinal and clock.

Nodes, connections, settings and positions belong to the saved workspace.
Opening a workspace validates saved runs against source and model revisions.
Importing the same recording into a fresh workspace does not restore unrelated
model nodes from an older session. New workspace clears the canvas; recordings
and generated artifacts remain in the library.

`node tools/model_node_smoke.mjs` is an opt-in real-data check using the cached
iPad tank recording and registered SegFormer/CrackSeg weights. It runs the
models, weaves replacements, then compares all original and generated message
payload hashes, publish/log timestamps and sequence numbers after reopening.

The completed checklist and real-data reports are linked in
[MODEL-NODES-TODO.md](MODEL-NODES-TODO.md). Adapter contracts and supported shapes
are documented in [MODEL-ADAPTERS.md](MODEL-ADAPTERS.md).

## Connected workspace and viewer rail

- Import a recording from Sources, drag it onto Flow, or choose a local file.
  Imports show received bytes, measured transfer rate/ETA when available,
  indexing, and a cancel action. Indexing has no invented ETA. Local upload
  interruption reports unconfirmed server completion when acknowledgement is
  unavailable. A successful import creates and centers its topic nodes.
- Drag topic headers to move them. Use Shift/Cmd clicks, the selection circles,
  or drag a selection rectangle on the background to move a group.
- Click an output port then an input port, or drag between them. Weaver reads
  those saved edges. Disconnecting an edge removes that input from future
  exports; it does not delete the recording or an earlier woven artifact.
- Use **NN+** on a color topic or **Duplicate node** for independent models from
  the same data. Each node keeps its own model, settings, output topic and run.
  Model settings accept supported `.pt`, `.pth`, and `.onnx` files; a `.pth`
  extension alone does not identify an executable architecture.
- **Enhance with Depth Anything** on depth creates an NN branch and a measured
  depth reference. Its image input is RGB, not raw depth. Ambiguous RGB pairing
  requires an explicit connection. Predicted relative depth is kept separate
  from measured metric depth; this shortcut does not certify a metric fusion.
- **SLAM preview** creates a connected preview node. The upper right viewer uses
  the reused Flight point renderer, recorded CameraInfo, depth, RGB and valid
  poses. Overview samples up to 24 posed frames; it does not run a new SLAM
  reconstruction. Unverified pose pairing stays in camera coordinates.
- The lower right pane embeds the bundled **SuperSplat** viewer for verified
  LichtFeld artifacts associated with the selected recording. Choose **View**
  to load a result. Green means the renderer produced its first frame.
- Resize the right edge and horizontal separator, collapse either viewer, or
  expand it. The rail and synchronized PRE/POST review can remain open together.

Implementation checklist and current proof: [UI-NODE-WORKFLOW-TODO.md](UI-NODE-WORKFLOW-TODO.md).
