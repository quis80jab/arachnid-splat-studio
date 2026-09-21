# Connected node workflow — verification

Verified on 2026-09-21 UTC in the live local app at `http://127.0.0.1:8798/`.
Implementation: `/Users/ben/work/splat-glass-mockup`. Browser checks used a separate
saved workspace; the user's original Tank workspace and source recordings were retained.

## What is connected

- The right rail embeds the existing ARACHNID Flight point renderer above the actual
  bundled SuperSplat viewer. The bag view follows the selected capture and playhead;
  SuperSplat lists verified artifacts for that capture. Pane width, split, collapse,
  expansion and hide controls were exercised in the browser. A splat turns green only
  after its first rendered frame, rather than when the iframe loads.
- Imports expose received/total bytes, measured transfer rate, ETA when measurable,
  and separate preparation/indexing states. Cancellation distinguishes a confirmed
  server cancellation from a local upload whose server completion is still unknown.
- Imported clusters fit the available viewport without rewriting saved node positions.
  Topic headers move; shift/meta selection and marquee selection move groups together.
- One image topic can feed multiple independently configured NN nodes. Each has its
  own model, output topic, run identity, result and connection to Weaver.
- A depth topic creates a Depth Anything node with separate RGB input and sensor-depth
  reference ports. Its output is relative depth from RGB; this is not metric-depth fusion.
- SLAM preview nodes connect to recordings or topics. They inspect recorded geometry
  and poses; creating a preview node does not run a new SLAM reconstruction.
- Weaver derives its selected recording/model topics from the visible, persisted edges.
  Both click-to-connect and port dragging were exercised. Removing an edge survives
  saving and reloading. The collector inspector remains available for time windows,
  output naming, execution and reports.
- `.pth` uploads use architecture probing, with supported YOLO and SegFormer adapters.
  Recognized YOLO containers can be normalized to a byte-identical `.pt` registry file
  for the runtime. Unknown checkpoint architectures are refused explicitly; compatible
  custom networks can use the existing ONNX adapter.

## Real recordings and artifacts

### Tank MCAP and three independent NN branches

Source: `workspace/tank-test/ipad-may27-64-split/tank-real.mcap`,
capture `ipad-tank-may27`, 64 measured frames, six topics, five chunks.

The browser imported this recording, moved two selected topic nodes together, and
connected color/depth to the collector. The resulting MCAP contained 128 messages,
64 per topic, and reopened successfully:

`workspace/outputs/3f5bc69e-7916-416b-84f3-dea2983f0d43/woven.mcap`

Real one-frame MPS runs from the same `/d455/color` source:

| Model | Run ID | Output topic |
| --- | --- | --- |
| CrackSeg YOLO | `18e1902f-817f-442d-b163-f22713640860` | `/nn/d455_color/f510b9c4` |
| SegFormer | `384e8b1d-9ffb-481b-9505-2fc4ef504837` | `/nn/d455_color/730f0a9f` |
| Depth Anything 3 Small | `647d0e91-6478-48e9-b2f6-53f2a791faf5` | `/nn/d455_color/6edd92bd` |

All three input PNGs have SHA-256
`66d0d4a0b065709787381c33e21401e0a283253e7bc05278abeb3614691579cb`.
Their woven output retains the exact timestamp `1779909273577651739` ns on all
three messages. The indexed output was reopened, with no verification issues:

`workspace/outputs/132630fa-92c8-4d43-9431-3709fb31af70/woven.mcap`

Evidence: `workspace/ui-verification/three-model-weave-proof.json`,
`real-model-jobs.json`, and each run's `job.json`, `report.json` and `prediction/`.
These are one-frame inference checks, not a claim of full-recording inference or
validated detection accuracy. The supplied SegFormer weights do not establish their
training class names or preprocessing; the runtime report retains those assumptions.

The `.pth` upload check used a copy of the supplied CrackSeg weights, uploaded through
both the API and the visible model picker. It safely recognized the architecture and
deduplicated against the existing byte-identical model. Original weights were retained.
Evidence: `workspace/ui-verification/pth-upload-result.json`.

### Viewers

The upper viewer rendered 8,735 RGB points for one Tank frame and an overview of
106,869 points from 24 frames with recorded poses. The lower SuperSplat viewer rendered
the existing trained Tank from
`tank64-rgb-depth-seeded-20260908T232802Z-0f3cfd`; orbit interaction and the real
first-frame ready signal were verified. This did not retrain or qualify the CUDA model.

Native bag capture `fe306edf-d2ab-4f99-b511-d56b2246c4c9` is the cached S3
`ipad-pro-m4/arachnid-2026-05-28T15-53-54Z/scan-mobile.bag` (31,594,519 bytes).
It has 106 sampled depth frames. Browser playback rendered 6,558 points at frame 1
and 9,198 at frame 2, with RGB and synchronized frame preview. The rail correctly
cleared the previous capture's splat and reported no trained result for this recording.

That bag has 2,530 native pose messages, so lock-step pose pairing cannot be proven
for its decimated depth frames. The UI labels it **camera frame · no usable pose**;
it does not reuse arbitrary poses or claim an aligned overview. Production-adapter
samples and the pairing reason are in `workspace/ui-verification/real-bag-slam.json`.

The native depth shortcut was also exercised in the browser: it connected
`/device_0/sensor_1/Color_0/image/data` to the new Depth Anything node and kept
`/device_0/sensor_0/Depth_0/image/data` as a distinct reference. At a depth playhead of
8.088 seconds, run `eb8e505e-1309-4abc-aef8-db03b96de9b9` submitted
`startSec: 8.088188333` rather than restarting at zero or copying an unrelated frame
index. It completed one real MPS frame and displayed the matching RGB PRE/depth POST.
New SLAM and NN cards were verified to use free canvas space with a 24px gutter.

### Saved workspaces

- `Tank — node workflow upgrade`: three independently run NN nodes, SLAM preview,
  topic edges, collector and verified output. Layout changes are separate from the
  user's original `Tank — local LichtFeld` workspace.
- `Native bag — SLAM verification`: real cached S3 bag with a connected preview node.

## Regression evidence and limits

The final Node suite passed **1,350 tests, 0 failures, 1 skip** (1,351 total, 29.9 s),
recorded in `workspace/ui-workflow-final-tests.log`. One historical real-data test is skipped
because its July 15 Orin recording fixture is unavailable. No failures are hidden as skips.
The focused checkpoint suite also passed 190 tests; it does not establish native
training parity. The `.pth`/model runtime CPU checks passed 39 selected tests, and
the SLAM adapter's calibration/association/concurrency checks passed 62 tests.

The import's 18 MB local file completed too quickly to visually sample a finite ETA;
the browser showed preparation and completion, and streaming/progress/cancellation
fixtures cover the measured ETA and uncertain-state cases. Native S3 bag playback
used an existing local cache, not a fresh S3 download.

The live browser build was tested. No packaged Electron rebuild or new CUDA/Mac
training qualification was performed in this workflow pass. Full CUDA parity,
cross-backend continuation and production Apple GPU qualification remain open.
