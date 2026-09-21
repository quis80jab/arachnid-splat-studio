# ARACHNID reconstruction worker v2 — review and build plan

2026-09-08. This is the execution plan for the next capture/reconstruction worker,
backed by the real tests linked below. The Glass UI on :8798 is the working prototype;
this turn does not ship a new packaged Electron app or deploy a cloud worker.

**V2.1 prototype implemented and exercised:** Studio submitted a real tank capture
to the verified CUDA worker, collected and validated the complete output, and opened
the Gaussian viewer. A separate real Orin run was cancelled through the UI with
confirmed remote cleanup. See [V2.1 implementation and evidence](research/V2.1-WORKER.md).
V2.2's controlled depth/pose benchmark is next; reconstruction quality has not passed.

## Decision

Keep **LichtFeld-Studio as the CUDA Trainer**, the existing **Front-end** and `poses/`
**Contract**, and **Weave** as the reverse-node collector of original topics. Build
one reproducible reconstruction request around them. A source recording remains
inspectable and weaveable independently of whether reconstruction succeeds.

Use recorded metric depth where it is calibrated and reliable. Add selectable learned
depth as a separately measured prior. Never turn dense predictions, a `.done` file,
or a high Gaussian count into a claim of accurate geometry. Thermal remains an
appearance layer on the same geometry, with its own coverage and calibration evidence.

The current L4 remains the intended worker target. The accessible RTX 2080 on
`scanstation2` is the CUDA test host used here. No Metal port work is proposed.

## Evidence from the current implementation

| Test | Actual result | Interpretation |
|---|---|---|
| Real S3 Orin bag | `rig-orin-01/orin-2026-06-13T00-24-52Z/scan.bag`, 613,085,308 bytes, SHA256 `74fc6de81b57318c89fbf0036034b8cf2c8cae0a3d6cb12af256689013cbf323` | Source identity is recorded; the downloaded bytes were decoded. |
| DA3 Small on synchronized RGB | 8 frames via the UI, pinned official model/code, real MPS inference | Predictions, float depth, confidence, original frame hashes and exact clocks are saved. |
| DA3 versus registered D455 | 367,707 held-out pixels; RMSE 1.723 m, AbsRel 9.26%; under 3 m RMSE 0.239 m | Each frame was independently affine-aligned. Far-background outliers are large. This is diagnostic agreement, not a metric-scale or reconstruction-improvement pass. |
| Testing MCAP pose recovery | 32/32 images, 0.5213 px, 15,784 sparse points | Recorded translations were all zero; COLMAP supplies relative geometry. |
| Real RGB CUDA baseline | 7,000 iterations; 28 train / 4 held-out; 162,339 Gaussians; 53.163 s; PSNR 22.1332, SSIM 0.7136 at the final iteration | Bounded real reconstruction, with softened detail and reflective-surface errors. Not inspection-grade geometry. |
| Existing full splat Viewer | The transferred 40.3 MB PLY renders in LichtFeld's bundled SuperSplat viewer with a real source camera | Verified Gaussian rendering, including SH appearance, rather than only Gaussian centers. |

Reports and reproducible commands:

- [S3 depth comparison](workspace/rig-depth-test/RIG-DEPTH-REPORT.md)
- [DA3 producer contract](tools/depth_anything_contract.md)
- [RGB CUDA report](workspace/lichtfeld-test/orin32-rgb-20260908T224259Z-949639/REPORT.md)
- [Subsequent full Viewer verification](research/VIEWER-VERIFICATION.md)
- [Known-good tank/F-15 capture audit](research/KNOWN-GOOD-CAPTURES.md)
- [All nine research references, code pins and licensing evidence](research/REFERENCES-2026-09-08.md)

### Depth-assisted CUDA result

The deployed v0.5.3 executable supports legacy **absolute Pearson on accumulated
rendered camera Z**. It does not implement the current fork's `ssi-depth` profile.
A cold 100-step probe exposed negative correlations; that result was retained as
`needs_review`, not promoted. A 1,000-step RGB warm-up produced a shared initialization
for two separate 6,000-step continuations, with the optimizer restarted in both.

| Continuation from the same warm-up PLY | Final PSNR | Final SSIM | Training seconds | Gaussians |
|---|---:|---:|---:|---:|
| RGB control | 21.1657 | 0.6947 | 45.804 | 161,010 |
| RGB + DA3 / legacy Pearson | 20.9996 | 0.6929 | 59.002 | 161,045 |

The depth run used separate train-only DA3 windows and verified active gradients,
positive correlations across all 6,000 diagnostic samples, all 28 training cameras,
and no held-out cameras in the loss. It completed, but **did not improve held-out RGB
quality in this exploratory comparison**. Independent stochastic sampling remains;
the small difference is not a repeatable causal estimate. Geometry accuracy has not
been independently measured. Keep this legacy mode optional, not the new default.

- [Depth run](workspace/lichtfeld-test/orin32-legacy-pearson-20260908T232144Z-e774d1/REPORT.md)
- [Matched RGB control](workspace/lichtfeld-test/orin32-rgb-20260908T232440Z-669993/REPORT.md)

The uninterrupted 7,000-step RGB baseline above remains the strongest measured RGB
result here; it is not interchangeable with a restarted optimization schedule.

### Known-good tank capture

The [tank preparation report](workspace/tank-test/TANK-PREP-REPORT.md) identifies the
cached S3 iPad bag, emits a verified real 64-frame MCAP, and prepares 127,273 measured
seed points from 56 training views only. Eight held-out views contribute no seed points
or observations. Recorded depth units and ARKit camera transforms are preserved.
Its seed-to-held-out diagnostic has 32.6% overlap and 2.933 m RMS; this includes sparse
projection/occlusion and sensor/pose error, not independent accuracy ground truth.
Two bounded CUDA runs have now completed, using recorded ARKit poses, measured
RGBD initialization from training views only, and RGB loss (depth loss off):

| Tank subset | Train / held-out | Seed points | Final Gaussians | Iterations | Final PSNR / SSIM | Train time |
|---|---:|---:|---:|---:|---|---:|
| 64 frames | 56 / 8 | 127,273 | 500,000 | 7,000 | 11.2363 / 0.2186 | 87.895 s |
| 256 frames | 248 / 8 | 141,964 | 500,000 | 7,000 | 15.4345 / 0.4271 | 91.690 s |

The denser result shows recognizable tank bodywork but blurred wheels, streaked
surfaces and background bleeding. Final native training-camera renders also lose
detail, so this is not solely held-out-view failure. The full Gaussian viewer was
checked separately. Its default Z180 display convention inverted the ARKit Y-up
world; an explicit metadata-driven template adapter corrects that without changing
the PLY or renderer bundle. That display fix does not repair reconstruction errors.

This is **exploratory evidence**, not a controlled density gain: held-out timestamps,
seed stride, stochastic sampling and per-view training exposure differ. The original
recording was reduced by its recorder to 256×192 RGB; upsampling cannot restore its
detail. Neither run passes an inspection-quality or independently measured geometry
gate. Next, hold evaluation timestamps fixed, verify cross-view pose/depth consistency,
and compare a refined pose model against this recorded-pose baseline.

The source audit found no frame-number mismatch across all 10,960 color/depth/pose
records, and the canonical worker's coordinate conversion reproduced the prepared
seeds within 2.16 μm. These checks support conversion parity, not external accuracy.
Sampling was sparse in the first run: median camera motion between selected images
was 1.675 m / 29.83° at 64 frames, versus 0.454 m / 9.48° at 256. Coverage is therefore
a concrete hypothesis to test alongside pose drift, rather than assuming either cause.

- [64-frame run](workspace/lichtfeld-test/tank64-rgb-depth-seeded-20260908T232802Z-0f3cfd/REPORT.md)
- [256-frame preparation](workspace/tank-test/ipad-may27-256-split/HANDOFF.md)
- [256-frame run](workspace/lichtfeld-test/tank256-rgb-depth-seeded-20260908T234145Z-740471/REPORT.md)
- [64-versus-256 comparison and native training/held-out images](workspace/lichtfeld-test/tank64-vs256-20260908/REPORT.md)

### Review verification and fixes

The final local check passed **97 JavaScript tests and 31 Python tests**, covering
decoding, exact clocks, original-topic weaving, RGBD preparation and held-out leakage,
depth bytes/model provenance, saved-artifact corruption, process-group cancellation
and viewer coordinate adaptation. S3's presign broker returned HTTP 200 and eight sites.

Real browser checks also exposed and fixed two usability defects: the left source
list could collapse to zero height beside the bottom dock, and the PRE decoder did
not support the iPad's BGRA8 image frames. The list now has its own scrollable column;
BGRA/RGBA decoding preserves row stride and native alpha without rewriting the MCAP.
The original tank frame was checked pixel-for-pixel and displayed in the browser.
Scrubbing to frame 256 and switching color to depth retained time `03:18.136` and
the same ARKit map position (nearest recorded pose within 1 ms). Full Gaussian artifacts are
verified by complete hashes and body validation before the saved result is displayed.

These are local prototype and direct-CUDA results. V2.1 now connects UI-to-worker
train dispatch. A new Electron package, L4 deployment, thermal appearance export and metric mesh acceptance
remain work for the explicitly ordered backlog below.

## Components to preserve and strengthen

| Component | Reuse now | Change in v2 |
|---|---|---|
| Source browser | Presigned S3, synced Drive, local catalog | Stable capture identity from payload hashes and provenance; resumable import with visible progress. |
| Decode and synchronize | Native MCAP and indexed rosbag readers | Normalize camera frames, row stride, exact u64 clocks and explicit clock domains. Preserve unknown clocks. |
| Weave collector | `weave.mjs` preserves native payloads and nanosecond timestamps | Add derived topics with parent hashes, algorithm version and calibration lineage; original topics remain unchanged. |
| Poses | `recover-pose.mjs`, canonical COLMAP reader and contract checker | Use valid recorded RGBD poses when available; recover/refine otherwise. Gate components and metric anchors explicitly. |
| Learned depth | `depth-pipeline.mjs`, `tools/depth_anything_export.py` | Pluggable producer registry, explicit depth/disparity/log-depth adapter, independent quality measurements. |
| Training | Existing direct CUDA runner and versioned preparation request | Advertised worker capability, exact binary profile, verified depth mode, cancellable progress, full artifact verification. |
| Surface branch | Existing TSDF worker | Establish sensor TSDF baseline, then actual Gaussian-rendered depth/normal extraction. Distinguish these outputs in the UI. |
| Viewer | LichtFeld's existing full Gaussian bundle; ARACHNID thermal prior art | Portable viewer package with source-calibrated starting view, artifact identity and safe appearance remapping. |
| Review UI | PRE/POST, synchronized scrubber, model selector, maps, reports | Expose observed versus inferred geometry and metric versus relative scale. Display processing/failure from real job state. |

## Proposed execution graph

```mermaid
flowchart LR
  A[Capture catalog] --> B[Decode and synchronize topics]
  B --> W[Weave collector]
  B --> C[RGB and calibration]
  B --> D[Recorded depth]
  B --> T[Thermal and calibration]
  C --> P[Recorded poses or COLMAP]
  C --> N[Selected learned depth]
  P --> G[Pose and scale gates]
  D --> R[Register depth and retain holes]
  C --> R
  N --> Q[Validate learned prior]
  R --> Q
  G --> K[poses/ Contract]
  K --> L[LichtFeld CUDA]
  Q --> L
  R --> S[Sensor TSDF baseline]
  K --> S
  L --> M[Rendered geometry / research mesh backend]
  L --> V[Full Gaussian Viewer]
  T --> H[Visibility-tested thermal appearance]
  K --> H
  C --> H
  L --> H
  H --> V
  M --> E[Surface accuracy and coverage gates]
  S --> E
```

## Ordered implementation backlog

### V2.1 — Reproducible request and deployment boundary

- [x] Add an advertised `reconstruct_v2` capability to the dedicated Windows CUDA worker;
  retain existing mesh and train routing. L4 deployment is still unavailable.
- [x] Package exact input hashes, selected frame IDs, clocks, model revision, calibration,
  pose model, hold-out split, code/binary versions, argv and resource limits.
- [x] Define separate profiles for deployed v0.5.3 and the audited current LichtFeld fork.
  Unknown CLI modes must refuse. Current `ssi-depth` semantics cannot be assumed on v0.5.3.
- [x] Keep canonical staging → gate → install → sentinel. Cancel the whole process group,
  preserve prior good output, and revalidate saved artifacts before showing a verified result.
- [x] Validate the active profile's actual terminal format: v0.5.3 final PLY plus
  `.resume` checkpoint and final evaluation. A stopped project is not finished training.
- [ ] Deploy the current-fork profile and its explicit `project.licht` conversion
  when a verified executable is available. It remains disabled in the prototype.

Acceptance: same immutable request produces attributable results locally and on the worker;
network interruption, cancellation, malformed artifacts and unsupported kinds fail visibly.

Prototype evidence: real 256-frame tank request reproduced the same SHA256 across
retry, completed 7,000 iterations and produced a verified 500,000-Gaussian result.
The full viewer rendered it; geometry remains blurred. A separate Orin run cancelled
at the last observed 4,900/7,000 iterations, removed its owned task/process tree,
installed no output and preserved all prior PLY hashes. Restart and saved-result
revalidation passed. The target is `scanstation2`; L4 and Electron delivery remain open.

### V2.2 — Depth and pose benchmark, before choosing a default

- [ ] Run RGB-only, recorded-depth, DA3-prior and sensor-plus-prior variants on the same
  Orin and tank subsets. Keep poses, evaluation views, training budget and camera model fixed.
- [ ] Generate joint-model priors from training views only. Hold-out views and their depth
  must not enter learned windows, metric calibration or dense initialization.
- [ ] Record learned model output semantics and invertible encoding. The canonical Contract's
  `depth/%04d.png` remains metric mm, 0 invalid. Training-only normalized relative priors live
  outside it. Values beyond uint16-mm range must be refused or excluded explicitly.
  Existing M5.2 trees may instead contain legacy quantized codes with `metres = a*code+b`.
  Detect and convert or reject those trees; preserve their original affine metadata and
  declare the migrated encoding. Never infer mm from the filename or a successful old
  conformance check. The mm range limit does not apply to arbitrary legacy codes.
- [ ] Verify optical Z versus ray range, distortion/resizing, sensor extrinsics, validity and
  occlusion. Keep sensor confidence, learned scores and render confidence separate.
- [ ] Measure scale/drift, held-out depth by distance and material, edge thickness, completeness,
  RGB quality and runtime. Repeated seeds or repeated runs are required before promoting a gain.

Acceptance: select a default only when it improves relevant geometry without hiding reduced
coverage. This turn's per-frame aligned DA3 comparison alone does not satisfy that criterion.

### V2.3 — COLMAP 4.2 and Front-end refinement

- [ ] Build COLMAP 4.2 alongside tuned 4.1.1; compare SIFT/LoMa and incremental/global modes.
- [ ] Gate multiple components explicitly; never let a Trainer discover an arbitrary model.
- [ ] Add metric RGBD pose refinement where captured poses drift or geometry is degenerate.
- [ ] Experiment with one sliding-window photometric/depth refinement after a measured baseline.

Acceptance: registration, reprojection, independently checked scale and trajectory, cancellation,
wall time and downstream binary conformance pass on the same capture set.

### V2.4 — Geometry and thermal outputs

- [ ] Produce a real sensor-depth TSDF baseline on the tank with recorded units and camera poses.
- [ ] Add splat-rendered depth/normal/alpha outputs, visibility masks and fusion; label derived
  views as model predictions, not additional observations.
- [ ] Evaluate complete GaussianWrapping and CoMe research pipelines separately with sufficient
  training iterations and explicit license scope. Loading a generic PLY is not method parity.
- [ ] Add calibrated thermal projection, temporal tolerance and occlusion checks. Export coverage
  and geometry hash. Preserve original RGB SH coefficients and Gaussian position/shape/opacity.
- [ ] Handle Gaussian reordering in the full Viewer: its Morton sorting means an unremapped
  N×3 appearance array cannot be assumed to follow source PLY order.

Acceptance: independent surface error, completeness, thin-feature preservation and false
closures are reported. Unobserved holes are not closed solely to achieve watertightness.
Thermal toggling leaves geometry unchanged and visibly identifies uncovered regions.

### V2.5 — Production UI and worker parity

- [ ] Port the accepted Glass interaction model into the standalone Electron app.
- [ ] Put frame PRE/POST, selected model and shared time in the bottom review dock; keep
  pose interpretation on its 2D/3D map and Weave as a collector in Flow.
- [ ] Provide one review panel for capture lineage, quality clauses, model version and output.
- [ ] Package the full Viewer and model adapters, then run Electron build/launch plus real
  S3/Drive import → topic selection → weave → reconstruct → review tests.

Acceptance: a user can select a real capture, change a model, inspect corresponding frames,
weave several topics, run an advertised worker and reopen the verified splat without CLI glue.

## How the nine references enter the plan

| Reference | Proposed use | Prerequisite / limit |
|---|---|---|
| [PRISM-VO](https://prism-vo.github.io/) | Sliding-window photometric and inverse-depth refinement in V2.3 | We do not have a plenoptic camera. Use real D455/ARKit/GPS anchors; do not inherit plenoptic metric-scale claims. |
| [NSL-SLAM](https://arxiv.org/abs/2607.24495) | Depth-led tracking and sparse visual fallback | Full method needs patterned IR/calibration; official code was not located. RGB DA3 inference is a different method. |
| [Glob3R](https://junyuandeng.github.io/Glob3r/) | Global tracks and pose association as a later Front-end | Official repository is README-only at the checked pin. Substitutes are ARACHNID adaptations, not reproduction. |
| [GaussianWrapping](https://github.com/diego1401/GaussianWrapping) | Oriented-surface training and occupancy/PAM mesh benchmark | Full training/extraction branch, exact isosurface CLI semantics; mixed root research/nested Apache license scope needs resolution. |
| [CoMe](https://github.com/r4dl/CoMe) | Render-confidence loss and FMT comparison | Confidence defaults off and variance weights default zero: use explicit presets, not just a longer run. Relevant regularizers start around 15k; research-only restrictions. |
| [3DGART](https://arxiv.org/abs/2608.17298) | Later backward-pass performance research | No official code located. Reported speedups are against other ray tracers, not our LichtFeld build. |
| [CoMVS-GS](https://arxiv.org/abs/2608.18413v1) | Dense initialization, then fixed MVS depth, then one render–PatchMatch feedback experiment | No official code located; validate each step against independent observations to prevent feedback reinforcing errors. |
| [COLMAP 4.2](https://github.com/colmap/colmap/releases/tag/4.2.0) | First concrete Front-end upgrade candidate | Parallel version profile, LoMa dependency/weight checks, changed component-selection behavior. |
| [YOLO Depth](https://docs.ultralytics.com/tasks/depth) | Alternative fast selectable depth producer | Keep log-space calibration explicit and separate from segmentation; evaluate held-out range error and distribution license. |

The research audit contains direct source URLs, exact code pins, resolved shortened/X links,
input restrictions and the distinction between reported paper results and our proposed work.
