# NSL-SLAM — integration (depth-primary path + depth de-bowing)

Two concrete integrations of the NSL-SLAM depth-centric idea into the ARACHNID front-end:
(A) **depth de-bowing** — a per-frame robust affine fit that turns bowed VGGT depth into
metric `depth/`+`conf/` inside `gsfm.py` step 6; and (B) a **depth-primary pose engine**
(`depthfirst`) for sensors that already carry dense metric depth (iPad ARKit, D455 `.bag`),
where depth is the tracking signal and sparse SfM is only the degenerate-case fallback.

## Purpose

"Video splats keep failing" has two depth-side causes this doc attacks. First, VGGT-1B
feed-forward depth has ~1%-of-range intra-frame error that shows up as a **low-frequency
bow** — the measured **46 cm wall RMS** on a scan whose true wall is flat — and more frames
do not fix it because the error is a per-view bias, not zero-mean pixel noise (see
`wall_nframes.py`, which exists precisely to separate those two). Second, for the D455 and
iPad we already have dense metric depth, yet the current pipeline throws it away and asks
COLMAP to re-derive pose from RGB parallax — which then hits the same low-parallax trap on
orbit/aerial video. NSL-SLAM's thesis — *dense metric depth as the primary tracking signal,
sparse visual correspondence only for degenerate frames, mono-depth priors fused into the
depth estimate* — maps directly onto both problems. This doc turns that thesis into the two
integrations the plan schedules as gsfm step 6 and A3.

## Current state

**NSL-SLAM** (arXiv 2607.24495, "High-Fidelity Neural Structured-Light Depth for Practical
SLAM and Reconstruction"). Folds monocular depth priors into structured-light stereo decoding
for a **35% depth-RMSE cut on Replica-SL vs NSL**; the SLAM front-end tracks on **dense metric
geometry as the primary signal**, falls back to sparse visual correspondences on degenerate
frames, and runs a lightweight BA for drift. Reported: best tracking on Replica-SL, **+1.6
F-score**, **43.3% lower trajectory deviation** real-world, **20.9 FPS** online. Code release
not indicated, so we reproduce the two transferable ideas (prior-fusion, depth-primary
tracking) from parts we already own. We have **no structured-light projector**; the transfer
is the *fusion* and *depth-primary* architecture, not the SL decoder. (Contract summary #2.)

**VGGT depth today** — `vggt_run.py` runs `facebook/VGGT-1B` on MPS, keeps `world_points`
above a confidence percentile, and writes a PLY. It has no metric anchor and no per-frame
correction, so its depth is scale-ambiguous and bowed. This is the raw material step 6
corrects.

**TSDF fusion today** — `tsdf_fuse.py` already integrates posed RGB-D from a scan `.mcap`
into an Open3D `ScalableTSDFVolume` (`voxel_length`, `sdf_trunc = voxel*trunc_mult`) and
extracts a fused cloud/mesh. Its docstring states the governing fact we rely on: per-frame
monocular depth is ~1% of range, so a surface averages toward a thin sheet as
`1/sqrt(views)` **only when the error is zero-mean** — which is exactly why de-bowing (bias
removal) must happen *before* fusion or supervision. The file also carries the two frame
conventions the `depthfirst` engine reuses verbatim: `RX180 = diag(1,-1,-1)` (viewer-cam ↔
OpenCV-cam) and `quat_to_R` (`tsdf_fuse.py:23-33`), plus the `T_wc → extrinsic = inv(T_wc)`
world→cam construction (`tsdf_fuse.py:86-89`).

**LichtFeld depth supervision (the sink for both integrations)** — the trainer already has a
depth-loss path we feed, so our job is to *produce contract-correct depth*, not to add loss
code. Verified against the fork (`~/dev/arachnid-lichtfeld`, branch `metal-port`):
- Params `use_depth_loss=false`, `depth_loss_weight=2.0f` ("decays over training"),
  `depth_loss_mode="ssi"` with allowed values `ssi | ssi-disparity | ssi-depth`
  (`src/core/include/core/parameters.hpp:170-172`; validated in
  `src/core/parameters.cpp:349-350`).
- CLI bindings `--use-depth-loss`, `--depth-loss-weight` (`src/core/argument_parser.cpp:60-61`).
- The loader only pulls sibling depth when supervision is on:
  `load_depths = use_depth_loss && depth_loss_weight > 0.0f`
  (`src/training/training_setup.cpp:517-519`, again at `:918-919`).
- Depth loss is a CUDA kernel (`src/training/kernels/depth_loss.cu`, decl
  `src/training/trainer.hpp:18`), the mode is resolved by `depth_prior_from_mode(...)`
  (`src/training/trainer.cpp:2317`), and the weight decays to a floor
  `kDepthLossFinalScale = 0.02f` (`src/training/trainer.cpp:418`).
- If a dataset is anchored but no cameras carry depth, the trainer logs and **skips depth
  loss for that dataset** (`src/training/trainer.cpp:2455-2457`) — so a malformed `depth/`
  dir fails silent-degrade, not loud. That is a gate we must enforce upstream.
- Depth is quantized in LichtFeld's sidecar cache as `round(v*65535)`
  (`src/io/pipelined_image_loader.cpp:1291-1294`); our contract PNG is 16-bit **mm**, so the
  two quantizations are distinct — the loader converts, we must not pre-normalize.

Note the load-bearing overlap: LichtFeld's `ssi-disparity` mode does a **scale-shift-invariant
fit in disparity space inside the trainer**. That is the *same math* as our de-bowing, which
tells us where to draw the line (below, "What we take / change").

## What we take / change

**Take.** (1) NSL-SLAM's prior-fusion, realized as a per-frame **affine-on-disparity** fit
between VGGT depth and the triangulated sparse depths gsfm already has — this removes the bow
while the SfM/geo anchors set absolute scale. (2) NSL-SLAM's **depth-primary tracking** as a
third pose engine, `depthfirst`, alongside `colmap-tuned` and `gsfm`, emitting the identical
`poses/` contract.

**Change / adapt.** We have no SL projector and no plenoptic camera, so "structured-light
decoding" becomes "whatever dense metric depth the sensor already gives": ARKit RGB-D on
iPad, D455 stereo depth on the rig. The "neural prior" is VGGT (or Pi3), not an SL-tuned net.

**Deliberately do NOT.** We do **not** move the de-bow fit into the trainer — LichtFeld's
`ssi-disparity` already does a *relative* SSI fit at train time, but it is scale-shift
invariant, so it can absorb (and hide) a metric-scale error. We want the metric depth pinned
to the SfM/geo scale **before** training, written to `depth/` as mm, so the trainer can run
`ssi-depth` (metric-aware) or the absolute term. We de-bow once, in `gsfm.py` step 6, and the
`meta/frames.json` `depth affine (a,b)` field records exactly what we did. We also do **not**
attempt online 20.9-FPS operation — this is an offline front-end; the "SLAM" is a batch
frame-to-model pass. Real-time is a future-port concern, not ours.

## Design

### (A) Depth de-bowing — `gsfm.py` step 6

**Where.** Last stage of `gsfm.py`, after global averaging + BA (step 4) and ENU similarity
(step 5), so triangulated sparse 3D points and final poses both exist. Runs on MPS locally or
L4 via `--device`.

**Inputs per frame `i`:**
- `D_vggt[i]` — VGGT dense depth (from `vggt_run.py` → refactored `vggt_windows.py`),
  scale-ambiguous, bowed.
- Sparse anchors — the triangulated `points3D` visible in frame `i`, reprojected through the
  final pose to get `(u,v, z_sparse)` samples. These are metric (SfM scale, pinned to ENU by
  step 5) and sparse (hundreds–thousands of pixels), but **unbiased** where they exist.
- `conf_vggt[i]` — VGGT `world_points_conf`.

**The fit.** Work in **disparity** (inverse depth) because the 1%-of-range bow is
low-frequency and multiplicative-ish in depth, which linearizes cleanly in disparity. For the
set of pixels where a sparse anchor exists, solve a robust affine model

```
disp_metric(u,v)  ≈  a · disp_vggt(u,v)  +  b
   where disp = 1 / depth   (depth in metres; guard depth>0)
```

- `a` (scale) is fixed primarily by the SfM/geo anchors — it is what makes the corrected
  depth **metric**; it is not free to slide because the anchors are already ENU-scaled.
- `b` (shift) plus the single global `a` remove the **low-frequency component** of the error.
  A rank-1 affine in disparity cannot chase per-pixel noise (good — that is TSDF's job later),
  but it *does* flatten a smooth bow, because a bow is precisely a slowly-varying scale/offset
  drift across the frame. This is the reason affine-on-disparity is the right model class: it
  has exactly enough freedom to kill the bias and no more.
- **Robust**: IRLS / Huber (or RANSAC seed then Huber refine) on the anchor residuals, so a
  few bad triangulations or moving-object anchors do not tilt the fit.

**Optional 2nd-order term (guarded).** If a single global `(a,b)` leaves residual curvature
above gate, allow a low-order spatial ramp `b(u,v) = b0 + b1·u + b2·v` (a *plane* in
disparity, still 3 dof) — never a per-pixel field, which would defeat the point. Off by
default; enabled only when the wall-RMS gate fails with the affine-only fit.

**Outputs (contract-exact):**
- `depth/%04d.png` — 16-bit, **millimetres**, `0 = invalid`, metric after the affine.
  Compute `depth_metric = 1 / (a·disp_vggt + b)`, clamp invalid (non-finite, ≤0, or where
  `conf_vggt` below floor) to 0, write `round(depth_metric * 1000)` as uint16.
- `conf/%04d.png` — 8-bit confidence, `round(255 · normalize(conf_vggt))`, with anchor-dense
  regions boosted and extrapolated (anchor-sparse) regions attenuated so the trainer trusts
  de-bowed pixels near anchors more than pixels the affine only extrapolated to.
- `meta/frames.json` per-frame `depth affine (a,b)` — the fitted coefficients, verbatim per
  the contract field, so the correction is auditable and reversible.

**Why this beats "more frames."** `wall_nframes.py` shows the failure mode: if one view is
already thin but the cloud thickens as views accumulate, the error is **per-view bias**
(scale/pose), which averaging **cannot** remove. The bow is exactly such a bias. De-bowing
removes it *per frame before fusion*, so downstream TSDF/depth-loss then only has to average
down the residual zero-mean noise (`1/sqrt(views)`), which it can.

**Exact target (measured by the reused verifiers).** Corrected **wall RMS ≤ 0.15 m** vs the
**0.46 m baseline**, measured by `wall_metric.py` (RANSAC dominant *vertical* plane, reports
`thickness RMS` in cm and `p90 |dev|`) and cross-checked with `wall_nframes.py` (RMS vs frame
count against one fixed plane — post-de-bow the curve should be flat and thin from k=1, not
thickening). This ≤0.15 m is the same number the plan sets as the A1/gsfm exit gate.

```
gsfm.py step 6 (de-bow)
  ┌───────────── per frame i ─────────────┐
  D_vggt[i] ─┐
             ├─ pixels w/ sparse anchor ─→ robust affine  (a,b)  in DISPARITY
  points3D ──┘        (IRLS/Huber, a pinned by ENU scale)     │
  poses  ────────────── reproject anchors ────────────────────┘
             │
             ├─ depth_metric = 1/(a·disp_vggt + b) ─→ depth/%04d.png  (uint16 mm, 0=inv)
             ├─ conf reweight (anchor density)     ─→ conf/%04d.png   (uint8)
             └─ (a,b)                              ─→ meta/frames.json[i].depth_affine
  verify:  wall_metric.py  → thickness RMS ≤ 15 cm   (gate)
```

### (B) Depth-primary pose engine — `depthfirst`

A third value of the front-end `ENGINE` switch (`colmap-tuned | gsfm | depthfirst`), selected
when a sensor delivers dense metric depth. It writes the **same** `poses/` contract, so the
trainer/mesher never learn which engine ran (glossary: "Contract").

#### B.1 iPad ARKit — trust the poses

ARKit already fuses LiDAR depth + VIO into a metric, gravity-aligned pose track; re-deriving
it from RGB throws away the best signal we have. So:

1. Read the dual-bag iPad capture (ARKit pose + posed RGB-D). ARKit poses come in as the
   `.pose.jsonl` sidecar produced by `pose_bridge.py` (memory: *orin-bag-no-translation-fix*),
   which the pipeline already reads to give the mesher real translation.
2. Convert each posed RGB-D frame to the contract:
   - RGB → `images/`.
   - Pose → COLMAP `images.bin` (world→cam). Apply the `RX180` viewer-cam↔OpenCV-cam flip and
     `quat_to_R` exactly as `tsdf_fuse.py:23-33`, then `extrinsic = inv(T_wc)`
     (`tsdf_fuse.py:86-89`) — this is the one place the two engines *must* agree on
     convention or the splat renders mirrored (the "C-flip" class of bug from the extrinsic-cal
     memory).
   - ARKit metric depth → `depth/%04d.png` directly (already metric; still push it through the
     step-6 writer for uniform mm/invalid handling and to stamp a trivial `(a=1,b=0)` affine).
   - `meta/geo.json.scale_source = "arkit"`, `gps_sigma_m` from ARKit's own tracking-quality.
   - `meta/frames.json[i].pose_source = "arkit"`.
3. Camera intrinsics → `sparse/0/cameras.bin` from ARKit's intrinsics.
4. `points3D.bin` — seed from the ARKit/LiDAR depth backprojected + voxel-downsampled (gives
   LichtFeld's loader a real sparse cloud to init gaussians, not an empty file).

**Gate:** ARKit `trackingState == normal` for ≥ 95% of kept frames; frames in `limited`/
`notAvailable` are dropped (or, if inside a run, bridged and flagged low-conf). Reproject a
handful of `points3D` and require median reproj ≤ 1.5 px as a convention self-check (catches a
wrong `RX180`/quat sign immediately).

#### B.2 D455 `.bag` — frame-to-model colored ICP against a rolling TSDF

The D455 gives dense stereo depth but its onboard pose is weak, so here depth *is* the tracker:

1. **Init.** Gravity + gyro from the D455 IMU set the first pose's roll/pitch and bootstrap
   rotation between frames. The IMU is read over RAW HID on the rig (`d455_imu_hid.py`,
   memory: *orin-capture-node* — RSUSB crashes the Tegra USB controller, so HID is the only
   safe accel/gyro source). Gravity fixes 2 of 3 rotation dof from frame 0, so ICP starts near
   the basin of convergence instead of cold.
2. **Rolling TSDF model.** Maintain a live `ScalableTSDFVolume` exactly as `tsdf_fuse.py`
   builds it (same `voxel_length`, `sdf_trunc = voxel*trunc_mult`, `RGBDImage` construction,
   `depth_scale = 1/sc`). Reuse that math verbatim — do not re-derive.
3. **Track = frame-to-model colored ICP.** Register each incoming RGB-D frame to the *rendered*
   depth+color of the current TSDF model (Open3D `registration_colored_icp`), IMU-predicted
   pose as the initial guess. Frame-to-**model** (not frame-to-frame) is what suppresses drift,
   the same reason NSL-SLAM tracks against dense geometry rather than pairwise.
4. **Integrate** the accepted frame into the TSDF (updating the model for the next track), and
   append its pose to the track.
5. **SIFT relocalization — only on depth-degenerate frames.** When the current frame's depth
   is degenerate for ICP — too few valid pixels, planar/low-geometric-texture (ICP
   information matrix ill-conditioned), or ICP fitness below gate — fall back to sparse SIFT
   matching against recent keyframes to recover pose, then resume depth tracking. This is
   NSL-SLAM's "sparse correspondence for degenerate cases" transferred literally. Relocalized
   frames get `pose_source = "sift-reloc"`; normal frames `pose_source = "depth-icp"`.
6. **Lightweight BA / drift.** Pose-graph optimization over keyframes (loop edges where the
   ENU/GPS prior says two keyframes are co-located) closes the loop; this is the "lightweight
   BA for drift" of the NSL-SLAM front-end, kept cheap because depth already constrains most
   dof.

**Emit to contract:**
- `sparse/0/{cameras,images,points3D}.bin` — intrinsics from `/d455/depth/camera_info`
  (`ci.fx,fy,cx,cy,width,height` as `tsdf_fuse.py` reads them); poses from the ICP track;
  `points3D` sampled from the fused TSDF cloud.
- `depth/%04d.png`, `conf/%04d.png` — the D455 metric depth (mm, 0=invalid); confidence from
  stereo validity + ICP fitness of that frame. Still passed through the step-6 writer;
  affine `(a=1,b=0)` because D455 depth is already metric (de-bow is a **VGGT** correction,
  not a D455 one).
- `meta/geo.json.scale_source = "d455"`, `gps_sigma_m` from the ENU prior if `.srt` GPS is
  present, else `scale_source="none"` (relative-only supervision).
- `meta/frames.json[i]` — `timestamp`, `srt gps/baro` if present, `depth affine (1,0)`,
  `pose_source ∈ {depth-icp, sift-reloc}`.

```
depthfirst / D455 .bag
  IMU (HID) gravity+gyro ─→ init pose guess
        │
  RGB-D frame ─→ colored ICP  vs  rolling TSDF (tsdf_fuse math) ─→ pose
        │              │ fitness < gate  OR  depth degenerate
        │              └─→ SIFT reloc vs keyframes ─→ pose  (pose_source=sift-reloc)
        ├─ integrate frame into TSDF (update model)
        └─ append pose  (pose_source=depth-icp)
  keyframe pose-graph (GPS/ENU loop edges) ─→ drift BA
  → sparse/0/*.bin + depth/ + conf/ + meta/*   (contract)
```

#### How both engines feed LichtFeld's `depth_loss`

The contract's `depth/`+`conf/`+`meta/frames.json` is the whole interface. To train with
supervision, run LichtFeld with `--use-depth-loss --depth-loss-weight 2.0` (default weight;
`src/core/argument_parser.cpp:60-61`, `parameters.hpp:171`). Mode selection:
- **De-bowed VGGT or D455/ARKit metric depth** with `scale_source ∈ {gps,arkit,d455}` →
  `depth_loss_mode = ssi-depth` (metric-aware; the whole point of pinning scale upstream).
- **`scale_source = none`** (D455 `.bag` with no GPS, relative-only) → `ssi-disparity`, which
  is scale-shift invariant and therefore correct when we cannot assert metric scale.
The weight decays over training to the `kDepthLossFinalScale = 0.02f` floor
(`trainer.cpp:418`) — geometry-strong early, photometric-led late — which is the same
schedule the CoMe integration (`docs/20-references/come-integration.md`) tunes per-pixel via
confidence. **Gate before launch:** every kept camera must have a readable `depth/` entry,
because a depth-less anchored dataset makes the trainer *silently skip* depth loss
(`trainer.cpp:2455-2457`).

## Interfaces & contract touchpoints

**`poses/` contract fields (see `CONTRACT.md`):**
- **Writes** `depth/%04d.png` (16-bit mm, 0=invalid, metric after per-frame affine) — both
  integrations, via the step-6 writer.
- **Writes** `conf/%04d.png` (8-bit confidence).
- **Writes** `meta/frames.json` — per-frame `timestamp`, `srt gps/baro`, `depth affine (a,b)`,
  and **`pose_source`** (`arkit` | `depth-icp` | `sift-reloc`; `gsfm` sets its own for the
  de-bow-only path).
- **Writes** `meta/geo.json` — `scale_source` (`gps|arkit|d455|none`), `gps_sigma_m`,
  `enu_origin_llh`, `T_enu_from_model`.
- **Writes** `sparse/0/{cameras,images,points3D}.bin` (COLMAP binary; LichtFeld loader ingests
  directly) — the `depthfirst` engine only.

**LichtFeld flags / params driven:** `--use-depth-loss`, `--depth-loss-weight`
(`argument_parser.cpp:60-61`); `depth_loss_mode` = `ssi-depth` (metric) or `ssi-disparity`
(relative) (`parameters.hpp:172`). Consumes but does not modify the depth-loss kernel
(`src/training/kernels/depth_loss.cu`) and the loader's `load_depths` gate
(`training_setup.cpp:517-519`).

**Reused ARACHNID scripts (paths verified to exist):**
- `arachnid-ops/apps/engine/scripts/segment-align/tsdf_fuse.py` — TSDF math, `RX180`,
  `quat_to_R`, RGB-D/extrinsic construction, `depth_scale=1/sc`. Reused by `depthfirst` (rolling
  TSDF) and by the de-bow rationale (bias-before-average).
- `.../vggt_run.py` — VGGT-1B depth source that step 6 de-bows (refactored to
  `vggt_windows.py` per gsfm plan step 1).
- `.../wall_metric.py` — the ≤0.15 m acceptance metric (RANSAC vertical plane thickness RMS).
- `.../wall_nframes.py` — bias-vs-noise diagnostic proving de-bow removes a per-view bias.
- `.../colmap_pairs_geo.sh`, `.../colmap_geo_report.py` — GPS/ENU georef + ENU report reused
  for the `depthfirst` loop-edge priors and geo gate.

**Sibling design docs (by path):**
- `docs/20-references/glob3r-integration.md` — owns `gsfm.py` steps 1–5 (windowed VGGT,
  RoMa matching, tracks, GLOMAP+BA, ENU similarity); this doc is step **6** and must consume
  its `points3D`/poses and `meta/geo.json` scale.
- `docs/10-lichtfeld/training-losses-hookpoints.md` — the authoritative map of
  `use_depth_loss`/`depth_loss_mode`/weight-decay hookpoints; this doc supplies the *data* it
  hooks.
- `docs/20-references/come-integration.md` — confidence-weighted depth *scheduling* that
  consumes our `conf/` and the same weight-decay schedule.

## Risks & open questions

- **Anchor sparsity vs affine identifiability.** A frame with too few triangulated anchors
  cannot fit `(a,b)` robustly. Policy: require ≥ N anchors (N TBD, ~50) spread across the
  frame; below that, inherit `(a,b)` from the temporally-nearest well-anchored frame and drop
  `conf/` for that frame. Needs a real-flight sweep to set N.
- **Anchors and VGGT bow correlated?** If VGGT's bow also biases the very SfM points used as
  anchors (shared failure), the fit is optimistic. Mitigation: anchors come from
  *multi-view-triangulated* SfM points, not from VGGT depth, so the error sources are
  independent — but this must be confirmed with the mismatched-pair control style check.
- **`ssi-disparity` double-correction.** If we de-bow to metric and *also* let the trainer run
  `ssi-disparity`, the trainer's own scale-shift fit can re-absorb our metric scale. Rule
  (above): metric depth → `ssi-depth`; only `scale_source=none` uses `ssi-disparity`. Enforce
  in the `splat_all_v2` train-stage CLI emit, not by hand. This doc stops at contract
  `depth/`+`conf/`; do not graft flight-site / FLOW / engine-console launchers (viewer fence).
- **Colored ICP failure on texture-poor / geometry-poor scenes.** A blank wall is degenerate
  for *both* depth-ICP (planar) and SIFT (textureless). Such runs may simply not be
  depth-primary-able; the engine should detect sustained degeneracy and recommend
  `colmap-tuned`/`gsfm` instead of emitting a bad track.
- **ARKit `.pose.jsonl` availability.** B.1 assumes `pose_bridge.py` produced the sidecar;
  older iPad bags without it fall back to gsfm. Confirm the bridge runs in the current
  dual-bag capture path.
- **The 46→15 cm target is single-scene.** 0.46 m baseline / ≤0.15 m goal are from one
  building scan; de-bow must be validated across the flight set before the gate is trusted as
  a pipeline default.
- **D455 depth is already metric but noisy at range** (stereo error grows with range²); the
  `max_depth=150` clamp from `tsdf_fuse.py` and per-frame stereo-validity confidence must
  down-weight far pixels so they do not fight the de-bowed near geometry.

## Citations

LichtFeld fork (`~/dev/arachnid-lichtfeld`, branch `metal-port`) — re-verify before citing:
- `src/core/include/core/parameters.hpp:170-172` — `use_depth_loss`, `depth_loss_weight=2.0f`,
  `depth_loss_mode="ssi"` (`ssi|ssi-disparity|ssi-depth`).
- `src/core/parameters.cpp:349-350` — `depth_loss_mode` validation.
- `src/core/argument_parser.cpp:60-61` — `--use-depth-loss`, `--depth-loss-weight`.
- `src/training/training_setup.cpp:517-519` (and `:918-919`) — `load_depths = use_depth_loss &&
  depth_loss_weight > 0`.
- `src/training/kernels/depth_loss.cu`; decl `src/training/trainer.hpp:18` — depth-loss kernel.
- `src/training/trainer.cpp:418` — `kDepthLossFinalScale = 0.02f` (weight decay floor).
- `src/training/trainer.cpp:2317` — `depth_prior_from_mode(...)`.
- `src/training/trainer.cpp:2455-2457` — depth loss skipped (silent) if anchored dataset has no
  depth.
- `src/io/pipelined_image_loader.cpp:1291-1294` — depth quantized `round(v*65535)` in sidecar
  cache (distinct from our mm PNG).

Reused ARACHNID scripts (paths verified 2026-08-24):
- `arachnid-ops/apps/engine/scripts/segment-align/tsdf_fuse.py` — `RX180`/`quat_to_R`
  (`:23-33`), extrinsic build (`:86-89`), TSDF/RGB-D construction, `depth_scale=1/sc`,
  `max_depth=150`.
- `.../vggt_run.py` — `facebook/VGGT-1B` MPS depth + `world_points_conf`.
- `.../wall_metric.py` — RANSAC vertical-plane thickness RMS / p90 (acceptance metric).
- `.../wall_nframes.py` — per-view-bias vs per-pixel-noise diagnostic.
- `.../colmap_pairs_geo.sh`, `.../colmap_geo_report.py` — GPS/ENU georef + report.

References & prior art:
- NSL-SLAM — arXiv 2607.24495 (CONTRACT.md reference summary #2).
- Program plan — `~/.claude/plans/we-are-having-so-snoopy-alpaca.md` (gsfm step 6 lines
  233-236; A3 depth-primary lines 247-250; output contract lines 195-205).
- Memory: `orin-bag-no-translation-fix.md` (`pose_bridge.py`/`make_pose_track.py`
  `.pose.jsonl` sidecar); `orin-capture-node.md` (`d455_imu_hid.py`, RAW-HID IMU, RSUSB
  Tegra-crash); `extrinsic-calibration.md` (the C-flip convention hazard);
  `dual-bag-pipeline-handoff.md` (iPad ARKit + D455 capture paths).

Sibling docs (this corpus): `docs/20-references/glob3r-integration.md`,
`docs/10-lichtfeld/training-losses-hookpoints.md`, `docs/20-references/come-integration.md`,
`docs/00-overview/pipeline-and-gates.md`.
