# PRISM-VO — integration (photometric pose polish + metric anchoring)

Wire PRISM-VO's two load-bearing ideas — **metric-scale anchoring** and **photometric
pose refinement** — into the ARACHNID front-end and (later) the trainer, substituting our
GPS/ARKit/D455 anchors for the plenoptic camera we do not own. **Product handoff is the
`poses/` contract** (sparse COLMAP + depth/conf + meta) consumed by LichtFeld and the
mesher — not `make_splat_sample.py`, not a `:8797` console fixture, and not arachnid-flight
(see Viewer fence in `CONTRACT.md`).

## Purpose

Two of the three measured root causes of "video splats keep failing" are pose problems that
survive the front-end: COLMAP orbit reconstructions drift in **gauge and scale** (GPS/ENU
alignment only holds to 2.4–4.3 m median), and even a clean sparse model carries a
low-frequency pose error the trainer then bakes into a bowed splat. PRISM-VO attacks exactly
these — it does photometric sliding-window bundle adjustment that jointly optimizes poses and
inverse depth and recovers **metric scale** without a complex init (see
`docs/20-references/prism-vo-approach.md`). It gets scale from single plenoptic images plus
temporal multi-view constraints. **We have no plenoptic camera.** This doc specifies how to
keep PRISM-VO's benefit while replacing its scale source with the anchors we already log:
`.srt` GPS/baro, iPad ARKit poses, and D455 depth.

This splits cleanly into two deliverables:

- **(A) Metric anchoring — ships now.** Soft-constrained bundle adjustment that pins gauge and
  scale to physical anchors, run as a post-BA pass inside the `gsfm.py` front-end (step 4).
- **(B) Photometric pose polish.** A direct/photometric refine of per-camera SE(3). The
  **now** version is a Python pre-train pass; the **future** version (deferred with the Metal
  port) moves the same optimization *inside* the trainer's photometric loss and needs a
  camera-pose gradient path that does not exist in LichtFeld today.

## Current state

### PRISM-VO (the reference)

- Source: https://prism-vo.github.io. Photometric **plenoptic** bundle adjustment; joint
  optimization of camera poses + inverse depth over a **sliding window**; geometric depth from
  single focused-plenoptic images fused with temporal multi-view constraints yields
  drift-resilient tracking at **metric scale**, resolving monocular scale ambiguity with no
  complex initialization.
- Input: focused-plenoptic image sequences. Output: metric poses + inverse-depth.
- **Code release not mentioned** (verified in `CONTRACT.md` reference summary #3). We
  reproduce the *idea* — photometric BA + a metric anchor — not any released code.

### LichtFeld (the trainer we ship — verified against the fork `~/dev/arachnid-lichtfeld`, branch `metal-port`)

The trainer optimizes Gaussians against fixed cameras. It **cannot refine camera pose today**:

- `Camera` stores extrinsics as fixed tensors exposed only through `const` getters —
  `world_view_transform()`, `cam_position()`, `R()`, `T()` (`src/core/include/core/camera.hpp:116–132`).
  They are constructed once from `R`/`T` (`camera.hpp:29–45`) and never registered with an
  optimizer.
- The CLI exposes **no** pose / extrinsic / camera-learning-rate / bundle-adjust flag
  (`grep -niE "pose|extrinsic|camera.?lr|bundle" src/core/argument_parser.cpp` → no matches).
- The only per-camera *trainable* quantity is **appearance**, not geometry: the PPISP
  controller pool holds per-camera image-signal-processing MLP weights with their own
  `backward` + Adam updates (`src/training/components/ppisp_controller_pool.cu:350–427`,
  header `ppisp_controller_pool.hpp:25–56`). Camera-space gradients that appear in the
  rasterizer backward (`.../fastgs/rasterization/include/kernels_backward.cuh:306`) are the
  gradient of **Gaussian means** in camera space, not a gradient w.r.t. the pose itself.

What *does* exist and we build on: **depth supervision.** `use_depth_loss`,
`depth_loss_weight` (default `2.0`, decays), and `depth_loss_mode` (`ssi` | `ssi-disparity` |
`ssi-depth`) are real parameters (`src/core/include/core/parameters.hpp:170–172`; CLI
`src/core/argument_parser.cpp:60–62, 439–441`). Photometric pose polish (B, future) rides the
same loss machinery whose outer loop lives at `src/training/trainer.cpp` (8493-line
`trainer.cpp`; strategy registry `src/training/strategies/strategy_factory.cpp:31`, default
`mrnf` at `src/core/include/core/parameters.hpp:159`).

### ARACHNID anchors we already have

- **`.srt` GPS + baro** per frame — but the baro is not scale truth (see the caveat below).
- **iPad ARKit poses** — gravity-aligned, metric, ~cm-scale drift; the extrinsic that ties
  the D455 to ARKit is solved by the in-app dual-gravity wizard and the ICP `extrinsic.json`
  (memory `extrinsic-calibration.md`).
- **D455 depth** — metric where the depth-primary path applies (NSL-SLAM path, see
  `docs/20-references/nsl-slam-integration.md`).

## What we take / change

| PRISM-VO element | What we do |
|---|---|
| Photometric sliding-window BA | **Take the objective, drop the plenoptic front-end.** Photometric residual over posed frames; sliding window becomes "all frames, anchor-regularized" for the offline case. |
| Metric scale from plenoptic depth | **Replace with anchors.** GPS (σ≈3 m) / baro (σ≈1.5 m) / ARKit (σ≈3 cm position, 0.5° rotation) / gravity prior hold gauge and scale. **Ships now** in `ba_priors.py`. |
| Joint pose + inverse-depth optimization in the window | **Now**: keep them separate — anchoring refines poses (A), depth de-bowing (NSL-SLAM idea) handles inverse depth in `gsfm.py` step 6. **Future**: couple them in-studio once the camera-Jacobian path exists. |
| Runs online (VO) | We run it **offline** as a front-end refine. Online VO is out of scope. |

Deliberately **not** doing now: no in-trainer pose optimization (no gradient path — see
`docs/00-overview/FUTURE-metal-port.md`); no plenoptic decoding; no online sliding-window VO.

## Design

### (A) Metric anchoring — `ba_priors.py`, the `gsfm.py` step-4 post-BA pass (ships now)

This is where PRISM-VO's metric-scale idea actually lands. It runs **after** GLOMAP's global
averaging + BA and **before** the ENU similarity, inside the Glob3r-style front-end
(`docs/20-references/glob3r-integration.md`, `gsfm.py` step 4). GLOMAP has no prior hook, so
we add a `pyceres` pass that re-optimizes the same reprojection problem plus soft anchor
terms.

```
gsfm.py step 4:  GLOMAP global BA (ceres/CPU)
                       │  cameras + points3D + tracks
                       ▼
                 ba_priors.py  (pyceres)
                   residuals:
                     • reprojection   (Huber, from tracks)        ── geometry
                     • GPS position    σ≈3.0 m   per anchored cam  ── scale + gauge
                     • baro height     σ≈1.5 m   (temp-corrected!) ── vertical scale
                     • ARKit pose      σ≈3 cm / 0.5°  where present ── tight gauge
                     • gravity         soft, on world-up axis      ── roll/pitch gauge
                       │  refined extrinsics (scale + gauge locked)
                       ▼
                 step 5: ENU similarity (Umeyama) → meta/geo.json
```

**Residual construction.**

- *Reprojection*: standard, seeded from the GLOMAP tracks/observations (kept in the pycolmap
  DB), robustified with a Huber kernel so a few bad tracks don't fight the anchors.
- *GPS*: for each frame with an `.srt` fix, a 3-DOF residual on the camera center in ENU,
  weighted `1/σ²`, σ≈3 m. This is the primary scale + horizontal-gauge anchor.
- *Baro*: a 1-DOF residual on camera height, σ≈1.5 m — **but only after temperature
  correction** (see caveat). Baro gives vertical scale that GPS altitude is too noisy to pin.
- *ARKit*: where an ARKit track exists (iPad captures), a full 6-DOF pose residual, σ≈3 cm /
  0.5°. This is much tighter than GPS and effectively fixes the gauge; GPS/baro then only
  guard scale on the long orbit legs ARKit doesn't cover.
- *Gravity*: a soft prior aligning the reconstructed world-up with measured gravity (ARKit
  gravity vector, or the D455 HID accelerometer specific-force from
  `extrinsic-calibration.md`). Cheap insurance against a rolled/tilted gauge on pure-orbit
  captures with weak vertical relief.

**Sigma discipline.** The σ's are the contract, not decoration. GPS σ inflates per-frame with
reported HDOP; the baro σ **inflates with leg relief** (a leg with large Δh inherits a larger
residual systematic — open item, below). ARKit σ stays tight only while its track is
internally consistent; on ARKit relocalization jumps we drop the frame's ARKit term and fall
back to GPS.

**Gauge/scale is the whole point.** On a long orbit the free-gauge BA can slide the whole
model in position, orientation, and *scale* while keeping reprojection near-optimal — that is
exactly the 2.4–4.3 m ENU miss. The anchor terms remove those degrees of freedom directly in
the cost, so the subsequent Umeyama fit (step 5) has almost nothing left to correct and the
ENU-drift gate is met by construction rather than by a post-hoc rescale.

#### The DJI `.srt` baro caveat (do NOT skip)

The DJI SRT `BAROMETER` field **under-reads true height change by ~6% in Miami summer** and
cannot be used as raw vertical scale truth (memory `dji-baro-temp-scale.md`, diagnosed
2026-08-22 on `DJI_0010`). Three measured failure modes:

1. **Temperature scale error** — warm air stretches the pressure column; baro under-reads Δh
   by `T_v / 288.15` (≈ ×1.058 night to ×1.076 day in Miami August). Verified against three
   independent COLMAP configs agreeing to 0.5% — the model was right, the baro was wrong.
2. **Fused-altitude lag** — SRT altitude lags true motion 2–4 s at every rate change.
3. **Touchdown re-zero** — trailing `baro==0.0` rows after landing are fiction.

Mitigation is already implemented and this pass **must** consume its output, not raw SRT:

- `srt_priors.py --temp-c/--dewpoint-c/--pressure-hpa` scales baro by `T_v/288.15`, records
  `baro_temp_scale` in `meta/geo.json`, and strips the landed tail (`landed_tail()`).
- `ba_priors.py` reads the **corrected** baro height and the `baro_temp_scale` flag from
  `meta/geo.json`; it must **never double-correct** (if `baro_temp_scale` is present the value
  is already scaled) and must **drop the landed tail** before adding any height residual.
- Compound flight verified end-to-end: uncorrected slope 1.049 (disagree) → corrected
  (28 °C / dp 25) 0.992 (agree). The pipeline knobs `BARO_TEMP_C` / `BARO_DEWPOINT_C` in
  `splat_all_v2.sh` must be set (or `srt_priors.py` re-run) or the height residual is wrong.
- Never key sync/weather off SRT datetimes — the M210 RTC is provably wrong.

Practical rule for this pass: **GPS anchors scale, temperature-corrected baro sharpens the
vertical, ARKit (when present) overrides both.** If baro correction inputs are missing, set
the baro σ to ∞ (disable the height term) rather than trust raw SRT — a missing anchor is
safer than a 6% biased one.

### (B) Photometric pose polish

#### NOW — Python pre-train direct/photometric refine (ships without the Metal port)

Between the front-end and the trainer, a standalone pass refines each camera's SE(3) by
direct photometric alignment, with the **gauge held by the same anchor terms** as (A) so the
refinement cannot slide scale:

```
poses/sparse/0  ─▶  pose_polish.py  ─▶  poses/sparse/0  (refined extrinsics, same layout)
   images/                │
   depth/ conf/           │  per-camera SE(3) δ, decaying lr
   meta/frames.json       │  photometric residual (ref↔neighbor warp via depth)
                          │  + anchor regularizer (GPS/baro/ARKit/gravity, same σ's as A)
```

- **Objective**: for each frame, warp a set of covisible neighbor frames into it using the
  current depth (`depth/%04d.png`, metric after affine) and relative pose, and minimize a
  robust photometric residual (masked by `conf/` and by the sky/ego masks). Optimize a
  per-camera SE(3) delta `δ ∈ se(3)`, left-composed onto the front-end extrinsic.
- **Gauge lock**: add the (A) anchor residuals to the per-frame cost with the same σ's, so
  the free 7-DOF similarity gauge (and scale in particular) stays pinned. This is the direct
  substitute for the metric constraint PRISM-VO gets from the plenoptic depth.
- **Schedule**: freeze poses for a short warm-up, then decaying lr; converge to sub-pixel
  reprojection. Offline, so we can afford several passes over all frames rather than a strict
  sliding window.
- **Reuse**: depth comes from the front-end (VGGT windows / de-bowing, `vggt_run.py` at
  `orin-drone/recon/vggt_run.py`); the warp + robust-loss math and the Huber/anchor terms are
  shared with `ba_priors.py` (A), so (B) is largely (A)'s residuals plus a photometric term.

**What gets written back.** Refined **extrinsics only**, in place, to
`poses/sparse/0/{cameras,images,points3D}.bin` — the exact `poses/` contract layout, so the
LichtFeld loader ingests it directly and neither the trainer nor the mesher knows a polish
happened. That contract write **is** the stage exit; there is no fixture/console handoff.
Intrinsics and points3D are untouched (points may be re-triangulated by a later front-end
pass, out of scope here). `meta/frames.json` gets a `pose_source` bump to record that the
polish ran (e.g. `gsfm+polish`).

**The gate.** Polish is accepted only if it **improves mean reprojection error** on the held
tracks **without** pushing ENU drift past the contract bound: **reproj must not increase, and
ENU median must stay ≤ 4 m** (the `poses/` contract gate). If reproj improves but ENU drift
grows > 4 m, the polish has traded a real anchor for photometric overfit — **reject and keep
the pre-polish extrinsics**. Wire this as a `.done`-flag gate in `splat_all_v2.sh` exactly
like the other stage gates (`docs/00-overview/pipeline-and-gates.md`).

#### FUTURE — in-studio per-camera SE(3) deltas (deferred with the Metal port)

The PRISM-VO-faithful version couples pose refinement to the **training** photometric loss:
per-camera SE(3) deltas optimized jointly with the Gaussians, frozen for ~1k iters then a
decaying lr, gauge again held by the GPS/ARKit prior terms so scale cannot slide (plan
`~/.claude/plans/we-are-having-so-snoopy-alpaca.md`, workstream **A2**).

**This is deferred because the fork cannot do it today.** As verified above, LichtFeld's
cameras are fixed `const` extrinsics with no optimizer registration and no CLI hook, and the
rasterizer backward produces gradients of Gaussian means in camera space — **not** a gradient
w.r.t. the camera pose. Making A2 real requires a new **camera-pose backward path** (∂loss/∂pose
through the projection), which is an explicit line item on the Metal port's interface contract
(`docs/00-overview/FUTURE-metal-port.md`). Until that lands, the NOW Python pre-train refine
is the sanctioned fallback (the plan names it as the A2 fallback verbatim), and the CUDA-on-L4
trainer we ship becomes the parity oracle the future in-studio path is checked against.

## Interfaces & contract touchpoints

**Reads (from the `poses/` contract):**
- `sparse/0/{cameras,images,points3D}.bin` — extrinsics + tracks to refine (both A and B).
- `depth/%04d.png`, `conf/%04d.png` — metric depth + confidence for the photometric warp (B).
- `meta/geo.json` — `enu_origin_llh`, `scale_source` (`gps|arkit|d455|none`), `gps_sigma_m`,
  and the `baro_temp_scale` flag (drives which anchor terms are active and prevents
  double-correction).
- `meta/frames.json` — per-frame `timestamp`, `srt gps/baro`, `pose_source`, depth affine
  `(a,b)`.

**Writes:**
- `sparse/0/{cameras,images,points3D}.bin` — refined **extrinsics** in place (A and B).
- `meta/frames.json` — `pose_source` updated to reflect the anchoring/polish stages.
- `meta/geo.json` — anchoring may tighten `T_enu_from_model`; the ENU-similarity step (5)
  still owns the final write.

**LichtFeld touchpoints:** none required for A or B-now — output is plain COLMAP binary the
existing loader ingests (loader registry `src/io/loader_service.cpp`; depth supervision
already available via `--use-depth-loss` / `--depth-loss-weight` /
`src/core/include/core/parameters.hpp:170–172`). **B-future** requires the new camera-pose
backward path (not present; deferred to `docs/00-overview/FUTURE-metal-port.md`).

**Front-end touchpoints:** A is `gsfm.py` **step 4** (`ba_priors.py`, post-GLOMAP,
pre-Umeyama); B-now is a new `pose_polish.py` stage between the front-end and the trainer.
Both feed the same `poses/` layout consumed by `docs/20-references/glob3r-integration.md`.
Downstream product path: trainer + mesher read `poses/`; optional inspection uses the
**stripped viewer** (point-cloud/splat + THERMAL toggle only — `CONTRACT.md`). Host `:8797`
only as a local file server for that viewer + artifacts. Do **not** treat
`make_splat_sample.py` / CDR-mcap / arachnid-flight FLOW rails as the handoff.

**Existing ARACHNID scripts reused (cite; do not reinvent):**
- `orin-drone/recon/vggt_run.py` — VGGT depth feeding the photometric warp (present in tree).
- `arachnid-ops/apps/engine/scripts/segment-align/make_splat_sample.py` — **prior-art fixture
  glue only** (fake-orbit / CDR-mcap). **Not** the long-term viewer contract; the stripped
  viewer loads real `poses/` + trained splat/mesh (PLY/SOG/SPZ) and optional thermal
  appearance (`CONTRACT.md` Viewer fence).
- `srt_priors.py` — baro temperature correction + landed-tail strip; `ba_priors.py` consumes
  its `meta/geo.json` output (memory `dji-baro-temp-scale.md`).
- `xt2_scan_mcap.py` (Umeyama ENU similarity) and `colmap_pairs_geo.sh` (GPS-nearest pairs) —
  referenced by `CONTRACT.md` and the program plan as the georef/anchor prior art; **not
  present in the locally-synced working tree** (live under `arachnid-ops/apps/engine`, which
  is not in this checkout — likely on the L4). Treat as the reuse target for step 5 and
  pairing, to be pulled from the engine repo at build time.

## Risks & open questions

- **Baro σ vs relief (open, from `dji-baro-temp-scale.md`).** The baro prior σ should inflate
  with per-leg relief; a flat σ≈1.5 m under-weights a high-relief leg's systematic. Until the
  relief-aware σ ships, prefer GPS+ARKit for scale and keep baro as a soft vertical nudge.
- **GLOMAP has no prior hook.** The whole reason `ba_priors.py` is a *separate* pyceres pass;
  risk is the re-optimization diverging from GLOMAP's solution — mitigate by seeding from
  GLOMAP output and Huber-robustifying reprojection so anchors can't be overpowered by outliers.
- **ARKit relocalization jumps.** A single bad ARKit pose with σ≈3 cm would yank the gauge.
  Gate ARKit terms on track continuity; drop the term (fall back to GPS) across relocalization
  discontinuities.
- **Photometric polish overfit (B).** Direct alignment can improve reprojection while walking
  the gauge — this is precisely why the accept gate is *reproj-down AND ENU ≤ 4 m*, not reproj
  alone. Reject and revert otherwise.
- **Depth quality feeds pose (B).** The photometric warp trusts `depth/`; a bowed depth
  biases the pose delta. Order matters: run NSL-SLAM depth de-bowing (`gsfm.py` step 6) before
  polish, and confidence-mask the warp.
- **Scale ambiguity when `scale_source: none`.** With no GPS/ARKit/D455, there is no metric
  anchor and neither A nor B can recover true scale — anchoring degrades to gauge-only
  (gravity + reprojection). This is expected; `meta/geo.json` records `scale_source: none` and
  the absolute terms are disabled.
- **B-future is gated on the Metal port.** The camera-Jacobian backward path is unbuilt; if
  the port slips, B stays the Python pre-train pass indefinitely. That is an accepted fallback,
  not a blocker for shipping the pipeline.

## Citations

- `CONTRACT.md` — output contract, glossary, reference summary #3 (PRISM-VO), LichtFeld anchors.
- `docs/20-references/prism-vo-approach.md` — the paper's method (companion doc).
- `docs/20-references/glob3r-integration.md` — `gsfm.py` stages; A is step 4, B follows.
- `docs/20-references/nsl-slam-integration.md` — depth de-bowing that precedes B.
- `docs/00-overview/FUTURE-metal-port.md` — B-future / camera-Jacobian backward path (deferred).
- `docs/00-overview/pipeline-and-gates.md` — `.done`-flag gates the polish gate mirrors.
- Fork `~/dev/arachnid-lichtfeld` (branch `metal-port`), verified 2026-08-24:
  - `src/core/include/core/camera.hpp:29–45, 116–132` — fixed `const` extrinsics, no optimizer.
  - `src/core/argument_parser.cpp` — no pose/extrinsic/camera-lr/bundle flag (grep, no matches);
    depth-loss flags at `:60–62, 439–441`.
  - `src/core/include/core/parameters.hpp:159, 170–172` — default `mrnf`; `use_depth_loss` /
    `depth_loss_weight`=2.0 / `depth_loss_mode`.
  - `src/training/components/ppisp_controller_pool.cu:350–427`, `ppisp_controller_pool.hpp:25–56`
    — per-camera **appearance** MLP gradients (not pose).
  - `src/training/rasterization/fastgs/rasterization/include/kernels_backward.cuh:306` —
    Gaussian-mean camera-space gradient (not a pose gradient).
  - `src/training/trainer.cpp` (8493 lines); `src/training/strategies/strategy_factory.cpp:31`.
- `orin-drone/recon/vggt_run.py` — VGGT depth for the photometric warp (reused).
- `arachnid-ops/apps/engine/scripts/segment-align/make_splat_sample.py` — prior-art fixture
  glue only; not the product handoff (`CONTRACT.md` Viewer fence).
- Memory `dji-baro-temp-scale.md` — the ~6% Miami-summer baro under-read, `srt_priors.py`
  correction, `BARO_TEMP_C`/`BARO_DEWPOINT_C` knobs, verified compound numbers.
- Memory `extrinsic-calibration.md` — D455↔ARKit extrinsic + gravity vector for the gravity prior.
- `~/.claude/plans/we-are-having-so-snoopy-alpaca.md` — workstream A1 step 4 (`ba_priors.py`,
  σ values) and A2 (in-studio pose polish + Python-pre-train fallback).
