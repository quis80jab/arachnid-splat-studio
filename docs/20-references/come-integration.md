# CoMe — integration (confidence supervision + per-gaussian accumulators)

## Title

The depth-supervision bridge and the confidence machinery: how our `depth/`+`conf/`+
`meta/frames.json` sidecars drive LichtFeld's real `depth_loss`/normal losses under a
CoMe-style schedule, how per-gaussian confidence accumulators are computed during training on
the L4 and exported to the mesher, and how we pick FMT vs TSDF per scene.

## Purpose

Splats from ARACHNID video fail on geometry, not looks: VGGT-1B depth has ~1%-of-range
intra-frame error (46 cm wall RMS, bowed surfaces) and more frames do not fix it (see
`CONTRACT.md` root causes). CoMe's contribution is a **confidence framework** — rendering
quality arbitrates, per-region, between photometric and geometric supervision, backed by
auxiliary color-variance and normal-variance losses. We do not re-implement CoMe; we map its
two usable ideas onto machinery LichtFeld already ships: (1) confidence-weighted, scheduled
depth supervision through the existing `depth_loss` path, and (2) per-gaussian statistics
that both stabilise training and, crucially, become the **same confidence signal the mesher
consumes** so meshing is not blind to which gaussians are trustworthy. This is the bridge
between the trainer (LichtFeld CUDA on the L4) and the meshing stage
(`docs/30-pipeline/meshing-pipeline.md`).

## Current state

CoMe (github.com/r4dl/CoMe, ECCV 2026): confidence-based mesh extraction from 3DGS.
Confidence derived from rendering quality dynamically balances photometric vs geometric
losses (high-confidence regions emphasise geometry, low-confidence rely on photometric).
Auxiliary **color-variance** (`lambda_variance`) and **normal-variance**
(`lambda_normal_variance`) losses, activated ~iter 15k. **Fast Marching Tetrahedra (FMT)**
for unbounded scenes; TSDF for synthetic/bounded. PyTorch + CUDA 12.1, decoupled-fused-ssim,
tetra-triangulation. Entry points: `train.py`, `extract_mesh_tsdf.py`, `extract_mesh_tets.py`,
`arguments/__init__.py`. Code released; we treat it as a design reference, not a dependency —
the trainer stays LichtFeld.

What LichtFeld already gives us (verified against the fork, branch `metal-port`):

- **Depth supervision exists and is anchored + scheduled.** Params live in
  `src/core/include/core/parameters.hpp:170-172`: `use_depth_loss=false`,
  `depth_loss_weight=2.0f`, `depth_loss_mode="ssi"` (values `ssi` | `ssi-disparity` |
  `ssi-depth`, enum `DepthPriorType{Auto,Disparity,Depth}` at
  `src/training/kernels/depth_loss.hpp:12-16`). The loss is **scale-and-shift-invariant on
  inverse depth**, alpha-weighted Geman-McClure plus a gradient-alignment term, with a
  quantizer half-step corridor (`src/training/kernels/depth_loss.hpp:115-125`). The kernel
  `launch_depth_loss(...)` already accepts a **`const float* pixel_weight`** last argument
  (`src/training/kernels/depth_loss.hpp:126-141`).
- **Depth weight already decays over training.** In the depth block
  (`src/training/trainer.cpp:6385-6510`): `depth_weight_now = depth_loss_weight *
  pow(kDepthLossFinalScale, depth_progress)` with `kDepthLossFinalScale=0.02f`
  (`src/training/trainer.cpp:418`), `kDepthLossGradientTermWeight=1.0f`
  (`:419`) — i.e. exponential decay to 2% of the starting weight by the last iteration.
- **Per-camera affine anchor.** `struct DepthAnchor{valid,model,scale,shift,floor,corr,...}`
  (`src/training/kernels/depth_loss.hpp:57-67`), fitted at startup from sparse COLMAP/init
  points by `fit_depth_anchor(...)` (`:74-88`); stored per camera in `depth_anchors_` and
  looked up by `cam->uid()` in the loss block (`src/training/trainer.cpp:6472-6476`). It
  keeps the target depth absolute and multi-view consistent instead of chasing the render.
- **A per-pixel weight already flows into the loss** — the ROI weight map
  (`roi_weight_map_`, `src/training/trainer.hpp:785`; built by `launch_roi_weight_map`,
  `src/training/trainer.cpp:6067`; passed as `depth_pixel_weight` at
  `src/training/trainer.cpp:6489`). **`pixel_weight` exists on the kernel today; no
  `src/io` loader reads a `conf/` folder yet** (verified 2026-08-24) — so plugging
  `conf/%04d.png` into that slot is new front-end/loader wiring, not automatic.
- **Normal supervision.** `parameters.hpp:174-179`: `use_normal_loss=false`,
  `normal_loss_weight=0.05f`, `normal_consistency_weight=0.05f`, `normal_flatten_weight=1.0f`,
  `normal_loss_space`. Activated at `normal_start_iter = kNormalSupervisionStartFraction *
  total_iters` with `kNormalSupervisionStartFraction=0.2f`
  (`src/training/trainer.cpp:423,5787-5791`); `launch_normal_loss` at
  `src/training/trainer.cpp:6599`.
- **Control hooks exist.** `enum class ControlHook{TrainingStart, IterationStart,
  PreOptimizerStep, PostStep, TrainingEnd}` and
  `struct HookContext{int iteration; float loss; std::size_t num_gaussians; bool
  is_refining; Trainer* trainer;}` with `ControlBoundary::{register_callback,notify}`
  (`src/core/event_bridge/control_boundary.hpp:19-49`). The trainer fires them:
  IterationStart `src/training/trainer.cpp:5548`, PreOptimizerStep `:7262`, PostStep `:7441`,
  TrainingStart `:7623`, TrainingEnd `:8144-8145`. They are exposed to Python (nanobind) as
  `lichtfeld.on_iteration_start / on_pre_optimizer_step / on_post_step / on_training_start /
  on_training_end` (`src/python/lfs/module.cpp:409-413`; stub
  `src/python/stubs/lichtfeld/__init__.pyi:593`).
- **Per-gaussian running buffers already exist as a precedent.** MRNF (default strategy)
  keeps `_refine_weight_max`, `_vis_count`, `_edge_score_sum`, `_edge_sample_count`
  (`src/training/strategies/mrnf.hpp:134-141`), filled by
  `accumulate_edge_sample(iter, render_output)` (`:106`), reset by `reset_edge_accumulator()`
  (`:109`), and carried through densification by `compact_splats(keep_mask)` (`:101`) /
  `fill_free_slots_with_data(...)` (`:116`). This is exactly the shape our new accumulators
  take.
- **Arbitrary per-gaussian floats can be exported.** `struct PlyAttributeBlock{Tensor values;
  std::vector<std::string> names;}` (`src/io/include/io/exporter.hpp:32-41`) appended via
  `PlySaveOptions::extra_attributes` to `save_ply(...)`
  (`src/io/include/io/exporter.hpp:44-58`); `get_ply_attribute_names(...)` enumerates them.
  `SplatData::get_opacity()` returns `sigmoid(opacity_raw)`
  (`src/core/include/core/splat_data.hpp:234`).

## What we take / change

Take from CoMe: the **scheduling idea** (geometry strong early, decayed late; per-pixel
confidence arbitrates locally), the **color-variance + normal-variance accumulators** as a
per-gaussian trust signal, and the **FMT-vs-TSDF selection rule**. Skip everything else: no
CoMe codebase, no CoMe trainer, no PyTorch. Reason: LichtFeld's `depth_loss` is already SSI
on inverse depth with a per-pixel weight slot and an exponential decay — CoMe's core loss
shape is already present, so integration is loader + policy + a scheduling hook, not new
kernels.

Three concrete changes, all CUDA-on-L4 (the Metal port is deferred — see
`docs/00-overview/FUTURE-metal-port.md`; the accumulator math specified here becomes that
port's parity oracle):

1. **Loader + policy** feeds `conf/` into the existing `pixel_weight` slot and applies the
   `meta/frames.json` affine + `scale_source` policy to choose the depth mode.
2. **A scheduling ControlHook** (`on_iteration_start`) rewrites `depth_loss_weight` and the
   normal weights per our schedule, replacing reliance on the built-in fixed exponential when
   a scene needs a different crossover.
3. **Per-gaussian accumulators** (color-variance, normal-variance, depth-consistency) added
   next to MRNF's edge buffers, exported as extra PLY columns for the mesher.

We deliberately do **not** re-derive CoMe's confidence-from-rendering-quality network. Our
confidence is the closed-form `f(opacity, color_var, normal_var, depth_consistency)` the plan
already specifies (`~/.claude/plans/we-are-having-so-snoopy-alpaca.md:263-268`), computed from
running accumulators — cheaper, and it survives densification.

**Do NOT:** graft this unit into `https://arachnid-flight.vercel.app`, the engine FLOW rail,
maps/OSM, telemetry chrome, bag/S3, INSPECT PiP, `local-server.mjs` `/api/studio/*` job APIs,
or Ops v2 (`CONTRACT.md` Viewer fence). Confidence scheduling + accumulators + FMT/TSDF
selection end at the trainer/mesher and the confidence-tagged PLY. Optional human inspection
of that PLY/mesh is the **stripped point-cloud / splat Viewer** plus THERMAL appearance
toggle only — cite `orin-drone/flight-ui-static/static/scan-viewer.js` /
`__arachnidSetThermal` as source; do not wire the flight product.

## Design

### Part 1 — Depth-supervision bridge

**Loader.** The dataset loader (which already discovers per-camera depth via
`cam->has_depth()` / `cam->load_and_get_depth(resize_factor, max_width)`,
`src/training/trainer.cpp:6395-6400`) is extended to pick up the three sibling paths of the
`poses/` contract: `depth/%04d.png` (16-bit mm, `0=invalid`), `conf/%04d.png` (8-bit), and
`meta/frames.json` (per-frame `timestamp`, srt gps/baro, **depth affine `(a,b)`**,
`pose_source`). Wiring:

```
per frame f:
  depth_mm   = imread16(depth/f.png)              # 0 = invalid
  conf8      = imread8 (conf/f.png)               # 0..255
  a, b       = frames.json[f].depth_affine        # relative -> metric
  # contract: depth PNG is "metric after per-frame affine"
  target_depth = where(depth_mm==0, 0, a*depth_mm + b)   # metric mm, 0 kept invalid
  pixel_weight = conf8 / 255.0                    # -> launch_depth_loss(pixel_weight=...)
```

`target_depth` lands where LichtFeld already expects it (`target_depth` /
`pipelined_depth_`, `src/training/trainer.hpp:676`; consumed at
`src/training/trainer.cpp:6393-6412`). `pixel_weight` replaces the ROI weight at the
`launch_depth_loss` call site (`src/training/trainer.cpp:6489-6503`) — this **is** CoMe's
"per-pixel confidence arbitrates locally": low-confidence pixels contribute little geometric
gradient, so photometric supervision dominates there for free.

**`scale_source` policy** (from `meta/geo.json.scale_source ∈ {gps,arkit,d455,none}`) selects
`depth_loss_mode`:

| `scale_source` | Absolute scale trustworthy? | `depth_loss_mode` | Anchor behaviour |
|---|---|---|---|
| `d455` / `arkit` | yes (metric sensor) | `ssi-depth` | affine `(a,b)` yields metric mm; LichtFeld's `fit_depth_anchor` confirms against COLMAP points |
| `gps` | scale yes, per-frame noisy | `ssi` (auto) | let the per-camera anchor pick disparity-vs-depth model per view |
| `none` | no | `ssi-disparity` | **absolute term disabled** — relative/inverse-depth-only supervision |

`scale_source: none` → `ssi-disparity` is the "disables the absolute term (relative-only)"
requirement from `CONTRACT.md`: the disparity-space fit
(`DepthAnchorCandidate disparity`, `src/training/kernels/depth_loss.hpp:65`) supervises shape
without asserting metric depth, so a scale-free front-end (colmap-tuned with no GPS) still
gets de-bowing without being dragged to a wrong metric target.

**CoMe-style scheduling.** LichtFeld's built-in decay (`depth_weight_now`, exponential to 2%,
`src/training/trainer.cpp:6459-6461`) already realises "geometric strong early, decayed late".
We keep it as the default but add an explicit schedule for scenes that need a different
crossover, driven by a **ControlHook** so we never patch the trainer loop:

```python
import lichtfeld as lfs
def come_schedule(ctx):                     # HookContext: iteration, num_gaussians, trainer
    p = ctx.trainer.params.optimization     # live params, read each iter
    t = ctx.iteration / max(1, p.total_iters)
    # geometry strong early, hand off to photometric late
    p.depth_loss_weight   = DEPTH_W0 * cosine_floor(t, floor=0.02)
    # variance/normal terms come online at the CoMe crossover (~50% for 30k),
    # matching LichtFeld's normal_start_iter fraction knob
    p.use_normal_loss     = t >= NORMAL_START_FRAC
    p.normal_loss_weight  = NORMAL_W if t >= NORMAL_START_FRAC else 0.0
lfs.on_iteration_start(come_schedule)
```

This rides the existing `ControlHook::IterationStart` fire at
`src/training/trainer.cpp:5548`; the trainer re-reads `params_.optimization.*` each iteration
so a hook write takes effect on the next step. Note the crossover mismatch to reconcile:
LichtFeld starts normal supervision at 20% (`kNormalSupervisionStartFraction=0.2f`,
`src/training/trainer.cpp:423`) whereas CoMe activates variance losses ~iter 15k (≈50% of a
30k run). We standardise on the CoMe crossover by setting `use_normal_loss=false` until the
hook enables it, overriding the built-in fraction.

Full flow:

```mermaid
flowchart LR
  A[poses/ contract] --> L[dataset loader]
  L -->|target_depth metric mm| D[launch_depth_loss]
  L -->|conf/255 -> pixel_weight| D
  G[meta/geo.json scale_source] --> P{policy}
  P -->|d455/arkit| M1[ssi-depth]
  P -->|gps| M2[ssi auto]
  P -->|none| M3[ssi-disparity]
  M1 & M2 & M3 --> D
  H[on_iteration_start hook] -->|depth/normal weights| D
  D --> T[LichtFeld trainer step]
```

### Part 2 — Per-gaussian accumulators

Three running per-gaussian buffers, shaped `[N]`, added beside MRNF's edge buffers
(`src/training/strategies/mrnf.hpp:134-141`):

- `_color_var_accum[N]`   — running variance of the gaussian's per-frame color residual.
- `_normal_var_accum[N]`  — running variance of its rendered-normal orientation.
- `_depth_consist_accum[N]` — running weighted depth-agreement count (how often the gaussian's
  contributed depth agrees with `target_depth` within the anchor's floor tolerance,
  `DepthAnchor.floor`, `src/training/kernels/depth_loss.hpp:62`).

**Where they attach.** A new strategy method `accumulate_confidence_sample(iter,
render_output, target_depth, pixel_weight)` mirrors the existing
`accumulate_edge_sample(iter, render_output)` (`src/training/strategies/mrnf.hpp:106`): it
scatters per-gaussian contributions from the same `RenderOutput` the edge accumulator uses,
gated by `should_accumulate_edge_sample(iter)` (`:107`) so sampling stays on the refine-window
cadence. It is invoked from the trainer's `ControlHook::PostStep` fire
(`src/training/trainer.cpp:7441`), where `HookContext` already carries `iteration`,
`is_refining`, and `num_gaussians`. Update rule (EMA, so it tracks the current gaussian set,
not stale early-training noise):

```
c_i        = per-gaussian contribution weight this frame (alpha * transmittance share)
color_res  = || rendered_color_i - gt_color_at_footprint ||^2
color_var  = EMA(color_var, color_res,  beta=0.98)   weighted by c_i
normal_var = EMA(normal_var, ang_dev^2, beta=0.98)   (only while use_normal_loss active)
depth_ok   = |contrib_depth_i - target_depth| < DepthAnchor.floor * mean_expected_depth
depth_consist = EMA(depth_consist, depth_ok, beta=0.98)  weighted by c_i * pixel_weight
```

**Survival through densification** is mandatory (otherwise every split/clone resets trust).
The buffers are compacted with the splat set in `compact_splats(keep_mask)`
(`src/training/strategies/mrnf.hpp:101`) and cloned children inherit the parent's values in
`fill_free_slots_with_data(...)` (`:116`) — the same treatment `_vis_count` /
`_edge_score_sum` receive. New gaussians start at a neutral prior (`color_var=median`,
`depth_consist=0.5`) so they are neither trusted nor punished before they have samples.

**Export to the mesher.** At `ControlHook::TrainingEnd` (`src/training/trainer.cpp:8144`) —
or at any export — the three accumulators plus the derived confidence are written as extra PLY
columns via `PlyAttributeBlock` (`src/io/include/io/exporter.hpp:32-41`):

```cpp
float opacity = splat.get_opacity();                 // sigmoid(opacity_raw), splat_data.hpp:234
// closed-form per-gaussian confidence (plan lines 263-268)
conf_i = opacity
       * exp(-k_c * color_var_i)
       * exp(-k_n * normal_var_i)
       * depth_consist_i;
PlyAttributeBlock blk{ stack({conf, color_var, normal_var, depth_consist}, dim=1),
                       {"arachnid_conf","arachnid_color_var",
                        "arachnid_normal_var","arachnid_depth_consist"} };
opts.extra_attributes.push_back(blk);                // save_ply, exporter.hpp:58
```

The mesher (`docs/20-references/gaussianwrapping-integration.md`,
`docs/30-pipeline/meshing-pipeline.md`) reads `arachnid_conf` as the per-gaussian weight in
the occupancy field `O(x)=1-Π(1-α_i G_i(x))` and as a vertex trust attribute; the raw three
components ship too, so the mesher can re-weight without a retrain. This is the single buffer
that the plan calls out: "this same buffer feeds the mesher"
(`~/.claude/plans/we-are-having-so-snoopy-alpaca.md:258-259`).

### Part 3 — FMT vs TSDF selection

CoMe's rule: FMT (Fast Marching Tetrahedra) for **unbounded** scenes, TSDF for **bounded/
synthetic**. Our scene taxonomy and the automatic switch (evaluated once at mesh time, not
during training):

| Scene class | Signal | Extractor |
|---|---|---|
| Aerial / orbit drone, large extent, `scale_source=gps` | ENU extent from `meta/geo.json` above threshold; wide `bounds_percentile` spread | **FMT** (CoMe `extract_mesh_tets.py` analogue) |
| Handheld close-range object (airframe panel, garage part), `scale_source ∈ {d455,arkit}`, known AABB | compact robust scene bbox (`fit_depth_anchor` aabb gating, `src/training/kernels/depth_loss.hpp:86-87`) | **TSDF** (CoMe `extract_mesh_tsdf.py` analogue; reuses `tsdf_fuse.py` logic) |

Default when ambiguous: **TSDF first** (bounded, cheaper, `≤512³` volume — matches the plan's
v1 exit budget, `~/.claude/plans/we-are-having-so-snoopy-alpaca.md:264-273`), then FMT in v2
for unbounded scenes. The selection is a one-line policy in the meshing driver keyed on
`meta/geo.json` extent and `scale_source`; both extractors consume the same confidence-tagged
PLY from Part 2. Details of the extractors themselves live in
`docs/30-pipeline/meshing-pipeline.md`.

### Exit gate

Two conditions, both measured:

1. **Corrected depth improves.** With the bridge on, the trained splat's rendered depth must
   beat the no-depth-supervision baseline on `wall_metric.py`/`wall_nframes.py`: target wall
   RMS `≤ 0.15 m` (from the 46 cm VGGT baseline in `CONTRACT.md`; the depth-primary path
   target is set in `docs/20-references/nsl-slam-integration.md`).
2. **Mesh confidence usable.** The exported `arachnid_conf` column is present via
   `get_ply_attribute_names` and non-degenerate (not all-equal, not all-zero; the top and
   bottom quartiles must separate high-detail from floater regions on a held-out view), and
   confidence-weighted meshing produces chamfer `≥` the unweighted baseline
   (`docs/30-pipeline/meshing-pipeline.md` owns the chamfer gate).

## Interfaces & contract touchpoints

**`poses/` output contract (verbatim from `CONTRACT.md`)** — this unit reads depth/conf/
meta sidecars from that layout; it does not invent a parallel schema:

```
<site>/
  images/
  sparse/0/{cameras,images,points3D}.bin   # COLMAP binary — LichtFeld loader ingests directly
  depth/%04d.png     # 16-bit mm, 0=invalid, metric after per-frame affine
  conf/%04d.png      # 8-bit confidence
  meta/geo.json      # enu_origin_llh, T_enu_from_model, scale_source: gps|arkit|d455|none, gps_sigma_m
  meta/frames.json   # per-frame: timestamp, srt gps/baro, depth affine (a,b), pose_source
```

**Reads (of that contract):**
- `depth/%04d.png` — 16-bit mm, `0=invalid` → `target_depth`.
- `conf/%04d.png` — 8-bit → `pixel_weight` for `launch_depth_loss` (kernel slot exists;
  **no loader reads `conf/` yet** — new wiring).
- `meta/frames.json` — per-frame `depth affine (a,b)` (relative→metric), `pose_source`.
- `meta/geo.json` — `scale_source ∈ {gps,arkit,d455,none}` → depth-mode policy; `enu_origin_llh`
  / `T_enu_from_model` extent → FMT/TSDF switch.

**Writes** (to the exported gaussian `.ply`, consumed by the mesher): extra columns
`arachnid_conf`, `arachnid_color_var`, `arachnid_normal_var`, `arachnid_depth_consist`.

### Viewer fence (this unit)

Confidence-weighted depth scheduling, per-gaussian accumulators, and FMT vs TSDF selection
stop at LichtFeld training + the mesher. This unit does **not** graft
`https://arachnid-flight.vercel.app`, the engine FLOW rail, maps/OSM, telemetry, bag/S3,
INSPECT PiP, `local-server.mjs` `/api/studio/*`, or Ops v2. If a human inspects the
confidence-tagged PLY or meshed result, that surface is the **stripped point-cloud / splat
Viewer** plus optional THERMAL appearance toggle only (`CONTRACT.md` glossary + Viewer
fence) — cite `orin-drone/flight-ui-static/static/scan-viewer.js` / `__arachnidSetThermal`
as source, do not wire the flight product. Host `:8797` only as a local file server for that
Viewer + pipeline artifacts. Do **not** treat `make_splat_sample.py` fake-orbit / CDR-mcap
as the long-term viewer contract (prior-art fixture glue only).

LichtFeld surfaces driven:
- CLI flags: `--use-depth-loss`, `--depth-loss-weight`, `--depth-loss-mode`,
  `--use-normal-loss`, `--normal-loss-weight`, `--normal-consistency-weight`,
  `--normal-loss-space` (`src/core/argument_parser.cpp:60-67,439-446`).
- Loss params: `use_depth_loss`, `depth_loss_weight`, `depth_loss_mode`, `use_normal_loss`,
  `normal_loss_weight`, `normal_consistency_weight`, `normal_flatten_weight`
  (`src/core/include/core/parameters.hpp:170-179`).
- Python hooks: `lichtfeld.on_iteration_start`, `on_post_step`, `on_training_end`
  (`src/python/lfs/module.cpp:409-413`).
- Kernel entry: `launch_depth_loss(..., pixel_weight)`
  (`src/training/kernels/depth_loss.hpp:126-141`); `DepthAnchor` /
  `fit_depth_anchor` (`:57-88`).
- Strategy hooks to mirror: `accumulate_edge_sample` / `compact_splats` /
  `fill_free_slots_with_data` (`src/training/strategies/mrnf.hpp:101,106,116`).
- Export: `PlyAttributeBlock` / `PlySaveOptions::extra_attributes` / `save_ply` /
  `get_ply_attribute_names` (`src/io/include/io/exporter.hpp:32-58`).

Existing ARACHNID scripts reused: `tsdf_fuse.py` (TSDF logic),
`wall_metric.py`/`wall_nframes.py` (depth exit gate) in
`arachnid-ops/apps/engine/scripts/segment-align/`. `make_splat_sample.py` only as prior-art
fixture glue — not Viewer UI. Cross-refs:
`docs/10-lichtfeld/training-losses-hookpoints.md` (the loss/hook catalogue this doc leans on),
`docs/20-references/come-approach.md`, `docs/20-references/gaussianwrapping-integration.md`
(occupancy meshing that reads our confidence), `docs/30-pipeline/meshing-pipeline.md` (FMT/TSDF
extractors + chamfer gate).

## Risks & open questions

- **Depth semantics: median vs expected.** The plan flags that a median-vs-expected-depth
  mismatch between training and meshing "re-bows walls"
  (`~/.claude/plans/we-are-having-so-snoopy-alpaca.md:265-266`). LichtFeld's depth loss runs
  on alpha-normalized **expected** depth (`src/training/kernels/depth_loss.hpp:115-116`); the
  mesher must render depth the same way. Pin this in `docs/30-pipeline/meshing-pipeline.md`.
- **Affine ownership.** LichtFeld fits its own per-camera `DepthAnchor` from COLMAP points at
  startup, and our `frames.json` also carries `(a,b)`. For `d455/arkit` these can disagree;
  policy is "front-end affine makes the PNG metric, LichtFeld's anchor only confirms/corrects".
  If the anchor overrides silently, metric supervision is lost — needs a log/assert that the
  fitted `DepthAnchor.scale` stays near 1.0 after we pre-apply `(a,b)`.
- **Per-gaussian scatter cost.** `accumulate_confidence_sample` needs per-gaussian
  contribution weights each sampled frame. The edge accumulator already pays a similar cost;
  if the color/normal residual scatter is too heavy we sample every Nth refine window instead
  of every step. VRAM: three extra `[N]` float buffers ≈ 12 bytes/gaussian — negligible vs
  SH, but they must be registered with the VRAM ledger.
- **Normal accumulator before normals exist.** `_normal_var_accum` is only meaningful once
  `use_normal_loss` is active (≥ crossover). Before that it holds the neutral prior; the
  export must not let an un-sampled `normal_var=0` masquerade as "perfectly consistent" —
  fold a `has_normal_samples` guard into the confidence formula.
- **CoMe `lambda_variance`/`lambda_normal_variance` are auxiliary losses, not just
  accumulators.** We currently harvest the variances as trust signals but do not add them as
  *loss terms* pulling gaussians toward low variance. If v1 meshing shows noisy high-variance
  gaussians surviving, add the color/normal-variance terms as real regularizers alongside
  `ScaleRegularization`/`OpacityRegularization`
  (`src/training/losses/regularization.hpp:22-75`) — deferred until measured.
- **FMT extractor is not in LichtFeld.** TSDF reuses `tsdf_fuse.py`; FMT (tetra) has no
  in-tree implementation and is v2 work (`docs/30-pipeline/meshing-pipeline.md`). v1 ships
  TSDF-only, so unbounded aerial scenes are under-served until v2.

## Citations

LichtFeld fork (`~/dev/arachnid-lichtfeld`, branch `metal-port`), verified `file:line`:
- `src/core/include/core/parameters.hpp:170-172` — depth params (`use_depth_loss`,
  `depth_loss_weight=2.0`, `depth_loss_mode="ssi"`).
- `src/core/include/core/parameters.hpp:174-179` — normal params (`use_normal_loss`,
  `normal_loss_weight=0.05`, `normal_consistency_weight=0.05`, `normal_flatten_weight`,
  `normal_loss_space`).
- `src/training/kernels/depth_loss.hpp:12-16` — `DepthPriorType{Auto,Disparity,Depth}`.
- `src/training/kernels/depth_loss.hpp:57-88` — `DepthAnchor` struct + `fit_depth_anchor`
  (aabb gating `:86-87`).
- `src/training/kernels/depth_loss.hpp:115-141` — SSI/Geman-McClure semantics +
  `launch_depth_loss(..., const float* pixel_weight)`.
- `src/training/trainer.cpp:418-419` — `kDepthLossFinalScale=0.02`,
  `kDepthLossGradientTermWeight=1.0`.
- `src/training/trainer.cpp:423,5787-5791` — `kNormalSupervisionStartFraction=0.2`,
  `normal_start_iter`.
- `src/training/trainer.cpp:5215-5237` — `inv_weight_piecewise` decay precedent.
- `src/training/trainer.cpp:6385-6510` — depth loss block; `depth_weight_now` `:6459-6461`;
  anchor lookup `:6472-6476`; `pixel_weight` call `:6489-6503`.
- `src/training/trainer.cpp:6067,6489` + `src/training/trainer.hpp:785` — ROI weight map =
  the per-pixel weight slot.
- `src/training/trainer.hpp:676-677` — `pipelined_depth_` / `pipelined_normal_`.
- `src/training/trainer.cpp:6599` — `launch_normal_loss`.
- `src/core/event_bridge/control_boundary.hpp:19-49` — `ControlHook`, `HookContext`,
  `ControlBoundary::{register_callback,notify}`.
- `src/training/trainer.cpp:5548,7262,7441,7623,8144-8145` — hook fire sites.
- `src/python/lfs/module.cpp:409-413`; `src/python/stubs/lichtfeld/__init__.pyi:593` —
  Python hook bindings.
- `src/training/strategies/mrnf.hpp:101,106-109,116,134-141` — per-gaussian accumulator
  precedent + densification carry-through.
- `src/io/include/io/exporter.hpp:32-58` — `PlyAttributeBlock`, `extra_attributes`,
  `save_ply`, `get_ply_attribute_names`.
- `src/core/include/core/splat_data.hpp:234` — `get_opacity() = sigmoid(opacity_raw)`.
- `src/training/losses/regularization.hpp:22-75` — `ScaleRegularization`,
  `OpacityRegularization` (deferred variance-loss slot).
- `src/core/argument_parser.cpp:60-67,439-446` — depth/normal CLI flags.

References & prior art:
- CoMe — https://github.com/r4dl/CoMe (ECCV 2026): `train.py`, `extract_mesh_tsdf.py`,
  `extract_mesh_tets.py`, `arguments/__init__.py` (`lambda_variance`,
  `lambda_normal_variance`).
- GaussianWrapping — https://github.com/diego1401/GaussianWrapping (occupancy field consumer).
- Program plan — `~/.claude/plans/we-are-having-so-snoopy-alpaca.md:253-273` (depth bridge +
  per-gaussian accumulators + FMT/TSDF).
- Contract — `CONTRACT.md` (`poses/` layout verbatim above; root causes; glossary **Viewer**;
  Viewer fence; verified reference summary #5 CoMe).
- Viewer source (cite only; do not graft) —
  `orin-drone/flight-ui-static/static/scan-viewer.js` / `__arachnidSetThermal`.
