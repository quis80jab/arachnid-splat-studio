# LichtFeld losses & supervision hookpoints

How we drive LichtFeld-Studio's existing loss/regularizer surface — as-is on CUDA on the L4 —
as the supervision layer for drone/handheld video splats, and which `poses/` contract fields
and CLI/config/Python knobs turn each one on. **Trainer-side only** — no Viewer grafting and
no flight-site wiring (see `CONTRACT.md` Viewer fence).

## Purpose

Brush 0.3 gave us one photometric objective and no way to inject the geometry we already
measure (D455/iPad depth, GPS/ARKit scale, segmentation masks). That is a large part of why
"video splats keep failing": low-parallax orbits leave the photometric loss under-constrained,
so surfaces bow and float. LichtFeld already ships depth, mask, normal, normal-consistency,
bilateral-grid, and regularization losses plus two densification strategies. This doc is the
single spec for **which of those we drive, with what values, and from which sidecar** — so the
depth-bridge (`docs/20-references/nsl-slam-integration.md`) and the confidence work
(`docs/20-references/come-integration.md`) plug into named hookpoints rather than reinventing
supervision. It changes nothing in the fork; it is a usage contract.

## Current state

LichtFeld composes the per-step loss inside `Trainer::train_step`
(`src/training/trainer.cpp:5456`), called from the outer loop `Trainer::train`
(`src/training/trainer.cpp:7540`). Every loss weight lives on `OptimizationParameters`
(`src/core/include/core/parameters.hpp`). Three ways to set a field:

1. **CLI flag** — only the subset wired in `OPTIMIZATION_CLI_BINDINGS`
   (`src/core/argument_parser.cpp:39`).
2. **Config JSON** (`--config <file>`, field `config_file`) — round-trips **every** registered
   property via `optimization_properties.cpp` and `OptimizationParameters::from_json`
   (`src/core/parameters.cpp`).
3. **Python** (`import lfs`) — the subset exposed as `nb::property` in
   `src/python/lfs/py_params.cpp`.

The loss families, as they exist in the fork today:

- **Photometric L1 + D-SSIM** — `src/training/losses/photometric_loss.cpp` / `.hpp`.
  `Loss = (1 - lambda_dssim)*L1 + lambda_dssim*(1 - SSIM)` (`photometric_loss.hpp:17`).
  SSIM kernels: `src/training/kernels/ssim.cu`, `l1_loss.cu`. Always on.
- **Depth** — `src/training/kernels/depth_loss.cu` / `.hpp`. Scale-shift-invariant (SSI):
  per-camera affine of the prior against sparse anchor points is fitted once at startup
  (`fit_depth_anchor`, `depth_loss.hpp:74`; cache in `src/training/depth_anchor/`), then a
  Geman-McClure robust residual is applied (`kDepthLossResidualScale = 2.0f`,
  `depth_loss.hpp:39`). Modes map `ssi→Auto`, `ssi-disparity→Disparity`, `ssi-depth→Depth`
  (`trainer.cpp:425`). Weight decays over training (below).
  `launch_depth_loss` takes an optional trailing `const float* pixel_weight`
  (`depth_loss.hpp:126–141`). Today the trainer fills that slot from the ROI weight map
  (`roi_weight_map_`, `trainer.hpp:785`; built at `trainer.cpp:6067`; passed as
  `depth_pixel_weight` at `trainer.cpp:6483–6501`) — **not** from `conf/`. No `src/io`
  loader searches or reads a `conf/` folder (no `CONF_SEARCH_*` in
  `filesystem_utils.hpp`; verified 2026-08-24). Soft `conf/`→`pixel_weight` wiring is
  specified in `docs/20-references/come-integration.md`.
- **Mask** — `src/training/losses/mask_loss.cpp`, preprocess `kernels/mask_preprocess.cu`.
  Five `MaskMode`s: `None, Segment, Ignore, SegmentAndIgnore, AlphaConsistent`
  (`parameters.hpp:26`).
- **Normal (prior) + normal-consistency** — `kernels/normal_loss.cu`,
  `kernels/normal_consistency_loss.cu`. Consistency ties rendered normals to
  depth-derived normals; both gate near `trainer.cpp:5940`, applied at `:6514`/`:6690`.
- **Bilateral grid + TV** — `kernels/bilateral_grid_{forward,backward,tv}.cu`. Per-image
  affine color correction; TV smooths the grid (`trainer.cpp:7075`).
- **Regularization** — `src/training/losses/regularization.cpp` / `.hpp`: L1 on
  `exp(scaling_raw)` (`ScaleRegularization`) and on `sigmoid(opacity_raw)`
  (`OpacityRegularization`); driven at `trainer.cpp:1866`/`:1875`.
- **MCMC noise** — `src/training/strategies/mcmc.cpp:695` (`inject_noise`), constant
  `NOISE_LR = 5e5f` (`mcmc.hpp:93`), injected every step (`mcmc.cpp:797`).
- **MRNF noise** — `mrnf.cpp:1592`, scaled by `means_noise_weight` (default `50.0`,
  `parameters.hpp:222`; `mrnf.cpp:1610`).

Strategies register in `StrategyFactory::register_builtins`
(`src/training/strategies/strategy_factory.cpp:31`): `mcmc`, `mrnf` (default), `igs+`. Default
strategy string is `kStrategyMRNF` (`parameters.hpp:159`).

## What we take / change

We **drive LichtFeld's losses unchanged**; ARACHNID work is entirely in what we feed them and
which knobs we set. Decisions:

- **Adopt depth supervision as our primary geometry injection.** SSI mode (`ssi`) is our
  default because our depth (VGGT / D455 / iPad) is metrically imperfect (VGGT ~1%-of-range,
  46 cm wall RMS) but locally consistent; SSI re-fits per camera against the SfM points, so a
  bowed or scale-off prior still helps without dragging the model to a wrong absolute depth.
- **Do NOT rely on LichtFeld for per-pixel confidence weighting today** — the depth/normal
  kernels accept `pixel_weight`, but **no `src/io` loader reads `conf/`** into that slot
  (grepped: no confidence folder in `filesystem_utils.hpp`; trainer passes ROI weight only).
  We bake confidence into the sidecar upstream (invalid→0 in `depth/`) and, for graded
  weighting, defer soft `conf/`→`pixel_weight` to
  `docs/20-references/come-integration.md`. This is the one place our contract's `conf/` field
  is a **front-end responsibility, not a trainer input** (until that loader lands).
- **Use masks for moving/sky/operator rejection**, not object isolation — `Ignore` /
  `SegmentAndIgnore`, sourced from our `masks/` sidecar.
- **Keep the default `mrnf` strategy for scene/aerial reconstruction; switch to `mcmc` only
  for bounded object captures** (rationale below).
- **Skip PPISP and sparsity** for the first pipeline (`use_ppisp=false`, `enable_sparsity=false`);
  revisit only if radiometric drift shows up in thermal ride-along.
- Loss/kernel **porting is out of scope** — the CUDA-on-L4 trainer is the parity oracle for the
  future Metal port (`docs/00-overview/FUTURE-metal-port.md`).
- **Viewer fence.** This doc does not specify Viewer UI, thermal appearance, or any
  `arachnid-flight` surface. Automation that emits CLI/config for these knobs lives in
  `docs/10-lichtfeld/automation-console-integration.md` (stripped Viewer load only).

## Design

### Where each loss reads from the `poses/` contract

```
poses/<site>/
  images/                     → photometric L1+DSSIM (always)          [always on]
  sparse/0/*.bin              → depth SSI anchor fit (points3D)         [fit_depth_anchor]
  depth/%04d.png  (16-bit)    → depth loss target; 0 = invalid          [use_depth_loss]
  conf/%04d.png   (8-bit)     → NOT read by any src/io loader today;    [→ come-integration]
                                front-end folds hard gate into depth/
                                (soft path: pixel_weight slot, unwired)
  (normals, if produced)      → normal + normal-consistency losses      [use_normal_loss]
  masks/  or  segmentation/   → mask loss (reject dynamics/sky)          [mask_mode]
  meta/geo.json, frames.json  → scale/gauge; not a loss input directly
```

Folder discovery is by fixed names: depth in `depth/` or `depths/`
(`filesystem_utils.hpp:71`), masks in `masks/`, `mask/`, `segmentation/`, `dynamic_masks/`
(`:57`), normals in `normal/` or `normals/` (`:85`). Depth PNGs are read high-bit-depth →
float32 (`camera.cpp:600`), resized with the RGB via Lanczos when shapes differ
(`trainer.cpp:6437`). **Because the depth loss is SSI, the absolute unit of `depth/` does not
reach the objective** — 16-bit-mm is a storage convention for the contract, not a metric
requirement of the loss. What matters is that 0 marks invalid and relative structure is right.

### Loss-by-loss hookpoint table

| Loss | Enable | Weight / params | Set via | Fork anchor |
|---|---|---|---|---|
| Photometric L1+DSSIM | always | `lambda_dssim=0.2` | config JSON, **Python** | `photometric_loss.hpp:17`; `trainer.cpp:1677` |
| Depth (SSI) | `use_depth_loss` | `depth_loss_weight=2.0`, `depth_loss_mode=ssi` | **CLI**, config, Python | `trainer.cpp:6386`,`:6459`; `depth_loss.cu` |
| Mask | `mask_mode≠none` | `mask_opacity_penalty_weight=1.0`, `_power=2.0`, `mask_threshold=0.5` | **CLI** (`--mask-mode`), config | `parameters.hpp:162`; `mask_loss.cpp`; `trainer.cpp:680` |
| Normal (prior) | `use_normal_loss` | `normal_loss_weight=0.05`, `normal_flatten_weight=1.0`, `normal_loss_space=auto` | **CLI**, config, Python | `parameters.hpp:175`; `trainer.cpp:6514` |
| Normal-consistency | `normal_consistency_weight>0` | `normal_consistency_weight=0.05` | **CLI**, config, Python | `trainer.cpp:6690`; `normal_consistency_loss.cu` |
| Bilateral grid | `use_bilateral_grid` | `bilateral_grid_{X,Y,W}=16,16,8`, `bilateral_grid_lr=2e-3`, `tv_loss_weight=10` | **CLI** (`--bilateral-grid`); TV weight config-only | `parameters.hpp:190`; `trainer.cpp:7075` |
| Scale reg | `scale_reg>0` | `scale_reg` (base `0.01`; **mrnf sets `0.0`**) | config-only | `regularization.hpp:22`; `trainer.cpp:1866` |
| Opacity reg | `opacity_reg>0` | `opacity_reg` (base `0.01`; **mrnf sets `0.0`**) | config-only | `regularization.hpp:54`; `trainer.cpp:1875` |
| MCMC noise | strategy=`mcmc` | `NOISE_LR=5e5` (constant) | strategy choice | `mcmc.hpp:93`; `mcmc.cpp:695` |
| MRNF noise | strategy=`mrnf` | `means_noise_weight=50.0` | config-only | `parameters.hpp:222`; `mrnf.cpp:1610` |

**Verified: these have NO CLI flag** — `lambda_dssim`, `tv_loss_weight`, `opacity_reg`,
`scale_reg`, `means_noise_weight` (not in `OPTIMIZATION_CLI_BINDINGS`). Of those, only
`lambda_dssim` is Python-exposed (`py_params.cpp:875`); `tv_loss_weight`, `opacity_reg`,
`scale_reg`, `means_noise_weight` are **config-JSON / GUI only** (registered as properties in
`optimization_properties.cpp:149,157,372,457` but absent from `py_params.cpp`). Automation
therefore writes a `<site>.licht`/config JSON for these, and may use `--use-depth-loss
--depth-loss-weight/--depth-loss-mode --mask-mode --use-normal-loss ... --bilateral-grid` on
the command line. Emit path:
`docs/10-lichtfeld/automation-console-integration.md` (Viewer = stripped splat/thermal
view only; not the flight operator surface).

### Depth-weight schedule (why it decays)

The comment "decays over training" (`parameters.hpp:171`) is implemented as:

```
depth_progress = min(iter / total_iterations, 1.0)          # trainer.cpp:6457
depth_weight_now = depth_loss_weight * pow(0.02, depth_progress)   # :6459, kDepthLossFinalScale=0.02 (:418)
```

So depth starts at full `depth_loss_weight` and ends at 2% of it. Early iterations let depth
pin global shape (killing the bowing/floaters low-parallax leaves); late iterations hand
control back to photometric detail. This is exactly the behavior the depth bridge wants — do
not fight it by cranking `depth_loss_weight` to force late-stage depth; if late geometry drifts,
add supervision, not weight.

### How confidence enters (the boundary)

Native LichtFeld soft path: **slot exists, loader missing.**

1. **Hard gate (v1, this doc).** Front-end writes `depth/%04d.png` with `0` at every pixel
   whose `conf/` is below threshold; the SSI fit and residual already skip zero/floor pixels
   (`depth_loss.cu:132,195` weight-zero paths; softening floor `kDepthLossFloorFraction=0.05`,
   `depth_loss.hpp:36`). Cheap, needs no fork change. This is what we ship first.
2. **Soft weighting (v2).** `launch_depth_loss(..., pixel_weight)`
   (`depth_loss.hpp:141`) already accepts a per-pixel weight; the trainer currently passes
   ROI weight (`trainer.cpp:6483–6501`), not `conf/`. **No `src/io` loader reads `conf/`**
   into that argument. Confidence-scheduled geometry vs photometric balance and per-gaussian
   accumulators are specified in `docs/20-references/come-integration.md`; they require
   front-end/loader wiring (and may add a small kernel path there), kept out of this as-is
   layer.

### Strategy choice: `mrnf` (default) vs `mcmc`

`strategy` selects the densification/noise regime (`strategy_factory.cpp:31`). It also swaps
default regularization:

- **`mrnf` (default)** — `mrnf_defaults` (`parameters.cpp:509`) zeroes `opacity_reg` and
  `scale_reg` and instead uses `opacity_decay=0.004`, `scale_decay=0.002`, and
  `means_noise_weight=50` with error/edge-map-guided growth (`grow_until_iter=15000`,
  `max_cap=5M`). Best for **unbounded aerial/scene** captures with uneven coverage — our drone
  orbit and facade sweeps. This is the default; keep it.
- **`mcmc`** — keeps base `opacity_reg=0.01` / `scale_reg=0.01` and relocates gaussians via
  per-step noise (`NOISE_LR=5e5`) under a fixed `max_cap=1M` (`parameters.hpp:147`). Best for
  **bounded, well-covered object** captures (turntable-like, handheld part inspection) where a
  fixed budget and strong regularization beat aggressive growth.

Rule of thumb: **aerial / walk-around inspection → `mrnf`; single-object bench capture →
`mcmc`.** `igs+` exists but we do not use it initially.

### Recommended settings for drone-inspection scenes

Starting point (aerial/facade video, `mrnf`), to be tuned against `wall_metric.py`:

```
--strategy mrnf                       # default; explicit for the run log
--use-depth-loss                      # inject VGGT/D455/iPad geometry
--depth-loss-weight 2.0               # default; decays to 0.04 effective
--depth-loss-mode ssi                 # auto disparity/depth anchor per camera
--use-normal-loss                     # only if the front-end emits normals
--normal-consistency-weight 0.05      # cheap regularizer; safe to keep on
--mask-mode segment_and_ignore        # reject sky/moving operator via masks/
--bilateral-grid                      # per-image color correction (auto-exposure video)
# config-JSON only (no CLI): lambda_dssim=0.2, tv_loss_weight=10, means_noise_weight=50
```

For bounded object capture, switch `--strategy mcmc` and set `opacity_reg=scale_reg=0.01` in
the config JSON. If depth is sparse/noisy (VGGT-only, no D455), keep `ssi` and hard-gate low
confidence rather than lowering `depth_loss_weight`. Enable `use_normal_loss` **only** when the
front-end actually writes a `normals/` folder — an empty folder silently disables it, which is
correct but easy to misread as "normals are helping."

## Interfaces & contract touchpoints

- **Reads (contract):** `images/` (photometric), `sparse/0/*.bin` (depth anchor fit),
  `depth/%04d.png` (depth loss), `masks/` (mask loss), `normals/` (normal losses).
- **Does not read:** `conf/%04d.png` — **pixel_weight slot exists** on
  `launch_depth_loss` / normal losses, but **no `src/io` loader** maps `conf/` into it
  today; front-end hard-gates into `depth/` invalids until
  `docs/20-references/come-integration.md` lands soft wiring. Also not a loss input:
  `meta/geo.json` / `meta/frames.json` (scale/gauge, consumed by the pose front-end).
- **LichtFeld knobs driven:** CLI `--use-depth-loss --depth-loss-weight --depth-loss-mode
  --mask-mode --use-normal-loss --normal-loss-weight --normal-consistency-weight
  --normal-flatten-weight --normal-loss-space --bilateral-grid --strategy`
  (`argument_parser.cpp:39–80,439–464`); config-JSON `lambda_dssim`, `tv_loss_weight`,
  `opacity_reg`, `scale_reg`, `means_noise_weight` (`optimization_properties.cpp`); Python
  `lambda_dssim`, `use_depth_loss`, `depth_loss_weight`, `depth_loss_mode`, `strategy`,
  `use_bilateral_grid`, `mask_mode`, `use_normal_loss`, `normal_consistency_weight`
  (`py_params.cpp:875–1061`).
- **Downstream docs that key off this spec:** the depth de-bowing / 46 cm→≤15 cm path in
  `docs/20-references/nsl-slam-integration.md`; confidence weighting and per-gaussian
  accumulators in `docs/20-references/come-integration.md`; automation emit of CLI+config in
  `docs/10-lichtfeld/automation-console-integration.md` (stripped Viewer only); how sidecars
  are laid on disk in `docs/10-lichtfeld/io-and-dataset-contract.md`; gates in
  `docs/00-overview/pipeline-and-gates.md`.
- **Existing ARACHNID scripts reused:** `vggt_run.py` (depth prior source),
  `colmap_pairs_geo.sh` (the `sparse/0` the anchor fits against),
  `wall_metric.py`/`wall_nframes.py` (verify the depth loss actually flattened the wall) — all
  under `arachnid-ops/apps/engine/scripts/segment-align/` (see `CONTRACT.md`).

## Risks & open questions

- **Confidence stays a hard gate in v1.** Zeroing low-confidence depth pixels loses graded
  information; the soft path needs a `conf/`→`pixel_weight` loader (slot already on
  `launch_depth_loss`) per `come-integration.md`. Open: threshold value for the gate.
- **SSI hides absolute scale errors from the loss.** Good for robustness, but it means depth
  supervision will NOT fix a globally wrong scale — that is the pose front-end's job via
  `meta/geo.json`. Do not expect `depth_loss_mode=ssi-depth` to enforce metric scale; it only
  changes which affine model is fit.
- **Normals depend on a producer we do not yet have.** No `normals/` writer is specified in the
  contract; `use_normal_loss` is inert until one exists. Normal-consistency (depth-derived)
  works without a `normals/` folder and is the safer first regularizer.
- **Anchor fit needs sufficient sparse points in view.** `fit_depth_anchor` rejects flat priors
  (`kDepthLossFlatPriorVar`, `depth_loss.hpp:45`); on frames with few `points3D` the depth loss
  can silently no-op. Verify anchor sample counts in the trainer log during golden runs.
- **Config-JSON-only knobs are a footgun.** `tv_loss_weight`, `opacity_reg`, `scale_reg`,
  `means_noise_weight` cannot be set on the command line; a CLI-only invocation will
  silently use defaults. Automation must emit the config file.

## Citations

- `src/core/include/core/parameters.hpp:26` (MaskMode), `:34` (NormalLossSpace), `:137`
  (lambda_dssim), `:143`–`:144` (opacity_reg/scale_reg), `:147` (max_cap), `:159` (default
  strategy mrnf), `:162`–`:167` (mask params), `:170`–`:172` (depth), `:175`–`:179` (normal),
  `:190`–`:195` (bilateral grid + tv), `:222` (means_noise_weight).
- `src/core/argument_parser.cpp:39` (CLI binding array), `:60`–`:67`,`:73` (depth/normal/
  bilateral flags), `:439`–`:464` (flag wiring).
- `src/core/parameters.cpp:307` (means_noise_weight to_json), `:503` (mcmc_defaults), `:509`
  (mrnf_defaults zeroing opacity_reg/scale_reg).
- `src/core/optimization_properties.cpp:149,157,372,457` (opacity_reg/scale_reg/tv_loss_weight/
  means_noise_weight as config properties, no CLI/Python).
- `src/python/lfs/py_params.cpp:875` (lambda_dssim), `:1036`–`:1046` (use_depth_loss/weight/
  mode), `:890,940,1021,1051,1061` (strategy/bilateral/mask/normal).
- `src/training/losses/photometric_loss.hpp:17` (L1+DSSIM formula); `mask_loss.cpp`;
  `regularization.hpp:22,54` (scale/opacity reg).
- `src/training/kernels/depth_loss.hpp:12` (DepthPriorType), `:36` (floor fraction), `:39`
  (residual scale), `:45` (flat-prior reject), `:74` (fit_depth_anchor), `:126–141`
  (`launch_depth_loss` + `pixel_weight` slot); `depth_loss.cu:132,195` (weight-zero paths),
  `:333` (residual weight).
- `src/training/trainer.cpp:418` (kDepthLossFinalScale=0.02), `:425` (depth mode map), `:1677`
  (photometric), `:1866`/`:1875` (scale/opacity reg), `:5456` (train_step), `:6067`
  (launch_roi_weight_map), `:6386`/`:6459` (depth loss + decay), `:6483–6501`
  (depth_pixel_weight = ROI, not conf/), `:6514`/`:6690` (normal/consistency), `:7075`
  (bilateral TV), `:7540` (train outer loop); `trainer.hpp:785` (roi_weight_map_).
- `src/training/strategies/strategy_factory.cpp:31` (registry); `mcmc.hpp:93` (NOISE_LR),
  `mcmc.cpp:695,797` (inject_noise); `mrnf.cpp:1592,1610` (means_noise_weight noise).
- `src/io/include/io/filesystem_utils.hpp:57,71,85` (mask/depth/normal folders — **no conf/**);
  `src/core/camera.cpp:600` (high-bit-depth depth load).
- References: Glob3r https://junyuandeng.github.io/Glob3r/ ; NSL-SLAM arXiv 2607.24495 ;
  PRISM-VO https://prism-vo.github.io ; GaussianWrapping github.com/diego1401/GaussianWrapping ;
  CoMe github.com/r4dl/CoMe . Prior art: `~/.claude/plans/we-are-having-so-snoopy-alpaca.md`.
  Viewer fence: `CONTRACT.md` (Viewer = stripped splat + THERMAL toggle; deny flight graft).
