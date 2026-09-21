# C10 phase 6: DepthConsistency / PriorMap / PriorDepth on the FastGS normal channel

Branch `claude/native-fastgs-normal-regularizers` (rebased on `codex/apple-training-handoff-20260921`
`583ba940`; not pushed). Build root `/Users/ben/work/lichtfeld-local-build-fg/training`.

## What was wired
The three rendered-normal regularizers the phase-1 C10 wiring left blocked (no rendered normal
map in the vulkan-pinhole forward) are now wired on `--rasterizer fastgs`, which renders the pinned
normal channel (C05 phase 5). New code, no renderer/Foundation source touched:
- `normal_regularizers::FastgsTerms` (`normal_regularizers.{hpp,cpp}`): runs PriorMap
  (`normal_loss::Foundation`, overwrite of the zeroed `grad_normal_map`) -> nested PriorDepth
  (`normal_prior_depth::Foundation` *_sm75, additive depth/alpha) -> DepthConsistency
  (`normal_consistency::Foundation` *_sm75, additive normal + depth/alpha) on the runtime's
  `normal_map()`/`depth_map()`/`alpha_map()`, in the pinned order and gates (trainer.cpp:6512-6798).
- `fastgs_trainer.{hpp,cpp}`: `fastgs_tr_merge` glue pass + `Runtime::backward(extra_grad_alpha,
  extra_grad_depth)` fold the depth/alpha adjoint pair into the FastGS backward exactly as the pinned
  `merge_depth_grad_buffers` (grad_alpha += pair.alpha; grad_depth = pair.depth).
- `train_main.cpp`: hooks only (render gate, FastgsTerms::evaluate, prior-normal plane load, progress/report).
- `tools/mac_training/prepare_dataset.py --normals`: additive prior-normal preparation (pinned convention
  resolver + decode + Lanczos resize; writes the `normals` manifest block + `.normal32` CHW planes).

## Verification (bit-exact, deterministic)
`mac_fastgs_trainer` (48-Gaussian degree-1 synthetic, W×H 33×32) replays every traced iteration with the
standalone `fastgs_forward`/`fastgs_backward` AND the three standalone Foundations on the same rendered
maps; gate = every word equal. New cases: DepthConsistency-only, PriorMap+PriorDepth, combined,
gradients-flow (rotation/scale differ from control), refusals, byte-identical resume (starts agree).
Result: `mac_fastgs_trainer` 13/13 Passed (48.47 s). Preparer CPU contracts:
`tests/mac_prepare_depth_test.py` `PriorNormalTests` (23 tests OK).

## Refusals
- `--rasterizer vulkan-pinhole` + `--use-normal-loss` requires explicit `--normal-consistency-weight 0`
  and refuses declared prior normals (no rendered normal map).
- `--rasterizer fastgs` + `--normal-loss-weight > 0` without prepared prior normals: refused
  ("requires prepared prior normals"); the pin would silently run without them.
- `--rasterizer fastgs` + `--use-depth-loss` (anchored SSI): refused (reads the experimental forward's
  depth state and two-adjoint backward).

## No combined-path actual-CUDA oracle
The wiring reuses already-verified standalone Foundations; the trace check proves the trainer path equals
them bit-exact. The component comparison gates stand (DepthConsistency 8/162,022 words with the fast-math
tables + modeled atomic arrival order; PriorDepth tiny-depth 184/185). A combined-path oracle on
scanstation2 is pending — Ben is logged in interactively, so admission is refused; not required for this
wiring (nothing new is computed that the components did not already gate).

## Measurement
tank-16 seed 1, 500 it, `--rasterizer fastgs --optimizer joint-quantized`, control vs DepthConsistency vs
Flatten vs both (PriorMap/PriorDepth need a prepared prior-normal dataset, absent for tank-16). See
`reg-measure/summary.json`.

tank-16 seed 1, 500 it, `--rasterizer fastgs --optimizer joint-quantized`, `--loss l1 --budget-mib 4096` (Apple M1 Pro; 500,000-Gaussian seed):

| run | held-out PSNR (dB) | SSIM | peak (MiB) | seconds |
|---|---|---|---|---|
| control (no regularizer) | 19.0549 | 0.6743 | 1305.0 | 125.95 |
| DepthConsistency (`--normal-consistency-weight 0.05`) | 19.0704 | 0.6580 | 1407.6 | 133.63 |
| Flatten (`--normal-flatten-weight 1`) | 19.0765 | 0.6748 | 1401.0 | 127.91 |
| DepthConsistency + Flatten | 19.0704 | 0.6580 | 1407.6 | 134.23 |

The rendered-normal terms cost ~100 MiB (the normal-map buffers) and a few seconds; the normal channel is
rendered from iteration `int(.2*500)=100`. No quality claim — one seed, one short run; DepthConsistency
lowers SSIM here. PriorMap/PriorDepth are not in this table (tank-16 has no prepared prior normals); their
per-iteration cost and bit-exactness are covered by `mac_fastgs_trainer`.
