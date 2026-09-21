# Native Apple training: next parity slice audit

Repository: `/Users/ben/dev/arachnid-lichtfeld`  
CUDA source pin: `02f40876803a2cfb78c9602be2dc05a4e433280f`  
Scope: read-only source/evidence audit; this report is the only output written.
No source edits, builds, tests, remote probes, or CPU/GPU training were run.
The coordinator's current real-depth training is outside this audit.

## Recommendation

**Implement the pinned scale and opacity regularizers next**, as a small GPU
operation that adds to raw `grad_scaling` and `grad_opacity` **after the complete
RGB/depth backward and before finite checks and Adam**. Return separate GPU loss
scalars as well as updating gradients. Add an explicit loss-only mode and
persist both weights in the training recipe/checkpoint compatibility check.

This closes a substantive, currently absent objective/gradient contract without
requiring a new renderer, stochastic strategy, tensor runtime, or optimizer
representation. It can be qualified independently on CPU, Apple GPU, and small
extracted pinned CUDA kernels. It must initially retain the experimental native
default of disabled regularization unless an explicit new recipe selects it.

**This is not the missing MRNF strategy.** Pinned `mrnf_defaults()` and
`igs_plus_defaults()` set both regularization weights to zero; MCMC inherits
0.01/0.01. MRNF separately applies parameter decay at refinement events. If the
priority is specifically MRNF training behavior rather than the smallest
substantive parity slice, the next larger package is schedule/SH activation,
independent optimizer counters, bounds, and densification statistics. Adding
these two losses alone cannot fix the native strategy mismatch or be assumed to
improve the tank experiment.

## Verified present baseline, with evidence limits

- Native CLI now dispatches uint8 L1 / mixed L1-SSIM paths, metric depth forward
  and loss, then `op.backward(uniforms, depth.get())` before dense FP32 Adam:
  `src/training/vulkan/train_main.cpp:430–456`.
- The two depth hooks are correctly ordered around projection:
  `src/training/vulkan/operations.cpp:194–199`. The new metric depth objective
  remains distinct from CUDA anchored inverse-depth supervision; the native
  report explicitly sets `cudaParityQualified=false` at `train_main.cpp:487`.
- Existing coordinator evidence `ctest-depth-uint8-targeted.log` records 5/5
  passes, including `mac_training_depth` in 4.03 s, CLI, GPU numerics, SSIM and
  joint Adam. This audit read the log; it did not rerun anything or qualify the
  coordinator's subsequent real-data training.
- `apple-cuda-uint8-fixed.json` records **zero gradient mismatches**, zero maximum
  gradient error and 1.4901161193847656e-08 scalar loss error for both bounded
  float32 and uint8 L1 cases. The same file retains exact joint8/joint16 packed
  bytes over three updates in its bounded fixture. Native uint8 residual code
  explicitly uses FMA/FTZ (`shaders/loss.slang:27–34`, `shaders/ssim.slang:54`).
  This does not qualify all photometric layouts, masks, SSIM, or complete Adam.
- The trainer still uses fixed rates (`train_main.cpp:333–336`), one global Adam
  step value for all six groups (`operations.cpp:209–218`), and only
  `fixed-count` / `gradient-refine` policies (`train_main.cpp:169–171`). It does
  not call the standalone MRNF schedule helper. `operations.hpp:13–33` exposes
  no regularizer, and the inspected training loop contains no scale/opacity
  regularization call or CLI option.

`docs/MAC-TRAINING-STATUS.md` and the frozen inventory retain older statements
about unimplemented depth / the 83 uint8 mismatches. Treat the inspected source
and the later named evidence as the bounded update; do not upgrade all 41
inventory rows to complete. The full CUDA application and matched full training
have not been established by these extracted-kernel results.

## Exact next-slice contract

Let N be the current number of stored Gaussians, `s[i,c]` their raw log-scales,
and `o[i]` their raw opacity logits. For nonnegative weights ws and wo:

```
Ls = ws / (3*N) * sum(i,c, exp(s[i,c]))
Lo = wo / N     * sum(i, sigmoid(o[i]))

grad_scaling[i,c] += ws / (3*N) * exp(s[i,c])
grad_opacity[i]   += wo / N * sigmoid(o[i]) * (1 - sigmoid(o[i]))
```

These are activated-scale/opacity L1 penalties with derivatives in **raw**
parameter space. They are not raw-logit L1, squared penalties, weight decay,
covariance penalties, or MRNF's explicit parameter-decay operator.

### Pinned authorities

All paths here are repository-relative; line numbers refer to the pinned
contents, verified against Git blobs as recorded at the end of this report.

| Pinned source anchor | Consequence |
|---|---|
| `src/training/kernels/regularization.cu:21–51,79–106` | Scale: exp(raw), additive gradient, full reduction; `n` is the scalar element count (3N). |
| Same file `:117–147,175–202` | Opacity: sigmoid(raw), additive sigmoid derivative; `n` is N. |
| Same file `:58–76,154–172` | Reported loss is weight times the mean, not a sum or half-squared error. |
| `src/training/losses/regularization.cpp:16–39,99–122` | Public wrappers return a zero scalar for disabled weights or empty tensors; enabled forward validates CUDA placement and matching parameter/gradient shapes. |
| Same file `:59–91,142–174` | Loss-only paths pass null gradients to the kernels. |
| `src/core/parameters.cpp:289–312` | Training configuration rejects invalid nonnegative fields, including both weights. Keep finite/nonnegative CLI validation even though low-level wrappers use `weight <= 0`. |
| `src/training/rasterization/fastgs/rasterization/include/kernel_utils.cuh:375–382,406–414` | Fused backward uses the same raw-parameter derivatives and element-count normalization. |
| `src/training/rasterization/fastgs/rasterization/include/kernels_backward.cuh:72–109,128–140` | Fused scalars cover all in-range primitives; **invisible Gaussians still receive regularizer gradients**. Do not apply screen visibility, contributor, depth-target, or image masks to these losses. |
| Same file `:363–366` | Scale regularizer is added to the geometric derivative; it is not substituted for or multiplied by it. |
| `src/training/trainer.cpp:5797–5827,5829–5867` | Normal FastGS backward fuses the terms; frozen/non-backward FastGS uses loss-only evaluation to preserve valid reporting. |
| Same file `:7025–7072` | Reported training loss includes these terms; the unfused path computes and accumulates their gradients separately. |
| `src/core/include/core/parameters.hpp:143–144`; `src/core/parameters.cpp:503–506,525–526,541–542` | Base/MCMC defaults are .01/.01; MRNF and IGS+ defaults override both to zero. |

Subtleties that the implementation must preserve:

1. **No renderer scale cap in this loss.** The pinned loss uses `exp(raw)` even
   above raw scale 20; copying `exp(min(raw,20))` from projection would silently
   change both objective and gradient. Test an above-cap finite value separately
   from overflow. Keep finite checks; do not silently clamp nonfinite results.
2. Normalize by scalar counts 3N and N, not by visible Gaussians, capacity,
   padded SH slots, valid depth pixels, or the pre-refinement Gaussian count.
   If future soft-delete strategies retain slots, reproduce the pinned buffer
   contract rather than replacing N with an inferred active count.
3. Existing RGB/depth adjoints must survive the addition. Projection currently
   overwrites raw gradients, and Adam consumes/clears them: placement matters.
4. Scalar losses must use the same **pre-update** parameters as their gradients.
   Keep separate scratch scalars so photometric/depth losses are not overwritten.
5. Loss-only mode must not mutate gradients or optimizer state. Disabled/empty
   cases must explicitly return zero, not a stale scalar from a prior call.
   CUDA low-level launchers return early without writing outputs; the wrapper
   supplies the zero. Match the public observable contract.
6. Freeze/crop update suppression belongs to optimizer masks/rates, not a new
   visibility denominator in the regularizer. Native full freeze/crop behavior
   remains a separate missing integration contract.

### Proposed implementation boundary (not implemented by this audit)

Suggested bounded assignment:

- New `src/training/vulkan/regularization.hpp` and `.cpp`: Session-owned GPU
  operation, shape/weight/alias validation, persistent loss/reduction scratch;
  explicit accumulate-versus-loss-only mode. No renderer or projection edits.
- New `src/training/vulkan/shaders/regularization.slang`: scale/opacity scalar
  objectives and raw-gradient additions, plus GPU reduction/finalization.
- New `tests/mac_training_regularization_reference.cpp`: independent double
  scalar objectives/analytic derivatives and CPU finite differences only.
- New `tests/mac_training_regularization_gpu_test.cpp`: real GPU loss/gradient,
  additive/full-backward/Adam/topology-boundary tests, referencing independent
  test math rather than duplicating shader expressions as the only oracle.
- New `docs/MAC-REGULARIZATION-ABI.md`: formulas, layouts, exact supported phase,
  source pin, observed checks, and unresolved full-trainer limitations.
- Coordinator-owned seams only: `cmake/MacTraining.cmake` registration;
  `src/training/vulkan/train_main.cpp` explicit weights, recipe identity,
  dispatch/finite checks/reporting; optionally `operations.hpp/.cpp` if the
  coordinator prefers an Operations wrapper. Checkpoint weights can initially
  ride the existing versioned recipe; avoid changing wire layout unnecessarily.
- Separate later oracle assignment: `tools/training_parity/prepare_oracle.py`,
  `cuda_runtime_oracle.py`, and evidence generation. Do not fabricate new CUDA
  results or edit the pinned production CUDA files to make a comparison pass.

Exclude MRNF/MCMC/IGS strategy changes, normal flattening, sparsity, masks/ROI,
optimizer codec conversion, renderer changes, and real-data reruns from this
first implementation assignment. Keep a constructor/API seam compatible with
`Regularization(Session&)` and `apply(weights, mode)` returning two GPU scalars;
final naming belongs to the coordinator.

One small host operation and one Slang source with gradient/loss and reduction
entries are sufficient. Each scalar parameter has one writer, so additive writes
need no float atomics if this pass is ordered after backward and before Adam.
Use existing tagged storage barriers, GPU reductions, persistent scratch, bounded
dispatch sizes and the common allocation budget. CPU code may validate shapes
and schedule dispatches; it must not sum losses, activate tensors, or update
training gradients as a fallback.

Suggested seam:

```cpp
op.backward(uniforms, depth.get());
// Add raw gradients and return two pre-update GPU loss scalars.
auto reg = regularizers.apply(scale_weight, opacity_weight, /*accumulate=*/true);
// Include reg scalars + final raw gradients in finite checks.
// Preserve photometric, depth, scale and opacity components in progress/report.
op.require_finite(...);
// Existing screen-gradient refinement accumulation remains separate.
op.optimize(step, rates);
```

The coordinator should choose the final API/owned files. Add explicit CLI/config
weights, record them in the recipe (`train_main.cpp:336`) and its checkpoint
identity comparison (`:347–350`), and include them in report provenance. Do not
rename the experimental strategy or switch to MCMC defaults as a side effect.

## Independent acceptance for regularizers

All items below are **proposed tests**, not executed results. Use three distinct
authorities: analytic/double CPU reference, actual Apple GPU code, and actual
pinned CUDA code. A GPU shader copied into a CPU reference is not independence.

| Gate | Achievable test and acceptance |
|---|---|
| Independent CPU objective/gradient | A test-only double implementation of the two displayed scalar objectives; central finite differences of raw scale and opacity. Use smooth scale/logit ranges first, signed zero and deterministic nonuniform inputs. Verify 3N versus N explicitly. |
| GPU forward + analytic comparison | N=1,31,32,33,85,86,255,256,257,513 plus one grid-stride case beyond 1024*256 scalar elements. Compare separate loss scalars and every gradient component against CPU. A standalone contiguous test need not render images. |
| Numerical GPU gradient | Small N=3 or 7: perturb each raw parameter, obtain fresh GPU loss-only scalars for ±h, compare central differences to GPU additive gradients; use two h values to detect fp32 cancellation. Do not use saturated-logit finite differences as proof of a tiny derivative. |
| Additivity and ownership | Start gradients with deterministic nonzero sentinels; verify output equals sentinel plus analytic regularization. Repeat once to verify exactly twice the increment. Loss-only must leave gradient bytes and all six parameter/moment groups unchanged. Test no buffer aliasing and correct declared buffer extent. |
| Offscreen/culled primitive | Render a scene with one visible and one behind-camera/offscreen Gaussian. Zero image adjoints, invoke full backward and regularization. Both scale/opacity rows must receive the expected regularizer; xyz/rotation/SH remain unaffected by that pass. |
| RGB + depth coexistence | On a small smooth scene, verify combined raw gradients equal separately measured RGB/depth gradients plus analytic regularization. Hold order/visibility fixed. Scalar total must equal the separate pre-update components. |
| Disabled/empty/failure | Weight=0 and N=0 return zero after a prior nonzero run, with no parameter/gradient changes; nonfinite/negative weights, bad shapes, insufficient buffers and aliases reject before mutation. Scale raw=21 must use exp(21), not exp(20); raw=90 tests finite refusal before optimizer/artifact completion. |
| Saturation/precision | Opacity logits around ±20 and ±80 must follow fp32 sigmoid saturation without NaN; audit differences from the double reference as saturation behavior, not a blanket wider tolerance. Match CUDA's compiled fast-math behavior with recorded compiler flags. |
| Optimizer transition | Initialize nonzero moments and known raw parameters; one reg-only and several combined updates must match an independent CPU Adam recurrence, with the already-declared dense-FP32 epsilon/correction semantics. Gradient clearing must occur once, after consumption. This qualifies native integration, not the quantized production optimizer. |
| Topology + resume | After changing N through the existing test topology path, normalization uses the new live count. Save/resume with identical weights must reproduce the continuous run within declared native numerical limits; changed weights must reject the old recipe. |
| Pinned CUDA oracle | Extract the exact `fused_*_regularization_kernel` and final reducers plus their pinned block-reduction dependencies. Record excerpt hashes, compiler/options, device and actual outputs. Compare standalone CUDA output/gradient to CPU and Apple for the same byte-identical inputs. No fabricated fixtures or installed-version substitution. |

Suggested initial thresholds for moderate non-saturating inputs: per-gradient
`abs_error <= 2e-7 + 3e-5*abs(reference)` and scalar
`<= 2e-7 + 3e-5*abs(reference)`; central GPU differences may need
`2e-5 + 3e-3*abs(reference)` at well-chosen h. These are proposed starting
criteria, not measured guarantees. Include scaled-gradient diagnostics
`N/weight * increment` (or `3N/weight`) so a large N cannot pass on an absolute
tolerance while every real gradient is missing. Zero/stale/unchanged-byte tests
are exact. Keep above-cap scales and saturation fixtures separate, using
relative/ULP analysis and the pinned CUDA outcome rather than these moderate
absolute thresholds. Fail unexplained discrepancies before widening tolerances.

`tests/test_fused_reg_loss.cpp:102–147` is useful existing CUDA integration source:
it compares fused scalars with loss-only kernels at relative delta <1e-5. It does
**not** replace independent CPU derivatives or Apple GPU tests; its two scalar
implementations share CUDA machinery. Its allocation test at `:155–199` also
suggests checking steady-state scratch reuse. The existing bounded NVRTC oracle
in `tools/training_parity/cuda_runtime_oracle.py` is a feasible future extraction
route; this audit neither contacted that host nor ran its code.

Completion label after these gates: **bounded Gaussian scale/opacity
regularization qualified for the declared native path**. Full regularizer
feature parity additionally needs the pinned trainer's freeze/auxiliary phase
gating and complete configuration surface. Full training parity remains false.

## Strategy prerequisites and next order of work

### 1. Schedule, SH activation and update counters

The existing `src/training/vulkan/schedule.hpp:19–36` already describes MRNF rates
and actual completed means updates, but the native loop does not use it.
Integrate an explicitly named schedule mode, active SH degree, per-group update
counters and persisted state before calling any policy MRNF-compatible.

Pinned anchors:

- `src/training/strategies/mrnf.cpp:1905–1916`: update/zero-grad precede rate
  decay, with strict `iter < iterations`; means LR depends on median scene
  bounds (`:1831–1858,1902`). A short horizon is not interchangeable with the
  native unconditional one-update-per-iteration policy.
- `src/training/optimizer/adam_optimizer.cpp:483–504,781–785,811–832`: SH-rest
  waits until iteration >1000 and active coefficients >0; skipped steps also
  skip that group's moment update and bias-correction counter. Native
  `operations.cpp:209–218` currently passes the same global step to every group.
- `src/training/vulkan/shaders/adam.slang:35–43`: zero learning rate still
  updates moments; it is **not** a substitute for the pinned warmup skip.
- `src/training/trainer.cpp:5734,7269`: FastGS and unfused paths invoke the
  strategy hook in different phases. `fast_rasterizer.cpp:841–842` commits
  fused Adam during backward. Select and document the intended source path;
  do not apply the unfused terminal guard to a fused update already committed.

Acceptance: independent scalar schedule traces plus GPU parameter/moment checks
at labels 999/1000/1001, changed SH intervals, degree 0..3, horizon H-1/H/H+1,
changed bounds, explicit freezes, and resume immediately around every boundary.
Verify counter values and unchanged SH-rest bytes, not only final rendered loss.
Host schedule tests alone do not establish those GPU transitions.

### 2. Correct strategy statistics, bounds and random inputs

Native `refinement.cpp:30–41` and `shaders/refinement.slang:17–23` accumulate
maximum normalized projected-gradient norms. That is an experimental signal,
not pinned MRNF/MCMC/IGS+ statistics. With depth enabled it sees the combined
screen adjoint; equivalence to a pinned photometric importance signal must not
be presumed.

Pinned MRNF folds densification/visibility statistics and frozen masks at
`mrnf.cpp:855–872`, computes active/trainable percentile bounds at
`:1831–1902`, and requests Gumbel top-k at `:1131–1133,1175–1177`.
`mrnf_kernels.cu:234–290` supplies percentile bounds; `:307–348` supplies
Philox-based random keys. It is not the native stable deterministic top-k.
MRNF noise uses a wall-clock-derived seed at `mrnf.cpp:1599–1612`; a CLI seed
alone cannot support a claim of bit-identical stochastic trajectories.

Acceptance: independent CPU per-pixel-to-primitive statistic fixtures; opposite
signed screen contributions that cancel in a sum but not an absolute-gradient
statistic; zero visibility, frozen rows, multi-view window reset and partial
blocks. Use tiny sorted-coordinate fixtures for percentiles/outliers and all
active/frozen combinations. For stochastic tests, capture/inject identical
random variates into a test seam to check transitions, and separately test the
source RNG distribution/seed contract. Do not present a new RNG as exact CUDA.

### 3. Representation and topology state before full strategy names

Native dense FP32 Adam and topology are useful infrastructure, but the pinned
Gaussian optimizer uses joint16 for means/scale/rotation/opacity/DC and joint8
for SH-rest (`adam_optimizer.cpp:350–366`). SH-rest values have separate q16
storage and the update is fused-only at this pin (`:549–555,786–793`). Existing
contiguous codec fixtures do not prove swizzled value/moment remapping, bound
re-encoding, partial blocks or mutation safety.

Qualification must cover N around 31/32/33 and 255/256/257, physical versus live
size, SH degrees, frozen/crop-zero rows, retained/reset moments, bounds containing
exact zero, free-slot reuse, growth and prune across codec blocks. Each mutation
needs an independent CPU decoded-state reference, GPU transitions, and then
pinned CUDA traces before full strategy/checkpoint parity is claimed.

### 4. Strategy-specific transitions

| Strategy | Missing semantics and exact pinned anchors | Bounded acceptance before full training |
|---|---|---|
| MRNF | Noise/refine/SH ordering `mrnf.cpp:817–887`; strict refine gate `:897–899`; soft-prune, optimizer resets, replacement/growth, decay and window reset `:930–1006`; percentile bounds and LR scale `:1831–1902`. | Tiny deterministic state traces across start/grow-stop/refine-stop/cap boundaries, zero candidates, frozen/free slots, and same captured random inputs; compare parameters, active/free masks, moments and statistics after every stage. |
| MCMC | Opacity-weighted dead/live relocation and sampling `mcmc.cpp:212–321`; swizzled copies and optimizer resets `:338–407`; max-error statistics `:722–750`; noise every iteration and scheduler `:796–814`; strict refine gate `:954–957`. | Hand-computable relocation multiplicities with supplied sample indices, conservation/correction equations, zero/one-live rows, min-opacity and zero-rotation cases, then GPU sampling/state and source RNG checks. Native split-only growth is not equivalent. |
| IGS+ | Edge/error-driven densification and LAS `improved_gs_plus.cpp:352–483`; free-slot placement `:582`; opacity prune/reset and inclusive refine boundaries `:738–802`; soft-delete/reset `:913–1016`. | Independent score/budget fixtures, allocation limits, prune/reset boundaries and remapping; qualify edge raster scores separately before comparing densification choices. |

MRNF decay is a small possible **subsequent primitive**, but not a loss:
`mrnf_kernels.cu:130–139` subtracts `opacity_decay*(1-train_t)` in activated
opacity space, clamps then takes logit, and multiplies activated scales by
`1-scale_decay*(1-train_t)` before floor/log. Frozen rows skip it. It runs after
growth/cap enforcement during refinement (`mrnf.cpp:996–999,1615–1631`). Do not
replace it with Adam weight decay or add it every iteration. The expression
`1.f-1e-12f` rounds to 1 in fp32: tests at saturation must expose the source's
behavior, not silently invent a different finite logit clamp. Qualifying this
primitive alone still leaves its triggering/lifecycle unresolved.

Normal flattening is another distinct later primitive:
`kernel_utils.cuh:385–403` uses exp(min raw scale) normalized by N with
deterministic lowest-axis tie selection. The trainer gates it on started normal
supervision (`trainer.cpp:5790–5805`). Do not bundle it into the two general
regularizers or claim normal parity without normal outputs/adjoints and phase
semantics.

## Remaining roadmap, without a full-parity claim

The 41-group inventory in `tools/training_parity/catalog.py:6–88` still defines
full scope. The next sequence is regularizers, then schedule/SH/counter state,
then correct statistics/bounds/random inputs and representation/topology
prerequisites, then complete named strategies. Independent work remains for
FastGS/GUT/edge and multi-wave/camera parity; anchored depth, normals, masks/ROI;
bilateral/PPISP/controller/sparsity; full Tensor API, loaders/initialization,
backgrounds/tiles; and native `.resume`/`.licht`, live control, export/runtime
and CUDA-support contracts. Existing native substitutes do not close these rows.

The seven acceptance gates remain pinned CUDA reference, Apple implementation,
forward numeric, backward/state transition, edge/failure behavior,
checkpoint/resume where applicable, and end-to-end training (catalog's `GATES`).
Keep source/device/compiler/dataset/build identities with each result. A release
version label is not the source pin.

System acceptance still requires the matching pinned CUDA application and
Apple implementation across supported combinations and independent seeds,
held-out photometric metrics, independently calibrated metric depth plus valid
coverage, resume behavior, artifact validation and measured runtime/memory.
The ledger's 0.3 dB PSNR / .01 SSIM / 5% valid depth targets are proposed system
gates, not achieved results. The coordinator's paired depth experiment must be
assessed from its completed evidence; this audit makes no claim about its result.

## Read-only provenance

The following snapshot metadata is appended by the audit writer. Working-tree
inspection is non-atomic because the coordinator can continue editing/running;
the pin remains immutable. SHA-256s identify the files actually read for this
snapshot, not a promise that a subsequent central build uses unchanged bytes.

Snapshot UTC: 2026-09-20T20:25:27+00:00

All 15 pinned files below compared **byte-identically** to `git show 02f40876803a2cfb78c9602be2dc05a4e433280f:PATH`; no pinned file was changed.

- `src/training/kernels/regularization.cu`
- `src/training/losses/regularization.cpp`
- `src/training/losses/regularization.hpp`
- `src/core/parameters.cpp`
- `src/core/include/core/parameters.hpp`
- `src/training/rasterization/fastgs/rasterization/include/kernel_utils.cuh`
- `src/training/rasterization/fastgs/rasterization/include/kernels_backward.cuh`
- `src/training/trainer.cpp`
- `src/training/rasterization/fast_rasterizer.cpp`
- `src/training/optimizer/adam_optimizer.cpp`
- `src/training/strategies/mrnf.cpp`
- `src/training/strategies/mcmc.cpp`
- `src/training/strategies/improved_gs_plus.cpp`
- `src/training/kernels/mrnf_kernels.cu`
- `tests/test_fused_reg_loss.cpp`

| Observed native source / existing evidence | SHA-256 |
|---|---|
| `src/training/vulkan/operations.cpp` | `3a8c019755146c8ebd712d6582af5eac13b9b414fadf84997243f9bc7c144fcb` |
| `src/training/vulkan/operations.hpp` | `2d4587ab9b25156cbab46689f69b79073061f056a6c516891ade2ebfd86b58b4` |
| `src/training/vulkan/train_main.cpp` | `f5bf34ce8d065dcd32068b731345041695ad86b73a34361d1d389551210d063e` |
| `src/training/vulkan/depth.cpp` | `db1e2db3f485b4f88fe7b1839ac2fff48ae675d5d1631f424c4c3a3b73060152` |
| `src/training/vulkan/shaders/depth.slang` | `e1ed01a8cecf35dfe936bf3e7f807fe3ecadc55852d8bda4c0066c8e068778f9` |
| `src/training/vulkan/shaders/loss.slang` | `781d98d807c51a2153d931b55824f5fda8be200d13985c12f64af44340662c9c` |
| `src/training/vulkan/shaders/ssim.slang` | `81cf139ea63f802442a7d706297408fde7a5d4b739a1c88a571bcb6e4303ee83` |
| `src/training/vulkan/refinement.cpp` | `ec92fbe87082bedb8de6f285d10e836cfc623e5535b35ad3ea1a6bbc642732dc` |
| `src/training/vulkan/schedule.hpp` | `e53f44c8f72c5d1f5d7ae602a33fdd2a49dc181565b2e2565eb6659002bce038` |
| `tools/training_parity/catalog.py` | `b473493c487ac9a1a4780fe86b7e3baeeb222c4edfe81389fa84bcb7635cb8d6` |
| `training-evidence/ctest-depth-uint8-targeted.log` | `aa1b79e5f85627c2359ad1f57856f7da4ce11d43f656b24b5de9f30a619863cd` |
| `training-evidence/apple-cuda-uint8-fixed.json` | `679a75bada1aa2dfa272409aa2e60bd7196de0626a0fc6e11dfd91f1441d198b` |
