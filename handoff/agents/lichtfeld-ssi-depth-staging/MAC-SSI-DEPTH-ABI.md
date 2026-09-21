# Staged SSI depth foundation — resolved-anchor loss

Candidate only, pinned to `02f40876803a2cfb78c9602be2dc05a4e433280f`. All authored files and validation outputs are under `/Users/ben/work/lichtfeld-ssi-depth-staging`. No fork, central build, Studio, freeze, existing expected-camera-z depth, or CUDA oracle evidence files were changed. No Apple GPU or remote CUDA execution occurred.

This segment implements the **shared per-image loss and two adjoints for already resolved camera anchors**. It supports the disparity-space and depth-space models used by `ssi`, `ssi-disparity`, and `ssi-depth`. It does **not** implement startup point projection, RANSAC fitting, dataset-wide automatic mode/sign selection, sidecar loading, or trainer integration. Calling `Mode::SSI` requires an anchor already resolved using that startup pipeline; there is no per-render scale/shift regression, ordinary L1 replacement, or guessed anchor. This is a foundation, not full depth/trainer parity.

## Source authority

All line anchors below refer to the pinned commit, not mutable checkout line numbers. `validation/source-provenance.json` records full-file SHA-256 and Git blob IDs. Pinned copies of the loss kernel/header and reduction helper are retained under `validation/pinned/` for future actual CUDA oracle work.

| Source | Anchors and authority |
|---|---|
| `src/training/kernels/depth_loss.hpp` | 12–30 modes/diagnostic slots; 36–45 constants; 46–67 startup anchor schema; 115–141 loss interface and quantization units |
| `src/training/kernels/depth_loss.cu` | 20–109 block count, validity, robust functions, double reductions; 111–259 primary/inverse statistics and alignment; 261–433 samples/loss/adjoints; 436–628 projection/RANSAC; 632–651 final scalar; 653–655 partial sizing; 657–742 sample collection; 744–844 startup fitting; 846–983 weighted/unweighted launch wrapper |
| `src/training/include/lfs/core/warp_reduce.cuh` | 30–37 xor warp sum; 109–131 two-stage block sum, 32-lane xor order |
| `src/training/trainer.cpp` | 418–474 mode mapping/selection; 2305–2455 initial-geometry/sidecar fitting and dataset resolution; 6384–6508 depth availability, tensor preparation, ROI and decay; calls require a valid resolved anchor |
| `src/training/depth_anchor/depth_anchor_cache.cpp/.hpp` | Startup cache/fingerprint/provenance boundary; read for contract, not ported |
| `src/core/include/core/parameters.hpp` | Source defaults belong to trainer configuration, not implicit module parameters |
| `src/training/CMakeLists.txt` | 67/71 release CUDA `-use_fast_math`; relevant to outstanding numerical qualification |
| `docs/MAC-TRAINING-PARITY.md` | `depth` inventory: initial-geometry anchors, sidecar fit, multi-view resolution, disable/fallback/decay and gradients; standalone loss does not complete that inventory |

## API and storage

Namespace `lfs::training::vulkan::ssi_depth`. One noncopyable `Foundation(Session&)` per Session; Session outlives it. Kernel registration happens once. `evaluate` is synchronous and must run outside a command batch. No CPU per-pixel training routine is present; the independent CPU code and the CPU inclusion of integer helpers exist only in `mac_ssi_depth_test.cpp`.

```cpp
void Foundation::evaluate(
    Plane depth_accum, Plane alpha_accum, Plane target,
    const Plane* pixel_weight, const ResolvedAnchor* anchor,
    Parameters parameters,
    Buffer<float>& grad_depth, Buffer<float>& grad_alpha,
    Buffer<float>& loss, Buffer<float>* diagnostics = nullptr);
```

- `Shape { size_t height, width; }`; all input planes are exactly contiguous Float32 HW, row-major, index `y*width+x`. Contiguous 1HW can be metadata-squeezed before calling. Each `Plane` is `{const Buffer<float>& data, Shape shape, DType dtype}`. UInt8, Float16, unknown dtype, mismatch, strides/batches/channels and empty maps refuse. There is no byte conversion or resize in this module.
- `depth_accum` is **raw rasterizer depth accumulation**, and `alpha_accum` the matching alpha accumulation. Do not feed the existing experimental expected-camera-z output without proving its producer contract; normalizing twice is wrong.
- `pixel_weight` is optional Float32 HW. The pinned trainer passes its ROI weight, not the photometric mask by default. Caller supplies the exact prepared weight; the module does not compose a user mask or invent a weighting route.
- `ResolvedAnchor { bool valid; Model model; float scale, shift, floor; }`, with `Model::Disparity=0`, `Depth=1`. Negative scales are permitted. Null or `valid=false` supplies source wrapper values model/scale/shift/floor=0, disables final loss/adjoints, and still computes primary diagnostics.
- `Parameters { Mode mode; float loss_weight, gradient_term_weight, quantization_step; }`; all fields are explicit. `Mode::SSI=0`, `SSIDisparity=1`, `SSIDepth=2`. Forced mode/model mismatch refuses. SSI accepts either **already resolved** model; it never chooses the larger per-image correlation.
- Loss and gradient weights must be finite and nonnegative. Quantization step must be finite; negative values clamp to zero as the pinned wrapper does. Units are prior units: source camera metadata supplies `1/255`, `1/65535`, or `0` as appropriate. No default is inferred.
- Caller allocates exact live extents: `grad_depth[N]`, `grad_alpha[N]`, `loss[1]`, optional `diagnostics[10]`, all Float32. Gradients overwrite; accumulation into rasterizer adjoints belongs to the parent.
- Diagnostic indices: `0 valid`, `1 model`, `2 scale`, `3 shift`, `4 floor`, `5 inv_norm`, `6 sum_alpha`, `7 active_count`, `8 mean_expected_depth`, `9 sigma_p`. When nonfinite anchor scale/shift disables the source, those two diagnostic slots intentionally preserve the supplied nonfinite values; they are metadata, not a valid numerical loss result.

`sizes(HW)` returns `{pixels=N, groups=G, partial_words=6G, workspace_words=2N+6G+12}`, where `G=min(ceil(N/256),1024)`. Positive dimensions and `N <= UINT32_MAX/4` are required, with overflow-safe shape multiplication. The byte-addressing bound is stricter than CUDA's size_t loop. Vulkan storage-range and view checks apply independently. Workspace is private, persistent and grows without shrinking its allocations; each call resets live sizes and status. Its live payload is `(2N+6G+12)*4` bytes plus the existing allocation/staging overhead and any retained larger capacities. Caller outputs are additional. The Session ledger enforces real allocation limits, not just this estimate.

The implementation stores positive IEEE binary64 **bits** in private uint64 storage, using integer arithmetic on GPU. It does not require Float64, Int8, or Int16 Vulkan features. Existing Session explicitly requires/enables `shaderInt64` (`src/gpu/vulkan_context.hpp:113–134`). Three SoA partial planes hold `uint64[3G]`, transported by `Buffer<float>` as `6G` words; these words are never numerically interpreted as floats. Diagnostics are a separate 10-float buffer, so source `partial_sums+10` packing is not a public binding ABI here.

## Exact source objective and detachment

An eligible pixel has `t>0`, `alpha>1e-3` (strict), and finite `t`, raw depth and alpha. Optional weight is its supplied value only when finite and strictly positive; otherwise zero. Weights above one are not clamped. Nonfinite/negative/zero prior values, nonfinite rendered values, and invalid weights **skip that pixel**, rather than refusing the whole image. Negative raw depth is eligible and clamped to zero for expected depth.

Primary sums use **double products and accumulation**:

```
A = Σ double(alpha) * pixel_weight
E = Σ (double(alpha) * pixel_weight) * float(max(raw_depth, 0) / alpha)
count = number of eligible positive-weight pixels
initial_floor = max(1e-8f, .05f * float(E/A))  // when A>0, else mean=0
finals.sum_alpha = float(A)                  // intentional source rounding
```

Inverse statistics use anchor floor if positive, otherwise initial floor. `e=max(raw_depth,0)/alpha` and `p=1/(e+floor)` are Float32. Double sums accumulate `double(alpha)*w*p` and `double(alpha)*w*p*p` over the primary-valid set. Alignment is valid only when primary A>0, anchor floor>0, and anchor scale/shift finite. For a valid anchor:

```
D = double(finals.sum_alpha)    // NOT the original unrounded double A
mean_p = sum_aw_p / D
var_p = max(sum_aw_pp / D - mean_p*mean_p, 0)
sigma_p = float(sqrt(max(var_p, 1e-20)))
inv_norm = float(1 / D)
floor = anchor.floor
```

The per-pixel **loss** gate additionally requires `fit=scale*t+shift > 0`. Pixels with nonpositive fit still contribute to statistics/normalization. For model0, target inverse depth `d=min(fit,1/floor)` and corridor `delta=.5*max(qstep,0)*abs(scale)`. For model1, `d=1/(fit+floor)` and `delta=half_step*d*d`. The loss-stage alpha weight `wa=alpha*w` is a **float** product, unlike the double statistics product.

Define `B(r,delta)=sign(r)*max(abs(r)-delta,0)` with zero chosen at equality, `S=1/(2*sigma_p)`, `rho(x)=.5*x*x/(1+x*x)`, `psi(x)=x/(1+x*x)^2`. The objective is

```
loss_weight * inv_norm * float(
    Σ double(wa_i) * rho(B(p_i-d_i, delta_i)*S)
  + double(gradient_term_weight) *
    Σ_(right/down valid edges i,j) double(min(wa_i,wa_j)) *
      rho(B((p_j-p_i)-(d_j-d_i),delta_i+delta_j)*S))
```

Only right/down edges contribute loss. All four neighbors contribute each pixel's adjoint; order is right, down, left, up. There is no border wrapping, area normalization, or edge-count normalization. There is **no reachable multi-scale pyramid** in this pinned loss/wrapper/trainer path: gradient alignment is full resolution, one pixel apart.

Let `gp_i` be the derivative of point plus gradient terms with respect to `p_i`, **before** the scalar `loss_weight*inv_norm`. The source emits

```
g = loss_weight * inv_norm * gp_i * (-p_i*p_i)
grad_depth = g / alpha_i
grad_alpha = -g * e_i / alpha_i
```

Anchor, floor, sigma, inv_norm, alpha weights, minimum edge weights, target mapping, corridor widths and validity gates are **detached**. Do not differentiate the fit or weights. Source also omits the derivative of `max(raw_depth,0)`: an eligible negative raw depth can have nonzero raw-depth gradient while its alpha gradient is zero. Tests check that source adjoint explicitly, rather than pretending a finite difference through the clamp should match it. Positive-depth finite differences freeze all detached quantities and perturb the real-valued inverse-depth path.

No valid primary pixels → valid=0 and zero scalar/adjoints. Missing/invalid anchor, nonpositive floor, or nonfinite anchor scale/shift also disable the final objective. A zero variance uses `sqrt(1e-20)`, not epsilon added to the normalizer. All three losses share this same normalizer and robust penalty; mode changes the resolved target model.

## Refusals and numerical policy

Metadata validation precedes allocation/dispatch: exact HW/dtype, live sizes, nonnull backing, view bounds/capacity, offset alignment, storage range, known mode/model and allowed scalar domains. All output/input and output/output aliases are forbidden by VkBuffer identity, **including disjoint views**; read-only inputs may alias each other. An infinite or NaN anchor floor refuses. This is a bounded finite-anchor restriction beyond the mechanical source wrapper (which disables NaN floor and can proceed with positive infinity). Negative loss/gradient weights also refuse; they are outside the trainer's positive-weight route.

All six passes write private buffers. One 32-bit atomic status word is read back after completion. Only status=0 permits transfer copies to caller outputs. No pixel arrays, statistics or loss scalars are read by the production CPU path. Metadata, allocation/budget and detected arithmetic failures preserve all caller outputs, including diagnostics. Driver/device loss during publication is not an atomic hardware transaction guarantee.

The GPU marks active arithmetic overflow/nonfinite intermediates and results, including expected-depth division, sum-alpha conversion, inverse denominators, affine fit, weighted alpha, corridor, robust squared residual, adjoints and final loss. It refuses instead of publishing NaN/Inf. These exclusions are observable differences from raw CUDA kernels on extreme finite inputs and are tested as refusals, **not treated as CUDA zeros**. Exception: the source robust-psi squared denominator can overflow to positive infinity while producing a meaningful zero derivative; that zero is preserved. Underflow to zero is not blanket-refused. Per-pixel NaN/Inf values excluded by source validity gates are still skipped, as above.

Software binary64 supports positive finite **normal** values and zero with round-to-nearest/even for add, multiply, divide, square root, clamped subtraction and Float32 conversion. All finite source float-derived nonnegative statistics fit this range; unsupported exponent range or invalid division flags status. There is no training CPU fallback. Reductions reproduce source grid-stride order, 256 threads, 32-lane xor steps 16/8/4/2/1, then an 8-warp sum in the first logical warp; they do not depend on Apple's physical subgroup width.

**Numerical qualification remains open.** Staged shader compilation uses `-fp-mode precise`; software doubles round each written operator separately. Pinned release CUDA enables `-use_fast_math`, which can contract float and double multiply/adds and changes float reciprocal/subnormal behavior. In particular, CUDA may contract the variance subtraction and multiply-accumulates. This delivery preserves the source formulas and double precision but does **not** claim bit identity with an unexecuted actual CUDA oracle or Apple execution. Near-degenerate variance and fast-math/subnormal boundaries need an actual pinned CUDA capture and Apple comparison before parity gates can change. No discrepancy has been waived: no device comparison was run.

The authored Apple-vs-independent-CPU test policy is fixed in test code: loss `atol=3e-6, rtol=8e-5`; depth/alpha adjoints `5e-6, 2e-4`; diagnostics `2e-6, 8e-5`. Refusal preservation, input bits, padding, absent/zero behavior and metadata checks are exact. Binary64 CPU helper tests require exact native-double result bits; independent frozen-gradient finite differences use `3e-6, 6e-5`. These are foundation sanity tolerances, not a substitute for the parent's later actual CUDA policy.

## Startup contracts excluded from this segment

These are required integration dependencies, not implicit behavior in `evaluate`:

1. Project finite initial points, gate by source AABB/near plane and image bounds, sample positive finite prior. Source collection has capacity262144, stride=max(1,num_points/262144), an atomic append order, and requires at least256 pairs. It returns empty on source allocation/launch/readback failure (`depth_loss.cu:436–493,657–742`). No such collection or large readback is in this staged GPU loss.
2. Initial floor is max(1e-8, .05*median camera-z); collect prior `t`, camera-z `z`, and inverse-depth `q=1/(z+floor)`. Reject target variance <=4*1.5e-5. Fit `t→q` and `t→z` with the source robust affine fitter, not ordinary least squares fitted to the current rendered depth (`744–824`).
3. Fitter uses double moments and slope `cov/(var_t+1.5e-5)`, MAD-based inlier threshold, 256 xorshift trials, bounded subsampling, two consensus refits, at least256 inliers, inlier fraction>=.3 and |corr|>=.35. Seeds and ties are source-defined. Both candidates and their correlation/sample count must be retained by the future anchor owner (`496–628,784–819`).
4. Dataset auto selection compares **sum** of absolute candidate correlations across cameras (disparity wins a tie). Select the forced/auto candidate and apply dataset majority scale-sign filtering; tied sign counts do not filter. Missing initial cloud/usable anchors disables supervision. A per-camera winning candidate cannot stand in for this dataset step (`trainer.cpp:2305–2455`).
5. Sidecar path/fingerprint, raw candidate map, fit-attempted state, camera lookup, grayscale Lanczos-2 resize/contiguous preparation, camera quantization metadata and training decay belong to parent integration. The caller passes `loss_weight = configured_weight * pow(.02, min(iter/max(1,total),1))` and gradient weight1 for the pinned trainer route (`6384–6508`). These values are not hidden defaults here.

## Dispatch/binding ABI and parent build additions

Push constants are 64bytes, alignment4, in this order: `uint width,height,n,groups,weighted,anchored,model,reserved` at bytes0–31; `float weight,lambda,quantization,scale,shift,floor,pad0,pad1` at bytes32–63. Reserved/padding zero. Every entry has `numthreads(256,1,1)`. Non-reduce passes launch G groups; reduction/alignment passes launch one. Each row below lists set0 bindings in index order; all buffers use the declared read/write accesses in host code.

| Pass define | Entry / SPIR-V stem (prefix `ssi_depth_`) | Bindings |
|---|---|---|
| 0 | `primary_main` / `primary` | depth R, alpha R, target R, weight R, uint64 partials W, status RW |
| 1 | `primary_reduce_main` / `primary_reduce` | uint64 partials R, finals W, status RW |
| 2 | `inverse_main` / `inverse` | depth R, alpha R, target R, weight R, finals R, uint64 partials W, status RW |
| 3 | `alignment_main` / `alignment` | uint64 partials R, finals RW, status RW |
| 4 | `gradient_main` / `gradient` | depth R, alpha R, target R, weight R, finals R, depth-gradient W, alpha-gradient W, uint64 partials W, status RW |
| 5 | `loss_reduce_main` / `loss_reduce` | uint64 partials R, finals R, loss W, status RW |

Parent copy map:

```
ssi_depth.hpp              -> src/training/vulkan/ssi_depth.hpp
ssi_depth.cpp              -> src/training/vulkan/ssi_depth.cpp
ssi_depth.slang            -> src/training/vulkan/shaders/ssi_depth.slang
mac_ssi_depth_test.cpp      -> tests/mac_ssi_depth_test.cpp
MAC-SSI-DEPTH-ABI.md         -> docs/MAC-SSI-DEPTH-ABI.md
```

Candidate entries for parent-owned `cmake/MacTraining.cmake` (not applied):

```cmake
target_sources(lfs_vulkan_training PRIVATE src/training/vulkan/ssi_depth.cpp)
# Add BEFORE add_custom_target(lfs_training_shaders ...).
set(ssi_depth_pass 0)
foreach(pass primary primary_reduce inverse alignment gradient loss_reduce)
    lfs_training_shader(ssi_depth_${pass} ssi_depth.slang
        -entry ssi_depth_${pass}_main -DSSI_DEPTH_PASS=${ssi_depth_pass})
    math(EXPR ssi_depth_pass "${ssi_depth_pass}+1")
endforeach()
add_executable(lichtfeld_mac_ssi_depth_test tests/mac_ssi_depth_test.cpp)
target_link_libraries(lichtfeld_mac_ssi_depth_test PRIVATE lfs_vulkan_training)
# CPU inclusion of shader arithmetic is selected by __has_include after copy.
add_test(NAME mac_ssi_depth_cpu COMMAND lichtfeld_mac_ssi_depth_test --cpu-only)
add_test(NAME mac_ssi_depth COMMAND lichtfeld_mac_ssi_depth_test)
set_tests_properties(mac_ssi_depth_cpu PROPERTIES TIMEOUT 30)
set_tests_properties(mac_ssi_depth PROPERTIES TIMEOUT 180)
```

`Foundation` uses existing `LFS_TRAINING_SHADER_ROOT` for these six kernels, while Session continues to use the renderer shader root. The GPU test uses `mac_preview::find_shaders({})` for Session, as neighboring tests do. No runtime/Operations/CLI changes are required just to register and exercise the standalone test.

Integration order: copy/review candidates; add isolated target and shader entries; parent run CPU and small Apple tests; capture actual pinned CUDA cases and compare; implement/verify startup anchor dependencies; connect exact prepared prior, ROI and depth/alpha accumulation producers; accumulate both adjoints once into the correct backward inputs. Leave current experimental expected-camera-z implementation and parity capability gates unchanged until those steps are qualified.

## Staged validation and exact commands

`validation/cpu-build-command.json`, `syntax-*-command.json` and `shader-commands.json` contain exact command arrays derived from the read-only existing compile database. All outputs are in staging; none of those commands invokes CMake, CTest or GPU execution. CPU test includes the same integer helper source only to test it against independent native IEEE double operations; the loss reference, edge scatter and frozen objective are separate test-only code.

CPU coverage: float subnormal/normal/maximum boundaries; conversion ties-to-even; 18000 seeded positive-normal double pairs including cancellation; exact add/subtract/multiply/divide/sqrt; source invalid-pixel/weight gates and >alpha threshold; absent/invalid anchor; floor/variance degeneracy; fit gate versus normalizer; negative-depth adjoint; deadband equality and negative quantization; both resolved models; frozen depth/alpha finite differences on tiny horizontal/vertical and 2D images.

Authored, **not executed** GPU coverage: 1/31/32/33/255/256/257/323 pixels, tiny axes and 2D images, both forced modes and resolved SSI, weighted/unweighted, soft/zero/negative/nonfinite ROI values, absent/invalid anchors, negative scales, nonpositive fits, quantization/deadbands, zero and positive loss/edge weights, equality and constant inverse depth; output/input alias, disjoint alias, dtype/shape/capacity/alignment/null/nested-batch/budget refusal; finite arithmetic overflow refusal with unchanged outputs; all input bits preserved; aligned view padding canaries and workspace reuse after failures. Empty input is a metadata refusal, never an empty CUDA-kernel result.

Re-run CPU-only build and tests from any cwd:

```sh
python3 - <<'PY'
import json, subprocess
from pathlib import Path
s = Path('/Users/ben/work/lichtfeld-ssi-depth-staging')
subprocess.run(json.loads((s/'validation/cpu-build-command.json').read_text()), check=True)
subprocess.run([str(s/'validation/mac_ssi_depth_cpu_test')], check=True)
PY
```

Re-run isolated syntax checks:

```sh
python3 - <<'PY'
import json, subprocess
from pathlib import Path
s = Path('/Users/ben/work/lichtfeld-ssi-depth-staging')
for name in ('ssi_depth.cpp', 'mac_ssi_depth_test.cpp'):
    subprocess.run(json.loads((s/f'validation/syntax-{name}-command.json').read_text()), check=True)
PY
```

Re-run each isolated shader compile and SPIR-V validation:

```sh
python3 - <<'PY'
import json, subprocess
from pathlib import Path
s = Path('/Users/ben/work/lichtfeld-ssi-depth-staging')
for entry in json.loads((s/'validation/shader-commands.json').read_text()):
    cmd = entry['command']
    subprocess.run(cmd, cwd=s, check=True)
    subprocess.run(['/opt/homebrew/bin/spirv-val', cmd[-1]], cwd=s, check=True)
PY
```

Future **parent-only** integrated commands after its coordinated build:

```sh
/Users/ben/work/lichtfeld-local-build/training/lichtfeld_mac_ssi_depth_test --cpu-only
/Users/ben/work/lichtfeld-local-build/training/lichtfeld_mac_ssi_depth_test
```

Actual validation results, compiler versions and staging hashes are in `validation/validation-summary.json` and `validation/SHA256SUMS`. CPU syntax and SPIR-V validity do not demonstrate Apple runtime correctness, CUDA equivalence, training quality, or full SSI feature completion.
