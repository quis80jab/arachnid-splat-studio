# Pinned normal flatten gradient foundation

Source pin: `02f40876803a2cfb78c9602be2dc05a4e433280f`.
Delivery root: `/Users/ben/work/lichtfeld-normal-flatten-staging`.

This staged component adds the pinned flatten term to a resident raw-scale
gradient. It produces no normal map, scalar loss, optimizer state or parameter
update. The source trace and isolated CPU/shader checks are complete. **Mac GPU,
CUDA arithmetic equivalence, renderer integration, and joint Adam integration
are unverified.** No fork, CMake, Studio, previous delivery, or central build was
modified. No GPU, remote execution, download, or native library build was run.

## Source trace and scope

`source-evidence/manifest.json` records Git blob IDs and SHA-256 for 17 full
files obtained with `git show <pin>:<path>`. The table cites those captured files,
whose line numbers match the pin. The implementation was designed from these
declarations and expressions, not a generic isotropic scale penalty.

| Pinned location | Load-bearing behavior |
| --- | --- |
| [kernel_utils.cuh:385](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__rasterization__fastgs__rasterization__include__kernel_utils.cuh:385) | Exact helper, early return, raw argmin, tie ordering, exponential and `3*weight / float(n_elements)` derivative. |
| [kernel_utils.cuh:373](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__rasterization__fastgs__rasterization__include__kernel_utils.cuh:373) | Different all-axis scale regularizer: no factor of three. |
| [kernels_backward.cuh:129](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__rasterization__fastgs__rasterization__include__kernels_backward.cuh:129) | Invisible primitives still receive flatten and scale/opacity regularization. |
| [kernels_backward.cuh:350](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__rasterization__fastgs__rasterization__include__kernels_backward.cuh:350) | Visible raw-scale raster derivative is capped/gradient-clamped, then the all-axis term, then flatten are added. |
| [kernels_backward.cuh:380](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__rasterization__fastgs__rasterization__include__kernels_backward.cuh:380) | Rendered-normal adjoint reaches rotation through a selected camera-facing axis; it is separate from flatten. |
| [kernels_backward.cuh:432](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__rasterization__fastgs__rasterization__include__kernels_backward.cuh:432) | Raw-scale gradients feed joint Adam immediately in the fused source kernel. |
| [backward.cu:133](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__rasterization__fastgs__rasterization__src__backward.cu:133) | Preprocess runs for every positive-N scene even when there are no visible instances; only blend is conditional on instances. |
| [kernels_forward.cuh:113](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__rasterization__fastgs__rasterization__include__kernels_forward.cuh:113) and [line 275](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__rasterization__fastgs__rasterization__include__kernels_forward.cuh:275) | Raster variance uses capped log scales; primitive normal uses a smallest-variance rotation column and camera-facing sign. |
| [rasterization_config.h](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__rasterization__fastgs__rasterization__include__rasterization_config.h) | `max_raw_scale=20`, joint/preprocess block size 256. |
| [fused_adam_types.h:11](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__rasterization__fastgs__rasterization__include__fused_adam_types.h:11) | Raw pointer, count, packed moments, masks, LR factors and enabled state are distinct fields. Only scale/opacity scalar-loss pointers exist. |
| [adam_optimizer.cpp:749](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__optimizer__adam_optimizer.cpp:749), [line 802](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__optimizer__adam_optimizer.cpp:802) | `n_elements=param.numel()`, scaling has three attributes and is prepared enabled; raw pointer is generation checked. Bias corrections use the next step. |
| [splat_data.cpp:2101](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__core__splat_data.cpp:2101), [line 2183](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__core__splat_data.cpp:2183) | Scaling is live `[N,3]`, initialized in log space; `get_scaling()` at line 816 is a different, activated tensor. |
| [fast_rasterizer.cpp:727](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__rasterization__fast_rasterizer.cpp:727) | Prepares optimizer state, copies counts/masks/factors and the flatten weight into fused settings. |
| [rasterization_api.cu:494](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__rasterization__fastgs__rasterization__src__rasterization_api.cu:494) | Full backward requires enabled fused Adam, positive N/image dimensions and valid CUDA pointers. This is not a standalone CUDA loss API. |
| [trainer.cpp:423](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__trainer.cpp:423), [line 5639](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__trainer.cpp:5639), [line 5787](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__trainer.cpp:5787) | 20% schedule; whole-Gaussian PPISP freeze can suppress FastGS backward; normal flag/schedule supplies flatten weight. |
| [kernel_utils.cuh:237](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__rasterization__fastgs__rasterization__include__kernel_utils.cuh:237) and [adam_optimizer.cpp:811](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__optimizer__adam_optimizer.cpp:811) | Subsequent joint Adam, row LR masks, block re-encoding, and step-count commit are not this derivative. |
| [fastgs/CMakeLists.txt:49](/Users/ben/work/lichtfeld-normal-flatten-staging/source-evidence/src__training__rasterization__fastgs__CMakeLists.txt:49) | Windows MSVC Release CUDA explicitly uses `--use_fast_math`; this does not prove all producer configurations have the same arithmetic. |

## Exact mathematical boundary

For the full live population of N primitives, with raw log-scale row `s[i]`:

```text
k[i] = first minimum of (s[i,0], s[i,1], s[i,2])    // X, then Y, then Z on ties
L_math = weight/N * sum_i exp(s[i,k[i]])
gradient[i,k[i]] += ((3.0f * weight) * expf(s[i,k[i]])) / float(3*N)
```

`L_math` is a test objective, **not a claimed source scalar output**. The actual
source helper only adds a gradient. The CPU objective uses long double, a
standard stable minimum and `weight/N`; it does not share production math.
The shader retains the source Float32 multiplication/division order and count
conversion. In particular, do not simplify `3/float(3*N)` numerically: above
2^24 the element count can round. No scene extent, image size, number of visible
splats, selected-mask count, or surviving-normal count appears in the divisor.

Argmin is detached. At an exact tie the true min objective is nondifferentiable;
the source chooses one branch, rather than averaging derivatives among tied
channels. Tests use a frozen branch for tie finite differences and separately
show why a centered difference of the true min returns a different result.
Near ties use the distinct raw values, not an epsilon comparison.

The activation derivative is `exp(raw_min)`. It is neither `1`, `2*variance`,
nor an isotropic three-channel penalty. There is no clamp in the flatten
helper. For raw `{22,21,23}`, flatten selects Y and has a positive derivative,
whereas renderer variance clamping to log scale 20 makes all three variances
equal and its normal-axis tie chooses X. A selected raw scale at or above 20
does not disable flatten. Large *unselected* finite raw scales are allowed:
their exponential is not evaluated.

For visible primitives, caller seed order must be:

1. Compute the source-equivalent raster raw-scale derivative, including the
   variance cap derivative; clamp that raster contribution to `[-1e4,1e4]`.
2. Add the distinct all-axis scale regularizer with its own configured weight.
3. Call flatten exactly once, using the same pre-update raw parameters.
4. Pass the resulting gradient into the optimizer once.

Invisible primitives begin with regularization contributions and still flatten.
No visibility, ROI, alpha, camera, prior-normal, quaternion-validity, frozen or
crop mask is an argument to this derivative. In particular, a primitive culled
for geometry is not removed from the normalization population. Raw/seed NaNs
are a strict refusal in this adapter, not a fabricated source invalid-sample
skip. The source helper itself has unchecked NaN comparison/arithmetic behavior.

## Schedule and fused optimizer separation

`start_iteration(total)` uses exactly `int32_t(.2f * float(max(1,total)))`.
It is not integer `total/5`. `effective_weight(configured, Schedule)` returns
the configured weight only when:

- `use_normal_loss` is true;
- `fastgs_path` is true;
- `update_gaussians` is true (the caller owns the PPISP distillation freeze decision);
- `iteration >= start_iteration(resolved_total_iterations)`.

Otherwise it returns zero. Negative iteration or nonfinite configured weight
refuses; source-compatible finite nonpositive effective weight is a no-op.
The parent must pass the **resolved total**, including schedule extension, and
the actual iteration. This helper does not inspect or rewrite trainer state.
The pinned assignment does not require a present normal prior or positive
normal-prior/consistency loss weight. Do not gate flatten on those conditions.

The pre-Adam derivative intentionally ignores per-row frozen/crop state. In
`adam_step_row_joint`, with an enabled group and valid packed state/bounds:

- A true in-range frozen mask multiplies `row_step_size` by `frozen_lr_scale`.
  A true in-range crop mask similarly multiplies by `cropbox_lr_scale`.
- Either factor exactly zero suppresses the row's **moment update and parameter
  step**. A zero gradient would still decay moments, so it is not equivalent.
- Nonzero factors multiply step size only; gradients and moment recurrences
  remain unscaled. Applying the factors to this delta is also not equivalent.
- Mask entries beyond their explicit sizes do not mask the row.
- Non-stepping touched rows still decode moments, contribute to 256-primitive
  block bounds and re-encode their old moments under the new block bounds.
  Thus even a frozen row's packed bytes need not remain unchanged.
- The source supports joint 8/16-bit codecs; the scaling group uses the
  prepared codec/state. Step-count commit and next-step bias corrections are
  parameter-group state operations, not inferred from whether this term is zero.

None of that optimizer machinery is implemented or emulated here. `Boundary`
accepts only `PreFusedAdam`; `MaskedGradient`, `AdamUpdate` and unknown values
refuse. Full optimizer/state/mask/topology qualification remains parent-owned.
A zero flatten weight must not cause integration to skip the entire Adam step.

## API and supported domain

Production: `normal_flatten.hpp`, `normal_flatten.cpp`, `normal_flatten.slang`.
No software64 or other helper copy is needed; source arithmetic here is Float32.

```cpp
namespace nf = lfs::training::vulkan::normal_flatten;
nf::Foundation flatten(session, trusted_shader_directory); // once per Session
const float weight = nf::effective_weight(configured_flatten_weight, {
    use_normal_loss, fastgs_path, update_gaussians, iteration, resolved_total});
flatten.add({raw_scales, {full_live_N}}, {weight}, seeded_raw_gradient);
```

The caller retains exclusive stable ownership of the buffers and topology
through dispatch and commit. N is an explicit trusted assertion of the full
live population, not capacity or a sub-selection. Buffer metadata cannot
authenticate dtype, model identity, semantic layout or full-population truth.
No concurrent mutation, free, topology change or cross-Session buffer borrowing
is supported.

Supported data is contiguous primitive-major Float32 `[N,3]` raw logs and an
identically shaped seeded raw gradient. Aligned nonzero-offset views of
separate allocations are supported. Live extents must be exactly `12*N` bytes;
view range/backing bounds, device descriptor limit and offset alignment are
checked. Reject same VkBuffer for raw/output, even for disjoint views. This
rejects shallow handle aliases as well as the same C++ object. Other semantic
layouts, activated scale, variance, empty N, wrong channel count and unknown
enums refuse. FP16, packed/quantized scale data, channel-major and strided data
are not decoded or accepted.

N is bounded by `INT32_MAX/3` before byte arithmetic, matching the positive
source `int n_elements` domain. Actual limits are lower if the logical workspace
budget, Session allocation budget or device storage range requires it. There
are at most 1024 workgroups, each of 256 threads, with a bounded strided row loop.

Positive-weight calls require all raw values and all seeds finite. Any nonzero
subnormal raw channel refuses, even an unselected one, because FTZ could change
raw-axis tie selection. A selected subnormal seed refuses; an unselected finite
subnormal or signed-zero seed is preserved as integer bits. Positive subnormal
weight refuses before allocation. Every positive arithmetic stage—`3*w`,
`exp(s_min)`, their product, and division by Float32 element count—must be a
positive normal Float32. Overflow, underflow to zero/subnormal, nonfinite final
addition, or a subnormal cancellation result refuses. An exact cancellation of
opposite operands to zero is allowed. If a backend flushes a cancellation to
zero without exact opposite operands, the shader flags that too.

These numerical restrictions are **stricter than the unchecked pinned helper**.
They are explicit unsupported states, not clamping, sanitization, a training
fallback, or a promise of support for all finite Float32 values. Finite weight
`<=0` returns after structural/alias validation, without tensor reads, private
allocation or GPU dispatch. Dormant nonfinite/subnormal tensor bytes then stay
untouched, matching the helper's early return. Empty N still refuses because
the reached full backward requires positive N.

## Refusal, resource and wire ABI

An active call allocates a private `3*N`-word result and one zeroed status word:
logical payload `12*N+4` bytes. The default logical budget is 512 MiB. Actual
VMA allocation sizes, staging and existing buffers are additionally constrained
by Session; the logical count is not a claim about peak physical usage.

The shader copies seed words into private output, adds only to the selected
channel, and atomically ORs status flags: `1` nonfinite input/seed, `2`
unsupported subnormal input/selected seed, `4` arithmetic range/cancellation.
Only the 4-byte status word is read back. If nonzero, the entire call throws
without touching caller output. On success, a barrier-planned GPU transfer
commits the private result to the caller view. There is no CPU tensor arithmetic
or image/gradient readback in production. Active command batches refuse before
allocation; the foundation owns its command lifecycle and temporary buffers.

Structural, budget/allocation, and detected numerical failures before commit
preserve all caller bytes. This is validation-atomic publication, **not rollback
after a Vulkan/device failure during the final copy**, and not transactional
restoration of earlier training operations. Parent integration must stop the
step on refusal; it must not catch-and-ignore and continue Adam on stale seeds.

| Push field | Wire type | Byte offset |
| --- | --- | --- |
| primitives | uint32 | 0 |
| groups | uint32 | 4 |
| elements | uint32, exactly `3*N` | 8 |
| weight | Float32 | 12 |

Push size/alignment is 16/4 bytes. C++ asserts every offset, standard layout,
64-bit host size accounting, IEEE Float32 and little-endian host. This is a new
explicit Vulkan ABI, not the raw layout of the pinned `FusedAdamSettings`.

All descriptors use set 0, word stride 4:

| Binding | Resource | Access |
| --- | --- | --- |
| 0 | raw log-scale bits, `3*N` uint32 words | read |
| 1 | seeded raw-gradient bits, `3*N` uint32 words | read |
| 2 | private result bits, `3*N` uint32 words | write |
| 3 | one status word | atomic read/write |

Entry `normal_flatten_add_main`, compiled SPIR-V entry name `main`; filename
`normal_flatten_add.spv`; Session kernel name `normal_flatten_add`. Local size
256x1x1, Shader capability only, no Float64/Int64 requirement.

**Required compiler route:** Slang 2026.5 must use
`-emit-spirv-via-glsl -fp-mode precise`. The installed direct emitter compiled
and passed SPIR-V validation but emitted no `NoContraction` decorations despite
the source `precise` declarations. That artifact failed our arithmetic audit
and is not the delivery shader. The GLSL route emits those decorations for
both multiplies, division and addition. The verifier checks every operation,
the absence of FMA, binding set, strides, push offsets, capabilities and local
size. Do not silently substitute the rejected direct artifact or rely only on
successful `spirv-val`. The initial artifact/audit note are retained in
`verification/initial-direct.*` for review.

This constrains this port's operation order, but does **not** establish matching
CUDA compiler fast-math transforms, `expf` approximation, rounding or FTZ. Parent
must qualify against captured pinned CUDA outputs and the actual Mac driver.

## Tests actually run

Run from any directory:

```sh
python3 /Users/ben/work/lichtfeld-normal-flatten-staging/verify_staging.py
```

The verifier reads existing compile flags without reconfiguration, selects the
installed Xcode linker/SDK explicitly, and writes only under this staging root.
The inherited PATH's Anaconda linker initially rejected the SDK TAPI format;
that failed log is retained. No machine configuration or parent build was
changed to resolve it. `--ld-path` avoids both that linker and the current clang
warning for the deprecated path form of `-fuse-ld`.

Actual results:

- **973/973 independent CPU objective, smooth/branch FD, known tie, schedule,
  normalization, metadata and budget checks pass.**
- **567/567 checks executing the exact pinned helper body on the host pass.**
  The body at pinned lines 385–405 is extracted without alteration, surrounded
  by a namespace/uint alias and an erased `__device__` qualifier, and compiled
  against the actual captured `FusedAdamParam/Settings` declarations. The
  independent objective/FD, mask-field irrelevance, early-return null-pointer,
  large-count conversion and unchecked-source numeric cases are tested. This
  uses host libm and is explicitly **not CUDA execution**. Extraction provenance
  and body hash are in `verification/pinned-excerpt.json`.
- Both CPU suites also pass ASan+UBSan: **1,540 checks per configuration**.
- Strict C++23 `-Wall -Wextra -Werror` syntax checks pass for production adapter
  and the full native/GPU-mode test source. Only the existing aggregate-tail
  initializer warning is suppressed. CPU binary linkage contains libc++ and
  libSystem, not Vulkan/MoltenVK.
- Slang compilation, SPIR-V validation, and ABI/arithmetic audit pass for the
  required GLSL route. Sixteen final verification commands are recorded in
  `verification/verification.json`; logs retain exact invocations/results.
- **No authored GPU test has run in this delivery.** No CUDA invocation, remote
  capture, central build, ctest, training, or GPU fixture generation was used.

GPU mode is authored in `mac_normal_flatten_test.cpp`: odd/padded/strided-dispatch
counts (including 262145 rows), exact and one-ULP ties, raw-versus-renderer-cap
selection, exponential derivative versus independent FD, twice-additive seeds,
post-clamp addition, disabled invalid data with zero allocation budget, exact
cancellation, unselected subnormal bits, invalid data in the last row, complete
seed preservation on refusal, arithmetic overflow/underflow, selected subnormal
refusal, exact/short/overflowed buffer views, same/disjoint aliases, nested
batch refusal, logical/physical budgets, partial-allocation cleanup and aligned
input/output views with canaries. Large-N zero-seed comparisons use **zero
absolute tolerance**, so missing tiny `1/N` deltas cannot pass by being smaller
than an additive-seed tolerance. Numeric failures accumulate, print up to 16
details, continue other checks, and still make the process fail.

## Parent integration instructions — not executed

Suggested destination mapping:

| Staged file | Parent destination |
| --- | --- |
| normal_flatten.hpp / .cpp | src/training/vulkan/normal_flatten.hpp / .cpp |
| normal_flatten.slang | src/training/vulkan/shaders/normal_flatten.slang |
| mac_normal_flatten_test.cpp | tests/mac_normal_flatten_test.cpp |

The pinned-host test, extraction and source evidence can remain in staging;
they are source-semantics proof, not a production dependency. No software64
include or shared helper needs installing.

Suggested additions to parent-owned `cmake/MacTraining.cmake`, only after review:

```cmake
target_sources(lfs_vulkan_training PRIVATE src/training/vulkan/normal_flatten.cpp)
# Insert this before add_custom_target(lfs_training_shaders ...):
lfs_training_shader(normal_flatten_add normal_flatten.slang
    -entry normal_flatten_add_main -emit-spirv-via-glsl)
# Existing helper supplies -fp-mode precise; preserve it and audit the artifact.
add_executable(lichtfeld_mac_normal_flatten_test tests/mac_normal_flatten_test.cpp)
target_include_directories(lichtfeld_mac_normal_flatten_test PRIVATE src/training/vulkan)
target_link_libraries(lichtfeld_mac_normal_flatten_test PRIVATE lfs_vulkan_training)
add_dependencies(lichtfeld_mac_normal_flatten_test lfs_training_shaders)
add_test(NAME mac_normal_flatten_cpu COMMAND lichtfeld_mac_normal_flatten_test --cpu-only)
add_test(NAME mac_normal_flatten COMMAND lichtfeld_mac_normal_flatten_test
    --shader-dir "${CMAKE_BINARY_DIR}/training-shaders")
set_tests_properties(mac_normal_flatten_cpu PROPERTIES TIMEOUT 30)
set_tests_properties(mac_normal_flatten PROPERTIES TIMEOUT 300)
```

Exact standalone shader command used by the verifier:

```sh
/Users/ben/work/lichtfeld-local-build/deps/slang/bin/slangc \
  /Users/ben/work/lichtfeld-normal-flatten-staging/normal_flatten.slang \
  -stage compute -target spirv -emit-spirv-via-glsl -O -fp-mode precise \
  -line-directive-mode none -entry normal_flatten_add_main \
  -o /Users/ben/work/lichtfeld-normal-flatten-staging/verification/normal_flatten_add.spv
```

Parent-only native qualification commands once the GPU slot is available:

```sh
cmake --build /Users/ben/work/lichtfeld-local-build/training \
  --target lichtfeld_mac_normal_flatten_test -j 2
ctest --test-dir /Users/ben/work/lichtfeld-local-build/training \
  --output-on-failure -R '^mac_normal_flatten(_cpu)?$'
```

Alternatively, parent may compile these two staged C++ translation units into
an isolated executable linked to the existing `lfs_vulkan_training` dependency
closure, with this directory on the include path, and invoke it with
`--shader-dir /Users/ben/work/lichtfeld-normal-flatten-staging/verification`.
No flags or CMake changes have been applied to the fork by this delivery.

Remaining qualification is actual Mac GPU execution; a pinned CUDA oracle with
recorded build flags for ties, raw-cap differences, element-count rounding and
numeric extremes; exact upstream seed/order and same-generation parameter
wiring; optimizer codec/moment/bounds/LR-mask/step-count equivalence; resolved
schedule/topology handling; and native trainer/CLI/config integration. This
does not establish normal-supervision, renderer, strategy or continuation parity.

Parent-reported PriorDepth/DepthConsistency tiny-depth cancellation failures
and the newly reported Consistency CUDA atomic-repeat differences remain
separate unresolved evidence. This component has no depth neighborhood,
software64 accumulation or floating-point scatter atomics; its only atomic is
status OR. No bounds/tolerances or frozen prior deliveries were changed here,
and no claim is made that this resolves those numeric failures.
