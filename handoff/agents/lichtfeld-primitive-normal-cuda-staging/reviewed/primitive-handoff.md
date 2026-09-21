# Pinned FastGS per-primitive camera normals and raw quaternion adjoints

Staged source delivery, 2026-09-20. Pin: `02f40876803a2cfb78c9602be2dc05a4e433280f`.
All additions are inside `/Users/ben/work/lichtfeld-primitive-normal-staging`.
The fork, Studio, earlier staging deliveries and central build were not modified.

Implemented a resident Slang forward primitive and additive raw WXYZ quaternion
adjoint, using the pinned preprocessing expressions and source clamp order.
CPU/static validation passes. **Mac GPU, CUDA execution/equivalence, image
compositing and renderer/optimizer/strategy integration remain unqualified.**
This does not rename or qualify the experimental rasterizer as FastGS.

## Delivery and evidence

| File | Role |
| --- | --- |
| `primitive_normal.hpp` | Explicit input conventions, extents/budget helpers, two backward modes |
| `primitive_normal.cpp` | Session allocation, descriptors, dispatch, status read, GPU copy commit |
| `primitive_normal.slang` | Float32 forward and backward; no CPU tensor fallback |
| `mac_primitive_normal_test.cpp` | Independent Rodrigues geometry/AD/FD, source-host comparisons, authored GPU cases |
| `extract_pinned_probe.py` | Extracts exact pinned scalar source fragments into a test-only host wrapper |
| `verify_staging.py` | Isolated strict C++, CPU/sanitizer and shader/SPIR-V/ABI checks |
| `source-evidence/manifest.json` | Original paths, commit, Git blob IDs and SHA-256 for 14 complete source blobs |
| `verification/source-pin-audit.json` | Re-read of every blob from the exact local Git commit; byte/hash equality and compiler versions |
| `verification/pinned-probe-fragments.json` | Extracted fragment line ranges and hashes |
| `verification/verification.json` | Every executed compile/test command and exit status; GPU/CUDA/central-build flags false |
| `verification/delivery-manifest.json` | Final staged file paths, sizes and SHA-256, excluding the manifest itself |

The original source paths below refer to the exact pin, not the mutable checkout.
Full blobs are captured under `source-evidence/` with `/` replaced by `__`.
Host wrappers execute extracted expressions but replace CUDA vector containers
and the warp ballot with explicitly test-only shims. They prove neither CUDA
execution nor native CUDA struct ABI/warp behavior. The production ABI below is
an explicit word layout; it never uploads a host `float3`/`float4`/matrix struct.

Let `I = src/training/rasterization/fastgs/rasterization/include/` and
`S = src/training/rasterization/fastgs/rasterization/src/`.

| Source citation | Load-bearing behavior |
| --- | --- |
| `I/kernels_forward.cuh:92–142` | Initial visibility, depth/opacity gates, capped activated variance, WXYZ quaternion and forward norm gate/floor |
| `I/kernels_forward.cuh:232–291` | Final touched-tile visibility and selected rotation column, detached camera-facing sign, camera transform |
| `I/rasterization_config.h:24` | `max_raw_scale = 20.0f` |
| `I/kernels_backward.cuh:19–31,129–140,175–216` | ±1e4 clamp, invisible/visible split, separate backward norm floor |
| `I/kernels_backward.cuh:368–435` | Covariance matrix adjoint, additive normal matrix adjoint, quaternion Jacobian, final clamp, fused Adam call |
| `I/kernels_forward.cuh:650–709` | Normal image is a transmittance/alpha-weighted sum, stored CHW |
| `I/kernels_backward.cuh:620–628,815–931` | CHW image adjoint, weight/alpha/transmittance routes, per-warp clamp before atomics |
| `S/rasterization_api.cu:584–598` | Allocate/zero primitive normal adjoint; saved primitive normals required |
| `src/training/rasterization/fast_rasterizer.cpp:676–691,726–842` | Normal image gradient adapter, optimizer settings and commit |
| `I/kernel_utils.cuh:237–349,476–498` | Frozen/crop update controls and joint moment handling occur in optimizer code |
| `src/training/rasterization/fastgs/CMakeLists.txt:46–49` | Windows/MSVC Release CUDA flags include `--use_fast_math` |

## Exact primitive semantics and detached derivatives

For each final-visible primitive, use raw log-scales `s` and raw quaternion
`q=(w,x,y,z)`. Compute Float32 `v[c]=exp(2*min(s[c],20))`. Select the first
smallest **activated variance**: X if `vx<=vy && vx<=vz`, otherwise Y if
`vy<=vz`, otherwise Z. This is not flatten's raw-scale argmin. For example,
`s=(22,21,23)` selects X after clamping, whereas raw argmin selects Y. Small
distinct scales can also round to the same activated variance; ties then select
the earlier channel. Selection itself is detached.

The source sums `Q=((w*w+x*x)+y*y)+z*z`. Forward culls `Q<1e-8f`, then uses
`Df=max(Q,1e-8f)`. Its rotation is computed directly from raw components:

```text
xx=2*x*x/D, yy=2*y*y/D, zz=2*z*z/D
xy=(2*x)*y/D, xz=(2*x)*z/D, yz=(2*y)*z/D
wx=(2*w)*x/D, wy=(2*w)*y/D, wz=(2*w)*z/D
R = [ 1-(yy+zz), xy-wz,     wy+xz
      wz+xy,     1-(xx+zz), yz-wx
      xz-wy,     wx+yz,     1-(xx+yy) ]
```

The implementation retains source expression order (including `2*(x*x)` for
diagonal terms versus `(2*x)*y` for mixed terms). Let `a` be selected column of
`R`, `u=world_position-camera_position`, and `sign=(dot(a,u)>0 ? -1 : +1)`.
Zero, including signed zero, does not flip. Forward emits
`normal_camera=W.xyz * (sign*a)`. There is **no additional normalization**;
camera rows need not be orthonormal for the API to execute this expression.
Camera translation columns are unused by this primitive, although source
visibility/depth computation uses them. Camera center is an explicit separate
input, as in the source; the API does not derive or cross-check it against W.

Backward recomputes `R` using **`Db=max(Q,1e-7f)`**, then recomputes both the
variance choice and facing sign. It transforms the supplied camera-space
primitive adjoint using `g_world=W.xyz^T*g_camera` and adds `sign*g_world` to
the selected column of `dL/dR`. The exact source quaternion normalization
Jacobian then consumes the whole matrix. There is no extra normalization of
the input quaternion and no post-update quaternion operation here.

**The source backward is not the derivative of forward in the norm-floor band.**
The two rotations, and even signs, can differ for `1e-8<=Q<1e-7`. In addition,
the source Jacobian retains its norm-derivative subtraction when Db is floored.
For example `q=(0,.0002,0,0)`, selected Y, `u=(0,1,0)` gives forward sign +
and backward sign −. The independent test explicitly preserves this mismatch.
Smooth forward FD is restricted to stable branches above the backward floor.
The floor-band reference uses an explicitly frozen denominator offset with
derivative `dQ/dq=2q` to reproduce the source's surrogate Jacobian; it is not
presented as a forward FD oracle. Representable neighbors of both thresholds
are tested separately.

The facing comparison and axis selection are detached. This direct source block
adds **only raw quaternion adjoints**: no direct raw-scale, mean, camera-center
or camera-matrix gradient is written. In particular, even the mathematical
camera-matrix derivative is omitted by this source path. The adapter provides
no output for these omitted gradients and does not create zeros that could
overwrite their other contributions. Image-compositing weights do have other
parameter derivatives, described below.

## API and integration order

Namespace `lfs::training::vulkan::primitive_normal`, `Foundation(Session&,
shader_directory)`. Construct once per Session with trusted compiled shaders.
Calls require an idle command pipeline and exclusive access through return.

`Inputs` holds immutable resident buffers for the original geometry/camera and
**actual final source uint64 touched-tile counts**. All rows must refer to the
same renderer snapshot. `Description` explicitly declares primitive-major,
raw-log scales, WXYZ quaternion order, row-major world-to-camera and final
source touched-tile visibility. CHW/strided geometry, XYZW, activated-scale
inputs, camera-to-world/column-major matrices, Boolean masks and assumed
visibility are rejected. Declarations do not authenticate buffer provenance;
the parent must supply real matching data and retain its lifetime.

`forward(inputs, seeded_normals, limits)` overwrites visible `[N,3]` rows.
Zero-count rows preserve prior output **bits**, without loading their numeric
geometry. Source forward does not write those normal rows. Do not consume them
as initialized normals, and do not replace unknown source visibility with all
ones. Forward culling depends on opacity, near/far depth, covariance/mip
compensation, screen bounds and exact touched tiles; this stage does not
implement those prerequisites. A positive count with `Q<1e-8` is inconsistent
and refuses globally. A zero quaternion with zero count is skipped.

`backward(inputs, g_normal, mode, raw_quaternion_accumulator, other_dR, limits)`
adds into `[N,4]` WXYZ. `g_normal` is `[N,3]` camera-space primitive gradient
after compositor reduction/clamping/atomics, not a CHW image gradient.

| Explicit mode | Required matrix | Added result and parent responsibility |
| --- | --- | --- |
| `AccumulateNormalUnclamped` | Must be null | Normal-only source Jacobian contribution; **no final clamp**. This is a partial derivative. Parent must combine all contributions before the final source clamp; summing separately converted contributions can change Float32 rounding. |
| `CombineMatrixThenClamp` | Explicit `[N,9]` row-major non-normal `dL/dR` | Add normal to matrix, apply source raw quaternion Jacobian, clamp each result to ±1e4, then add to accumulator. Use a **zero accumulator** to reproduce source complete `rotation_grads`. |
| `ClampNormalThenAdd` or unknown | Any | Refused: clamping contributions separately changes source behavior. |

Combined mode's matrix must include the source covariance adjoint at
`kernels_backward.cuh:368`, before quaternion conversion. An already converted
covariance gradient in the accumulator would double count it. Nonzero seeds
are supported as explicitly external additive accumulation, not claimed to
reproduce source fused assignment. Invisible rows add nothing; source optimizer
momentum/regularizer effects on invisible primitives are outside this API.

Clamp-order regression: identity q, selected X, facing +, `g_camera=(0,10000,0)`
gives normal-only raw z adjoint 20000. With other `dR[1,0]=-9000`, the source
combined value is 2000; clamping normal first gives the wrong result. Tests
cover both this cancellation and final saturation at 10000. No clamp is applied
to `g_normal` itself: many already-clamped warp contributions can sum above 1e4.

There is no primitive loss scalar, weight, count normalization or schedule in
this source operation. Those belong to the upstream loss. Frozen/crop learning
rate masks act in source Adam after gradient computation; they must not be
converted into visibility masks or applied here as gradient multipliers.
Source rotation Adam, moment decay, packed state re-encoding, mutation ordering
and optimizer commit remain parent-owned and unimplemented by this foundation.

## Resident ABI and refusal guarantees

All storage is explicit 4-byte words, little-endian IEEE Float32 where numerical.
No software64 helper or duplicate helper copy is needed. `touched_tiles` is
exactly two **uint32 bit words** per row, low then high from a uint64 count;
it must not be uploaded as numerical floats. The shader ORs both words for
zero/nonzero, so it requires no shaderInt64. Native C++ asserts little-endian,
Float32, 64-bit-or-larger size_t, and push layout. Source-host vector shims are
not an ABI attestation of CUDA structs.

| Common set-0 binding | Payload (exact live word count) |
| --- | --- |
| 0 | Raw scales `3N` |
| 1 | Raw WXYZ quaternions `4N` |
| 2 | World positions `3N` |
| 3 | Final uint64 touched counts `2N` bit words |
| 4 | World-to-camera three rows of four floats `12` |
| 5 | World camera center `3` |

Forward bindings 6/7/8 are original normal seed `3N`, private result `3N`,
private uint status `1`. Backward bindings 6/7/8/9/10 are `g_normal:3N`,
other matrix `9N` (or unaccessed one-word dummy in partial mode), original seed
`4N`, private result `4N`, private uint status `1`.
Push constants are four uint32 values `N, groups, mode, reserved` at byte
offsets `0,4,8,12`, size16, alignment4. Local size256; group count
`min(ceil(N/256),1024)` with a strided row loop. Each row has one writer.

Host refusal: zero/oversized N (`N>INT32_MAX/9`), unsupported description/mode,
incorrect live byte extents, absent buffers, invalid backing/view bounds,
misaligned offsets, device storage-range violations, output sharing any
VkBuffer with an input (even disjoint views), nested batch or exhausted budget.
Read-only input aliasing is permitted; distinct correctly aligned views work.
The caller owns valid live handles belonging to this Session; no API metadata
can verify arbitrary fabricated or destroyed Vulkan handles.

Numerical supported domain is deliberately narrower than unchecked CUDA:
active inputs and active backward seeds must be finite normal Float32 or zero.
Active subnormals, nonfinite values, overflow, underflow/subnormal intermediates,
or FTZ-to-zero where exact zero is impossible refuse. Activated variance must
be positive normal; exp underflow/ties at zero are unsupported. Every used
operation latches arithmetic failure in GPU status before later arithmetic
can overwrite a local flag. These checks can reject a mathematically benign
tiny component; they do not silently drop it. Source NaN propagation and Inf
clamping are not simulated. Forward seeds are copied as opaque bits and need
not be finite; visible rows overwrite them. Invisible rows bypass numeric
validation and preserve seeds exactly. All12 camera words are validated for
active rows, including otherwise unused translation words.

GPU status flags: 1 nonfinite active input/seed, 2 subnormal input/seed,
4 unsupported arithmetic range, 8 positive visibility contradicts quaternion
gate. Flags may combine. These are rejection diagnostics, not validity masks
for launching a later partially updated training step.

Private workspace logical limits are `4*(3N+1)` bytes forward and `4*(4N+2)`
bytes backward (including dummy), default512MiB. Session allocation limits also
apply to actual allocations, including partial allocation failure. The full
primitive tensors stay on GPU: only one four-byte status word is read, then
private result is copied on GPU into the original output. Checked preflight,
budget or shader-data refusal leaves the entire caller output unchanged and
releases private allocations. There is no rollback guarantee for device loss
during the commit, concurrent caller mutation, or a transaction spanning both
forward and backward calls. Caller must abort a step on any failure.

## Normal-image compositing seam still required

The source compositor accumulates `normal_image[p] += T_before*alpha_i*n_i`
and stores three CHW planes. It does not divide by sumAlpha or normalize the
accumulated vector in this path. Upstream normal-loss modes own any further
normalization. This stage provides resident primitive `n_i` only.

Given image adjoint `gN[p]`, the compositor must reproduce all reached routes:

1. Accumulate `T_before*alpha_i*gN[p]` into the primitive normal adjoint.
2. Include `dot(n_i,gN[p])` in the source alpha and transmittance recurrences;
   these reach opacity, conic/covariance and projected position, including the
   indirect original scale/mean/rotation paths. Treating weights as detached
   would lose required normal-supervision gradients.
3. Preserve actual source ordering, visibility/tile lists, thresholds, alpha
   saturation handling, warp reduction and **per-warp component clamp ±1e4
   before atomicAdd**. A single final clamp is not equivalent.
4. Supply the resulting resident `[N,3] g_normal` and the other rotation-matrix
   adjoint to this API, then route the combined clamped raw quaternion result
   to the existing correctly qualified optimizer.

No image normal, alpha, transmittance, image layout bridge, normal objective,
camera optimizer, densification metric, FastGS preprocessing/covariance kernel
or fused Adam is implemented here. This is not full normal or strategy parity.

## Actual verification and coordinator instructions

Executed locally with Homebrew Clang22.1.8 and Slang2026.5, using the existing
central compile database only for includes/defines. No central build command
or GPU/CUDA session was executed.

| Executed check | Result |
| --- | --- |
| Production C++ and full GPU-test translation-unit strict syntax | Pass, C++23, Wall/Wextra/Werror; existing aggregate-initializer warning disabled |
| Independent geometry/AD/FD and metadata CPU suite | **1154 checks**, zero numeric failures |
| Same suite plus exact pinned host scalar fragments | **6341 checks**, zero numeric failures |
| Both CPU suites under AddressSanitizer + UndefinedBehaviorSanitizer | Same counts, pass |
| CPU executable linkage | libc++/libSystem only; no Vulkan/MoltenVK |
| Forward/backward Slang compilation and `spirv-val` | Both pass |
| Disassembled SPIR-V audit | Shader capability only, Float32/no64-bit types, stride4, set0/bindings, local256, push offsets and four uints correct; all scalar FP arithmetic NoContraction, no Fma |
| Fourteen captured source blobs vs exact Git commit | Byte/hash match |

Independent reference uses Rodrigues cross products and test-only forward-mode
AD, not a CPU translation of shader quaternion formulas. `long double` is the
reference scalar; its precision is host-platform dependent. Separate extracted
pinned source comparisons, known ties/signs/clamp examples and smooth FD check
it. Host `exp` is not a CUDA `expf` oracle. Authored GPU tests include dispatch
tails and a second strided iteration, additive seeds, unit/non-unit/negative/
zero quaternions, norm floors, exact/near/clamped/activated ties, facing ±0,
large quaternions with an observable tiny gradient from a zero seed, explicit
matrix-clamp order, high count words, invisible invalid rows, aligned input/
output views, alias/budget/partial-allocation/range refusals and complete output
preservation. Numeric failures collect without relaxing bounds so refusal/view
tests can still execute. **These GPU checks were compiled for syntax, not run.**

Reproduce the isolated CPU/static checks (writes only inside this stage):

```sh
python3 /Users/ben/work/lichtfeld-primitive-normal-staging/verify_staging.py
```

The script uses installed paths recorded in `verification.json`; no download
or repair is attempted. It requires the current local compile database and
Xcode SDK/linker. All exact commands are recorded there. CPU executables use
`PRIMITIVE_NORMAL_CPU_ONLY` and `-ffp-contract=off`. The optional extracted host
mode also defines `PRIMITIVE_NORMAL_PINNED_HOST` and includes `verification/`.

Parent integration proposal, **not applied**: place hpp/cpp in
`src/training/vulkan/`, shader in `src/training/vulkan/shaders/`, test in `tests/`.
In the parent's `cmake/MacTraining.cmake`, add source and shader entries before
the `lfs_training_shaders` custom target collects outputs:

```cmake
target_sources(lfs_vulkan_training PRIVATE src/training/vulkan/primitive_normal.cpp)
lfs_training_shader(primitive_normal_forward primitive_normal.slang
    -entry primitive_normal_forward_main -DPRIMITIVE_NORMAL_PASS=0 -emit-spirv-via-glsl)
lfs_training_shader(primitive_normal_backward primitive_normal.slang
    -entry primitive_normal_backward_main -DPRIMITIVE_NORMAL_PASS=1 -emit-spirv-via-glsl)
add_executable(lichtfeld_mac_primitive_normal_test tests/mac_primitive_normal_test.cpp)
target_include_directories(lichtfeld_mac_primitive_normal_test PRIVATE src/training/vulkan)
target_link_libraries(lichtfeld_mac_primitive_normal_test PRIVATE lfs_vulkan_training)
target_compile_options(lichtfeld_mac_primitive_normal_test PRIVATE -ffp-contract=off)
```

The existing shader helper supplies `-stage compute -target spirv -O -fp-mode
precise -line-directive-mode none`. **Retain `-emit-spirv-via-glsl`** for this
delivery, matching the audited output and earlier flatten compiler caveat;
the direct emitter is not qualified here. Preserve both SPIR-V file basenames.
Do not assume `precise` proves numeric CUDA equivalence: pinned Windows Release
uses CUDA fast math, and actual exp/reciprocal/FMA/FTZ behavior and reduction
ordering still require reference capture/qualification. No bounds were widened
to conceal untested GPU discrepancies.

When the coordinator owns the slot, the integrated target supports:

```sh
lichtfeld_mac_primitive_normal_test --cpu-only
lichtfeld_mac_primitive_normal_test --shader-dir /absolute/approved/build/training-shaders
```

The latter deliberately constructs the real Session and requires the existing
base renderer shaders discoverable by `mac_preview::find_shaders({})` as well
as the two new SPIR-V files. Suggested GPU timeout300s. Parent owns any CMake/
ctest registration, build identity updates, actual GPU run, CUDA capture and
renderer integration. PriorDepth/DepthConsistency tiny-depth findings are not
fixed or reclassified by this component.
