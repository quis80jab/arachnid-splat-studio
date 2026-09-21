# Staged pinned PriorDepth foundation

Ready for parent review. All writes are confined to the NEW directory
`/Users/ben/work/lichtfeld-normal-prior-depth-staging`. Accepted PriorMap and
DepthConsistency stages are unchanged; no fork, CMake, Studio, SSI, Operations,
CLI, capability or checkpoint identity was edited.

Scope: pinned `launch_normal_prior_depth_loss`. This is the decoded normal
prior versus depth-derived camera normal objective, with its actual positive
weight validity, normalization, detached inputs and **additive accumulated-depth
and alpha adjoints**. It emits no prior or rendered-normal adjoint. Other
normal-supervision modes explicitly refuse.

Actual verification: **2,086 independent CPU objective/finite-difference and
metadata checks**, **601,033 exact-bit software64 comparisons**, both also
passing ASan/UBSan; strict C++ syntax checks for production and the GPU-mode
test; **6/6 Slang compilation, SPIR-V validation and ABI/capability audits**.
No GPU, CUDA, central build, ctest, remote execution or downloads occurred.
The GPU tests below are authored and syntax-checked, **not executed**. This is
not CUDA equivalence, renderer integration or full trainer parity evidence.

## Parent-reported shared numeric failure — unresolved

During this task, the parent reported its first actual M1 DepthConsistency
run failed numeric comparison case48 after47 earlier fixture cases passed:
`fixture(11,12,false,true)`, every accumulated depth `.5e-6f`, alpha `.5f`,
rendered normal `(1,0,0)` CHW, camera `{1,1,0,0}`, weight `.05f`. At depth-gradient
index14 with seed `-.02f`, the reported GPU result was approximately `-.020081`,
versus the independent CPU expectation `-.020000`. This is **parent-reported
DepthConsistency execution evidence**, not a PriorDepth GPU run by this worker.
The parent is collecting remaining numeric/refusal/FD/view results while keeping
that run failed; pinned CUDA diagnosis is pending.

PriorDepth shares the relevant depth geometry, normalization, contribution
arithmetic and gather ordering. Its prior `(1,0,0)` yields the same target for
this case, and both modes are valid at K=90, A=45. The matching case is included
and explicitly labeled in the authored GPU suite. CPU checks assert source
validity, the near-zero summed derivative and the seeded index14 expectation.
The individual opposing derivatives exceed500 while the seed is only.02,
which demonstrates numerical conditioning, **not the cause of the reported
GPU discrepancy**. Float32 geometry, seed accumulation/cancellation and CUDA
atomic ordering remain candidates for measured diagnosis.

No tolerance, input bound or expected value was widened to make it pass. The
frozen DepthConsistency stage and fork were not edited. PriorDepth numeric
qualification must resolve or explicitly disposition this shared case against
the pinned CUDA oracle before any parity claim. Static/CPU passes below do not
resolve that failure.

## Changed paths and provenance

All paths in this table are relative to the staging directory above; every
file is new. Exact commands/results are in `verification/verification.json`.

| Path | Purpose / suggested integration destination |
|---|---|
| `normal_prior_depth.hpp` | API, bounds, semantic declarations, schedule; `src/training/vulkan/` |
| `normal_prior_depth.cpp` | Session adapter/private staging/validated commit; same directory |
| `normal_prior_depth.slang` | Five production passes plus test probe; `src/training/vulkan/shaders/` |
| `normal_loss_soft64.slangh` | Unchanged frozen helper copy; reuse already integrated identical include |
| `mac_normal_prior_depth_test.cpp` | Independent scalar/FD reference and actual GPU-mode tests; `tests/` |
| `normal_loss_soft64_test.cpp` | Unchanged helper test copy; reuse existing test target |
| `verify_staging.py` | Isolated CPU, strict syntax, shader and ABI checks |
| `MAC-NORMAL-PRIOR-DEPTH-HANDOFF.md` | This source/ABI/integration handoff |
| `source-evidence/manifest.json` and ten source blobs | Exact pinned CUDA/caller/decoder files and SHA-256 hashes |
| `verification/` | Commands, logs, CPU executables, SPIR-V/disassembly, delivery inventory |

The pin is **`02f40876803a2cfb78c9602be2dc05a4e433280f`**. Source copies were
obtained with `git show <pin>:<path>` directly, not from dirty working files.
Evidence filenames replace `/` with `__`. The manifest records every hash,
helper reuse, and pre-task hashes of the frozen delivery root files.

The new adapter follows the accepted DepthConsistency Session/barrier/private
allocation pattern. Its camera geometry, reduction tree, contribution packing
and gather order have the same source basis; its prior input, validity and
output ABI are deliberately distinct. Current Session/runtime headers and
Vulkan feature declarations are integration dependencies, not CUDA-pin files.

The helper is an exact copy of the accepted stage's
`normal_loss_soft64.slangh`, originally proved in PriorMap, SHA-256
`6e09110e188757feb7140ea291372d157e35e41acdaddbd3e9a81a60f7071dea`.
Its unchanged CPU test SHA-256 is
`3b672f0dbf526add310b81cc8552b30dea30da4c45189caad7b09637430f49a9`.
Do not overwrite prior stages or duplicate the installed helper/test target.
The verifier checks staged helper/source hashes before compiling.

## Exact source map

Line numbers refer to the pinned Git blobs, reproduced under `source-evidence/`.

| Pinned source | Lines / contract |
|---|---|
| `src/training/kernels/normal_consistency_loss.cu` | 30–40 effective alpha; 43–79 half-pixel ray and expected-depth helper |
| same | 82–167 center/neighbor gates, tangents, cross norm and detached facing sign |
| same | 221–276 shared expected-depth-to-accumulated-depth/alpha adjoints |
| same | 279–305 shared binary64 reduction helpers |
| same | 418–437 `prior_normal_at`: finite prior, norm>=.5, reciprocal normalization |
| same | 439–472 PriorDepth stats: skip aw==0, binary64 A/K/C |
| same | 475–496 PriorDepth finalize: **A>0**, denominator max(A,1), Float32 diagnostics |
| same | 499–543 PriorDepth gradient: no normal output; additive depth/alpha; conditional scalar |
| same | 546–560 scalar cast/multiply; 634–695 launch sequence; 729–760 weighted/unweighted public wrapper |
| `src/training/kernels/normal_consistency_loss.hpp` | 12–20 diagnostic slots; 26–29 shared geometry thresholds; 64–86 PriorDepth additive launch contract |
| `src/training/kernels/normal_loss.hpp` | 26 prior norm minimum .5; 30 rendered norm minimum .1, which is NOT this primitive's threshold |
| `src/training/include/lfs/core/warp_reduce.cuh` | 32–39 XOR butterfly; 90–124 warp-then-block reduction |
| `src/training/trainer.cpp` | 423, 5787–5791 schedule; 5938–5944 normal render request; 6265 onward ROI and shared depth-gradient seeding/merge |
| same | 6512–6610 parent normal-prior gate/load/resample/PriorMap call; 6612–6676 additional PriorDepth call, scaled intrinsics and **normal_loss_weight** |
| `src/core/camera.cpp` | 683–813 prior load/encoding decode, optional gamma/frame transforms, Lanczos resize, undistortion |
| `src/core/image_io.cpp` | 699–736 Y/Z flip, world-to-camera rotation, sRGB decode |
| `src/training/rasterization/fastgs/rasterization/include/kernels_forward.cuh` | 106 camera Z; 648–654 accumulated depth/normal; 699–706 alpha=1-T and output layout |
| `src/training/rasterization/fastgs/rasterization/include/kernels_backward.cuh` | 613–628 alpha-to-T sign and map adjoints; 848–865 depth/normal blend contributions; 922–926 primitive gradient clamps |
| `src/training/CMakeLists.txt` | 67/71 Release `-use_fast_math` |

Core kernel hash:
`77ed2f5c5b9e456688d69848a806842cf257df5973a57e28f234eb71bcd16ee1`.
The `normals` inventory entry covers more than this primitive; the inventory
and shared status are unchanged.

## Distinctions that integration must preserve

| Property | PriorMap | DepthConsistency | This PriorDepth primitive |
|---|---|---|---|
| Compared fields | rendered normal vs decoded prior | rendered normal vs depth-derived normal | decoded prior vs depth-derived normal |
| Image validity | K>=64 and A>=16 | K>=64 and A>=16 | **A>0 only**, no count/coverage floor |
| Denominator | max(A,1) | max(A,1) | **max(A,1)**, still meaningful for 0<A<1 |
| Normal threshold | rendered .1, prior .5 | rendered .1 | **prior .5**, no rendered normal input |
| Geometry alpha threshold | center >1e-3 | center and four neighbors >=.5 | center and four neighbors >=.5 |
| Zero effective weight | PriorMap source still counts a valid underflowed product | skipped | skipped |
| Outputs | overwritten rendered-normal gradient | additive normal/depth/alpha | **additive depth/alpha only** |
| Caller weight | normal_loss_weight | normal_consistency_weight | **normal_loss_weight**, no separate setting |

The pin runs PriorDepth after invoking PriorMap, **without testing PriorMap's
64/16 validity result**. A sparse prior or a 3x3 image with one valid center
can produce a nonzero PriorDepth term while PriorMap contributes zero. Do not
reuse PriorMap/DepthConsistency diagnostics as a gate for this call.

The standalone primitive needs no rendered normal input. The pinned trainer
nevertheless nests it under the normal-prior feature block, which requires
populated rendered normal/alpha, FastGS Gaussian backward, use_normal_loss,
positive normal_loss_weight and a usable loaded target. Additional depth,
shape and camera gates are checked before this call. Preserve that orchestration
separately rather than inventing a new CLI feature from this low-level API.

## Implemented objective and adjoints

P=H*W. Input prior `t[3,H,W]` is already decoded/resampled and resolved into
camera coordinates. `D[H,W]` is accumulated camera Z, not expected depth or
ray range. `a[H,W]` is alpha, not remaining T. Optional `w[H,W]` is the pin's
raw ROI plane, not a photometric mask or normalized byte image.

Centers must be interior. At the center and four neighbors in order
**+x,-x,+y,-y**, require finite D/a, alpha>=`.5f`, and
`E=max(D,0)/alpha >= 1e-6f`. Every neighbor must satisfy
`abs(E_neighbor-E_center) <= .05f*E_center`. Equality is accepted. For already
scaled pinhole intrinsics, compute:

```text
r(x,y) = ((x+.5-cx)/fx, (y+.5-cy)/fy, 1)
tx = E_xp*r_xp - E_xm*r_xm
ty = E_yp*r_yp - E_ym*r_ym
q = cross(tx,ty)
```

Skip when `dot(q,q)<1e-24f`. The detached sign is -1 when
`dot(q,r_center)>0`, +1 otherwise (including zero). Set
`nd = sign*q/norm(q)`. The prior's three components must be finite and
`norm(t)>=.5f`; set `ph=t/norm(t)`. Near-zero prior holes skip. The source
uses **signed, unclamped** `cos=dot(nd,ph)`; no abs, L1 term, epsilon
normalization, image-channel mean or prior-facing flip is substituted.

`aw=alpha_center` without ROI. With ROI, it is Float32(alpha_center*w_center)
for finite positive w, else zero. Skip aw==0, including underflow to zero.
Neither alpha nor ROI is upper-clamped. All surviving centers contribute:

```text
A = sum_binary64(aw)
K = count_binary64(centers)
C = sum_binary64(binary64(aw)*binary64(cos))
valid = A > 0
inv = valid ? Float32(binary64(weight)/max(A,1.0)) : 0
S = sum_binary64(binary64(aw)*(1.0_binary64-binary64(cos)))
    over surviving centers only when inv != 0
loss = Float32(inv * Float32(S))
```

Diagnostics are five Float32 words: `valid,A,K,(A>0?C/A:0),inv`. The source's
sixth slot is alignment padding and is not exposed. With 0<A<1, loss and
adjoints are attenuated by coverage; they are not divided by A. A one-center
flat plane with alpha=.5 and orthogonal prior has loss=.5*weight. The CPU
suite checks hand-derived left/right neighbor gradients for that case.

For a surviving center with inv!=0, let g=inv*aw:

```text
gq  = (-g*sign/norm(q)) * (ph - cos*nd)
gtx = cross(ty,gq)
gty = cross(gq,tx)
gE  = [ dot(gtx,r_xp), -dot(gtx,r_xm),
        dot(gty,r_yp), -dot(gty,r_ym) ]
for neighbor j:
    inv_a = 1/alpha_j
    grad_D_j     += gE_j*inv_a
    grad_alpha_j += -gE_j*E_j*inv_a
```

Prior, camera, ROI, center weights, A, validity membership and facing sign are
detached. Neighbor alpha inside D/alpha remains differentiable. Valid E implies
positive D, so max(D,0)'s reached derivative is1. There is no direct center-depth
or center-alpha-weight adjoint for that center. Border pixels and ROI-zero
pixels can receive neighbor derivatives. No prior or rendered-normal gradient
is returned or reset. Existing finite depth/alpha seeds are accumulated into.

## Precision, bounds and refusal behavior

Production arithmetic is GPU-resident. The only readback is **one uint32
validation status word**; no images, priors, gradients, loss or diagnostics
are read to CPU by the adapter. CPU image math is test-only.

The unchanged software64 helper supplies binary64 reductions/conversions and
the normalizer/diagnostic ratios using UInt64 RNE arithmetic. It is limited to
normal finite binary64 and signed zero in the bounded Float32-derived range,
not general NaN/Inf or binary64-subnormal arithmetic. It avoids Float64 device
requirements and loss of small terms. Reductions follow pinned 256-thread,
<=1024-group grid strides and the 32-lane XOR butterfly then eight warp totals,
using workgroup barriers rather than assuming Metal subgroup width.

Float32 FTZ is explicit for the pinned Release fast-math intent. Exact CUDA
FMA contraction, sqrt/reciprocal/division rounding, near-threshold decisions,
large-coordinate cancellation and double FMA behavior remain unqualified.
No shader compilation or CPU test constitutes CUDA numeric equivalence.

Like the accepted DepthConsistency adapter, the new implementation stages
four depth and four alpha contributions per center, then deterministically
gathers centers **left, right, above, below** at each receiver. The CUDA source
uses unordered atomicAdd. These are the same real-arithmetic adjoints, with
explicitly different possible Float32 summation order. No float-atomic extension
or retry loop is required. Inactive receivers preserve seed bits (including
negative zero and finite subnormals); active additions use the declared FTZ
arithmetic, even when a contribution is zero.

Source nonfinite prior/D/alpha/ROI samples skip in their reached order. Finite
inputs whose reached arithmetic overflows instead **refuse globally**, as do
nonfinite gradient seeds, result addition overflow, malformed metadata,
unsupported declarations or insufficient budgets. The arithmetic checks are
stricter than the unchecked CUDA source. Even unused-corner gradient seeds
must be finite. Initial scalar/diagnostic contents need not be finite because
success overwrites them. Invalid/no-coverage or zero-weight calls write zero
loss and preserve gradients; diagnostics still reflect source validity.

All results are computed privately and status checked before a GPU-to-GPU
commit batch. Caller outputs are not resized and remain unchanged on validation,
allocation or numeric refusal, including partial private allocation failure.
This is **not** a guarantee against device loss/failed commit submission or a
whole optimizer-step/checkpoint transaction. The Session and input/output
buffers must be exclusively owned and stable during the synchronous call.
No nested command batch is allowed. Buffer metadata/declarations cannot prove
semantic provenance, device ownership, lifetime or trusted shader content;
the parent must supply those guarantees.

## API and binary interface

Namespace: `lfs::training::vulkan::normal_prior_depth`. Construct once per
Session with a trusted directory containing the compiled shaders:

```cpp
normal_prior_depth::Foundation prior_depth(session, shader_directory);
normal_prior_depth::Inputs input{
    {decoded_camera_prior_chw, {height,width}},
    {accumulated_camera_z, {height,width}},
    {rendered_alpha, {height,width}},
    optional_roi_plane // const mask::Plane*, Float32 HW, or nullptr
};
prior_depth.evaluate(input,
    {.camera={fx,fy,cx,cy}, .weight=normal_loss_weight},
    {grad_accumulated_z, grad_alpha, scalar_loss, optional_five_word_diagnostics});
```

`Mode::PriorDepth`, `DepthKind::AccumulatedCameraZ`, `PriorSpace::DecodedCamera`
and `AlphaKind::Alpha` are the only accepted declarations. PriorMap,
DepthConsistency, Flatten, expected depth, ray distance, encoded/world/OpenGL
or unresolved-auto priors, remaining transmittance and unknown enum values
refuse. No decode/resample/transpose/CPU fallback is implicit.

All buffers are Float32, N=1, prior C=3 CHW, other planes HW with matching
positive dimensions. Prior extent3P, depth/alpha/ROI/gradient extentsP, loss1,
diagnostics5 words. HWC, byte/bool, extra channels/batches or differently shaped
planes refuse. P<=floor(INT32_MAX/8) is checked before multiplication. A 64-bit
little-endian host is required. Focal lengths must be positive finite;
principal point and weight finite, weight nonnegative.

Exact descriptor sizes, backing ranges, live handles, storage limits and
aligned offsets are checked. Aligned views preserve neighboring bytes.
Output/input and output/output VkBuffer aliases, including disjoint views,
refuse. Read-only inputs may alias. The parent must ensure truthful shape,
dtype and contiguous-layout declarations.

For G=min(ceil(P/256),1024), private words are
`11P+6G+7+(ROI absent ? 1 : 0)`: two P-word result maps, eight P-word contribution
planes, P active flags, 6G double-partial words, five diagnostics, loss, status,
and optional dummy ROI. `sizes().workspace_bytes` conservatively reserves
`4*(11P+6G+8)`. Default logical budget512MiB is adjustable downward. Session
also checks actual allocation costs/staging reserve; device descriptor ranges
limit private buffers. Only status is cleared; all other scratch is written
before use. Dummy ROI is bound but never read.

Push constants: **40 bytes, alignment4**, UInt32 pixels/groups/has_roi/width/
height at0/4/8/12/16 and Float32 weight/fx/fy/cx/cy at20/24/28/32/36.
All entry points use256x1x1 threads. Host assertions and SPIR-V offsets agree.

| Pass / `NORMAL_PRIOR_DEPTH_PASS` | Descriptor order |
|---|---|
| stats / 0 (6) | prior R, D R, alpha R, ROI/dummy R, UInt64 partials W, status RW |
| finalize / 1 (3) | partials R, finals W, status RW |
| gradient / 2 (9) | prior R, D R, alpha R, ROI/dummy R, finals R, contributions W, active flags W, partials W, status RW |
| loss / 3 (4) | partials R, finals R, loss W, status RW |
| gather / 4 (7) | contributions R, active flags R, depth seed R, alpha seed R, depth result W, alpha result W, status RW |
| probe / 5 (2) | UInt64 operation triples R, UInt64 results W; test-only, not registered by Foundation |

Partials/probe have stride8 in even-length generic Buffer<float> allocations;
other storage has stride4. Raw UInt32 input/seed access preserves bits.
Gather requires Shader only; other compiled passes require Shader+Int64 and
**no Float64**. Current Session enables shaderInt64. Dispatches/transfers use
explicit access declarations with the existing barrier planner.

## Verification and parent integration

To reproduce isolated checks without a central build or GPU:

```sh
cd /Users/ben/work/lichtfeld-normal-prior-depth-staging
python3 verify_staging.py
```

The script reads include/define flags from the existing compile database,
writes only within staging, runs the two CPU executables normally and with
ASan/UBSan, syntax-checks full production/GPU test sources, compiles six Slang
entries and validates/disassembles their SPIR-V. `verification/verification.json`
records exact commands and GPU/CUDA/central-build execution=false. CPU linkage
contains libc++/libSystem only.

The CPU reference uses independent geometric unprojection/cross/hypot and a
frozen scalar objective, not shader helpers. FD covers every D/alpha component
of 3x3, 4x5 and 11x12 weighted/unweighted fixtures. Separate checks cover a
hand-derived plane, sparse/zero priors, minimum prior norm, count-independent
validity, A below/at/above1, absence of64/16 gates, detached center alpha/prior,
normalization, depth scale, camera changes, neighbor jumps, invalid propagation,
ROI underflow and metadata/options budgets. The separate unchanged helper test
checks100000 deterministic random pairs and rounding/cancellation/zero/edge
cases against native IEEE double bit patterns.

Authored GPU tests compare all emitted maps/scalars/diagnostics to the independent
reference and exercise actual shader scalar FD, one-center and sparse-prior
cases, boundary thresholds, seeded repeated accumulation, bitwise source/seed
preservation, 513x513 grid strides, dtype/layout/extent/alias refusals, valid
view canaries, nonfinite/intermediate/seed-addition/scalar overflow, private
allocation failure/cleanup and the compiled software64 probe. They are unrun;
all inputs are synthetic, **not CUDA-produced fixtures**.

When the parent permits a build-identity change, integrate only the new
implementation/test files into the suggested destinations. Reuse the identical
installed software64 include/test. Suggested CMake additions (not applied):

```cmake
target_sources(lfs_vulkan_training PRIVATE src/training/vulkan/normal_prior_depth.cpp)
# Before add_custom_target(lfs_training_shaders ...):
set(prior_depth_pass 0)
foreach(pass stats finalize gradient loss gather probe)
    lfs_training_shader(normal_prior_depth_${pass} normal_prior_depth.slang
        -entry normal_prior_depth_${pass}_main -DNORMAL_PRIOR_DEPTH_PASS=${prior_depth_pass})
    add_custom_command(OUTPUT "${CMAKE_BINARY_DIR}/training-shaders/normal_prior_depth_${pass}.spv"
        APPEND DEPENDS "${CMAKE_SOURCE_DIR}/src/training/vulkan/shaders/normal_loss_soft64.slangh")
    math(EXPR prior_depth_pass "${prior_depth_pass}+1")
endforeach()
add_executable(lichtfeld_mac_normal_prior_depth_test tests/mac_normal_prior_depth_test.cpp)
target_include_directories(lichtfeld_mac_normal_prior_depth_test PRIVATE src/training/vulkan)
target_link_libraries(lichtfeld_mac_normal_prior_depth_test PRIVATE lfs_vulkan_training)
add_test(NAME mac_normal_prior_depth_cpu COMMAND lichtfeld_mac_normal_prior_depth_test --cpu-only)
add_test(NAME mac_normal_prior_depth COMMAND lichtfeld_mac_normal_prior_depth_test
    --shader-dir "${CMAKE_BINARY_DIR}/training-shaders")
set_tests_properties(mac_normal_prior_depth_cpu PROPERTIES TIMEOUT 30)
set_tests_properties(mac_normal_prior_depth PROPERTIES TIMEOUT 300)
```

Parent-only commands, after integration and GPU-slot availability:

```sh
cmake --build /Users/ben/work/lichtfeld-local-build/training \
  --target lichtfeld_mac_normal_prior_depth_test -j 2
ctest --test-dir /Users/ben/work/lichtfeld-local-build/training \
  --output-on-failure -R '^mac_normal_prior_depth(_cpu)?$'
```

A parent-created isolated executable can instead link staged `normal_prior_depth.cpp`
and `mac_normal_prior_depth_test.cpp` against the existing Session library and
its dependencies, with the staging include path, then run
`<executable> --shader-dir /Users/ben/work/lichtfeld-normal-prior-depth-staging/verification`.
Existing renderer shaders are required for Session startup. `--cpu-only` avoids
GPU initialization; defining `NORMAL_PRIOR_DEPTH_CPU_ONLY` also removes Session
linkage. The full mode tests the primitive, not a training loop.

## Remaining orchestration and exclusions

Preserve delayed renderer request using
`int(.2f*float(max(1,resolved_total_iterations)))` inclusively and the pin's
backend/normal-prior/availability gates. `scheduled` is only that numeric gate,
not complete authorization to train. Supply the same decoded camera prior as
PriorMap, preserving source identity, RGB decode/gamma/frame resolution,
Lanczos resizing and undistortion behavior. These stages are not implemented
here; wrong/unresolved declarations refuse. No generic image-normal conversion
or per-call CPU preparation substitutes for them.

Supply accumulated renderer Z and alpha at the same resolution; scale intrinsics
in the pin's order `value*float(render_size)/float(camera_size)`. Preserve prior
and image orientation and pixel centers. Seed depth/alpha gradients once from
existing losses, then add PriorDepth and DepthConsistency as the pin does; add
both scalar losses on GPU. When adapting alpha to remaining T, apply
**-grad_alpha once after combining alpha contributions**. Do not reset gradients
or gate this primitive on PriorMap validity.

Parent qualification must first resolve/disposition the shared tiny-depth failure
above, and still needs real Apple execution of these tests/probe,
a pinned CUDA oracle for scalar/diagnostics/seeded depth+alpha maps and fast-math
boundaries, renderer accumulated-depth/alpha backward with its blending and
clamps, prior preparation provenance and trainer/CLI wiring. Flatten remains
outside this delivery. No optimizer/strategy/RNG state, continuation, capability
advertisement or end-to-end normal-supervision claim is added.
