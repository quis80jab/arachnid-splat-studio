# Staged pinned DepthConsistency foundation

Ready for parent review. All new files are under
`/Users/ben/work/lichtfeld-normal-consistency-staging`. The PriorMap staging
delivery is unchanged. No fork, Studio, SSI, Operations, CLI, CMake, capability,
checkpoint identity, or shared evidence file was edited.

Implemented scope: pinned `launch_normal_consistency_loss`, including the
four-neighbor depth geometry, camera-facing orientation, rendered-normal
normalization, alpha/ROI weighting, validity gates, and **additive rendered
normal, accumulated depth, and alpha adjoints**. `PriorMap`, `PriorDepth` and
`Flatten` explicitly refuse. This is standalone source, not trainer parity.

Actual verification: **3,084 CPU objective/finite-difference/metadata checks**,
**601,033 exact-bit software-binary64 comparisons**, both also passing
ASan/UBSan; strict syntax checks of production C++ and the full GPU-mode test;
**6/6 Slang/SPIR-V compilation, validation and ABI checks** (five production
passes plus an arithmetic probe). CPU executables link only libc++/libSystem.
**No GPU, CUDA, native trainer, central build, ctest, remote execution or download
was performed. GPU-mode tests are authored and syntax-checked, not executed.**

## Files and provenance

| New staged file | Purpose / suggested eventual destination |
|---|---|
| `normal_consistency.hpp` | API, declarations, bounds, schedule; `src/training/vulkan/` |
| `normal_consistency.cpp` | Session adapter, private results, checked commit; same directory |
| `normal_consistency.slang` | Five compute passes and test probe; `src/training/vulkan/shaders/` |
| `normal_loss_soft64.slangh` | Exact frozen PriorMap helper copy; shared shader include |
| `mac_normal_consistency_test.cpp` | Independent CPU objective/FD and actual GPU-mode tests; `tests/` |
| `normal_loss_soft64_test.cpp` | Exact frozen arithmetic-test copy; reuse existing integrated test |
| `verify_staging.py` | Isolated CPU/syntax/shader verification, no GPU initialization |
| `source-evidence/manifest.json` and eight source blobs | Exact Git pin and SHA-256 source evidence |
| `verification/` | Commands, logs, CPU executables, SPIR-V/disassembly; not production files |
| this handoff | ABI, exclusions and parent integration instructions |

Every CUDA source anchor below is at commit
**`02f40876803a2cfb78c9602be2dc05a4e433280f`**. Reproduce with
`git show <pin>:<path>`. Evidence filenames replace `/` with `__`; the manifest
records complete hashes. Current Session conventions were read from the fork's
`runtime.hpp/.cpp`, `masked_photometric.hpp`, `mask.hpp`, Vulkan buffer/pipeline
interfaces, `gpu/vulkan_context.hpp`, and the frozen bridge/PriorMap adapter.
Those are integration dependencies, not a claim that the Mac adapter existed
in the CUDA pin.

| Pinned path | Source anchors and load-bearing behavior |
|---|---|
| `src/training/kernels/normal_consistency_loss.hpp` | 25–80 thresholds, diagnostics, additive output contract and distinct prior-depth API |
| `src/training/kernels/normal_consistency_loss.cu` | 30–40 effective alpha; 43–79 intrinsics/rays/expected depth |
| same | 82–167 interior centers, four neighbors, jump gate, tangents/cross norm and detached sign |
| same | 169–218 rendered-normal normalization and signed cosine |
| same | 221–276 cross-product backward, four expected-depth adjoints, depth/alpha atomic adds |
| same | 279–371 binary64 reduction, count/weight validity and Float32 diagnostics/normalizer |
| same | 375–416 additive normal gradient, conditional loss, depth/alpha adjoints |
| same | 546–610 final scalar, workspace and launch sequence; 704 onward weighted/unweighted dispatch |
| `src/training/kernels/normal_loss.hpp` | rendered-normal minimum norm `.1f` |
| `src/training/include/lfs/core/warp_reduce.cuh` | 32–39 XOR warp reduction; 90–124 warp then block reduction |
| `src/training/trainer.cpp` | 423 and 5787–5791 delayed gate; 5938–5944 normal renderer request |
| same | 6265–6271 optional ROI, depth gradient buffer setup/merge immediately following |
| same | 6688–6794 backend/input gates, contiguous tensors, gradient seeding, scaled camera, consistency call |
| `src/training/rasterization/fastgs/rasterization/include/kernels_forward.cuh` | 106 camera Z; 275–289 primitive normal; 648–654 weighted normal/depth accumulation; 699–706 alpha/depth/normal outputs |
| `src/training/rasterization/fastgs/rasterization/include/kernels_backward.cuh` | 613–628 alpha-to-T sign and image adjoint input layout; 848–865 depth/normal contribution to blending; 922–926 primitive gradient clamps |
| `src/training/CMakeLists.txt` | 67/71 Release `-use_fast_math` |

Core kernel SHA-256:
`77ed2f5c5b9e456688d69848a806842cf257df5973a57e28f234eb71bcd16ee1`.
The helper copy is byte-for-byte identical to frozen
`/Users/ben/work/lichtfeld-normal-loss-staging/normal_loss_soft64.slangh`, SHA-256
`6e09110e188757feb7140ea291372d157e35e41acdaddbd3e9a81a60f7071dea`.
Its unchanged CPU test SHA-256 is
`3b672f0dbf526add310b81cc8552b30dea30da4c45189caad7b09637430f49a9`.
The verifier checks these hashes. Do not overwrite the frozen delivery or
install duplicate copies when the parent already has the same helper/test.

The `normals` entry of `tools/training_parity/catalog.py` covers the wider
feature, including priors, schedule, consistency and flattening. This delivery
advances only its DepthConsistency loss/adjoint component.

## Objective, gates and derivatives

Inputs are already GPU-resident, contiguous Float32: N=1 accumulated normal
`n[3,H,W]`, accumulated camera-Z `D[H,W]`, alpha `a[H,W]`, optional raw ROI
`w[H,W]`. P=H*W. These are **not** normalized normals, expected depth, range,
world normals, RGB priors or remaining transmittance. The primitive itself
normalizes n and computes expected depth. No alpha upper clamp is added.

A candidate center must be interior. At the center and all four neighbors,
alpha and accumulated depth must be finite, alpha must be >=`.5f`, and
`E=max(D,0)/a` must be >=`1e-6f`. Neighbor order is **+x,-x,+y,-y**.
Each neighbor must satisfy `abs(E_neighbor-E_center) <= .05f*E_center`.
Equality is accepted in all these comparisons. Invalid centers contribute
nothing; border pixels may still receive depth/alpha adjoints from interior
centers. ROI does not mask neighboring geometry or adjoint receivers.

Using the **already scaled** pinhole intrinsics for this rendered image:

```text
r(x,y) = ((x+.5-cx)/fx, (y+.5-cy)/fy, 1)
tx = E_xp*r_xp - E_xm*r_xm
ty = E_yp*r_yp - E_ym*r_ym
q = cross(tx,ty)
```

Reject the center if `dot(q,q) < 1e-24f`. Otherwise, `sign=-1` when
`dot(q,r_center)>0`, and `+1` otherwise, including exact zero. This sign is
detached. `nd=sign*q/norm(q)`. Skip nonfinite n or `norm(n)<.1f`, then set
`nh=n/norm(n)` and `cos=dot(nd,nh)`. There is no cosine clamp, abs, normal
prior, epsilon denominator, finite-difference factor 1/2, L1 mix or image
channel averaging.

Finally, `aw=a_center` without ROI. With ROI, `aw=a_center*w_center` for finite
positive w, else zero. Skip if **aw==0**, including effective-weight underflow;
this differs from PriorMap's counting behavior. a*w is materialized Float32.
For surviving centers:

```text
A = sum_binary64(aw)
K = count_binary64(centers)
C = sum_binary64(binary64(aw)*binary64(cos))
valid = K>=64 && A>=16
inv = valid ? Float32(binary64(weight)/max(A,1)) : 0
S = sum_binary64(binary64(aw)*(1.0_binary64-binary64(cos)))
    only when inv != 0
loss = Float32(inv*Float32(S))
```

The diagnostics are Float32 `valid,A,K,(A>0?C/A:0),inv`, in that order.
The source's sixth diagnostic workspace word is alignment padding and is not
exposed as initialized data. A can round to16 in diagnostics while still being
below16 for the gate; the tests cover this. Invalid coverage/count or zero
weight writes zero loss and preserves all existing gradient seeds.

For each surviving center with inv!=0, set `g=inv*aw`:

```text
grad_n_center += (-g/norm(n)) * (nd-cos*nh)
gq = (-g*sign/norm(q)) * (nh-cos*nd)
gtx = cross(ty,gq)
gty = cross(gq,tx)
gE = [ dot(gtx,r_xp), -dot(gtx,r_xm),
       dot(gty,r_yp), -dot(gty,r_ym) ]
for neighbor j:
    inv_a = 1/a_j
    grad_D_j += gE_j*inv_a
    grad_a_j += -gE_j*E_j*inv_a
```

There is **no** direct gradient through center alpha's weight, ROI, A, count,
validity comparisons, center depth's jump threshold, camera intrinsics or the
facing sign. There **is** a gradient through neighbor alpha in D/a. Active E
requires positive D, so the reached branch of max(D,0) has derivative1.
A pixel receives the sum of up to four centers. A center's own D/a does not
contribute geometrically to that center's loss, but it can be a neighbor of
other centers. Neither gradient is silently reset.

CPU finite differences freeze baseline membership, aw, inv and sign, and
recompute normal/depth geometry using an independent long-double scalar
objective. They cover every n/D/a variable in weighted and unweighted curved
fixtures. A separate test shows why recomputing alpha weights in naïve finite
differences gives a different derivative. GPU scalar FD tests keep Float32 aw
exactly fixed with test-only ROI compensation when perturbing alpha.

## Numerical and transactional boundaries

All training math is in shaders. Only **one uint32 status word** is read back.
No loss, diagnostic, tensor, normal, depth, alpha or gradient is read to CPU by
`Foundation::evaluate`. CPU geometry exists exclusively in the test program.

The pinned source atomically adds depth/alpha contributions. This adapter
stores all eight scalar neighbor contributions per center privately and
**gathers in receiver order left-center, right-center, above-center,
below-center**, beginning with the existing seed. The normal gradient is a
single center write. This implements the same real-arithmetic adjoints without
requiring float atomics or a retry loop. It deliberately does **not** promise
CUDA atomic summation order or bitwise CUDA parity. Gather is deterministic
for fixed shader/device behavior. Inactive receivers retain their seed bits,
including negative zero and finite subnormals; an active add follows the
explicit Float32/FTZ arithmetic even when its contribution is zero.

The pin skips samples with nonfinite input n, D, alpha or ROI; this adapter
preserves those checks in their reached order. Finite inputs whose reached
arithmetic overflows, nonfinite gradient seeds,
or nonfinite result additions **refuse the entire call**, with caller outputs
unchanged. The stricter intermediate checks are not CUDA behavior claims.
Even an inactive gradient seed must be finite. Initial loss/diagnostic contents
are irrelevant because they are overwritten after success.

The software64 helper is used only where the source uses double: A, K, C, S,
normalizer, ratios and reductions. It supports finite normal binary64/signed
zero in this Float32-derived bounded range, not arbitrary double NaN/Inf or
binary64 subnormal arithmetic. UInt64 RNE arithmetic preserves small terms and
the gate before Float32 casts. Grid-stride assignment and 32-lane XOR 16/8/4/2/1
warp reduction, followed by eight warp totals, reproduce the pinned reduction
structure using workgroup barriers without assuming Metal SIMD width.

Explicit Float32 flush-to-zero follows the pinned Release fast-math intent.
Float32 FMA contraction, division/reciprocal/sqrt rounding, large-coordinate
cancellation, sign/gate boundaries, CUDA double FMA contraction and unordered
atomic additions remain **unqualified against CUDA**. Shader compilation is
not execution evidence. Do not call this exact numeric parity or widen the
normal-loss capability based on these source tests.

Metadata, allocation and numeric validation happen before caller writes. The
adapter allocates private outputs, computes and validates everything, waits
for its status read, then commits GPU-to-GPU copies in one command batch.
It never resizes caller outputs. All buffers are released on success/refusal;
partial allocation failure preserves outputs. This is atomic with respect to
these validation refusals, **not device loss/failed commit submission**, and
not an optimizer-step/checkpoint transaction. The caller must exclusively own
the Session and prevent concurrent mutation of all supplied buffers through
completion. Buffer metadata cannot authenticate tensor meaning, device
ownership, lifetime or trusted shader bytes; parent integration must supply
those guarantees. Calls cannot nest inside an active command batch.

## API and ABI

Namespace: `lfs::training::vulkan::normal_consistency`. Construct once per
Session with an explicit trusted compiled shader directory:

```cpp
normal_consistency::Foundation consistency(session, shader_directory);
normal_consistency::Inputs in{
    {normal_chw, {height,width}},
    {accumulated_camera_z, {height,width}},
    {alpha, {height,width}},
    optional_roi_plane // Float32 mask::Plane*, or nullptr
};
consistency.evaluate(in,
    {.camera={fx,fy,cx,cy}, .weight=normal_consistency_weight},
    {grad_normal_chw, grad_accumulated_z, grad_alpha,
     scalar_loss, optional_five_word_diagnostics});
```

Explicit enums reject other modes, expected/range depth, world/encoded normal
space and remaining transmittance. Unknown enum values refuse too. Declarations
are a caller contract, not a content detector. HWC, byte/bool, multi-batch,
extra-channel or differently sized inputs refuse. All images/planes must be
Float32 with exact extents; there is no implicit conversion or transpose.
Focal lengths must be positive finite; principal point/weight finite and
weight nonnegative. Intrinsics are fixed data, not learned outputs.

Positive dimensions and P<=floor(INT32_MAX/8) are checked before multiplication;
a 64-bit little-endian host is required. Extents: normal inputs/outputs3P,
depth/alpha/ROI/grad_depth/grad_alpha P, scalar1, diagnostics5 words. Valid
aligned subviews are supported with neighboring bytes untouched. Non-live,
wrong-sized, unaligned, outside-backing or oversized descriptors refuse.
Outputs cannot share a VkBuffer with any input or other output, even in
disjoint views. Read-only inputs may alias.

Let G=min(ceil(P/256),1024). Private logical words:
`14P+6G+7+(ROI absent ? 1 : 0)` (3P normal result, 2P depth/alpha result,
8P contributions, P active flags, 6G double partials, five finals, scalar,
status, optional dummy ROI). `sizes().workspace_bytes` reserves the conservative
`4*(14P+6G+8)` bytes. Default per-call logical budget is512MiB; callers can lower
it. The Session separately accounts actual device allocations and staging
reserve. Device maximum storage range is checked for both external and private
buffers. Dummy ROI is bound but not read. Only status needs initialization;
all other private payloads are fully written before use.

All passes have local size256x1x1. Push constants are **40 bytes/alignment4**:
uint32 `pixels,groups,has_roi,width,height` at offsets0,4,8,12,16; Float32
`weight,fx,fy,cx,cy` at20,24,28,32,36. Host assertions and SPIR-V offsets agree.

| Pass / numeric define | Bindings in order |
|---|---|
| stats / 0 | normal R, D R, alpha R, ROI/dummy R, binary64 partials W, status RW (6) |
| finalize / 1 | partials R, finals W, status RW (3) |
| gradient / 2 | normal R, D R, alpha R, ROI/dummy R, finals R, normal seed R, normal result W, contributions W, active flags W, partials W, status RW (11) |
| loss / 3 | partials R, finals R, scalar W, status RW (4) |
| gather / 4 | contributions R, active flags R, depth seed R, alpha seed R, depth result W, alpha result W, status RW (7) |
| test probe / 5 | UInt64 request triples R, UInt64 results W (2); never registered by Foundation |

Partials/probe use UInt64 stride8, transported in even-length generic
`Buffer<float>` storage. Other bindings have stride4 (raw UInt32 preserves
input/seed bits). Gather needs Shader only; other compiled passes require
Shader+Int64, **no Float64** capability. Current Session enables shaderInt64.
The barrier planner receives explicit ComputeRead/Write/ReadWrite and
TransferRead/Write declarations for every dispatch/copy.

## Reproduce isolated checks

```sh
cd /Users/ben/work/lichtfeld-normal-consistency-staging
python3 verify_staging.py
```

This reads the existing central compile database for include/define flags,
then writes only inside this staging directory. It does not run CMake/Ninja,
ctest, Vulkan or a trainer. Exact commands and exit codes are recorded in
`verification/verification.json`; the GPU/CUDA/central-build flags are false.

The GPU-mode suite, currently unrun, adds shader-versus-independent-reference
comparisons, all three scalar finite differences, invalid input and neighbor
propagation, camera changes, gates, zero/underflow ROI, zero weight, additive
seeds/repeated evaluation, border adjoints, 513x513 grid-stride coverage,
nonfinite/overflow refusal, metadata/semantic/layout/descriptor/alias refusals,
logical and physical budgets including partial allocation cleanup, valid
subview canaries, input-byte preservation and real compiled-helper bit probes.
All fixtures are synthetic controlled inputs, **not CUDA-produced evidence**.

## Parent integration, deferred

Copy only the new implementation and test files into the suggested source
locations when the parent chooses to change build identity. The already
integrated frozen software64 include/test can be reused after hash equality;
do not duplicate its test target. Add these entries to `cmake/MacTraining.cmake`
when authorized, with the shader loop before `lfs_training_shaders`:

```cmake
target_sources(lfs_vulkan_training PRIVATE src/training/vulkan/normal_consistency.cpp)
set(consistency_pass 0)
foreach(pass stats finalize gradient loss gather probe)
    lfs_training_shader(normal_consistency_${pass} normal_consistency.slang
        -entry normal_consistency_${pass}_main
        -DNORMAL_CONSISTENCY_PASS=${consistency_pass})
    add_custom_command(OUTPUT "${CMAKE_BINARY_DIR}/training-shaders/normal_consistency_${pass}.spv"
        APPEND DEPENDS "${CMAKE_SOURCE_DIR}/src/training/vulkan/shaders/normal_loss_soft64.slangh")
    math(EXPR consistency_pass "${consistency_pass}+1")
endforeach()
add_executable(lichtfeld_mac_normal_consistency_test tests/mac_normal_consistency_test.cpp)
target_include_directories(lichtfeld_mac_normal_consistency_test PRIVATE src/training/vulkan)
target_link_libraries(lichtfeld_mac_normal_consistency_test PRIVATE lfs_vulkan_training)
add_test(NAME mac_normal_consistency_cpu COMMAND lichtfeld_mac_normal_consistency_test --cpu-only)
add_test(NAME mac_normal_consistency COMMAND lichtfeld_mac_normal_consistency_test
    --shader-dir "${CMAKE_BINARY_DIR}/training-shaders")
set_tests_properties(mac_normal_consistency_cpu PROPERTIES TIMEOUT 30)
set_tests_properties(mac_normal_consistency PROPERTIES TIMEOUT 300)
```

Parent-only commands after integration and after the GPU slot is released
(**not run by this worker**):

```sh
cmake --build /Users/ben/work/lichtfeld-local-build/training \
  --target lichtfeld_mac_normal_consistency_test -j 2
ctest --test-dir /Users/ben/work/lichtfeld-local-build/training \
  --output-on-failure -R '^mac_normal_consistency(_cpu)?$'
```

Alternatively link a parent-created standalone executable from the staged
`.cpp` plus GPU test against the existing Session library/dependencies, include
this staging directory and the normal runtime headers, then invoke
`<executable> --shader-dir /Users/ben/work/lichtfeld-normal-consistency-staging/verification`.
The existing renderer shaders are still required by Session startup.
`--cpu-only` is GPU-free; `NORMAL_CONSISTENCY_CPU_ONLY` builds the test without
any Session linkage. The full GPU mode is primitive testing, not a training run.

## Remaining renderer, CUDA and CLI work

The parent must preserve the pinned schedule: enable normal rendering only
when use_normal_loss is true and iteration>=`int(.2f*float(max(1,total)))`,
with positive consistency weight (or the separate prior conditions). The loss
caller additionally requires FastGS Gaussian backward and populated compatible
normal/depth/alpha outputs. The helper `scheduled` does not infer those gates.
Scale fx/cx by render_width/camera_width and fy/cy by the corresponding heights,
using the pin's operation order `value * float(render_size) / float(camera_size)`.
No rescaling occurs inside the shader.

Render accumulated camera-space normal and Z with the pinned blend weights;
qualify their saved backward state, primitive normal selection/orientation,
projection and clamps. Existing `Operations::backward` has an image/depth path
but no qualified normal-map backward supplied by this delivery. It cannot be
made equivalent merely by feeding a scalar cosine loss to the image gradient.
Seed normal gradients with PriorMap where used, and seed depth/alpha with any
existing depth/prior-depth terms, then add this result. Add scalar loss on GPU.
When converting alpha adjoints to remaining-T, apply **-grad_alpha once** after
combining all alpha sources, not once in this module and again downstream.

Run actual Apple shader/probe tests and a pinned CUDA oracle capturing loss,
validity/diagnostics, all three gradients and seeded accumulation. Qualify
fast-math gates and reduction/atomic rounding before choosing acceptance
thresholds. PriorDepth has a different validity rule (A>0 rather than64/16) and
no rendered-normal gradient; it remains separate. Flatten is a fused raw-scale
regularizer; it remains separate. No prior decoding, auto frame/gamma resolution,
optimizer/strategy/RNG state, checkpoint continuation or CLI/capability change
is implied by this staged primitive.
