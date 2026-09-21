# Staged pinned normal-prior loss foundation

Everything in this delivery is **new and staged outside the fork**, under
`/Users/ben/work/lichtfeld-normal-loss-staging`. No fork, Studio, Operations,
CLI, CMake, build-identity, capability, or shared evidence file was edited.

Supported primitive: the **PriorMap** path of pinned `launch_normal_loss`.
It is the accumulated-normal versus decoded-prior loss, including its actual
alpha/ROI weighting, invalid-pixel rules, two validity gates, normalization,
detached inputs, and normal-map adjoint. It is not a generic cosine-loss API.
`DepthConsistency`, `PriorDepth`, and `Flatten` are named but explicitly refuse.
Those paths have different derivatives and are mapped below. In particular,
the complete pinned normal-supervision feature calls more than PriorMap.

**Verification performed:** 1,245 independent CPU objective/finite-difference
and metadata checks; 601,033 exact-bit software-binary64 versus native-double
checks. Both executables also pass AddressSanitizer + UndefinedBehaviorSanitizer.
Production C++ and the full GPU-mode test pass strict syntax checks. All four
production compute entries plus the arithmetic test probe compile and pass
SPIR-V validation/ABI audits. No Vulkan/CUDA execution, central build, ctest,
remote job, renderer qualification, or full normal-feature parity claim.

## Deliverables

| Staged path | Purpose / eventual destination |
|---|---|
| `normal_loss.hpp` | API/metadata; eventual `src/training/vulkan/normal_loss.hpp` |
| `normal_loss.cpp` | Session adapter/private GPU staging; same source directory |
| `normal_loss.slang` | Four production passes and a separate test probe; eventual `src/training/vulkan/shaders/` |
| `normal_loss_soft64.slangh` | Bounded integer implementation of binary64 arithmetic; beside the shader |
| `mac_normal_loss_test.cpp` | Independent CPU reference and actual GPU-mode tests; eventual `tests/` |
| `normal_loss_soft64_test.cpp` | Standalone CPU arithmetic tests; eventual `tests/` |
| `verify_staging.py` | Isolated CPU/syntax/shader verifier; does not build or initialize GPU code |
| `source-evidence/manifest.json` and 14 source blobs | Exact pinned files and SHA-256 provenance |
| `verification/` | Worker binaries, SPIR-V, disassembly, logs, command manifest; not production sources |

The staging directory did not exist before this task. Do not include the
source-evidence or verification directory in a production build. Integration
and any move into the fork remain parent-owned.

## Exact source anchors

All CUDA citations refer to
`02f40876803a2cfb78c9602be2dc05a4e433280f`; use
`git show <pin>:<path>` to reproduce them. Line numbers refer to these Git blobs,
not the current working tree. Complete copies are in `source-evidence/` with
slash-separated paths encoded as `__` in filenames.

| Pinned source | Lines / contract |
|---|---|
| `src/training/kernels/normal_loss.hpp` | 14–32 diagnostic slots and thresholds; 36–57 PriorMap launch contract |
| `src/training/kernels/normal_loss.cu` | 35–88 `load_pixel`: skip rules, effective alpha, norms and unclamped cosine |
| same | 126–173 stats/finalize: binary64 sums, count>=64 and sumAlpha>=16, Float32 diagnostics/normalizer |
| same | 176–225 gradient/loss: zero on inactive/invNorm==0, only rendered-normal adjoint, final Float32 cast before scalar multiply |
| same | 228–331 workspace and weighted/unweighted launch variants |
| `src/training/include/lfs/core/warp_reduce.cuh` | 32–39 XOR 16/8/4/2/1 warp reduction; 102–124 warp then block reduction |
| `src/training/trainer.cpp` | 423 constant 0.2; 5787–5806 delayed gate/flatten weight; 5938–5944 normal-render request |
| same | 6265–6271 ROI pointer; 6512–6610 PriorMap wrapper; 6612–6676 additional prior-depth supervision; 6688–6794 depth-normal consistency |
| same | 243–420 auto gamma/frame resolver; 7700–7772 normal-prior loading/configuration |
| `src/core/camera.cpp` | 683–806 normal loading, RGB decode, gamma/frame transformation and resizing; undistortion continues below |
| `src/core/image_io.cpp` | 699–736 Y/Z flip, world-to-camera transform, piecewise sRGB decode |
| `src/training/kernels/normal_consistency_loss.hpp` | 25–80 distinct thresholds, accumulated outputs and prior-depth API |
| `src/training/kernels/normal_consistency_loss.cu` | 50–167 rays, expected-depth gates, tangents/cross product and detached sign; 223–276 neighbor adjoints |
| same | 348–374 consistency validity/normalizer; 477–502 prior-depth validity uses sumAlpha>0 instead |
| `src/training/rasterization/fastgs/rasterization/include/kernels_forward.cuh` | 275–289 smallest-axis camera-facing primitive normals; 644–654 weighted normal accumulation; 699–706 output alpha/depth/normal distinction |
| `src/training/rasterization/fastgs/rasterization/include/kernels_backward.cuh` | 19–27 clamp helper; 380–410 detached axis/sign rotation chain; 848–881 normal contribution to blending; 924–926 primitive normal-gradient clamps |
| `src/training/rasterization/fastgs/rasterization/include/kernel_utils.cuh` | 389–403 smallest raw-scale flatten regularizer |
| `src/training/CMakeLists.txt` | 67/71 CUDA Release `-use_fast_math` |

Pinned core hashes (all 14 hashes are in the manifest):

```text
e26ca9b079da36f50e78f7d74b2ea9b5a8baa63f2cb47204be5b66ae68ed3197  normal_loss.cu
919ff9dd94bba2edd1f3aaa7ad593db40ca703a45370699c220cd105df7af5d2  normal_loss.hpp
77ed2f5c5b9e456688d69848a806842cf257df5973a57e28f234eb71bcd16ee1  normal_consistency_loss.cu
897a3e6c53838f4bb22046f61c3ac556a907672fdd705c22f32b28821bdc3a3e  normal_consistency_loss.hpp
5ccd63bbe531aa477b2808209862eeed78dcc459f2a38df37f19d16e9dbd275c  warp_reduce.cuh
f01fde826f74e2eab173e02c77fffab3bcbb7cfc20dee27f4b45d1c18948511d  trainer.cpp
```

The existing `tools/training_parity/catalog.py` entry `normals` explicitly lists
prior, auto gamma/frame, delayed start, consistency, flattening and invalid-map
contracts; `docs/MAC-PARITY-LOOP.md` C10 includes normals. This staged primitive
advances only the PriorMap loss part. Neither inventory nor shared status was
edited.

## PriorMap semantics implemented

Let P=H*W, n[p] be the **accumulated** rendered camera-space normal, t[p] the
decoded camera-space prior, a[p] the rendered alpha, and w[p] optional ROI.
The caller must not supply RGB image state or remaining T as these inputs.

A pixel is inactive if any component of n/t or alpha is nonfinite, or
`a <= 1e-3f`. With ROI, it is inactive if w is nonfinite or `w <= 0`.
It is also inactive if `norm(t) < .5f` or `norm(n) < .1f`. Equality at the norm
thresholds is accepted. Norms are Euclidean norms. Near-zero decoded priors
represent holes, and nearly cancelled blended normals are intentionally skipped.
These are **pixel skips**, not whole-image errors.

For active pixels:

```text
aw = Float32(a*w) if ROI exists, else a
th = t / norm(t)
nh = n / norm(n)
c  = dot(nh, th)                   # no clamp, abs, sign alignment or L1 mix

A = sum_binary64(aw)
K = count_binary64(active)         # not count of nonzero aw after multiplication
C = sum_binary64(binary64(aw) * binary64(c))
valid = (K >= 64) && (A >= 16)
inv = valid ? Float32(binary64(weight) / max(A, 1.0)) : 0

g_n[p] = -inv * aw / norm(n) * (th - c*nh)  # Float32, for active and inv!=0
g_n[p] = 0                               # otherwise
S = sum_binary64(binary64(aw) * (1.0_binary64 - binary64(c)))
    over active pixels only when inv != 0
loss = Float32(inv * Float32(S))
```

No factor of 3, pixel-count denominator, `1e-8`, mean over valid count,
coverage clamp, target sign correction, `abs(c)`, or epsilon-normalized vector
is substituted. Invalid images (insufficient count/coverage) produce loss=0 and
all gradient=0, with diagnostic counts/weight sums still available. Weight zero
also produces zero loss/gradient; diagnostics may still mark the image valid.

Diagnostics are five Float32 words in source slot order:
`valid,sumAlpha,count,meanCos,invNorm`. `meanCos=C/A` for A>0, otherwise zero.
The source reserves a sixth slot for alignment without writing it; this API
does not expose undefined bytes or claim a raw CUDA partial-buffer ABI.

Alpha, ROI, target, validity membership and denominator are detached. There is
**no direct alpha adjoint** in PriorMap even though its scalar depends on alpha.
Only the accumulated-normal gradient is emitted, overwriting its output.
Rasterizer blend-weight backward may subsequently turn this normal gradient
into opacity/position/conic gradients; that is a distinct unported chain here.

The pinned trainer passes **ROI only**, through `roi_weight_ptr_on_stream`, to
this kernel. Photometric mask modes, AlphaConsistent auxiliaries, byte bands,
and user segmentation masks are not interchangeable with this plane. No mask
remap or uint8 normalization is performed by this foundation.

## Precision and supported numerical boundary

A Float32 reduction would change the gate. The tests include 63 weights of
0.25 and one `nextafter(0.25f,0)`: the actual sum is below 16, while its Float32
diagnostic rounds to 16. The implementation evaluates the gate before that cast.

The current `src/gpu/vulkan_context.hpp` explicitly enables shaderInt64 and
does not enable shaderFloat64. `normal_loss_soft64.slangh` therefore implements
bounded binary64 RNE add/subtract/multiply/divide and Float32 conversions with
UInt64 integer operations, including guard/round/sticky bits and a two-limb
106-bit multiply. It is **not** a pair-of-floats approximation. Reductions use
the pinned grid-stride assignment (256 threads, <=1024 groups) and explicitly
emulate its 32-lane XOR butterfly followed by the eight warp totals. Full
workgroup barriers avoid dependence on Apple's subgroup width. No FP64 shader
feature or CPU tensor calculation is required.

The helper accepts finite normal binary64 and signed zero only. It is not a
general IEEE NaN/Inf/subnormal library. Here its values derive from finite
Float32 samples/products, a positive bounded pixel count and positive
normalization denominator; their binary64 exponent range remains safely normal.
Float32 arithmetic overflow or nonfinite intermediate/result refuses the whole
call before commit. This is intentionally stricter than CUDA's unchecked
overflow of finite huge normal components/coverage statistics. Such cases are
not silently treated as successfully supported data.

Float32 arithmetic explicitly flushes subnormals at load/arithmetic boundaries
to model the pinned Release FTZ path. Diagnostic binary64-to-Float32 conversions
use RNE and retain their bit result; subsequent Float32 arithmetic flushes tiny
operands/results. Debug CUDA arithmetic is not a separately qualified mode.
No clamping hides an overflow. Nonfinite **supplied samples** still skip, as
required by the source; that is distinct from finite-input arithmetic failure.

This preserves the source formulas, normalization precision, round points,
and reduction tree; it does **not** prove CUDA bit parity. CUDA Release may
contract the double loss product+sum, whereas this implementation uses explicit
binary64 multiply then add. FP32 sqrt/reciprocal/division/FMA/FTZ boundaries and
final driver lowering also need an actual pinned CUDA oracle. The independent
geometric reference uses long double/hypot and tolerances rather than sharing
shader expressions. The identical software-integer helper is additionally
tested against native IEEE double at 601,033 exact-bit cases; GPU execution of
that code remains unverified and has its own authored test probe.

## Explicitly unsupported components and their actual contracts

| Mode / dependency | Source behavior; why PriorMap cannot stand in for it |
|---|---|
| `DepthConsistency` (refuses) | Interior pixels only; center and all four neighbors must have finite depth/alpha and alpha>=0.5. E=max(depthAccum,0)/alpha must be >=1e-6. Every neighbor depth jump must be <=0.05*centerE. Central-difference camera-space tangents use pixel rays `(x+.5-cx)/fx,(y+.5-cy)/fy,1`. Cross norm squared must be >=1e-24; normal is flipped toward camera by a detached `dot(nraw,centerRay)>0` sign. Rendered normal norm must be >=0.1. Uses count>=64 and alpha/ROI sum>=16. Adds to normal, accumulated-depth and alpha gradients. |
| `PriorDepth` (refuses) | Same depth-neighborhood construction and detached facing sign, compared to a finite decoded prior with norm>=0.5. **Only sumAlpha>0 is required**; no 64/16 coverage gate. Denominator still max(sumAlpha,1). Adds only depthAccum/alpha gradients. The pinned trainer calls this *in addition to* PriorMap with `normal_loss_weight` when depth/intrinsics are available. |
| Depth adjoint (not implemented) | Center alpha is a detached loss weight; center depth/alpha also participate in detached validity tests. Geometric derivatives scatter to four neighbors through cross-product tangents and E: `dDepth += gE/alpha`, `dAlpha += -gE*E/alpha`. There is no derivative of the center weight/normalizer/sign/validity. Invalid negative depth is rejected before the max derivative matters. Existing gradients are accumulated, unlike PriorMap overwrite. |
| `Flatten` (refuses) | Fused FastGS optimizer regularizer selects smallest **raw log scale**, ties X then Y then Z, and adds `3*flattenWeight*exp(s_min)/n_elements` to that channel; n_elements=3*N. It is not a normal-map loss. Activated smallest-axis selection for the renderer is a separate operation. |
| Prior decode/frame/resize (refuses unresolved spaces) | Files use RGB n*.5+.5, possibly sRGB. Decode to [-1,1], resolve gamma/frame, optionally flip Y/Z or rotate world->camera, resize with Lanczos radius2, and apply camera undistortion before this primitive. Target/render mismatch triggers upstream resize, not an inferred reinterpretation by this API. |

The frame resolver samples up to 16 views/4096 samples each, compares median
unit-norm deviations for linear versus sRGB, refuses unusable deviations >0.3,
and scores camera-facing fraction for OpenCV/OpenGL plus 24 proper world-axis
rotations. Auto needs score>=0.9; a forced frame bypasses that score gate after
earlier validity checks. None of this is fabricated from tensor values here.
Only explicitly declared already-decoded camera-space priors are accepted.

The source's normal renderer chooses the rotation column of the smallest
activated variance, flips it toward the camera, transforms it to camera space,
then **accumulates** it with the same alpha*T blend weights as depth/color.
The output is CHW, without background addition or division by alpha. Its
backward uses detached axis/sign selection and the quaternion chain, and clamps
per-warp primitive normal gradients to +/-1e4 before atomic accumulation.
These clamps belong to rasterizer backward, **not this loss**. This module does
not emit normals, repurpose RGB as normals, add a generic normal buffer to
Operations, or claim the current Mac rasterizer implements those channels.

## Schedule and integration invariants

`start_iteration(int32_t total)` reproduces the pinned expression:

```text
int(0.2f * float(max(1, resolved_total_iterations)))
```

`scheduled(enabled,iteration,total)` is `enabled && iteration>=start`, with
negative iterations rejected. The threshold uses FP32 conversion/multiply and
truncation; there is no warmup ramp or depth-loss decay substitution. At total
30000 it starts at iteration6000. Tiny totals can start at zero.

The standalone kernel itself is unscheduled. The parent must use the helper
before requesting renderer normals, then preserve the pinned conditions:
FastGS Gaussian backward, enabled normal supervision, positive term weight,
usable available prior for PriorMap, and valid output maps. The render request
allows consistency without a prior when its weight is positive. Flattening
uses the same delayed enabled gate on its separate fused path. Current Mac
capabilities remain unsupported until the parent qualifies both renderer and
loss wiring; running this primitive alone must not enable the whole feature.

## Session API, ABI and refusal behavior

Namespace: `lfs::training::vulkan::normal_loss`.

```cpp
Foundation normal_loss(session, shader_directory); // once per Session
Inputs input{
    {accumulated_normal_chw, shape},
    {rendered_alpha, {height,width}},
    {decoded_camera_prior_chw, shape},
    optional_roi_plane // const mask::Plane*, Float32 HW, or nullptr
};
normal_loss.evaluate(input,
    {.weight=normal_weight, .mode=Mode::PriorMap,
     .prior_space=PriorSpace::DecodedCamera},
    {grad_accumulated_normal_chw, scalar_loss, optional_five_word_diagnostics});
```

`Shape`/`Image` use the existing photometric declarations (N=1,C=3); all supplied
planes/images are Float32, contiguous and already on the same live Session.
Tensor dtype/stride/allocation provenance must be checked by a future adapter;
a raw Buffer declaration cannot authenticate those properties. HWC, byte/bool,
batched or extra-channel inputs, mismatched shapes and unknown enums refuse.
`PriorSpace` alternatives EncodedRGB/OpenGLCamera/World/UnresolvedAuto refuse.
No implicit decode/transpose/copy-to-device fallback exists.

Require positive H/W and P<=floor(INT32_MAX/3), checked before multiplication.
Normals/prior/gradient each need exactly3P words, alpha/ROI P, loss1, diagnostics5.
Device storage limits, aligned view bounds and the existing Session allocation
ledger apply. Outputs must already exist; no caller buffer is resized. Read-only
inputs may alias; output/input and output/output VkBuffer aliases, including
disjoint views, refuse. Valid aligned views work without touching neighboring
bytes. Calls cannot nest in an active GPU command batch.

The adapter stages all results privately, reads one validation uint32, then
commits GPU-to-GPU copies only on success. No image/normal/mask/gradient/loss or
diagnostic readback is performed in production. Caller outputs survive metadata,
allocation-budget and numerical refusals. Device loss/submission failure is not
a transaction guarantee. Calls are synchronous and are not a full optimizer-step
transaction. Unsupported-mode refusal never zeros existing gradients.

Temporary words: `3P + 6*groups + 7`, plus one dummy word when ROI is absent;
groups=min(ceil(P/256),1024). This includes gradient, scalar, five diagnostics,
binary64 partials and status. Dummy ROI is bound but not read. Only status is
cleared on the GPU; other private output ranges are fully written. Existing
Session staging reserve covers the single status read.

All passes use 256 threads. Push constants are 32 bytes, aligned4:
uint32 `pixels,groups,has_roi,reserved` at0/4/8/12, Float32 `weight` at16, uint32
padding at20/24/28. Host assertions and inspected SPIR-V offsets agree.

| Pass | Bindings, in order |
|---|---|
| stats (6) | rendered R, alpha R, prior R, ROI/dummy R, binary64 partials W, status RW |
| finalize (3) | partials R, five finals W, status RW |
| gradient (8) | rendered R, alpha R, prior R, ROI/dummy R, finals R, gradient W, partials W, status RW |
| loss (4) | partials R, finals R, scalar W, status RW |
| test probe (2) | raw UInt64 requests R, raw UInt64 results W; not registered by Foundation |

Partials use 8-byte UInt64 strides on GPU, transported in even-length
`Buffer<float>` storage. All other buffers use 4-byte strides. Every compiled
pass requires only Shader+Int64; no Float64/Int16/Float16 capability. Explicit
compute/transfer declarations use the existing Session barrier planner.

## Reproduce worker checks without a central build

```sh
cd /Users/ben/work/lichtfeld-normal-loss-staging
python3 verify_staging.py
```

This reads compile flags from the existing central compile database, strips
the original object/source arguments, and writes **only under staging**. It
does not invoke CMake, Ninja, ctest, a native training executable, Vulkan, CUDA,
or a remote host. It compiles the two CPU test programs normally and with
ASan/UBSan, syntax-checks the adapter and complete GPU test, builds five Slang
entries, validates/disassembles SPIR-V and checks hashes/ABI/capabilities.
`verification/verification.json` records exact commands and explicitly marks
GPU/CUDA/central-build execution false. `cpu-linkage.log` shows libc++ and
libSystem only for the CPU reference executable.

CPU objectives use an independent long-double geometric model and finite
differences, not production helpers. Tests cover normalization/antiparallel
sign, scale invariance, skip thresholds, detached-alpha distinction, count and
coverage gates (including the Float32-rounded diagnostic trap), ROI weights,
schedule and metadata overflow. The separate software-arithmetic test covers
100000 deterministic random pairs plus zero/sign/cancellation/tie/exponent/
subnormal-conversion boundaries against native double bit patterns.

The authored **actual GPU mode**, currently unrun, adds shader-versus-reference
comparisons, GPU scalar finite differences, skipped nonfinite input samples,
all-zero/negative ROI, zero weight, grid strides past1024 groups, unknown-mode/
prior-space/dtype/layout/shape and descriptor refusals, valid/disjoint alias
views, canary outputs, numerical overflow, allocation failure before/after
staging starts, cleanup/reuse, and exact-bit tests of the compiled software64
probe. Inputs are synthetic controlled tensors; none are CUDA-produced fixtures.

## Parent build additions, deferred until integration is authorized

Move only the implementation/tests to the destinations listed above when the
parent chooses to change the fork identity. A helper include dependency is
required so a software64 edit actually rebuilds all shader passes.

```cmake
target_sources(lfs_vulkan_training PRIVATE src/training/vulkan/normal_loss.cpp)
# Before add_custom_target(lfs_training_shaders ...):
set(normal_pass 0)
foreach(pass stats finalize gradient loss probe)
    lfs_training_shader(normal_loss_${pass} normal_loss.slang
        -entry normal_loss_${pass}_main -DNORMAL_LOSS_PASS=${normal_pass})
    add_custom_command(OUTPUT "${CMAKE_BINARY_DIR}/training-shaders/normal_loss_${pass}.spv"
        APPEND DEPENDS "${CMAKE_SOURCE_DIR}/src/training/vulkan/shaders/normal_loss_soft64.slangh")
    math(EXPR normal_pass "${normal_pass}+1")
endforeach()
add_executable(lichtfeld_mac_normal_loss_test tests/mac_normal_loss_test.cpp)
target_include_directories(lichtfeld_mac_normal_loss_test PRIVATE src/training/vulkan)
target_link_libraries(lichtfeld_mac_normal_loss_test PRIVATE lfs_vulkan_training)
add_test(NAME mac_normal_loss_cpu COMMAND lichtfeld_mac_normal_loss_test --cpu-only)
add_test(NAME mac_normal_loss COMMAND lichtfeld_mac_normal_loss_test
    --shader-dir "${CMAKE_BINARY_DIR}/training-shaders")
set_tests_properties(mac_normal_loss_cpu PROPERTIES TIMEOUT 30)
set_tests_properties(mac_normal_loss PROPERTIES TIMEOUT 300)
add_executable(lichtfeld_mac_normal_soft64_test tests/normal_loss_soft64_test.cpp)
target_compile_features(lichtfeld_mac_normal_soft64_test PRIVATE cxx_std_23)
target_include_directories(lichtfeld_mac_normal_soft64_test PRIVATE src/training/vulkan/shaders)
target_compile_options(lichtfeld_mac_normal_soft64_test PRIVATE -ffp-contract=off)
add_test(NAME mac_normal_soft64 COMMAND lichtfeld_mac_normal_soft64_test)
```

Parent-owned commands after those additions (not run by this worker):

```sh
cmake --build /Users/ben/work/lichtfeld-local-build/training \
  --target lichtfeld_mac_normal_loss_test lichtfeld_mac_normal_soft64_test -j 2
ctest --test-dir /Users/ben/work/lichtfeld-local-build/training \
  --output-on-failure -R '^mac_normal_(loss(_cpu)?|soft64)$'
```

For a parent-created standalone test executable linked against the preserved
Session library, the GPU invocation is
`<executable> --shader-dir /Users/ben/work/lichtfeld-normal-loss-staging/verification`.
It needs `normal_loss.cpp`, the staged header include path, the existing Session
link dependencies/renderer shaders, and all five staged SPIR-V files. A GPU-mode
run executes no optimizer/training loop and does not claim a normal renderer.

Remaining qualification: actual Apple execution of the integer64 probe and
normal tests; pinned CUDA oracle checks for FP32/Release and double FMA rounding;
camera-prior decode/resample/frame provenance; accumulated-normal renderer
forward/backward with its detached selection and clamps; GPU scalar addition;
separate consistency, prior-depth and flatten primitives/accumulation; the
pinned schedule/backend/availability gates. Until those are complete, preserve
the existing unsupported normal-loss capability and all checkpoint identities.
