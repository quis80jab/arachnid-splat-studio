# SSI startup anchor foundation — staged candidate

Source pin: `02f40876803a2cfb78c9602be2dc05a4e433280f`.
Staging root: `/Users/ben/work/lichtfeld-ssi-anchor-staging`.

Implemented: the single-camera initial-cloud projection/prior collector on Vulkan/Slang, source-native CPU robust cloud bounds, BOTH exact CPU RANSAC affine candidates, and CPU dataset prior/sign selection. This is a startup foundation, not integrated dataset/trainer support, metric calibration, or demonstrated CUDA/Apple parity. No GPU was initialized or run for this delivery. No fork, central build, previous delivery, or Studio file was changed.

## Source inventory and authority

`source-evidence/manifest.json` records full source SHA-256 and Git blob identities. Snapshots are unmodified bytes from the pin. `verify_staging.py` checks both identities and exact CPU excerpt inclusion.

| Pinned file | Lines / meaning |
|---|---|
| `src/training/trainer.cpp` | 425–494: mode mapping, candidate selection/statistics; 2306–2457: empty-cloud disable, sidecar preference, raw fit, image-name→UID association, dataset sum-of-absolute-correlation selection, majority scale sign |
| `src/training/depth_anchor/depth_anchor_cache.cpp` | 93–148: initial cloud validity and CPU robust bounds; 150–275: serial GPU collect / CPU worker fits, prior preparation, scaled intrinsics, near .01; 277–end: fingerprint and sidecar |
| `src/training/depth_anchor/depth_anchor_cache.hpp` | startup CPU/GPU split and raw map API |
| `src/training/kernels/depth_loss.cu` | 435–440: constants; 444–502: GPU collector; 504–629: `RobustFit`/RANSAC; 657–742: collect wrapper; 744–824: both fits and camera candidate selection; 826–843: composed wrapper |
| `src/training/kernels/depth_loss.hpp` | 35–71: numerical constants and anchor fields; 89–116: collector / CPU-fit interfaces |
| `src/core/camera.cpp` | 590–687: loaded prior behavior; 820–825: separate quantization metadata |
| `src/core/include/core/camera.hpp` | camera/prior interfaces |
| `src/core/image_io.cpp` | 601–630: non-uint8 prior first-channel OIIO FLOAT decode; `image_quantization_step` is separate from startup fitting |

`ssi_anchor_pinned.inc` contains **verbatim** pinned lines 504–629 and 744–824. `ssi_anchor_host.cpp` supplies only namespace/type aliases and the same typed constants around these bodies. The public wrapper adds declared domain/budget validation. There is no ordinary least-squares replacement for RANSAC. Bounds and dataset resolution are source-faithful CPU translations with explicit adapters rather than verbatim full trainer functions.

The Slang shader translates the GPU collector and adds numeric status guards. Private zero padding, returned diagnostics, buffer validation, and transaction mechanics are authored behavior. CUDA allocation failures originally return an empty vector; this foundation throws a refusal instead, before committing caller output. This distinction must not be presented as actual CUDA evidence.

## ABI

Namespace: `lfs::training::vulkan::ssi_anchor`. Public header: `ssi_anchor.hpp`.

- `Cloud { const Buffer<float>& data; CloudShape shape; }`: exact contiguous Float32 `[N,3]`, interleaved world XYZ, `components=3`. No generic stride, gather, camera-z input, half or integer encoding.
- `Plane { const Buffer<float>& data; PriorShape shape; }`: exact contiguous loaded-camera Float32 `[H,W]`, `channels=1`, positive dimensions. A contiguous `1HW` may be metadata-squeezed by the caller. Raw uint8/uint16, RGB/HWC, resizing, decode and undistortion are unsupported and must not be passed with a false Float32 declaration.
- `w2c`: exact 16 Float32 words, ROW-major world-to-camera. Only first 12 enter projection; unused fourth row is ignored, including its numeric contents.
- `Intrinsics { fx,fy,cx,cy }`: already scaled to prior dimensions. `scale_intrinsics(camera,camera_width,camera_height,prior_shape)` performs Float32 `sx=priorW/cameraW`, `sy=priorH/cameraH`, then `{fx*sx,fy*sy,cx*sx,cy*sy}` exactly as the cache. No extra half-pixel shift. Finite zero/negative focal values retain the collector's mechanical semantics.
- `Bounds { lo[3],hi[3] }`: world coordinates; inclusive bounds. Defaults are `-inf/+inf`, as source. NaN/reversed bounds, positive-infinite lower or negative-infinite upper bounds refuse.
- `Pair { float x,y; }`: 8 bytes; `(loaded prior value, camera z)`. NOT `(prior,inverse-z)`.
- `Candidate { valid,scale,shift,corr,samples }` and `Anchor { valid,model,scale,shift,floor,corr,samples,disparity,depth }`: matching source field meanings. These are C++ values, not a serialized binary ABI. `model=0` is disparity-space and `model=1` depth-space.
- `Prior`: source enum mapping `Auto=0, Disparity=1, Depth=2` (different from `Anchor.model`).
- `Limits { host_bytes,workspace_bytes }`: mandatory explicit resource policy. Tests use 128 MiB host and `kWorkspaceBytes` device scratch. These are test budgets, not source algorithm defaults.

`Foundation(Session&, shader_directory)` registers one kernel. It is synchronous and non-reentrant, cannot run inside a command batch, and must be destroyed before its Session.

Methods:

```cpp
Bounds bounds(Cloud, Limits); // source-native full cloud CPU readback then quantiles
Collected collect(Cloud, Plane, const Buffer<float>& w2c,
                  Intrinsics scaled, Bounds, Limits);
Anchor fit_camera(Cloud, Plane, const Buffer<float>& w2c,
                  Intrinsics scaled, Bounds, Limits);
Counts collect_device(Cloud, Plane, const Buffer<float>& w2c,
                      Intrinsics scaled, Bounds, Limits,
                      Buffer<float>& output_pairs);
```

Free functions `cloud_bounds(span<float>,Limits)`, `fit_samples(span<Pair>,Limits)`, and `resolve(span<Anchor>,Prior,Limits)` perform only the stages already CPU in the pin. CPU projection/reference routines exist **only in the test**.

`Counts {accepted,stored,returned}` are uint32 host diagnostics: total successful atomic appends, min(total,262144), and `stored>=256 ? stored : 0`. `collect()` returns exactly `returned` pairs. `collect_device()` instead exposes the first `stored` pairs even when fewer than 256, with all remaining pair words zero. That optional device interface is an authored diagnostic/transfer API; source CPU fitting must use `returned`.

## Projection, bounds, sampling and numerical contract

Bounds use source stride `max(1,N/100000)` with integer FLOOR division; each coordinate independently excludes nonfinite values. For fewer than 100 finite values, its axis remains unbounded. Otherwise lower index is `m/50`, upper `m-1-m/50`; margin is `.5f*max(hi-lo,1e-3f)`. `Foundation::bounds` explicitly reads the original cloud back once because the pin does exactly this at startup. It is not a per-training-step fallback.

The GPU collector uses `stride=max(1,N/262144)`, `sampled=ceil(N/stride)`, 256 threads, and `min(ceil(sampled/256),1024)` groups with a grid-stride loop. This is NOT ceil-based subsampling: N=524287 visits 524287 points before clipping to capacity; N=524288 visits 262144. Source indices are `s*stride`.

Reject nonfinite world coordinates; apply inclusive world AABB; compute row-2 dot/translation z; keep finite `z>.01f`; compute camera x/y and floor `fx*xc/z+cx`, `fy*yc/z+cy`; reject outside the image; accept only finite positive loaded prior. No bilinear sampling, visibility/z-buffer, normal, ROI, alpha, occlusion, or duplicate-pixel rejection is present in this source stage. Do not add those to “improve” the fit.

Atomic append order is intentionally unspecified, as it is in CUDA. When accepted exceeds capacity, which valid samples survive also depends on scheduling. CPU RANSAC is deterministic **for an identical ordered pair vector**, not necessarily for repeated collection. Do not sort before production fitting: ordering is part of the pinned RNG sample contract.

Source-filtered nonfinite point/prior/z data remain skipped. Additional bounded-domain refusals:

- nonfinite or subnormal used pose coefficients;
- subnormal finite sampled point coordinates that survive the AABB;
- subnormal accepted prior values;
- nonfinite projected pixel coordinate or floor outside `[-2^31,2^31)` (undefined/nonportable source cast domain);
- nonfinite/subnormal scalar intrinsics or bounds endpoints, finite-input CPU bounds overflow;
- invalid direct host pairs (nonfinite/nonpositive prior, subnormal prior, z<=.01), over-capacity input;
- nonfinite valid fitted candidate/output, invalid mode/shape/extent/alias/budget.

A GPU status bit reports these before any caller output transfer. Unused/filtered prior cells are never inspected. Zero-point collection produces zero counts (with otherwise valid metadata/descriptors); missing maps and malformed/zero-dimensional priors are caller-side startup skips or explicit API refusals, not fabricated anchors. Finite arithmetic at unsupported cast boundaries refuses even if it would later be outside the image.

Arithmetic remains Float32 in projection; source-native CPU fits use binary64 sums and explicit source Float32 quantization. The tests compare an independently centered formulation; they are not an actual CUDA oracle. Shader flags are fixed to `-O -fp-mode precise`. The observed Slang 2026.5 direct SPIR-V contains separate `OpFMul`, `OpFAdd`, and `OpFDiv`, but **zero NoContraction decorations**. Hardware fusion, division rounding, underflow of arithmetic intermediates, and membership immediately at a projection boundary are not qualified against CUDA. Input-subnormal refusal does not establish an all-intermediate denormal guarantee. No bit-exact GPU claim is made.

## Both affine fits, quantization and dataset selection

The retained CPU code:

1. Returns invalid/zero for fewer than 256 samples.
2. Uses upper median z, `floor=max(1e-8f,.05f*median_z)`.
3. Forms Float32 `q[i]=1.f/(z[i]+floor)`.
4. Rejects prior variance <= Float32 `4.f*1.5e-5f`.
5. Fits both `q=a*t+b` and `z=a*t+b`. Ridge is Float32 `1.5e-5f` promoted into binary64 variance division.
6. Uses `seed=0x9e3779b9u ^ uint32(n)` for q, `seed*2654435761u` wrapping uint32 for z, then `state=seed|1` and xorshift13/17/5. Each of 256 trials draws two `%n` indices; abs(dt)<1e-12 skips.
7. Initial all-sample fit supplies residuals rounded to Float32 BEFORE absolute median. `eps=max(3*1.4826*median(abs_res),1e-6+1e-4*abs(initial.b))`. Score stride is floor `max(1,n/16384)`; strict `score>best_score` changes hypothesis; two all-sample consensus refits use <=eps.
8. Candidate valid iff usable, inliers>=`size_t(.3f*n)`, and abs(corr)>=.35f. Correlation uses variance gates >1e-20. Negative scale is permitted.
9. Individual-camera candidate defaults to q on a correlation tie. Both candidates are retained.

Startup fit has NO quantizer deadband parameter. Prior decode has already established its normalized Float32 units: camera.cpp's uint8 fallback divides by255; high-bit-depth uses OIIO FLOAT first-channel decode; grayscale conversion/resampling/undistortion are loader-owned. The separate camera quantization step (1/255,1/65535,0) is for the downstream depth-loss deadband and must be handed through there unchanged. It must not be used to quantize/reweight RANSAC inputs or thresholds. No inverse-depth label is guessed from file type.

`resolve()` mirrors trainer aggregation: auto selects the larger **sum** of absolute valid correlations across cameras, ties favor disparity; explicit modes bypass that choice. It then votes positive versus nonpositive selected scale, filters only when counts differ, drops missing selected candidates, and copies the selected candidate fields while retaining the same floor. Equal sign votes keep both signs. Zero is in the nonpositive group. No usable auto candidates leave Auto and all anchors disabled. It returns same-index entries with dropped entries zero/invalid rather than deleting a map node.

## Resource, ownership and failure guarantees

- Byte indexing bound: `3*N <= UINT32_MAX/4`, `H*W <= UINT32_MAX/4`; exact dimensions, Float32 types, valid aligned descriptor subviews, device `maxStorageBufferRange` enforced.
- Fixed live logical scratch: `2*262144*4 + 2*4 = 2,097,160` bytes. Session's actual allocation ledger/staging budget applies in addition to this limit, including retained allocation capacity.
- CPU pair readback budget checked before dispatch: >=`16*262144+8 = 4,194,312` bytes; it conservatively covers both raw readback and Pair vector. Actual transfer is 8 bytes of counter/status plus at most 2,097,152 bytes of returned pairs. Device-only collect reads only 8 bytes.
- Fit host budget: `64*n` for direct fitting; composed `fit_camera` requires `64*262144 = 16,777,216`, conservatively covering the live collected vector and all source work arrays.
- Bounds budget: full cloud bytes plus `12*(N/max(1,N/100000)+1)` bytes of coordinate reservoirs. For huge clouds, refusal is explicit; there is no hidden streaming change to the pinned estimator.
- `resolve` requires at least `2*sizeof(Anchor)*n` host budget. No worker pool is created by this foundation; pure host fits can be scheduled independently by the parent.
- All private compute completes and the status readback passes before the output copy. Caller output may not alias any input VkBuffer, even a disjoint view. Metadata/allocation/numerical refusal preserves caller output. Device loss or failure during the final Vulkan transfer is not a recoverable transactional guarantee.
- Inputs are never modified. No reference implementation is linked into production. No persistent map/sidecar/camera caches are owned here.

## Parent startup/sidecar integration — still required

The staged code does not implement dataset traversal, prior file I/O/decode/Lanczos/undistortion, missing-camera checks, worker queues, fingerprinting, JSON reads/writes, or trainer ownership. These are measurable exclusions, not silently simulated contracts. The parent must retain these pinned rules:

1. Empty initial cloud clears anchors, keeps configured prior, leaves fit-attempted false, and disables anchored supervision. Otherwise fit-attempted is true.
2. Prefer a valid source sidecar before recomputing; a successfully parsed matching empty anchor map is a cache HIT, not permission to refit.
3. Source schema version is1. Fingerprint starts FNV1a64 `0xcbf29ce484222325`, includes raw schema-int bytes, sorted depth-camera image names, Float32 intrinsics, camera integer dimensions, 16 pose floats when valid, uint64 file size (or0), signed long-long native mtime ticks (or0). It deliberately excludes cloud subsampling/max_cap and prior resize/resolution. Preserve the actual code, not a claim that it hashes the cloud. Native scalar representation/mtime epochs mean cross-platform sidecar fingerprint portability is not established.
4. Path is the FIRST camera carrying depth: `depth_path.parent_path()/depth_anchors.json`; empty if none. The implementation does not search for a geometric common ancestor.
5. JSON has `schema_version`, 16-digit hexadecimal `fingerprint`, `anchors` keyed by image_name; each anchor has selected fields plus both candidates. Parse/schema/fingerprint failures trigger recompute. Preserve atomic write-through behavior; no cache is written here.
6. On cache miss, compute source bounds once from the initial cloud. Skip null cameras/absent priors; load prior, squeeze/contiguize exactly as pinned, scale intrinsics from actual loaded dimensions. Call the GPU collector serially and fit returned pairs on CPU. Keep entries with either valid candidate. Resolve image_name entries into camera UID map before dataset aggregation. Duplicate-name/UID collision and unordered-map iteration policies remain trainer responsibilities; `resolve` receives that iteration order.
7. Resolve mode/sign across the dataset, then hand `Anchor.valid, model, scale, shift, floor` to existing `ssi_depth::ResolvedAnchor` (`model0→Disparity`, `model1→Depth`). Do not fit per rendered training image. Initial-cloud units are reconstruction units; no metric scale accuracy is asserted.

## Integration entries (parent applies; none applied here)

Copy:

```text
ssi_anchor.hpp          -> src/training/vulkan/ssi_anchor.hpp
ssi_anchor.cpp          -> src/training/vulkan/ssi_anchor.cpp
ssi_anchor_host.cpp     -> src/training/vulkan/ssi_anchor_host.cpp
ssi_anchor_pinned.inc   -> src/training/vulkan/ssi_anchor_pinned.inc
ssi_anchor.slang        -> src/training/vulkan/shaders/ssi_anchor.slang
mac_ssi_anchor_test.cpp -> tests/mac_ssi_anchor_test.cpp
MAC-SSI-ANCHOR-ABI.md    -> docs/MAC-SSI-ANCHOR-ABI.md
```

Add alongside existing entries in `cmake/MacTraining.cmake`; place shader registration BEFORE its aggregate shader target is created:

```cmake
target_sources(lfs_vulkan_training PRIVATE
    src/training/vulkan/ssi_anchor.cpp
    src/training/vulkan/ssi_anchor_host.cpp)
set_source_files_properties(src/training/vulkan/ssi_anchor_host.cpp PROPERTIES
    COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
lfs_training_shader(ssi_anchor_collect ssi_anchor.slang
    -entry ssi_anchor_collect_main)
add_executable(lichtfeld_mac_ssi_anchor_test tests/mac_ssi_anchor_test.cpp)
target_include_directories(lichtfeld_mac_ssi_anchor_test PRIVATE src/training/vulkan)
target_compile_options(lichtfeld_mac_ssi_anchor_test PRIVATE
    -fno-fast-math -ffp-contract=off)
target_link_libraries(lichtfeld_mac_ssi_anchor_test PRIVATE lfs_vulkan_training)
add_test(NAME mac_ssi_anchor_cpu COMMAND lichtfeld_mac_ssi_anchor_test --cpu-only)
add_test(NAME mac_ssi_anchor COMMAND lichtfeld_mac_ssi_anchor_test
    --shader-dir "${CMAKE_BINARY_DIR}/training-shaders")
set_tests_properties(mac_ssi_anchor_cpu PROPERTIES TIMEOUT 30)
set_tests_properties(mac_ssi_anchor PROPERTIES TIMEOUT 180)
```

The compiler tracks the `.inc` dependency through `#include`. Keep it adjacent to `ssi_anchor_host.cpp`. The compile options above target the existing Clang/Mac build; an MSVC build would need separately reviewed strict FP flags. Do not add this CPU startup source under a blanket rule forbidding all production CPU arithmetic: the pin explicitly performs bounds, RANSAC, and dataset resolution on CPU.

## Validation and predeclared comparison policy

Run entirely offline in staging:

```sh
python3 /Users/ben/work/lichtfeld-ssi-anchor-staging/verify_staging.py
/Users/ben/work/lichtfeld-ssi-anchor-staging/validation/cpu-test --cpu-only
/Users/ben/work/lichtfeld-ssi-anchor-staging/validation/cpu-sanitized-test --cpu-only
```

`validation/verification.json` records exact executed compiler/Slang/SPIR-V commands, versions, excerpt hashes, and `gpu_executed:false`. C++ uses existing Homebrew clang22.1.8 with the existing Xcode linker selected explicitly; initial default-linker SDK `.tbd` failure is retained in `validation/initial-link-failure.json`. ASan/UBSan CPU tests do not link Vulkan/CUDA (otool audit). Slang2026.5 SPIR-V validates with Shader-only capability, no Float64/Int64, 5 bindings, 64-byte push layout, 256 threads, integer atomic add/or, and finite guards. An initial audit's assumption that `precise` would emit NoContraction failed; that output is retained separately and the actual compiler behavior is recorded, not hidden.

Current offline result: **524 independent CPU reference/fit/metadata checks pass**, ordinary and ASan/UBSan. Three C++ translation units pass `-Wall -Wextra -Werror -fsyntax-only`. Source/Git hashes and both verbatim snippets pass. This does not execute or qualify the GPU tests.

The authored GPU suite covers 0/1/31/32/33/255/256/257 samples, near-plane and pixel-floor boundaries, nonfinite source filtering, transformed cameras, inclusive AABB, 262144 clipping and floor-stride boundaries, zero padding, tiny return counts, input preservation, malformed metadata, aliases/views, numerical and budget refusal, nested-batch refusal, and startup bounds readback. Its test-only geometric reference uses an independently expressed matrix projection in host long double; RANSAC reference uses centered long-double regression, sorted medians, and materialized consensus indices.

Before ANY GPU execution, policy is fixed: prior words/counts/padding/explicit representable boundary fixtures compare exactly; ordinary camera-z compares `abs <= 2e-6 + 4e-6*abs(reference)`; independent host fit fields compare `abs <= 2e-6 + 8e-6*abs(reference)`, floor/count/model/validity exact. Pair ordering is not compared; uncapped collections compare sorted multisets, capped homogeneous fixtures validate count and pair identity. On this arm64 host, long double has 53 mantissa bits (binary64), not a precision wider than double; `validation/host-float-predefines.txt` records this. The reference is independent by formulation, not by a claimed extra-precision type. No tolerance has been tuned to CUDA/Apple observations; no such observations exist for this module. Near projection gates and RANSAC ties require future raw-bit oracle evidence and must not be waived if they disagree.

Parent-only future commands after copying/building (NOT run here):

```sh
/Users/ben/work/lichtfeld-local-build/training/lichtfeld_mac_ssi_anchor_test --cpu-only
/Users/ben/work/lichtfeld-local-build/training/lichtfeld_mac_ssi_anchor_test \
  --shader-dir /Users/ben/work/lichtfeld-local-build/training/training-shaders
```

Independent syntax/reference/sanitizer/shader validation is complete. Source snapshots, commands and a delivery SHA-256 manifest accompany the candidate. GPU behavior, full startup integration, cache portability and actual CUDA numerical agreement remain unverified.
