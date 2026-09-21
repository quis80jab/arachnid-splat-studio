# DepthConsistency rounding diagnosis — candidate, pending GPU qualification

Pin: `02f40876803a2cfb78c9602be2dc05a4e433280f`.
Exclusive staging: `/Users/ben/work/lichtfeld-normal-consistency-rounding-staging`.

The bounded candidate restores a fused positive product/subtraction for the two camera-depth tangent expressions. Both CUDA repeats' **24 depth/alpha words from three active isolated-center cases match the independent CPU fused model exactly**. The same model changes the cross-boundary fixture's selected count from50 to62, matching captured CUDA. This is a justified arithmetic candidate, **not a repaired/qualified full native gate**. No GPU or remote operation has run in this staging.

Original measured Apple evidence remains unchanged:162022checks/5328failures (5324tiny-depth gradients,4diagnostics). The independent mathematical/native test retains its144failures. No test bounds, source thresholds, inputs, old evidence or parent files were changed.

## What differs

The pin's Release options contain `-use_fast_math` for Windows and other CUDA builds (`src/training/CMakeLists.txt:67,71`). Actual capture used NVRTC12.8, `sm_75`, `--use_fast_math`; its compiler/library/device/source provenance remains under `/Users/ben/work/lichtfeld-normal-consistency-cuda-staging/evidence/20260921T014159930094Z`.

Pinned `normal_consistency_loss.cu:130–139` forms each tangent component as `Eplus*rayplus - Eminus*rayminus`. Existing native Slang implements `difference(scaled(...),scaled(...))`; its checked/FTZ helpers establish two rounded products and a rounded subtraction. In a flat tiny-depth image, the latter can produce exact zero where CUDA's fused subtraction retains the negative product's rounding residual.

The candidate computes, for ALL tangent components and ALL images:

```text
negative_product = FTZ(round32(Eminus * rayminus))
tangent = FTZ(fma32(Eplus, rayplus, -negative_product))
```

No case-name, pixel-coordinate, depth-size or fixture branch is added. The existing finite-result refusal and FTZ boundaries remain. The helper changes only the tangent rounding boundary; other arithmetic, gates, normalization, ABI, seeds and deterministic gather are unchanged.

Static anchors in captured `compiled.ptx`:

| Lines | Observed arithmetic |
|---|---|
|1155–1183|pixel rays: add/sub and `div.approx.ftz.f32`|
|1184–1206|tangent/cross `mul.ftz.f32` followed by `sub.ftz.f32`, without explicit `.rn` barriers|
|1207–1209|norm-square multiply and two `fma.rn.ftz.f32`|
|1232–1241|facing dot FMA, `sqrt.approx.ftz.f32`, `div.approx.ftz.f32`, normalized components|
|1343–1380|rendered-normal norm FMA/sqrt, `rcp.approx.ftz.f32`, cosine FMA|
|1419–1437|normal adjoint divisions and fused seed updates|
|1497–1553|adjoint ray dot FMA, approximate reciprocal, float atomic depth/alpha updates|
|3030–3150|corresponding stats geometry/normalization path|

The tangent PTX does not itself spell an FMA. Its unqualified mul/sub can be contracted by the backend; isolated captured outputs support the fused boundary. **No SASS disassembly was performed**, so this is not a claim to have read the exact machine instruction at that site. PTX/CUBIN hashes and opcode inventory are in `validation/static-diagnosis.json`. Other possible contractions are not guessed into the production candidate.

Generated candidate SPIR-V has exactly six explicit GLSL `Fma` instructions in each stats/gradient module. Baseline probe has zero; candidate probe has six. All thirteen shader artifacts validate. Existing Int64 software-binary64 support is retained; no Float64 capability is added. The original `normal_loss_soft64.slangh` copy is byte-identical and unchanged.

## Remaining arithmetic and fixed-policy conflict

The capture uses NVIDIA approximate FTZ division, reciprocal and square root. Host RN division is not an emulator for these instructions. Offline experiments distinguish:

| CPU diagnostic model | First-application mismatches vs both CUDA repeats, 102 native-config-eligible cases | Of those, not explained by ANY <=4 serial-add permutation |
|---|---:|---:|
|Separate products, RN division|5168|5164|
|Fused tangent only, RN division|1622|514|
|Fused tangent + PTX-style dot FMA, RN division|1622|514|
|Fused tangent + dot FMA, RN reciprocal then multiply|1014|0|

These are **CPU hypotheses**, not Apple measurements, CUDA instruction emulation, or the parent's full162022check comparator. Only first applications are compared in this diagnostic; all raw model differences remain in `validation/full-model-comparison.json`. Kernel-only cases rejected by the public API (notably zero focal length) are retained separately, not discarded or waived. The diagnostic reciprocal model is NOT installed in the production patch: its success under the frozen bounds does not prove it is NVIDIA's approximate reciprocal implementation. Likewise, the original gather order is retained rather than choosing an order to fit a capture.

For the exact tiny flat fixture, these two unchanged criteria are mathematically incompatible at depth[14]:

| Reference | Value | Allowed interval under existing depth bound `5e-7 + 1e-4*abs(reference)` |
|---|---:|---|
|Actual CUDA, raw `0xbca4211d`|−0.02003532089293003|[−0.020037824425019325, −0.020032817360840737]|
|Independent mathematical zero increment, seed `0xbca3d70a`|−0.019999999552965164|[−0.02000249955292046, −0.01999749955300987]|

The intervals are separated by `3.0317807920277745e-5`. **No output, including CUDA's own output, can satisfy both fixed tests there.** This is recorded as an unresolved requirements conflict, not a request to relax either criterion. Both original failures remain evidence. Even exact source fusion cannot remove order sensitivity of large float32 atomic cancellations. Full parity repair is not claimed.

## Candidate files and integration

- `normal_consistency.slang`: baseline plus helper include and two tangent call substitutions.
- `normal_depth_tangent.slangh`: new generic fused tangent helper.
- `normal_prior_depth.slang`: OPTIONAL same two substitutions and include. This is justified by the pin's **same** `load_depth_normal_sample` implementation called by both DepthConsistency and PriorDepth. No unrelated PriorDepth algorithm, threshold or normalization change is included.
- `candidate.patch`: exact fork-relative review patch containing only these three files.
- `normal_loss_soft64.slangh`: unchanged dependency copy for isolated compilation, not a proposed modification.

No C++/public API change is required. Parent would copy the two selected shaders and new helper into `src/training/vulkan/shaders/`, then add the helper dependency to their shader custom commands:

```cmake
# For each affected normal_consistency pass (and optionally normal_prior_depth):
add_custom_command(OUTPUT "${CMAKE_BINARY_DIR}/training-shaders/normal_consistency_${pass}.spv"
    APPEND DEPENDS "${CMAKE_SOURCE_DIR}/src/training/vulkan/shaders/normal_depth_tangent.slangh")
```

Keep all existing entry points, `-DNORMAL_CONSISTENCY_PASS` / `-DNORMAL_PRIOR_DEPTH_PASS` values and compiler flags. The patch has not been copied to the fork. No recommendation to mark the native or CUDA gate passing accompanies it.

## Independent offline validation

Commands, all executed under staging:

```sh
python3 arithmetic_model.py
python3 analyze_capture.py
python3 analyze_static.py
python3 -m unittest -v test_rounding_evidence
python3 verify_offline.py
```

- Eight Python tests pass, including exact rational binary32 FMA checks over4096 deterministic operand trials (nonfinite triples skipped), both immutable CUDA repeats, the threshold count, unchanged gate hashes, bounded patch shape, and disjoint fixed-policy intervals.
- Separate C++ implementation:24 captured isolated words per repeat pass; both repeats also pass ASan/UBSan:96 exact comparisons across four executions. Built with `-fno-fast-math -ffp-contract=off`, using explicit `std::fma` only at the candidate site. No Vulkan/CUDA runtime is linked into this CPU test.
- Apple probe C++ passes strict syntax-only compilation. No probe process has run.
- Thirteen SPIR-V artifacts compile/validate: six DepthConsistency, five optional PriorDepth, baseline/candidate diagnostic probes.
- `validation/offline-verification.json` contains exact commands/artifact hashes; `source-evidence/manifest.json` contains pin snapshots, native baseline snapshots and immutable capture/parent-report hashes.

`arithmetic_model.py`, `analyze_capture.py`, `analyze_static.py`, `test_rounding_evidence.py`, `test_rounding_cpu.cpp`, and the copied bounded fixture reader are test/diagnostic code only. None is linked into training. Libm FMA models are explicitly CPU evidence; they are never labeled fresh CUDA results.

## Prepared serialized Apple probe — awaiting grant

A small probe is authored to distinguish fusion from division/sqrt rounding without relying on a complete trainer run:

- `normal_consistency_rounding_probe.slang`: reuses the actual baseline/candidate sampler, reports raw intermediate words and per-neighbor contributions. Authored frozen `inv_norm` comes from immutable CUDA finals. No atomics/gather are performed by this diagnostic.
- `mac_normal_consistency_rounding_probe.cpp`: uses Session, five <=256-pixel captured cases, baseline/candidate × two repeats =20 small dispatches. The cases are exact tiny, one-ULP depth, perturbed fy, cross-boundary, and ordinary11x12.
- Output schema: each record has `name,shader,repeat,status,frozenInvNormBits,words`;64 uint32 words per pixel, stored via low32 bits of uint64 shader output. Slots0 active,1 effective alpha,2–4 tx,5–7 ty,8–10 raw cross,11 norm²,12 norm,13 sign,14–16 depth normal,17–19 normalized render normal,20 render norm,21 cosine,22 g_weight,23 raw-normal scale,24–26 raw adjoint,27–29 tx adjoint,30–32 ty adjoint,33–36 expected-depth adjoints,37–40 depth contributions,41–44 alpha contributions,45–48 neighbor expected depths,49–52 neighbor alphas;53–63 zero padding. High32 output words must be zero.

Request: **one <=60second Apple-only serialized slot**, including <=30seconds independent link against existing parent libraries and <=30seconds device process. Live logical probe payload is <1MiB; Session allocation budget32MiB. No CMake/Ninja build, remote process, new CUDA capture, downloads or repairs. The controller makes one attempt and no retries, records raw outputs, waits/reaps its owned process, and writes `gpu-slot-release.json` immediately on completion/refusal before offline analysis. If timeout occurs, only its owned process group is killed/reaped; timeout remains failure evidence, not a result.

Exact command, **DO NOT RUN until a specific new coordinator grant**:

```sh
python3 /Users/ben/work/lichtfeld-normal-consistency-rounding-staging/run_apple_probe.py \
  --execute-after-coordinator-grant
```

The controller writes only a new timestamped `evidence/` child under this staging root. It links directly against existing libraries; it does not launch a central build. It checks the immutable fixture SHA256 before use. A fresh full parent comparator using `validation/candidate/` can follow in a separately coordinated slot if needed; this initial request is only the bounded diagnostic above.

No new CUDA probe is requested yet: existing actual isolated CUDA outputs establish the tangent candidate, and Apple intermediate words are the next useful measurement. If division/sqrt remains unresolved afterward, a separate reviewed CUDA primitive/source-helper probe will require a new prepared request and explicit grant. No GPU slot is held by this worker now.
