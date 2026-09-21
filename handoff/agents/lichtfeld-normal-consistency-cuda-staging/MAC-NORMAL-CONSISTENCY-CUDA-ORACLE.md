# Actual pinned DepthConsistency CUDA oracle

The single newly prepared attempt executed successfully on scanstation2's RTX2080. It compiled **unmodified pinned DepthConsistency kernel/helper excerpts**, then completed two designed workloads: **119 cases, 114 actual kernel cases, 456 launches each**. All structural checks passed. **The repeats differ**; both raw workloads and every observed difference remain intact. No numerical criterion was waived and no native/CUDA implementation or tolerance was changed.

**GPU slot released at 2026-09-21T01:42:31.895231Z.** The remote supervisor waited for its isolated child and exited. No live capture child, retry, background worker or further remote action remains. The coordinator owns the GPU slot. All subsequent work was offline.

All authored files and local evidence are under `/Users/ben/work/lichtfeld-normal-consistency-cuda-staging`. No fork/CMake/Studio, prior SSI delivery, Huygens implementation, or shared build was edited. This is extracted-kernel evidence, **not full trainer or Apple/CUDA parity**.

## Principal finding: exact small-depth fixture

The captured case `small_depth_exact_seeded` is exactly H11×W12, alpha=.5, accumulated depth=`Float32(.5e-6)`, normal CHW=(1,0,0), no ROI, intrinsics{1,1,0,0}, weight=`Float32(.05)`, normal/depth/alpha seeds=.01/−.02/.03; each seed array's first word is negative zero. The request stores all inputs as raw words.

| Pixel14 depth adjoint | Value | Float32 bits |
|---|---:|---|
| Actual CUDA repeat1 | −0.02003532089293003 | `0xbca4211d` |
| Actual CUDA repeat2 | −0.02003532089293003 | `0xbca4211d` |
| Independent binary64 / Decimal50 objective | −0.019999999552965164 | `0xbca3d70a` when rounded |
| Independent per-operation FP32, receiver gather | −0.02008056640625 | `0xbca48000` |

The FP32 model matches all eight values from the coordinator's **CPU-only** diagnostic. That diagnostic matches the native failure log's printed decimals; **raw Mac words were not available**, so this delivery does not assert a bitwise Mac comparison.

The original four-pass CUDA route produces nonzero depth error against the high-precision geometric target: **92 depth components** in this exact case fall outside the existing component policy, with maximum absolute error0.00017939273186584614. The same final result is also retained as the first-application snapshot. Its loss is `0.05000000074505806`, diagnostics `[valid=1,sumAlpha=45,count=90,meanCos=0,invNorm=0.0011111111380159855]`. The sixth workspace slot remains its31.0 canary and is not a diagnostic. Loss, normals, alpha adjoints and diagnostics pass the independent CPU policy for this case; the depth failures are not suppressed.

Four additional cases run the **same unmodified unweighted gradient and loss kernels** after copying the exact actual baseline finals from the same repeat. Prepared normal inputs retain only center13,15,2 or26. Center2 is a border and does not participate. This isolates the three contributing centers to receiver14 without changing its geometry or normalization:

| Center | Actual isolated depth14 result | Bits |
|---|---:|---|
| 13 | −555.5556030273438 | `0xc40ae38f` |
| 15 | +555.5556030273438 | `0x440ae38f` |
| 26 | −0.000015789839380886406 | `0xb784746c` |

The third term is zero in the separate-operation FP32 model, and that model's center15 term is+555.5555419921875. Thus per-center arithmetic already differs before multiple centers accumulate.

Enumerating all six serial FP32 addition orders of the actual isolated terms, beginning with the actual seed, yields only `0xbca4211d` or `0xbca40000` (−0.02001953125). Both actual repeats select a value in this set. The Mac-like FP32 model value `0xbca48000` is outside it. **Atomic ordering alone therefore does not explain the difference from that model.** This is an offline order-set inference, not a trace of CUDA scheduling. Zero-initialized atomic destinations also cannot recover the sign of a zero contribution.

Compiled PTX contains float atomic adds, FTZ FMA, approximate FTZ division/square root and binary64 reductions. FMA/contraction, approximate operations and cancellation are relevant candidates for the per-center differences. This capture does not isolate each instruction's causal contribution or decode the CUBIN's machine instructions. It would be unjustified to label the remaining gap a port bug—or to declare parity—solely from the high-precision CPU comparison.

The two-application case repeats the **full four-pass route on the existing gradient buffers without reseeding**. CUDA depth14 is `0xbca4211d` after both first and second applications. At this cancellation scale, seeded floating additions do not behave like adding a pre-summed real-arithmetic increment twice. Both snapshots and the independent prediction remain recorded.

## Actual repeat observations and numerical results

Both workloads completed on the same compiled module/context. There are270 differing raw-word observations in34 case/field records across10 cases, representing **135 distinct output components** because first/final snapshots coincide for the varying one-application cases:

- Depth:19 components, maximum1ULP /1.862645149230957e-9.
- Alpha:116 components, maximum2ULPs /3.725290298461914e-9.
- No repeat difference in normal gradients, loss, diagnostics, partial sums, inputs, seeds or padding.
- The exact small-depth case and its two-application variant match between repeats; ordinary scenes and the ROI-center receiver case exhibit the observed variation.

`repeat-differences.json` lists every case, field, index and pair of raw words. No equality assertion, averaging, chosen “best run”, overwrite, or synthetic repeat was used.

Per repeat,69 of114 kernel cases pass the independent binary64 comparison;45 are flagged. The two explicit FP32 models each pass70 cases. All ordinary-scene cases pass the independent policy, including their small repeat variations. These are CPU-model comparisons, not Apple results. Every model's differing rounded value and outside-policy entry is kept in `numeric-observations.json`.

The flagged set includes the exact/nearby small-depth configurations, isolated contributors, most depth/intrinsic perturbations, two jump-boundary partial-sum observations, cross-norm thresholds, deliberately invalid intrinsic/weight diagnostics and finite overflow inputs. For example, `cross_boundary_near` records CUDA count62/sumAlpha31/valid0 versus the independent geometric count0; it preserves seed gradients because the source's64-center gate still disables the loss. Some jump-boundary outputs pass while a retained binary64 partial fails the declared CPU partial tolerance. These flags remain flags, even when production outputs are finite or disabled.

Predeclared policy, frozen before capture, SHA-256:
`a1a4814ec648902203e7732ae03b5ac749d2e5624b7325925645adfda9cccdd3`.

| Field | atol | rtol |
|---|---:|---:|
| Loss | 3e-6 | 1e-4 |
| Five diagnostic finals | 4e-6 | 1e-5 |
| Normal adjoints | 3e-7 | 6e-5 |
| Depth adjoints | 5e-7 | 1e-4 |
| Alpha adjoints | 1e-6 | 1e-4 |
| Binary64 partial CPU sanity | 1e-12 | 3e-6 |
| Independent detached CPU finite differences | 3e-9 | 3e-5 |

Finite checks use `abs(actual-reference) <= atol + rtol*abs(reference)`. Any actual/reference NaN or infinity is recorded and never counted as a finite pass. The first and final gradient snapshots use the same component bounds; no enlarged second-application tolerance is introduced. Actual raw words, including NaN payloads and signed zeros, remain authoritative observations.

The independent binary64 reference is geometric objective plus center scatter. Decimal50 independently validates the tiny interior zero increment and frozen-objective finite differences. The explicit FP32 diagnostic rounds every operation separately with RNE/FTZ and uses correctly rounded host operations; it does **not** emulate CUDA approximate sqrt/division or FMA. It reports both receiver order (left/right/above/below center) and center scatter order. Neither replaces actual CUDA evidence or production GPU math.

## Source anchors and authority

Pin **`02f40876803a2cfb78c9602be2dc05a4e433280f`**. `sources/inventory.json` records nine full source snapshots, SHA-256 hashes and original Git blob IDs. Every excerpt retains source path, line span, full-source hash, exact text and excerpt hash.

`normal_consistency_loss.cu` SHA-256:
`77ed2f5c5b9e456688d69848a806842cf257df5973a57e28f234eb71bcd16ee1`.

There are29 verbatim compiled excerpts and four separately retained unexecuted wrapper/count helpers. Four kernel bodies yield six symbols: weighted/unweighted stats and gradient, stats finalizer, scalar finalizer.

| Pinned anchor | Captured behavior |
|---|---|
| `normal_consistency_loss.hpp:14–29`; `normal_loss.hpp:30` | Diagnostic slots, alpha/jump/count/weight thresholds, rendered-normal norm threshold |
| `normal_consistency_loss.cu:30–74` | Effective alpha, camera rays and expected-depth gates |
| `normal_consistency_loss.cu:77–221` | Four-neighbor geometry, cross norm, detached facing sign, normal normalization and cosine |
| `normal_consistency_loss.cu:223–271` | Normal-to-depth backward and seeded depth/alpha atomic adds |
| `normal_consistency_loss.cu:275–365` | Binary64 reductions, delayed count>=64 and sumAlpha>=16 gates before Float32 storage |
| `normal_consistency_loss.cu:367–416` | Additive normal gradient and depth/alpha dispatch |
| `normal_consistency_loss.cu:546–558` | Binary64 loss reduction, Float32 sum cast and scalar multiply |
| `warp_reduce.cuh:32–39,92–115` | Verbatim warp/block sum helpers |
| `normal_consistency_loss.cu:26–28,561–565,568–631,697–727` | Original block/partial counts and weighted/unweighted host wrappers, retained but **not executed** |

The assembled CUDA source is unchanged math. Authored device glue is namespace assembly, a cached CCCL cstdint include, ABI assertions and an aggregate `make_float3` constructor for NVRTC's builtin Float3 type. Authored host control owns guarded allocation, raw upload/download, `Intrinsics` argument packing, dispatch, seeds, frozen finals and skips. No original Tensor/stream/launch-check host wrapper executes; no CPU routine computes device outputs.

Full route0 is stats → stats finalizer → gradient → scalar finalizer. There are110 such cases, two with two applications. Four route1 cases are the explicitly authored frozen contributor experiment. Five route2 cases are empty0x0/0x7, UInt8, Float16 and unsupported-layout skips. They upload/read initialized guards, canaries and seeds but launch no source kernel. They are **not CUDA-observed original-wrapper/native refusals**.

Coverage includes tiny and ordinary shapes through1056pixels, both ROI choices, alpha/depth/normal/jump boundaries, inclusive64/16 and just-below16 rounded diagnostics, center-vs-neighbor invalidity, soft/zero/negative/nonfinite/subnormal ROI, border receivers, zero/negative/nonfinite loss weights, varying intrinsics, finite overflow, exact seeds and repeated additivity. Original scheduling/rasterizer/ROI construction, incorrect-pointer/alias/stride/capacity GPU faults, native transactional refusals, grid-stride cap above262144pixels, PriorDepth/PriorMap and full training remain unexecuted.

## Admission, compiler, budgets and provenance

The unchanged reviewed admission policy `windows-ui-exact-image-v2` admitted exactly PID1272 `C:\Windows\System32\LogonUI.exe` and PID1280 `C:\Windows\System32\dwm.exe`. Raw NVIDIA CSV, query commands/status, Win32 process paths, stable creation times, active exit codes, opened-file canonical paths, file IDs/sizes and SHA-256 hashes are retained. NVIDIA, `QueryFullProcessImageNameW` and `GetFinalPathNameByHandleW` identities agreed on the exact System32 allowlist. Names alone never admit a process. This is a prelaunch identity snapshot, not continuous monitoring, signature verification or a process-memory attestation. No process was killed, restarted or altered.

The fresh preflight observed RTX2080/driver610.88, utilization0%, memory21/8192MiB. Limits stayed<=10% utilization,<=1024MiB used,>=256MiB free; all query/identity uncertainty refuses. Preflight took0.109seconds. The device phase including preflight completed in31.814181seconds. The supervisor's90second child bound plus one12second preflight and105second SSH bound preserve the117second total remote bound. Peak owned GPU payload was46932bytes, below1MiB. Context/compiler/module overhead is not counted as owned tensor payload.

The verified cached NVRTC12.8.93 and CCCL12.8.90 wheels were reused. Downloads/installations/repairs were zero. The sole remote scratch is `%TEMP%/lfs-cuda-normal-consistency-20260921T014159930094Z`; old cache, prior evidence and the separate MSVC toolchain directory were not changed. Scratch is retained without a live worker.

Actual options:

```text
--std=c++20
--gpu-architecture=sm_75
--use_fast_math
--include-path=C:\Users\VFL\AppData\Local\Temp\lfs-cuda-normal-consistency-20260921T014159930094Z\dependencies\nvidia\cuda_cccl\include
```

| Artifact | SHA-256 |
|---|---|
| Prepared request | `98fac8a9a1f3303e771ce3ab6738b3113ca28b84b2fe6dcf5258f000a9f60280` |
| Assembled source | `bef03b280ad9cb42e277c1160ef3d91fefd55233fc8c922efb180d40765cb25c` |
| Worker | `a4ab20659fe0e45095b84dcd1901efae0f67beeec7c7581b308fb06515d17f3a` |
| Exact option JSON | `3366a296c4d1e4963cfa05c4909949750eb8d32b040958013e162ab6f0bf7020` |
| PTX,139842bytes | `9b2d4e5b9f22b8962cd2f26f099fbf068642b196c01e5b14b3b82faa5e143c2f` |
| CUBIN,104936bytes | `b73573c5fb3b5ccba4af82384dcd017d65ab70e07cedc6ce6cb674164b9db24b` |
| Repeat1 canonical result | `32d863f3d4d81d11f0beff80d8643861161b914384ee0a3ba87c0d2fde916f4f` |
| Repeat2 canonical result | `67051e4c483733cab6abd5c0cac1fd008033a9ec01a115d229c21d1d65a820c9` |
| Fixture1,1478067bytes | `a9ad8da50eef6d0eeefb461e920115daf4247cf1e071f31ced8e29114a6bb669` |
| Fixture2,1478067bytes | `acdde4bd8c30b4fed3b5750370d24024c147d4a11234b9ff5ee4ea066d3fd301` |

`CAPTURE-PROVENANCE.json` records exact NVRTC/builtins/driver DLL hashes, wheel hashes, compiler version, options/log hashes, lowered symbols, PTX opcode counts, every source/excerpt identity, every immutable prepared/evidence file and compact numerical counts. Compiler warnings are unused excerpt constants; the log is retained. Raw request, inputs, outputs, device after-images and stage snapshots each have hashes.

## Files and exact integration

All paths below are relative to `/Users/ben/work/lichtfeld-normal-consistency-cuda-staging`:

| Path | Role |
|---|---|
| `cuda_normal_consistency_reference.py` | Offline preparation and consumed one-attempt capture controller |
| `normal_consistency_source.py`, `normal_consistency_common.py` | Exact extraction, byte schema and frozen policy |
| `normal_consistency_cases.py`, `normal_consistency_remote.py` | Authored inputs and bounded Driver API control |
| `normal_consistency_cpu.py`, `normal_consistency_audit.py` | Independent CPU models, raw-difference audit and serialization |
| `windows_ui_admission.py` | Byte-identical copy of the reviewed revised admission policy |
| `mac_normal_consistency_cuda_fixture.hpp` | Bounded C++ raw-word loader, no embedded fabricated results |
| `test_cuda_normal_consistency_fixture.py` | Source/reference/admission/parser and actual-evidence tests |
| `test_normal_consistency_capture_observations.py` | Actual word/order-set preservation, both actual binary loaders and old-delivery integrity |
| `normal_consistency_report.py`, `CAPTURE-PROVENANCE.json` | Deterministic offline inventory and observations |
| `prepared/20260921T014135871838Z/` | Immutable request, code/source/scaffold/policy snapshots and manifest |
| `evidence/20260921T014159930094Z/` | Actual raw responses/runs, both fixtures, PTX/CUBIN, all differences, binding and22-file attempt manifest |
| `sources/`, `reviewed/`, `validation/` | Pinned Git snapshots, reviewed scaffold/parent CPU evidence and isolated CPU-only logs/parser executables |
| `HANDOFF.json`, `DELIVERY-SHA256SUMS` | Machine-readable handoff and complete delivery hashes |

Parent can include `mac_normal_consistency_cuda_fixture.hpp` and the evidence directory's `capture_binding.hpp` in its own comparison target. **No production build/shader entries are needed for this oracle.** The generic loader is C++20 standard-library only. Copy headers/binaries to parent-owned locations if desired and call the explicit path overload:

```cpp
#include "capture_binding.hpp"
#include <bit>
auto first = mac_normal_consistency_cuda_fixture::load_captured();
auto relocated_first = mac_normal_consistency_cuda_fixture::load(path1, 17612836410702631837ull);
auto second = mac_normal_consistency_cuda_fixture::load(path2, 6568609268283255781ull);
float actual_depth14 = std::bit_cast<float>(first[0].grad_depth_bits[14]);
```

The binding embeds the absolute staging path for fixture1. FNV is required corruption detection, not cryptographic provenance; verify fixture SHA-256 offline. Retain and compare both repeats. Neither fixture should be silently replaced by the other.

Binary magic `LFNCON01`, little-endian uint32 case count; each case has a byte-length UTF-8 name,20 uint32 metadata fields and17 word-count-prefixed uint32 arrays. Bounds:32MiB file,1–256 cases,128byte name,4096pixels,16384words/vector. Exact `Case` fields:

```text
name: std::string
height width weighted fx_bits fy_bits cx_bits cy_bits weight_bits
dtype route applications frozen_from_index isolate_center groups
kernel_executed wrapper_skip stats_authority finals_authority
gradient_authority loss_authority

normal_bits depth_bits alpha_bits roi_bits
seed_normal_bits seed_depth_bits seed_alpha_bits
stats_partial_words finals_bits loss_partial_words
first_grad_normal_bits first_grad_depth_bits first_grad_alpha_bits
grad_normal_bits grad_depth_bits grad_alpha_bits loss_bits
```

Metadata are uint32; arrays are `std::vector<std::uint32_t>`. Normal arrays are3N CHW, other image/adjoint arrays N, finals6, scalar1, partials6G withG=ceil(N/256). Float arrays preserve raw Float32 words. Partials are binary64 low/high uint32 pairs; combine then `std::bit_cast<double>`. No half arithmetic is executed. The sixth final slot is untouched alignment canary; compare only the first five to native diagnostics. Gradient buffers begin with the provided seeds and accumulate, never reset. `applications=2` represents two full original four-pass sequences on the same buffers, with first/final snapshots and final overwritten scalar.

Route0 reproduces the full source launch sequence under authored host control. Route1 is an isolated contributor experiment using frozen CUDA finals; a full public native evaluation would refit statistics and is not equivalent. Route2 is an authored metadata skip. `dtype`0Float32/1UInt8/2Float16 does not claim unsupported dtypes executed. Authority0 means initialization/unexecuted,1 actual kernel; `finals_authority=2` means an exact actual same-repeat baseline copy. `frozen_from_index` and `isolate_center` identify that experiment. Do not convert skip canaries or frozen experiments into full native/CUDA parity claims.

For route0 parent integration, upload raw CHW accumulated normals, accumulated camera-Z and alpha, optional raw Float32 ROI, and **all three exact seed arrays**. Supply already scaled intrinsics and weight; do not normalize/transpose/decode the inputs or replace accumulated depth with expected depth. Call the existing native `normal_consistency::Foundation::evaluate` once or twice as `applications` requests, preserving outputs between applications, then compare all three adjoints, scalar and five diagnostics against each repeat. Record native refusals/unchanged outputs separately for diagnostic scalar/overflow cases; source raw kernels may accept inputs that the bounded native API refuses. CPU predictions do not establish native refusal behavior.

## Offline validation and consumed command

Before capture,11 preparation tests passed; five actual-evidence tests were explicitly skipped. A CPU sweep evaluated all110 full-route cases with binary64 and both FP32 models without reference exceptions. One initial offline test exposed a reporting-order bug (center-scatter term lists accompanying a gather result); its failed log remains. The term-list order was corrected **before request preparation**, without arithmetic/tolerance/kernel changes, and the suite passed.

After capture,16 main tests and five post-capture tests pass. Checks include exact extraction/pin, fixed admission, cached worker isolation, independent frozen objective finite differences,64/16 boundaries, invalid neighbors/ROI, seeds, both actual binary fixtures through the bounded C++ loader, every raw hash/guard/padding snapshot, regenerated model/difference reports, released child status and previous SSI delivery immutability. CPU loader compilation uses Clang `-std=c++20 -Wall -Wextra -Werror`; no CUDA/Vulkan initialization or shared build occurs. Synthetic parser corruption inputs are labelled **not CUDA** and are stored apart from actual evidence.

```sh
cd /Users/ben/work/lichtfeld-normal-consistency-cuda-staging
NORMAL_CONSISTENCY_CUDA_CAPTURE="$PWD/evidence/20260921T014159930094Z" \
  python3 -B -m unittest -v test_cuda_normal_consistency_fixture test_normal_consistency_capture_observations
shasum -a 256 -c DELIVERY-SHA256SUMS
```

This exact remote command is **already consumed**, shown for provenance only. Its exclusive journal prevents reuse; no new attempt is authorized:

```sh
python3 -B /Users/ben/work/lichtfeld-normal-consistency-cuda-staging/cuda_normal_consistency_reference.py capture \
  --prepared /Users/ben/work/lichtfeld-normal-consistency-cuda-staging/prepared/20260921T014135871838Z \
  --request-sha256 98fac8a9a1f3303e771ce3ab6738b3113ca28b84b2fe6dcf5258f000a9f60280 \
  --gpu-slot-authorized
```

The delivery establishes real source behavior, bounded reference fixtures and a concrete cancellation/atomic distinction. Exact native raw-word comparison, per-instruction attribution and any production change remain parent-owned follow-up work; this evidence does not make the current failing native criterion pass.
