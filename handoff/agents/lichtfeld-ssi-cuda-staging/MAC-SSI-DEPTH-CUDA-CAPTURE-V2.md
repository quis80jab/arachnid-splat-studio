# Actual SSI CUDA capture: reviewed UI admission revision

The single newly authorized attempt **completed actual CUDA execution** on scanstation2's RTX2080 using cached NVRTC12.8.93. The two designed workloads are bit-identical: **128 cases each, 123 kernel-executed cases, 730 launches per repeat**. This is reference evidence for parent comparison; **Apple/CUDA SSI parity and full trainer parity remain unqualified**.

**GPU slot released at 2026-09-21T01:03:18.242340Z. No live capture child remains.** The isolated supervisor returned after waiting for its child; it did not time out or kill it. No additional preflight or remote action is scheduled. The preflight's existing UI PIDs1272/1280 were only queried, never altered. They are not oracle children; their post-capture liveness was not queried.

All local additions remain under `/Users/ben/work/lichtfeld-ssi-cuda-staging`. No fork, CMake, Studio, native shader/module, prior SSI candidate or old oracle file was edited. The 57-artifact previous delivery and its original prepared attempt, journal and evidence remain hash-identical. `MAC-SSI-DEPTH-CUDA-ORACLE.md` is intentionally retained as the historical blocked-attempt report; this new document supplies the new outcome.

## Paths for review and integration

Paths below are relative to `/Users/ben/work/lichtfeld-ssi-cuda-staging`:

| Path | Role |
|---|---|
| `ssi_cuda_admission_v2.py` | Exact executable-identity admission revision; read-only queries |
| `cuda_ssi_depth_capture_v2.py` | Fresh request/controller; consumes a unique one-attempt journal |
| `prepared/20260921T010248872588Z/` | Immutable request, source, worker, policy and controller snapshots |
| `evidence/20260921T010304005880Z/` | Actual two-repeat evidence, hashes, artifacts and raw observations |
| `evidence/20260921T010304005880Z/fixtures-run-1.bin` | Actual compact fixture, 300438bytes; run2 is identical and retained |
| `evidence/20260921T010304005880Z/capture_binding.hpp` | Exact path/checksum binding to that fixture |
| `mac_ssi_depth_cuda_fixture.hpp` | Existing unchanged bounded C++ loader and `Case` schema |
| `CAPTURE-V2-PROVENANCE.json` | Compact source/compiler/library/file inventory and every case's observation counts |
| `ssi_cuda_capture_v2_report.py` | Deterministic offline inventory generator; exclusive output creation |
| `test_cuda_ssi_depth_capture_v2.py` | Actual-evidence, CPU-reference and C++ loader checks; no network/GPU |
| `test_ssi_cuda_admission_v2.py` | Admission positives and refusals, using explicitly synthetic identity records |
| `validation-v2/` | Offline logs and CPU-only loader artifacts; altered parser inputs are not CUDA evidence |
| `HANDOFF-V2.json`, `DELIVERY-V2-SHA256SUMS` | Machine-readable handoff and exact local delivery hashes |

The immutable evidence includes `request.json`, `preflight.json`, raw preflight/worker responses, `raw-remote-result.json`, annotated result, `run-1.json`, `run-2.json`, `compiled.ptx`, `compiled.cubin`, compiler log, both binary fixtures, `numeric-observations.json`, `detachment-observations.json`, `summary.json`, `gpu-slot-release.json` and a manifest. Numeric observations preserve every differing rounded float/double value and every outside-policy entry, including nonfinite values and signed zeros. The raw JSON additionally preserves launch records, input/after-image hashes, every allocation's guards and workspace padding; the compact binary intentionally omits those audit-only records.

## Admission revision and actual preflight

Policy `windows-ui-exact-image-v2` supersedes only the original zero-compute-row admission rule. The coordinator explicitly authorized this adjustment after separate identification evidence found Windows UI contexts. Numerical policy, CUDA source, inputs, host dispatch, caches, budgets and timeouts are unchanged. The original blocked attempt is not relabeled successful.

This attempt made one fresh query at `2026-09-21T01:03:04.286966Z`. NVIDIA reported RTX2080, driver610.88, utilization0%, used21MiB, total8192MiB. Limits remain utilization<=10%, used<=1024MiB and free>=256MiB. The only process rows were:

| PID | NVIDIA-reported / queried process image | Resolved opened-file path | On-disk SHA-256 |
|---|---|---|---|
| 1272 | `C:\Windows\System32\LogonUI.exe` | `\\?\C:\Windows\System32\LogonUI.exe` | `cf01e46c146699f6c0e3dd447043f59bc9438dbbcb9563af6c60ebc6d82727f2` |
| 1280 | `C:\Windows\System32\dwm.exe` | `\\?\C:\Windows\System32\dwm.exe` | `de3d734f5cc52c9b58fedf1591c7f9ac28899e96d6834f73eccef9a156838756` |

Both raw memory fields were `[N/A]`, retained verbatim. Identity uses `OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)`, `QueryFullProcessImageNameW`, unchanged creation times, active exit status259, and `GetFinalPathNameByHandleW` on the opened executable file. NVIDIA, live process and resolved file paths must all match the exact case-insensitive allowlist. The file size/identity/hash is recorded and checked stable during its read. Names alone do not admit a process. Query failures, unknown/malformed/duplicate rows, inaccessible or mismatching identities, exited processes and capacity/time uncertainty refuse without retry. The file hash is an on-disk observation, not signature verification or an attestation of loaded process memory. This is a prelaunch snapshot, not continuous process monitoring.

Admission-policy SHA-256: `20f80641771df261fb50466f461cc0b86da20b3c47cce69975c885c9a0910cd0`.
Admission-code SHA-256: `e0e5346eb032e8642c016f894127ec2d10472cc5fb9ed64b33435334820dd9d7`.

## Pin, source and execution authority

Pin **`02f40876803a2cfb78c9602be2dc05a4e433280f`**. Eight complete Git source snapshots, original blob IDs, SHA-256 values, and excerpt line/hash records remain in `sources/inventory.json` and the prepared `source-provenance.json`.

There are **29 verbatim compiled excerpts**, including six kernel bodies and their pixel/weight/robust/reduction helpers, instantiated as nine NVRTC symbols. Relevant pinned anchors:

- `depth_loss.cu:112–143` primary statistics; `145–167` primary finalizer; `169–207` inverse statistics; `209–249` alignment finalizer.
- `depth_loss.cu:251–306` sample/target/deadband construction; `308–433` robust point/neighbor loss and detached depth/alpha adjoints; `631–648` final scalar reduction.
- `depth_loss.hpp:19–39` diagnostic slots and constants; `warp_reduce.cuh:32–39,92–115` warp/block sums, actually instantiated with binary64 accumulation.
- `depth_loss.cu:847–928,931–983` original host dispatch and nullable-anchor/qstep handling; `515–629,744–824` fitting. These and block/partial-count helpers are six separately retained **unexecuted** excerpts.

Authored device glue is only namespace assembly, cached CCCL cstdint inclusion and size/alignment assertions. Authored host control allocates and initializes guarded buffers, supplies an already-resolved anchor, applies the source wrapper's qstep clamp, chooses weighted/unweighted instantiations, and dispatches/synchronizes kernels through the Driver API. It does not calculate tensor losses/statistics on the CPU. Original host/Tensor/stream/check wrappers, startup fitting/RANSAC, dataset sign/mode resolution and anchor cache were not executed. Both depth/disparity anchors were supplied explicitly. SSI/forced-mode tags are comparison metadata; dataset-level mode resolution is outside this capture.

Full route0 executes primary → primary finalizer → inverse → alignment → gradient → loss finalizer. There are121 such cases per repeat. Two route1 cases re-upload their same-repeat actual CUDA baseline finals and execute only gradient/loss kernels to test detachment. Five metadata cases allocate/read initialized device canaries but execute no source kernels: empty0x0/0x7, UInt8, Float16 and unsupported layout. Their skip is authored control, **not an observed original-wrapper or native refusal**.

Shapes cover N0/1/31/32/33/255/256/257 plus3/15/21/323/1056. Kernel cases use Float32 contiguous HW, both resolved anchors, weighted/unweighted, soft/ROI-like/sparse/zero/negative/nonfinite weights, alpha threshold neighbors, absent/invalid anchors, positive/negative/degenerate/nonfinite fit data, robust/deadband boundaries, neighbor derivatives, lambda0/.2/1, zeros/equality/subnormal/overflow inputs and detached finite differences. These are bounded numerical workloads, not a real dataset/trainer run.

## Compiler and content identities

| Identity | SHA-256 |
|---|---|
| New request | `3018eeb2f3aeb723d6d640c67b22f380c7dc88226fa5caa1f9a410f3771d6bfe` |
| Prior request, unchanged | `271605e669708c01f18bc68d81d043f5e0b5c85aa88195278067f7b00082e5b0` |
| Assembled CUDA source, unchanged | `6bac756fdd297095b9f187425afc2f88695918e8b3762de3bcd59dd71624fbe4` |
| Worker, unchanged | `e5ff15b5453b3c63ee99c00e86d77db926823feae4fe53ac21e49fab73bf7c8b` |
| Exact compiler-option JSON | `eaa7ee4b6cc4a4a5e6e15cbd76ff099fa9078a52ef21ea551785679bfbbe74e3` |
| PTX, 161749bytes | `54ea880bc657f766cd909b7cf26b5c82a0dc180af17ff12dfa0d6be22a47e375` |
| CUBIN, 132792bytes | `2e6e445a490d314478bc3f1a32cfdeb7a6526de80f71b617011573ab0a032a9c` |
| Each canonical result workload | `4a7d03c7320570229648ab59227f9799c9bf1e1f34b12a8cbd67b03e3d89f28a` |
| Each binary fixture | `deb9c8532af9714d10805ca307194789fae3a5d70dfd739c03330667f3257bd8` |

Actual compiler options, in order:

```text
--std=c++20
--gpu-architecture=sm_75
--use_fast_math
--include-path=C:\Users\VFL\AppData\Local\Temp\lfs-cuda-ssi-depth-20260921T010304005880Z\dependencies\nvidia\cuda_cccl\include
```

NVRTC reports12.8; cached wheel is12.8.93 and CCCL12.8.90. Both pre-reviewed archive hashes were reverified. `CAPTURE-V2-PROVENANCE.json` records their hashes, the actual NVRTC/builtins/driver library hashes, exact options/log hashes, all lowered names and byte-for-byte PTX/CUBIN identities. Compiler warnings are only unused excerpt constants and are retained. Observed PTX contains binary64 adds/FMA, Float32 FMA with FTZ, approximate FTZ division, and FTZ comparisons. They support investigating subnormal/rounding observations; they do not establish exact instruction-level causality for every difference.

No downloads or installations occurred. Reviewed archives totaling76525781bytes were copied from the existing isolated cache. Owned live device payload peaked at25796bytes against160000byte cap. Each case is bounded by4096pixels; actual max1056. The preflight took0.11seconds. Preflight-to-slot-release elapsed13.955374seconds; summed synchronized per-case host time was0.7174438999936683seconds across both workloads. These include transfers/control and are not a GPU performance benchmark. Limits stayed preflight12seconds, worker90seconds, capture SSH105seconds. The isolated TEMP scratch remains retained, with no background task installed.

## Numerical policy and preserved observations

The policy was declared before the original blocked attempt and is **unchanged**:
SHA-256 `2bdc804901f735b23d3f8174acd9ebb8d0adcb99ec90103ef0775bf888eb8af8`.

| CPU sanity observation | atol | rtol |
|---|---:|---:|
| Loss | 3e-6 | 8e-5 |
| Depth and alpha adjoints | 5e-6 | 2e-4 |
| Diagnostic finals | 2e-6 | 8e-5 |
| Binary64 partials | 1e-12 | 3e-6 |
| Frozen finite differences | 2e-4 | 2e-2 |

The independent CPU reference uses binary64 math and explicit Float32 stores. It is not an emulator for CUDA fast math/FMA/FTZ. Finite comparisons use `abs(actual-reference) <= atol + rtol*abs(reference)`; nonfinite comparisons never count as finite passes, even when bits agree. There are **112 finite-policy pass cases and11 flagged kernel cases per repeat**, with no reference exceptions. The other five are unexecuted host skips. All128 structural audits passed.

There are14981 differing rounded-value entries and135 outside-policy entries per repeat, counting intermediate snapshots as separate observations; a binary64 value is one entry with two words. These counts are not counts of unique pixels. Most bit differences remain within the predeclared finite policy. Among the112 passing cases, maximum absolute differences were2.9802322387695312e-8 for loss,5.960464477539063e-8 for each adjoint and4.76837158203125e-7 for final diagnostics. Those subset maxima do not waive the other11 cases:

| Cases | Actual observation and unresolved CPU difference |
|---|---|
| `m0_scale_nan`, `m1_scale_nan` | Final scale slot preserves NaN `0x7fc12345`; loss/adjoints zero. CPU NaN bits agree, but nonfinite policy correctly does not pass. |
| `m0_shift_inf`, `m1_shift_inf` | Final shift preserves +Inf; loss/adjoints zero. Matching Inf remains outside finite policy. |
| `subnormal_prior` | Active count16 versus CPU18. Loss0.1788754016160965 versus0.18474802374839783; absolute difference0.005872622132301331. Maximum depth/alpha differences0.04759786278009415/0.03522241860628128. FTZ is a plausible source of different gates, not a waived result. |
| `subnormal_weight` | Active count6 versus CPU15 in primary/inverse/final diagnostic count retention. Loss/adjoints remain within policy. |
| `sum_alpha_overflow` | Sum-alpha final is +Inf; loss and all21 values of both adjoints are NaN. CUDA loss bits `0x7fffffff`. Primary weighted-depth sum0 versus CPU27.158000280976182 is also retained. |
| `expected_depth_overflow` | Final expected-depth mean +Inf, alpha adjoint index0 NaN; finite loss0.18861663341522217 does not hide invalid diagnostics/adjoint. |
| `huge_residual` | Actual loss and loss partials are NaN; adjoints finite. CUDA loss bits `0x7fffffff`; CPU NaN payload differs. |
| `tiny_floor` | CUDA final valid0, loss/adjoints zero; CPU valid1 with nonfinite intermediate/output observations. No diagnostic waiver. |
| `floor_inf` | Final floor +Inf; loss/adjoints zero. Nonfinite diagnostics still fail the finite policy. |

Two actual CUDA frozen-final loss evaluations yield depth FD `-0.01405113839551794` versus actual adjoint `-0.014048147015273571`. The independent **CPU** frozen-alpha objective yields FD `0.022336551191992626` versus actual CUDA alpha adjoint `0.022336551919579506`. Both satisfy the predeclared FD policy. Only the depth difference used two actual CUDA loss evaluations. Anchor, floor, sigma, normalizer, alpha/ROI and minimum-edge weights, gates and corridor are detached. Neither experiment is a complete source host-wrapper finite difference.

## Exact fixture API and parent integration

Use the unchanged header with the new binding:

```cpp
#include "capture_binding.hpp"
#include <bit>
auto cases = mac_ssi_depth_cuda_fixture::load_captured();
// Or relocate the binary and call the generic loader explicitly:
auto relocated = mac_ssi_depth_cuda_fixture::load(path, 16885891445396154685ull);
float loss = std::bit_cast<float>(cases[0].loss_bits[0]);
```

Only C++20 standard-library code is needed for loading. Add include directories for the staging root and actual evidence directory to the parent's comparison target, or copy the two headers and binary into parent-owned fixture locations and use `load(path, expected_fnv64)`. No production CMake/source/shader entry is introduced by this oracle delivery. The generated binding contains the absolute staging binary path; use explicit loading when relocating. FNV is corruption detection; verify SHA-256 with offline provenance before trusting fixture content.

Binary magic `LFSSSI01`, little-endian uint32 count; per case a length-prefixed UTF-8 name,25 uint32 metadata fields, then12 length-prefixed uint32 vectors. Limits:32MiB file,1–256 cases,128byte name,4096pixels,8192words/vector. Exact `Case` field order:

```text
name: std::string
height width weighted anchor_present anchor_valid model mode
scale_bits shift_bits floor_bits weight_bits lambda_bits qstep_bits
dtype route native_expectation frozen_from_index groups
kernel_executed wrapper_refusal stats_authority finals_authority
gradient_authority loss_authority clamped_qstep_bits

depth_bits alpha_bits target_bits pixel_weight_bits
primary_partial_words primary_finals_bits inverse_partial_words
aligned_finals_bits loss_partial_words grad_depth_bits grad_alpha_bits loss_bits
```

Metadata are `std::uint32_t`; vector fields are `std::vector<std::uint32_t>`. Inputs/adjoints haveN words, finals10, loss1, each partial vector6G whereG=ceil(N/256) for these bounded fixtures. Float arrays are raw IEEE Float32 words. Double partials use low/high uint32 pairs: combine as `uint64_t(low) | (uint64_t(high)<<32)` then `std::bit_cast<double>`. There are no half partials in this SSI capture. CUDA final slots are `Valid, AnchorModel, Scale, Shift, Floor, InvNorm, SumAlpha, Count, MeanExpectedDepth, SigmaP`.

Authority0 means initialization/unexecuted,1 actual source kernel; `finals_authority=2` is exact same-repeat baseline CUDA finals re-uploaded by host control. Primary diagnostics only write slots0/4/6/7/8; other slots remain initialized canaries. Inverse/loss overwrite two binary64 partial planes and retain the third count plane. Prefix/suffix guards, eight tail words, read-only inputs and these retained planes all passed unchanged checks.

For native comparisons, parent should:

1. Load and verify the actual fixture, retain raw uint32 arrays, and separate `kernel_executed==0` from device-authoritative cases.
2. For route0, upload the raw Float32 HW inputs. `depth_bits` is accumulated raster depth and `alpha_bits` accumulated alpha, not expected-camera-z depth. Supply pixel weights only when `weighted!=0`.
3. Call existing `ssi_depth::Foundation::evaluate(Plane depth_accum, Plane alpha_accum, Plane target, const Plane* pixel_weight, const ResolvedAnchor* anchor, Parameters parameters, Buffer<float>& grad_depth, Buffer<float>& grad_alpha, Buffer<float>& loss, Buffer<float>* diagnostics)`. `anchor_present==0` selects a null pointer; otherwise preserve `anchor_valid`, `Model`0Disparity/1Depth and exact scale/shift/floor bits. `Mode`0SSI/1SSIDisparity/2SSIDepth, loss weight, gradient-term lambda and **original** qstep map directly. `clamped_qstep_bits` records authored CUDA host handling, not replacement input.
4. Compare loss, both adjoints and optional ten-slot diagnostics. Record native refusals/output preservation separately, especially nonfinite/overflow inputs. `native_expectation` is only pre-capture intent metadata (0ordinary/1metadata-refusal/2numerical-refusal/3diagnostic), not observed native evidence or permission to suppress a mismatch.
5. Keep route1 as a frozen-state experiment. A fresh full native `evaluate` recomputes statistics and cannot honestly be compared to it as equivalent. Parent can compare equivalent frozen-state primitives if available. Do not promote the five initialized skip fixtures into CUDA refusal authority.

Aliasing, invalid strides/capacities/indexes, allocation exhaustion, startup fit/RANSAC, native transactional refusal and block-cap grid-stride behavior above262144pixels are not GPU-tested here. Dataset-level SSI mode/anchor resolution and full trainer lifecycle remain outside this bounded oracle. No source numeric tolerance should be changed on the basis of these measurements alone.

## Offline validation and consumed execution command

23 offline tests pass, including admission uncertainty refusals, original57-artifact preservation, source pin/excerpts, unchanged numerical policy, actual compiler/libraries/PTX/CUBIN provenance, every raw input/output/payload hash, exact repeats, buffer mutation/padding checks, regenerated observations, detachment checks, and C++ loader/schema/checksum/corruption handling. CPU-only loader compilation uses Clang with `-std=c++20 -Wall -Wextra -Werror`. It does not link or initialize Vulkan/CUDA. Every re-run writes parser artifacts only to a fresh `validation-v2/loader-*` directory.

```sh
cd /Users/ben/work/lichtfeld-ssi-cuda-staging
python3 -B -m unittest -v test_ssi_cuda_admission_v2 test_cuda_ssi_depth_capture_v2
shasum -a 256 -c DELIVERY-V2-SHA256SUMS
```

The following is the exact **already consumed** capture command. Do not run it again; its exclusive request journal refuses reuse:

```sh
python3 -B /Users/ben/work/lichtfeld-ssi-cuda-staging/cuda_ssi_depth_capture_v2.py capture \
  --prepared /Users/ben/work/lichtfeld-ssi-cuda-staging/prepared/20260921T010248872588Z \
  --request-sha256 3018eeb2f3aeb723d6d640c67b22f380c7dc88226fa5caa1f9a410f3771d6bfe \
  --gpu-slot-authorized
```

No further remote workload is authorized or needed for this delivery. The next numerical qualification belongs to the parent's actual Apple/CUDA comparison using these raw results and separately declared native gates.
