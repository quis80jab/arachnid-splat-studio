# Pinned SSI CUDA oracle — prepared, capture blocked before execution

**GPU slot released. No live remote child or workload was started by this task.** The single authorized attempt completed its idle/capacity preflight at `2026-09-21T00:47:42.528873Z` and stopped. It did not start the NVRTC worker, create a remote capture scratch directory, compile CUDA, launch kernels, or produce actual CUDA fixtures. No capture retry was made. A later, separately authorized read-only identification query is recorded below.

The preflight observed **NVIDIA GeForce RTX2080**, driver610.88, utilization0%, memory21/8192MiB, and **two compute-process entries**. The predeclared policy requires RTX2080, utilization<=10%, used<=1024MiB, free>=256MiB and zero compute-app rows. The process-count gate was the only failing condition. The original probe retained the count only. At `2026-09-21T00:52:19.860182Z`, the coordinator authorized one separate read-only query of PID/process-name/used-memory. It returned:

| PID | Raw process name | Used memory |
|---|---|---|
| 1272 | `C:\Windows\System32\LogonUI.exe` | `[N/A]` |
| 1280 | `C:\Windows\System32\dwm.exe` | `[N/A]` |

These are Windows UI process entries, explaining why a zero-row policy can refuse an otherwise lightly loaded Windows GPU. This later observation does not reconstruct the original process identities, establish a running trainer, or authorize relaxing the prepared policy. The exact raw CSV and command are preserved in `diagnostics/20260921T005219652363Z/process-identification.json`. The identification SSH/Python command exited; no process was interrupted or altered. No new CUDA attempt is authorized until another coordinator grant.

All authored material is under `/Users/ben/work/lichtfeld-ssi-cuda-staging`. The previous five SSI candidates and all33 validation artifacts were read/hash-verified only. No fork/CMake/Studio/native files, source freezes, prior oracle evidence, installers or Windows setup directories were changed. The coordinator-reported Apple CPU102681 / CPU+M1Pro163780 checks are independent CPU sanity, **not** CUDA parity; this task did not rerun them.

## Delivered files and authority

| Path under staging | Purpose |
|---|---|
| `cuda_ssi_depth_reference.py` | Offline source extraction/preparation, guarded one-attempt controller, source-based CPU audit and binary serializer |
| `remote_workload.py` | Authored CUDA Driver allocation, argument packing, six-pass dispatch, raw snapshots and deterministic repeats; no CPU tensor arithmetic |
| `mac_ssi_depth_cuda_fixture.hpp` | Bounded generic C++ raw-word loader; **contains no captured result data** |
| `test_cuda_ssi_depth_fixture.py` | Offline source/provenance, source objective/gradient, loader and blocked-attempt tests; actual-capture tests remain skipped |
| `sources/inventory.json` / `sources/src/...` | Eight complete exact Git-pin source snapshots, SHA-256 and Git blob IDs |
| `reviewed/inventory.json` / `reviewed/*.py` | Read-only snapshots of reviewed NVRTC/SSH machinery; not imported/executed as scripts |
| `reviewed/cached-packages.json` | Historical reviewed package identities/hashes; cache availability was **not** rechecked after idle refusal |
| `prepared/20260921T004708793118Z/` | Immutable source, worker, request, policy, controller snapshot and manifest, prepared before preflight |
| `evidence/20260921T004741577549Z/` | Immutable blocked-attempt request, preflight, controller/transport, raw result, annotated result, summary and hash manifest |
| `diagnostics/20260921T005219652363Z/` | Separate authorized read-only process identification, raw rows and manifest; original attempt unchanged |
| `validation/` | Local test logs and parser-only artifacts clearly labeled **not CUDA** |
| `HANDOFF.json` / `DELIVERY-SHA256SUMS` | Final status, inventory and staging hashes |

The generic loader and planned request are useful for future capture; they are not reference fixtures. `validation/parser-only-not-cuda.bin` contains only a synthetic empty metadata/canary parser input. It must never be used for numerical or GPU comparison. **No `fixtures-run-*.bin`, `capture_binding.hpp`, PTX, CUBIN or actual output arrays exist in the blocked evidence directory.**

## Exact source extraction

Pin: `02f40876803a2cfb78c9602be2dc05a4e433280f`.

The assembled source contains **29 verbatim compiled excerpts**: six kernel bodies, constants, pixel/weight/robust helpers, PixelSample, namespace slots and CUDA warp/block reduction helpers. Nine NVRTC symbols represent weighted/unweighted primary statistics, inverse statistics and gradient kernels plus the three finalizers. Only namespace assembly, a cached CCCL cstdint include and type-size static assertions are authored device glue. No rewritten CUDA math or native/CPU implementation substitutes appear in the compiled source.

Six additional **unexecuted** excerpts retain the pinned block-count/partial-count helpers, `launch_depth_loss_impl`, `launch_depth_loss`, robust startup fitter and `fit_depth_anchor_from_samples`. The original host launch/Tensor/stream/check macros are not executable under this isolated NVRTC route and are never claimed as executed. Their argument order and branches guide the authored Driver API controller.

Relevant exact anchors in `prepared/.../source-provenance.json`:

- `depth_loss.cu:112–143` primary, `145–167` primary finalizer, `169–207` inverse statistics, `209–249` alignment.
- `depth_loss.cu:251–306` sample/target/corridor; `308–433` robust point/neighbor loss and detached depth/alpha adjoints; `631–648` scalar reduction.
- `depth_loss.cu:847–928,931–983` original host wrapper sequencing, nullable anchor, weight template selection and `fmaxf(qstep,0)`.
- `depth_loss.hpp:19–45` diagnostics/constants; full header snapshot also retains original anchor schema and API.
- `warp_reduce.cuh:32–39,92–115` binary64 xor warp and block sums.
- Full pinned trainer, anchor cache and CMake snapshots retain dataset mode/sign resolution, source inventory dependencies and CUDA release `-use_fast_math` authority. Startup fitting is retained for provenance only, not captured by this workload.

Assembled-source SHA-256:
`6bac756fdd297095b9f187425afc2f88695918e8b3762de3bcd59dd71624fbe4`.

## Planned capture and budget — not executed

128 cases; 121 full six-pass cases, two frozen-finals two-pass cases, five metadata-only skips. Thus **730 launches per repeat**, two designed repeats, 1460 total launches. Maximum case1056pixels; cumulative10740pixels across all cases. Live device payload hard bound160000bytes. Per-allocation reviewed bound1,000,000bytes also remains enforced.

Coverage includes both resolved anchor models, resolved SSI metadata and forced modes, Float32 inputs, unweighted and positive/soft/ROI-like/sparse/zero/negative/nonfinite weights, alpha threshold neighbors, positive/zero/negative/nonfinite prior/rendered pixels, absent/invalid anchors, scale sign, nonpositive affine fit with retained statistical denominator, floor/variance degeneracy, raw-depth clamp adjoint, quantization0/negative/1/255/1/65535/large, exact dyadic deadband edges, tiny axes, 1/31/32/33/255/256/257 and normal image shapes, lambda0/.2/1, zero and negative loss/edge scales, float subnormals, overflow and nonfinite scalar boundaries.

Original empty/malformed wrapper calls and unsafe alias/OOB pointers are not executed. Empty/unsupported dtype/layout inputs have authored host skips and untouched canaries, distinctly marked authority0. Native shape/stride/capacity/alias/budget rejection and preservation remain **unexecuted contract notes**, not fabricated CUDA failures. Negative/nonfinite scalar cases that raw CUDA can accept are allowed to reach real kernels in the future workload, even where the staged native module would refuse; that native expectation field is only a prediction.

The single future worker would use the existing verified cached wheels:

- NVRTC12.8.93: `7a4b6b2904850fe78e0bd179c4b655c404d4bb799ef03ddc60804247099ae909`.
- CCCL12.8.90: `33c87915430299b024f5c1426e757dd24ba497094caae7a6c3398b81d921e3ec`.

Historical cache root: `%TEMP%/lfs-cuda-runtime-oracle-12.8.93-02f40876803a`. The bootstrap would copy verified archives into a new `%TEMP%/lfs-cuda-ssi-depth-<timestamp>` and extract them there. Cache miss/hash drift refuses; downloads are removed from the derived worker. No `work/lichtfeld-parity-toolchain` or installer path is used.

Compiler flags are fixed before capture: `--std=c++20 --gpu-architecture=sm_75 --use_fast_math --include-path=<isolated verified CCCL include>`. The future result records NVRTC version, compiler/builtins/driver library hashes, exact options and options SHA-256, lowered names, compiler log, PTX/CUBIN bytes and hashes, device identity, request/controller/transport/input/output hashes. None of these **current compiler or machine-code observations** was collected in this blocked attempt.

Projected slot120seconds: preflight<=12seconds, worker<=90seconds, SSH attempt<=105seconds. Cached archive copies76,525,781bytes, downloads0; conservative remote scratch bound600MB and returned JSON32MB. The worker only frees its own allocations/context. A supervisor waits for its child; timeout kills only that isolated child and retains partial evidence. No recurring/background remote process is installed.

## Raw fixture schema

Binary magic `LFSSSI01`, little-endian uint32 case count, then each UTF-8 name (length<=128), fixed uint32 metadata, and each named uint32 vector prefixed by its word count. Bounds: file<=32MiB, cases1–256, pixels<=4096, individual vector<=8192words. C++ `load(path, expected_fnv64)` requires a full-file corruption checksum; SHA-256 provenance is verified by offline tests. A future successful capture additionally emits `capture_binding.hpp` with exact binary path, SHA-256 and FNV. Both repeats are retained even on discrepancies.

Metadata order:

```
height width weighted anchor_present anchor_valid model mode
scale_bits shift_bits floor_bits weight_bits lambda_bits qstep_bits
dtype route native_expectation frozen_from_index groups
kernel_executed wrapper_refusal stats_authority finals_authority
gradient_authority loss_authority clamped_qstep_bits
```

Vector order:

```
depth_bits alpha_bits target_bits pixel_weight_bits
primary_partial_words primary_finals_bits inverse_partial_words
aligned_finals_bits loss_partial_words grad_depth_bits grad_alpha_bits loss_bits
```

Float values remain raw uint32 bits. Each double partial is **two little-endian uint32 words**, low then high. No decimal double conversion replaces raw evidence. N-word input/adjoint arrays, ten-slot diagnostics, one-word scalar and6G-word partial arrays are exact-sized. `G=min(ceil(N/256),1024)`; cap/grid-stride behavior above262144pixels is source-audited only, not covered by bounded workloads.

Authority values:0 initialized/unexecuted,1 actual kernel; `finals_authority=2` means exact actual CUDA baseline finals were re-uploaded for the frozen-state experiment. Route0 is an authored reproduction of the pinned six-launch host sequence; route1 is a deliberately different frozen-finals experiment; route2 unsupported metadata. Original host wrapper execution is never claimed. `native_expectation`0 ordinary,1 metadata refusal,2 numerical/config refusal,3 boundary diagnostic is a planned comparison category, not an observed Apple outcome.

Future JSON keeps prefix/suffix guards for every device allocation, read-only after-images and hashes, all workspace tail words, stage snapshots, exact launch sequence and host-control descriptions. CUDA primary writes only diagnostic slots0/4/6/7/8; unwritten slots remain canaries until alignment. Inverse/loss kernels overwrite only two partial planes, preserving the original third count plane. Raw padding and retained planes are saved and checked, rather than overwritten with synthetic zeros.

## Detachment and numerical policy

The future full sequence uses real kernel-computed statistics, including double accumulation, the intentional Float32 sum-alpha normalization boundary and sigma floor. It preserves the source's alpha-weighted Geman–McClure point term plus one-pixel neighbor term, scale/shift anchors and quantization corridors. No generic L1 or fitted-per-render SSI surrogate is supplied.

A baseline actual CUDA alignment would supply finals unchanged to two additional real gradient/scalar kernel runs with depth pixel7 perturbed by +/-0.0005. This isolates the source's detached statistics. Host re-upload is explicitly authored, and those two cases cannot be compared to a fresh full native `Foundation::evaluate` without freezing equivalent state. The alpha finite difference is an **independent CPU frozen objective**, compared to a future actual CUDA alpha adjoint; it is never called a CUDA finite difference. Original alpha/ROI and edge weights, gates, anchor, sigma, floor, inverse normalizer and corridor are detached.

Policy frozen in `prepared/.../numeric-policy.json`, SHA-256
`2bdc804901f735b23d3f8174acd9ebb8d0adcb99ec90103ef0775bf888eb8af8`:

| Observation | atol | rtol |
|---|---:|---:|
| Scalar loss | 3e-6 | 8e-5 |
| Depth/alpha adjoints | 5e-6 | 2e-4 |
| Diagnostic finals | 2e-6 | 8e-5 |
| Binary64 partials versus independent CPU | 1e-12 | 3e-6 |
| Frozen finite differences | 2e-4 | 2e-2 |

These are finite CPU-sanity thresholds, not Apple parity gates. All differing rounded bits, outside-policy values, nonfinite classifications and both repeats would remain recorded; no diagnostic-case waiver. Nonfinite comparisons never become finite-policy passes. CUDA fast-math/FMA/subnormal and near-degenerate variance differences are expected subjects for measurement, **not asserted observations**. There are no actual numerical discrepancies to report because no kernel was executed. The policy was not changed after preflight.

## Validation and handoff

Eight preparation tests passed before the attempt. After preserving blocked evidence, **12 offline tests pass; four actual-CUDA tests are skipped**. These cover pin/source extraction, source-versus-compiled authority, reviewed cache-only worker isolation, seeded cases and raw bit input hashes, independent objective/gradient finite differences, source disable/clamp/gate cases, prior SSI artifact immutability, C++ loader/parser checks, blocked-attempt request/policy/hash integrity, and the separately authorized read-only identification evidence. C++ parser helper compiles with Clang `-std=c++20 -Wall -Wextra -Werror`; its test input is explicitly synthetic canary transport only. No NVRTC compile or GPU validation is claimed.

Re-run only offline checks:

```sh
cd /Users/ben/work/lichtfeld-ssi-cuda-staging
SSI_CUDA_ATTEMPT=/Users/ben/work/lichtfeld-ssi-cuda-staging/evidence/20260921T004741577549Z \
  python3 -B -m unittest -v test_cuda_ssi_depth_fixture.py
```

The exact **historical, consumed** command was:

```sh
python3 -B /Users/ben/work/lichtfeld-ssi-cuda-staging/cuda_ssi_depth_reference.py capture \
  --prepared /Users/ben/work/lichtfeld-ssi-cuda-staging/prepared/20260921T004708793118Z \
  --request-sha256 271605e669708c01f18bc68d81d043f5e0b5c85aa88195278067f7b00082e5b0 \
  --gpu-slot-authorized
```

**Do not rerun it unchanged.** Its exclusive attempt journal deliberately refuses another preflight/capture with the same request hash. A future attempt requires coordinator confirmation of the external condition and a separately reviewed request/attempt identity; retain the original journal and immutable prepared/evidence directories. Do not delete the journal or relax gates to turn this attempt into apparent success. No follow-up remote action is scheduled.

Parent integration at this point is only review of the generic fixture schema/controller. There is no actual fixture to wire into native comparisons, no CMake requirement, and no basis for changing strict SH or SSI parity gates. The requested GPU slot is free for the parent's PriorMap test/full suite.
