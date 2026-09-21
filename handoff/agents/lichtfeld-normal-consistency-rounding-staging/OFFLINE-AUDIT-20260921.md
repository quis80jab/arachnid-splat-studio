# Normal-consistency arithmetic: resumed offline audit and Apple-only request

All writes are in `/Users/ben/work/lichtfeld-normal-consistency-rounding-staging`. No GPU, remote command, central build, Studio operation, or existing-delivery modification occurred. The original HANDOFF, source snapshots, candidate/helper, shader artifacts, failure reports, and release marker remain byte-identical. CPU-only standalone linking used existing parent libraries; no linked diagnostic executable was run.

## Result and limits of the evidence

The separate-rounding CPU model reproduces **all 80,079 stored Apple output words exactly**, including both applications of the repeated-addition cases. This compares against the immutable initial actual-Apple report, not a new device measurement. Its comparison against both stored CUDA repeats reproduces the measured **5,328 failures: 5,324 depth gradients and four diagnostics**.

The new audit includes both actual CUDA repeats and every captured application for 102 public-API-compatible cases (104 applications, 160,158 numeric comparisons). All differing words are retained in `audit-20260921-v3/candidate-audit.json`; 17 excluded cases retain explicit reasons (wrapper-only/metadata/refusal/frozen-final route), not fabricated comparison passes.

| CPU arithmetic hypothesis | Outside unchanged CUDA policy | Depth/alpha failures outside every enumerated serial-add order |
|---|---:|---:|
| Original separate operations, host RN division/sqrt | 5,328 | 5,324 |
| Delivered tangent-FMA candidate; other operations unchanged | 1,668 | 526 |
| Diagnostic-only tangent/dot FMA plus host RN reciprocal-multiply | 1,048 | 0 |

The third row is not a production change or a NVIDIA approximate-instruction emulator. An order producing an in-policy result is not proof of actual atomic scheduling. All 1,048 failures remain failures. The FMA candidate removes the four diagnostic mismatches in this CPU model (`cross_boundary_near`: 50 to 62 centers, matching CUDA), but does not resolve 1,668 depth comparisons. Exact candidate Apple behavior remains unmeasured. No broader reciprocal, sqrt, cross-product, or gather change is recommended from these hypotheses alone.

All 270 raw output-word differences between the actual CUDA repeats are retained. None yields disjoint acceptance intervals between the two CUDA repeats under the frozen component bounds. This does not waive atomic differences or imply deterministic CUDA execution.

## Precisely disjoint requirements

For `small_depth_exact_seeded`, 11x12, alpha=.5, D=.5e-6, normal=(1,0,0), camera={1,1,0,0}, weight=.05, seeded depth=-.02, receiver14:

- Both actual CUDA repeats: raw `0xbca4211d`, value `-0.02003532089293003`.
- Independent Decimal50 geometry has exactly opposite terms from centers13 and15 (`-/+555.55556523662140553639995494464291008393031870954`) and zero from26. Their exact rational sum is zero. The expected seeded output is raw `0xbca3d70a`, `-0.019999999552965164`.
- Both first-application policies remain `5e-7 + 1e-4*abs(reference)`.
- CUDA interval: `[-0.020037824425019325, -0.020032817360840737]`.
- Mathematical interval: `[-0.02000249955292046, -0.01999749955300987]`.
- The positive gap is `3.0317807920277745e-5`. **No scalar output can satisfy both criteria.** This remains an open requirement conflict, not a threshold waiver.

The native independent second-addition bound is explicitly `1e-6 + 2e-4*abs(reference)` for depth, while the actual-CUDA comparator retains `5e-7 + 1e-4*abs(reference)`. The new audit preserves that distinction. Across five specifically audited independent-reference fixtures there are 556 disjoint comparisons: 552 tiny-depth gradient comparisons (including both repeats and the second application), plus four near-cross-floor diagnostic comparisons. For the cross-floor case Decimal50 geometry selects zero centers, original Apple/CPU separate arithmetic selects50, and the candidate CPU/CUDA selects62. This extra independent diagnostic is not relabeled as an existing native test case.

`audit-20260921-v2` is retained as an intermediate report. Its displayed Decimal sum used Python's outer default Decimal context and printed a spurious ~4.46e-26 residue. `v3` sums those recorded terms as exact rationals and records zero; raw CUDA, independent output values, numerical policies, candidate results, and interval endpoints did not change.

## Prepared smallest useful Apple diagnostic

`mac_normal_consistency_rounding_probe_v2.cpp` reduces the previous five-case plan to three: exact tiny, cross-floor boundary, and ordinary11x12 control. Baseline and candidate each run twice: **12 dispatches**. It reuses the admitted original diagnostic SPIR-V and actual source sampler; authored tracing records 64 raw uint32 slots per pixel. The authored frozen normalization comes from CUDA finals, so this isolates local arithmetic and membership without claiming a full Foundation/trainer evaluation. Output schema remains explicit in the original rounding document, with `device` and `peakSessionBytes` added in v2. No atomics or gather execute in this diagnostic; every raw intermediate is retained.

Request **one <=60-second APPLE-ONLY serialized slot**, with a **hard 30-second device-process timeout**, at most1MiB logical probe tensors,32MiB Session budget,4MiB report,256KiB device log, and one attempt only. The executable is already independently linked; no build occurs in the slot. The controller checks1,302 file hashes and resolves12 library/ICD aliases before launching. It refuses request/source/shader/library/build drift, clears Vulkan/DYLD overrides for the owned child, chooses the recorded MoltenVK ICD explicitly, and emits `attempt/gpu-slot-release.json` immediately after its own child exits or is killed/reaped on timeout. It never queries, kills or modifies any other local/remote process. Parent owns admission of runtime activity; no conclusion about remote Studio job termination is made.

Preparation first refused when parent build identity changed from `653cf81764cdaf13985c754cb71576de3dde13ae132cfc0d83e303f5019135e1` to `efe39f2cb03ede87f622c6b9fa86b96498a58868fd0147ac30a46c7df35fe3f6`. That refusal is retained. The reviewed preparation now pins the latter identity, with link inputs hash-stable before/after offline linking. **Its runtime use still requires parent approval.** Both consistency shaders and both existing test files match the original baseline byte-for-byte. `prepared-apple-v2` was superseded offline by v3's added alias-drift admission; its original controller bytes are retained in `source-revisions/`.

| Artifact | SHA256 |
|---|---|
| `prepared-apple-v3/request.json` | `612182614599a7966d078f7920c56cdb844b09929b8f006c3236370aa967ed2a` |
| `prepared-apple-v3/apple-rounding-probe` | `c76b19677a9b06dd25bf0513c7e16d69bd952f519472a7d0d9226740df2b1805` |
| Baseline diagnostic SPIR-V | `6d7111b4eb8e111405bc5fd65c266bd91737c939f720c3621e5e955388c9b151` |
| Candidate diagnostic SPIR-V | `51f1bf53653836d93bf28a48adc1e85f50ac5554a48020f03206890f77c4c53f` |
| Unchanged candidate FMA helper | `01c156202c79788491e7b088785ff76d99f7fa5a0d65a55b2e73a029e0915c6f` |

DO NOT execute before a new explicit coordinator grant for this exact request:

```sh
python3 /Users/ben/work/lichtfeld-normal-consistency-rounding-staging/apple_probe_v2.py \
  --request /Users/ben/work/lichtfeld-normal-consistency-rounding-staging/prepared-apple-v3/request.json \
  --request-sha256 612182614599a7966d078f7920c56cdb844b09929b8f006c3236370aa967ed2a \
  --execute-after-coordinator-grant
```

Omitting the last flag performs hash admission only; that check passed after the parent reported the CPU build complete. No `attempt/` directory exists.

## Offline validation and files

New files: `audit_rounding_v2.py`, `compare_stored_apple_v2.py`, `apple_probe_v2.py`, `mac_normal_consistency_rounding_probe_v2.cpp`, `test_rounding_audit_v2.py`, this note, and `HANDOFF-RESUME-20260921.json`. New evidence directories: `audit-20260921-v2/`, `audit-20260921-v3/`, `validation-v2/`, `prepared-apple-v2/`, `prepared-apple-v3/`, `preparation-refusal-20260921/`, `source-revisions/`.

Executed CPU-only:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 audit_rounding_v2.py --out audit-20260921-v3
PYTHONDONTWRITEBYTECODE=1 python3 compare_stored_apple_v2.py
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_rounding_evidence test_rounding_audit_v2
```

Use a NEW output path to rerun the audit; it refuses overwriting old evidence. The stored-Apple comparison likewise refuses overwriting its result.16 Python tests pass. The unchanged independent C++ source was rebuilt in staging with `-fno-fast-math -ffp-contract=off`, normally and under ASan/UBSan; each checks24 isolated actual-CUDA words per repeat,96 comparisons across four successful executions. Exact commands are in `validation-v2/cpu-validation.json`. Standalone Apple probe linking succeeds with strict warnings and tracked compiler dependencies; no linked probe was run. All prior13 SPIR-V validation records and shader hashes remain verified. All22 immutable CUDA attempt hashes pass.
