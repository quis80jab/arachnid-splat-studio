# Actual pinned CUDA contribution capture

The exact granted request completed once with its two declared repeats. **GPU slot released at 2026-09-21 05:57:58.816740 UTC**. The remote supervisor completed and reaped its worker; the local SSH process exited and was reaped. No live owned child, retry, repair, download, Apple execution or central build remains. This is actual CUDA evidence, not full-trainer or Apple qualification.

Release: [gpu-slot-release.json](prepared-v4/attempt/gpu-slot-release.json). Machine-readable handoff: [HANDOFF-RESULT.json](HANDOFF-RESULT.json). Full raw capture and immutable manifest: [attempt](prepared-v4/attempt/manifest.json). Detailed derived analysis: [analysis-v2](analysis-v2/manifest.json).

## Execution and provenance

Request SHA256: `6e732dd40f7de4d7db5a60b812e1641543d01cd669d67c31a58faf0a1b246871`.

Pin: `02f40876803a2cfb78c9602be2dc05a4e433280f`.

Extracted source SHA256: `bef03b280ad9cb42e277c1160ef3d91fefd55233fc8c922efb180d40765cb25c`. Source, reviewed worker, numeric policy and cached-package identities are unchanged from preparation. Exact source anchors and authored glue remain in [source-provenance.json](prepared-v4/source-provenance.json).

- 97 cases per repeat: 7 full baselines and 90 isolated-center cases.
- 208 launches per repeat, 416 total; 194 timed case executions.
- Peak owned GPU tensor payload: **46,932 bytes**, below the 1 MiB cap. Driver/context overhead is outside that payload count.
- Claim-to-release elapsed: **30.904875 seconds**, below the granted 117-second total-call bound. Summed synchronized per-case host timings: 0.8554479000158608 seconds; this is not a device-only benchmark.
- Zero downloaded bytes. Cache-only NVRTC 12.8, RTX 2080 compute capability 7.5, driver API version 13030 / preflight driver 610.88.
- Flags: `--std=c++20 --gpu-architecture=sm_75 --use_fast_math`, plus the recorded cache-extracted CCCL include path. Full flags/hash, DLL identities, compiler warnings, PTX and CUBIN remain in the attempt.
- Preflight: 0% utilization, 21 MiB used of 8192 MiB. Recorded rows were PID 1272 `C:\Windows\System32\LogonUI.exe` and PID 1280 `C:\Windows\System32\dwm.exe`. Exact queried/resolved executable identities, stable creation times, file hashes, sizes and raw query output are retained in [preflight.json](prepared-v4/attempt/preflight.json). Neither process was altered.

New PTX SHA256: `21506f2d2265fc9b73b8dbcd6d7593c6e9e7ebea9a9506c1992d9401ed14627b`.

New CUBIN SHA256: `d15c44213adac875a0fab1ad3318fc84e381a708c4430cb7a69e112f17a474b7`.

These full hashes differ from the original capture. After normalizing **only** the generated symbol token `00000000_9_oracle_cu_869b3eeb_3824` → `00000000_9_oracle_cu_683c1d0e_3040` for analysis, PTX text is identical. All six corresponding CUBIN `.text` sections are **byte-identical without changing their bytes**. Both raw artifacts and full hashes are preserved. This is code-identity evidence, not a scheduler trace. See [compiler-code-audit.json](analysis-v2/compiler-code-audit.json).

## Observed comparisons

All structural checks passed: source inputs remained unchanged, buffer guards/padding survived, launch counts and extents matched, and unexecuted frozen-route stats stayed at their initialized canaries. Every isolated case copied its fresh same-repeat baseline normalization exactly; all captured inverse-normalization words also matched the earlier capture.

| Comparison | Observed result |
| --- | --- |
| New full CUDA baselines against both old CUDA repeats, all original normal/depth/alpha/loss/diagnostic bounds | **37,128 comparisons; 0 failures; 28 raw-word differences** |
| Isolated depth/alpha words against the predeclared CPU model | **1,344 comparisons; 232 raw differences, 116 unique case/field/index differences** |
| Repeat differences across recorded arrays | **16 entries**, representing **8 unique output words** duplicated in first/final adjoint arrays |
| Isolated-case repeat differences | **0** |
| Normalization changes | **0** |

All eight unique repeat differences are ordinary unweighted 32×33 depth/alpha baseline outputs. No equality was imposed. Both actual repeat hashes and every raw difference remain recorded. The local model has no newly invented numerical tolerance: all 232 differences remain differences.

Local comparison detail, counting both repeats:

| Scene | Compared words | Different words |
| --- | ---: | ---: |
| Exact tiny flat depth | 196 | 0 |
| Focal-length predecessor | 196 | 0 |
| Uniform depth +1 ULP | 196 | 0 |
| Single depth-65 perturbation | 260 | 4 |
| Ordinary unweighted 11×12 | 176 | 66 |
| Ordinary weighted 11×12 | 144 | 66 |
| Ordinary unweighted 32×33 | 176 | 96 |

The perturbation mismatch is center 66 → receiver 54: depth CUDA `0x3c36645b`, CPU `0x3c36645c`; alpha CUDA `0xb23f407c`, CPU `0xb23f407d`, in both repeats. Across this selected dataset, local differences are at most 12 ULP and 9.313225746154785e-10 absolute. These descriptive numbers do **not** establish a new acceptance bound.

Local comparison covers depth/alpha outputs. Normal adjoints, scalar loss, partials and all raw words are captured; they are not silently promoted to bit-exact local-model comparisons.

## What this resolves, and what remains open

Using **actual isolated CUDA contributions** for every geometric contributor of each selected receiver, all 88 receiver/field/repeat comparisons can reproduce the fresh full CUDA word under at least one binary32 addition permutation. They can also reproduce both older CUDA repeats. Eighteen of those comparisons were not exactly reconstructible from the CPU-modeled terms. This confirms that the previous all-term-exactness assumption was incomplete.

For all **24 sampled failing Apple comparisons**, however, the relevant isolated CUDA terms match the CPU model bit-for-bit. The source-direction sum reproduces the stored Apple output while a different addition order reproduces CUDA. This is positive evidence that local arithmetic errors are unnecessary to explain these sampled failures. It is **not** proof of a particular CUDA atomic schedule, nor a demonstration for all 1,048 remaining failed comparisons.

Concrete witness, `small_depth_exact_seeded`, receiver 20, depth, both repeats:

- Centers `[19,21,8,32]`, seed `0xbca3d70a`.
- Actual isolated term words `[3289047951,1141564304,0,3078911083]`; all four match the CPU model. Center 8 is an inactive border control.
- Actual full CUDA: `0xbca38000`; stored Apple: `0xbca3a11d`.
- Adding terms in source-direction order produces the Apple word; other permutations produce the CUDA word. The complete possible-sum sets are retained, without selecting a fitted production order.

The measured outputs are **atomicAdd(+0, term) results**, not pre-atomic registers. Authored host control zeros other rendered normals and adjoint seeds and reuses fresh full-scene normalization. The unmodified source gradient/loss kernels execute; the full original trainer/host wrapper does not execute on those isolated inputs. Signed zero and inactive no-write cases limit what can be inferred from zero outputs. All-zero output is not treated as proof that a center was inactive.

PTX confirms fused dot/norm operations (lines 1208–1209, 1344–1345, 1379–1380 and 1497–1509) plus approximate reciprocal/division/sqrt sites. A source-grounded **CPU-only** fused-dot hypothesis reduces mismatches among 568 active local words in repeat one from 116 to 73; it does not eliminate them. RN reciprocal and RN sqrt remain hypotheses for NVIDIA approximate operations. [ptx-dot-cpu-hypotheses.json](analysis-v2/ptx-dot-cpu-hypotheses.json) preserves every residual. No new shader patch is justified or integrated by this diagnostic.

The primary Apple gate remains **162,022 checks / 1,048 failures** from the immutable inline run. The user's policy remains: **“Match pinned CUDA behavior; retain the mathematical deviation as a separate diagnostic.”** Original CUDA tolerances/fixtures and independent-math results remain unchanged. A source-faithful accumulation correction is still unresolved; a permutation fit is insufficient to prescribe CUDA scheduling on Apple.

## Validation and handoff

Ten CPU-only post-capture tests pass. They check immutable manifests, source/compiler identities, exact UI process rows, CUBIN sections, all structural invariants, unchanged primary bounds, retained repeated-output differences, local discrepancies and independent finite binary32 recombination. No central build, GPU or remote work is performed by this command:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 /Users/ben/work/lichtfeld-normal-consistency-rounding-staging/cuda-contributions-v4/test_capture_result.py
```

The earlier nine preparation tests describe the pre-execution state; two include absence-of-attempt assertions and are intentionally historical now. Do not alter them to pretend this request is unconsumed. The controller's default admission mode remains read-only, but this request's attempt is consumed and must not be rerun.

`analysis-v1/FAILED.json` and partial outputs retain an offline audit error: the existing policy key is `diagnostics`, while the first analyzer used singular `diagnostic`. `analyze_capture_v2.py` corrects only that lookup and writes a new analysis directory. No observed words, numerical bounds or capture data were changed; no device retry occurred.

New files are all under `/Users/ben/work/lichtfeld-normal-consistency-rounding-staging/cuda-contributions-v4`: immutable `prepared-v4/attempt/*`, `analyze_capture.py`, `analysis-v1/*`, `analyze_capture_v2.py`, `analysis-v2/*`, `test_capture_result.py`, `post-capture-validation.json`, this report, `HANDOFF-RESULT.json` and `result-delivery-manifest.json`. No fork, previous delivery, CMake, Studio or parent source was edited. No further execution request is sealed; any additional device diagnostic needs a new reviewed request and explicit serialized grant.
