# Frozen normal-consistency handoff — 2026-09-21

**Quiescent. No GPU/remote/central build grant remains. Do not rerun consumed requests.** All owned children were reaped. Latest remote release: **05:57:58.816740 UTC**, confirmed by the supervisor and reaped local SSH process. No native fork or Studio files were edited; no commits or push were performed.

Work root: `/Users/ben/work/lichtfeld-normal-consistency-rounding-staging`. Pin: `02f40876803a2cfb78c9602be2dc05a4e433280f`. Last supplied parent build identity: `8ba461b44c524b1d20c2b5029948a1e36da5d8d83b566b9d36aedd6552f54b61`; recheck with the coordinator before future admission.

## Acceptance and current gate

The user's decision is **“Match pinned CUDA behavior; retain the mathematical deviation as a separate diagnostic.”** Keep both original CUDA repeats, original per-field bounds and independent-math failures. No tolerance waiver, fitted per-case branch or partial central integration.

- Original Apple baseline: 162,022 checks / 5,328 failures.
- Tangent candidate: 1,668 failures.
- Reciprocal/CAS and inline-atomic candidates: **162,022 checks / 1,048 failures each**, all remaining failures depth gradients in 32 tiny cases. All inline repeat reports equal `e84b93e0e56fcb7d2b5072bbc2077a084034d9961567a1344637fa0d10c4289a`. Failed results remain preserved and unintegrated. The earlier transition also retained 36 new failures versus original baseline.
- Independent-math test's original 144 failures remain a separate diagnostic, not silently accepted or rewritten.

## Latest actual CUDA capture

Authoritative report: [CAPTURE-RESULT.md](cuda-contributions-v4/CAPTURE-RESULT.md). Handoff: [HANDOFF-RESULT.json](cuda-contributions-v4/HANDOFF-RESULT.json). Exact consumed request SHA256: `6e732dd40f7de4d7db5a60b812e1641543d01cd669d67c31a58faf0a1b246871`.

[Raw capture and hashes](cuda-contributions-v4/prepared-v4/attempt/manifest.json), [release](cuda-contributions-v4/prepared-v4/attempt/gpu-slot-release.json), [derived analysis](cuda-contributions-v4/analysis-v2/manifest.json), [38-file delivery manifest](cuda-contributions-v4/result-delivery-manifest.json).

- One exact-identity/cache-only RTX2080 attempt; 97 cases × two repeats, 208 launches per repeat; 46,932 bytes peak owned payload. 30.904875 seconds claim to release. Zero downloads.
- **37,128 baseline comparisons / zero failures** under unchanged old CUDA bounds; 28 raw differences retained.
- **1,344 isolated depth/alpha comparisons / 232 raw differences** against predeclared CPU model (116 unique). Zero isolated-repeat differences. No normalization changes.
- Full-scene repeats differ in eight unique ordinary 32×33 depth/alpha words, duplicated into 16 first/final-array entries; all retained.
- Six CUBIN `.text` sections match the old capture byte-for-byte; PTX differs only by generated symbol identity. Full raw PTX/CUBIN hashes remain distinct and preserved.
- All 24 sampled failing Apple comparisons have matching CPU/CUDA local terms. Using actual captured terms makes all 88 selected receiver/field/repeat full CUDA outputs reconstructible by some addition permutation; 18 were not reconstructible from CPU-modeled terms. **This is not a scheduler proof.** Isolation is authored zero-normal/zero-seed control with fresh baseline normalization; results are atomicAdd(+0,term) outputs, not pre-atomic registers or full trainer execution.
- Ten CPU-only post-capture tests passed; [validation record](cuda-contributions-v4/post-capture-validation.json). Earlier nine preparation tests have historical no-attempt assertions and must not be rewritten or used as post-capture tests.
- The first offline analyzer's `diagnostic`/`diagnostics` lookup error and partial output are retained in `cuda-contributions-v4/analysis-v1/FAILED.json`; the corrected analyzer wrote `analysis-v2`. No device retry or changed observation.

## Latest offline conclusion and unfinished proposal

[Fixed-order audit](accumulation-order-v5/evidence-v1/summary.json) used actual CUDA terms, all 24 global direction permutations, and unchanged bounds. **No qualifying order**: best still fails 8/88 receiver/field/repeat comparisons (16/176 old-reference comparisons). Same-scene receivers **20 and 105** require disjoint acceptable order sets (16 versus 4 orders). [Counterexample](accumulation-order-v5/evidence-v1/counterexample.json). All trial values: `orders.json`. The audit script ran successfully; no separate regression suite was authored before freeze. Do not convert a fitted ordering into a production patch.

`source-dot-v5/prepare_candidate.py` and `validate_shader.py` were just authored when freeze arrived. **Neither has been executed or validated; no candidate directory, SPIR-V, executable or new request exists there.** They propose only generic `dot3`: rounded Y product, fused X, fused Z, following captured PTX. The base is the **unintegrated inline-atomic-v3 candidate**, not parent production code. No host/API/atomic-order change is proposed. Existing CPU evidence reduces 116 local active-word differences to 73, but still predicts the same 1,048 full-gate failures. It is not an accumulation fix or a reason to integrate/run GPU now.

Minimal next action after the next agent receives scope: read the actual-term counterexample and residual local-word table; decide a source-supported accumulation diagnostic before another device request. Review the unexecuted dot scripts only as a separate arithmetic proposal. No generic fixed-order patch is supported. Any future source work remains staged; central integration belongs to the parent. A future device attempt needs a newly sealed request, fresh identity/closure admission and an explicit serialized grant.

## Resumption and commit boundaries

CPU-only post-capture validation, **after the freeze is lifted**:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 /Users/ben/work/lichtfeld-normal-consistency-rounding-staging/cuda-contributions-v4/test_capture_result.py
```

Do not execute any capture controller with execution flags; all previous grants/attempts are consumed. No new test/compiler/process run occurred after the freeze instruction, only handoff/hash packaging.

[Text commit allowlist](FINAL-HANDOFF-20260921-commit-allowlist.json) gives exact paths, sizes and SHA256 for reviewable sources/docs/small summaries/manifests. These are safe to archive as **staging/evidence tooling**, not approved production changes. Scripts currently use absolute local staging paths and depend on retained external evidence; copying them into a repository is not a portable standalone installation.

Exclude executables, object/archive/shared libraries, SPIR-V/CUBIN, dependency caches, all raw remote responses/run arrays, full prepared requests/fixtures, bulky analysis arrays and generated megabytes. Keep those immutable locally and reference their hashes; do not delete them. The allowlist deliberately excludes those payloads. Parent owns any repository location/commit/push decision. Existing failed evidence, all previous staging and the fork remain unchanged.

[Snapshot hash inventory](FINAL-HANDOFF-20260921-snapshot.json) anchors this handoff, allowlist and authoritative manifests. The manifests recursively identify the full immutable payloads.
