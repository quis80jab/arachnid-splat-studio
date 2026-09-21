# Executed source-operations experiment — still fails the pinned CUDA gate

The authorized request `853b3fc9c880044378d96f7d5ab8c1a5c8647c420eff6e51407220d282d30836` completed its two variants × two repeats on Apple in **7.276315916 seconds**. Device phase ended **2026-09-21 05:09:41.400901 UTC**. `prepared-v2/attempt/gpu-slot-release.json` records slot release, no live owned child, completion and no retry. No subsequent GPU or remote work was run. The executed parent baseline was `e19d9063848acccfb2aab6239b4afb3224911703a89df35bdd96c7c31f29f8a3`.

All four complete reports are byte-identical, SHA256 **e84b93e0e56fcb7d2b5072bbc2077a084034d9961567a1344637fa0d10c4289a**, 3,288,919 bytes each. Each records:

- **162,022 checks; 1,048 failures**, all depth-gradient components in 32 tiny-depth cases; ordinary scenes pass.
- 160,158 finite comparisons against both immutable actual CUDA repeats; 4,725 raw bit differences.
- 104 compared applications, 13 expected refusals, four explicitly excluded frozen-final API cases.
- Zero observed repeat/variant output differences. This is an observation, not a scheduling guarantee.

Compared with the actual tangent-FMA experiment's 1,668 failures, 620 resolve, 1,048 persist, none are newly introduced. Compared with the original 5,328-failure Apple baseline, 4,316 resolve, 1,012 persist and **36 are newly failing**. Those failures and all prior evidence remain retained. The candidate is **not qualified and not integrated**.

The reciprocal CPU model reproduces every one of the **80,079 unique compared output words** in each of the four actual reports. `analyze_operations.py` independently recalculates the original component predicates and verifies every discrepancy record. Full failed words, indices, magnitudes, bounds, topology and transitions are in `results-v1/`.

## Link and shader audit requested after identical results

`dispatch-audit-v2/` and `link-calls-v2/` audit the exact executed binaries and shader files offline:

- Atomic executable SHA256 `4de3a65f481884becdbb6736f7ed04297d9e86a9066ad556706c5042839a1306`; parent executable `ed3ba4fa9d6723ecfe6bce5a7c307e58722c8235466282dd3c4fb32209c682c0`.
- Atomic comparator call at `0x100004ec0` targets its local `Foundation::evaluate` at `0x1000110c8`. Constructor call at `0x1000017cc` targets its local constructor. Neither Foundation symbol is dynamically bound. The linked evaluate contains **seven** transfer-planning calls, including the two private seed copies before dispatch; parent evaluate contains five. This supports the staged Foundation being linked and called.
- The actual journal selects `prepared-v2/division_atomic`. Its gather module SHA256 `2c39a62103cdb680c609ccb5e50561641e6188e924875ddb069198c3d5c20bc2` contains two compare-exchange operations and two atomic reads; output descriptor bindings are 4 and 5. The control gather has no CAS. The other four modules are byte-identical between variants.
- Comparator passes `--shader-dir` directly to Foundation. The admitted `runtime.cpp` constructs each kernel using that path and dispatches the kernel map entry. Executable loader disassembly opens the supplied path through `ifstream`; supporting current renderer source has no basename fallback. The renderer `.cpp` itself was not prelaunch-admitted, so its source is labeled supporting evidence; the linked renderer archive and executable were admitted.

**No dispatch/link substitution was found.** The original unmodified comparator did not log per-dispatch module hashes or Metal compiler output; the static chain and preflight byte admission support selection of the CAS variant, without retrospectively claiming a runtime shader trace or CUDA/Apple scheduler equivalence.

Two failed offline audit iterations are retained: `dispatch-audit-v1/FAILED.json` corrects an assumption that renderer `.cpp` was pre-admitted; `link-calls-v1/FAILED.json` corrects a symbol substring that also counted the Foundation-local launch lambda. Neither correction changed a binary, shader, observation or tolerance.

## Acceptance and next cause

User policy is unchanged: **“Match pinned CUDA behavior; retain the mathematical deviation as a separate diagnostic.”** Both actual CUDA repeats and original per-field bounds remain primary. The ideal-math/long-double/finite-difference bounds, original 144-failure diagnostic and disjoint intervals remain independent and unchanged. No tolerance was relaxed, reference substituted, or primary failure waived.

The new CPU-only `../source-order-v3/` audit uses each CUDA repeat's actual previous output as the seed for application two. For **all 1,048 failed component comparisons**, some receiver-local permutation of modeled contributions reproduces the actual CUDA word exactly. All have other possible orders that violate the original bound. Three active isolated-center fixtures provide **48/48 exact modeled contribution comparisons** against stored CUDA words; the fourth isolated center is inactive. This is stronger supporting evidence for accumulation order, but still **not measurement of all CUDA local terms or scheduling**.

There remain **1,679 of 53,208 active receiver comparisons** whose exact CUDA word is not obtainable from the modeled terms under any permutation, although every one has an outcome within the original policy. Therefore we do not claim complete arithmetic bit equivalence. No one of the 24 fixed direction permutations qualifies even the single-application subset; the best still has 980 failed comparisons. No fitted serial-order production patch is proposed.

The executed CAS candidate accumulates in a separate pass after all source-center arithmetic. Pinned `normal_consistency_loss.cu:387–415` instead computes each center and calls its neighbor atomic adds in the **same gradient kernel**, before block reduction; helper lines 234–269 contain the arithmetic and atomic order. The next unexecuted candidate in `../inline-atomic-v3/` restores that co-location while preserving numeric helpers, fixtures and acceptance bounds. This is a generic source-structure correction experiment, not a prediction of NVIDIA scheduling or a claim that the remaining gate will pass.

## Offline validation and files

- `result-audit-tests.log`: **12 tests pass**; validates immutable staging/CUDA hashes, release, unchanged numerical predicates, raw failure retention, repeat observations, binary/shader distinction, order-audit limitations and the next staged candidate.
- `../inline-atomic-v3/validation-v1/`: five Slang modules compile and pass `spirv-val`; strict C++ syntax succeeds. CAS only occurs in gradient; stats/finalize/loss are byte-identical to the executed candidate. No new executable linked or run.
- Prior eight preparation tests and 22 normal/sanitized CPU mechanism checks remain historical validation, not reclassified as actual GPU evidence.

Recheck the new offline tests (no GPU, link, central build, remote or fork writes):

```sh
PYTHONDONTWRITEBYTECODE=1 python3 /Users/ben/work/lichtfeld-normal-consistency-rounding-staging/source-ops-v2/test_result_audit.py
```

New analysis controllers: `audit_dispatch.py`, `audit_link_calls.py`, `analyze_operations.py`, `test_result_audit.py`. Each evidence generator refuses an existing output directory. `audit_link_calls.py` has a fixed already-used output path and is an archived one-shot generator; inspect its produced evidence rather than invoking it unchanged. All source, result and evidence paths are indexed in `HANDOFF-RESULT.json` / `result-delivery-manifest.json`. Previous captures, prepared requests, fork, CMake and Studio remain untouched. A fresh parent baseline is pending; **no next request is sealed and no GPU slot is requested yet**.
