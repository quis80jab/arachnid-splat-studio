# Actual Apple probe result — candidate stays staged

The exact granted request `612182614599a7966d078f7920c56cdb844b09929b8f006c3236370aa967ed2a` ran once on Apple M1 Pro. Controller interval04:24:21.304384–04:24:24.134429 UTC (2.830045s). All12 dispatches returned status0. Session peak141,700bytes; report550,436bytes. The owned child exited0 and was reaped; the slot was released before analysis. No remote operation or retry occurred.

Release: `prepared-apple-v3/attempt/gpu-slot-release.json`.
Raw report: `prepared-apple-v3/attempt/apple-probe.json`.
Raw report SHA256: `ed7524a125e239fa064395bf94d3974cb1cc28088367988ae395bd375b6dd488`.

## What was actually measured

Three cases × baseline/candidate × two repeats produced101,376 raw uint32 words. Both repeats are bit-identical for each variant/case; this is measured equality, not imposed CUDA determinism. All17,424 padding words are zero. There are9,248 raw baseline/candidate differences (counting both repeats), all retained.50,032 active trace words exactly match the corresponding independent CPU arithmetic prediction; membership also matches.

| Case | Baseline active centers | Candidate active centers | Stored CUDA centers |
|---|---:|---:|---:|
| Exact tiny11x12 |90|90|90|
| Cross-norm boundary |50|62|62|
| Ordinary11x12 |90|90|90|

For the captured isolated CUDA centers13,15,26, candidate Apple contributions match **24/24 unique depth/alpha words**. Across two Apple repeats × two CUDA repeats that is96/96 exact comparisons. Baseline matches8/24 (32/96). All depth/alpha/ROI/intrinsic inputs and frozen normalization are identical. The three center normal words match; the isolated CUDA fixture intentionally zeros the131 other center normals. Those unused-by-this-local-sample differences are explicitly verified and recorded. The initial postprocessor's overly strong whole-normal-array equality check failed; its source and failure remain under `source-revisions/apple-analysis-v1/` and `apple-analysis-20260921-v1/`. No raw fixture or GPU result was changed.

Actual candidate tangents preserve +/-5.684341886080802e-14 transverse components where baseline had zero. This corroborates the delivered generic tangent-FMA helper on Apple. It does not establish SASS inspection, full-kernel arithmetic equivalence, or trainer parity.

## Remaining failed criteria, not waived

The diagnostic executes the source sampler and local adjoint trace with an **authored frozen CUDA normalizer**. It does not execute Foundation reductions/gather. The following results are explicitly **CPU reconstruction from actual GPU contributions**, not an end-to-end GPU API result:

| Case | Baseline reconstructed comparisons outside CUDA bounds | Candidate reconstructed comparisons outside CUDA bounds |
|---|---:|---:|
| Exact tiny11x12 |320|92|
| Cross-norm boundary |8|0|
| Ordinary11x12 |0|0|

Counts include two Apple repeats × two CUDA repeats. Candidate tiny failures are23 receivers per repeat pair, and remain failures. Original baseline reconstruction matches all3,996 corresponding stored full-Apple words exactly across the diagnostic repeats. All reconstructed outputs, including in-policy raw differences, remain in `apple-analysis-20260921-v2/`.

At depth[14], measured baseline contributions are `-555.5556030273438`, `+555.5555419921875`, `-0`; their CPU serial reconstruction is `0xbca48000` (-.02008056640625), matching original Apple. Candidate measured contributions are `-555.5556030273438`, `+555.5556030273438`, `-1.5789839380886406e-5`; CPU reconstruction is `0xbca4211d`, exactly both stored CUDA repeats at this receiver.

The latter still lies outside the independent mathematical-reference interval. Its fixed reference intervals remain separated by3.0317807920277745e-5, as proved in `OFFLINE-AUDIT-20260921.md`. No scalar can satisfy both criteria. The earlier whole-fixture CPU hypothesis audit still predicts1,668 candidate failures (526 unexplained by enumerated serial order); that is not relabeled as a new full-Apple result.

**Do not integrate the tangent candidate while the conflicting reference conditions remain.** Candidate/source/test bounds and original failure evidence remain unchanged. Remaining divide/sqrt/contraction/atomic effects are unqualified. The next authorized scope is the disjoint staged masked CLI integration, not another arithmetic GPU run.

## Validation and handoff

New postprocessing code: `analyze_apple_probe_v2.py`, `test_apple_probe_evidence_v2.py`. Analysis/evidence: `apple-analysis-20260921-v2/`, plus preserved failed v1 analysis. Seven post-capture tests pass, including hashes, successful reap, output bounds, complete trace/repeat coverage, actual isolated-CUDA comparisons, remaining failed criteria, and unchanged original candidate delivery.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_apple_probe_evidence_v2
# To recompute, choose a NEW evidence directory:
PYTHONDONTWRITEBYTECODE=1 python3 analyze_apple_probe_v2.py --out NEW_STAGING_CHILD
```

`HANDOFF-APPLE-PROBE-20260921.json` and `apple-delivery-manifest-20260921.json` enumerate exact files/hashes. The admitted attempt is consumed; its controller refuses another execution in that directory.
