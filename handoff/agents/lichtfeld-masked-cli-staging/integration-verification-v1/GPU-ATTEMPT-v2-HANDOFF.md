# Corrected-harness Apple attempt: released, matrix failed

The coordinator granted exactly prepared request
`1e8b8dfce127d7749764d348e20e162e45a9161eed4f1600722fbaf1ca4294be`.
It was verified and executed **once**, with no source/native/build changes or
retry. Run directory:
`runs/gpu-9580d29744624f24ae08d668de507c1e`.

**Slot released at 2026-09-21 06:07:57.072155 UTC.**
`RELEASE.json` confirms all **19** owned leaders reaped and process groups gone.
Termination/release was read and reported before offline packaging. No additional
native command, inspection, GPU or remote work ran afterward.

## Actual result

- Two CPU discovery processes and **17 successful native training processes**;
  each trained one Gaussian for two iterations. All 19 exited zero. The sum of
  measured child wall times was 3.762018793 seconds (not device-event timing).
- **17 checkpoint files produced, 17 parsed, 17 individually audited**, with
  actual training progress observed. Individual checks include exact recipe,
  CRC, finite state, bounded memory, correct seeded RNG, parameter/moment
  consequences, PLY/state raw agreement, holdout and honest capability flags.
- All five modes/both RGB dtypes and the targeted lambda/ROI/background cases
  executed, as did the three unmasked controls. This is the declared targeted
  matrix, not every Cartesian combination or CUDA/whole-trainer parity.
- The two zero-ROI/different-RGB controls matched exactly, with zero losses and
  unchanged seeded parameters/zero moments.
- The next cross-case gate **failed**:
  `zero-weight equivalent state/moment control failed: zero-alpha`.
  The harness stopped there. **No four post-GPU native inspection checks ran.**

The summary now correctly distinguishes training success, file production,
parsing and full individual-case audit. `checkpointsFullyAudited:17` does not
mean cross-case controls or the entire request passed: its overall status is
`failed`. Full matrix qualification, full parity, CUDA checkpoint transfer and
masked continuation remain false.

## Bounded offline comparison of already-produced bytes

`gpu-attempt-v2-audit/audit.json` records every differing raw word and float value.
All comparisons below used existing files only; none executed another workload.

| Comparison | Scene differences | Adam-moment differences | Maximum absolute difference | Scope |
| --- | ---: | ---: | ---: | --- |
| zero-roi-a / zero-roi-b | 0 | 0 | 0 | Online gate passed |
| zero-alpha / none-float32 | 0 | 12 | 6.912159733474255e-11 | Online exact gate failed |
| zero-opacity / none-float32 | 0 | 13 | 2.3283064365386963e-10 | Offline only; online gate not reached |
| current none-float32 / prior actual none-float32 | 0 | 21 | 6.984919309616089e-10 | Offline repeat diagnostic |

RNG text matched in all four comparisons. Zero-alpha, zero-opacity and None
reported identical loss values at each step:
0.7685388326644897 and 0.7683372497558594.

The prior/current None controls have identical binary identity, authored input
inventory, case options and runtime proofs. Their differing moments establish
that bitwise repeatability did not hold across these two genuine approved
executions. They do **not** establish the cause, a safe tolerance, or correctness
of either auxiliary path. No tolerance, case branch or acceptance rule was
changed. This evidence is available for the parent to design a separately
reviewed diagnostic; it is not permission to rerun or a replacement passing gate.

## Preserved proofs and handoff

- `gpu-attempt-v2-audit/run-files-sha256.json` binds all **90** new run files.
- Sealed request/input verification still passes after execution. The executable
  and all **119** runtime file proofs were rehashed read-only after release and
  match. This supplements the runner's preflight: its normal final revalidation
  branch was not reached after the failed cross-case gate.
- Earlier failed attempt/prepared **352 file/link records** remain unchanged,
  and the previous frozen masked-delivery **32-entry** manifest still verifies.
- `CORRECTION-HANDOFF-v2.md` documents the prior libc++ correction. Its source
  hashes and the prepared request remain unchanged after the new grant.
- The correction's **36 offline tests** and strict C++/ASan/UBSan probe results
  remain in `offline-correction-v2/`; no new native/CPU-inspection test run is
  claimed after this GPU failure.
- `CORRECTION-DELIVERY-SHA256-v2.json` binds the corrected source/tests/docs,
  probe/audit evidence and prepared request. `GPU-ATTEMPT-v2-SHA256.json` binds
  this handoff and the new run/audit evidence.

No central fork, shared build, Studio/UI, prior staging component or native
source changed. The GPU slot is released; this request is consumed. Resolving
the exact cross-case gate and exercising the four skipped inspection checks
requires parent review and a fresh bounded grant. No automatic retry is queued.
