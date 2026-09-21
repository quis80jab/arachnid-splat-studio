# Offline RNG decoder correction and new request

The first real GPU attempt executed **one successful, two-iteration Apple
training process**, producing a checkpoint and PLY. Its artifact audit then
failed because this harness incorrectly required 312 RNG words **plus a cursor**.
The executable's libc++ serializer writes **312 rotated words and no cursor**.
This was a demonstrated harness defect; no native defect is established by this
case. The existing genuine output now passes the complete offline artifact audit.

No native trainer, native inspection/capabilities command, GPU, remote process or
central build ran during this correction. Only a tiny standalone `<random>` CPU
probe was compiled/executed. Meitner's GPU reservation was not used.

## Preserved attempt and actual consequence

Original directory, unchanged:
`runs/gpu-8f7e9a7503074d9fb113e31bd60fde35`.

Its original `RELEASE.json` records three owned children reaped/groups gone and
slot release at **2026-09-21 05:50:36.917970 UTC**. Two children were CPU discovery;
one was native training. The original summary remains unchanged, including its
incorrect `gpuExecuted:false` and zero parsed-checkpoint count. The separate
correction is `offline-correction-v2/offline-audit.json`.

That retrospective audit proves CRC/section extents, finite arrays/nonnegative
Adam variances, complete recipe/build/dataset identity, fixed topology, two train
events, output report/progress agreement, exact raw PLY/checkpoint parameter
agreement, nonzero SH parameter/moment updates, and seed/draw RNG identity.
Five parameter groups changed: xyz, sh0, scaling, rotation and opacity.
Losses were 0.7685388326644897 and 0.7683372497558594; decrease is diagnostic only.

Genuine checkpoint: 8,694 bytes,
SHA256 `d8d98c9dea33d8c3b53fb5e69ac94b1c3ab9625187a5c8da4dc6ded7f00e82af`.
Its source inputs were authored synthetic fixtures; its output bytes were produced
by the actual Apple native executable. This is **one of 17 cases**, with the
other 16 cases and all four post-checkpoint inspections still unexecuted.
The failed run is not retroactively labeled a passing matrix.

## ABI proof and strict checks

`offline-correction-v2/provenance.json` records the native compile-command entry,
compiler identity, dependency-file proof of the selected header, source/header
hashes, six exact excerpts, and static native/probe library-load declarations.
The serializer is in libc++ `__random/mersenne_twister_engine.h:403-416`; its
reader consumes 312 words and sets the internal cursor to zero at 435-449.
The native source seeds at train_main.cpp:434-435, draws once per step at 588,
writes the stream at 532, and verifies canonical stream roundtrip at 480-491.

The CPU probe used the compiler from the native compile entry, Homebrew LLVM
22.1.8, `_LIBCPP_VERSION=220108`. An independently initialized
`std::mt19937_64(1)` after exactly two draws serialized byte-identically to the
genuine saved state. Deserializing that state reserialized exactly and matched
16 further draws. Seven malformed/noncanonical/extra-token variants refused.
This is current compiler/header evidence plus genuine saved-state agreement,
not a native resume execution or general cross-standard-library ABI claim.

The corrected parser explicitly supports only
`libcxx-mt19937_64-rotated-312-u64-decimal-v1`: exactly 312 canonical ASCII decimal
uint64 words, no extra cursor, no leading zeros/signs/whitespace ambiguity, no
overflow or zero state. Other library profiles refuse. Full fixture audit also
requires the independently reproduced seed-1/two-draw state SHA256
`d778446bc55cd70393d7055b3410ba39bcb36507a66be0070602b691b3b9500a`.
This checks the fixed sampling schedule; it changes no loss/gradient bound.

## Execution reporting correction

Future summaries now report separate stages:

- `nativeTrainingProcessAttempts` and `nativeTrainingProcessesSucceeded`: actual
  process boundary attempts and exit-0 results, independent of artifact parsing.
- `gpuExecuted`: true when native train progress is observed; null when training
  was attempted but execution is unconfirmed; false when no training was
  attempted. Exit 0 or a device-selection log alone is not execution proof.
- `checkpointFilesProduced`: bounded stable regular-file byte proofs obtained
  before parsing, with per-case size/hash. Unprovable file observations have
  their own count/reason, including links or replacement.
- `checkpointsParsed` versus `checkpointsFullyAudited`: incremented only after
  the relevant parser or complete case auditor succeeds.

Cleanup evidence is still persisted before artifact audit. Exceptions at the
process boundary carry CPU/GPU attribution and preserve unknown ownership;
such a case cannot report slot release. A later case failure preserves earlier
completed audits. These counters do not change stop-at-first-failure behavior.

## Actual offline checks

**36 unittest methods pass** in `offline-correction-v2/python-tests-final.log`:
the prior 22 plus 14 regressions. Coverage includes genuine saved-state/artifact
re-audit; strict 312-word format and foreign/313-token refusal; shape-valid wrong
RNG state; process success with parser failure; parsed state with full-audit
failure; successfully audited state followed by later failure; invalid UTF-8;
partial training then timeout; and unresolved cleanup evidence.

Fake process-boundary tests reuse saved bytes in temporary controlled fixtures;
they do not constitute another native training attempt. The standalone C++
probe passes `-Wall -Wextra -Werror` and separate ASan/UBSan execution, with empty
sanitizer stderr. See `compile.json`, `probe-result.json`,
`sanitizer-compile.json`, and `sanitizer-result.json` in `offline-correction-v2`.

All 352 original attempt/prepared file or link records remain unchanged; the
earlier 32-entry frozen delivery also still verifies. Old prepared source
snapshots and their request hashes remain intact. The current harness source
has changed, so old consumed requests must not be passed to its current verifier.
`DELIVERY-SHA256.json`, `HANDOFF.md`, and `GPU-REQUEST.json` remain historical;
the new correction manifest and documents describe this revision.

## New sealed request — review and separate grant required

Directory:
`prepared/20260921T060504084846Z-67955765`

Request SHA256:
`1e8b8dfce127d7749764d348e20e162e45a9161eed4f1600722fbaf1ca4294be`

The readable plan is `GPU-REQUEST-v2.json`. `verify_prepared` passes. Exact binary,
119 runtime file proofs, GPU environment, all fixture bytes/link declarations,
CPU/GPU cases, post-checks, budgets and limits equal the previous request.
Runtime evidence is reused from the previous actual CPU run and rehashed without
executing native code. No current-source native refusal run is claimed.

Unchanged native build:
`8ba461b44c524b1d20c2b5029948a1e36da5d8d83b566b9d36aedd6552f54b61`.
Binary SHA256:
`ad5c236f6ab71dd805735672f0ce550334dbe39ab2f20349f9462f1540ced64d`.

This requests the same **17 serial two-iteration, one-Gaussian cases**, maximum
**23 native children**, **256 MiB**, **12 seconds per child**, **120-second shared
launch/process deadline**, bounded auditing/cleanup and no retry. A fresh parent
serialized-slot grant is required. No grant is inferred from successful offline
audit. The first case would be newly executed under that new grant, not resumed
from or appended to the failed attempt.

Verification only:

```sh
cd /Users/ben/work/lichtfeld-masked-cli-staging/integration-verification-v1
python3 -m unittest -v test_harness test_correction
python3 harness.py verify \
  --prepared /Users/ben/work/lichtfeld-masked-cli-staging/integration-verification-v1/prepared/20260921T060504084846Z-67955765 \
  --request-sha256 1e8b8dfce127d7749764d348e20e162e45a9161eed4f1600722fbaf1ca4294be
```

Only after a new explicit grant for this exact digest:

```sh
python3 harness.py run \
  --prepared /Users/ben/work/lichtfeld-masked-cli-staging/integration-verification-v1/prepared/20260921T060504084846Z-67955765 \
  --request-sha256 1e8b8dfce127d7749764d348e20e162e45a9161eed4f1600722fbaf1ca4294be \
  --mode gpu --execution-authorized
```

## Changed scope

Only this `integration-verification-v1` directory changed:
`artifact_checks.py`, `harness.py`, `test_harness.py`; new `test_correction.py`,
`offline-correction-v2/` (probe, source evidence, diff, logs, audit), the new
prepared directory, `GPU-REQUEST-v2.json`, this handoff, and
`CORRECTION-DELIVERY-SHA256-v2.json`. No numerical bound, native source, frozen
delivery, Studio, shared build or prior attempt was modified.

Public support remains experimental/unsupported; full parity, CUDA checkpoint
transfer and masked continuation remain false. The fixture harness is not
Studio job authorization and does not establish complete training parity.
