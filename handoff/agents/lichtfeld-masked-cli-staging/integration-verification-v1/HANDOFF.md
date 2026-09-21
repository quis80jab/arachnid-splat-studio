# Native masked CLI integration verification v1

Prepared and CPU-exercised. **GPU request is sealed, not executed and not granted.**
Only this new `integration-verification-v1` subdirectory changed. The preceding
32-entry frozen delivery still matches its manifest. No fork/source/build/Studio
edits, native build, remote execution, or GPU work occurred in this task.

## Actual CPU result

Final current-source run:
`runs/cpu-ea1ec433bd404c7f85f1a489a6166180/summary.json`.

- All **32 native refusal cases passed**, with invalid `VK_ICD_FILENAMES` and
  `VK_DRIVER_FILES`, a specific expected JSON error, exit 2, empty stdout,
  absent output directory, no `.part` artifacts and no device/Session log.
- **34 native processes**: capabilities, runtime inventory, 32 refusals.
- Every owned leader reaped and every owned group gone:
  `runs/cpu-ea1ec433bd404c7f85f1a489a6166180/RELEASE.json`.
- All prepared bytes/link declarations were unchanged. No checkpoint or PLY was
  produced. Native GPU execution and training were false.
- **119 runtime file hashes** were captured/revalidated: executable, declared
  shaders and five non-system startup library files. Startup observations had
  489 images; this does not hash system shared-cache images or loaded pages.
- **22 offline unittest methods passed**, including every truncation of an
  independently authored checkpoint byte fixture, malformed headers/tables/CRC,
  nonfinite state, exact PLY schema, false feature claims, no-update rejection,
  PLY/state disagreement, recipe mismatch, real tiny Python process timeout/
  output-limit cleanup, invalid UTF8 cleanup, path/link refusal, and no execution
  from an unbound/unapproved request. See `offline-tests/results-final-4.log`.

The first native attempt stopped at our harness's initial 256-image observation
limit. The actual native API permits 512; this build reports 489. Both children
were reaped, and no refusal/training case ran in that attempt. It remains intact
at `runs/cpu-fcdd8b6ea4bc4043b4e464f94d967208`, with its original prepared request.
The corrected limit has a 512/513 regression. A later passing CPU run was retained
before final UTF8/ownership/auditor hardening; the final current-source run above
is the delivery evidence. No native binary or acceptance semantics were changed.

“No Session” evidence is the inspected ordering of specific guards plus invalid
ICD, absence of device logs/training events and absent outputs. The native binary
has no allocation-trace hook for directly counting Session construction. The
harness does not invent that instrumentation. A generic Vulkan-loader failure
cannot satisfy a semantic-refusal case.

## Exact binary and GPU request

Binary: `/Users/ben/work/lichtfeld-local-build/training/lichtfeld_mac_train`

- Build identity: `8ba461b44c524b1d20c2b5029948a1e36da5d8d83b566b9d36aedd6552f54b61`
- File bytes: 1,814,176
- File SHA256: `ad5c236f6ab71dd805735672f0ce550334dbe39ab2f20349f9462f1540ced64d`

Sealed directory:
`prepared/20260921T054313720706Z-73e1c75f`

Request SHA256:
`e20d0af001906dec967673f95a1336cdc8a2b881e7c3485dc359c11502a53481`

`GPU-REQUEST.json` is the readable plan. The authoritative request binds exact
source bytes (also copied into its `source/` directory), binary/build identity,
all input files/link declarations, limits, workload and runtime evidence from
the final real CPU run. `verify_prepared` passes. No GPU execution occurred.

## Bounded GPU plan requiring a separate grant

- **17 serial native CLI training jobs**, **2 iterations each**, **34 total
  iterations**, one Gaussian. No other strategies, jobs or workloads.
- One training frame 17x15, one holdout frame 13x19. Real holdout evaluation
  before/after training exercises resizing between shapes; it is not a claim
  that multiple training cameras were sampled.
- Five modes x both target dtypes: None, Segment, Ignore, SegmentAndIgnore,
  AlphaConsistent; exact Float32 and raw UInt8 RGB; Float32, bool8 and UInt8
  mask routes; lambda 0/.2/1 across that matrix; real explicit ROI and optional
  ROI absence; nonblack constant background. This is targeted coverage, not a
  complete Cartesian product of modes/dtypes/lambda/ROI/backgrounds.
- Two distinct RGB targets with zero ROI must leave all six raw parameter groups
  and Adam moments unchanged, with zero loss and matching consumed RNG state.
- Zero-alpha and zero-opacity auxiliary controls must match the explicit
  None+ones-ROI control's full raw scene/moment bytes and RNG state. These are
  **actual prepared ROI/mask fixtures**, not inferred replacements for the
  unmasked route. No equivalence with the unmasked SSIM border route is claimed.
- Three separate unmasked controls: L1, L2, L1-SSIM. They must keep recipe version
  2 without masked fields, original report/progress meanings and real updates.
- Maximum **23 native processes**: 2 CPU discovery, 17 training, 4 CPU-only
  post-checkpoint inspections/refusals under invalid ICD.
- **256 MiB GPU buffer budget per job**; **12 seconds per child**, **120-second
  shared launch/process deadline**, no retry. Cleanup may take up to 2.4 seconds
  afterward; bounded file hashing/auditing is CPU work outside GPU timing. This
  is a process-wall deadline, not CUDA/Metal-event device timing.
- stdout/stderr each bounded at 256 KiB. Per artifact 4 MiB, per case output tree
  8 MiB. Prepared input files total <=4 MiB. Runtime reads bounded by native
  per-file sizes and a 640 MiB aggregate cap.

Each training job must produce exactly capabilities.json, report.json,
state.lfapple and trained.ply. The auditors require correct CRC/section bounds,
finite arrays and nonnegative second moments, fixed-count state, expected
iteration, exact complete recipe/build/dataset identity, finite holdout metrics,
parameter changes plus nonzero SH moments, and **bitwise PLY/checkpoint raw
parameter agreement**. The checkpoint decoder is deliberately restricted to the
exact tiny fixed-count degree-zero v1 artifact format read from checkpoint.cpp;
it is neither a generic resume reader nor CUDA checkpoint support.

Loss decrease is recorded as a diagnostic, not an invented numerical acceptance
bound. Nonzero controlled jobs must actually change SH parameters/moments; exit
0 or `artifactVerified:true` alone cannot pass. Zero-weight jobs must genuinely
leave scene/moments unchanged. Native output and intermediate evidence persist
on failure. Stop on the first failed process or audit; do not call an incomplete
matrix a pass and do not automatically retry.

Post-GPU checks use **genuine artifacts from that future run**, not the authored
CPU placeholder: masked inspection with flags refuses; masked dataset without
flags refuses; unmasked inspection succeeds with all eight native checks,
`gpuInitialized:false` and exact executable/dataset/header/metadata/RNG/recipe
proofs; a wrong expected recipe refuses. They never launch continuation.

Public claims must remain experimental, masks unsupported, full parity false,
CUDA checkpoint transfer false and masked continuation false. Any change to those
claims fails this request. No renderer/CUDA/full trainer parity is inferred.

## Commands

These first commands do not start native code:

```sh
cd /Users/ben/work/lichtfeld-masked-cli-staging/integration-verification-v1
python3 -m unittest -v test_harness
python3 harness.py verify \
  --prepared /Users/ben/work/lichtfeld-masked-cli-staging/integration-verification-v1/prepared/20260921T054313720706Z-73e1c75f \
  --request-sha256 e20d0af001906dec967673f95a1336cdc8a2b881e7c3485dc359c11502a53481
```

**Only after a separate explicit serialized GPU grant for this exact digest:**

```sh
python3 harness.py run \
  --prepared /Users/ben/work/lichtfeld-masked-cli-staging/integration-verification-v1/prepared/20260921T054313720706Z-73e1c75f \
  --request-sha256 e20d0af001906dec967673f95a1336cdc8a2b881e7c3485dc359c11502a53481 \
  --mode gpu --execution-authorized
```

`--execution-authorized` is an explicit operator acknowledgment, not an authority
minted by the harness or an assertion that a server launch lock is held. Parent
retains serialized GPU ownership/admission. No run has an automatic retry.

## Files and remaining boundaries

- `harness.py`: authored fixtures, sealing/verification, bounded owned process
  groups, real native execution and runtime/input proof revalidation.
- `artifact_checks.py`: bounded source-derived checkpoint, PLY, recipe, report,
  state/moment and feature-claim auditors.
- `test_harness.py`: CPU-only synthetic/process tests. Its synthetic artifacts
  and fake reports are explicitly not real CUDA or native-training evidence.
- `GPU-REQUEST.json`, `SOURCE-TRACE.json`, `SCOPE.md`, this handoff.
- `prepared/`: immutable requests, exact source snapshots and authored inputs.
- `runs/`: actual CPU native outputs, owned-child termination, summaries and
  runtime evidence. A future GPU run will use a fresh private directory here.
- `offline-tests/`: retained test logs; no native training artifacts.
- `DELIVERY-SHA256.json`: final harness delivery inventory.

The runner spawns only the attested parent-supplied native binary, shell:false,
with a new owned process group. It checks executable identity between children
and byte hashes before/after execution. Every child termination result is saved
before output/artifact audit. Unknown ownership never becomes a vacuous slot
release. Cancellation, deadlines or output limits stop the workload and signal
only the owned process group; leader reaping alone is not group-termination
proof. No broad process scans/kills, downloads or repairs are performed.

No files are installed, no completed jobs are reused or modified, and all run
outputs are new operation-owned directories. Test-case symlinks/hardlinks are
confined to deliberately refused owned fixture entries. Native IO is expected
to reject them. No network or user-record access is involved.

Runtime observations do not establish loaded-page equality, OS/driver identity,
late-loaded dependencies or exclusive writer exclusion. The explicit ICD-related
GPU environment values are bound and must match when executing. The native
Session retains its Apple-vendor guard. Hardware identity is reported by native
artifacts, not asserted by this unexecuted request.

Parent integration exercise is the next step. No additional feature work is
started while this request awaits its separate execution grant.
