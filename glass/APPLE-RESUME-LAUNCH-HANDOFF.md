# Apple resume launch — 2026-09-21

Implemented by the native-parity resume worker on branch `claude/studio-resume`
(checklist items C14/C15). Studio can now **launch** a same-build continuation
of a terminal Apple job as a new linked job, end to end, on top of the
2026-09-21 admission dry run. Everything below was verified with the FAKE-child
suites and with one bounded REAL stop/resume run on this M1 Pro
(`APPLE-RESUME-LAUNCH-EVIDENCE.json`). What is *not* claimed is listed at the
end; in particular `cudaCheckpointTransfer` stays `false`, `productionTraining`
stays `false`, and no artifact descriptor flips `resumeAuthorized` or
`nativeStateValidated`.

## Files

| File | Role |
|---|---|
| `apple-training.mjs` | `resume(id,{totalIterations})` on the job service; `describeResume` unchanged in result; restoration of resumed records; shared `conclude/settle/watchLease` for both run paths. |
| `apple-training-resume-admission.mjs` | `admitAppleResume(trusted,request)` (service-internal) returns `{description, plan, checkpointState, inspectionRequestSha256, sourceRoot, runtimeRoot}`; `describeAppleResumeAdmission` is now `admit(...).description` so the dry run's public result is byte-identical. |
| `apple-training-resume-launch.mjs` (new, pure) | `continuationState`, `appleResumeScopes`, `appleResumeRecord`, `validateAppleResumeRecord`, `verifyResumedReport`, `handleAppleResumeRoute`. No filesystem, process or lease access. |
| `apple-training-resume-launch.test.mjs` (new) | 14 tests: FAKE-child service flows, pure helpers, loopback HTTP route, UI controller. |
| `apple-training-resume-evidence.mjs` (new) | The bounded real stop/resume experiment (A cancel → describe → B resume → C control → compare). |
| `server.mjs` | +3 lines: import and `if(await handleAppleResumeRoute(...))return;` after the cancel route. |
| `apple-training-ui.js` | Controller `describeResume`/`resume`; a `Resume…` dry-run button, total input and `Confirm resume` button shown only for terminal jobs with a verified checkpoint. |
| `APPLE-RESUME-LAUNCH-EVIDENCE.json` | Trimmed summary of the real run (records, hashes, timings, comparison). Raw run directory stays local under `workspace/resume-evidence/`. |

## `resume(id,{totalIterations})` — the transaction

Request shape is exactly the dry run's: `{totalIterations}` absolute, 1..1000.
Boundary refusals are the same (422 shape, 404 unknown, 409 while any job or
admission is active, 409 non-terminal). Sequence, all in one process:

1. **Admission** — identical assembly to `describeResume` (fresh capabilities,
   `--runtime-files-json`, source observation, one CPU-only native inspection,
   `prepareAppleResumePlan`). On refusal the call throws
   `Resume refused (<CODE>): <reason>` with `statusCode 422`, `code` and the
   description on `admission`; nothing was created. The plan, the checkpoint's
   continuation counters (`continuationState`) and the live source/runtime
   capture objects are retained in process only.
2. **Refuse depth recipes** (`UNSUPPORTED_RECIPE`): the plan copies only the
   sensor-depth *manifest*, not the depth frames, so a resumed depth job could
   not be restored by `restore()`'s depth re-authentication. Rather than weaken
   restoration or copy outside the plan, depth continuations are not launched.
3. **Lease** — `acquireAppleTrainingLease({jobsRoot, id: plan.id, purpose:'resume'})`
   for the NEW id; `active` is set so `start()` refuses 409 from here on.
4. **Staging** — `createAppleResumeStager({plan, jobsRoot, originalScopes,
   assertLaunchLease})` where `originalScopes = appleResumeScopes(plan, {jobDir:
   parent, sourceRoot, buildRoot: dirname(binary), runtimeRoot})` registers every
   `plan.originalFiles` entry under its longest matching root exactly once. The
   stager itself creates the new directory exclusively (mode 0700) and the
   0600 copies, revalidates all originals, lists the tree, proves `output`
   absent and calls `validateAppleResumeStaging` with the lease assertion as
   the final synchronous check. On any failure it removes only what it
   created; the service then releases the lease and rethrows (a
   `CLEANUP_REQUIRED` quarantine is surfaced unchanged).
5. **Provenance + record** — only after staging validated the exact tree:
   `source-provenance.json` and `runtime-provenance.json` (the fresh captures
   admission proved identical to the parent's originals by identity) are
   written `wx` 0600, then `job.json` is persisted with `parentId`,
   `resumedFromIteration`, `config`/`budgetMiB` copied from the parent, and
   `resume = appleResumeRecord(plan, {inspectionRequestSha256, stagedFiles})`
   (all ten plan identities, the exact invocation, the staged proofs, honest
   flags). The job is registered and the 250 ms lease watch starts.
6. **Spawn** — `execute(invocation.file, [...invocation.args], {cwd:
   invocation.cwd})`: the same child handling as `run()` (`shell:false`,
   sanitized env, detached group, progress parsing, tail, cancellation with
   SIGINT→SIGKILL escalation, lease-loss stop). No `--seed-ply`, no `--seed`.
7. **Post-run verification** — source and runtime revalidation; every staged
   input revalidated by SHA/stat through `createAppleResumeIO` (a child that
   rewrote its inputs fails); then
   - exit 130: cancellation report + checkpoint proof, iteration must not
     precede the parent checkpoint, `completedIterations` = reached iteration,
     status `cancelled` with a published checkpoint (so it is itself resumable);
   - exit 0: report `datasetId == sha(staged dataset.json)`, PLY/checkpoint
     proofs, `verifyResumedReport(plan, report, checkpointState, gaussians)`
     (status/artifactVerified/fullParity; `iteration == totalIterations`;
     build/dataset identity; `initialGaussians` and strategy continue from the
     checkpoint; **fixed-count: count unchanged from the checkpoint scene count;
     gradient-refine: refinementWindows/totalSplit/totalPruned/topologyChanges
     monotone from the checkpoint totals and the deltas explain the final
     count**), then the existing `verifyCounts` with `initial = checkpoint
     initial_gaussians`, history re-resolution (same dataset root and seed
     hash), report/binary signature checks, publication, quality summary.
8. `settle()` as for `run()`: persist under the held lease, release, clear
   `active`. Lease loss during the run fails the job without publishing.

Artifact descriptors keep `validation:'header-and-sha256'`,
`nativeStateValidated:false`, `resumeAuthorized:false`:

- `nativeStateValidated:false` — the service only proves header + SHA-256 of a
  published checkpoint. The native CPU inspection that *did* validate CRC,
  payload finiteness, Adam moments, strategy state, RNG round-trip, recipe and
  dataset payloads is evidence of the **admission** (its request hash is in
  `resume.inspectionRequestSha256`), not a property the artifact carries.
- `resumeAuthorized:false` — no stored descriptor or record is launch
  authority. Every launch re-admits from scratch in process (the policy refuses
  persisted plans), so nothing on disk is "authorized to resume".

## Restoration of resumed jobs

`restore()` validates `parentId`/`resumedFromIteration`/`resume` through
`validateAppleResumeRecord` (schema, parent ≠ self, counts, ten identities,
staged inventory under the job dir, a same-directory `--resume` invocation
without `--seed-ply`, honest flags) and `completedIterations` bounds. Failure
marks the job `failed` ("Restoration failed: … linkage …") and drops
artifacts. A completed resumed job then passes the existing completion checks
unchanged: the copied `seed.ply` has the checkpoint's `initial_gaussians`, the
copied `prepared/dataset.json` bytes reproduce `datasetId`. Restart-interrupted
resumed jobs are normalized to `cancelled/interrupted` like any other and are
not resumable.

Because the new job directory holds `seed.ply`, `prepared/*`, the provenance
records, its own `output/state.lfapple` and `budgetMiB`, a resumed job is
itself describable and resumable (verified: FAKE grandchild chain; real
`describeResume(B, 8)` eligible).

## HTTP and UI

- `GET /api/lichtfeld/apple/jobs/<id>/resume-admission?totalIterations=N` →
  200 with the dry-run description (a non-numeric value is passed through and
  refused by the service with 422).
- `POST /api/lichtfeld/apple/jobs/<id>/resume`, JSON body exactly
  `{totalIterations}`, 4 KB cap (413 beyond), same same-window guard as
  `apple-train`/`cancel` (403), 202 with the new job view. Errors use the
  server's shared mapping (`statusCode` → status, `{error}` payload; refusal
  codes are in the message).
- UI: for a shown job that is `cancelled`/`experimental-complete` with a
  verified checkpoint, `Resume…` runs the dry run and shows its text;
  `Confirm resume` is enabled only when the shown admission is eligible for
  the same job and the same total currently in the input. The status line of a
  resumed job says `resumed from iteration k of <parent>`.

## Tests

- `node --test apple-training-resume-launch.test.mjs`: **14/14**. FAKE service
  flows: cancelled→resume (exact `--resume` argv, 0600 copies on new inodes,
  byte-identical manifest, provenance identities equal to the parent's, lease
  released, parent untouched, child describable, `list` order); completed→
  extend→grandchild; ineligible (`ITERATION_CONFLICT`, only
  capabilities/inventory/inspect children, no dir/lease); busy lease (409,
  nothing staged, works after release); original changed between admission
  and staging (refused, directory cleaned, no train child); native refusal
  (`NATIVE_REFUSED`, scratch empty); cancellation during a resumed run (409s
  for concurrent resume/describe/start, checkpoint at k+1, resumable again);
  restoration with linkage + tampered record fails closed; restart-interrupted
  resumed job. Pure: scopes (longest root, refusals), `verifyResumedReport`
  fixed/gradient-refine incl. restarts, `continuationState`, record
  round-trip/tampering. Route over a loopback server (200/202/403/404/413/422).
  UI controller with fake fetch.
- `node --test apple-training-resume-admission.test.mjs`: 9/9 unchanged (child
  kinds of the dry run still exactly `capabilities, inventory, inspect`).
- Apple suites together (`apple-training*.test.mjs`): see the ledger line in
  the final report; `npm test` in `glass/` likewise.

## Real bounded stop/resume evidence (acceptance item)

`node apple-training-resume-evidence.mjs --dataset <tank-test/ipad-may27-256-split/dataset>
--iterations 6 --cancel-at 2 --cancel-after-ms 50 --frames 16 --width 256 --seed-points 60000`,
2026-09-21T07:59:50Z, empty private workspace under `workspace/resume-evidence/`,
real binary `8ba461b4…` (SHA-256 `ad5c236f…`), real `prepare_dataset.py`
(`514c6543…`), python `~/.venvs/vggt312a`, budget 256 MiB, fixed-count L1,
seed = 60,000 Gaussians built from the dataset's own `points3D.bin`, 16 of 256
PINHOLE 256×192 frames (1 held out). The dataset was **copied** from the live
app's read-only tank dataset; the live app and its workspace were not touched.
The GPU was checked idle before each of the three native runs and each run
took well under a second of GPU time.

| Step | Result |
|---|---|
| A `start(6)` | cancelled by the service 51 ms after the first reported iteration; native report: checkpoint at **iteration 3**, exit **130**, checkpoint 10,088,193 B `4294837751957c43…`; wall 10.7 s (prep 3.4 s, Vulkan start ≈0.5 s). |
| `describeResume(A,6)` | eligible, completed 3, remaining 3, recipe l1/fixed-count; native inspection complete, `gpuInitialized:false`, request `57a7a108…`; 3.76 s. |
| B `resume(A,6)` | new job `apple-cdd1f104…`, `resumedFromIteration 3`, launch call 7.87 s (admission 3.8 s + staging of 35 files incl. the 10 MB checkpoint + provenance); `resume-input/state.lfapple` SHA == A's checkpoint SHA; child `--resume … --iterations 6 --budget-mib 256 …`, no `--seed-ply`; **experimental-complete, exit 0**, `completedIterations 6`, 60,000 → 60,000 Gaussians, `initialGaussians 60000`, native `seconds 0.272`; wall 4.1 s. |
| C `start(6)` uninterrupted | experimental-complete, exit 0, native `seconds 0.364`, same peak buffer 110,607,744 B. |
| `describeResume(B,8)` | eligible (completed 6, remaining 2): the resumed job is itself resumable. 2.8 s. |

B versus C (both at iteration 6, same seed, same build, same dataset):

- `trained.ply` and `state.lfapple` are **not** bitwise identical (as expected:
  unordered raster-backward accumulation).
- Per-array comparison of the 18 fp32 arrays (scene + Adam m/v): 3 identical
  (the empty `shN` triplet); `scene.xyz` 179,989/180,000 values identical,
  max |Δ| 9.5e-7; `scene.sh0` max |Δ| 1.2e-7; `scene.scaling` max |Δ| 5.7e-6;
  `scene.rotation` 202,595/240,000 identical, **max |Δ| 1.5e-4** (mean
  1.6e-8); `scene.opacity` max |Δ| 4.8e-7; Adam moments max |Δ| ≤ 3.6e-11
  (m) and ≤ 2.2e-16 (v). Full table in the evidence JSON.
- Held-out frame after training: PSNR 5.267701 dB for both (Δ < 1e-6 dB),
  SSIM 0.0593942 vs 0.0593941 (Δ 6e-8). B's `heldoutBefore` is measured at the
  resumed checkpoint state (5.2255 dB), C's at the seed (5.1876 dB), so only
  `heldoutAfter` is comparable.
- The final `mt19937_64` state text of B equals C's: the RNG stream continued
  exactly through the checkpoint.

These numbers are one run on one tiny scene; they show continuation works and
what "not bitwise identical" means on this build. They are not a statistical
qualification.

## Not claimed / still open

- **CUDA checkpoint transfer**: `cudaCheckpointTransfer:false`; the resumed
  checkpoint is Apple `LFVKCP01` state only. **Production training**:
  `productionTraining:false`, `fullTrainingParity:false`, `experimental:true`.
- Depth (`depth_weight>0`) continuations are refused at launch
  (`UNSUPPORTED_RECIPE`) until the staged copy set carries the sensor-depth
  frames or restoration learns to re-authenticate against the parent.
- Gradient-refine continuation was verified against the pure accounting helper
  and the FAKE suites (fixed-count v1 checkpoints); no real v2 stop/resume run
  was made in this slice.
- Legacy jobs (no original budget/runtime/source records) still refuse; none
  are adopted.
- The launch lease is cooperative job-root exclusion, not hostile-writer or
  GPU-wide protection; runtime observations still exclude loaded-library
  bytes, driver and OS identity.
- The progress iteration shown during a resumed run comes from the trainer's
  unflushed stdout; on tiny runs it can jump. The persisted counts come from
  the native reports, not from progress lines.
- The live app at `/Users/ben/work/splat-glass-mockup` (:8798) was **not**
  modified, started, stopped or signalled by this worker; no server instance
  was started for this slice (the route is covered by the loopback test and
  the evidence script drives the service directly).
