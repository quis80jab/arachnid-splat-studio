# Apple resume admission dry run — 2026-09-21

Implemented by the continuation coordinator in `apple-training-resume-admission.mjs`,
wired as `describeResume(id,{totalIterations})` on the object returned by
`createAppleTraining`. It is the first production reference to the pure resume
policy, the IO adapter and the CPU-only native inspector. **Studio resume stays
disabled**: no HTTP route, no staging, no copies, no `--resume` spawn, no new
job record, no launch lease, and no capability or artifact flag changed.

## What the dry run does

For one terminal job (`cancelled` with a published checkpoint, or
`experimental-complete`), while no job is active and no other description is
running, the service:

1. Revalidates the job's published artifacts (`get`), probes `--capabilities`,
   observes `--runtime-files-json` through `captureAppleTrainingRuntime`, and
   re-resolves the history registry's approval of the run (`validatedTraining`).
2. Reads, through `createAppleResumeIO` over the job directory with expected
   identities from the registry, the persisted `job.json` (bound field-by-field
   to the live registry), `output/report.json`, `seed.ply`, the published
   checkpoint, `prepared/dataset.json`, the optional `trained.ply`, sensor-depth
   manifest, and the original `source-provenance.json` /
   `runtime-provenance.json` records.
3. Re-observes the original dataset with `captureAppleTrainingSource` (fresh
   identity versus the original record's identity).
4. Runs one CPU-only native inspection with `createAppleResumeInspector`
   (scratch root `<jobsRoot>/.resume-inspection`, mode 0700, created lazily;
   the inspector removes its own request directory).
5. Allocates a candidate job id and proves its absence, assembles the policy's
   trusted snapshot, and calls `prepareAppleResumePlan`. The plan is discarded:
   the result reports `eligible`, the policy `code`/`reason` on refusal, the
   completed/remaining iterations, recipe summary and identity digests, and
   always `resumeAuthorized:false`, `readyToLaunch:false`, `staged:false`,
   `launched:false`.

Refusals from the policy, the IO adapter or the inspector are returned as
`{eligible:false, code, reason}`; other errors propagate. Service-boundary
refusals (unknown job 404, active job or concurrent description 409, request
shape 422) are thrown as before.

## Decisions the parent should know

- **Original budget.** `start()` now persists `budgetMiB` in the job record and
  restoration accepts it only when it is an integer in 64..24576. Records
  without it (every job created before this change) refuse with
  `INCOMPATIBLE_BUILD` ("resource budget attestation missing"); the configured
  budget is never substituted.
- **Runtime identity shape.** The policy compares one single-root ≤256-file
  inventory. The saved `apple-training-runtime-v1` record is a composite over
  executable, renderer, training and startup-library roots. `runtimeSingleRoot`
  derives the policy view from the **renderer and training shader
  inventories only** (their longest common directory; the executable is bound
  separately through `build.file` versus `parent.binarySha256`, which comes
  from the original record's executable inventory). Before that view is used,
  the fresh composite `identity` must equal the original record's `identity`,
  so startup libraries are still enforced. Records without a runtime
  observation refuse with `INCOMPATIBLE_BUILD`.
- **Source authorization** is `approvedSource.root === original record root`
  where `approvedSource` comes from the history registry now; records without
  a source observation refuse with `FOREIGN_SOURCE`.
- The dry run does not take the launch lease: it writes nothing under any job
  directory and every read is race-checked by the IO adapter. A cooperating
  trainer in another process is therefore not blocked by a description.

## Verification

`node --test apple-training-resume-admission.test.mjs`: 9/9, all children
FAKE (capabilities, inventory, prep, train, and a mock `--inspect-resume-json`
that echoes the request and hashes the synthetic checkpoint it is given). The
synthetic checkpoint writer is independent of the policy helpers. Covered:
completed and cancelled eligibility with no directory/lease/flag change and
the exact child kinds `capabilities, inventory, inspect`; `ITERATION_CONFLICT`;
legacy job without runtime observation; record without budget after
restoration; native refusal (`NATIVE_REFUSED`) with scratch left empty;
changed source (`FOREIGN_SOURCE`); request/404/409 boundaries; the
single-root helper. Existing suites: see the ledger entry for the full-suite
count after this change.

No native inspection of a real Studio checkpoint was run by this slice; the
real binary's `--inspect-resume-json` was exercised separately on a genuine
masked-CLI checkpoint (see the masked boundary staging findings).

## Live directory

The live UI at `/Users/ben/work/splat-glass-mockup` was **not** modified. The
tracked `glass/` source is ahead of it by `apple-training.mjs`,
`apple-training-resume-admission.mjs`, its test and this file. Copy them under
an idle check before any refresh; do not edit the live copy independently.

## Launch landed (2026-09-21, later the same day)

`resume(id,{totalIterations})`, the `POST …/resume` / `GET …/resume-admission`
routes, the UI affordance and one bounded real stop/resume run are described in
`APPLE-RESUME-LAUNCH-HANDOFF.md` (evidence: `APPLE-RESUME-LAUNCH-EVIDENCE.json`).
The dry run's public result is unchanged; internally it is
`admitAppleResume(...).description`, and the launcher retains that call's plan
in process. The section below records what this admission slice left open at
the time; the launch handoff states what is now verified and what is still not
claimed (CUDA checkpoint transfer false, production training false, depth
continuations refused, no legacy adoption).

## Still required before Studio resume can be enabled (as of the admission slice)

Staging through `createAppleResumeStager` under a held lease, the exact spawn
of `plan.invocation`, post-run verification/publication for a resumed job
(`verifyCounts` assumes `--seed-ply`), an HTTP route with the same
`{totalIterations}` request shape, a bounded same-build stop/resume comparison
on Apple hardware, and the parent's decision on whether legacy jobs are ever
adopted (this slice adopts none).
