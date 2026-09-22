# Apple Studio — C15 capabilities

Studio-side surface for the Apple-GPU LichtFeld training-parity program,
checklist **C15**: capability advertisement, live training snapshots, persistent
worker-resume controls, and memory-failure handling. Everything here composes
the already-landed hardened core in `apple-training.mjs` and its resume
admission/launch modules; none of it changes those invariants. All four modules
are Studio-facing adapters with their own tests on temp fixtures.

Branch: `claude/studio-c15` (off `codex/studio-apple-handoff-20260921`). Not
pushed; no live deploy; the live workspace and port 8798 are untouched.

## What C15 is NOT

- **Not** real end-to-end CUDA↔Mac continuation. Resume here is the **read-only
  admission dry run** plus the operator controls around it. Every answer carries
  `cudaCheckpointTransfer:false`, `fullTrainingParity:false`,
  `productionTraining:false`, and `launchGatedOn:'C14-cuda-reference-build'`.
  Actual staging + launch of a resumed run is **C14**, gated on the CUDA
  reference build.
- **Not** a GPU/quality claim. Snapshots and advertisements are orchestration
  metadata, not evidence of trained quality.
- **Not** a budget predictor. The native trainer remains the authority on the
  owned-buffer budget; Studio only classifies the refusal it actually emitted.

## 1. Capability advertisement — `apple-capability-advertisement.mjs`

`createAppleCapabilityAdvertisement({capabilities, fallbackPath})` → `advertise()`.

- Reads the **real** capabilities from `appleTraining.capabilities()`, which
  parses the native `lichtfeld_mac_train --capabilities` JSON from the configured
  binary. Nothing is hardcoded.
- Normalizes into a UI-facing shape: `supported.{strategies, losses, rasterizers,
  optimizers, regularizers, checkpointFormats}`, `unsupported[]`, `flags`,
  `metricDepthLoss`, `checkpointInspection`, `runtimeFileInventory`,
  `maxRefinementGaussians`, `budget`. `optimizers` is absent in the current
  pinned build, so it surfaces as `[]` (never invented); it will appear once the
  binary emits it and the normalizer's field list is extended.
- When the binary is unavailable (non-Mac, missing build, a live reservation),
  falls back to the **documented static copy** `apple-capabilities-fallback.json`
  (captured from the pinned binary) with `source:'documented-fallback'`,
  `stale:true`, and the `reason`. `source:'none'` when even that is missing.

**Route:** `GET /api/lichtfeld/apple/advertisement`.
(The pre-existing `GET /api/lichtfeld/apple` still returns the raw merged caps.)

**Regenerate the fallback** when the pinned binary changes:
`lichtfeld_mac_train --capabilities` → `apple-capabilities-fallback.json`
(add the `documentedFrom` provenance block). Do not hand-edit capability sets.

**Tests** (`apple-capability-advertisement.test.mjs`): the advertised sets equal
the binary's `--capabilities` output (fake spawn emitting the pinned JSON, plus a
LIVE test that runs the actual local binary when present); documented-fallback
path; `source:'none'`; and a drift guard binding the committed fallback to the
pinned contract.

## 2. Live training snapshots — `apple-training-snapshot.mjs`

`createAppleTrainingSnapshots({workRoot, getJob})` → `capture(id)`, `list(id)`,
`latest(id)`; plus pure `buildSnapshot(view)` and `redactText(str)`.

- Captures the live `get(id)` view (status, progress `{iteration,total,loss,
  gaussians}`, config, tail, and — only after verification — artifacts) into a
  **shareable** `apple-training-snapshot-v1`.
- Applies the same credential/path stripping philosophy as
  `workspace-state.shareWorkspaceDocument`: absolute host paths collapse to
  `‹path›/<basename>`, credential tokens → `‹redacted›`, and artifact objects
  keep only `{url, sha256, bytes, verified, ...}` — **never** `.path`. sha256
  identities are preserved (they are public).
- Persisted to `workRoot/apple-training-snapshots/<jobId>/<ts>-<iter>.json` as a
  bounded ring (20), dedup'd so repeated polling of a quiescent job does not
  grow the store. `latest(id)` captures a fresh one first, so a running job's
  latest is always current — that is the "stream": poll `latest`.

**Routes:**
- `GET  /api/lichtfeld/apple/jobs/:id/snapshots` → list
- `GET  /api/lichtfeld/apple/jobs/:id/snapshots/latest` → newest snapshot
- `POST /api/lichtfeld/apple/jobs/:id/snapshot` → capture (Studio-window guarded)

**Tests** (`apple-training-snapshot.test.mjs`): `redactText`; `buildSnapshot`
shareability (no absolute path anywhere, `.path` stripped); store persistence +
dedup + latest; id validation / unknown-job propagation; and an integration that
snapshots a genuine fake-run job directory and proves the private job dir never
appears in the shared snapshot.

## 3. Persistent worker-resume controls — `apple-training-resume-controls.mjs`

`createAppleResumeControls({appleTraining})` → `resumable(runId)`,
`previewResume(id, {totalIterations})`.

- `resumable(runId)` lists the **terminal** jobs (`cancelled` /
  `experimental-complete`) that carry a **verified published checkpoint** — the
  runs a resume can be re-offered for. Each entry is `resumeAuthorized:false`,
  `resumeOfferable:true` (a downloadable checkpoint never authorizes
  continuation on its own).
- `previewResume` runs `appleTraining.describeResume` (the landed read-only
  admission dry run) and passes the answer through **verbatim**, keeping the
  policy's stable refusal codes: `ITERATION_CONFLICT`, `INCOMPATIBLE_BUILD`
  (incl. a build advertising CUDA checkpoint transfer, or a missing original
  budget), `INCOMPATIBLE_DATASET` (depth continuation without its registered
  targets), `FOREIGN_SOURCE`, `FOREIGN_CHECKPOINT` (a CUDA `.resume` container),
  `NATIVE_REFUSED`, `STALE_JOB`, ... It never stages, launches, records a job,
  takes the launch lease, or relabels a code.

**Persistence / restart re-offer:** stopping a running job is the existing
`cancel()` (native exit 130 publishes a verified checkpoint). Persistence and
restart re-offer are the existing `job.json` record layer: `restore()` rebuilds
the terminal jobs (and re-verifies their checkpoints) on startup, so after a
server restart `resumable()` re-lists them and `previewResume` re-admits them.

**Routes:**
- `GET  /api/lichtfeld/runs/:runId/apple-resumable` → resumable jobs
- `POST /api/lichtfeld/apple/jobs/:id/resume-preview` → admission (guarded)

**Tests** (`apple-training-resume-controls.test.mjs`): pass-through of every
stable code (incl. depth `INCOMPATIBLE_DATASET`) without relabeling; 404/409/422
propagation; and the full **stop → persist → (simulated restart) → re-offer →
resume-preview** path end to end on a temp workspace (start, cancel to a verified
checkpoint, dispose, re-open a fresh service, `resumable` re-lists it,
`previewResume` toward a larger total is eligible, a non-extending total refuses
`ITERATION_CONFLICT`); plus a CUDA-checkpoint-transfer build refusing
`INCOMPATIBLE_BUILD`.

## 4. Memory-failure handling — `apple-training-budget.mjs`

`createAppleTrainingBudget({workRoot})` → `classifyBudgetRefusal(view)`,
`classifyAndRecord(view)`, `recordExhaustion(view, c)`, `list()`.

- The native trainer refuses a run that would exceed the owned-buffer budget
  (24 GiB default). Its top-level catch prints to stderr
  `{"status":"failed","message":"Vulkan allocation exceeds the configured GPU
  buffer budget"}` (or the device storage-buffer range-limit variant) and exits
  code 2 — otherwise surfaced as the generic `Native training exited 2`.
- `classifyBudgetRefusal` parses the job tail for that native failure line and,
  only when the message matches the budget signature, returns a **first-class**
  `buffer-budget-exceeded` state: `actionable:true`, `reachedBudgetMiB`, the
  redacted `message`, and **retry remedies** the operator can act on — lower the
  Gaussian cap (`maxGaussians` for gradient-refine, else re-seed sparser), lower
  iterations, and either raise the trusted `budgetMiB` (operator-only, up to
  24 GiB) or reduce prepared input size when already at the max.
- `recordExhaustion` persists to `workRoot/apple-training-exhaustions.json`
  (`apple-training-exhaustions-v1`), idempotent by `jobId`, bounded to 50, with
  paths/credentials redacted.

**Routes:** the exhaustion is attached to the job view —
`GET /api/lichtfeld/apple/jobs/:id` returns `{...job, budgetExhaustion}` when the
failure is a budget refusal (and records it) — and `GET
/api/lichtfeld/apple/exhaustions` lists the recorded exhaustions.

**Tests** (`apple-training-budget.test.mjs`): classification of the simulated
native refusal payload (both message variants) with correct remedies; the
below-max budget-raise remedy; non-budget failures and successful jobs classify
to `null`; idempotent persistence + newest-first `list()` across a reload; and
message path/credential redaction.

## Files

| File | Role |
| --- | --- |
| `apple-capability-advertisement.mjs` | C15.1 module |
| `apple-capabilities-fallback.json` | documented static capability copy |
| `apple-training-snapshot.mjs` | C15.2 module |
| `apple-training-resume-controls.mjs` | C15.3 module |
| `apple-training-budget.mjs` | C15.4 module |
| `apple-*-c15*.test.mjs` (4 files) | tests, all on temp fixtures |
| `server.mjs` | routes wired (imports, instantiation, 7 routes, job-view budget attach) |

## Verification

`cd glass && npm test` → **1496 pass / 0 fail / 6 skipped** (1502 total). The 6
skips are pre-existing LIVE/real-capture fixtures unrelated to C15. The new
suites contribute 22 passing tests, including a LIVE check that the advertised
capability set equals the actual local `lichtfeld_mac_train --capabilities`. No
test imports `server.mjs`, so the live port 8798 is never bound.
