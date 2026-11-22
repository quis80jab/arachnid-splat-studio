# Continue ARACHNID Studio and Apple GPU training

> **Latest Studio state (2026-11-22):** see `glass/STUDIO-HANDOFF-2026-11-22.md` for the Studio page, SLAM, depth models, Run on max, wag5a3 and the online relay. This file still covers the Apple-GPU parity programme.

Prepared **2026-09-21** at Ben's request: “create a handoff that i can give to an
agent to continue, push everything.” This is a preservation checkpoint, **not a
full-parity release**. Begin here instead of reconstructing the task from the
August design corpus or old completion notifications.

## Continuation record — 2026-09-21 (coordinator, after the freeze)

A Claude Code session took ownership on 2026-09-21 after the idle checks
below and completed both "next concrete work" diagnostics without changing
any central source, test, tolerance, CLI, executable or live server file. The
Codex heartbeat stays **PAUSED** (not owned by this session). Full write-ups:
`handoff/agents/lichtfeld-normal-accumulation-model-staging/FINDINGS-20260921.md`
and `handoff/agents/lichtfeld-masked-boundary-staging/FINDINGS-20260921.md`
(local roots under `/Users/ben/work/` with the same names; the compiled
diagnostic and the 1.9 MB `runs.json` stay local, see each
`ARCHIVE-MANIFEST.json`). Native ledger: `docs/MAC-PARITY-LOOP.md` entry
"continuation after the freeze".

- **Normal consistency / CUDA accumulation:** a CPU-only audit against the
  pinned kernel's launch geometry shows every sampled failing CUDA word is
  reproduced exactly by a warp interleaving respecting per-warp program order
  (14/14 runs; one warp order fits all ten 12×11 runs). For the failing depth
  rows the reachable-value span is 6–31× the frozen bound and only CUDA's own
  arrival order is inside it, so no deterministic Apple order can pass them;
  all 1,048 remaining failures are that population. Not a scheduler proof; a
  fitted order is not a production patch. Next: one sealed RTX 2080 request
  capturing all contributing terms of the 17 failing receivers × 32 tiny cases,
  then **Ben's decision** on the gate (keep failing-but-explained, split into
  term parity + reachability, or fit the order — the last is discouraged).
- **Masked CLI / zero-weight equivalence:** the proposed same-resident-state
  boundary diagnostic was implemented and run (bounded, 0.31 s GPU). None,
  AlphaConsistent(0) and Segment(0) are bit-identical in scalar and all 1,020
  gradient words across routes and repeats; three backward calls with one
  fixed adjoint differ at ≤3.5e-9 in xy/cov/xyz/rotation. The failed matrix is
  explained by unordered raster-backward accumulation; no route defect; the
  exact cross-process moment gate is misplaced. Next: re-cut that harness
  control as a loss-boundary check; run the four skipped inspection checks on
  the existing genuine artifacts (CPU only).
- **Toolchain gotcha:** `/Users/ben/opt/anaconda3/bin/ld` shadows the system
  linker for Homebrew `clang++` on this PATH (`-ld_classic` rejected, MacOSX26
  `.tbd` unreadable); `-fuse-ld=/usr/bin/ld` works. Check PATH before any
  native rebuild.
- **Masked CLI, the four skipped post-GPU inspection checks:** executed CPU-only
  on the genuine artifacts with the unchanged binary (`inspection-v1/` in the
  masked-boundary staging): two masked refusals, one complete audited real
  inspection, one recipe-mismatch refusal, 4/4.
- **Studio resume admission (item 1 of "Other unfinished work"):** a read-only
  admission DRY RUN now exists in `glass/` (`apple-training-resume-admission.mjs`,
  `describeResume(id,{totalIterations})`, `APPLE-RESUME-ADMISSION-HANDOFF.md`),
  the first production use of the policy/IO/inspector modules. `start()` now
  persists `budgetMiB`. It stages nothing, spawns no training, adds no HTTP
  route and flips no flag; legacy jobs refuse with stable codes. **The live
  directory was not touched**: `glass/` is ahead of `/Users/ben/work/splat-glass-mockup`
  by `apple-training.mjs`, the new module, its test and the handoff note;
  copy them under an idle check before any refresh.
- **Accumulation capture plan:** `capture-plan-v1.json` in the accumulation
  staging enumerates the complete-term capture (1,557 cases, ≈3,340 launches
  per repeat); it exceeds the v4 256-case bound, so it is seven requests or a
  reviewed bound change. Not sealed, not executed.

### Later the same day — CUDA checklist items closed (coordinator)

Native branch `codex/apple-training-handoff-20260921` is now at `e169e7bf`
(pushed to `arachnid`); ledger entries in `docs/MAC-PARITY-LOOP.md`.

- **Root cause found for the exact-word gaps:** the pinned CUDA reference is
  built with `--use_fast_math`, so every `/` is `div.approx.ftz.f32` =
  `mul·rcp.approx` (hardware MUFU.RCP), `sqrt.approx`, FTZ, and ptxas FMA
  contraction. The full sm_75 reciprocal and sqrt tables were measured on
  the RTX 2080 through the frozen NVRTC worker (32 MiB each, SHA-pinned,
  local under `lichtfeld-local-build/training-evidence/sm75-fast-math/`).
- **SH q16 gates closed (C07):** `sh_value_encode_sm75` binds the reciprocal
  table; both strict SH CTest gates pass 0/793,413 and 0/442,688 on the
  separate `-sh` build root (56/59). Write-up:
  `handoff/agents/lichtfeld-sh-rounding-staging/FINDINGS-20260921.md`.
- **Complete-term accumulation capture (C10):** 16 sealed chunks; all 1,014
  failing depth words reachable from bit-identical terms, 64/64 runs
  satisfiable, warp order class `[1,0,2,3]` fits all 58 four-warp runs
  (`handoff/agents/lichtfeld-normal-accumulation-model-staging/capture-v5/`).
- **Fast-math-faithful DepthConsistency/PriorDepth merged (`61bf3b52`):**
  `*_sm75` shader variants follow the captured PTX with the measured tables;
  `mac_normal_consistency_cuda` **5,328 → 1,048** failures, normal/loss/
  diagnostic words → 0, every remaining word an `atomicAdd`-order effect
  (0 unexplained). CTest 56/61 on the `-fm` root; new `_precise` entries keep
  the IEEE baseline visible. Contraction rule fitted, not SASS-proven.
  Evidence: `handoff/agents/lichtfeld-fastmath-normal-staging/`.
- **Masked CLI (C09) qualified under a re-cut control:** harness v2 run
  `gpu-d04b9ddb…` passed, 18/18 processes, 17 audited checkpoints, 4/4
  post-GPU inspections (`handoff/agents/lichtfeld-masked-boundary-staging/`).
- **Still Ben's decisions:** how the DepthConsistency gate treats
  schedule-dependent words; promoting the `-sh`/`-fm` builds over the pinned
  executable; merging `claude/studio-integration` into this branch.

## Studio feature team — 2026-09-21 (coordinator record)

Ben asked for five Studio features by a team of agents. Six workers ran in
their own git worktrees with disjoint file ownership; the coordinator merged
them on `claude/studio-integration` (worker branches `claude/studio-rfdetr`,
`-slam`, `-wizard`, `-thumbs`, `-thermal`, `-resume` are pushed unmerged for
review). Integrated suite: **1,556 pass, 0 fail, 6 fixture skips** with the
real `scan-mobile.bag` present; Python adapters **124 passed** in both the
`crackseg` and the new `rfdetr` venv. A merged-server smoke on a spare port
returned every route and a real S3 thumbnail before deployment.

| Feature | Result | Doc |
| --- | --- | --- |
| NN model upload: `.pth` (RF-DETR) | `checkpoint_best_total.pth` (RF-DETR Seg2XLarge, rfdetr 1.10.1, classes bolt/rivet/screw) probes and runs; new `~/.venvs/rfdetr`; strict `weights_only` loading, 601/601 tensors; CLI verified on real rig frames (MPS 6.9 s incl. load). Detection/keypoint variants and CUDA unverified. | `glass/MODEL-ADAPTERS.md` |
| SLAM bag accumulation | Root causes: the rail never accumulated (replace-only render) and iPad bags' 21:1 depth/pose decimation was refused. New `native-timestamp` pairing with physical-adjacency proof; voxel-budgeted accumulator with Accumulate/Pause/Clear; iPad `scan-mobile.bag` 105/105 posed frames, 336,588 pts. Rig/drone D455 bags have no pose stream and are refused honestly. | `glass/SLAM-ACCUMULATION.md` |
| Custom node wizard | 5-step wizard, Python-adapter/ONNX/"Draft with Claude" (server-side, needs `ANTHROPIC_API_KEY`, unexercised), bounded dry run, persisted types, instances run through the model-node service; real "Invert RGB" node verified end to end on the tank MCAP and woven. | `glass/CUSTOM-NODES.md` |
| S3 bag thumbnails | Bounded range reads (~7 MB, 8 GETs per bag), cached PNGs, Sources cards; all rig/iPad bags decode; MCAP-named `.bag` and uniform synthetic bags reported honestly. | `bag-thumbnail.mjs`, `source-thumbnail.js` |
| Thermal sidecar | `thermal.bin` is the Orin capture node's `ATH1` container (`"ATH1"` + `[f64 ms][u32 len][JPEG]`, 256×192 grayscale AGC, not radiometric), confirmed against the writer on the rig; auto-attached on import, `/thermal/image` topic, PRE false colour, NN input, woven to the canonical JSON thermal channel with exact stamps, reopened. | `glass/THERMAL-SIDECAR.md` |
| Apple resume launch (C14/C15) | `resume(id,{totalIterations})`, route, UI confirm; real same-build stop/resume on the Apple GPU (cancel at 3 → resume to 6 → complete; PSNR equal to 1e-6, rotation max Δ 1.5e-4). Depth continuations refused; CUDA transfer still false. | `glass/APPLE-RESUME-LAUNCH-HANDOFF.md` |

Shared-file changes were combined by hand at merge: the server's origin check
now accepts the configured `PORT` or its own host (every worker needed a spare
port), thumbnails and the custom-node runner both wire into `server.mjs`, and
bag topics are weavable. **Incident:** one worker killed the live server with a
pattern `pkill` while restarting its own instance and restarted it within a
minute (workspace intact, catalog 106, workspaces 8); workers were told to stop
only their own PIDs. **Live deployment:** the integrated `glass/` was copied
into `/Users/ben/work/splat-glass-mockup` by `deploy-live.sh` (idle admission,
per-file backup under `workspace/backups/integration-<stamp>/`, graceful
restart, workspace-document hash check); see the deploy log in the live
`workspace/`. The live directory and `glass/` on the integration branch are now
the same source; the handoff branch keeps the earlier archive.

## Studio C15 — capability advertisement, live snapshots, resume controls, budget (2026-09-21)

Worker on `claude/studio-c15` (off `codex/studio-apple-handoff-20260921`; committed, **not pushed, not deployed**; live workspace and port 8798 untouched). Four Studio-facing adapters over the landed hardened `apple-training.mjs` core — no core invariants changed. Full doc: `glass/APPLE-STUDIO-C15.md`.

| C15 item | Module + route | Status |
| --- | --- | --- |
| Capability advertisement | `apple-capability-advertisement.mjs`; `GET /api/lichtfeld/apple/advertisement` | Advertised sets parsed from native `--capabilities` (never hardcoded); documented static fallback `apple-capabilities-fallback.json` when the binary is unavailable. LIVE test proves the advertised set equals the actual local `lichtfeld_mac_train --capabilities`. |
| Live training snapshots | `apple-training-snapshot.mjs`; `GET .../jobs/:id/snapshots`, `.../snapshots/latest`, `POST .../jobs/:id/snapshot` | Shareable `apple-training-snapshot-v1`, bounded ring per job, credential/path-stripped (artifact `.path` dropped, absolute paths → `‹path›/<base>`), same philosophy as `shareWorkspaceDocument`. |
| Persistent resume controls | `apple-training-resume-controls.mjs`; `GET /api/lichtfeld/runs/:runId/apple-resumable`, `POST .../jobs/:id/resume-preview` | Thin pass-through over `describeResume` (read-only admission dry run) + re-offer after restart via the existing `job.json` restore. Stable refusal codes forwarded verbatim (depth `INCOMPATIBLE_DATASET`, CUDA `INCOMPATIBLE_BUILD`/`FOREIGN_CHECKPOINT`, `ITERATION_CONFLICT`, …). **Not** CUDA↔Mac continuation; every answer carries `cudaCheckpointTransfer:false`, `launchGatedOn:'C14-cuda-reference-build'`. Actual launch is the separate `resume()` landed on the integration branch / C14. |
| Memory-failure handling | `apple-training-budget.mjs`; job view attaches `budgetExhaustion`, `GET /api/lichtfeld/apple/exhaustions` | Classifies the native owned-buffer refusal (`"Vulkan allocation exceeds the configured GPU buffer budget"`, exit 2) as a first-class actionable state with lower-Gaussian/iteration/budget remedies; records exhaustions (idempotent by job id, bounded, redacted). Detector only — the trainer stays the budget authority. |

Verification: `cd glass && npm test` → **1496 pass / 0 fail / 6 skipped** (1502). The 6 skips pre-exist (LIVE/real-capture fixtures). The four new suites contribute 22 passing tests, all on temp fixtures; no test imports `server.mjs` (port 8798 never bound). Evidence + findings under `/Users/ben/work/lichtfeld-studio-c15-staging/`.

## Studio video ingest — add a video, run an NN, combine with pose, weave (2026-09-22)

Worker on `claude/studio-video-ingest` (off `codex/studio-apple-handoff-20260921`; committed, **not pushed, not deployed**; live workspace and port 8798 untouched). Fixes Ben's blocker: a video could not become a node / run an NN / weave, because upload tagged it `kind:'video'` while every downstream path gates to `mcap`/`bag`. Full doc: `glass/VIDEO-INGEST.md`.

Design: convert ONCE, don't special-case. `glass/video-ingest.mjs ingestVideoToMcap()` ffprobes + ffmpeg-extracts JPEG frames and writes `<name>.video.mcap` (app `@mcap/core` McapWriter, same as recover-pose) with one topic `/video/image`, ros1 `sensor_msgs/CompressedImage` (`messageEncoding:'ros1'`, md5 `8f7a12909da2c9d3332d540a0977563f`), one JPEG message per frame at a synthetic monotonic clock (`t0=1_600_000_000 s`, `dt=1/fps`, fps capped at 10). Byte layout `u32 seq|u32 sec|u32 nsec|string frame_id|string format|u32 len|jpeg` matches `model-node-weave decodeRos` / app `decodeRosCompressedImage` exactly (round-trip tested). `verifyMcap` gates the rename.

Wiring: `server.mjs` `catalogImported` (cloud/S3/Drive/GCS + async import) and `POST /api/upload` (local) ingest a video and register the produced MCAP as `kind:'mcap'` (retaining `sourceVideo` + first-frame thumbnail); allowlists gained `.webm/.mkv`. `graph-main.js` `canOpen` + `input.accept` accept video, so a dropped/picked video routes through the normal open path and — because the server returns an mcap item — `imports.decode` opens it as an MCAP unchanged (topics, SLAM preview, model-node NN, recover-pose, weave all run). No pipeline special-cased for video.

NN + weave + pose-combine verified: the model-node reader (`openModelRecording('/video/image')`) decodes every frame back to a JPEG at the expected timestamps (that IS the NN input path); `weaveTopics` combines `/video/image` with a pose topic from a separate MCAP (a recovered-poses.mcap / bag). A live NN run additionally needs a model + Python/CoreML runtime (existing model-node suites).

Tests `glass/video-ingest.test.mjs`: ros1 encode round-trip through the app decoder; jpegDimensions/isVideoName; ingest a synthetic ffmpeg `testsrc` clip → `/video/image` has N ros1 CompressedImage messages at expected timestamps, each decodes to a JPEG, verifyMcap passes; combine weaves video+pose. ffmpeg tests skip without `/opt/homebrew/bin/ffmpeg`. Full suite: **1500 pass / 0 fail / 6 pre-existing skips** (1506). Limitations: synthetic timestamps (pose comes from a combined source), fps/size/frame caps, no audio/intrinsics, single-phase upload progress.

## Studio NN "Run on max" — run the same NN on the full scan (2026-09-22)

Worker on `claude/studio-video-ingest` (committed on top of video ingest; **not pushed, not deployed**; live workspace/port 8798 untouched). A model node runs on an imported preview/mobile take; "Run on max" runs the SAME config on the SAME topic sourced from the largest original recording in the same S3 scan folder. Full doc: `glass/NN-RUN-ON-MAX.md`.

Module `glass/model-node-max-source.mjs` (injected deps, unit-tested): `pickMaxSibling` picks the largest `.bag`/`.mcap` strictly larger than the current source, preferring the canonical non-preview/non-mobile `scan.bag`; `discover(captureId)` resolves `siteId/scanId`, lists the folder via `registry.list('s3',{prefix})`, and returns `{target:{key,name,bytes}|null, currentBytes, alreadyImportedId, reason}` (null → button hidden; upload/video/local with no scan folder → null); `runOnMax(request)` dedupes or imports the full scan via the isolated `receiveCloudImport` pipeline awaited to ready, verifies the SAME topic is present (else a clear 422 naming topic+scan, no run), then `modelNodeJobs.submit({...request, captureId:<max>})` — only the capture changes.

Routes `server.mjs`: `GET /api/model-nodes/max-source?captureId=`; `POST /api/model-nodes/run-on-max` (returns the run job). UI `model-node-ui.js`: a "Run on max" button next to "Run topic"; on paint `refreshMaxSource` shows+labels it (`Run on full scan · scan.bag 4.6 GB`) when a larger sibling exists, hides otherwise; click confirms then POSTs the normal run request; existing poll/PRE-POST/Add-to-WEAVE unchanged, so the max output weaves like any other (composes with pose).

Tests `glass/model-node-max-source.test.mjs` (10): selection, discover (target / already-max / no-folder / dedupe), runOnMax (import+verify+run, reuse existing, topic-absent 422 with no run, already-max 409, shape validation). Full suite: **1510 pass / 0 fail / 6 pre-existing skips** (1516). Limitations: needs S3 for discovery; importing the full scan is a long deliberate action (8 GB/30-min bounds); topic verification is by name.

## Studio COLMAP prepare — higher frame cap (2026-09-22)

Worker on `claude/studio-video-ingest` (committed; not pushed, not deployed). Raises the pose-recovery sample ceiling 120→**400** with adaptive uniform sampling and a COLMAP mapper runtime that scales with frame count so denser runs finish; gate unchanged. Doc `glass/COLMAP-FRAME-CAP.md`.

- `recover-pose.mjs`: `MAX_RECOVERY_FRAMES=400`; `sampleIndices(count,limit,max=400)` keeps the uniform sampler, min 8, default 32; mapper `--Mapper.max_runtime_seconds=clamp(frames*12,600,3600)` (was 600).
- `reconstruction-prepare.mjs`: submit accepts 8–400 (was 8–120).
- `reconstruction-prepare-ui.js`: input max 400 + "more frames = slower, better geometry" note; default 32.
- Tests `recover-pose-sample.test.mjs`: cap accepts higher counts, uniform spread, default/cap/min behavior, gate thresholds unchanged; prepare/prepare-ui bound tests updated to 8–400. Full suite **1515 pass / 0 fail / 6 skips** (1521).

## Studio prepare — use existing / SLAM poses (bypass COLMAP) (2026-09-22)

Worker on `claude/studio-video-ingest` (committed; not pushed, not deployed). Adds a pose-source choice to dataset preparation: pick existing recorded poses (a pose topic in the same capture, or a separate recovered-poses/SLAM/ARKit/odometry MCAP) instead of always estimating poses with COLMAP. Doc `glass/RECORDED-POSES.md`.

Design: the COLMAP pose-estimating MAPPER is bypassed; recorded poses are written into a fixed COLMAP model and COLMAP only TRIANGULATES points (`feature_extractor`→`sequential_matcher`→`point_triangulator`, poses fixed), so the existing `prepareRecoveredDataset`+`recoveredModel` gate (≥30 pts, ≤1.5px, ≥0.9 coverage) still validates the recorded poses. Refuses honestly if poses don't cover the frames, lack intrinsics, or don't triangulate cleanly. Provenance carried honestly; scale treated as relative.

- `reconstruction-prepare.mjs`: spec is now `{id,topic,maxFrames,poseSource:{captureId,topic}|null}`; poseSource routes to `recoverWithExistingPoses` and threads provenance into prepare.
- `recorded-pose-recovery.mjs` (new): `readPoseTrack` (arachnid-JSON + ros1 geometry_msgs/Odometry MCAP; refuses bag/non-pose), `pairFramesToPoses` (nearest ≤50ms, coverage refusal), `colmapImageFromCenterQuat` (round-tripped vs cameraCenter/cameraQuaternion), `writeColmapModel`, and the orchestrator.
- `reconstruction.mjs`: `prepareRecoveredDataset`/`baselineRequest` take optional `provenance={pose_source,scale_source}` (default colmap-tuned/none) written into geo.json/frames.json/request.
- `reconstruct-request.mjs`: RGB-SfM pose whitelist extended `['colmap-tuned','colmap']`→`+['slam','arkit','odometry','existing']` (labelling only; geometry/hash/timestamp checks unchanged).
- `reconstruction-prepare-ui.js`: a Pose-source selector (COLMAP default / same-recording pose topics / catalog pose recordings).
- Tests: `recorded-pose-recovery.test.mjs` (geometry+model round-trips, pairing/coverage, pose decode), prepare routing + spec validation, UI pose-picker pure fns. Full suite **1529 pass / 0 fail / 6 skips** (1535). Validation boundary: pure logic + geometry round-trip unit-tested; the COLMAP triangulation run + full end-to-end is LIVE (gate protects). Limitations: MCAP pose sources only, needs camera_info intrinsics, relative scale.

## Prompt to give the next agent

> Read this entire handoff, then the current native `docs/AGENT-HANDOFF.md`,
> `docs/MAC-TRAINING-STATUS.md` and `docs/MAC-PARITY-LOOP.md`. Continue implementing
> and verifying full training-feature parity with LichtFeld revision
> `02f40876803a2cfb78c9602be2dc05a4e433280f`, while preserving the working Studio
> capture, NN, depth and preview paths. Use at most two workers with disjoint
> source ownership; the coordinator integrates and serializes builds/GPU work.
> Read the two final worker handoffs before repeating any investigation. Match
> pinned CUDA behavior for the documented tiny-depth conflict; keep independent
> mathematical deviations as separate diagnostics. Do not relax CUDA fixtures
> or limits, substitute algorithms under production names, silently redirect
> local jobs, reset unsupported checkpoint state, or label partial work complete.
> Make implementation/test progress, preserve failed evidence, and update the
> checkpoint ledger. The heartbeat is paused for this transfer; take ownership
> before resuming it. Recheck actual processes and user activity before restarting
> the live server. The next concrete work is identified below.

## Repositories, branches and local locations

| Purpose | Remote and handoff branch | Existing checkout |
| --- | --- | --- |
| Current Studio source, older Electron app, research and handoffs | [quis80jab/arachnid-splat-studio](https://github.com/quis80jab/arachnid-splat-studio/tree/codex/studio-apple-handoff-20260921), `codex/studio-apple-handoff-20260921` | `/Users/ben/Library/Mobile Documents/com~apple~CloudDocs/ARACHNID/Development/arachnid-splat-studio` |
| Native Apple GPU trainer and CUDA reference source/evidence | [quis80jab/arachnid-lichtfeld](https://github.com/quis80jab/arachnid-lichtfeld/tree/codex/apple-training-handoff-20260921), `codex/apple-training-handoff-20260921` | `/Users/ben/dev/arachnid-lichtfeld` |
| Existing front-end, bag tooling, worker and historical M5–M8 implementation | [quis80jab/Development](https://github.com/quis80jab/Development/tree/codex/splatstudio-worker-handoff-20260921), `codex/splatstudio-worker-handoff-20260921` | `/Users/ben/work/splatstudio-build` |

These repositories are private. The native checkout's `origin` still points to
public **MrNeRF/LichtFeld-Studio**; the writable user remote is **`arachnid`**.
Never push the ARACHNID work to the upstream project. No force push is needed.
`handoff/PUSH-RECEIPT.json` records the verified pushed revisions once published.

**The live UI is `/Users/ben/work/splat-glass-mockup`, at
`http://127.0.0.1:8798/`.** It was not a Git repository. This handoff archives its
source byte-for-byte under **`glass/`** in the Studio repository. `app/` is the
earlier Electron implementation, still imported for selected adapters. Editing
only `app/` does not change the page on 8798.

The running server was left on the original live directory. Its `workspace/`
contains real user inputs, persistent graphs and training results. Do not replace
that directory with this source archive. For continued work on this machine,
either keep the live directory and copy reviewed source changes into `glass/`
before committing, or deliberately migrate the server/data to the tracked
checkout after an idle check. Do not maintain two independently edited UIs.
The archive script refuses to overwrite a changed archived file; it is not a
live synchronization service.

## Preserved state and evidence

- [handoff/MANIFEST.json](handoff/MANIFEST.json) hashes copied source/evidence and
  names omitted local payloads. `python3 handoff/verify_snapshot.py` verifies the
  archive without running a GPU job. The snapshot contains 4,271 files, including
  eight sanitized workspace share exports under `handoff/workspaces/`.
- `glass/research/` contains the source, patches, logs and findings for CuMetal,
  CUDAM, CUDApple, on-device work and worker-v2 planning. Downloaded toolchains,
  cloned dependency trees and compiled binaries remain local.
- `handoff/agents/` preserves authored staging work and bounded evidence from
  the native workers. It is **diagnostic staging**, not automatically integrated
  code. Historical source copies must not overwrite newer parent code.
- `handoff/evidence/studio/` and `handoff/evidence/native/` preserve test logs,
  admissions, runtime identities and CUDA fixture data. Larger omitted raw
  arrays are still on this workstation and referenced by original manifests.
- Real user MCAP/ROS bags, images, trained splats/checkpoints, uploaded neural
  model weights, application builds, Python environments and credentials are
  excluded from this snapshot. Nothing was deleted. The real user workspace is
  about 39 GB. The native fork retains upstream history, including its existing
  LPIPS weight asset; checksum-bound CUDA oracle blobs and tiny synthetic
  checkpoint fixtures are deliberately retained as test evidence.
- Secrets remain at
  `~/Library/Mobile Documents/com~apple~CloudDocs/ARACHNID/secrets/arachnid-secrets.env`.
  Use environment variables or the existing external loader. Never paste its
  contents into a report, model request, Git commit or browser bundle.

## What works now

Studio has node-based recording import and topic previews, a synchronized
scrubber with PRE/POST, saved/shared workspaces, adjustable panes and text size,
Drive/S3 source selection, import progress/ETA, topic drag and multiselect,
multiple NN branches from one topic, `.pth` model selection, a SLAM preview node,
the Depth Anything shortcut, and actual node connections into the Weaver.
The right rail contains the bag/SLAM view above the SuperSplat result view.

Review [glass/UI-NODE-WORKFLOW-TODO.md](glass/UI-NODE-WORKFLOW-TODO.md),
[verification](glass/UI-NODE-WORKFLOW-VERIFICATION.md) and
[SLAM evidence](handoff/evidence/studio/ui-slam-review.md). The saved workspace
`Tank — node workflow upgrade`, id
`d0226bbd-cba3-4915-9d7a-2e6d5c312c15`, was revision 6 at verification. Eight
saved workspace byte hashes survived the last backend refresh. The upper viewer
rendered 106,869 tank points; the lower viewer displayed an actual trained splat.
Real YOLO/SegFormer/Depth Anything node outputs were woven with original clocks
and input hashes retained. This does not mean arbitrary uploaded weights run
without an appropriate model adapter.

Do not “fix” a pose mismatch with ordinal pairing. The F-15 capture with 2,530
poses but 106 depth frames remains explicitly limited where synchronization is
unproven. Relative Depth Anything predictions are not metric measurements.

Native training has a real GPU-resident forward → loss → backward → Adam loop
through Slang/Vulkan/MoltenVK, experimental PLY/checkpoint export, cancellation,
same-build recovery tests, and bounded depth/mask/SSIM/regularization components.
It exposes **This Mac · Apple GPU (experimental)**. It does not have production
FastGS/3DGUT/edge, all strategies, production checkpoint transfer or full parity.

The first qualification machine remains the **32 GB M1 Pro**, default **24 GiB
owned training-buffer ceiling**. Peak owned buffers are not total system/GPU
memory. CUDA remains the reference and larger-job route. MPS/CPU NN adapters
remain separate from this Gaussian-training port.

## Last verified checks and exact build

| Check | Result / evidence |
| --- | --- |
| Live Studio full suite | **1,470 pass, 0 fail, 1 skip**, 31.80 s; `handoff/evidence/studio/apple-launch-lease-final-tests.log` |
| Native full CTest baseline | **54/59 pass**, five failures below; `handoff/evidence/native/startup-libraries-masked-cli-full.log` |
| Latest primitive-normal CUDA component | **113,104 checks, 0 failures**; still a bounded component |
| Parked Electron source-adapter regression, rerun during handoff | **5/5 pass**, including long-lived S3 download signal |
| Existing worker meshing tools, rerun during handoff | **47/47 pass**, including exact frame-stem depth pairing |
| Archived Studio source, regular local bag fixture present | **1,465 pass, 0 fail, 6 private-data skips**, 35.78 s; `handoff/evidence/archive-studio-tests-verified.log` |

The source archive was also tested separately. An empty archive initially
exposed two tests that require the untracked real `scan-mobile.bag`; a symlink
correctly failed the regular-file provenance guard. The original 64,567,884-byte
bag was then copied into the archive's ignored `glass/workspace/inputs/` solely
for verification. No test assertion or provenance guard was weakened. See
`handoff/evidence/archive-studio-tests-verified.log` and
`handoff/VALIDATION.json` for the final archive result and private-data skips.
A fresh clone needs that fixture for those two real-data tests.

Current native build directory:
`/Users/ben/work/lichtfeld-local-build/training`.

- Build identity: `8ba461b44c524b1d20c2b5029948a1e36da5d8d83b566b9d36aedd6552f54b61`
- Executable `lichtfeld_mac_train`: 1,814,176 bytes;
  SHA256 `ad5c236f6ab71dd805735672f0ce550334dbe39ab2f20349f9462f1540ced64d`
- CUDA reference pin: `02f40876803a2cfb78c9602be2dc05a4e433280f`
- Inventory: 2,212 pinned sources, 71 CUDA translation units, 41 feature groups.

The handoff commits do not rebuild that executable. The freeze tool now accepts
descendant port commits while continuing to read all reference bytes from the
immutable pin; independent ancestry tests reject unrelated history. Regenerate
the observation after reviewed source changes; never change the CUDA pin to
make a test pass.

The five native failing targets remain:

1. `mac_training_sh_value_cuda_exact`
2. `mac_training_sh_rounding_cuda_exact`
3. `mac_normal_consistency`
4. `mac_normal_prior_depth`
5. `mac_normal_consistency_cuda`

Do not report `fullTrainingParity`, `productionTraining`,
`cudaCheckpointTransfer`, or masked continuation as enabled.

## The two frozen workers: latest findings and next action

### Normal consistency / CUDA accumulation

Read [the final handoff](handoff/agents/lichtfeld-normal-consistency-rounding-staging/FINAL-HANDOFF-20260921.md)
and its manifests first. Local root:
`/Users/ben/work/lichtfeld-normal-consistency-rounding-staging`.

The original integrated Apple baseline has **5,328 failures / 162,022 checks**.
Unintegrated tangent and reciprocal/CAS candidates reduce this to 1,668 and
**1,048 failures** respectively. These are failed candidates, not production
fixes. The independent mathematical test's 144 failures remain diagnostic.

The latest real CUDA contribution capture has **37,128 baseline checks with
zero failures**, 232 raw local-model differences over 1,344 words, and no isolated
contribution repeat differences. The sampled 24 failing Apple comparisons had
matching local CUDA terms. Testing all 24 fixed accumulation orders finds **no
qualifying order**: best fails 8/88 comparisons; two receivers require disjoint
order sets. This rules out that proposed generic fixed-order fix for the sampled
criteria. It does not prove a GPU scheduler model.

**Continuation 2026-09-21:** done; see the continuation record above. The
paragraph below is the historical next step.

Next: read `accumulation-order-v5/evidence-v1/counterexample.json` and the local
word analysis, then design a source-supported accumulation diagnostic. The
`source-dot-v5` preparation scripts were authored but **never executed or
validated**; they predict the same 1,048 full-gate failures and must not be
promoted as the solution. Keep new proposals staged until independently checked.

### Masked CLI verifier / zero-weight equivalence

Read [the final handoff](handoff/agents/lichtfeld-masked-cli-staging/FINAL-AGENT-HANDOFF-20260921.md)
and `integration-verification-v1/zero-weight-route-audit-v1/DIAGNOSIS.md`.
Local root: `/Users/ben/work/lichtfeld-masked-cli-staging`.

The first harness failure was its incorrect RNG decoder: libc++ serializes 312
rotated `mt19937_64` words without a cursor. A matching-compiler CPU probe and
36 offline tests validate the correction. The latest bounded run completed
**17 real two-iteration Apple cases**, each with parsed/audited checkpoint and
matching PLY. The matrix still **FAILED** zero-alpha exact moment equality.

Zero-alpha versus None differs in 12 Adam words (max absolute
`6.912159733474255e-11`); even two identical None runs differ in 21 moment words.
Scene parameters/RNG/losses match. This invalidates the harness's assumed
bitwise repeatability, but does not establish a new numerical bound or prove
the route correct. No native route bug or fix is established. Four post-GPU
inspection checks were not reached.

**Continuation 2026-09-21:** implemented and run; see the continuation record
above. The paragraph below is the historical proposal.

Next: implement the proposed small **same-resident-state boundary diagnostic**:
one 17×15 forward, repeated None/zero-alpha/zero-opacity loss captures, then
three backward calls with one fixed image adjoint. Capture scalar/HWC4 and raw
gradients before the optimizer. Separate loss-route identity from unordered
FP32 accumulation. The proposal is not implemented or admitted yet. Do not
rerun the full failed matrix or fit tolerances to the observed errors.

## Other unfinished work, in dependency order

1. Complete Studio resume admission and launch integration using the existing
   policy/IO/native-inspector/staging modules and the new real lease. Read all
   `glass/APPLE-RESUME-*.md`, then `APPLE-LAUNCH-LEASE-HANDOFF.md` and
   `APPLE-RUNTIME-PROVENANCE.md`. Resume is still disabled. Original provenance,
   runtime/source mutation boundaries, job lifecycle and post-run verification
   remain requirements; successful staging alone is not continuation.
2. Resolve strict SH value quantization: the ordinary oracle has one packed-word
   mismatch, and the near-half-bin oracle has 2,571 mismatches. Keep exact CUDA
   word checks. A previous reciprocal-multiply candidate did not generalize.
3. Finish C03/C04 core Tensor/backend operations and C05/C06 distinct rasterizer
   behavior; do not relabel the existing experimental Vulkan renderer.
4. Complete quantized optimizer integration, scheduling and MRNF/MCMC/IGS+;
   `gradient-refine` is explicitly a different experimental strategy.
5. Integrate pinned SSI/normal/mask components into the real trainer, then
   bilateral grids, PPISP/controller and sparsity. Passing standalone kernels
   do not establish complete training-feature support.
6. Implement production LFKP/.licht state and CUDA↔Mac continuation, including
   optimizer, strategies, scheduler and RNG. `.lfapple` is experimental.
7. Qualify all supported combinations across three seeds: held-out PSNR within
   0.3 dB and SSIM within 0.01 of matching CUDA; independently validated metric
   depth within 5%; tank → validated Orin → XT2, exported geometry/orientation,
   cancellation/OOM/resume and no CUDA dependency in the Mac executable.

The full **C01–C18** table is in the native loop document. Nothing in this
priority list reduces its acceptance scope.

## External blockers and process ownership

- Full matching CUDA application build is still unavailable. Installed Windows
  LichtFeld v0.5.3 is **not** the pinned reference. Bounded cached NVRTC 12.8 CUDA
  component captures work on the RTX 2080.
- Windows installer DLL error 1114 was diagnosed to corrupt CLR/component-store
  files; file-specific repairs failed. Do not repeat unchanged installers or
  invasive OS repairs. Read native `docs/WINDOWS-REFERENCE-DLL-DEBUG.md`.
- L4 authorization still requires an interactive change. Do not repeatedly retry
  unchanged authentication or silently move a selected local job there.
- Meitner `01a0c0a4-d524-7770-9f7b-cb8473851d5a` and Huygens
  `01a0c0a4-d5ac-74e3-b345-5a12622e16d8` are **closed**, with all owned children
  reaped. No outstanding device grant or queued retry remains. Historical
  requests are consumed; create a fresh reviewed request for future runs.
- Heartbeat **`finish-cuda-mac-training-parity` is PAUSED** for this handoff.
  Do not create a duplicate. Resume through the Codex automation tool only
  after taking ownership of the work and confirming no other agent is running it.
- The last backend refresh was 06:08:54 UTC. Server exec session was `40193`;
  session IDs are historical, not durable process ownership. Recheck port/process
  state. Leave user imports, graphs and browser pages alone during inspection.

## Start and verify

On this workstation, the existing site remains at `http://127.0.0.1:8798/`.
Check its listener and active jobs before starting another server. The current
server uses its own `workspace/` relative to its source directory.

For a separate source checkout (empty local data):

```sh
cd /path/to/arachnid-splat-studio/glass
npm ci
SPLAT_STUDIO_APP=/path/to/arachnid-splat-studio/app \
SPLAT_STUDIO_FRONTEND=/path/to/Development/orin-drone/splatstudio \
  npm start
```

Use a free port if 8798 is already occupied; see `server.mjs` for the current
port option. `SPLAT_STUDIO_LICHTFELD_VIEWER` can point to the native fork's
`src/visualizer/gui/resources/viewer`. Private captures, models, Python runtimes,
GPU host configuration and external secrets are intentionally not installed by
`npm ci`.

Native build, only after checking that no build/GPU job owns the device:

```sh
cd /Users/ben/dev/arachnid-lichtfeld
LFS_MAC_BUILD_JOBS=1 LFS_MAC_LINKER_FLAGS=-Wl,-ld_classic \
  bash scripts/build_mac_training.sh
ctest --test-dir /Users/ben/work/lichtfeld-local-build/training \
  --output-on-failure -j1
python3 tools/training_parity/freeze.py --check-worktree
python3 -m unittest discover -s tests -p test_training_parity_manifest.py -v
```

The old linker flag is an opt-in workaround for an observed linker stall, not
a proven root cause. Dependencies are under `~/work/lichtfeld-local-build/deps`;
read native `docs/MAC-LOCAL-BUILD.md` for setup. Some CUDA comparison defaults
still use absolute workstation fixture paths. Their fixture binaries and source
are archived under `handoff/evidence/native/` and `handoff/agents/`. Preserve
hashes and use the existing CMake fixture overrides when relocating; do not
silently substitute generated CPU fixtures for actual CUDA data.

Do not rerun the archive script as a routine test. For integrity, use
`python3 handoff/verify_snapshot.py`. For new changes, run relevant tests first,
then a bounded integration/build check. Inspect actual rendered output when
changing UI/viewers; HTTP 200 and passing unit tests alone are insufficient.
