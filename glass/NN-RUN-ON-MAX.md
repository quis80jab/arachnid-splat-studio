# NN "Run on max" — run the same NN on the full scan

A model node usually runs on an imported preview/mobile take (small). "Run on
max" runs the **same NN config on the same topic**, sourced from the **largest
original recording in the same S3 scan folder** (the full `scan.bag`).

Branch: `claude/studio-video-ingest` (committed on top of the video-ingest work).
Not pushed, not deployed. Live workspace and port 8798 untouched.

## The pieces reused

- A model-node run is `{captureId, topic, ...config}` (model-node-service.mjs
  `submit`). "Run on max" only changes `captureId` — everything else is identical.
- A capture retains `siteId`/`scanId`; for S3 the object id is
  `${siteId}/${scanId}/<file>`, so the folder prefix is `${siteId}/${scanId}/`.
- `registry.list('s3',{prefix})` lists the folder's siblings **with `bytes`**
  (`{id:"${siteId}/${scanId}/<file>", name, bytes}`), so the largest is findable.
- The isolated import pipeline (`/api/source-import` async, `receiveCloudImport`)
  downloads + registers a capture; the model-node run machinery is unchanged.

## Module — `glass/model-node-max-source.mjs`

`createModelNodeMaxSource({getCapture, sizeOf, listS3, findImported,
importCapture, topicsOf, submitRun})` (all dependencies injected — no HTTP/fs
inside, fully unit-tested):

- **`pickMaxSibling(items, currentBytes)`** — filters to `.bag`/`.mcap`, keeps
  those **strictly larger** than the current source, prefers the canonical
  non-preview/non-mobile `scan.bag` when it is the largest, else the largest of
  the pool.
- **`discover(captureId)`** — resolves the capture's `siteId/scanId`, lists the
  folder, and returns `{target:{key,name,bytes}|null, currentBytes,
  alreadyImportedId, reason}`. `target` is null (button hidden) when the source
  is already the max, or it is an upload/video/local with no S3 scan folder.
- **`runOnMax(request)`** — `discover`s the max sibling; reuses an
  already-imported capture (dedupe by `siteId/scanId/name`) or imports the full
  scan via the isolated pipeline and waits for it ready; **verifies the SAME
  topic is present** (else a clear `422` naming the topic and the scan, with no
  run submitted); then `submitRun({...request, captureId:<max>})`.

## Routes — `glass/server.mjs`

- `GET  /api/model-nodes/max-source?captureId=…` → `discover`.
- `POST /api/model-nodes/run-on-max` (body = the normal run request) → `runOnMax`,
  returns the run job (same shape as `/api/model-nodes/runs`).

Server wiring binds the module to `item`/`catalog` (getCapture, dedupe, sizeOf),
`registry.list('s3')` (listS3), the isolated `receiveCloudImport` pipeline
awaited to readiness (importCapture), `describeRecording`/`readBagIndex`
(topicsOf), and `modelNodeJobs.submit` (submitRun).

## UI — `glass/model-node-ui.js`

- A **"Run on max"** button next to "Run topic" on the NN node, and on every NN node listed
  in the recording workspace (Depth and Reconstruction & LichtFeld sections). It is **always
  visible**. `refreshMaxSource(n)` calls the discovery endpoint only to label it
  (`Run on max · scan.bag 4.6 GB`). When discovery finds no larger scan, or any call is refused
  (for example an auth gateway answering 403), the button stays visible and the node shows the
  reason, e.g. `Run on max unavailable · GET /api/model-nodes/max-source → HTTP 403`.
- Endpoints the control needs: `GET /api/model-nodes/max-source?captureId=…`,
  `POST /api/model-nodes/run-on-max`, then `GET /api/model-nodes/runs/:id` (polling) and
  `POST /api/model-nodes/runs/:id/cancel` (Cancel). The normal run path also uses
  `POST /api/model-nodes/runs`, and `GET /api/model-nodes/runs/:id/artifact` serves PRE/POST.
- Clicking confirms (big/long) then POSTs the same run request to
  `/api/model-nodes/run-on-max`; the node's normal job polling, PRE/POST view and
  **Add to WEAVE** work unchanged, so a completed max run weaves like any other
  output (and composes with pose data).

## Tests — `glass/model-node-max-source.test.mjs`

`pickMaxSibling` selection (largest, canonical-preferred, non-recordings
ignored, nothing-larger→null); `discover` returns the full scan for a smaller
source, null when already-max or no scan folder, and surfaces the dedupe id;
`runOnMax` imports + verifies topic + runs the same config against the max
capture; reuses an already-imported capture without re-importing; a clear
topic-named `422` with no run when the full scan lacks the topic; `409` when
already max; request-shape validation. Full Studio suite: `cd glass && npm test`
→ 1510 pass / 0 fail / 6 pre-existing skips (1516 total). No test binds the live
port.

## Limitations / notes

- Discovery needs S3 (`registry.list('s3')`); an upload/video/local capture with
  no `siteId/scanId` hides the button.
- Importing the full scan is a long, deliberate action; the request stays open
  while the isolated pipeline downloads the bag (its own 8 GB / 30-min bounds
  apply). The UI confirms first.
- Topic verification is by name (the same topic the preview node runs). If the
  full scan uses a different topic name for the same stream, the run refuses with
  a clear message rather than guessing.
