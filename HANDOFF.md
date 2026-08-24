# HANDOFF — build the ARACHNID Splat Studio (node-based pipeline app)

**Goal.** A **standalone desktop app** for turning captures into splats + meshes: **merge
mcaps**, **ingest videos**, **run each pipeline process as a node**, **review pre/post
outputs at every node**, and **tune each node's parameters** — with LichtFeld (our fork) as
the trainer. This is not a green-field app: it reuses the pieces in §0 as libraries/logic,
but ships as its **own app**, not a mode bolted into the :8797 web console. Read §0 first,
then build the deltas in §4.

## Deployment model (READ THIS FIRST — it defines every node's execution)

The app is **standalone** and runs on the operator's **Mac**, but it is a **thin client for
compute**: heavy CUDA work is **phoned out to an RTX 2080 GPU box**; the Mac is the UI,
the graph editor, the artifact viewers, and **small-scale preview/test runs only**.

- **RTX 2080 box = the compute backend (primary).** Every heavy CUDA node — LichtFeld
  **training**, COLMAP/gsfm poses, VGGT depth, GaussianWrapping/CoMe **meshing** — is
  dispatched to the 2080 over the network (SSH/job-submit + artifact sync back). The app
  never assumes that compute runs locally on the Mac. RTX 2080 = Turing, **CC 7.5**, which is
  exactly LichtFeld's minimum (`CMAKE_CUDA_ARCHITECTURES=75`); size batches/tiles for its
  ~8–11 GB VRAM, well under the L4/data-center envelope the corpus assumed.
- **Mac = UI + preview + small tests.** The FlowForge graph editor, the per-node pre/post
  viewers, param panels, and **small/quick preview runs** (a handful of frames, a short
  training probe, a low-res mesh) run on the Mac so the operator can iterate without
  round-tripping the 2080. This is where the deferred Metal/MPS preview path
  (`docs/00-overview/FUTURE-metal-port.md`) eventually plugs in; until then Mac previews use
  whatever runs on Apple Silicon (frame extraction, VGGT-on-MPS probes, viewers) and the
  2080 handles anything CUDA-only.
- **Every node therefore declares a `where:` — `mac` (preview/local) or `rtx2080` (dispatch).**
  The same node runs a *small* variant on the Mac for tuning and the *full* variant on the
  2080 for the real output; the pre/post viewer shows whichever ran.
- **The L4 is NOT this app's backend.** The corpus and the old console pipeline reference the
  GCP L4 (`34.47.6.187`); for THIS app the compute target is the RTX 2080 box. Treat L4
  mentions in `docs/` as the earlier cloud plan — substitute the 2080 (and keep the L4 only as
  an optional overflow/batch target if someone wires it later).

## 0. What already exists (reuse as libraries/logic — do NOT rebuild)

1. **Pipeline Studio — the FLOW node graph.** `arachnid-ops/apps/engine/static/stage-manifest.js`
   already defines the pipeline as a node graph (`FLOW.nodes` + `FLOW.edges`) that the console
   renders. Node state is **derived from disk, never stored**: `{flag}` = a `.<name>.done`
   sentinel in the site work dir, `{gate}` = `gate.json` verdict, `{progress}` = the freshest
   `arachnid.progress/v1` beat, `{artifact}` = a file existing. Current nodes:
   `capture → gate → offload → {mesh → thermal-mask}` and `offload → frames → colmap →
   georef → brush → fixture` (plus a `vggt` probe: `frames → vggt → colmap`). Each node
   carries a `viewer:` (gate-verdict / mesh / cloud / splat / mcap-frames / thermal-mask) and,
   if re-runnable, a `run:` entrypoint. **This is the single source** — three consumers import
   from it; edit stages HERE and nowhere else.
2. **The console runner.** `arachnid-ops/apps/engine/scripts/local-server.mjs` (:8797) exposes
   `/api/studio/state` (`:276`, derives every node's status from disk), `/api/studio/run`
   (`:313` POST → `studioRun(site, stage)` at `:179`) which `spawn`s
   `splat_all_v2.sh --only <site> --redo <stage>` and streams a per-job log into
   `studio-jobs/` (`JOBDIR` `:146`), and `/api/studio/job` / `/api/studio/shots` for progress
   + artifacts. `make_splat_sample.py` bridges finished work into the console viewers.
3. **FlowForge — the editable node editor.** The scratchpad node-editor prototype
   (memory `flowforge-node-editor.md`) already does click-to-select nodes, chip→screen
   wiring, EDIT/PREVIEW modes, resize, and a ▶Play prototype. It was seeded with a real
   ARACHNID graph. **Its editor UX is the "editable/tunable" half of this studio** — Pipeline
   Studio renders a derived graph; FlowForge makes it editable.
4. **The design corpus (this repo, 22 docs).** The *what each process does* + *what to tune*
   for every node comes from here — `docs/00-overview/pipeline-and-gates.md` (the
   `splat_all_v2` stages + the `poses/` contract + gates), the reference integration docs, and
   `docs/10-lichtfeld/*` (how LichtFeld is driven).
5. **The trainer.** LichtFeld fork at `~/dev/arachnid-lichtfeld` (branch `metal-port`), built
   **CUDA and dispatched to the RTX 2080 box** (build with `CMAKE_CUDA_ARCHITECTURES=75` for
   Turing). `docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md` and
   `automation-console-integration.md` describe the headless run + config-file emit + golden
   captures — **read them as the LichtFeld invocation contract, but target the 2080, not the
   L4** (see Deployment model above).

So the studio = a **standalone Mac app** = **Pipeline Studio's derived FLOW graph + FlowForge's
editor + the corpus's per-node specs + LichtFeld as the train node**, extended with mcap-merge
and video-ingest nodes and a pre/post review pane per node, with **heavy nodes dispatched to
the RTX 2080 and small preview runs kept on the Mac**.

## 1. Target node graph

```
                         ┌── mesh ── thermal-mask
 mcap-merge ─┐           │
 video-ingest┼─ offload ─┼─ frames ─ colmap ─ georef ─┐
 (poses in)  │           │     └─ vggt ─┘              ├─ train(LichtFeld) ─ mesh(GW/CoMe) ─ fixture
             │           └─ depth ─────────────────────┘
```
Every node: **inputs → process → outputs**, a **pre viewer** (what goes in), a **post viewer**
(what came out), an editable **params** block, and a `run:` entrypoint for re-run. Node state
stays derived from disk (`.done` flags / `gate.json` / progress beats) exactly as today.

## 2. The four asked-for capabilities → concrete work

### (a) Merge mcaps  →  new `mcap-merge` node
- **Reuse:** `arachnid-ops/apps/engine/scripts/segment-align/merge_aligned.py` (bakes aligned
  mcaps into one, rewriting `/arkit/pose` only; timestamps untouched) + the console **ALIGN**
  mode + `align-<pair>.json` saves + the aerial→mcap projector `make_aerial_sample.py`
  (point-cloud → CDR mcap fixture) documented in memory `aerial-cloud-projector.md`.
- **Node spec:** inputs = 2+ scan mcaps (segA fixed, segB movable) or a cloud→projected mcap;
  params = align pair id, per-part spec (`ipad0801-parts.json` style), skip-seed toggle;
  pre-viewer = the two clouds overlaid (ALIGN mode); post-viewer = merged `scan-preview.mcap`
  (`mcap-frames` viewer); output = one merged mcap feeding `offload`/`frames`.
- **Build:** add the node to `FLOW`, add `--redo mcap-merge` to `splat_all_v2.sh` shelling
  `merge_aligned.py`, expose the ALIGN save as the node's tuning surface.

### (b) Input videos  →  `video-ingest` node (extends today's `frames`)
- **Reuse:** the existing `frames` node (`.frames.done`, `run: splat-stage`) already extracts
  frames; extend it to accept arbitrary `.mov/.mp4 + .srt` (DJI XT2) and mcap-derived frames.
  Frame-extraction lives in the poses front-end (`scripts/poses/`, see
  `docs/20-references/glob3r-integration.md`).
- **Node spec:** inputs = video file(s) + optional `.srt`; params = fps/stride, start/stop,
  undistort, max-frames; pre-viewer = scrubbable source video; post-viewer = extracted frame
  grid; output = `images/` + `meta/frames.json` per the `poses/` contract.

### (c) Review pre/post outputs of each process  →  dual viewer per node
- **Reuse:** each FLOW node already names a `viewer:`; the console already has cloud / splat /
  mesh / mcap-frames / gate-verdict viewers. The delta is a **split pre|post pane**: selecting
  a node shows its input artifact(s) on the left and its produced artifact(s) on the right,
  plus its gate verdict and the tail of its `studio-jobs/` log.
- **Per-node pre/post pairs (build these bindings):** poses → (frames | sparse cloud + reproj
  gate), depth → (raw VGGT depth | de-bowed `depth/`+`conf/`, wall-RMS number — see
  `docs/20-references/nsl-slam-integration.md`), train → (input cloud | splat, PSNR), mesh →
  (splat | mesh, chamfer/wall-RMS — `docs/30-pipeline/meshing-pipeline.md`), mcap-merge →
  (overlaid clouds | merged mcap).
- Gates come from `docs/30-pipeline/parity-and-e2e-verification.md` — show the gate
  pass/fail chip on every node's post pane.

### (d) Tune (node-based / editable)  →  FlowForge editor + per-node params
- **Reuse:** FlowForge's EDIT mode (select/move/wire nodes) becomes the studio's edit layer
  over the FLOW graph. Add a **params panel** per node whose fields are the tunables from the
  corpus.
- **Critical constraint (verified 2026-08-24, `docs/10-lichtfeld/training-losses-hookpoints.md`):**
  several LichtFeld tunables (`lambda_dssim`, `tv_loss_weight`, `opacity_reg`,
  `means_noise_weight`) are **config-JSON/GUI-only, not CLI flags** — so the train node must
  **emit a LichtFeld config file**, not just pass CLI args. Depth `conf/` is **not read by any
  loader today** — routing it into the kernel `pixel_weight` slot is new front-end wiring.
- **Editability model:** the graph + per-node param overrides serialize to a
  `studio-graph.json` beside the site; `studioRun` reads it so a tuned re-run is reproducible.
  Keep node *state* derived-from-disk; only the *graph + params* are stored.

## 3. Per-node tuning surface (from the corpus)

`where`: **mac** = runs locally (preview/small tests), **2080** = dispatched to the RTX 2080,
**mac→2080** = small variant previews on the Mac, full variant dispatches to the 2080.

| Node | where | Key params | Pre → Post | Gate | Corpus doc |
|------|-------|-----------|-----------|------|-----------|
| mcap-merge | mac | align pair, parts spec, skip-seed | overlaid clouds → merged mcap | pose track continuous | aerial-cloud-projector (memory), merge_aligned.py |
| video-ingest | mac | fps/stride, undistort, max-frames | video → frame grid | — | glob3r-integration |
| poses (colmap/gsfm/depthfirst) | mac→2080 | engine, init_min_tri_angle, GPS pairs σ | frames → sparse cloud | reg ≥0.95, 1 model, reproj ≤1.2px | glob3r-approach/integration |
| georef | mac | ENU anchors σ (GPS/baro/ARKit) | cloud → ENU-aligned | ENU ≤4 m | prism-vo-integration |
| depth | mac→2080 | debow affine, ssi mode, conf gate | VGGT depth → depth/+conf/ | wall RMS ≤0.15 m | nsl-slam-integration |
| train (LichtFeld) | 2080 (mac probe) | strategy (mrnf/mcmc), iters, depth/normal/bilateral weights (via config file) | cloud → splat | PSNR, gaussian floor | training-losses-hookpoints, deploy-lichtfeld-cuda-l4 |
| mesh (GW/CoMe) | 2080 | isosurface τ, FMT vs TSDF, confidence weights | splat → mesh | wall RMS ≤0.10 m, chamfer ≤5 cm | meshing-pipeline, gaussianwrapping/come-integration |
| thermal | mac | boresight H, bilateral drift | mesh → thermal-painted | — | thermal-ride-along |
| fixture | mac | — | mesh/splat → app fixture viewer | scale_source≠none | automation-console-integration |

## 4. Build plan (deltas only)

0. **Standalone app shell + compute dispatch layer (the frame for everything else).** Stand up
   the standalone Mac app (own window/process; reuse the console's `static/` viewers + FLOW
   render + `local-server.mjs` logic as bundled libraries, not a hosted web page). Build the
   **dispatch layer**: a node with `where: 2080` submits its job to the RTX 2080 (SSH/remote
   exec + artifact sync back into the site dir); `where: mac` runs locally; `mac→2080` runs the
   small variant locally and the full variant remotely. Node *state* stays derived-from-disk
   after sync-back, so the rest of the model is unchanged.
1. **Extend `stage-manifest.js` FLOW** with `mcap-merge`, `video-ingest`, `depth`, and add
   `train` (LichtFeld) alongside legacy `brush`; wire edges per §1. Add each new node's
   `state`/`run`/`viewer` **and `where`** (mac | 2080 | mac→2080). (Single source — everything
   else derives.)
2. **Teach `splat_all_v2.sh`** the new `--redo` stages (`mcap-merge`, `ingest`, `depth`,
   `train`) shelling `merge_aligned.py`, the poses front-end, the depth de-bow, and the
   LichtFeld headless run (config-file emit). Keep the `.done`-flag/gate design. Stages with
   `where: 2080` run *on the 2080* via the dispatch layer; the script stays the entrypoint.
3. **Add the LichtFeld train node** per `docs/10-lichtfeld/*`: config-file emit,
   `--headless -d <site> -o <out> --strategy mrnf --use-depth-loss …`, **dispatched to the RTX
   2080** (build `CMAKE_CUDA_ARCHITECTURES=75`); register output via `make_splat_sample.py`.
   A short **Mac preview probe** (few hundred iters / low res) is the `mac` small-variant.
4. **Pre/post dual viewer**: node panel = split pre|post pane + gate chip + job-log tail +
   a **where badge** (mac/2080) so the operator sees where each result came from.
5. **Editor layer**: fold FlowForge EDIT mode over the FLOW render; add the per-node params
   panel (incl. a `where` toggle where a node supports both); serialize graph+params to
   `studio-graph.json`; make the runner honor it.
6. **MCAP merge node UX**: surface the existing ALIGN mode as this node's tuning surface;
   save to `align-<pair>.json`; bake with `merge_aligned.py` (Mac-local).

## 5. Reuse map (exact paths)

- Node model / single source: `arachnid-ops/apps/engine/static/stage-manifest.js` (`FLOW`, `STAGES`).
- Runner / API: `arachnid-ops/apps/engine/scripts/local-server.mjs` (`studioRun` :179, `/api/studio/run` :313, `/api/studio/state` :276, `JOBDIR` :146).
- Pipeline: `arachnid-ops/apps/engine/scripts/segment-align/splat_all_v2.sh` (`--only`, `--redo`), `merge_aligned.py`, `make_splat_sample.py`, `poses/`.
- Node editor: FlowForge scratchpad artifact (memory `flowforge-node-editor.md`).
- Trainer: `~/dev/arachnid-lichtfeld` + `docs/10-lichtfeld/*` in this repo.
- Per-node specs/tunables/gates: this repo's `docs/`.

## 6. Open decisions (resolve before/at build)

- **Host surface: DECIDED — standalone app** (not a console mode). Reuse the console's
  `static/` viewers, FLOW render, and `local-server.mjs` runner logic as bundled
  libraries/helpers inside the app; do not require the operator to open the :8797 web page.
  (Wrapper choice — Electron/Tauri/native — is open; pick whatever bundles the existing JS
  viewers + can SSH to the 2080.)
- **Compute topology: DECIDED — Mac client, RTX 2080 backend.** Heavy CUDA nodes dispatch to
  the 2080; Mac does UI + preview + small tests. The dispatch layer (§4.0) is the load-bearing
  new component. Open sub-question: transport (SSH exec + rsync vs. a small job daemon on the
  2080) and how artifacts sync back into the site dir so state stays derived-from-disk.
- **RTX 2080 reality:** CC 7.5 / ~8–11 GB VRAM — build LichtFeld `CMAKE_CUDA_ARCHITECTURES=75`
  and size batches/tiles to fit; the corpus's L4-scale assumptions (`docs/`) are the ceiling,
  not the target. Is the 2080 always-on and reachable, or does it need a wake/queue step?
- **Editable scope v1:** param-tuning + re-run per node first; full graph-rewire (add/remove/
  reconnect nodes) second. The graph is currently a fixed derived render; making topology
  user-editable is the larger lift.
- **`conf/` wiring & config-file emit** for the train node are new code (see §2d).

## 7. Verification

End-to-end proof (from `docs/30-pipeline/parity-and-e2e-verification.md`): one run in the
**standalone app**, `XT2 .mov+.srt → merged mcap → poses → depth → LichtFeld splat → mesh`,
with the **heavy nodes executed on the RTX 2080** and each node showing pre/post + a passing
gate chip + its where-badge, wall RMS ≤0.10 m, on the four XT2 flights (garage/Scan1+2,
JewelryBox, Compound = stress). Also prove the **Mac preview path**: a small-variant probe of
poses + a short train run completes locally without touching the 2080. Every node re-runnable
and tunable from the graph; a tuned re-run reproducible from `studio-graph.json`.
