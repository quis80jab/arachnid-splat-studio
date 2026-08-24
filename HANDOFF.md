# HANDOFF — build the ARACHNID Splat Studio (node-based pipeline app)

**Goal.** A node-based, editable studio for turning captures into splats + meshes: **merge
mcaps**, **ingest videos**, **run each pipeline process as a node**, **review pre/post
outputs at every node**, and **tune each node's parameters** — with LichtFeld (our fork) as
the trainer. This is not a green-field app: it is the convergence of three things that
already exist. Read those first, then build the deltas in §4.

## 0. What already exists (do NOT rebuild)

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
5. **The trainer.** LichtFeld fork at `~/dev/arachnid-lichtfeld` (branch `metal-port`), run
   **CUDA on the L4** (`34.47.6.187`, reserved static, usually cost-stopped). See
   `docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md` and `automation-console-integration.md`.

So the studio = **Pipeline Studio's derived FLOW graph + FlowForge's editor + the corpus's
per-node specs + LichtFeld as the train node**, extended with mcap-merge and video-ingest
nodes and a pre/post review pane per node.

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

| Node | Key params | Pre → Post | Gate | Corpus doc |
|------|-----------|-----------|------|-----------|
| mcap-merge | align pair, parts spec, skip-seed | overlaid clouds → merged mcap | pose track continuous | aerial-cloud-projector (memory), merge_aligned.py |
| video-ingest | fps/stride, undistort, max-frames | video → frame grid | — | glob3r-integration |
| poses (colmap/gsfm/depthfirst) | engine, init_min_tri_angle, GPS pairs σ | frames → sparse cloud | reg ≥0.95, 1 model, reproj ≤1.2px | glob3r-approach/integration |
| georef | ENU anchors σ (GPS/baro/ARKit) | cloud → ENU-aligned | ENU ≤4 m | prism-vo-integration |
| depth | debow affine, ssi mode, conf gate | VGGT depth → depth/+conf/ | wall RMS ≤0.15 m | nsl-slam-integration |
| train (LichtFeld) | strategy (mrnf/mcmc), iters, depth/normal/bilateral weights (via config file) | cloud → splat | PSNR, gaussian floor | training-losses-hookpoints, deploy-lichtfeld-cuda-l4 |
| mesh (GW/CoMe) | isosurface τ, FMT vs TSDF, confidence weights | splat → mesh | wall RMS ≤0.10 m, chamfer ≤5 cm | meshing-pipeline, gaussianwrapping/come-integration |
| thermal | boresight H, bilateral drift | mesh → thermal-painted | — | thermal-ride-along |
| fixture | — | mesh/splat → console fixture | scale_source≠none | automation-console-integration |

## 4. Build plan (deltas only)

1. **Extend `stage-manifest.js` FLOW** with `mcap-merge`, `video-ingest`, `depth`, and
   rename/添加 `train` (LichtFeld) alongside legacy `brush`; wire edges per §1. Add each new
   node's `state`/`run`/`viewer`. (Single source — everything else derives.)
2. **Teach `splat_all_v2.sh`** the new `--redo` stages (`mcap-merge`, `ingest`, `depth`,
   `train`) shelling `merge_aligned.py`, the poses front-end, the depth de-bow, and the
   LichtFeld headless run (config-file emit). Keep the `.done`-flag/gate design.
3. **Add the LichtFeld train node** per `docs/10-lichtfeld/*`: config-file emit,
   `--headless -d <site> -o <out> --strategy mrnf --use-depth-loss …`, run on the L4; register
   output via `make_splat_sample.py`. Add `train`/`lichtfeld` to whatever `studioRun` allows.
4. **Pre/post dual viewer**: extend the console node panel to a split pre|post pane + gate chip
   + `studio-jobs/` log tail, using the existing viewers.
5. **Editor layer**: fold FlowForge EDIT mode over the FLOW render; add the per-node params
   panel; serialize graph+params to `studio-graph.json`; make `studioRun` honor it.
6. **MCAP merge node UX**: surface the existing ALIGN mode as this node's tuning surface;
   save to `align-<pair>.json`; bake with `merge_aligned.py`.

## 5. Reuse map (exact paths)

- Node model / single source: `arachnid-ops/apps/engine/static/stage-manifest.js` (`FLOW`, `STAGES`).
- Runner / API: `arachnid-ops/apps/engine/scripts/local-server.mjs` (`studioRun` :179, `/api/studio/run` :313, `/api/studio/state` :276, `JOBDIR` :146).
- Pipeline: `arachnid-ops/apps/engine/scripts/segment-align/splat_all_v2.sh` (`--only`, `--redo`), `merge_aligned.py`, `make_splat_sample.py`, `poses/`.
- Node editor: FlowForge scratchpad artifact (memory `flowforge-node-editor.md`).
- Trainer: `~/dev/arachnid-lichtfeld` + `docs/10-lichtfeld/*` in this repo.
- Per-node specs/tunables/gates: this repo's `docs/`.

## 6. Open decisions (resolve before/at build)

- **Host surface:** extend the existing engine console (recommended — everything is already
  there) vs. a standalone app embedding FlowForge. Console = least new code.
- **Editable scope v1:** param-tuning + re-run per node first; full graph-rewire (add/remove/
  reconnect nodes) second. The graph is currently a fixed derived render; making topology
  user-editable is the larger lift.
- **Train location:** L4 is usually cost-stopped — the train node needs a start/stop-VM step
  or a queue, not an assumption the box is up.
- **`conf/` wiring & config-file emit** for the train node are new code (see §2d).

## 7. Verification

End-to-end proof (from `docs/30-pipeline/parity-and-e2e-verification.md`): one run,
`XT2 .mov+.srt → merged mcap → poses → depth → LichtFeld splat → mesh` visible in the :8797
console, each node showing pre/post + a passing gate chip, wall RMS ≤0.10 m, on the four XT2
flights (garage/Scan1+2, JewelryBox, Compound = stress). Every node re-runnable and tunable
from the graph; a tuned re-run reproducible from `studio-graph.json`.
