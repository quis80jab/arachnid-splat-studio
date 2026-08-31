# HANDOFF — build the ARACHNID Splat Studio (node-based pipeline app)

**Goal.** A **standalone desktop app** for turning captures into splats + meshes: **merge
mcaps**, **ingest videos**, **run each pipeline process as a node**, **review pre/post
outputs at every node**, and **tune each node's parameters** — with LichtFeld (our fork) as
the trainer. This is not a green-field app: it reuses the pieces in §0 as libraries/logic,
but ships as its **own app**, not a mode bolted into the :8797 web console. **The 22 design
docs in `docs/` follow `CONTRACT.md`'s viewer fence:** reuse only point-cloud/splat viewing
and the THERMAL cloud-recolor toggle from flight/engine; do not graft maps, FLOW rail, bags,
or `local-server.mjs` studio APIs into those docs. This HANDOFF's FlowForge studio-app idea
is later product work, not the corpus surface. Read §0 first,
then build the deltas in §4.

## Deployment model (READ THIS FIRST — it defines every node's execution)

The app is **standalone** and runs on the operator's **Mac**, but it is a **thin client for
compute** with **three switchable targets**. The Mac is the UI/editor/viewers + small preview
runs; heavy work is dispatched to a GPU box; the operator picks the box per node.

- **Mac = UI + preview + small tests.** The FlowForge graph editor, per-node pre/post viewers,
  param panels, and **small/quick preview runs** (a handful of frames, a short training probe,
  a low-res mesh) run locally so the operator iterates without round-tripping a GPU. The
  deferred Metal/MPS path (`docs/00-overview/FUTURE-metal-port.md`) eventually widens what
  previews here; until then Mac previews use whatever runs on Apple Silicon (frame extraction,
  VGGT-on-MPS probes, all viewers).
- **RTX 2080 box = the default/cheap compute backend.** Every heavy CUDA node — LichtFeld
  **training**, COLMAP/gsfm poses, VGGT depth, GaussianWrapping/CoMe **meshing** — dispatches
  here first because it's **cheap and always available to test against**. RTX 2080 = Turing,
  **CC 7.5** (LichtFeld's minimum, `CMAKE_CUDA_ARCHITECTURES=75`); size batches/tiles for its
  ~8–11 GB VRAM.
- **L4 (GCP mesh worker) = switchable, more-expensive option.** The existing L4 mesh worker
  (`docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md`, memory `meshworker-l4-deploy.md`,
  `34.47.6.187`, cost-stopped) is a **selectable target** for bigger runs and for the
  **segmentation splatter** (which already lives there — see §2e). It costs more and may need a
  wake step, so it is opt-in per node, not the default. Same job, same artifacts, bigger box.
- **Every node declares a switchable `where:` target — `mac` | `2080` | `l4`.** Default is
  `2080` for heavy nodes and `mac` for light/preview ones; the operator can flip a heavy node
  to `l4` when scale or the seg-splatter demands it. A node may run a *small* variant on `mac`
  for tuning and the *full* variant on `2080`/`l4`; the pre/post viewer shows whichever ran and
  a badge says where. **Design the dispatch layer target-agnostic** (same submit/sync
  contract for 2080 and L4) so switching is a dropdown, not a code path.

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

### (e) Segmentation splatter  →  it EXISTS; build its interface + back-training loop
**Do NOT rebuild the splatter.** The segmentation splatter already runs on the **L4 mesh
worker**: the `modelaseg` service (`:8095`, per-class tiled inference) and `build_mesh.py`'s
multi-class pass emit `modela.json` (memory `modelaseg-worker-deploy.md`, `meshworker-l4-deploy.md`).
What's missing is the **studio interface that rides alongside the model** so it can be driven,
updated, and improved. Build these four things as a `segment` node (target `l4`; falls back to
`2080` for cheap iteration):

1. **Insert / update the model.** A model slot on the node — pick or upload a segmentation
   model version, point the `modelaseg` worker at it, re-run. Swapping the model is a param,
   not a redeploy; the node records which model version produced each result.
2. **Frames from the different inputs.** A multi-input frame review (RGB / thermal / depth),
   time-synced, with the model's per-class prediction overlaid — the same 2×2 synced-scrub idea
   as the model-playground (memory `model-playground-deploy.md`), embedded as this node's
   pre/post viewer. Pre = raw input frames; post = frames with segmentation overlay.
3. **Color segmentation on thermal, in 3D POV.** The splatter's real output — per-class color
   segmentation applied to the **thermal** channel and viewable from a **3D point of view**
   (the seg painted onto the splat/mesh, not just 2D frames). Reuse the thermal ride-along
   geometry (`docs/30-pipeline/thermal-ride-along.md`, `thermal-splat`) so seg-color rides the
   shared RGB geometry; `modela.json` is the per-class source projected into 3D.
4. **Back-training loop.** From the frame review the operator **corrects/labels** mispredictions
   → those corrections feed **back into training** to produce an updated model → which reloads
   in the model slot (step 1). This is the data-centric loop from Model A tuning (memory
   `modelA-tuning-roboflow.md`, `overnight-modelA-build.md`): label store → retrain (on `l4`
   or `2080`) → new model version → re-run seg on the same frames to see the delta. The node
   must show a **before/after the retrain** comparison so the operator can tell the loop worked.

Net: the splatter compute is done; this node is **UI + model-management + label-and-retrain
plumbing** around it.

## 3. Per-node tuning surface (from the corpus)

`where` (switchable per node): **mac** = local preview/small test · **2080** = dispatch to the
cheap default GPU · **l4** = dispatch to the pricier GCP mesh worker · **mac→2080** = small
variant local, full variant on the 2080. Default shown; operator can flip heavy nodes to `l4`.

| Node | where | Key params | Pre → Post | Gate | Corpus doc |
|------|-------|-----------|-----------|------|-----------|
| mcap-merge | mac | align pair, parts spec, skip-seed | overlaid clouds → merged mcap | pose track continuous | aerial-cloud-projector (memory), merge_aligned.py |
| video-ingest | mac | fps/stride, undistort, max-frames | video → frame grid | — | glob3r-integration |
| poses (colmap/gsfm/depthfirst) | mac→2080 | engine, init_min_tri_angle, GPS pairs σ | frames → sparse cloud | reg ≥0.95, 1 model, reproj ≤1.2px | glob3r-approach/integration |
| georef | mac | ENU anchors σ (GPS/baro/ARKit) | cloud → ENU-aligned | ENU ≤4 m | prism-vo-integration |
| depth | mac→2080 | debow affine, ssi mode, conf gate | VGGT depth → depth/+conf/ | wall RMS ≤0.15 m | nsl-slam-integration |
| train (LichtFeld) | 2080 (mac probe) · l4 optional | strategy (mrnf/mcmc), iters, depth/normal/bilateral weights (via config file) | cloud → splat | PSNR, gaussian floor | training-losses-hookpoints, deploy-lichtfeld-cuda-l4 |
| mesh (GW/CoMe) | 2080 · l4 optional | isosurface τ, FMT vs TSDF, confidence weights | splat → mesh | wall RMS ≤0.10 m, chamfer ≤5 cm | meshing-pipeline, gaussianwrapping/come-integration |
| **segment (splatter — exists)** | **l4** · 2080 | **model version/slot**, per-class conf, tile size | input frames → seg overlay + 3D color-seg-on-thermal; **back-training** | class review by operator | §2e; modelaseg/model-playground/thermal-ride-along |
| thermal | mac | boresight H, bilateral drift | mesh → thermal-painted | — | thermal-ride-along |
| fixture | mac | — | mesh/splat → app fixture viewer | scale_source≠none | automation-console-integration |

## 4. Build plan (deltas only)

0. **Standalone app shell + target-agnostic dispatch layer (the frame for everything else).**
   Stand up the standalone Mac app (own window/process; reuse the console's `static/` viewers +
   FLOW render + `local-server.mjs` logic as bundled libraries, not a hosted web page). Build
   the **dispatch layer** with ONE submit/sync contract shared by both GPU targets: a node with
   `where: 2080` or `where: l4` submits its job to that box (SSH/remote exec + artifact sync
   back into the site dir); `where: mac` runs locally; `mac→2080` runs the small variant locally
   and the full variant remotely. Switching 2080↔L4 must be a target dropdown, not a separate
   code path. Node *state* stays derived-from-disk after sync-back, so the rest of the model is
   unchanged.
1. **Extend `stage-manifest.js` FLOW** with `mcap-merge`, `video-ingest`, `depth`, `segment`
   (the seg splatter, §2e), and add `train` (LichtFeld) alongside legacy `brush`; wire edges per
   §1. Add each new node's `state`/`run`/`viewer` **and switchable `where`** (mac | 2080 | l4).
   (Single source — everything else derives.)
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
7. **Segment node = interface for the existing splatter (§2e)**: model slot (insert/update +
   version record) → drive the L4 `modelaseg` worker; multi-input frame review with seg overlay
   (model-playground-style 2×2); 3D POV of color-seg-on-thermal (thermal-ride-along geometry +
   `modela.json`); and the **back-training loop** (operator corrections → label store → retrain
   on `l4`/`2080` → new model version → re-run + before/after compare). Reuse the splatter as-is.

## 5. Reuse map (exact paths)

- Node model / single source: `arachnid-ops/apps/engine/static/stage-manifest.js` (`FLOW`, `STAGES`).
- Runner / API: `arachnid-ops/apps/engine/scripts/local-server.mjs` (`studioRun` :179, `/api/studio/run` :313, `/api/studio/state` :276, `JOBDIR` :146).
- Pipeline: `arachnid-ops/apps/engine/scripts/segment-align/splat_all_v2.sh` (`--only`, `--redo`), `merge_aligned.py`, `make_splat_sample.py`, `poses/`.
- Node editor: FlowForge scratchpad artifact (memory `flowforge-node-editor.md`).
- Trainer: `~/dev/arachnid-lichtfeld` + `docs/10-lichtfeld/*` in this repo.
- Seg splatter (EXISTS — build interface only): `modelaseg` service `:8095` + `build_mesh.py` multi-class → `modela.json` (memory `modelaseg-worker-deploy.md`, `meshworker-l4-deploy.md`); frame-review pattern (memory `model-playground-deploy.md`); back-training/label loop (memory `modelA-tuning-roboflow.md`, `overnight-modelA-build.md`); thermal 3D (memory `thermal-rgb-band-calibration.md` + `docs/30-pipeline/thermal-ride-along.md`).
- Per-node specs/tunables/gates: this repo's `docs/`.

## 6. Open decisions (resolve before/at build)

- **Host surface: DECIDED — standalone app** (not a console mode). Reuse the console's
  `static/` viewers, FLOW render, and `local-server.mjs` runner logic as bundled
  libraries/helpers inside the app; do not require the operator to open the :8797 web page.
  (Wrapper choice — Electron/Tauri/native — is open; pick whatever bundles the existing JS
  viewers + can SSH to the 2080.)
- **Compute topology: DECIDED — Mac client, switchable 2080/L4 backends.** Mac does UI +
  preview + small tests; heavy CUDA nodes dispatch to the **2080 (cheap default)** or **L4
  (pricier, opt-in)** via one target-agnostic dispatch layer (§4.0). The seg splatter lives on
  the L4. Open sub-question: transport (SSH exec + rsync vs. a small job daemon per box) and how
  artifacts sync back into the site dir so state stays derived-from-disk.
- **RTX 2080 reality:** CC 7.5 / ~8–11 GB VRAM — build LichtFeld `CMAKE_CUDA_ARCHITECTURES=75`
  and size batches/tiles to fit; the corpus's L4-scale assumptions (`docs/`) are the ceiling,
  not the target. Is the 2080 always-on and reachable? The L4 is cost-stopped and needs a wake
  step — the L4 target must handle "box asleep" (start, or queue).
- **Seg splatter back-training loop:** where does the label store live and what retrains the
  model (Roboflow vs. local YOLO retrain on 2080/L4)? The splatter inference exists; the
  label→retrain→reload plumbing (§2e.4) is the new code, and the interface must show
  before/after so the operator can confirm a retrain helped.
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

## 8. Take grouping + selection (landed 2026-08-31)

One engine decides "these dumped files are one take": `app/lib/take-groups.mjs`. Everything
routes through it — `ingest-groups.mjs` (`groupClips`/`relatedListingItems` are adapters),
`sources.mjs` (`relatedGroup()` on every provider), the browser (server-decided groups only;
`relatedListingFallback` is gone), and `runners.mjs` `resolveAssembleInputs` (consumes the
confirmed take, refuses conflicts by name).

**Identity = time or place, or both.** Detector ladder, strongest first: container identity
(scan dirs, rosbag2 dirs, Pi `thermal-<ISO>` dirs, S3 scan folders with the part vocabulary
as explicit roles) → same-stem sidecar families (Orin flat dumps) → SRT anchor (wall clock +
GPS window; DJI container `creation_time` is the same clock ±1 s with a bogus `Z` — verified)
→ DJI family/adjacency → role-guarded time clustering. A missing timestamp is never a match;
same-role clips never merge; a location disagreement splits a time-coincident merge.
Under-merge is the designed failure mode (multi-select recovers it); silent over-merge cannot.

**Roles:** explicit metadata (S3 part names, `*.source.json`) > content sniff (magic bytes;
resolution signatures — 640×512/256×192 thermal always wins, DJI-named files trust the
registry) > filename heuristics. The S3 ".mov = thermal" hack survives only as an auditable
fallback.

**Provenance v2:** imports write `*.source.json` with `role`/`roleSource`/`groupId`/
`groupKind` (`camera` kept equal to `role` for v1 readers); `studio-graph.json` `inputs[]`
carries the same fields. `mcap-merge` takes `params.group` (a `tk_…` id); `alignPair` is
dead. **Migration:** v1 sites keep working — groupless inputs are treated as one implicit
take; sites with 2+ groupless takes now refuse with instructions instead of silently picking.

The assembled MCAP carries `/arachnid/calibration` (registry + `align-*.json` overrides) and
honest clock provenance (`t0_clock: aircraft-local-unzoned` + first GPS fix). Known parity
gap: chunks are uncompressed (no JS zstd encoder vendored); the report says so.
