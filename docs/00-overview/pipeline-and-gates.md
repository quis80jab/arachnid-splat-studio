# End-to-end pipeline & gates

`splat_all_v2.sh` — the resumable video→pose→geo→depth→train→mesh→viewer pipeline,
its `poses/` output contract, and the pass/fail gate at every stage. Product end is the
**stripped viewer** (PLY/splat/mesh + THERMAL toggle), not the arachnid-flight operator
console.

## Purpose

"Splats from video keep failing." The current driver, `splat_all_xt2.sh`, is a good
resumable scaffold wired to the wrong parts: COLMAP-CPU poses that fragment on
low-parallax orbit/aerial video, VGGT depth that bows at ~46 cm wall RMS, and Brush 0.3
as a silent black-box trainer. This doc specifies the successor, `splat_all_v2.sh`: the
same `.done`-flag/gate discipline, but with a swappable pose front-end
(`ENGINE=colmap-tuned|gsfm|depthfirst`), an explicit geo and depth-export stage that
writes the shared `poses/` contract, **LichtFeld-Studio CUDA on the L4 as the trainer**
(Brush retired), a meshing stage, and a final **viewer** stage that serves real pipeline
artifacts into the stripped point-cloud / splat view. It is deliberately broad-strokes:
each stage's internals live in a dedicated doc, referenced by path. What this doc owns is
the stage graph, the resume/re-run model, and the gate that each stage must clear before
the next runs.

Per `CONTRACT.md` Viewer fence: this corpus is **not** `https://arachnid-flight.vercel.app`,
not the FLOW rail, not `/api/studio/*`, and not Ops v2 grafting. `:8797` is a **local file
server** for the stripped viewer + artifacts only.

## Current state

`splat_all_xt2.sh` (`arachnid-ops/apps/engine/scripts/segment-align/splat_all_xt2.sh`)
already gets the *shape* right and is the scaffold `splat_all_v2.sh` evolves from:

- **Stages as `.done` files.** Four stages `frames colmap brush fixture`, each guarded by
  a `"$W/.<stage>.done"` sentinel; a stage runs only if its flag is absent
  (`splat_all_xt2.sh:112,121,166,212`). Re-runs skip completed work. v2 renames the last
  stage from `fixture` → `viewer` (product path below).
- **`--redo <stage>` clears that stage and every later stage**, because later stages
  consume earlier output (`splat_all_xt2.sh:100-107`). `--only <site>` restricts to one
  flight (`:79,95`).
- **Preflight fails in seconds, not hours** — every executable, `ffmpeg`, the Python deps,
  and each input video are checked up front (`splat_all_xt2.sh:70-91`).
- **Gates live between stages, before the artifact is installed.** COLMAP must register a
  fraction `MIN_REG_FRAC` (default 0.80) of frames or the site fails
  (`splat_all_xt2.sh:156-162`); the trainer output is gated on a gaussian floor
  `MIN_GAUSSIANS` (default 50000) **and** on not shrinking below the init SfM point count,
  and a collapsed run is explicitly *not* allowed to overwrite the prior good artifact
  (`splat_all_xt2.sh:199-207`).
- **Best-model selection.** The COLMAP mapper emits fragments; the script keeps the model
  with the most *registered images* (not file size) and moves rejects out of `sparse/`
  entirely so nothing downstream wanders into them (`splat_all_xt2.sh:136-154`).
- **Diagnostics are the growth curve, not logs.** Brush is silent headless — `brush.log`
  is always 0 bytes — so the only signal is `gs-<iter>.ply` written every `EXPORT_EVERY`
  steps (`splat_all_xt2.sh:18-20,186-195`). Replacing Brush with LichtFeld (which logs)
  removes this blindness; see `docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md`.

Verification tooling already exists and is reused verbatim (no reinvention):

- `wall_metric.py` — RANSAC the dominant vertical plane in the accumulated cloud, report
  its thickness (wall RMS). Thin wall = geometry closed; thick = smeared.
- `wall_nframes.py` — wall thickness vs frame count, to tell **per-pixel depth noise**
  (thick from one view) from **per-view bias** (thin from one view, thickens as views are
  added — which averaging cannot fix).
- `colmap_geo_report.py` — read `sparse/0` and `sparse_geo` `images.bin`, report recovered
  model→ENU scale, heading, and camera altitudes for cross-check vs telemetry.
- `make_splat_sample.py` — **prior-art fixture glue only** (fake-orbit / CDR-mcap). **Not**
  the long-term viewer contract (`CONTRACT.md` Viewer fence): the stripped viewer loads real
  `poses/` + trained splat/mesh (PLY/SOG/SPZ) and optional thermal appearance.

## What we take / change

We keep the scaffold and swap the guts.

| Kept from `splat_all_xt2.sh` | Changed for `splat_all_v2.sh` |
|---|---|
| `.done`-flag resume, `--redo`/`--only`, preflight, gate-before-install | Stage list becomes `frames poses geo depth train mesh viewer` |
| Best-model-by-registered-images selection | Pose stage is pluggable: `ENGINE=colmap-tuned\|gsfm\|depthfirst` |
| `MIN_REG_FRAC` / `MIN_GAUSSIANS` gates | COLMAP CPU → tuned low-parallax params / Glob3r / depth-first |
| `wall_metric.py`/`wall_nframes.py`/`colmap_geo_report.py` | Brush 0.3 → **LichtFeld CUDA on L4** (logs, depth supervision, pose refine) |
| Growth-curve `gs-<iter>.ply` checkpoints | Explicit `geo` + `depth` stages emit the `poses/` contract |
| — | New `mesh` stage (GaussianWrapping + CoMe, CUDA on L4) |
| `make_splat_sample.py` cited as prior-art only | Last stage `fixture` → **`viewer`**: load real PLY/splat/mesh + THERMAL toggle; `:8797` = file server only |

We **do not** port anything to Metal in this pipeline — the CUDA-on-L4 trainer is what we
ship, and it becomes the parity oracle for the future port
(`docs/00-overview/FUTURE-metal-port.md`). We do **not** re-derive pose/depth/mesh
internals here; those are owned by the docs referenced per stage below. We do **not** wire
FLOW, `/api/studio/*`, maps/OSM, bag/S3, INSPECT PiP, or arachnid-flight into this pipeline.

## Design

### Stage graph

```
                 ENGINE = colmap-tuned | gsfm | depthfirst
                                   │
  video ──frames──► images/ ──poses──► sparse/0/*.bin ──geo──► meta/geo.json
                                                    │                  │
                                                    └────── depth ─────┤
                                                                       ▼
                                          poses/ CONTRACT  (images + sparse + depth + conf + meta)
                                                                       │
                                                        train (LichtFeld CUDA, L4)
                                                                       │
                                                                  <site>.ply
                                                                       │
                                                          mesh (GW + CoMe, CUDA, L4)
                                                                       │
                                                                  <site>.mesh.ply
                                                                       │
                                              viewer ──► stripped viewer loads
                                                         poses/ + PLY/splat/mesh
                                                         + THERMAL toggle
                                                         (:8797 = local file server only)
```

Stages, in order: `frames poses geo depth train mesh viewer`. Each writes a
`"$W/.<stage>.done"` sentinel and is skipped if the flag exists. `--redo <stage>` clears
that stage's flag **and every later stage's flag**, since later stages consume earlier
output — identical to `splat_all_xt2.sh:100-107`, extended to the new stage list.

### Per-stage summary (internals live in the linked docs)

1. **`frames`** — `ffmpeg -vf "fps=$fps,scale=1920:-2"` → `images/%04d.jpg`, exactly as
   `splat_all_xt2.sh:112-117`. fps chosen for ~240-280 frames/flight. Unchanged.

2. **`poses`** — pluggable front-end selected by `ENGINE`, all three emitting the **same**
   `sparse/0/{cameras,images,points3D}.bin`:
   - `colmap-tuned` — COLMAP with the low-parallax fix (`init_min_tri_angle` 16→~3, proven
     params from `/Users/ben/Downloads/arachnid-thermal/scripts/slam_aerial.sh`). Default.
   - `gsfm` — Glob3r-style global SfM from released parts; see
     `docs/20-references/glob3r-integration.md` (`gsfm.py`, reuses
     `arachnid-ops/apps/engine/scripts/segment-align/vggt_run.py`).
   - `depthfirst` — depth-centric SLAM for D455/iPad captures; see
     `docs/20-references/nsl-slam-integration.md`.

3. **`geo`** — GPS/ENU georeference. Reuses
   `arachnid-ops/apps/engine/scripts/segment-align/colmap_pairs_geo.sh`; writes
   `meta/geo.json`. Optional PRISM-VO-style photometric pose polish with the gauge held by
   GPS/ARKit/D455 priors (`docs/20-references/prism-vo-integration.md`).

4. **`depth`** — export per-frame metric depth + confidence into the contract
   (`depth/%04d.png`, `conf/%04d.png`) with the per-frame affine `(a,b)` recorded in
   `meta/frames.json`. De-bowing to fix VGGT's 46 cm error is owned by
   `docs/20-references/nsl-slam-integration.md`; base depth from
   `arachnid-ops/apps/engine/scripts/segment-align/vggt_run.py`.

5. **`train`** — **LichtFeld-Studio, CUDA build, on the L4** (`atl4s-l4-vm-1`,
   34.47.6.187). Ingests `sparse/0/*.bin` directly via the COLMAP loader; depth/conf
   supervise via the depth-loss hookpoint. Strategy defaults to `mrnf`
   (`src/core/include/core/parameters.hpp:159` in the fork). Outer train loop at
   `src/training/trainer.cpp:7542` (`Trainer::train`); strategy registry at
   `src/training/strategies/strategy_factory.cpp:31`. See
   `docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md` and
   `docs/10-lichtfeld/training-losses-hookpoints.md`. Emits `<site>.ply`.

6. **`mesh`** — occupancy-isosurface + confidence meshing (GaussianWrapping + CoMe), CUDA
   on the L4. See `docs/30-pipeline/meshing-pipeline.md`. Emits `<site>.mesh.ply`.

7. **`viewer`** — open the **stripped viewer** on the site tree: real `poses/` + trained
   splat/mesh (PLY/SOG/SPZ) and the THERMAL toggle that recolors the same RGB geometry
   from boresight-warped thermal appearance. Source cite (do not graft the flight site):
   `orin-drone/flight-ui-static/static/scan-viewer.js` (`__arachnidSetThermal` /
   scan-inspect thermal-on-geometry); engine counterpart `pc-renderer.js`. Host locally on
   `:8797` **only as a file server** for that viewer + pipeline artifacts. Thermal
   appearance detail: `docs/30-pipeline/thermal-ride-along.md`.
   `make_splat_sample.py` is **not** this stage's product path — prior-art fixture glue
   only (`CONTRACT.md` Viewer fence).

### The `poses/` output contract (single source of truth downstream)

Every pose front-end (`colmap-tuned | gsfm | depthfirst`) emits this **identical** layout,
so the trainer and mesher never care which engine produced it (copied verbatim from
`CONTRACT.md`):

```
<site>/
  images/
  sparse/0/{cameras,images,points3D}.bin   # COLMAP binary — LichtFeld loader ingests directly
  depth/%04d.png     # 16-bit mm, 0=invalid, metric after per-frame affine
  conf/%04d.png      # 8-bit confidence
  meta/geo.json      # enu_origin_llh, T_enu_from_model, scale_source: gps|arkit|d455|none, gps_sigma_m
  meta/frames.json   # per-frame: timestamp, srt gps/baro, depth affine (a,b), pose_source
```

Field notes (verbatim field names from the contract; do not rename):

- `meta/geo.json`: `enu_origin_llh`, `T_enu_from_model`, `scale_source` ∈
  `gps|arkit|d455|none`, `gps_sigma_m`.
- `meta/frames.json`: per-frame `timestamp`, `srt gps/baro`, depth affine `(a,b)`,
  `pose_source`.
- `sparse/0/{cameras,images,points3D}.bin` is COLMAP binary and is what the `poses`
  and `train` gates read (`colmap model_analyzer`, `colmap_geo_report.py`).
- `depth` is 16-bit millimetres, `0=invalid`, and is metric only **after** applying the
  per-frame affine `(a,b)` recorded in `frames.json`.

The `geo` stage writes `meta/geo.json`; the `depth` stage writes `depth/`, `conf/`, and the
`(a,b)` affine into `meta/frames.json`; the `poses` stage writes `images/` and `sparse/0/`.

### GATES table

Each gate runs **after its stage, before the next stage consumes the output** (the
gate-before-install rule from `splat_all_xt2.sh:198-207`). A failed gate fails the site and
does not overwrite the prior good artifact. Tools cited by path; all live in
`arachnid-ops/apps/engine/scripts/segment-align/` unless noted.

| Stage | Gate | Tool | Target (pass) |
|---|---|---|---|
| **poses** | Registered fraction | `colmap model_analyzer` via `regcount()` (`splat_all_xt2.sh:68`) | ≥ `MIN_REG_FRAC` (0.80) of frames registered |
| **poses** | Model count | best-model selection (`splat_all_xt2.sh:136-154`) | exactly **1** kept model in `sparse/0`; rejects moved to `sparse-rejected/` |
| **poses** | Mean reprojection error | `colmap model_analyzer` (Mean reprojection field) | ≤ 1.0 px |
| **geo** | ENU alignment | `colmap_geo_report.py` (`model→ENU scale`, camera ENU residual vs telemetry) | median GPS/ENU residual ≤ 1.0 m (improving on today's 2.4–4.3 m) |
| **depth** | Corrected wall RMS | `wall_metric.py` (+ `wall_nframes.py` to attribute per-pixel vs per-view) | ≤ **0.15 m** (baseline 0.46 m); `wall_nframes.py` must show a **thin single-view** wall (per-pixel, not per-view bias) |
| **train** | Gaussian floor / growth | `plycount()` (`splat_all_xt2.sh:61-65`) + LichtFeld growth log | ≥ `MIN_GAUSSIANS` (50000) **and** ≥ init SfM point count; growth curve monotone, no collapse |
| **mesh** | Wall RMS | `wall_metric.py` on the meshed cloud | ≤ **0.10 m** |
| **mesh** | Chamfer distance | `mesh_chamfer` (see `docs/30-pipeline/parity-and-e2e-verification.md`) | ≤ **5 cm** |

Tunables are environment overrides, mirroring `splat_all_xt2.sh:34-36`
(`MIN_REG_FRAC`, `MIN_GAUSSIANS`, `EXPORT_EVERY`). New knobs: `ENGINE`
(default `colmap-tuned`), `MAX_REPROJ_PX` (1.0), `MAX_GEO_RESID_M` (1.0),
`MAX_WALL_RMS_DEPTH_M` (0.15), `MAX_WALL_RMS_MESH_M` (0.10), `MAX_CHAMFER_M` (0.05).

The `viewer` stage has no numeric gate: it is loadability of gated artifacts into the
stripped viewer (PLY/splat/mesh present under the site tree, THERMAL toggle wired to
appearance only). End-to-end proof:
`docs/30-pipeline/parity-and-e2e-verification.md`.

### Resumability & the `.done`-flag philosophy

The pipeline is a chain of idempotent stages, each with one sentinel file. The invariants:

1. **A stage runs iff its `.done` flag is absent.** Completing a stage `touch`es
   `"$W/.<stage>.done"` (`splat_all_xt2.sh:117,162,208,217`). A killed or crashed run
   leaves the flag unset, so the next invocation resumes at exactly the failed stage — no
   bookkeeping, the filesystem is the state.

2. **Each stage is independently re-runnable** via `--redo <stage>`, which clears that
   stage's flag *and every later stage's flag*, because output flows forward
   (`splat_all_xt2.sh:100-107`). For `splat_all_v2.sh` the cascade is:
   `frames → poses → geo → depth → train → mesh → viewer`. Re-running `poses` therefore
   invalidates `geo`, `depth`, `train`, `mesh`, and `viewer`; re-running `train` leaves
   `poses/geo/depth` intact and only re-does `train`+`mesh`+`viewer`. This is what lets an
   operator swap `ENGINE` and re-pose without re-extracting frames, or re-mesh without
   re-training.

3. **Gate before install.** A stage computes its artifact to a staging/temp location,
   runs its gate, and only then installs — a collapsed or failed result never overwrites
   the last good artifact and never sets the `.done` flag (`splat_all_xt2.sh:198-207`).
   Failure is recorded (`FAILED_SITES`) and the script continues to the next site,
   exiting non-zero at the end (`splat_all_xt2.sh:57-58,227-233`).

4. **Preflight before any work.** Executables, `ffmpeg`, Python deps, input videos, and
   (v2) L4 reachability + `ENGINE` validity are checked up front so a bad config fails in
   seconds (`splat_all_xt2.sh:70-91`).

5. **`--only <site>`** scopes a run to one flight; the flag set is per-site under `"$W"`,
   so flights resume independently.

Because the trainer moves from Brush (silent) to LichtFeld (logs + checkpoints), the
`train` stage gains real diagnostics on top of the growth curve — the gate keeps the same
floor/no-shrink logic but now also has a log to read (see
`docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md`).

## Interfaces & contract touchpoints

- **Writes the full `poses/` contract**: `poses` → `images/`, `sparse/0/*.bin`; `geo` →
  `meta/geo.json` (`enu_origin_llh`, `T_enu_from_model`, `scale_source`, `gps_sigma_m`);
  `depth` → `depth/%04d.png`, `conf/%04d.png`, and `(a,b)` + `pose_source` +
  `timestamp` + `srt gps/baro` into `meta/frames.json`.
- **Reads the contract**: `train` (LichtFeld COLMAP loader ingests `sparse/0/*.bin`;
  depth/conf feed the depth-loss hook), `mesh`, `viewer` (loads `poses/` + export
  PLY/splat/mesh directly).
- **LichtFeld drivers**: strategy `mrnf` default (`parameters.hpp:159`); train entry
  `trainer.cpp:7542`; strategy registry `strategy_factory.cpp:31`. Flags/hooks detailed in
  `docs/10-lichtfeld/automation-console-integration.md` and
  `docs/10-lichtfeld/training-losses-hookpoints.md`.
- **Reused ARACHNID scripts** (all under
  `arachnid-ops/apps/engine/scripts/segment-align/` unless noted):
  `splat_all_xt2.sh` (scaffold), `vggt_run.py` (depth base), `colmap_pairs_geo.sh` (geo),
  `wall_metric.py`, `wall_nframes.py`, `colmap_geo_report.py` (gates);
  `make_splat_sample.py` (prior-art fixture glue only — not the viewer load path);
  `/Users/ben/Downloads/arachnid-thermal/scripts/slam_aerial.sh` (low-parallax COLMAP
  params for `colmap-tuned`).
- **Viewer (not flight console)**: stripped point-cloud / splat view + THERMAL toggle;
  `:8797` hosts files only. Deny: FLOW rail, `local-server.mjs` `/api/studio/*`, maps/OSM,
  bag/S3, INSPECT PiP, Ops v2, `https://arachnid-flight.vercel.app` as product UI.
  End-to-end proof: `docs/30-pipeline/parity-and-e2e-verification.md`.

## Risks & open questions

- **Three engines, one contract.** `gsfm`/`depthfirst` must emit COLMAP-binary `sparse/0`
  and the same depth/geo sidecars as `colmap-tuned`; any drift breaks the "trainer never
  cares which engine" promise. Contract conformance should itself be a cheap gate (files
  present, `images.bin` parses) before the `poses` metric gate.
- **Mean-reprojection target is provisional.** 1.0 px is a starting threshold; tuned
  low-parallax COLMAP and Glob3r may need different bars. Calibrate on the four XT2 flights
  before freezing.
- **`mesh_chamfer` needs ground truth.** Chamfer ≤5 cm assumes a reference mesh; for field
  scans without one, the mesh gate leans on `wall_metric.py` ≤0.10 m. Owner:
  `docs/30-pipeline/meshing-pipeline.md` / `parity-and-e2e-verification.md`.
- **L4 as a hard dependency.** `train` and `mesh` now require the L4 VM; preflight must
  check reachability or the pipeline should stage-halt gracefully at `depth` (contract is
  complete and portable at that point).
- **Depth gate attribution.** `wall_nframes.py` distinguishes per-pixel noise from
  per-view bias; if de-bowing only reduces per-pixel RMS but leaves per-view bias, the
  0.15 m gate can pass while geometry is still wrong. Read both numbers, not just the
  aggregate.
- **Viewer fence drift.** Any sentence that only makes sense on the flight site (FLOW,
  `/api/studio`, map chrome) is out of scope for this corpus — delete it; do not extend
  `viewer` toward arachnid-flight.

## Citations

- `arachnid-ops/apps/engine/scripts/segment-align/splat_all_xt2.sh` — scaffold: `.done`
  flags `:112,121,166,212`; touch `:117,162,208,217`; `--redo` cascade `:100-107`;
  `--only` `:79,95`; preflight `:70-91`; `regcount` `:68`; `plycount` `:61-65`;
  best-model selection `:136-154`; reg-fraction gate `:156-162`; gaussian gate
  `:198-207`; failure handling `:57-58,227-233`; tunables `:34-36`; frames `:112-117`;
  prior `fixture`/snapshots stage `:212-222` (v2 replaces with stripped `viewer`);
  Brush-silent note `:18-20,186-195`.
- `arachnid-ops/apps/engine/scripts/segment-align/wall_metric.py` — vertical-plane wall RMS.
- `arachnid-ops/apps/engine/scripts/segment-align/wall_nframes.py` — per-pixel vs per-view attribution.
- `arachnid-ops/apps/engine/scripts/segment-align/colmap_geo_report.py` — model→ENU scale + camera ENU.
- `arachnid-ops/apps/engine/scripts/segment-align/make_splat_sample.py` — prior-art fixture
  glue only (not the viewer contract).
- `arachnid-ops/apps/engine/scripts/segment-align/vggt_run.py` — VGGT depth base.
- `arachnid-ops/apps/engine/scripts/segment-align/colmap_pairs_geo.sh` — GPS/ENU georef.
- `/Users/ben/Downloads/arachnid-thermal/scripts/slam_aerial.sh` — low-parallax COLMAP params.
- `orin-drone/flight-ui-static/static/scan-viewer.js` — stripped viewer + THERMAL toggle
  source cite only (`__arachnidSetThermal`); do not graft arachnid-flight.
- Fork `~/dev/arachnid-lichtfeld` (branch `metal-port`): `src/training/trainer.cpp:7542`
  (`Trainer::train`); `src/training/strategies/strategy_factory.cpp:31`
  (`register_builtins`); `src/core/include/core/parameters.hpp:159` (default strategy
  `mrnf`); `src/io/loader_service.cpp:32` (COLMAP/PLY loader registration).
- `CONTRACT.md` — `poses/` output contract, glossary, Viewer fence, verified reference summaries.
- `~/.claude/plans/we-are-having-so-snoopy-alpaca.md` — program plan / prior art.
- Sibling docs: `docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md`,
  `docs/10-lichtfeld/training-losses-hookpoints.md`,
  `docs/10-lichtfeld/automation-console-integration.md`,
  `docs/20-references/glob3r-integration.md`,
  `docs/20-references/nsl-slam-integration.md`,
  `docs/20-references/prism-vo-integration.md`,
  `docs/30-pipeline/meshing-pipeline.md`,
  `docs/30-pipeline/thermal-ride-along.md`,
  `docs/30-pipeline/parity-and-e2e-verification.md`,
  `docs/00-overview/FUTURE-metal-port.md`.
