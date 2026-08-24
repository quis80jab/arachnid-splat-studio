# How the five references fit together

The five research references (Glob3r, NSL-SLAM, PRISM-VO, GaussianWrapping, CoMe) each own
one job in the new video→pose→depth→train→mesh pipeline, and they compose into a single flow
through two shared seams — the `poses/` output contract and a per-Gaussian confidence
accumulator — ending at a **stripped point-cloud / splat Viewer** plus THERMAL toggle, with
no functional overlap and no flight-console / FLOW graft.

## Purpose

"Splats from video keep failing" is not one bug; it is three failures stacked (poses, depth,
trainer — see `CONTRACT.md`). No single reference fixes all three, and naively bolting all
five on would double up the pose stage and fight over the mesh stage. This doc is the map:
which reference solves which measured failure, where it plugs in, and how the outputs hand off
so the LichtFeld trainer and the mesher never have to know which engine produced their input.
The composed pipeline's human-visible end is the stripped Viewer (real `poses/` + trained
splat/mesh PLY/SOG/SPZ, optional THERMAL recolor) — not arachnid-flight, the FLOW rail, or
`make_splat_sample.py` CDR as product UI (`CONTRACT.md` viewer fence). Per-reference
internals live under `docs/20-references/`; this is the "how they fit together" synthesis.

## Current state

We adopt **LichtFeld-Studio as-is (CUDA, on the L4) as the trainer**, replacing Brush, and
build a video→pose front-end, a depth-supervision bridge, and meshing around it. The five
references are the raw material for those three new pieces. Their verified status (from
`CONTRACT.md`, fetched 2026-08-24):

| Reference | Solves | Pipeline stage | Code status |
|-----------|--------|----------------|-------------|
| **Glob3r** | Low-parallax pose fragmentation | pose front-end (`gsfm`) | placeholder / reproduce from released parts (VGGT/Pi3 + RoMa v2 + GLOMAP/Instant-SfM) |
| **NSL-SLAM** | Bowed/unreliable depth; pose drift on depth-rich capture | depth-primary pose + depth de-bowing | not indicated |
| **PRISM-VO** | Residual pose error + monocular scale ambiguity | photometric pose polish + metric anchoring | not mentioned |
| **GaussianWrapping** | No watertight mesh from a splat | occupancy-isosurface meshing | released (PyTorch + custom CUDA) |
| **CoMe** | Untrustworthy geometry in weak regions; unbounded-scene mesh | confidence framework + training-time geometry losses + FMT meshing | released (PyTorch + CUDA 12.1) |

The trainer they all feed is the LichtFeld tree at the fork `~/dev/arachnid-lichtfeld`
(branch `metal-port`): the outer training loop lives in `src/training/trainer.cpp`, the
strategy registry in `src/training/strategies/strategy_factory.cpp:31`
(`register_builtins()`), the default `mrnf` strategy in
`src/core/include/core/parameters.hpp:159`, the COLMAP/PLY loader registration in
`src/io/loader_service.cpp:32`, and the PLY export API in
`src/io/include/io/exporter.hpp:59` (`save_ply`). These are the surfaces every reference's
output ultimately lands on. Always re-verify against the fork before citing.

## What we take / change

Three of the five (Glob3r, NSL-SLAM, PRISM-VO) are **pose/depth producers**; two
(GaussianWrapping, CoMe) are **mesh producers**. That split is the whole reason they compose
cleanly — the two groups meet only at the trainer, through the contract. Concretely:

- **Glob3r → the default pose front-end.** We take its global-SfM structure (foundation-model
  priors → dense correspondences in overlapping windows → global association graph →
  rotation/translation averaging → BA). We do **not** wait for its unconfirmed code release;
  we reproduce it from released parts, reusing our existing `vggt_run.py` for the foundation
  prior. This directly attacks the low-parallax trap that fragments COLMAP into multiple
  models (~4° real parallax vs COLMAP's 16° `init_min_tri_angle` default).

- **NSL-SLAM → depth-primary pose + depth de-bowing.** We take the idea that dense metric
  depth is the *primary* tracking signal and sparse visual correspondence is the fallback for
  degenerate cases. This is the path we use when capture carries real depth (D455 / iPad
  LiDAR) and is also where we fix the VGGT bow (~1%-of-range, 46 cm wall RMS → target
  ≤15 cm). We take the mono-prior-into-structured-light fusion idea, not the structured-light
  hardware assumption.

- **PRISM-VO → photometric pose polish + metric anchoring.** We take its photometric
  sliding-window bundle adjustment (joint pose + inverse-depth) and its metric-scale recovery.
  We **do not** have a plenoptic camera, so we drop the plenoptic front-end entirely and
  substitute GPS/ARKit/D455 as the scale anchor that PRISM-VO gets from plenoptic focus.

- **GaussianWrapping → occupancy-isosurface meshing.** We take its reading of Gaussians as
  oriented surface elements and its watertight extraction (occupancy isosurface at
  transmittance τ=0.5; Primal Adaptive Meshing). This runs as CUDA on the L4, alongside the
  trainer.

- **CoMe → the confidence framework + training-time geometry losses + FMT meshing.** We take
  its confidence signal (from rendering quality) that dynamically balances photometric vs
  geometric losses, its color-variance / normal-variance auxiliary losses (activated ~iter
  15k), and Fast Marching Tetrahedra for unbounded scenes. CoMe is the reference that reaches
  *back into training* — it is not only a mesher.

Deliberate non-goals: we do not run more than one pose engine per site (they are selectable,
not stacked — see the seam below); we do not use PRISM-VO's plenoptic path; we do not block on
Glob3r's or the SLAM/VO code releases; we do not graft `https://arachnid-flight.vercel.app`,
Pipeline Studio FLOW, maps/OSM, telemetry, bag/S3, INSPECT PiP, or `:8797` `/api/studio/*`
job APIs as the product surface; and everything Metal is deferred to
`docs/00-overview/FUTURE-metal-port.md`.

## Design

### The pipeline, and where each reference lands

```
 video (drone / handheld / D455 / iPad)
        │
        ▼
 ┌───────────────────────── POSE FRONT-END ──────────────────────────┐
 │  selectable engine → all emit the SAME poses/ contract            │
 │                                                                    │
 │   colmap-tuned         gsfm  ◄── Glob3r        depthfirst ◄── NSL-SLAM
 │   (legacy fallback)    (global SfM, default)   (depth-primary)     │
 │                             │                        │             │
 │                             └────────┬───────────────┘             │
 │                                      ▼                             │
 │                        PRISM-VO photometric polish                 │
 │                        + GPS/ARKit/D455 metric anchor              │
 └──────────────────────────────────────┬─────────────────────────────┘
                                         │  poses/ contract
                                         ▼
        sparse/0/*.bin  +  depth/*.png  +  conf/*.png  +  meta/*.json
                                         │
                                         ▼
 ┌──────────────────── TRAINER (LichtFeld, CUDA, L4) ────────────────┐
 │  ingests COLMAP-binary sparse + depth/conf sidecars                │
 │  depth & normal supervision weighted by conf   ◄── CoMe confidence │
 │  accumulates per-Gaussian confidence during training              │
 └──────────────────────────────────────┬─────────────────────────────┘
                                         │  trained splat + per-Gaussian conf
                                         ▼
 ┌──────────────────────── MESHER (CUDA, L4) ────────────────────────┐
 │  GaussianWrapping occupancy isosurface (τ=0.5) + PAM              │
 │  CoMe FMT (unbounded) / TSDF (synthetic)      ◄── CoMe            │
 │  both consume the shared per-Gaussian confidence                  │
 └──────────────────────────────────────┬─────────────────────────────┘
                                         │  mesh .ply + trained splat (PLY/SOG/SPZ)
                                         ▼
 ┌─────────────── STRIPPED VIEWER (not flight console) ──────────────┐
 │  point-cloud / splat view + THERMAL toggle on same RGB geometry   │
 │  cite: scan-viewer.js / __arachnidSetThermal; pc-renderer.js      │
 │  :8797 = local file server for viewer + artifacts only            │
 └───────────────────────────────────────────────────────────────────┘
```

Read top to bottom, the failure→fix chain is: Glob3r kills pose fragmentation; NSL-SLAM
supplies metric depth and de-bows it; PRISM-VO polishes the residual pose error and pins the
scale; the LichtFeld trainer turns that into a splat under CoMe-style confidence-weighted
supervision; GaussianWrapping + CoMe turn the splat into a watertight mesh; the stripped
Viewer loads real `poses/` + splat/mesh and toggles THERMAL appearance — not the flight
operator console.

### The three seams that make them compose

**Seam 1 — the `poses/` output contract (pose stage → trainer).** This is the single source
of truth downstream (verbatim from `CONTRACT.md`). Every pose front-end — whether
`colmap-tuned`, `gsfm` (Glob3r), or `depthfirst` (NSL-SLAM) — emits the identical layout, so
the trainer and mesher never care which engine produced it:

```
<site>/
  images/
  sparse/0/{cameras,images,points3D}.bin   # COLMAP binary — LichtFeld loader ingests directly
  depth/%04d.png     # 16-bit mm, 0=invalid, metric after per-frame affine
  conf/%04d.png      # 8-bit confidence
  meta/geo.json      # enu_origin_llh, T_enu_from_model, scale_source: gps|arkit|d455|none, gps_sigma_m
  meta/frames.json   # per-frame: timestamp, srt gps/baro, depth affine (a,b), pose_source
```

This seam is why Glob3r, NSL-SLAM and PRISM-VO are interchangeable/stackable rather than
competing: they are three ways to *fill the same directory*. `pose_source` in
`meta/frames.json` records which one produced each frame, and PRISM-VO runs as a polish pass
that rewrites `sparse/0` in place after the primary engine, updating `pose_source`. Full field
semantics: `docs/00-overview/pipeline-and-gates.md` and `docs/10-lichtfeld/io-and-dataset-contract.md`.

**Seam 2 — the depth/conf sidecars (depth references → trainer supervision).** `depth/*.png`
(16-bit mm, metric after the per-frame affine `(a,b)` in `meta/frames.json`) and `conf/*.png`
(8-bit) are the exact bytes NSL-SLAM's de-bowed depth is written to, and the exact bytes CoMe's
confidence framework consumes to weight depth/normal losses at training time. NSL-SLAM writes
this seam; CoMe reads it. Neither reference has to know the other exists — the sidecar files
are the contract between them. The trainer-side supervision hookpoints are detailed in
`docs/10-lichtfeld/training-losses-hookpoints.md`.

**Seam 3 — the per-Gaussian confidence accumulator (trainer ↔ mesher, shared by CoMe on both
ends).** CoMe's confidence is not only a training-time loss weight; it is accumulated *per
Gaussian* over training and then read by the mesher. This one number, living on each Gaussian,
is what lets supervision and meshing agree on which geometry to trust: high-confidence
Gaussians get geometry-emphasized loss during training AND drive isosurface/FMT extraction
during meshing; low-confidence ones lean on photometric loss and are down-weighted in the
mesh. This accumulator is the seam where the two CoMe roles (training loss framework, FMT
mesher) meet the GaussianWrapping occupancy extractor. Details:
`docs/20-references/come-integration.md` and `docs/30-pipeline/meshing-pipeline.md`.

### Where two references cooperate (not just hand off)

Two pairs do more than pass files — they combine on the same stage:

1. **NSL-SLAM depth feeds CoMe confidence.** NSL-SLAM produces de-bowed metric depth (Seam 2).
   CoMe's confidence framework then decides, per region, how much to trust that depth vs the
   photometric signal during training. Where NSL-SLAM is confident and de-bowed, CoMe lets
   geometry dominate; where depth is missing (`0=invalid`) or noisy, CoMe falls back to
   photometric loss. The two together are what turn "46 cm bowed wall" into a metric surface
   the trainer can honor. This is the depth-references axis: NSL-SLAM makes the depth *correct*,
   CoMe makes the trainer *trust it in the right places*.

2. **GaussianWrapping + CoMe combine in the mesher.** They are not two alternative meshers we
   pick between; they are one mesher with two cooperating extractors. GaussianWrapping's
   occupancy isosurface (τ=0.5) + PAM is the primary watertight extractor for bounded objects;
   CoMe's FMT handles unbounded scenes (with TSDF for synthetic), and CoMe's per-Gaussian
   confidence weights the occupancy field so both extractors ignore the same untrustworthy
   Gaussians. The unified meshing design (v1 TSDF → v2 occupancy + FMT + PAM, with exit
   metrics) is `docs/30-pipeline/meshing-pipeline.md`.

### Why there is no overlap

The obvious risk in folding five references together is duplicated work. The map avoids it by
role, not by luck:

- **Only one reference is the primary pose engine at a time.** Glob3r (`gsfm`) is the default;
  NSL-SLAM (`depthfirst`) is chosen when the capture is depth-rich; `colmap-tuned` is the
  legacy fallback. They are selectable engines behind one contract, never summed.
- **PRISM-VO is a *polish* pass, not a pose engine.** It refines whatever the primary engine
  produced and pins metric scale; it never competes to produce the initial poses. It occupies
  the "after primary, before trainer" slot alone.
- **Depth correction (NSL-SLAM) and depth *trust* (CoMe) are different jobs.** One writes the
  sidecar; the other weights it. No overlap.
- **Occupancy meshing (GaussianWrapping) and unbounded-scene meshing (CoMe FMT) cover
  disjoint regimes** and share the confidence field rather than re-deriving geometry.

## Interfaces & contract touchpoints

- **`poses/` contract (Seam 1, verbatim from `CONTRACT.md`):** all three pose references write
  `sparse/0/{cameras,images,points3D}.bin`, `meta/geo.json`, `meta/frames.json`. PRISM-VO
  rewrites `sparse/0` in place and updates `pose_source`. NSL-SLAM additionally writes
  `depth/*.png` + `conf/*.png` (Seam 2).
- **Trainer ingestion:** the COLMAP-binary `sparse/0` is loaded directly by the LichtFeld
  loader registered at `src/io/loader_service.cpp:32`; depth/conf sidecars drive supervision
  in the training loop (`src/training/trainer.cpp`), strategy selected via
  `src/training/strategies/strategy_factory.cpp:31` (default `mrnf`,
  `src/core/include/core/parameters.hpp:159`). Loss hookpoints: `docs/10-lichtfeld/training-losses-hookpoints.md`.
- **Per-Gaussian confidence (Seam 3):** accumulated during training, consumed by both mesher
  extractors; the final splat is exported via `save_ply` (`src/io/include/io/exporter.hpp:59`)
  (and sibling SOG/SPZ exports) for the stripped Viewer.
- **Viewer (allow):** cite `orin-drone/flight-ui-static/static/scan-viewer.js` + engine
  counterpart `pc-renderer.js` + THERMAL (`__arachnidSetThermal` / scan-inspect
  thermal-on-geometry). Host `:8797` only as a local file server for that Viewer + pipeline
  artifacts. The Viewer loads real `poses/` + trained splat/mesh (PLY/SOG/SPZ) and optional
  thermal appearance (`docs/30-pipeline/thermal-ride-along.md`).
- **Viewer fence (deny):** do not specify wiring, grafting, or depending on
  `https://arachnid-flight.vercel.app`, maps/OSM, fleet/mission UI, telemetry, bag/S3
  `arachnid-flight-bags`, mesh-worker HTTP, iPad/Orin live thermal feed, INSPECT PiP,
  Pipeline Studio FLOW rail, `local-server.mjs` `/api/studio/*` job APIs, or Ops v2. If a
  sentence would only make sense on the flight site, delete it (`CONTRACT.md` viewer fence).
- **Existing ARACHNID assets reused (cite, do not reinvent — from `CONTRACT.md`):**
  `arachnid-ops/apps/engine/scripts/segment-align/` (`splat_all_xt2.sh` scaffold with
  `.done`/gates, `vggt_run.py` for the Glob3r foundation prior, `colmap_pairs_geo.sh` for
  GPS/ENU georef, `fuse_thermal_rgb_cams.py`, `tsdf_fuse.py`, verification
  `wall_metric.py`/`colmap_geo_report.py`); the pose engines land in
  `arachnid-ops/apps/engine/scripts/poses/`; `slam_aerial.sh`
  (`/Users/ben/Downloads/arachnid-thermal/scripts/slam_aerial.sh`) supplies proven
  low-parallax COLMAP params for the `colmap-tuned` fallback. `make_splat_sample.py` is
  **prior-art fixture glue only** (fake-orbit / CDR-mcap for old QA) — not the long-term
  Viewer contract.
- **Dedicated docs (per-reference internals live here, not in this overview):**
  `docs/20-references/glob3r-approach.md`, `glob3r-integration.md`, `nsl-slam-approach.md`,
  `nsl-slam-integration.md`, `prism-vo-approach.md`, `prism-vo-integration.md`,
  `gaussianwrapping-approach.md`, `gaussianwrapping-integration.md`, `come-approach.md`,
  `come-integration.md`; unifying flow in `docs/30-pipeline/meshing-pipeline.md`,
  `docs/30-pipeline/thermal-ride-along.md`, and `docs/00-overview/pipeline-and-gates.md`.

## Risks & open questions

- **Two unreleased pose references.** Glob3r code is placeholder/unconfirmed and NSL-SLAM /
  PRISM-VO releases are not indicated. The composition assumes we can reproduce all three from
  described parts. If reproduction of `gsfm` (Glob3r) stalls, the contract still holds and
  `colmap-tuned` + PRISM-VO polish is the fallback path — but the low-parallax fix degrades.
- **Confidence-signal coherence across references (Seam 3).** CoMe's confidence is defined
  from rendering quality; NSL-SLAM's depth confidence (`conf/*.png`) is a different quantity.
  We treat them as distinct inputs, but the mapping from NSL-SLAM's `conf` sidecar into CoMe's
  in-training accumulator needs a defined transfer function — open, owned by
  `docs/20-references/come-integration.md`.
- **PRISM-VO metric anchor vs GPS accuracy.** Substituting GPS/ARKit/D455 for plenoptic focus
  only recovers scale as well as the anchor allows (GPS/ENU currently 2.4–4.3 m median). The
  `gps_sigma_m` field must gate whether PRISM-VO's scale is trusted; anchor selection logic is
  in `docs/20-references/prism-vo-integration.md`.
- **Mesher regime boundary.** The GaussianWrapping-vs-CoMe-FMT split by bounded/unbounded is a
  heuristic; scenes that straddle it (a large object in an open field) need a decision rule.
  Open, owned by `docs/30-pipeline/meshing-pipeline.md`.
- **Two custom-CUDA meshers on one L4.** GaussianWrapping and CoMe each ship custom CUDA
  kernels (different toolkit expectations — CoMe pins CUDA 12.1); co-installing both on the L4
  alongside the LichtFeld CUDA-12.8 trainer is a build/ABI risk tracked in
  `docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md`.
- **Viewer scope creep.** Any sentence that only makes sense on arachnid-flight / FLOW / bags
  belongs deleted — keep the composition pointed at the stripped Viewer + THERMAL toggle only
  (`CONTRACT.md` viewer fence).

## Citations

- `CONTRACT.md` — verified reference summaries (Glob3r, NSL-SLAM, PRISM-VO, GaussianWrapping,
  CoMe), the `poses/` output contract (fields cited verbatim), glossary **Viewer**, viewer
  fence allow/deny, measured root causes, reusable ARACHNID assets (`make_splat_sample.py` as
  prior-art fixture glue only).
- Viewer sources (cite, do not graft site): `orin-drone/flight-ui-static/static/scan-viewer.js`,
  engine counterpart `pc-renderer.js`, THERMAL `__arachnidSetThermal`.
- Glob3r — https://junyuandeng.github.io/Glob3r/ (repo https://github.com/aigc3d/Glob3R).
- NSL-SLAM — arXiv 2607.24495.
- PRISM-VO — https://prism-vo.github.io.
- GaussianWrapping — https://github.com/diego1401/GaussianWrapping.
- CoMe — https://github.com/r4dl/CoMe (ECCV 2026).
- LichtFeld fork `~/dev/arachnid-lichtfeld` (branch `metal-port`), verified 2026-08-24:
  `src/training/strategies/strategy_factory.cpp:31` (`register_builtins()`);
  `src/core/include/core/parameters.hpp:159` (default `mrnf` strategy);
  `src/io/loader_service.cpp:32` (loader registration);
  `src/io/include/io/exporter.hpp:59` (`save_ply`); outer training loop in
  `src/training/trainer.cpp` (`Trainer::train`).
- `/Users/ben/Downloads/arachnid-thermal/scripts/slam_aerial.sh` (verified) — low-parallax
  COLMAP params.
- `~/.claude/plans/we-are-having-so-snoopy-alpaca.md` (verified) — program plan / prior art.
- Sibling docs: `docs/00-overview/pipeline-and-gates.md`,
  `docs/00-overview/FUTURE-metal-port.md`, `docs/10-lichtfeld/training-losses-hookpoints.md`,
  `docs/10-lichtfeld/io-and-dataset-contract.md`,
  `docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md`, and all ten `docs/20-references/*` plus
  `docs/30-pipeline/meshing-pipeline.md`, `docs/30-pipeline/thermal-ride-along.md`.
