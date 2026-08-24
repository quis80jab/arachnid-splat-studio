# Glob3r — approach

Global structure-from-motion built on 3D-foundation-model priors, motion averaging, and one
global bundle adjustment — the pose front-end that replaces incremental COLMAP for our
low-parallax orbit and aerial **video**.

## Purpose

The single largest cause of "splats from video keep failing" is upstream of the trainer: the
poses are wrong or missing. COLMAP 4.1.1 in our current pipeline (`splat_all_xt2.sh`)
performs *incremental* SfM, which is the wrong tool for the motion our drones actually fly —
slow orbits and standoff aerial passes where the baseline between neighbouring frames is a
few centimetres and the parallax angle is ~4°. Incremental SfM needs a well-conditioned
two-view seed pair and grows outward one image at a time; on our footage it either refuses to
initialize, or it initializes on a lucky pair and then splinters into several disconnected
sub-models with frames silently dropped in between.

Glob3r takes the opposite stance. It is a **global** SfM system that never bootstraps from a
single pair. It uses a feed-forward 3D foundation model to hallucinate consistent local
geometry for whole *windows* of frames at once, stitches those windows into one global track
graph, then solves for all camera rotations and translations simultaneously before a single
final bundle adjustment. Low parallax stops being a failure mode because the geometry prior
does not depend on triangulating wide-baseline correspondences to get started. This doc
explains **what Glob3r is and why it fits our problem**; the concrete build (`gsfm.py` stages,
COLMAP-DB interfaces, gates, reuse of `vggt_run.py`) lives in
[`glob3r-integration.md`](./glob3r-integration.md).

## Current state

### What Glob3r is

Glob3r (project page https://junyuandeng.github.io/Glob3r/, repo
github.com/aigc3d/Glob3R) is a global SfM pipeline that replaces hand-crafted feature
matching + incremental registration with a foundation-model-driven front-end feeding a
classical global back-end. From the verified summary (CONTRACT.md §"Verified reference
summaries" #1), the stages are:

1. **3D-foundation-model priors** (the paper mentions Pi3X) generate **local geometry** —
   per-frame depth, 3D points, and relative cameras — plus **dense correspondences** inside
   overlapping windows of frames.
2. Those windows produce **reliable tracks**, which are merged into a **global association
   graph**.
3. **Rotation + translation (motion) averaging** solves all camera poses jointly from the
   graph.
4. A **global bundle adjustment** refines poses and structure together.
5. The system emits **refined poses + dense geometry** suitable directly for novel-view
   synthesis (NVS) / 3DGS training.

Input is an **ordered image sequence** (our video, decimated to frames) or, for unordered
collections, a **retrieval-built pseudo-sequence**. Output is camera intrinsics/extrinsics
plus dense per-frame geometry.

### Code release status

**Unconfirmed / placeholder.** As of the 2026-08-24 fetch, the Glob3R repository is a
placeholder with no usable release, so we treat the *paper* as the design and reproduce it
from released, license-clear components (see "What we take / change"). We do **not** block the
pipeline on an upstream drop.

### What COLMAP does today (the thing being replaced)

Our front-end is COLMAP 4.1.1 (CPU) driven by `splat_all_xt2.sh`, with a low-parallax
parameter set borrowed from `/Users/ben/Downloads/arachnid-thermal/scripts/slam_aerial.sh`.
Measured behaviour on orbit/aerial video (CONTRACT.md §"The problem this whole project
solves"):

- **The 4°-vs-16° init trap** — COLMAP's `init_min_tri_angle` defaults to 16°; our real
  inter-frame parallax is ~4°, so the initializer rejects every candidate seed pair and
  reports "No good initial image pair," or accepts a marginal one that triangulates a badly
  conditioned seed.
- **Model fragmentation** — even when it starts, incremental registration breaks the orbit
  into multiple disconnected sub-models (the classic "5 fragments from one flight").
- **Dropped frames** — frames that fail to register against the growing model are discarded,
  leaving coverage holes that the trainer later renders as missing walls / fog.
- **Georeferencing** only reaches 2.4–4.3 m median even when a model does complete, because
  the sparse cloud is under-constrained.

These are exactly the failure classes Glob3r's architecture removes, stage by stage.

## What we take / change

We adopt the **Glob3r approach** — global SfM from foundation-model priors + motion averaging
+ global BA — and reproduce it from parts we can actually run today. The named substitutes,
all from CONTRACT.md and the program plan:

- **Windowed feed-forward geometry** → **VGGT-1B** (already in production here as
  `vggt_run.py`, VGGT on MPS producing world points + poses + intrinsics + a cams JSON), with
  **Pi3** as the drop-in alternative the paper cites. VGGT is proven on our parallax-starved
  orbits: one run yields mutually-consistent geometry with no wide baseline required (memory
  `vggt-thermal-reconstruction.md`).
- **Dense correspondences within overlapping windows** → **RoMa v2** dense matcher, run on
  window overlaps to lift per-window points into shared **tracks**.
- **Motion averaging + global BA** → **GLOMAP** (or **Instant-SfM**), the released global-SfM
  solvers that take tracks/pairs and produce globally-averaged rotations, translations, and a
  bundle-adjusted model.

What we **deliberately do not do**:

- We do not wait for or depend on the upstream Glob3R code drop. If it releases and clears
  license review, `glob3r-integration.md` can swap our reproduced stages for it behind the
  same `poses/` contract.
- We do not port any of this to Metal now — the front-end runs where the heavy models already
  run (VGGT on the Mac/MPS today; GLOMAP/BA on the L4 CUDA VM). Metal is captured only in
  `docs/00-overview/FUTURE-metal-port.md`.
- We do not throw away the tuned incremental COLMAP path. It remains the `colmap-tuned`
  front-end option (one of three: `colmap-tuned | gsfm | depthfirst`) for the well-parallaxed
  captures where it still wins; `gsfm` is the Glob3r-style path for the orbit/aerial video
  that breaks COLMAP.

The key architectural change: **the trainer never learns which engine produced the poses.**
Every front-end emits the identical `poses/` layout (below), so choosing Glob3r-style global
SfM over incremental COLMAP is a per-capture switch, not a pipeline rewrite.

## Design

### Why global SfM beats incremental SfM on our footage

Incremental SfM is a sequential dependency chain: seed pair → PnP-register next image →
triangulate → repeat, with periodic local BA. Every link can break, and on low-parallax video
the *first* link (the seed pair) is the most fragile because a 4° baseline gives an
ill-conditioned essential matrix. Global SfM inverts the dependency structure: it estimates
*all* relative geometry first (cheaply, in parallel, from the prior), then solves one global
optimization. There is no seed pair to fail on, and there is no "growing frontier" that can
strand frames.

The foundation-model prior is what makes the global relative-geometry step reliable at low
parallax. Classical two-view geometry *derives* depth from parallax, so it degenerates as
parallax → 0. A feed-forward model like VGGT/Pi3 *predicts* depth and relative pose directly
from image content (monocular + multi-view cues learned at scale), so it stays well-behaved
in exactly the regime that kills epipolar triangulation. That is the same property that made
VGGT the fix for parallax-starved thermal orbits here (`vggt-thermal-reconstruction.md`).

### Stage-by-stage pipeline, and the COLMAP failure each stage fixes

```
video ──▶ decimate ──▶ [windows of N overlapping frames]
                              │
                 ┌────────────┴─────────────┐
                 ▼                           ▼
        (A) feed-forward geometry     (B) dense matcher
        VGGT-1B / Pi3 per window       RoMa v2 on window overlaps
        → depth, points, rel-cams      → dense correspondences
                 │                           │
                 └────────────┬──────────────┘
                              ▼
              (C) merge into global association graph
                  window-local points → global tracks
                              ▼
              (D) rotation + translation (motion) averaging
                  GLOMAP / Instant-SfM — all poses at once
                              ▼
              (E) global bundle adjustment
                  joint refine poses + structure
                              ▼
              (F) dense output for NVS
                  → poses/ contract (sparse/0 + depth/ + conf/ + meta/)
```

**(A) Windowed feed-forward geometry — fixes the 4°-vs-16° init trap.**
Instead of searching for one wide-baseline seed pair, we run VGGT/Pi3 over short overlapping
windows (e.g. 8–16 frames per window). Each window returns internally-consistent depth,
points, and relative cameras in one shared frame with **no parallax requirement**. There is no
`init_min_tri_angle` threshold to trip: the geometry comes from the model, not from
triangulating a lucky pair. The whole class of "No good initial image pair" errors disappears
because there is no initialization step of that form.

**(B) Dense correspondences in overlapping windows — fixes sparse, brittle matching.**
COLMAP's SIFT/exhaustive matching produces sparse keypoints that thin out on the low-texture,
motion-blurred, repetitive surfaces our airframe and aerial scans are full of. RoMa v2 dense
matching on window overlaps produces correspondences densely and robustly on exactly those
surfaces, giving the track graph far more, and more reliable, links than keypoint matching
would.

**(C) Global association graph / tracks — fixes model fragmentation.**
Because windows overlap and dense matches tie them together, the merge step produces **one**
connected global track graph spanning the whole flight. There is no incremental frontier that
can split into disconnected sub-models. The "5 fragments from one orbit" failure is
structurally impossible: the graph is built globally before any pose is solved, so the whole
sequence is one optimization problem, not five.

**(D) Motion averaging — fixes dropped frames and error accumulation.**
Rotation and translation averaging solve for every camera pose *jointly* from the graph.
Every frame that landed in any window is a node in the graph and gets a pose; there is no
"failed to register → discard" branch. Solving all poses at once also averages out the
per-window prior noise instead of accumulating it along a chain the way incremental
registration does.

**(E) Global bundle adjustment — fixes the under-constrained sparse model.**
One global BA refines all poses and structure together against the dense tracks, producing a
far better-conditioned model than incremental COLMAP's sparse output. This is what lifts
downstream georeferencing past the current 2.4–4.3 m median: BA against dense, globally
consistent tracks tightens the whole reconstruction, and the metric scale/gauge is then
anchored by our GPS/ARKit/D455 priors at the `meta/geo.json` step (the anchoring mechanics
belong to the integration doc and to `prism-vo-integration.md`).

**(F) Dense output for NVS.**
Glob3r's dense geometry is not thrown away after posing — it becomes the depth/points prior
the trainer consumes. We serialize it into the contract's `depth/` + `conf/` sidecars and the
sparse `points3D` init, so LichtFeld starts from real dense structure rather than a sparse
cloud. (Note: VGGT depth still carries ~1%-of-range intra-frame bow — 46 cm wall RMS — which
Glob3r's global BA reduces but does not fully remove; the residual de-bowing is
NSL-SLAM/`nsl-slam-integration.md`'s job, not this stage's.)

### Windowing and ordering

- **Ordered video** (our default): windows are consecutive frame ranges with fixed overlap.
  Frame decimation should be **azimuth-balanced** on orbits, not even-in-time — the memory
  note `vggt-thermal-reconstruction.md` records that even-time subsampling of a non-uniform
  orbit starved far walls to single-view and gated them out ("missing two walls"). Balanced
  sampling per orbit sector keeps every surface multi-view.
- **Unordered / multi-flight**: build a **retrieval pseudo-sequence** (image-retrieval
  descriptors → nearest-neighbour ordering) so the windowing has a sensible adjacency to
  exploit, per the Glob3r input spec.

### Where it plugs into the pipeline

Glob3r is the `gsfm` choice of the pose front-end, living under
`arachnid-ops/apps/engine/scripts/poses/` and emitting the `poses/` contract that the
LichtFeld trainer ingests. It sits at the same slot as `colmap-tuned` and `depthfirst`;
`splat_all_v2` (or the operator) selects among them. Downstream is always the same: the
`poses/` contract → depth/geo/train/mesh stages → a **stripped point-cloud / splat Viewer**
with optional THERMAL recolor (CONTRACT.md glossary + viewer fence) — not the `:8797`
engine console, FLOW rail, or `make_splat_sample.py` CDR bridge as the product surface.
LichtFeld's `ColmapLoader` reads `sparse/0/*.bin` directly
(`src/io/loader_service.cpp:38`).

## Interfaces & contract touchpoints

Glob3r-as-front-end **writes** the full `poses/` output contract (CONTRACT.md §"The `poses/`
output contract"):

- `sparse/0/{cameras,images,points3D}.bin` — COLMAP-binary poses + sparse structure from the
  global BA. Ingested directly by LichtFeld's `ColmapLoader`
  (`src/io/loader_service.cpp:38`).
- `depth/%04d.png` — 16-bit mm dense depth from the per-window feed-forward geometry, merged
  and made metric via the per-frame affine.
- `conf/%04d.png` — 8-bit confidence (VGGT `world_points_conf`-style), carried through so the
  trainer and de-bowing stage can down-weight low-confidence pixels.
- `meta/geo.json` — `enu_origin_llh`, `T_enu_from_model`, `scale_source: gps|arkit|d455|none`,
  `gps_sigma_m` (scale/gauge anchoring; see `prism-vo-integration.md`).
- `meta/frames.json` — per-frame `timestamp`, SRT gps/baro, depth affine `(a,b)`,
  `pose_source` (here `gsfm`).

**Reuses these existing ARACHNID assets** (cite, don't reinvent — CONTRACT.md §"Existing
ARACHNID assets to reuse"):

- `arachnid-ops/apps/engine/scripts/segment-align/vggt_run.py` — VGGT-1B on MPS producing the
  window geometry + cams JSON (the stage-A engine).
- `arachnid-ops/apps/engine/scripts/segment-align/colmap_pairs_geo.sh` — GPS/ENU georef
  chain, reused for the `meta/geo.json` anchoring.
- verification `wall_metric.py` / `wall_nframes.py` / `colmap_geo_report.py` — gate the
  output (flatness RMS, per-wall frame counts, georef residual).
- `make_splat_sample.py` — prior-art fixture glue only (fake-orbit / CDR-mcap samples); not
  the long-term Viewer contract. The Viewer loads real `poses/` + trained splat/mesh
  (PLY/SOG/SPZ) and optional thermal appearance (CONTRACT.md viewer fence).

**LichtFeld touchpoints:** none beyond the loader — Glob3r produces a standard COLMAP
dataset, so no trainer-side flags are required for ingest. Depth-supervision flags that
*consume* the `depth/`+`conf/` sidecars are the concern of
`docs/10-lichtfeld/training-losses-hookpoints.md`.

Concrete stage wiring (`gsfm.py`, RoMa v2 invocation, GLOMAP/Instant-SfM DB schema, per-stage
`.done` gates) is specified in [`glob3r-integration.md`](./glob3r-integration.md).

## Risks & open questions

- **Upstream code is a placeholder.** Our reproduction (VGGT/Pi3 + RoMa v2 + GLOMAP/Instant-SfM)
  is an *interpretation* of the paper, not a re-run of the authors' code; results may differ
  from the project-page claims. Mitigation: gate on our own `wall_metric`/georef numbers, not
  on paper parity.
- **VGGT window memory ceiling.** Global attention scales ~(N·1370 tokens)²; 32 GB holds
  ~46 frames (`vggt-thermal-reconstruction.md`). Long flights must be windowed and merged
  rather than run whole — the windowing here is a hard requirement, not just an optimization.
- **Prior depth bow persists.** Stage-F dense output inherits VGGT's ~1%-range intra-frame
  bow. Global BA tightens poses but is not guaranteed to flatten a bowed wall; the ≤15 cm wall
  target depends on the NSL-SLAM de-bowing stage downstream.
- **Track merge across windows** is the least-specified step of the paper. If RoMa v2 overlap
  matches are too sparse at window seams, the global graph can still split. Open question:
  minimum overlap fraction and match count per seam — to be measured in integration.
- **Scale/gauge freedom.** Motion averaging + BA fix relative geometry but leave a global
  similarity gauge; metric scale must come from GPS/ARKit/D455 (`scale_source`). If all are
  `none`, the model is scale-free and georef gates cannot pass.
- **GLOMAP vs Instant-SfM** choice is unresolved (runtime vs robustness on our track density);
  decided empirically in `glob3r-integration.md`.
- **Retrieval pseudo-sequence quality** for multi-flight merges is untested on our data.

## Citations

- Glob3r project page — https://junyuandeng.github.io/Glob3r/
- Glob3r repository (placeholder, release unconfirmed) — github.com/aigc3d/Glob3R
- CONTRACT.md §"The problem this whole project solves" (COLMAP root causes; 4°-vs-16° trap,
  fragmentation, dropped frames, 2.4–4.3 m georef).
- CONTRACT.md §"Verified reference summaries" #1 (Glob3r stages, inputs/outputs, code-release
  status, released-parts reproduction: VGGT/Pi3 + RoMa v2 + GLOMAP/Instant-SfM).
- CONTRACT.md §"The `poses/` output contract" (output layout this front-end writes).
- CONTRACT.md §"Existing ARACHNID assets to reuse" (`vggt_run.py`, `colmap_pairs_geo.sh`,
  `wall_metric.py`, `wall_nframes.py`, `colmap_geo_report.py`; `make_splat_sample.py` as
  prior-art fixture glue only).
- CONTRACT.md §"Viewer fence" + glossary **Viewer** (stripped point-cloud/splat + THERMAL
  toggle; not `:8797` console / FLOW / arachnid-flight as product).
- LichtFeld fork (`~/dev/arachnid-lichtfeld`, branch `metal-port`),
  `src/io/loader_service.cpp:38` — `ColmapLoader` registration (verified).
- Memory `vggt-thermal-reconstruction.md` — VGGT-1B as the parallax-free geometry engine;
  MPS frame/memory limits; azimuth-balanced sampling gotcha.
- Program plan `~/.claude/plans/we-are-having-so-snoopy-alpaca.md` §"The five references"
  (Glob3r row: approach built from released parts, replaces COLMAP front-end for video).
- Companion doc: `docs/20-references/glob3r-integration.md` (build details — deliberately out
  of scope here).
- `/Users/ben/Downloads/arachnid-thermal/scripts/slam_aerial.sh` — proven low-parallax COLMAP
  params that the `colmap-tuned` path retains (verified present).
