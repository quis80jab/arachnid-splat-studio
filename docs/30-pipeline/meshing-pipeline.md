# Meshing pipeline (v1 confidence-TSDF → v2 occupancy + FMT + PAM)

The unified mesher that turns a trained LichtFeld splat into a metric, watertight,
single-component mesh — shipping a confidence-weighted TSDF first (v1) and graduating to a
Gaussian-occupancy isosurface with Fast Marching Tetrahedra and Primal Adaptive Meshing
(v2).

## Purpose

A splat is a cloud of oriented Gaussians; downstream ARACHNID work (wall metrics, thermal
appearance on geometry, NDT overlays, the operator's mesh view) needs a *surface*. "Video
splats keep failing" does not stop at training: even a clean splat produces a smeared or bowed
surface if the mesher trusts every pixel equally. The current cloud-and-Poisson habit inherits
VGGT's ~1%-of-range depth error (46 cm wall RMS, bowed surfaces per `CONTRACT.md`) straight
into the mesh. This doc specifies **one** mesher with two implementations that share the same
confidence signal, the same georeferenced frame, the same gates, and the same **stripped
viewer** load path, so v1 ships now on the CUDA-on-L4 trainer and v2 slots in without changing
the contract. Meshing CUDA runs on the L4 now; the Metal port is deferred
(`docs/00-overview/FUTURE-metal-port.md`).

This is the **synthesis** doc. The per-reference detail lives in
`docs/20-references/gaussianwrapping-integration.md` (occupancy isosurface, spatial hash, PAM
descent) and `docs/20-references/come-integration.md` (confidence accumulators, color/normal
variance losses, FMT vs TSDF). Read those two for the mechanics of each mesher; read this for
how they combine into the two-stage plan and how the mesh reaches the stripped viewer (hosted
locally on `:8797` as a file server only — see Viewer fence in `CONTRACT.md`).

## Current state

### What exists in ARACHNID today

- **`tsdf_fuse.py`** (`arachnid-ops/apps/engine/scripts/segment-align/tsdf_fuse.py`) — the
  proven fusion path. It reads a scan's own depth/color/pose/camera_info from an mcap
  (`tsdf_fuse.py:33-59`), builds an Open3D `ScalableTSDFVolume` with
  `voxel_length`/`sdf_trunc = voxel * trunc_mult` (`tsdf_fuse.py:76-79`), integrates every
  frame with `extrinsic = inv(T_wc)` (`tsdf_fuse.py:82-102`), and extracts a point cloud and
  optional triangle mesh (`tsdf_fuse.py:105`, `:120-122`). Its docstring states the core
  premise we build on: many depth observations of one surface **average out, noise falling
  as ~1/sqrt(views)** (`tsdf_fuse.py:6-9`). Crucially it weights **every voxel-frame
  observation equally** — Open3D's default integration weight is 1.0 per frame. That is the
  gap v1 closes.
- **`wall_metric.py`** (same dir) — the objective exit metric. It RANSACs the dominant
  *vertical* plane in the accumulated cloud (`wall_metric.py:47-56`, rejecting any candidate
  with `abs(n[1]) > 0.25`) and reports **thickness RMS** = `res.std()*100` cm plus p90
  deviation (`wall_metric.py:58-60`). Today it consumes a **cloud reconstructed per-frame
  from depth+pose** (`wall_metric.py:28-42`) — it has no notion of a mesh.
- **`make_splat_sample.py`** (same dir) — prior-art fixture glue for fake-orbit / CDR-mcap
  samples only. **Not** the long-term viewer contract (`CONTRACT.md` Viewer fence): the
  stripped viewer loads real `poses/` + trained splat/mesh (PLY/SOG/SPZ) and optional thermal
  appearance.

### What LichtFeld gives the mesher

The mesher is *downstream* of the trainer, so it touches few LichtFeld internals:

- The renderer can already emit **linear view depth**: `MeshLayer.view_depth` is
  `[H,W] float32` documented as "positive linear view depth or +INF"
  (`src/rendering/include/rendering/rendering.hpp:39`). The trained-splat depth/normal/alpha
  render we need is the same rasterizer path, dispatched under
  `if(params_.optimization.gut)` (`src/training/trainer.cpp:5491`, and the primary dispatch
  the inventory notes at `:5911`).
- The trained model is exported through the PLY save API
  (`save_ply(...)`, `src/io/include/io/exporter.hpp:59`) — v2's occupancy mesher reads the
  Gaussians directly from this `.ply`.

Everything else (marching cubes, occupancy fields, FMT, PAM, OpenMesh cleanup) runs as our
own **CUDA/CPU code on the L4**, not inside LichtFeld. The Metal port is out of scope
(`docs/00-overview/FUTURE-metal-port.md`); the CUDA-on-L4 mesher we ship is that future
port's parity oracle.

### What the two references contribute

- **GaussianWrapping** (`github.com/diego1401/GaussianWrapping`) — Gaussians as stochastic
  oriented surface elements; watertight mesh via **occupancy isosurface** (transmittance
  threshold τ=0.5, `--isosurface_value`) and **Primal Adaptive Meshing** (sample → descend
  onto isosurface → Delaunay). Two rasterizers: median-depth ("ours", faster/better metrics)
  vs RaDeGS (smoother). PyTorch + custom CUDA. See
  `docs/20-references/gaussianwrapping-integration.md`.
- **CoMe** (`github.com/r4dl/CoMe`, ECCV 2026) — **confidence** from rendering quality
  balances photometric vs geometric loss per region, with color-variance and normal-variance
  aux losses; **Fast Marching Tetrahedra** for unbounded scenes, TSDF for synthetic. PyTorch
  + CUDA 12.1. See `docs/20-references/come-integration.md`.

## What we take / change

Decisive split:

| | v1 (ships first) | v2 (next) |
|---|---|---|
| Core | Confidence-weighted TSDF | Gaussian occupancy isosurface |
| From | `tsdf_fuse.py` logic + CoMe confidence | GaussianWrapping occupancy + PAM, CoMe FMT |
| Extract | Marching cubes (Open3D) → OpenMesh clean | Occupancy MC / FMT tetra → PAM refine |
| Runs | CUDA/CPU on L4 (Open3D GPU where present) | Custom CUDA on L4 |
| Volume | ≤ 512³ | Adaptive (FMT tetra, unbounded) |
| Bounded scenes | ✅ primary | ✅ |
| Unbounded / aerial | ⚠️ tiled | ✅ FMT native |

**We take** from `tsdf_fuse.py`: the ScalableTSDFVolume, the `inv(T_wc)` extrinsic
convention, the metric georeferenced frame inherited from the source poses, and the
1/sqrt(views) averaging premise (cite `tsdf_fuse.py:6-9,76-102`).

**We change** the integration weight. Open3D integrates every frame at weight 1.0; we replace
that with **per-pixel weight = confidence × cos(grazing)** — the learned-confidence version
of what `tsdf_fuse.py` does implicitly. Confidence comes from the splat render (CoMe's
signal), not from a hand-tuned depth-gradient heuristic.

**We add** a generated orbit: training views alone under-cover a splat's surface (the reason
orbit video fragments in the first place). We render depth/normal/confidence from the trained
splat along a synthetic orbit and integrate those *alongside* the real training views.

**We defer to v2**: unbounded/aerial scenes where a fixed 512³ grid can't hold the extent,
and thin structures MC blurs. Those wait for the occupancy/FMT/PAM mesher.

**We deliberately do NOT**: (1) run any of this inside LichtFeld — meshing stays a separate
L4 stage reading exported PLY + rendered buffers; (2) port meshing CUDA to Metal now;
(3) mesh directly from the raw accumulated point cloud (that is exactly the smeared-shell
failure `tsdf_fuse.py:6-9` describes).

## Design

### Data flow

```
trained splat (.ply, from LichtFeld export, exporter.hpp:59)
   │
   ├─ render buffers (per training view + generated orbit):
   │     depth[H,W] f32   (MeshLayer.view_depth semantics, rendering.hpp:39)
   │     normal[H,W,3]
   │     conf[H,W]        (CoMe confidence; see come-integration.md)
   │     alpha[H,W]
   │
   ▼
 ┌──────────────── v1: confidence-weighted TSDF ────────────────┐
 │  for each (view, pixel):                                      │
 │     w = conf · max(cos(grazing), 0) · alpha_mask             │
 │     integrate depth into ScalableTSDFVolume at weight w      │
 │     (tsdf_fuse.py:76-102 logic; weight replaces default 1.0) │
 │  marching cubes  →  OpenMesh cleanup  →  <site>/mesh/v1.ply  │
 └──────────────────────────────────────────────────────────────┘
   │
   ▼  (v2, same inputs + Gaussians read from .ply)
 ┌──────────────── v2: occupancy + FMT + PAM ───────────────────┐
 │  build Gaussian occupancy field (τ=0.5 transmittance)        │
 │  bounded → marching cubes on occupancy                       │
 │  unbounded → Fast Marching Tetrahedra (CoMe)                 │
 │  PAM: sample candidates → gradient-descend to isosurface →   │
 │       Delaunay  (GaussianWrapping)                            │
 │  → <site>/mesh/v2.ply                                         │
 └──────────────────────────────────────────────────────────────┘
   │
   ▼
 gates (wall RMS ≤0.10 m, chamfer ≤5 cm median, single component)
   │
   ▼
 stripped viewer  (loads <site>/mesh/{v1,v2}.ply + poses/ + splat;
                   :8797 = local file server only)
```

### v1 — confidence-weighted TSDF (ships first)

**Inputs.** The `poses/` contract (`CONTRACT.md`): `sparse/0/` for camera intrinsics/
extrinsics, and the trained splat PLY. Depth/normal/conf are **rendered from the splat**, not
read from `poses/depth/` — the splat has already fused and de-bowed the input depth during
training (depth supervision via `docs/10-lichtfeld/training-losses-hookpoints.md`), so
rendering it back gives a self-consistent depth field. We integrate two view sets:

1. **Training views** — the exact cameras in `sparse/0/images.bin`.
2. **Generated orbit** — a synthetic camera path around the scene centroid (radius from the
   camera-cloud extent, N≈120 views for a bounded object, more for a facade sweep). This is
   the coverage the original orbit *video* failed to give COLMAP; the trained splat can now
   render it cleanly.

**Volume.** Open3D `ScalableTSDFVolume`, exactly as `tsdf_fuse.py:76-79`:
`voxel_length = v`, `sdf_trunc = v * trunc_mult` (default `trunc_mult = 5.0`). We size `v` so
the grid stays **≤ 512³** over the scene bounding box: `v = max(bbox_extent) / 512`, floored
at 5 mm for handheld objects. A 25 m facade → `v ≈ 5 cm`; a 1 m part → `v = 5 mm`.

**The weight — the one thing we change.** Per pixel, per view:

```
w(u,v) = conf(u,v) · max(cos θ_grazing, 0) · [alpha(u,v) > α_min]
```

- `conf` is the CoMe per-pixel confidence rendered from the splat
  (`docs/20-references/come-integration.md`) — high where the splat renders sharply, low in
  under-observed or floater regions.
- `cos θ_grazing = |n̂ · r̂|`, the angle between the rendered surface normal `n̂` and the
  camera ray `r̂`. Surfaces seen edge-on carry unreliable depth; grazing weighting is the
  standard TSDF fix and is what `tsdf_fuse.py` lacks.
- `alpha > α_min` (α_min ≈ 0.5) masks background/sky so empty pixels never carve the volume.

Open3D's `ScalableTSDFVolume.integrate` does not expose a per-pixel weight, so v1 applies the
weight by **confidence-gated depth masking + normal-weighted voxel accumulation** in our
integration wrapper (the same `integrate` loop shape as `tsdf_fuse.py:82-102`, but writing a
custom weighted SDF update rather than calling `vol.integrate` with a flat weight). Where an
Open3D-only path is wanted for speed, we approximate by **dropping** pixels with
`w < w_min` (hard gate) and letting the surviving observations average at weight 1.0 — a
coarse version of the same idea, adequate for the v1 gate but noisier at grazing angles.

**Extract & clean.**
1. `extract_triangle_mesh()` (marching cubes; `tsdf_fuse.py:120`).
2. **OpenMesh cleanup**: remove non-manifold edges/vertices, drop components below a size
   threshold (keep only the main component — a gate requirement), fill small holes, Laplacian
   smooth with feature preservation, and decimate to a target triangle budget.
3. Write `<site>/mesh/v1.ply` plus `<site>/mesh/v1.meta.json` (voxel size, view count, weight
   params, git SHA of the mesher — provenance for parity).

### v2 — occupancy isosurface + FMT + PAM

v2 reuses the same rendered buffers and confidence but replaces the volumetric TSDF with a
**Gaussian occupancy field**: each Gaussian is a stochastic oriented surface element, and the
watertight surface is the τ=0.5 transmittance isosurface (GaussianWrapping's
`--isosurface_value`). Full mechanics in `docs/20-references/gaussianwrapping-integration.md`.

- **Bounded scenes** → marching cubes on the occupancy grid, then **PAM** (sample surface
  candidates → gradient-descend onto the isosurface → Delaunay) for a crisp, adaptively
  sampled mesh that MC's fixed grid blurs.
- **Unbounded / aerial scenes** → **Fast Marching Tetrahedra** (CoMe;
  `docs/20-references/come-integration.md`), which meshes an adaptive tetrahedral
  decomposition instead of a fixed 512³ grid — the fix for the aerial extent v1 can only
  tile.

v2's confidence enters through **per-Gaussian confidence accumulators** (CoMe) rather than
per-pixel weights, so the same confidence signal drives both stages — a splat region CoMe
marks low-confidence is down-weighted in v1's TSDF *and* under-sampled in v2's PAM.

### The depth-semantics gotcha (pin this down)

**Median depth vs expected depth must be the same choice in training-time depth supervision
and in meshing-time depth rendering, or walls re-bow.**

A splat rasterizer can report per-pixel depth two ways:

- **Expected (mean) depth** — `Σ_i w_i d_i` over the Gaussians along the ray (α-weighted
  mean). Smooth, but biased toward the *front* of any semi-transparent shell and toward the
  mean of a multi-modal ray — it rounds off edges and pulls a wall inward where a foreground
  floater contributes weight.
- **Median depth** — the depth at which accumulated transmittance crosses 0.5. This is
  GaussianWrapping's "ours" rasterizer (faster, better metrics per `CONTRACT.md` ref #4) and
  the semantics of `MeshLayer.view_depth` (`rendering.hpp:39`, a single hard depth per
  pixel).

The trap: if the trainer supervised depth against, say, expected depth (its `gut` rasterizer
path, `trainer.cpp:5491`) but the mesher renders **median** depth to integrate, the two
disagree by up to the shell thickness on every grazing surface — and that disagreement is
*systematic per surface*, so it does not average out over views. It re-introduces exactly the
bowed-wall signature v1 exists to kill, and `wall_metric` will show it as elevated thickness
RMS even though each individual render looks fine.

**Rule:** the mesher **renders depth in the same mode the trainer supervised in**. We record
the mode in `frames.json`/the trained model's provenance and assert it at mesh time; a
mismatch is a hard error, not a warning. Default: **median depth** end-to-end (matches
GaussianWrapping "ours" and `MeshLayer.view_depth`), with expected-depth supported only if a
run trained that way. Cross-checking both modes against the D455 TSDF ground truth is part of
`docs/30-pipeline/parity-and-e2e-verification.md`.

### Exit metrics (gates)

All three must pass for a mesh to be marked `.done` and loadable in the stripped viewer:

1. **Mesh wall RMS ≤ 0.10 m** — via a **mesh-adapted `wall_metric.py`**. The original
   (`wall_metric.py:47-60`) RANSACs the dominant vertical plane in a *point cloud* rebuilt
   from depth+pose and reports `res.std()` thickness. The mesh variant instead **samples the
   mesh surface** (vertices + face-centroid samples), applies the identical vertical-plane
   RANSAC (`abs(n[1]) > 0.25` rejection, `wall_metric.py:53`) near the scene centre
   (`wall_metric.py:44-46`), and reports the same `res.std()*100` cm thickness RMS
   (`wall_metric.py:58-60`). A watertight wall should be a thin sheet: target ≤ 10 cm, versus
   the 46 cm VGGT baseline in `CONTRACT.md`.
2. **Chamfer ≤ 5 cm median vs D455 TSDF ground truth** — the D455 depth fused by the
   *unmodified* `tsdf_fuse.py` on a D455 capture of the same scene is the metric reference.
   We compute symmetric chamfer distance (mesh sample ↔ D455 cloud) and gate on the median.
   This ties the new splat-mesh back to hardware-measured geometry.
3. **Manifold, single main component** — after OpenMesh cleanup: no non-manifold
   edges/vertices, one connected component holding ≥ 99% of the surface area (small detached
   islands removed).

`docs/30-pipeline/parity-and-e2e-verification.md` owns the full gate table and the e2e proof;
this doc owns the mesh-stage thresholds above.

### How mesh outputs reach the stripped viewer

Per `CONTRACT.md`, **Viewer** = a stripped point-cloud / splat view plus a THERMAL toggle
that recolors the same RGB geometry from boresight-warped thermal appearance (source cite:
`orin-drone/flight-ui-static/static/scan-viewer.js` / `__arachnidSetThermal`; engine
counterpart `pc-renderer.js`). Host `:8797` only as a **local file server** for that viewer +
pipeline artifacts — not the arachnid-flight operator console, maps/OSM, FLOW rail, or Ops v2.

The mesher plugs in as a stage that follows training in `splat_all_v2`:

1. Mesher writes `<site>/mesh/{v1,v2}.ply` + `<site>/mesh/*.meta.json` into the site tree, and
   drops a `<site>/mesh/v1.done` flag on gate pass (the `.done`-flag/gate idiom from
   `splat_all_xt2.sh`, cited in `CONTRACT.md`).
2. The gate report (wall RMS, chamfer median, component count) is written as
   `<site>/mesh/gates.json` so the viewer (or a thin status panel beside it) can show
   pass/fail per metric, not just a boolean.
3. The stripped viewer **loads the mesh directly** from `<site>/mesh/{v1,v2}.ply` alongside
   `poses/` and the trained splat (PLY/SOG/SPZ), with an optional splat ↔ mesh overlay toggle
   and the THERMAL appearance toggle on the same geometry. The mesh inherits the georeferenced
   ENU frame from `meta/geo.json` — no re-alignment. `make_splat_sample.py` remains prior-art
   fixture glue only; it is **not** the product load path.

No new service and no flight-UI graft: meshing is a CUDA stage on the L4, its output a file in
the site tree, its status a `.done` flag and a `gates.json` the local `:8797` file server
exposes to the stripped viewer.

## Interfaces & contract touchpoints

**Reads from the `poses/` contract (`CONTRACT.md`):**
- `sparse/0/{cameras,images,points3D}.bin` — intrinsics + training-view extrinsics for
  render + orbit generation.
- `meta/geo.json` — `enu_origin_llh`, `T_enu_from_model`, `scale_source` — mesh output stays
  in this metric ENU frame.
- `meta/frames.json` — read `pose_source`; **write/assert the depth-render mode** here for the
  gotcha check above.

**Writes (new, under the site tree, not the contract's `poses/` core):**
- `<site>/mesh/{v1,v2}.ply`, `<site>/mesh/*.meta.json`, `<site>/mesh/gates.json`,
  `<site>/mesh/v1.done`.

**LichtFeld touchpoints:**
- PLY export `save_ply` — `src/io/include/io/exporter.hpp:59` (read the trained splat).
- Render depth/normal/alpha — same rasterizer as `MeshLayer.view_depth`
  (`src/rendering/include/rendering/rendering.hpp:39`), depth mode governed by the `gut`
  dispatch (`src/training/trainer.cpp:5491`). No LichtFeld code changes for v1.

**ARACHNID scripts reused (cite paths):**
- `arachnid-ops/apps/engine/scripts/segment-align/tsdf_fuse.py` — TSDF integration logic
  (`:76-102`), averaging premise (`:6-9`), mesh extraction (`:120-122`); v1 forks its
  integrate loop to add the confidence×grazing weight. Also the **unmodified** script
  produces the D455 chamfer ground truth.
- `arachnid-ops/apps/engine/scripts/segment-align/wall_metric.py` — vertical-plane RANSAC +
  thickness RMS (`:47-60`); mesh-adapted to sample the mesh surface for gate 1.
- `arachnid-ops/apps/engine/scripts/segment-align/make_splat_sample.py` — prior-art fixture
  glue only (fake-orbit / CDR-mcap); not the stripped-viewer load path.
- Prior art (do not re-derive): `~/.claude/plans/we-are-having-so-snoopy-alpaca.md`.

**Cross-references:**
- `docs/20-references/gaussianwrapping-integration.md` — occupancy isosurface, PAM, spatial
  hash, median vs RaDeGS rasterizer.
- `docs/20-references/come-integration.md` — confidence accumulators, color/normal variance
  losses, FMT vs TSDF selection.
- `docs/30-pipeline/parity-and-e2e-verification.md` — full gate table, chamfer harness, e2e
  stripped-viewer proof.

## Risks & open questions

- **Open3D per-pixel weight.** `ScalableTSDFVolume.integrate` takes no per-pixel weight
  (`tsdf_fuse.py:98-101`). v1 either forks the SDF update (more code, exact) or hard-gates
  low-weight pixels (simpler, coarser). Decision pending a bench on a real facade: does the
  hard-gate version already clear the 10 cm wall RMS gate? If yes, ship it and defer the
  weighted update.
- **Rendered-depth vs stored-depth.** We integrate depth *rendered from the splat*, trusting
  training already de-bowed it. If a splat is under-trained the rendered depth is as bad as
  the input — the mesh can't rescue a bad splat. Gate 2 (D455 chamfer) is the backstop, but a
  poor splat should fail *training* gates first.
- **Depth-mode provenance.** The gotcha check depends on the trainer actually recording which
  depth mode it supervised in. If that field is missing on an older run, the mesher must
  refuse rather than guess — needs the training-losses doc to guarantee the field is written.
- **Generated-orbit realism.** A synthetic orbit can render viewpoints the splat never
  learned (backsides, occluded interiors) as confident-but-wrong. CoMe confidence *should*
  suppress these; unverified at aerial scale. Cap orbit radius/elevation to the training
  camera hull until measured.
- **512³ ceiling on aerial.** v1 tiles large scenes and stitches, risking seams at tile
  borders. v2's FMT is the real fix; until then, aerial meshes are v1-tiled and flagged
  lower-confidence in the viewer status / `gates.json`.
- **Chamfer ground-truth availability.** Gate 2 needs a D455 capture of the same scene. For
  aerial-only sites there is no D455 pass — gate 2 is then N/A and the mesh ships on gates 1+3
  only, flagged as un-chamfered.
- **v2 CUDA build on L4.** GaussianWrapping + CoMe custom kernels target CUDA 12.1; the L4
  trainer is CUDA 12.8. Kernel/toolkit compatibility is unverified — a v2 blocker tracked in
  `docs/20-references/{gaussianwrapping,come}-integration.md`.

## Citations

- `arachnid-ops/apps/engine/scripts/segment-align/tsdf_fuse.py` — `:6-9` (1/sqrt(views)
  averaging premise), `:23` (RX180 cam convention), `:33-59` (scan read), `:76-79`
  (ScalableTSDFVolume, voxel/sdf_trunc), `:82-102` (integrate loop, `inv(T_wc)` extrinsic),
  `:105` (extract_point_cloud), `:120-122` (extract_triangle_mesh). Verified present.
- `arachnid-ops/apps/engine/scripts/segment-align/wall_metric.py` — `:44-46` (scene-centre
  crop), `:47-56` (vertical-plane RANSAC), `:53` (`abs(n[1])>0.25` rejection), `:58-60`
  (thickness RMS `res.std()*100`). Verified present.
- `arachnid-ops/apps/engine/scripts/segment-align/make_splat_sample.py` — prior-art fixture
  glue only (not the viewer contract). Verified present.
- `~/dev/arachnid-lichtfeld/src/rendering/include/rendering/rendering.hpp:39` — `MeshLayer.view_depth`,
  "positive linear view depth or +INF." Verified against fork.
- `~/dev/arachnid-lichtfeld/src/io/include/io/exporter.hpp:59` — `save_ply` export API.
  Verified against fork (save_ply overloads at that region).
- `~/dev/arachnid-lichtfeld/src/training/trainer.cpp:5491` — `if(params_.optimization.gut)`
  rasterizer dispatch (depth mode). Verified against fork; primary dispatch also at `:5911`
  per `docs/00-overview/lichtfeld-subcomponent-inventory.md`.
- `~/.claude/plans/we-are-having-so-snoopy-alpaca.md` — program plan / prior art. Verified
  present (364 lines).
- GaussianWrapping — `github.com/diego1401/GaussianWrapping` (occupancy isosurface τ=0.5,
  `--isosurface_value`, PAM, median vs RaDeGS). Per `CONTRACT.md` ref #4.
- CoMe — `github.com/r4dl/CoMe`, ECCV 2026 (confidence framework, color/normal variance
  losses, Fast Marching Tetrahedra, TSDF). Per `CONTRACT.md` ref #5.
- `CONTRACT.md` — `poses/` output contract, glossary, reference summaries #4/#5, 46 cm VGGT
  wall-RMS baseline.
- `docs/20-references/gaussianwrapping-integration.md`,
  `docs/20-references/come-integration.md`,
  `docs/30-pipeline/parity-and-e2e-verification.md` — sibling docs (this repo).
