# CoMe — approach

Confidence-based mesh extraction from 3DGS: what CoMe is, and the three ideas we take from it
into the ARACHNID meshing path.

## Purpose

Our drone and handheld video produces splats whose surface quality varies wildly *within a
single scene*: a sunlit facade with sharp texture reconstructs cleanly, while a specular
window, a shadowed soffit, or a thinly-observed roof edge reconstructs as floaters and bowed
geometry. A meshing stage that trusts every region equally — plain TSDF over a rendered depth
map, as in the current `tsdf_fuse.py` path — bakes those bad regions into the mesh. CoMe
(ECCV 2026, github.com/r4dl/CoMe) is the reference that tells us *how much to trust each
region* while it extracts a mesh: it derives a per-region **confidence** from rendering
quality and uses it to arbitrate between photometric and geometric objectives locally. That
is exactly the missing ingredient for "video splats keep failing," where photometric
reliability is not uniform across a facade. This doc is the "what it is." The in-pipeline
scheduling, per-gaussian accumulators, and FMT-vs-TSDF wiring live in
`docs/20-references/come-integration.md`.

## Current state

CoMe (per the verified CONTRACT summary, `CONTRACT.md` reference #5, fetched 2026-08-24) is a
confidence-based mesh-extraction method built on 3D Gaussian Splatting:

- **Confidence framework.** Confidence is derived from rendering quality and used to
  **dynamically balance photometric vs geometric losses** during optimization —
  high-confidence regions emphasize geometry, low-confidence regions rely on photometric
  supervision.
- **Auxiliary variance losses.** A **color-variance** loss (`lambda_variance`,
  `variance_from_iter=15000`) and a **normal-variance** loss (`lambda_normal_variance`,
  `normal_variance_from_iter=15000`), both declared in `arguments/__init__.py` and activated
  in `train.py` at ~iteration 15k.
- **Extraction backends.** **Fast Marching Tetrahedra (FMT)** via `extract_mesh_tets.py` for
  unbounded real-world scenes (Tanks & Temples / ScanNet++); **TSDF** via
  `extract_mesh_tsdf.py` for synthetic/single-object scenes (e.g. DTU). Opacity cutoffs
  (`--opacity_cutoff_tetra`, default `0.0039`) prune geometric redundancy before extraction.
- **Stack.** PyTorch + CUDA 12.1, with `decoupled-fused-ssim` and a `tetra-triangulation`
  dependency for the tetrahedral backend.
- **Entry points.** `train.py`, `extract_mesh_tsdf.py`, `extract_mesh_tets.py`,
  `arguments/__init__.py` (where `lambda_variance` / `lambda_normal_variance` and related
  flags are declared).

Released-code status: the repository is public (github.com/r4dl/CoMe); entry points and
param names above were re-checked against a checkout (2026-08-24). Inputs are a
trained/COLMAP-style 3DGS dataset; output is an extracted surface mesh. CoMe ships its own
`mesh_viewer.py` / `splatviz` for author demos — those are **not** the ARACHNID Viewer
(`CONTRACT.md` glossary + viewer fence).

For contrast, the two extraction primitives already in the ARACHNID tree are unweighted:
`arachnid-ops/apps/engine/scripts/segment-align/tsdf_fuse.py` fuses a rendered depth map with
no per-region trust term, and there is no variance-driven geometry regularizer anywhere in
the current `splat_all_xt2.sh` flow. CoMe is the reference that supplies both.

## What we take / change

Three ideas, taken deliberately; everything else about CoMe we treat as reference, not spec.

**(1) The confidence framework — TAKE.** We adopt the core principle that confidence,
computed from rendering quality, dynamically balances photometric vs geometric objectives:
where the render is trustworthy we lean on geometry (depth/normal), where it is not we fall
back to photometric consistency. This is the single most important idea for our problem and
the reason CoMe is in the corpus at all — see "Why confidence weighting fits drone data"
below.

**(2) The auxiliary variance losses — TAKE.** We adopt the color-variance
(`lambda_variance`) and normal-variance (`lambda_normal_variance`) losses, scheduled to
switch on at ~iter 15k, as geometry-tightening regularizers layered onto the LichtFeld
trainer once photometric structure has settled. The *what* is here; the concrete schedule,
weights, and how the two variance signals feed our per-gaussian confidence accumulators are
specified in `come-integration.md`.

**(3) FMT for unbounded scenes vs TSDF for bounded — TAKE (as the selection rule).** We
adopt CoMe's split: **Fast Marching Tetrahedra** for unbounded, real-world captures (which is
what drone/aerial video is — open sky, no scene bound), and TSDF for bounded/synthetic-like
captures (a turntable rig, a single wall witness). We also adopt the **opacity cutoffs** that
prune geometrically redundant gaussians before extraction. This slots directly under the
meshing plan (`docs/30-pipeline/meshing-pipeline.md`: v1 TSDF → v2 occupancy + FMT + PAM),
where CoMe's FMT is the unbounded backend and GaussianWrapping's occupancy/PAM is the
watertight-surface backend.

**What we deliberately do NOT do.** We do not adopt CoMe as a standalone trainer/mesher
running its own `train.py` loop — our trainer is **LichtFeld-Studio, CUDA build, on the L4**
(`CONTRACT.md` glossary; NOT Brush, NOT a second GS implementation). We take CoMe's *losses
and extraction math* and re-express them as LichtFeld loss hookpoints and an L4-side
extraction stage, rather than forking CoMe's optimizer. We also do not chase CoMe's synthetic
TSDF-only regime as our default: our data is unbounded, so FMT is the primary real-world
path. The Metal reimplementation of the confidence framework and the variance accumulators is
**deferred** to `docs/00-overview/FUTURE-metal-port.md` (the prior-art plan flags CoMe's
train-time per-gaussian color/normal-variance accumulators as a Metal port item); the
CUDA-on-L4 build we ship now is that port's parity oracle.

## Design

### The confidence signal

CoMe's confidence is a per-region quantity read off **rendering quality** — how well the
current gaussian model reproduces the input views at that location. Conceptually:

```
confidence(x) = f( render_agreement(x), local_geometry_consistency(x) )
   high  ->  emphasize GEOMETRIC loss   (depth, normal, variance regularizers)
   low   ->  emphasize PHOTOMETRIC loss (L1/SSIM on rendered color)
```

The loss actually optimized is a per-region blend, not a global weight:

```
L_total(x) = w_geo(confidence(x)) * L_geometric(x)
           + w_photo(confidence(x)) * L_photometric(x)
   with w_geo increasing, w_photo decreasing, in confidence(x)
```

The important property is **locality**: two regions of the *same frame* can be governed by
different weights. A well-textured facade panel and the specular window beside it are
optimized under different geo/photo balances in the same step. This is what a single global
loss weight (or an unweighted TSDF fuse) cannot express.

### The two auxiliary variance losses

Once photometric structure has converged enough to be trustworthy (CoMe: **~iter 15k**), two
regularizers switch on to sharpen geometry:

- **Color-variance loss (`lambda_variance`)** — penalizes color variance across the gaussians
  that a surface region resolves to, discouraging the mushy multi-color blobs that mark a
  low-confidence, floater-prone region.
- **Normal-variance loss (`lambda_normal_variance`)** — penalizes disagreement among the
  normals of gaussians on what should be one smooth surface, flattening the bowing that plain
  depth supervision leaves behind (directly relevant to our 46 cm wall-RMS bowing problem).

Both are **scheduled**, not on from step 0 — turning geometry regularizers on before the
model has photometric structure just freezes in noise. The ~15k activation is the CoMe number
we carry; the exact iteration relative to LichtFeld's own schedule and the weight values are
tuned in `come-integration.md`.

### Extraction: FMT vs TSDF, with opacity cutoffs

```
              trained 3DGS (LichtFeld, CUDA on L4)
                          |
              opacity cutoff  (drop redundant / low-opacity gaussians)
                          |
        +-----------------+------------------+
        | unbounded (drone/aerial video)     | bounded / synthetic-like
        v                                    v
  Fast Marching Tetrahedra (FMT)        TSDF over rendered depth
  adaptive tet grid over the scene      regular voxel grid
  -> isosurface -> mesh                 -> marching cubes -> mesh
```

- **FMT** builds an **adaptive tetrahedral grid** and marches the surface through it, which
  suits **unbounded** scenes: no fixed voxel bound has to contain the scene, resolution can
  concentrate where geometry is. This is our real-world default because drone captures have
  no natural scene bound.
- **TSDF** stays available for **bounded/synthetic-like** captures (rig, wall witness) where a
  voxel grid is well-conditioned and TSDF is simpler and faster.
- **Opacity cutoffs** run before either backend to cut geometric redundancy, so extraction
  operates on the load-bearing gaussians only.

The choice is made per capture by the meshing stage; CoMe supplies the *rule* (unbounded→FMT,
bounded→TSDF) and the opacity-cutoff preprocessing. GaussianWrapping (`CONTRACT.md` #4)
supplies the complementary watertight occupancy/PAM backend; the two are unified in
`docs/30-pipeline/meshing-pipeline.md`.

### Where it plugs in

```
poses/ contract  ->  LichtFeld trainer (L4, CUDA)  ->  mesh extraction (L4, CUDA)  ->  mesh v2
                          ^                                    ^                          |
             confidence-weighted losses +            FMT (unbounded) / TSDF (bounded)     |
             variance regularizers @~15k             + opacity cutoffs                    v
             [CoMe ideas 1 & 2]                       [CoMe idea 3]          stripped Viewer
                                                                         (splat/mesh + THERMAL)
```

The confidence framework and variance losses attach at LichtFeld's training loop (loss
hookpoints; see `docs/10-lichtfeld/training-losses-hookpoints.md`). The extraction backends
attach as an L4-side post-training stage (see `docs/30-pipeline/meshing-pipeline.md`). The
mesh lands in the site tree and loads in the **Viewer** (`CONTRACT.md` glossary): a stripped
point-cloud / splat view plus optional THERMAL recolor of the same RGB geometry — not
arachnid-flight, FLOW, Ops v2, or CoMe's own `mesh_viewer.py` / `splatviz` as product UI.

## Why confidence weighting is exactly right for drone data

On a single drone pass of a building, photometric reliability is **not constant across the
facade**, and the failures are spatially structured:

- **Specular / glazed regions** (windows, metal cladding, wet surfaces) violate the
  brightness-constancy assumption photometric loss depends on — the "correct" color changes
  with viewpoint, so photometric supervision actively pulls geometry wrong there.
- **Grazing-angle and thinly-observed regions** (roof edges seen in few frames, the top of a
  parapet, undersides) have weak parallax and few observations — geometry is under-constrained
  and floaters accumulate.
- **Shadowed / low-texture regions** (soffits, uniform concrete) give photometric loss almost
  nothing to grip, so it contributes noise.
- **Well-lit, well-textured, well-observed panels** are exactly where geometry *should* be
  trusted hard.

A global loss weight has to pick one compromise for the whole frame and therefore either
over-trusts geometry on the specular window or under-trusts it on the good panel. CoMe's
per-region confidence lets the *same* frame emphasize geometry on the clean panel and fall
back to photometric on the window — which is precisely the axis along which our facades vary.
It is the meshing-stage analogue of the pose/depth confidence we already carry end-to-end in
the contract's `conf/%04d.png` channel: trust that varies per pixel/region, not per scene.
This is why the prior-art program plan
(`~/.claude/plans/we-are-having-so-snoopy-alpaca.md`) calls out CoMe-style scheduling with
"per-pixel confidence arbitrates locally" as the mechanism for de-bowing walls without
re-introducing floaters.

## Interfaces & contract touchpoints

- **Reads `conf/%04d.png`** (Contract `poses/` layout, `CONTRACT.md`) as an *input prior* to
  CoMe's rendering-derived confidence — the pose/depth Front-end's confidence seeds the
  meshing-stage confidence rather than being recomputed from scratch. (Fusion rule detailed in
  `come-integration.md`.)
- **Reads `depth/%04d.png`** (16-bit mm, metric after per-frame affine) as the geometric
  supervision the high-confidence branch emphasizes.
- **Trainer (LichtFeld CUDA on L4).** The confidence framework and the `lambda_variance` /
  `lambda_normal_variance` regularizers are expressed as LichtFeld training loss hookpoints,
  not a separate optimizer — see `docs/10-lichtfeld/training-losses-hookpoints.md` for the
  hookpoint inventory and `come-integration.md` for the scheduling/accumulators. NOT Brush;
  NOT CoMe's own `train.py` as the runtime trainer.
- **CoMe entry points designed against.** `train.py` (loss wiring *model*),
  `extract_mesh_tets.py` (FMT backend), `extract_mesh_tsdf.py` (TSDF backend),
  `arguments/__init__.py` (`lambda_variance`, `lambda_normal_variance`,
  `variance_from_iter` / `normal_variance_from_iter` ≈ 15000, opacity-cutoff flags). CoMe's
  `mesh_viewer.py` / `splatviz` are **not** our Viewer.
- **Reused ARACHNID scripts.** `arachnid-ops/apps/engine/scripts/segment-align/tsdf_fuse.py`
  (existing TSDF fuse we extend into the confidence-weighted / bounded backend);
  `wall_metric.py` (bowing/RMS verification the variance losses are meant to move). Cited, not
  reinvented. `make_splat_sample.py` is prior-art fixture glue only — not the Viewer contract.
- **Downstream / Viewer.** Emits the extracted mesh consumed by
  `docs/30-pipeline/meshing-pipeline.md` (mesh v2) and verified by
  `docs/30-pipeline/parity-and-e2e-verification.md`. Load path is `poses/` + trained
  splat/mesh (PLY/SOG/SPZ) into the stripped Viewer with optional THERMAL recolor
  (`CONTRACT.md` glossary + viewer fence) — host `:8797` only as a local file server for that
  Viewer + artifacts. Deny arachnid-flight, FLOW rail, maps/OSM, Ops v2, bag/S3, and
  `local-server.mjs` `/api/studio/*` as product UI for this corpus.

## Risks & open questions

- **CoMe API surface.** Entry points and param names (`lambda_variance`,
  `lambda_normal_variance`, `variance_from_iter` / `normal_variance_from_iter`,
  `--opacity_cutoff_tetra`) were re-checked against github.com/r4dl/CoMe; defaults and
  FMT tet-grid resolution controls still need a tuning pass on our data before integration
  treats them as locked.
- **Confidence is defined against CoMe's own optimizer.** We are re-expressing it on
  LichtFeld's loss stack, whose renderer and normal/depth semantics differ. The mapping from
  "CoMe rendering quality" to a LichtFeld-computable confidence is the main integration risk —
  owned by `come-integration.md`.
- **~15k activation is scene-length dependent.** CoMe's 15k is tied to its training budget;
  our LichtFeld runs may use different total iterations, so 15k must be re-anchored as a
  fraction of schedule, not a fixed step.
- **CUDA-version skew.** CoMe targets CUDA 12.1; the L4 trainer is LichtFeld's CUDA-12.8
  build. The `tetra-triangulation` / `decoupled-fused-ssim` dependencies must build against
  the L4 toolchain (deploy risk owned by `docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md`).
- **FMT for very large aerial scenes.** Adaptive tet grids can blow up memory on
  city-block-scale captures; opacity cutoffs help but the ceiling is unmeasured on our data.
- **Double-counting confidence.** Seeding meshing confidence from the front-end
  `conf/%04d.png` *and* deriving it from rendering quality risks compounding the same error
  twice; the combination rule is deferred to `come-integration.md` and must be validated on the
  wall witness.

## Citations

- `CONTRACT.md` — reference summary #5 (CoMe), the `poses/` output Contract (`conf/%04d.png`,
  `depth/%04d.png`); glossary (**Trainer** = LichtFeld CUDA on L4, not Brush; **Front-end**;
  **Contract**; **Viewer** = stripped point-cloud/splat + THERMAL toggle; **L4**; **Gates**);
  **Viewer fence** (allow cloud/splat + THERMAL recolor; deny arachnid-flight / FLOW /
  `:8797` engine console / `make_splat_sample.py` as product UI); fetched 2026-08-24.
- CoMe — github.com/r4dl/CoMe (ECCV 2026; arXiv 2603.24725). Entry points `train.py`,
  `extract_mesh_tsdf.py`, `extract_mesh_tets.py`, `arguments/__init__.py`; params
  `lambda_variance` / `variance_from_iter=15000`, `lambda_normal_variance` /
  `normal_variance_from_iter=15000`; color-confidence loss in `train.py`; FMT via
  `extract_mesh_tets.py` (unbounded) / TSDF via `extract_mesh_tsdf.py` (bounded/synthetic);
  opacity cutoffs; PyTorch + CUDA 12.1, decoupled-fused-ssim, tetra-triangulation. CoMe
  `mesh_viewer.py` / `splatviz` are reference tooling only — not the ARACHNID Viewer.
- `docs/20-references/come-integration.md` — in-pipeline scheduling, per-gaussian
  color/normal-variance accumulators, confidence fusion, FMT-vs-TSDF wiring (sibling doc).
- `docs/30-pipeline/meshing-pipeline.md` — meshing v1 TSDF → v2 occupancy + FMT + PAM;
  unifies CoMe with GaussianWrapping; stripped-viewer load path for mesh artifacts.
- `docs/10-lichtfeld/training-losses-hookpoints.md` — LichtFeld loss hookpoints the confidence
  framework and variance losses attach to.
- `docs/00-overview/FUTURE-metal-port.md` — deferred Metal reimplementation of the confidence
  framework and variance accumulators.
- `~/.claude/plans/we-are-having-so-snoopy-alpaca.md` — prior-art program plan: CoMe row
  (confidence balances photometric vs geometric; color/normal variance; FMT), CoMe-style
  scheduling with per-pixel local confidence arbitration, per-gaussian variance accumulators
  as a Metal-port item.
- `arachnid-ops/apps/engine/scripts/segment-align/tsdf_fuse.py`, `.../wall_metric.py` —
  existing ARACHNID extraction/verification scripts reused (per `CONTRACT.md` reuse list);
  `make_splat_sample.py` prior-art fixture glue only.
