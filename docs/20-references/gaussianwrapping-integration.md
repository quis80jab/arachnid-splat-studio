# GaussianWrapping — integration (occupancy mesher, mesh v2)

The occupancy-isosurface mesher that turns a LichtFeld-trained splat into a watertight mesh
by evaluating `O(x) = 1 − Π(1 − α_i·G_i(x))` on a batched CUDA grid and marching an adaptive
tet lattice onto the τ=0.5 isosurface with Primal Adaptive Meshing (PAM) vertex descent.

## Purpose

Mesh v1 (`docs/30-pipeline/meshing-pipeline.md`, TSDF fusion of rendered depth) inherits every
bow and hole of the depth it integrates: VGGT-1B depth carries ~1%-of-range intra-frame error
(46 cm wall RMS per `CONTRACT.md`), and TSDF averaging cannot invent a surface where depth
never agreed. GaussianWrapping meshes the **splat itself** — the fitted opacity/covariance
field — instead of a depth re-projection, so the mesh reflects what the trainer actually
converged to, and thin structures survive because they are real gaussians rather than
sub-voxel depth returns. This is the "video splats keep failing" fix at the *output* end: a
splat that trained cleanly (via the new pose/depth front-ends) should yield a watertight,
inspectable mesh without the depth-bow re-entering at fusion time.

## Current state

**GaussianWrapping (github.com/diego1401/GaussianWrapping).** Interprets 3D gaussians as
stochastic oriented surface elements and extracts a watertight textured `.ply` two ways:
(a) an **occupancy isosurface** at transmittance threshold τ=0.5 (`--isosurface_value`), and
(b) **Primal Adaptive Meshing** — sample candidate vertices from a coarse mesh, gradient-descend
them onto the isosurface, Delaunay-triangulate. Two rasterizers ship: "ours" (median-depth,
faster/better metrics) and RaDeGS (smoother). Input is a COLMAP dataset; output is a watertight
`.ply`. Implementation is **PyTorch + custom CUDA kernels** lifted from GGGS/SOF. Entry points:
`train_and_extract_gw_ours.py`, `train_and_extract_gw_radegs.py`,
`primal_adaptive_meshing_extraction.py` (per `CONTRACT.md` verified summary #4).

Note the upstream entry points *train* a splat and extract in one shot. We do **not** retrain
here — we already have a LichtFeld-trained splat — so we consume only the extraction half.

**Our v1 baseline** is `tsdf_fuse.py` (126 lines; `arachnid-ops/apps/engine/scripts/segment-align/tsdf_fuse.py`):
Open3D `ScalableTSDFVolume` at `voxel_length` 0.25 m, `sdf_trunc = voxel × 5`, integrating
RGBD from an `.mcap` scan, then `vol.extract_triangle_mesh()` + `compute_vertex_normals()`.
That is the number mesh v2 must beat.

**LichtFeld provides the input, not the mesher.** The trainer exports a splat via
`io::save_ply(const SplatData&, const PlySaveOptions&)`
(`src/io/include/io/exporter.hpp:59`; attribute list `:62 get_ply_attribute_names`) — position,
`f_dc`/`f_rest` SH, opacity, scaling, rotation quaternion. That PLY is our mesher's input. We
do **not** add a meshing path inside the C++ trainer; the mesher is a separate CUDA process.

**Binning machinery we mirror (do not reinvent).** LichtFeld's rasterizer already solves
"which primitives touch which spatial cell, sorted" — the exact primitive we need for
`O(x)`, only in 2D screen tiles instead of 3D world cells:
- `intersect_tile_kernel` computes each gaussian's tile AABB and emits one key per
  (gaussian, tile) pair (`src/training/rasterization/gsplat/IntersectTile.cu:21`).
- The 64-bit key packs camera id, tile id, and depth into a single sortable integer
  (`IntersectTile.cu:79` `cid_enc = cid << (32 + tile_n_bits)`; assembled `:88`).
- `launch_intersect_tile_kernel` / `launch_intersect_offset_kernel` /
  `radix_sort_double_buffer` / `compute_cumsum_gpu` are the two-pass count→cumsum→scatter→sort
  pipeline (`src/training/rasterization/gsplat/Intersect.h:12,33,44,54`).
- Tile/depth bit budgeting: `packed_instance_depth_bits`
  (`src/training/rasterization/fastgs/rasterization/include/buffer_utils.h:222`).

## What we take / change

**Take:** the occupancy field `O(x) = 1 − Π(1 − α_i·G_i(x))`, the τ=0.5 isosurface semantics,
PAM vertex descent, and the *idea* of the two-pass spatial binning (count → prefix-sum →
scatter → sort) that LichtFeld already uses for screen tiles.

**Change / adapt (the decisive calls):**

1. **Retrain → reuse.** Upstream trains its own splat. We skip that entirely and mesh the
   LichtFeld PLY. This decouples mesher quality from GaussianWrapping's trainer (which we do
   not adopt — LichtFeld is the trainer, per `CONTRACT.md`).

2. **2D screen tiles → 3D world cells.** LichtFeld bins gaussians into pixel tiles for
   rasterization. We bin the *same* gaussians into a uniform **spatial-hash grid** in world
   space so `O(x)` at a query point only multiplies the handful of gaussians whose 3-σ
   support reaches that cell. Same count/cumsum/scatter shape, one more axis.

3. **Median-depth rasterizer, not RaDeGS.** We adopt the "ours" branch: median-depth is
   faster and scores better on their metrics, and our exit metric is chamfer, not smoothness.
   RaDeGS is a later option if inspection surfaces look too faceted.

4. **NOW = CUDA on the L4, NOT Metal.** This is the load-bearing scope inversion versus the
   original program plan (`~/.claude/plans/we-are-having-so-snoopy-alpaca.md:276`, which
   called the Metal occupancy kernel "the real new work"). The complete Metal port is dropped
   (`docs/00-overview/FUTURE-metal-port.md`). So mesh v2 ships as GaussianWrapping's existing
   PyTorch+CUDA, adapted to ingest our LichtFeld PLY and run on `atl4s-l4-vm-1`
   (34.47.6.187) — the same L4 that runs the trainer. See the NOW-vs-LATER split below.

5. **Confidence-weighted `O(x)`.** We fold in per-gaussian confidence from the CoMe bridge
   (`docs/20-references/come-integration.md`): each α_i is scaled by confidence so
   low-confidence gaussians contribute less to the isosurface. This is additive to
   GaussianWrapping and requires the CoMe accumulators to exist first.

**Do NOT do now (deferred to `docs/00-overview/FUTURE-metal-port.md`):** the Metal
analytic-gradient kernel; any `.metal` shader for `∇O`; MPS-side batched evaluation. The
CUDA-on-L4 mesher we ship becomes that future kernel's **parity oracle** — a Metal
re-implementation is correct iff it reproduces the L4 mesh's chamfer within tolerance on the
same PLY.

## Design

### Data flow

```
LichtFeld PLY (SplatData: xyz, opacity α, scale, quat, SH)         [exporter.hpp:59]
   + conf/  per-gaussian confidence                               [come-integration]
        │
        ▼
[GPU / CUDA on L4]  build spatial-hash grid over gaussians  ──┐   (mirror IntersectTile)
        │                                                     │
        ▼                                                     │
   batched O(x) + ∇O(x) evaluator  ◄──── query points ───────┘
        │                                   ▲
        ▼                                   │ (called per PAM iteration)
[CPU]  adaptive tet grid → marching tets → PAM vertex descent → OpenMesh/CGAL cleanup
        │
        ▼
   watertight mesh.ply   (+ per-vertex trust attribute for inspection)
```

### GPU side — batched occupancy field + analytic gradient

**Per-gaussian support.** Each gaussian i has centre μ_i, covariance Σ_i (from scale s_i and
quaternion q_i), opacity α_i (confidence-scaled: α_i ← α_i·c_i). Its unnormalized kernel is
`G_i(x) = exp(−½ (x−μ_i)ᵀ Σ_i⁻¹ (x−μ_i))`. We precompute Σ_i⁻¹ and a cull radius
r_i = 3·√(λ_max(Σ_i)) so a gaussian's influence is treated as zero beyond 3σ.

**Spatial-hash grid (mirrors the tile binner).** Uniform cell size `h = median(r_i)`.
Two-pass build, structurally identical to LichtFeld's screen-tile pass
(`Intersect.h:12,33,44,54`) but in ℝ³:
1. **Count pass** — each gaussian stamps a cell AABB `[⌊(μ_i−r_i)/h⌋ .. ⌈(μ_i+r_i)/h⌉]`
   (the 3D analogue of `intersect_tile_kernel`'s `tile_min/tile_max`, `IntersectTile.cu:61`),
   counting (gaussian, cell) pairs.
2. **Prefix sum** — `compute_cumsum_gpu` (`Intersect.h:54`) gives scatter offsets.
3. **Scatter + sort** — emit one 64-bit key per pair, `cell_hash << k | gaussian_id`
   (the world-cell analogue of `cid_enc` key packing, `IntersectTile.cu:79`), then
   `radix_sort_double_buffer` (`Intersect.h:44`) so all gaussians of a cell are contiguous.
   A per-cell `offsets` array (as `launch_intersect_offset_kernel`, `Intersect.h:33`) gives
   O(1) lookup of a cell's gaussian range.

**Evaluation kernel.** Given a batch of N_q query points (one CUDA thread per query):
- Look up the query's cell and its 3×3×3 neighbourhood, gather candidate gaussian ids from
  the sorted range.
- For each candidate, `d = x − μ_i`; `m = Σ_i⁻¹ d`; `G_i = exp(−½ dᵀm)`; `a_i = α_i·G_i`.
- Accumulate transmittance `T = Π(1 − a_i)` in log space (`logT += log(1 − a_i)`,
  clamped) for stability; `O(x) = 1 − exp(logT)`.
- **Analytic gradient**, needed by PAM: since `∂G_i/∂x = −G_i·(Σ_i⁻¹ d)` and
  `∂O/∂x = (1−O)·Σ_i [ α_i·(∂G_i/∂x) / (1 − a_i) ]`, accumulate the bracketed vector alongside
  `logT` in the same pass — one gather, both outputs. Guard `(1 − a_i)` away from 0.

Batches of ~10⁶ query points fit comfortably in L4 (24 GB) memory; PAM calls this evaluator
once per descent iteration on the live vertex set (tens of thousands to low millions of
points), which is why a single fused O+∇O pass matters.

### CPU side — adaptive tets → marching tets → PAM → cleanup

1. **Adaptive tet grid.** Build a tetrahedral lattice over the splat AABB, refined where
   gaussian density is high. For **objects** (bounded) a regular grid subdivided by density
   suffices; for **unbounded** scenes we hand off to CoMe's **Fast Marching Tetrahedra**
   (`docs/20-references/come-integration.md`) rather than a fixed box. Selection is a flag,
   not a fork of the code.
2. **Sample `O` at tet vertices** using the GPU evaluator; classify each vertex inside/outside
   vs τ=0.5.
3. **Marching tets** on sign changes → an initial (rough) triangulation straddling the
   isosurface.
4. **Primal Adaptive Meshing descent.** For each vertex v near the surface, Newton/gradient
   step toward τ=0.5 using the analytic gradient:
   `v ← v − (O(v) − τ)·∇O(v)/‖∇O(v)‖²`, iterate to `|O(v) − τ| < ε` or a step cap. This is
   where the analytic ∇O earns its place — finite differences would need 6× the O evaluations
   per step.
5. **Cleanup** — OpenMesh/CGAL: remove non-manifold edges, fill pinholes, keep the largest
   component (matching v1's "single main component" gate), Laplacian-lite smoothing that
   respects the trust attribute.
6. **Trust attribute.** Confidence carried through as a per-vertex `trust` scalar (mean
   confidence of the gaussians dominating `O` at that vertex) so the stripped viewer can grey
   out low-trust geometry rather than silently trusting it.

### Parameters

| Param | Default | Notes |
|---|---|---|
| `--isosurface_value` (τ) | 0.5 | GaussianWrapping transmittance threshold. |
| cull σ | 3.0 | zero influence beyond 3σ; sets `r_i`. |
| cell size `h` | median(r_i) | spatial-hash grid pitch. |
| query batch | 1e6 pts | fits L4 24 GB with grid resident. |
| PAM descent iters | ≤ 8 | cap; exit on `|O−τ|<ε`. |
| PAM ε | 1e-3 | isosurface tolerance. |
| rasterizer | `ours` | median-depth; RaDeGS is fallback. |
| tet backend | `mc` \| `fmt` | objects → MC-style; unbounded → CoMe FMT. |

### Where it plugs into the pipeline

The mesher is a distinct stage after training in `splat_all_v2.sh`, resumable by the same
`.done`-flag design as `splat_all_xt2.sh`:

```
frames → poses → geo → depth-export → TRAIN (LichtFeld CUDA on L4)
                                          │  emits <site>/splat.ply   [exporter.hpp:59]
                                          ▼
                                    MESH v1 (tsdf_fuse.py)      → mesh_v1.ply   (baseline)
                                          │
                                          ▼
                                    MESH v2 (this doc, CUDA on L4)
                                       O(x)/∇O grid + tets + PAM → mesh_v2.ply  (+ trust)
                                          │
                                          ▼
                                    gate: mesh_chamfer.py vs D455 GT
                                          │
                                          ▼
                                    stripped viewer  (loads mesh_v{1,2}.ply + splat + poses/;
                                                     optional THERMAL appearance toggle)
```

Because both TRAIN and MESH v2 run CUDA on the same L4, mesh v2 needs no extra host — it reads
`splat.ply` off L4 disk in place. The product handoff is the **stripped viewer** (`CONTRACT.md`
glossary): point-cloud / splat / mesh load from real `poses/` + trained artifacts (PLY/SOG/SPZ),
plus the optional THERMAL appearance toggle. Cite as source (do not graft the flight site):
`orin-drone/flight-ui-static/static/scan-viewer.js` and `__arachnidSetThermal` / scan-inspect
thermal-on-geometry; engine counterpart `pc-renderer.js`. Host locally on `:8797` only as a
file server for that viewer + pipeline artifacts — **not** the engine FLOW rail, not
`local-server.mjs` `/api/studio/*`, not `arachnid-flight.vercel.app`. `make_splat_sample.py` is
prior-art fixture glue only (fake-orbit / CDR-mcap), not the long-term viewer contract.
Orchestration ownership is `docs/30-pipeline/meshing-pipeline.md`; this doc owns only the v2
stage internals.

### NOW vs LATER (explicit)

| | NOW (this doc) | LATER (`docs/00-overview/FUTURE-metal-port.md`) |
|---|---|---|
| O(x)+∇O(x) kernel | GaussianWrapping PyTorch+CUDA, adapted | hand-written Metal analytic-gradient kernel |
| Runs on | L4 (`atl4s-l4-vm-1`, 34.47.6.187), CUDA | Apple Silicon, in-studio |
| Splat source | LichtFeld PLY (`exporter.hpp:59`) | same |
| Binning | 3D spatial hash mirroring `IntersectTile.cu` | Metal-native, same layout |
| Role | ships mesh v2 | must match L4 chamfer = parity oracle |

The CPU stages (tet grid, marching tets, PAM, OpenMesh/CGAL) are identical NOW and LATER —
only the O/∇O evaluator changes host. That is deliberate: it minimizes what the Metal port has
to re-verify.

## Interfaces & contract touchpoints

**Reads (inputs):**
- LichtFeld-trained splat PLY — produced by `io::save_ply` (`src/io/include/io/exporter.hpp:59`;
  attributes `:62`). Position, opacity, scale, rotation, SH.
- Per-gaussian confidence from `docs/20-references/come-integration.md` (CoMe accumulators:
  opacity, color-variance, normal-variance, depth-consistency).
- `poses/meta/geo.json` `T_enu_from_model` + `scale_source` (`CONTRACT.md`) — the mesh is
  emitted in the same ENU-scaled frame as the splat so chamfer-vs-D455 is apples-to-apples.

**Writes (outputs):**
- Watertight `mesh.ply` with per-vertex `trust` attribute.
- Consumed by `docs/30-pipeline/meshing-pipeline.md` (mesh v2 stage) and loaded into the
  stripped viewer (mesh/splat PLY + optional thermal appearance). `:8797` may serve those
  files; it is not a job API or FLOW console.

**Does NOT touch:** the LichtFeld trainer's C++/CUDA (no meshing added there), the `poses/`
`images|sparse|depth|conf` producers (front-end concern), any LichtFeld CLI training flag, or
any arachnid-flight / FLOW / `make_splat_sample` product UI. It reads only the exported PLY
and the CoMe confidence sidecar.

**Reuses (cite):**
- `arachnid-ops/apps/engine/scripts/segment-align/tsdf_fuse.py` — v1 baseline + PLY-writer
  pattern to match on output.
- Binning design mirrored from `src/training/rasterization/gsplat/{IntersectTile.cu,Intersect.h}`
  and `.../fastgs/.../buffer_utils.h` in the fork — mirrored, not linked (separate process).
- Program plan meshing spec `~/.claude/plans/we-are-having-so-snoopy-alpaca.md:276-284`.

## Risks & open questions

- **`(1 − a_i) → 0` blow-up.** Very opaque overlapping gaussians drive the log-transmittance
  and the gradient denominator toward singular. Mitigation: clamp `a_i ≤ 1−δ` (δ≈1e-4); needs
  tuning against real airframe splats where paint is near-opaque.
- **Grid pitch vs mixed scales.** A single `h = median(r_i)` wastes work when scales span
  orders of magnitude (fine cracks + large fuselage panels). A two-level grid may be needed;
  defer until profiled.
- **PAM convergence on thin structures.** The exit metric demands "thin-structure survival,"
  but descent can collapse a two-sided thin sheet to one surface if τ isolines merge. May need
  per-region τ or a min-thickness guard.
- **CoMe dependency ordering.** Confidence-weighted `O(x)` needs the CoMe accumulators; if
  come-integration slips, ship an unweighted v2 first (all c_i = 1) and add weighting after.
- **FMT vs bounded MC boundary.** Which scenes count as "unbounded" is a judgment call;
  wrong choice wastes tets or clips the scene. Owned by `docs/30-pipeline/meshing-pipeline.md`.
- **Parity drift (future).** The Metal port must match this L4 mesh; if we tune CUDA-specific
  numerics (e.g. `__expf` fast-math), we widen the tolerance the Metal kernel must hit. Keep a
  fp64 reference path for the oracle.

### Exit metric

Mesh v2 passes when, versus v1 TSDF (`tsdf_fuse.py`), it achieves **≥ 20% chamfer improvement**
(new `mesh_chamfer.py` vs D455 TSDF ground truth) **OR** equal chamfer at **≥ 5× fewer
triangles**, with **thin-structure survival**, and **≤ 2 min wall-clock for 1 M gaussians** on
the L4. Manifold, single main component (inherited from v1's gate). Full gate wiring lives in
`docs/30-pipeline/meshing-pipeline.md`.

## Citations

- `CONTRACT.md` — problem statement, output contract, viewer fence / Viewer glossary,
  reference summary #4 (GaussianWrapping), #5 (CoMe), L4 identity, LichtFeld architecture
  anchors.
- Viewer source (cite, do not graft): `orin-drone/flight-ui-static/static/scan-viewer.js`,
  `__arachnidSetThermal` / scan-inspect thermal-on-geometry; engine `pc-renderer.js`.
- `make_splat_sample.py` — prior-art fixture glue only (not the product viewer path).
- Fork branch `metal-port` at `~/dev/arachnid-lichtfeld`:
  - `src/io/include/io/exporter.hpp:59` — `save_ply(const SplatData&, const PlySaveOptions&)`.
  - `src/io/include/io/exporter.hpp:62` — `get_ply_attribute_names`.
  - `src/training/rasterization/gsplat/IntersectTile.cu:21` — `intersect_tile_kernel`.
  - `src/training/rasterization/gsplat/IntersectTile.cu:61` — tile AABB `tile_min/tile_max`.
  - `src/training/rasterization/gsplat/IntersectTile.cu:79,88` — 64-bit key packing.
  - `src/training/rasterization/gsplat/Intersect.h:12,33,44,54` —
    `launch_intersect_tile_kernel`, `launch_intersect_offset_kernel`,
    `radix_sort_double_buffer`, `compute_cumsum_gpu`.
  - `src/training/rasterization/fastgs/rasterization/include/buffer_utils.h:222` —
    `packed_instance_depth_bits`.
- `arachnid-ops/apps/engine/scripts/segment-align/tsdf_fuse.py` — v1 TSDF baseline (126 lines,
  Open3D `ScalableTSDFVolume`, `extract_triangle_mesh`).
- `~/.claude/plans/we-are-having-so-snoopy-alpaca.md:264-284` — v1/v2 meshing spec and exit
  metrics (prior art; NOW-vs-LATER inverted here because the Metal port is deferred).
- GaussianWrapping — github.com/diego1401/GaussianWrapping (entry points
  `train_and_extract_gw_ours.py`, `primal_adaptive_meshing_extraction.py`).
- CoMe — github.com/r4dl/CoMe (Fast Marching Tetrahedra, confidence framework).
- Cross-references: `docs/30-pipeline/meshing-pipeline.md`,
  `docs/20-references/come-integration.md`, `docs/00-overview/FUTURE-metal-port.md`.
