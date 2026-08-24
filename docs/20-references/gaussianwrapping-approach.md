# GaussianWrapping — approach

Turning a trained 3D Gaussian splat into a watertight, textured surface by reading the
Gaussians as stochastic oriented surface elements and extracting the transmittance
isosurface. This is the "what it is" doc — the meshing math and the design choices the
reference makes. How ARACHNID actually builds and runs this (CUDA on the L4 now,
Metal-analytic later) lives in `docs/20-references/gaussianwrapping-integration.md` and
`docs/30-pipeline/meshing-pipeline.md`.

## Purpose

The new pipeline (per `CONTRACT.md`) fixes video splats by adopting LichtFeld-Studio (CUDA
on the L4) as the trainer and building a meshing stage around it. A splat is a cloud of
anisotropic Gaussians — great for novel-view rendering, useless as an inspection deliverable
until it becomes a metric, watertight surface a technician can measure a crack or a dent on.
GaussianWrapping is one of the two mesh references (with CoMe) that turns the trained splat
into a `.ply` surface. This doc pins down *what GaussianWrapping does and why it works*, so
the integration docs can wire it in without re-deriving the math or the trade-offs.

The specific failure it addresses: naive surface extraction from a splat (e.g. depth-render
+ TSDF, our v1 fallback) blurs thin structures and floats where Gaussians are sparse.
GaussianWrapping's occupancy formulation and its Primal Adaptive Meshing (PAM) refinement
recover **thin structures** — the canonical example is bicycle-wheel spokes — which maps
directly onto ARACHNID inspection targets: antenna elements, fastener heads, wire bundles,
fin edges, lattice/truss members. Detail we lose in TSDF is detail an inspector needs.

## Current state

GaussianWrapping is the reference at **github.com/diego1401/GaussianWrapping**, summarized
verbatim in `CONTRACT.md` §"Verified reference summaries" #4. Its facts, as we will cite
them:

- **Interpretation.** 3D Gaussians are treated as **stochastic oriented surface elements** —
  not just view-dependent blobs but samples of an underlying surface, each carrying a
  position, an oriented (anisotropic) covariance, and an opacity. The surface is defined
  *implicitly* by where these elements pile up to full occupancy.
- **Occupancy / transmittance isosurface.** A scalar field `O(x)` is built from the
  Gaussians and the surface is its `τ = 0.5` level set, exposed as `--isosurface_value`.
- **Primal Adaptive Meshing (PAM).** Sample candidate points from an existing (coarse) mesh,
  gradient-descend them onto the isosurface, and reconstruct via Delaunay.
- **Two rasterizers.** A median-depth rasterizer the authors label **"ours"** (faster,
  better quantitative metrics) and a **RaDeGS**-style rasterizer (smoother surfaces). The
  choice is a metrics-vs-smoothness trade.
- **Inputs / outputs.** Input: **COLMAP datasets** (images + `sparse/0` intrinsics/poses).
  Output: a **watertight, textured `.ply`** mesh.
- **Stack.** **PyTorch + custom CUDA kernels**, the kernels drawn from the GGGS / SOF
  lineage (Gaussian-surface / surfels-of-Gaussians work).
- **Entry points.** `train_and_extract_gw_ours.py`, `train_and_extract_gw_radegs.py`,
  `primal_adaptive_meshing_extraction.py`.

**Code-release status:** the repo exists with the three entry points above; ARACHNID has not
yet cloned/built it, so exact flag surfaces and kernel names beyond `--isosurface_value` are
**to be verified at integration time** (tracked in the integration doc, not asserted here).
No `file:line` claims are made against a local checkout in this doc for that reason; the
citations below are the repo and the CONTRACT summary.

## The meshing math

This is the heart of the doc. Three pieces: the occupancy field, the isosurface, and PAM.

### 1. Gaussians as stochastic oriented surface elements

A trained splat gives, per Gaussian `i`: mean `μ_i ∈ ℝ³`, covariance `Σ_i = R_i S_i² R_iᵀ`
(rotation `R_i`, per-axis scales `S_i`), and opacity `α_i ∈ (0,1]`. The unnormalized 3D
Gaussian response at a query point `x` is

```
G_i(x) = exp( −½ (x − μ_i)ᵀ Σ_i⁻¹ (x − μ_i) )     ∈ (0, 1]
```

"Oriented surface element" means we read `Σ_i` as a flat, oriented disk: after training a
surface-style splat, the smallest eigenvalue axis of `Σ_i` is (near-)normal to the local
surface and the two large axes span the tangent plane. So each Gaussian is a fuzzy,
oriented surfel — a probabilistic patch of surface, not a volumetric ball. "Stochastic"
means each contributes a *probability of occupancy* weighted by `α_i·G_i(x)`, and the
surface emerges only where many of these agree.

### 2. The occupancy / transmittance isosurface

Define occupancy at `x` by combining every Gaussian's contribution as independent
probabilistic coverage — one minus the probability that *no* Gaussian covers `x`:

```
O(x) = 1 − Π_i ( 1 − α_i · G_i(x) )
```

This is exactly the CONTRACT-specified field. Read it as a **transmittance** complement:
the product `T(x) = Π_i (1 − α_i·G_i(x))` is the probability the point is "empty"
(transmits), and `O(x) = 1 − T(x)` is the probability it is "occupied" (occluded). It is the
volumetric-rendering alpha-compositing rule evaluated *at a point in space* rather than along
a camera ray — which is why it inherits the splat's own opacity semantics for free and needs
no separate density head.

Properties that make this the right field to mesh:

- `O(x) → 0` far from all Gaussians (empty space, full transmittance), `O(x) → 1` deep
  inside a dense cluster (fully occupied). It is bounded in `[0, 1)` and monotone in each
  `α_i·G_i(x)`.
- The **surface is the level set** `{ x : O(x) = τ }` with `τ = 0.5` (`--isosurface_value`).
  τ = 0.5 is the natural "half-occupied" boundary — the point where a coverage transition
  crosses even odds. Lowering τ inflates the surface outward (captures fainter/thinner
  structure, risks blobbing); raising τ erodes it inward (tighter, risks holes on thin
  parts). It is the single most important extraction knob and is exposed as
  `--isosurface_value` on the entry-point scripts.
- Because opacity `α_i` is baked in, low-opacity floaters contribute little to `O`, so the
  isosurface is naturally more robust to the wispy background Gaussians that wreck a plain
  density threshold.

Evaluating `O(x)` naively is O(N_gaussians) per query and the mesh needs millions of
queries, so a spatial acceleration structure (grid/hash over Gaussian supports, query only
the few Gaussians whose 3σ ellipsoid contains `x`) is mandatory — a *build* concern deferred
to `gaussianwrapping-integration.md`, noted here only because the math is otherwise
intractable.

### 3. Primal Adaptive Meshing (PAM)

Marching-cubes over a dense voxel grid of `O(x)` gives a first surface but wastes resolution
in flat regions and *still under-resolves thin structures* (a spoke thinner than a voxel
falls between samples). PAM is the adaptive refinement that fixes this. The loop:

```
PAM(mesh_0, O, τ):
  1. SAMPLE   candidate points from an existing mesh (mesh_0: a coarse marching-cubes
              or convex-hull seed) — denser where curvature/error is high.
  2. DESCEND  gradient-descend each candidate onto the isosurface: move x along ∇O(x)
              to drive O(x) → τ, i.e. minimize (O(x) − τ)². The oriented-surfel reading
              gives a well-behaved ∇O (points across the thin dimension of a surfel),
              so points snap onto the true surface, threading spokes and edges a fixed
              grid misses.
  3. RECONSTRUCT  build the mesh from the refined, on-surface point set via Delaunay
              (tetrahedralization → surface triangulation).
  4. (optionally) iterate: use this mesh as mesh_0 and re-sample where residual
              |O(x) − τ| stays high.
```

Why "primal" and "adaptive": points live *on the primal surface* (not on a fixed lattice)
and sampling density *adapts* to geometry. The payoff is watertightness (Delaunay closes
the surface) plus fidelity on thin/high-curvature structure that grid methods smear. This is
the mechanism behind the spoke-capture result and the reason we want PAM for
inspection-grade detail rather than TSDF alone.

### Rasterizer choice: median-depth "ours" vs RaDeGS

PAM and the isosurface both need per-view depth/normal renders (for supervision during the
short surface-refinement training and for seeding candidates). GaussianWrapping ships two:

| Rasterizer | Character | When to pick |
|---|---|---|
| **median-depth ("ours")** | Depth = the splat's median-transmittance depth per ray. **Faster, better quantitative metrics** (Chamfer / F-score). Slightly sharper, can be locally noisier. | Default. Inspection where metric accuracy is the deliverable — measuring a defect. Matches our `wall_metric.py` / `mesh_chamfer` gates. |
| **RaDeGS** | Ray-distance / regularized depth-Gaussian rasterization. **Smoother** surfaces, better visual continuity, marginally worse on hard metrics. | When the mesh is for Viewer appearance (THERMAL recolor on the same RGB geometry, hero renders) and smoothness beats last-millimeter accuracy. |

The trade is metrics vs smoothness, entry-point-selected:
`train_and_extract_gw_ours.py` vs `train_and_extract_gw_radegs.py`. Our default is **"ours"**
because the whole point of the pipeline is a measurable surface; RaDeGS stays available for
the appearance path. This selection is realized in the integration/meshing docs — here we
only state the trade so downstream docs commit to it deliberately.

### Thin-structure capture — why it matters to inspection

The occupancy field + PAM gradient-descent + Delaunay chain is what lets GaussianWrapping
recover structures a voxel/TSDF method drops: bicycle **spokes** in the paper's examples.
For ARACHNID that translates into the features inspection actually cares about — antenna
whips and elements, fastener/rivet heads, control-surface edges, wire and cable bundles,
truss/lattice members, thin fins. If the mesh cannot represent a spoke, it cannot represent
a hairline crack lip or a raised fastener, so this is not a cosmetic property — it is why
GaussianWrapping is in the corpus at all.

## What we take / change

- **Take: the occupancy isosurface `O(x)=1−Π(1−α_iG_i(x))` at τ=0.5 as our v2 mesh
  formulation.** It reuses the splat's own opacity, needs no extra density network, and is
  robust to floaters — the right field to mesh a LichtFeld splat.
- **Take: PAM** as the refinement that buys thin-structure fidelity and watertightness over
  plain marching-cubes/TSDF. This is the differentiator vs our v1 TSDF fallback.
- **Take: the median-depth "ours" rasterizer as the default**, RaDeGS reserved for the
  Viewer appearance / THERMAL path. Decisive: metrics first.
- **Adapt: the input path.** GaussianWrapping ingests a COLMAP dataset and trains its *own*
  surface-style splat. In our pipeline the trainer is **LichtFeld on the L4**, fed by the
  `poses/` contract. The integration doc decides whether we (a) run GaussianWrapping's own
  short surface-training pass seeded from LichtFeld output, or (b) port just the
  occupancy-field + PAM *extractor* to run on an already-trained LichtFeld splat. This
  approach doc does not pick (a) vs (b) — it defines the math both would use.
- **Change / defer: the runtime.** GaussianWrapping's custom CUDA kernels run **on the L4**
  now (consistent with the CONTRACT decision to keep meshing CUDA-on-L4 and drop the Metal
  port). The Metal-analytic-gradient version of this exact math is future work — see
  `docs/00-overview/FUTURE-metal-port.md` and the mesher build plan in
  `docs/30-pipeline/meshing-pipeline.md`. We deliberately do **not** attempt a Metal port of
  these kernels now.
- **Do NOT: reinvent surfel semantics.** We reuse the GGGS/SOF-lineage interpretation as-is;
  our contribution is the pipeline wiring and the LichtFeld coupling, not new surface math.
- **Compose with CoMe, don't choose.** GaussianWrapping (geometry-exact isosurface + PAM)
  and CoMe (confidence-weighted losses + FMT for unbounded scenes) are complementary; how
  they unify into one v2 mesher is `docs/30-pipeline/meshing-pipeline.md`'s job, not this
  doc's.
- **Do NOT: graft the flight operator console.** Mesh delivery is the **stripped
  point-cloud / splat Viewer** plus optional THERMAL recolor only (`CONTRACT.md` glossary +
  viewer fence) — cite `orin-drone/flight-ui-static/static/scan-viewer.js` /
  `__arachnidSetThermal` as source, do not wire arachnid-flight, the FLOW rail, maps/OSM,
  telemetry, bag/S3, INSPECT PiP, or `:8797` `/api/studio/*` job APIs. Host `:8797` only as
  a local file server for that Viewer + pipeline artifacts. `make_splat_sample.py` is
  prior-art fixture glue only, not the product Viewer UI.

## Interfaces & contract touchpoints

This doc specifies an approach; the concrete wiring is in the integration/meshing docs.
Touchpoints it implies:

- **Reads (from the `poses/` contract, `CONTRACT.md`):** `images/` and `sparse/0/{cameras,
  images,points3D}.bin` — the COLMAP dataset GaussianWrapping expects as input. Optionally
  `depth/%04d.png` + `conf/%04d.png` (16-bit mm metric depth, 8-bit confidence) if the
  extractor consumes depth priors to seed/supervise; `meta/geo.json`
  (`T_enu_from_model`, `scale_source`) to place the resulting mesh in metric ENU.
- **Consumes (from the trainer):** the trained LichtFeld splat — per-Gaussian `μ, Σ (R,S),
  α` — as the substrate for `O(x)`. LichtFeld export API lives at
  `src/io/include/io/exporter.hpp:59` per `CONTRACT.md` §LichtFeld architecture (re-verify
  against the fork before citing).
- **Writes:** a watertight textured `.ply` — the v2 mesh artifact that
  `docs/30-pipeline/meshing-pipeline.md` gates. Downstream inspection is the stripped
  Viewer with optional THERMAL appearance (`docs/30-pipeline/thermal-ride-along.md`), not
  the `:8797` engine console / FLOW / arachnid-flight as product. The Viewer loads real
  `poses/` + trained splat/mesh (PLY/SOG/SPZ) and optional thermal appearance.
- **Reference entry points (upstream):** `train_and_extract_gw_ours.py`,
  `train_and_extract_gw_radegs.py`, `primal_adaptive_meshing_extraction.py`; the sole
  confirmed flag is `--isosurface_value` (τ, default 0.5).
- **Reuses (ARACHNID):** verification `wall_metric.py` / `mesh_chamfer` for the metrics that
  justify the "ours" rasterizer default; `tsdf_fuse.py` is the v1 fallback this v2 approach
  supersedes (both cited in `CONTRACT.md` §Existing assets). `make_splat_sample.py` —
  prior-art fixture glue only (fake-orbit / CDR-mcap samples); not the long-term Viewer
  contract.

## Risks & open questions

- **Code maturity.** Beyond the three entry points and `--isosurface_value`, the flag/kernel
  surface is unverified until we clone and build. Everything past τ is "to be confirmed at
  integration," not asserted here.
- **Extract-only vs full retrain.** Whether we can run the occupancy+PAM extractor directly
  on a LichtFeld splat or must run GaussianWrapping's own short surface-training pass is the
  central open integration question (drives cost, coupling, and whether LichtFeld needs a
  surface-normal regularizer). Decided in the integration doc.
- **Kernel build on L4.** Custom CUDA kernels (GGGS/SOF lineage) must build against the L4's
  CUDA toolchain (CONTRACT: CUDA-12.8 in the LichtFeld tree). ABI/version drift is a real
  risk; owned by `deploy-lichtfeld-cuda-l4.md` / the integration doc.
- **`O(x)` evaluation cost.** Without a spatial hash the field is intractable at mesh
  resolution; the acceleration structure is a build requirement, not optional.
- **τ sensitivity on thin parts.** τ=0.5 is the documented default but thin structures are
  exactly where τ choice flips between holes and blobs — needs a small per-scene sweep and a
  gate, defined in the meshing pipeline doc.
- **Metric scale correctness.** GaussianWrapping outputs in the splat's frame; the mesh is
  only inspection-useful once placed via `meta/geo.json` `T_enu_from_model`. Scale error
  from the pose front-end (CONTRACT: GPS/ENU 2.4–4.3 m; depth bowing 46 cm) propagates into
  the mesh — mitigated upstream, verified downstream.
- **Metal parity.** Porting these kernels to Metal-analytic-gradient is explicitly future
  work; the CUDA-on-L4 mesh becomes the parity oracle for that port (per CONTRACT).

## Citations

- `CONTRACT.md` §"Verified reference summaries" #4 (GaussianWrapping), §"The `poses/` output
  contract", §"Glossary" (Trainer / Viewer / L4), §"Viewer fence", §"LichtFeld architecture"
  (export API `src/io/include/io/exporter.hpp:59`, CUDA-12.8), §"Existing ARACHNID assets"
  (`tsdf_fuse.py`, `wall_metric.py`; `make_splat_sample.py` as prior-art fixture glue only).
- **github.com/diego1401/GaussianWrapping** — entry points `train_and_extract_gw_ours.py`,
  `train_and_extract_gw_radegs.py`, `primal_adaptive_meshing_extraction.py`; flag
  `--isosurface_value` (τ=0.5); PyTorch + custom CUDA (GGGS/SOF lineage).
- `docs/20-references/gaussianwrapping-integration.md` — our extractor build, spatial hash,
  PAM descent implementation, mesh v2 (companion doc, by path).
- `docs/30-pipeline/meshing-pipeline.md` — unifies GaussianWrapping + CoMe; v1 TSDF → v2
  occupancy+FMT+PAM; exit metrics (by path).
- `docs/30-pipeline/thermal-ride-along.md` — THERMAL appearance on this mesh for the
  stripped Viewer (by path); not flight-console grafting.
- `docs/00-overview/FUTURE-metal-port.md` — deferred Metal-analytic-gradient port; CUDA-on-L4
  is its parity oracle (by path).
- `orin-drone/flight-ui-static/static/scan-viewer.js` — Viewer + THERMAL toggle source
  (cite only; do not graft the flight site).
