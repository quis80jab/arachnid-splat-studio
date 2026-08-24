# Parity & end-to-end verification

The single verification strategy for the whole `splat_all_v2` system: a per-stage **gates
table** every run must clear, a **golden-fixture harness** on the L4 CUDA trainer that is the
parity oracle for the future Metal port, and one **end-to-end proof** command that takes an
XT2 `.mov`+`.srt` to a mesh and splat **visible in the stripped Viewer** with THERMAL on/off
(`CONTRACT.md` glossary + Viewer fence — not the flight site or a CDR-mcap console path).

## Purpose

"Splats from video keep failing" was never caught early because nothing measured *where* the
pipeline went wrong — Brush was a black box (no logs, no metrics) and the only signal was a
bad-looking splat at the end. This doc makes failure legible and non-regressive: (1) every
stage has a pass/fail number and the exact tool that computes it, so a run stops at the stage
that broke instead of producing a plausible-but-wrong mesh; (2) the CUDA-on-L4 trainer we
ship now is frozen as a numerical oracle so the deferred Metal port can be proven bit-close
later without re-litigating correctness; (3) a single command reproduces the full path on our
four real XT2 flights, turning "it looks better" into "wall RMS ≤ 0.10 m on all four." This
is the acceptance contract for the whole corpus — every other doc's design is only "done"
when its stage clears its gate here.

## Current state

- **LichtFeld already ships a golden-value discipline we extend, not invent.** Golden
  parameter snapshots live at `tests/data/param_json_golden/{mrnf,mcmc,igs_plus}.json`
  (one per training strategy); `mrnf.json` pins e.g. `"depth_loss_mode": "ssi"`,
  `"depth_loss_weight": 2.0`, `"bilateral_grid_lr": 0.002` — a serialization/round-trip
  oracle. The SSIM term is `float lambda_dssim = 0.2f`
  (`src/core/include/core/parameters.hpp:137`).
- **A fixture-not-in-SOURCES pattern already exists.** `tests/cuda_fixtures/` holds nvcc TUs
  intentionally excluded from every target's SOURCES; a host gtest asserts their presence and
  content (`tests/CMakeLists.txt:1070`–`1075`). The positive counterpart
  `tests/cuda_fixtures/device_fault_negative_result.cu` and its `..._error_hpp.cu` sibling
  are the current inhabitants. This is the directory our numeric dump fixtures join.
- **The trainer is one 8493-line file** (`src/training/trainer.cpp`), so kernel-level parity
  cannot be read off the source — it must be measured at kernel boundaries via dumped tensors.
- **The strategy registry** (`src/training/strategies/strategy_factory.cpp:31`,
  `register_builtins()`) is what a golden run pins to a named strategy so the oracle is
  reproducible.
- **ARACHNID verification scripts already exist and are proven** at
  `arachnid-ops/apps/engine/scripts/segment-align/`: `wall_metric.py` (RANSAC the dominant
  vertical plane, report its thickness), `wall_nframes.py` (wall RMS vs frame count, to tell
  per-pixel noise from per-view bias), `colmap_geo_report.py` (model→ENU scale + registered
  count + camera ENU extent), and `tsdf_fuse.py` (multi-view depth → fused PLY + optional
  mesh). There is **no chamfer tool yet** — `mesh_chamfer.py` is new here.
- `make_splat_sample.py` is **prior-art fixture glue only** (fake-orbit / CDR-mcap samples);
  it is **not** the long-term Viewer contract (`CONTRACT.md` Viewer fence). The Viewer loads
  real `poses/` + trained splat/mesh (PLY/SOG/SPZ) and optional thermal appearance.

## What we take / change

- **Take** LichtFeld's golden-JSON idea and the `cuda_fixtures/`-excluded-from-SOURCES
  pattern, and **extend** it in one direction the upstream tree does not: a **dump mode** that
  writes intermediate kernel I/O to `.npz` + a `manifest.json`, so the same seeded run is
  replayable and diffable across backends.
- **Take** all five ARACHNID scripts verbatim as gate tools — do not reimplement wall metrics
  or geo reports.
- **Add** exactly one new script, `mesh_chamfer.py`, because mesh accuracy needs a
  surface-to-surface metric the wall-plane tools cannot give.
- **Do NOT** build a Metal parity runner now. We only *produce and freeze the oracle
  artifacts* (`.npz` + manifest + tolerance table) so the deferred port has something to test
  against. The comparator that consumes them belongs to `docs/00-overview/FUTURE-metal-port.md`.
- **Do NOT** gate on visual quality (LPIPS/eyeballing) as a blocker. Gates are metric and
  reproducible; perceptual scores are reported for context only.

## Design

### 1. The GATES table

Every `splat_all_v2` stage writes a `.done` flag only after its gate passes (the
`splat_all_xt2.sh` `.done`/gate scaffold, reused). A failed gate halts the pipeline **at that
stage** and prints the offending number, so the operator debugs poses instead of staring at a
smeared mesh. Targets are from `CONTRACT.md` and `docs/00-overview/pipeline-and-gates.md`.

| Stage | Gate ID | Metric | Target | Tool | Contract field read |
|-------|---------|--------|--------|------|---------------------|
| Poses | `G-POSE-REG` | fraction of input frames registered into a single model | ≥ 0.95 | `colmap_geo_report.py` (registered count ÷ input frames) | `sparse/0/images.bin` |
| Poses | `G-POSE-ONE` | number of reconstructed models (fragments) | exactly 1 | `colmap_geo_report.py` (model dir count) | `sparse/0/` |
| Poses | `G-POSE-REPROJ` | mean reprojection error | ≤ 1.2 px | COLMAP `model_analyzer` (parsed by the gate wrapper) | `sparse/0/points3D.bin` |
| Geo | `G-GEO-ENU` | median camera-position error vs GPS/ENU after alignment | ≤ 4 m | `colmap_geo_report.py` (model→ENU scale + residuals) | `meta/geo.json` (`enu_origin_llh`, `T_enu_from_model`, `gps_sigma_m`) |
| Depth | `G-DEPTH-RAW` | single-view wall RMS (diagnostic, not a blocker) | reported | `wall_nframes.py` (k=1 row) | `depth/%04d.png`, `conf/%04d.png` |
| Depth | `G-DEPTH-CORR` | corrected (de-bowed, affine-fit) accumulated wall RMS | ≤ 0.15 m | `wall_metric.py` on corrected depth | `depth/%04d.png` + `meta/frames.json` affine `(a,b)` |
| Train | `G-TRAIN-CONVERGE` | trainer completes; loss + gaussian count within golden envelope | pass | golden-fixture harness (below) + `colmap_geo_report.py` scale check on export | `.licht` / exported `.ply` |
| Mesh | `G-MESH-WALL` | wall RMS on the extracted mesh | ≤ 0.10 m | `wall_metric.py` (fed the mesh's sampled surface) | mesh `.ply` |
| Mesh | `G-MESH-CHAMFER` | symmetric chamfer distance vs D455 TSDF ground truth | ≤ 0.05 m (5 cm) | **`mesh_chamfer.py`** (new) | mesh `.ply` vs `tsdf_fuse.py` reference |

Reading the table top-to-bottom is the debugging order. `G-POSE-*` failing means the
front-end (Glob3r/gsfm or depthfirst) is in the low-parallax trap — never proceed to train.
`G-DEPTH-CORR` failing at ≤ 0.15 m but `G-DEPTH-RAW` already thick means per-pixel depth
noise (add frames / de-bow harder); `G-DEPTH-RAW` thin but the accumulation thick means
per-view bias (pose/scale) that averaging cannot fix — exactly the split `wall_nframes.py`
was written to diagnose. `G-MESH-WALL` passing but `G-MESH-CHAMFER` failing means the wall
plane is flat but the rest of the surface (edges, non-planar geometry) drifts.

#### `mesh_chamfer.py` — the one new tool

Ground truth is the D455 depth already fused by `tsdf_fuse.py` (which inherits the scan's
georeferenced metric frame, so both meshes live in the same ENU units — no scale guessing).
The metric is the standard symmetric chamfer distance:

```
mesh_chamfer.py <candidate.ply> <reference.ply> [--sample 200000] [--trim 0.02] [--report out.json]

  1. sample N points uniformly by area from each mesh surface
  2. build a KD-tree per side (reuse open3d, already a tsdf_fuse.py dependency)
  3. d_ab = mean_i min_j || a_i - b_j ||      (candidate -> reference)
     d_ba = mean_j min_i || b_j - a_i ||      (reference -> candidate)
     chamfer = 0.5 * (d_ab + d_ba)
  4. also report p95 and the one-sided means (asymmetry exposes missing vs extra surface)
  5. --trim drops the worst `trim` fraction of nearest-neighbour distances before the mean,
     so a few reference-only regions (occlusion, D455 range dropout) don't dominate
  6. exit non-zero if chamfer > 0.05 (the G-MESH-CHAMFER gate)
```

The D455 TSDF reference is captured once per site during a dedicated close-range D455 pass
(the same `/d455/depth`+`/arkit/pose` mcap `wall_metric.py`/`tsdf_fuse.py` already consume)
and cached as `<site>/ref/tsdf_d455.ply`. Where no D455 reference exists (aerial-only XT2
flights), `G-MESH-CHAMFER` is reported as `n/a` and `G-MESH-WALL` becomes the binding mesh
gate.

### 2. The GOLDEN-FIXTURE harness (parity oracle)

The goal is a set of frozen numeric artifacts, produced by the CUDA-on-L4 build we ship now,
that the future Metal port must reproduce within stated tolerances. We build the *producer*
and the *tolerance contract* here; the *comparator* is Metal-port scope.

**Dump mode.** A build-time `LFS_FIXTURE_DUMP=1` flag (env-gated, off in release) makes the
trainer, at seeded checkpoints, serialize kernel-boundary tensors. Seeding is total: fixed
RNG seed, fixed strategy (pinned via `strategy_factory.cpp:31`), fixed golden params (loaded
from `tests/data/param_json_golden/mrnf.json` so the run is already round-trip-verified), one
CUDA stream, deterministic cuBLAS/cuDNN math where available, and atomics explicitly noted as
the non-deterministic exception (see tiers). Output per fixture:

```
tests/cuda_fixtures/golden/<kernel>__<case>/
  in.npz          # named input tensors (fp32 + shapes + dtype)
  out.npz         # named output tensors
  grad.npz        # gradient outputs where the kernel is in the backward path
  manifest.json   # { kernel, case, seed, strategy, git_sha, cuda_ver, gpu,
                  #   param_json_sha, tolerance_tier, tensor_index[], notes }
```

These live under `tests/cuda_fixtures/` — the directory already carved out as
not-in-SOURCES (`tests/CMakeLists.txt:1070`), so the `.npz`/manifest artifacts never enter a
compiled target and a host gtest can assert their presence exactly as it does for the
device-fault fixtures today. The `git_sha` + `cuda_ver` + `gpu` in every manifest make the
oracle honest: a Metal result is only "parity" against the specific CUDA build that produced
the bytes.

**Per-kernel tolerance tiers.** A single global epsilon is wrong — a pointwise activation and
an atomic-scatter gradient have different achievable determinism. Each fixture's manifest
carries one `tolerance_tier`:

| Tier | Kernel class (examples) | Comparison | Tolerance |
|------|-------------------------|------------|-----------|
| **pointwise** | elementwise activation, SH eval, sigmoid opacity, color transform | max abs elementwise diff | `1e-6` |
| **reduction** | sums/means/norms, tile reductions, loss scalars | rel error on the reduced value | `1e-5` |
| **atomic-grad** | scatter-add gradients (per-gaussian grad accumulation), densification counters | max abs diff **with an outlier budget**: ≤ 0.1% of elements may exceed, none by > `1e-2` | `1e-3` typical, budgeted tail |
| **ssim** | D-SSIM loss map / window stats (`lambda_dssim=0.2`) | max abs diff on the SSIM map | `1e-4` |
| **stochastic** | MCMC relocation/noise, sampling-based densify, any RNG-driven kernel | **distributional** — compare mean/variance/histogram (KS statistic under threshold), never pointwise | dist: KS ≤ 0.05 |

The atomic-grad tier exists because scatter-add over gaussians is order-dependent on GPU: two
correct runs on the *same* hardware already differ at ~`1e-4`, so demanding `1e-6` there
would fail the oracle against itself. The outlier budget (fraction-exceeding + hard cap)
captures "same distribution of contributions, different summation order" without hiding a
real bug — a genuinely wrong kernel blows the hard cap or the 0.1% budget immediately.
Stochastic kernels are never compared pointwise across backends; only their statistics are
required to match.

**Self-parity gate (runs now).** Before the artifacts are trusted as an oracle, the harness
runs the CUDA build against its *own* dumps twice with the same seed and asserts every
fixture passes its tier — proving the tolerances are not tighter than the hardware's own
run-to-run noise. This is the only part of the harness that gates a present-day CUDA change
(`G-TRAIN-CONVERGE` includes it); the cross-backend comparison is deferred with the port.

### 3. The E2E PROOF

One command — `splat_all_v2` on the L4 (or a thin L4 job runner), **not** kicked from
`https://arachnid-flight.vercel.app`, FLOW studio APIs, or `:8797` `/api/studio/*` — taking
raw XT2 `.mov`+`.srt` to both a mesh and a splat, with the mesh gated at wall RMS ≤ 0.10 m.
**Human-visible proof** is the artifacts loaded in the **stripped Viewer** (point-cloud /
splat + THERMAL toggle), with thermal appearance on and off on the same RGB geometry:

```
splat_all_v2.sh <site> <flight.mov> <flight.srt>
  → poses/   (front-end: colmap-tuned | gsfm | depthfirst)   [gates G-POSE-*, G-GEO-ENU]
  → depth/   (mono prior + de-bow + affine metric fit)        [gate  G-DEPTH-CORR]
  → train    (LichtFeld CUDA on L4, mrnf strategy)            [gate  G-TRAIN-CONVERGE]
  → mesh     (v1 TSDF → v2 occupancy+FMT+PAM)                 [gates G-MESH-WALL, G-MESH-CHAMFER]
  → Viewer   (load real poses/ + trained splat/mesh PLY/SOG/SPZ;
              THERMAL on/off via __arachnidSetThermal — cite scan-viewer.js, do not graft)
```

The `.srt` carries the DJI GPS/baro telemetry that anchors metric scale into `meta/geo.json`
(`scale_source: gps`, `T_enu_from_model`). Host locally on `:8797` **only as a file server**
for that Viewer + pipeline artifacts — never as an engine console that POSTs jobs or as a
CDR-mcap product path. `make_splat_sample.py` may still appear in prior-art fixture glue for
golden datasets; it is **not** this e2e product path.

**The corpus is `splat_all_v2` running green on all four XT2 flights:**

| Flight | Role | Expected binding gates |
|--------|------|------------------------|
| `garage/Scan1` | baseline, close orbit, has D455 ref | all gates incl. `G-MESH-CHAMFER ≤ 5 cm` |
| `garage/Scan2` | repeat capture → run-to-run stability of the same site | same gates, plus cross-run wall-RMS agreement |
| `JewelryBox` | small object, high parallax — easy poses, hard fine mesh | `G-MESH-WALL`/`G-MESH-CHAMFER` are the stressors |
| `Compound` | **stress**: large aerial orbit, low parallax, GPS-only scale | `G-POSE-*` + `G-GEO-ENU` are the stressors; `G-MESH-CHAMFER` = `n/a` (no D455 ref) |

`garage/Scan1` and `Scan2` are the same physical site, so their two independent runs must
agree on wall RMS to within the depth gate — a cheap regression test that the pipeline is
deterministic end to end, not just per stage. `Compound` is the flight that exercises exactly
the low-parallax failure this whole project exists to fix; it is expected to be the last gate
to go green and is where the front-end doc's parallax handling earns its keep.

### 4. Gate runner & the per-run report

The gates are useless if a human has to eyeball five script outputs. A thin wrapper,
`run_gates.py` (segment-align dir, alongside the tools it calls), runs every applicable gate
for a `<site>` in table order, stops at the first blocking failure, and emits one machine- and
human-readable summary (served beside the artifacts on the `:8797` file server if useful —
not a flight-site / FLOW UI surface):

```
run_gates.py <site> [--from poses|geo|depth|train|mesh] [--report <site>/gates.json]

<site>/gates.json
  { site, git_sha, run_utc, front_end, strategy,
    gates: [ { id, metric, value, target, unit, status: pass|fail|n/a, tool } ],
    verdict: pass|fail, first_failure: <gate-id|null> }
```

`--from` restarts at a stage after a fix without re-running upstream gates. The `status: n/a`
row (e.g. `G-MESH-CHAMFER` on aerial flights) is explicit, never a silent skip — a gate that
did not run is visibly distinct from one that passed. `run_gates.py` is a dispatcher only: it
shells out to the existing tools and parses their numbers, so the metric definitions stay in
one place (the scripts), not duplicated in the runner.

The `.done` flags `splat_all_xt2.sh` already uses become gate-backed: a stage's `.done` is
written iff its `gates.json` rows are all `pass`/`n/a`. A rerun with an existing `.done`
skips recompute; deleting a `.done` (or a failing gate) forces the stage. This is the
regression mechanism — the four-flight corpus is "green" exactly when all four
`<site>/gates.json` verdicts are `pass` and their SHAs match the current build.

**Cadence.** `run_gates.py` on `garage/Scan1` (fastest, has D455 ref, exercises every gate
including chamfer) is the smoke test for any front-end/trainer/mesh change. The full
four-flight sweep is the release gate. The golden-fixture self-parity run is folded into
`G-TRAIN-CONVERGE` so a trainer change that breaks determinism fails the smoke test, not a
later manual audit.

## Interfaces & contract touchpoints

- **Reads** every field of the `poses/` contract: `sparse/0/{cameras,images,points3D}.bin`
  (`G-POSE-*`), `depth/%04d.png` + `conf/%04d.png` + `meta/frames.json` affine `(a,b)`
  (`G-DEPTH-*`), `meta/geo.json` (`enu_origin_llh`, `T_enu_from_model`, `scale_source`,
  `gps_sigma_m`) for `G-GEO-ENU` and for Viewer georeference.
- **LichtFeld surfaces driven:** golden params from `tests/data/param_json_golden/mrnf.json`;
  strategy pinned via `strategy_factory.cpp:31`; SSIM term `parameters.hpp:137`
  (`lambda_dssim`); the new `LFS_FIXTURE_DUMP` env gate on the trainer; fixture artifacts
  under `tests/cuda_fixtures/golden/` (the not-in-SOURCES dir, `tests/CMakeLists.txt:1070`).
- **ARACHNID scripts reused (cite, do not reinvent):**
  `arachnid-ops/apps/engine/scripts/segment-align/wall_metric.py`,
  `.../wall_nframes.py`, `.../colmap_geo_report.py`, `.../tsdf_fuse.py`.
  `make_splat_sample.py` only as prior-art fixture glue for golden datasets — not Viewer UI.
- **New tools authored here:** `mesh_chamfer.py` (same segment-align dir, open3d dependency
  shared with `tsdf_fuse.py`) and `run_gates.py` (dispatcher over the reused scripts, emits
  `<site>/gates.json`).
- **Viewer touchpoint (e2e proof):** loads real `poses/` + trained splat/mesh (PLY/SOG/SPZ)
  and optional thermal appearance; THERMAL on/off on the same geometry. Cite
  `orin-drone/flight-ui-static/static/scan-viewer.js` / `__arachnidSetThermal` — do not graft
  arachnid-flight, FLOW, bag/S3, or `:8797` studio job APIs. `:8797` = local file server for
  Viewer + artifacts only (`CONTRACT.md` Viewer fence).
- **Sibling docs:** stage targets from `docs/00-overview/pipeline-and-gates.md`; the trainer
  build/run and golden-run production from `docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md`;
  the mesh v1→v2 path the mesh gates score from `docs/30-pipeline/meshing-pipeline.md`; the
  parity comparator that consumes the oracle from `docs/00-overview/FUTURE-metal-port.md`.

## Risks & open questions

- **D455 ground truth has its own error.** `tsdf_fuse.py` output is metric but not perfect
  (D455 range noise, occlusion holes). A 5 cm chamfer gate is against a reference that is
  itself ~cm-accurate — the gate certifies "as good as our best measured surface," not
  absolute truth. `--trim` mitigates reference dropout but the residual reference error is a
  floor we accept.
- **No D455 reference for aerial flights.** `Compound` (and any GPS-only flight) cannot run
  `G-MESH-CHAMFER`; `G-MESH-WALL` is the only mesh gate there. We have no independent metric
  ground truth for large outdoor scenes — open question whether Google 3D Tiles building mesh
  could serve as a coarse chamfer reference.
- **Atomic-grad tolerance is empirical.** The 0.1% / `1e-2` budget is a starting estimate;
  the self-parity run must confirm the CUDA build clears it against itself with margin. If
  same-hardware run-to-run noise already eats the budget, densification order needs pinning
  before the oracle is trustworthy.
- **Golden artifacts are large and hardware-stamped.** `.npz` dumps at real resolutions are
  not tiny; storing them in-repo under `tests/cuda_fixtures/golden/` may need Git-LFS or an
  out-of-tree cache. And every driver/CUDA bump reopens the "is this still the oracle?"
  question — the manifest records the stamp but does not decide the policy.
- **Front-end variant coverage.** The gates are engine-agnostic by contract, but a fixture
  oracle pinned to `mrnf` does not prove `mcmc`/`igs+` parity; the golden set may need one
  fixture family per strategy, tripling artifact volume.
- **`splat_all_v2.sh` does not exist yet** — it is the target of the pipeline docs; this doc
  specifies the gates it must enforce, not its implementation.

## Citations

- `CONTRACT.md` — output contract, glossary (Trainer/Viewer/L4), Viewer fence, stage targets,
  reference summaries (this repo).
- `docs/00-overview/pipeline-and-gates.md` — canonical gate targets (this repo).
- `docs/00-overview/FUTURE-metal-port.md` — parity comparator scope (this repo).
- `docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md` — trainer build/run + golden-run production (this repo).
- `docs/30-pipeline/meshing-pipeline.md` — mesh v1→v2 the mesh gates score (this repo).
- `orin-drone/flight-ui-static/static/scan-viewer.js` — Viewer + THERMAL toggle source
  (cite only; do not graft the flight site).
- Fork `~/dev/arachnid-lichtfeld` (branch `metal-port`):
  - `src/core/include/core/parameters.hpp:137` — `float lambda_dssim = 0.2f` (SSIM tier).
  - `src/training/trainer.cpp` — 8493-line trainer (dump-mode host).
  - `src/training/strategies/strategy_factory.cpp:31` — `register_builtins()`, strategy pin.
  - `tests/data/param_json_golden/{mrnf,mcmc,igs_plus}.json` — golden param snapshots.
  - `tests/cuda_fixtures/device_fault_negative_result.cu` (+ `..._error_hpp.cu`) — existing not-in-SOURCES fixtures.
  - `tests/CMakeLists.txt:1070`–`1075` — cuda_fixtures excluded from target SOURCES; host gtest asserts presence.
- ARACHNID reuse (all verified present) under
  `/Users/ben/Library/Mobile Documents/com~apple~CloudDocs/ARACHNID/arachnid-ops/apps/engine/scripts/segment-align/`:
  `wall_metric.py`, `wall_nframes.py`, `colmap_geo_report.py`, `tsdf_fuse.py`.
  `make_splat_sample.py` as prior-art fixture glue only. New: `mesh_chamfer.py` (to be added
  same dir).
- `~/.claude/plans/we-are-having-so-snoopy-alpaca.md` — program plan / prior art.
