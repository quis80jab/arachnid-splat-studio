# Vision & architecture

The top-level orientation for the ARACHNID Splat Studio: a new video→pose→depth→train→mesh
pipeline that fixes "splats from video keep failing," built by adopting LichtFeld-Studio
(CUDA, on the L4) as the Trainer in place of Brush. Delivery surface is a stripped
point-cloud / splat Viewer with a THERMAL appearance toggle — not arachnid-flight or the
engine FLOW console (`CONTRACT.md` Viewer fence).

## Purpose

Splats reconstructed from ARACHNID drone and handheld **video** fail too often to trust as a
deliverable. The failures are not bad luck — they trace to three measured, structural defects
in the current pipeline (`splat_all_xt2.sh` → COLMAP 4.1.1 CPU → Brush 0.3): bad **poses**,
bad **depth**, and an opaque **Trainer**. This doc states the new-version vision, draws the
full end-to-end block diagram (ending at the stripped Viewer), explains why each root cause
happens, and shows how every other doc in this corpus hangs off the same skeleton. It is
deliberately broad-strokes: it names the pieces and how they fit, and defers each subsystem's
internals to its own doc.

## Current state

### Why the current pipeline fails (the three root causes)

The current pipeline is `splat_all_xt2.sh`
(`arachnid-ops/apps/engine/scripts/segment-align/splat_all_xt2.sh`) driving COLMAP 4.1.1 on
CPU for structure-from-motion, then handing the sparse model to the Brush 0.3 prebuilt binary
for Gaussian-splat training. All three stages have a distinct, measured failure mode
(numbers from `CONTRACT.md`, which is authoritative):

1. **Poses.** COLMAP on orbit and aerial video hits the low-parallax trap: real triangulation
   angles on an orbit are ~4°, but COLMAP's default `init_min_tri_angle` is 16°. The mapper
   cannot find a good initial pair, **fragments into multiple sub-models**, and drops frames.
   Even when a model registers, GPS/ENU alignment only lands to **2.4–4.3 m median** — far too
   loose for metric geometry. (The proven low-parallax parameter set already exists in
   `/Users/ben/Downloads/arachnid-thermal/scripts/slam_aerial.sh` but has never been wired
   into a robust, contract-emitting front-end.)

2. **Depth.** VGGT-1B feed-forward depth (run today via `vggt_run.py`) carries **~1%-of-range
   intra-frame error** — measured as **46 cm RMS on a flat wall**, with characteristic bowed
   surfaces. This is a systematic per-frame geometry error; adding more frames does not average
   it out, so the fused splat inherits the bow.

3. **Trainer.** Brush 0.3 is a year-old **black-box prebuilt binary**: no training logs,
   **dangerous COLMAP-model autodiscovery** (it silently picks the wrong sub-model when SfM
   fragments — compounding root cause #1), **no depth supervision** (so it cannot use depth to
   fight the bow), and **no pose refinement** (so it cannot fix root cause #1 either). It is a
   dead end for a pipeline that needs to inject geometry priors.

The three faults **compound**: fragmented poses feed a black-box trainer that then
auto-selects the wrong fragment, and bowed depth has no channel through which to correct the
result. Fixing one in isolation does not move the deliverable.

### What LichtFeld-Studio is (the trainer we adopt)

LichtFeld-Studio is a ~630k-line **C++23 / CUDA-12.8** Gaussian-splat workstation (GPLv3). It
is not a black box: it exposes a real training loop, multiple densification strategies, a
depth/mask/normal loss suite, a native loader/exporter service, a Python (nanobind) control
module, and a native MCP server. The load-bearing facts this corpus cites (all re-verified
against the Fork at `~/dev/arachnid-lichtfeld`, branch `metal-port`):

- The trainer is one large translation unit — `src/training/trainer.cpp` is **8493 lines**
  (verified). The outer training loop is `Trainer::train(std::stop_token)` at
  `src/training/trainer.cpp:7540`; the per-iteration step is `Trainer::train_step(...)` at
  `src/training/trainer.cpp:5456`; the rasterizer-backend branch on
  `if (params_.optimization.gut)` is at `src/training/trainer.cpp:5915` (gut = world-space
  gsplat path; `!gut` selects the FastGS path, `src/training/trainer.cpp:5596`).
- Densification strategies are pluggable: `StrategyFactory::register_builtins()` at
  `src/training/strategies/strategy_factory.cpp:31` registers `mcmc`, `mrnf`, `igs+`
  (constants `kStrategyMCMC` / `kStrategyMRNF` / `kStrategyIGSPlus` at
  `src/core/include/core/parameters.hpp:77`, `:78`, `:81`). The default strategy is **mrnf**,
  set at `src/core/include/core/parameters.hpp:159`.
- The IO service registers loaders (PLY / SOG / SPZ …) at `src/io/loader_service.cpp:32`;
  `ColmapLoader` at `:38`. The exporter's `save_ply(...)` API is at
  `src/io/include/io/exporter.hpp:59`.
- The tensor library is **in-house** (no libtorch); its `Device` enum at
  `src/core/include/core/tensor_fwd.hpp:17` has **only `CPU = 0` and `CUDA = 1`** — a concrete
  reason the Metal port is a real backend project and is deferred (see doc #5).
- The Python module `NB_MODULE(lichtfeld, ...)` is defined at `src/python/lfs/module.cpp:686`;
  CLI flags live in `src/core/argument_parser.cpp` (verified to exist); the native MCP server
  listens on HTTP port **45677** (`src/core/user_paths.cpp:282`). The GUI is SDL3 + Vulkan +
  RmlUi (ImGui removed).

Full module-by-module detail is doc #2 (`lichtfeld-subcomponent-inventory.md`); this doc only
establishes that the Trainer is inspectable and hookable where Brush was not.

### The five references (status)

Verified summaries live in `CONTRACT.md §"Verified reference summaries"`. In one line each:
**Glob3r** (global SfM with 3D-foundation priors; code unconfirmed — reproduce from released
parts), **NSL-SLAM** (depth-centric SLAM, mono-prior fusion, 35% depth-RMSE cut), **PRISM-VO**
(photometric sliding-window BA, metric scale — we substitute GPS/ARKit/D455 for its plenoptic
camera), **GaussianWrapping** (occupancy-isosurface + PAM watertight meshing), **CoMe**
(confidence-weighted mesh extraction, FMT for unbounded scenes). How they compose is doc #3.

## What we take / change

The near-term decision (2026-08-24, per `CONTRACT.md`; this corpus **supersedes** the earlier
Metal-first / Brush-adjacent framing in
`~/.claude/plans/we-are-having-so-snoopy-alpaca.md`):

- **Retire Brush.** Brush 0.3 is removed from the pipeline entirely. It is the single largest
  source of un-debuggable failure and blocks every geometry-prior we need to add.
- **Adopt LichtFeld-Studio as-is as the Trainer** — the **CUDA build, run on the L4 GPU VM**
  (`atl4s-l4-vm-1`, 34.47.6.187). We do not modify LichtFeld's core; we drive it through its
  existing CLI, loaders, loss params, Python hooks, and MCP. Deploy is doc #9.
- **Build a new video→pose Front-end** that emits the `poses/` output Contract (below), so the
  Trainer and Mesher never care which pose engine produced a scan. Three interchangeable
  engines: `colmap-tuned` (the low-parallax-fixed COLMAP), `gsfm` (Glob3r-style, docs #10–11),
  `depthfirst` (NSL-SLAM-style, docs #12–13).
- **Build a depth-supervision bridge** so metric depth + confidence reach LichtFeld's depth
  loss, de-bowing the VGGT surfaces (docs #6, #13). PRISM-VO's photometric BA supplies
  training-time pose polish anchored to real metric scale (docs #14–15).
- **Build meshing around the Trainer** — GaussianWrapping occupancy/PAM (docs #16–17) unified
  with CoMe confidence + FMT (docs #18–19) into one Mesher (doc #20), CUDA on the L4.
- **Ship a stripped Viewer** — point-cloud / splat view plus a THERMAL toggle that recolors
  the same RGB geometry from boresight-warped thermal appearance. Cite as source (do not graft
  the flight product): `orin-drone/flight-ui-static/static/scan-viewer.js`,
  `__arachnidSetThermal`, and the engine counterpart `pc-renderer.js`. Host locally on `:8797`
  **only as a file server** for that Viewer + pipeline artifacts. Not
  `https://arachnid-flight.vercel.app`, not FLOW / maps / telemetry / bags / studio job APIs
  (`CONTRACT.md` Viewer fence).
- **Defer the complete Metal port.** It is dropped for now and captured only in
  `docs/00-overview/FUTURE-metal-port.md` (doc #5). The CUDA-on-L4 Trainer we ship becomes
  that future port's **parity oracle** (golden runs it must reproduce bit-for-bit).

What we deliberately do **not** do now: no Metal/MoltenVK backend, no rewrite of LichtFeld
internals, no plenoptic capture, and **no** grafting of arachnid-flight / Ops v2 / FLOW /
INSPECT PiP / `/api/studio` / `studioRun` as the product surface. We reuse existing ARACHNID
scripts wherever they already work (VGGT depth, GPS/ENU georef, thermal boresight,
verification) rather than reinventing them. `make_splat_sample.py` stays prior-art fixture
glue only — not the long-term Viewer contract.

## Design

### The `poses/` output contract (single source of truth)

Every Front-end engine — `colmap-tuned`, `gsfm`, `depthfirst` — emits the **identical** layout
below (defined verbatim in `CONTRACT.md`; reproduced here for orientation only). This is the
seam that lets us swap pose engines without touching the Trainer or Mesher:

```
<site>/
  images/
  sparse/0/{cameras,images,points3D}.bin   # COLMAP binary — LichtFeld loader ingests directly
  depth/%04d.png     # 16-bit mm, 0=invalid, metric after per-frame affine
  conf/%04d.png      # 8-bit confidence
  meta/geo.json      # enu_origin_llh, T_enu_from_model, scale_source: gps|arkit|d455|none, gps_sigma_m
  meta/frames.json   # per-frame: timestamp, srt gps/baro, depth affine (a,b), pose_source
```

Because `sparse/0/*.bin` is plain COLMAP binary, LichtFeld's `ColmapLoader` ingests it
directly (`src/io/loader_service.cpp:38`) — no new importer needed. The `depth/` + `conf/`
sidecars are what the depth-supervision bridge feeds into the depth loss. `meta/geo.json` and
`meta/frames.json` carry the metric-scale anchor and per-frame provenance the Mesher and
verification need.

### End-to-end block diagram

Pipeline ends at the stripped Viewer (point-cloud / splat + THERMAL toggle). It does **not**
end at an engine console, FLOW rail, arachnid-flight, or `make_splat_sample` CDR bridge as
product UI.

```mermaid
flowchart TD
    subgraph CAP["Capture (existing ARACHNID rigs)"]
        VID["Drone / handheld VIDEO<br/>+ .srt GPS/baro, ARKit, D455 depth"]
    end

    subgraph FE["Front-end  (poses/ producers — one of three)"]
        direction TB
        FE1["colmap-tuned<br/>low-parallax COLMAP<br/>(slam_aerial.sh params) · docs 04"]
        FE2["gsfm<br/>Glob3r-style global SfM<br/>(VGGT/Pi3 + RoMa + GLOMAP) · docs 10-11"]
        FE3["depthfirst<br/>NSL-SLAM depth-centric<br/>(D455 / iPad) · docs 12-13"]
    end

    subgraph BR["Depth + scale bridge"]
        DB["VGGT depth de-bow + conf<br/>PRISM-VO photometric BA<br/>metric anchor: GPS/ARKit/D455 · docs 06,13-15"]
    end

    POSES["poses/ CONTRACT<br/>sparse/0/*.bin · depth/ · conf/ · meta/*.json<br/>(single source of truth)"]

    subgraph TR["Trainer = LichtFeld-Studio (CUDA, on L4)"]
        LF["train loop trainer.cpp:7540<br/>strategy mrnf/mcmc/igs+<br/>depth/mask/normal losses · docs 06-09"]
    end

    subgraph ME["Mesher (CUDA, on L4)"]
        MSH["v1 TSDF → v2 occupancy isosurface<br/>+ PAM (GaussianWrapping) + FMT/conf (CoMe)<br/>watertight .ply · docs 16-20"]
    end

    subgraph TH["Thermal ride-along"]
        THX["LWIR as appearance on RGB geometry · doc 21"]
    end

    subgraph VW["Viewer (stripped) + verification"]
        VIEW["point-cloud / splat + THERMAL toggle<br/>source: scan-viewer.js / __arachnidSetThermal / pc-renderer.js<br/>:8797 file-serves viewer + artifacts only<br/>gates · wall_metric · mesh_chamfer · parity · docs 04,22"]
    end

    VID --> FE1 & FE2 & FE3
    FE1 & FE2 & FE3 --> DB
    DB --> POSES
    POSES --> LF
    LF --> MSH
    LF --> THX
    MSH --> THX
    MSH --> VIEW
    LF --> VIEW
    THX --> VIEW
    POSES -. gates .-> VIEW
```

ASCII fallback (same flow, left→right):

```
VIDEO (+srt GPS/baro, ARKit, D455)
   │
   ├─▶ Front-end  {colmap-tuned | gsfm | depthfirst}     [docs 04,10-13]
   │        │
   │        ▼
   │   depth de-bow + conf + PRISM-VO photometric BA      [docs 06,13-15]
   │   + metric anchor (GPS/ARKit/D455)
   │        │
   │        ▼
   └──▶ poses/ CONTRACT  ──▶  LichtFeld TRAINER (CUDA/L4) ──▶ MESHER (CUDA/L4) ──▶ .ply
        sparse/0/*.bin          train loop trainer.cpp:7540    v1 TSDF → v2 occ.    │
        depth/ conf/            strategy mrnf, depth loss      +PAM +FMT/conf       │
        meta/geo,frames.json    [docs 06-09]                   [docs 16-20]         │
                                     │                              │               ▼
                                     └──────────────┬──────────────┘        thermal ride-along
                                                    ▼                            [doc 21]
                              Viewer: point-cloud / splat + THERMAL toggle
                              (scan-viewer.js / __arachnidSetThermal / pc-renderer.js)
                              :8797 = file server for viewer + artifacts only
                              + gates / verification / parity oracle   [docs 04,22]
```

### How the pieces fit (walkthrough)

1. **Capture → Front-end.** Video plus its `.srt` GPS/baro (and ARKit or D455 depth when
   present) enters one of three Front-end engines. `colmap-tuned` fixes root cause #1 by
   adopting the proven low-parallax params (`init_min_tri_angle` ≈ 3–4° from `slam_aerial.sh`)
   so the mapper stops fragmenting. `gsfm` and `depthfirst` are the deeper fixes for orbit/
   aerial and depth-rich captures respectively. All three converge on one output.

2. **Depth + scale bridge.** VGGT depth is de-bowed and given confidence (attacking root
   cause #2); PRISM-VO-style photometric BA polishes pose while GPS/ARKit/D455 hold the gauge
   at true metric scale. The bridge writes `depth/`, `conf/`, and the affine `(a,b)` + scale
   source into the Contract.

3. **Contract → Trainer.** The `poses/` layout is the single hand-off. LichtFeld ingests
   `sparse/0/*.bin` directly and trains with the **mrnf** strategy by default, now **with**
   depth/normal supervision from the sidecars — the channel Brush never had (attacking root
   cause #3). Runs on the L4 CUDA build.

4. **Trainer → Mesher.** The trained splat feeds a unified Mesher: v1 TSDF for a fast honest
   baseline, v2 occupancy-isosurface + PAM (GaussianWrapping) with CoMe confidence weighting
   and FMT for unbounded scenes. CUDA on the L4.

5. **Thermal ride-along.** LWIR is carried as appearance on the RGB geometry (v0 offline
   projection, v1 gaussian channel) — geometry is never driven by thermal.

6. **Viewer + verification.** The pipeline delivers into a **stripped point-cloud / splat
   Viewer** with a THERMAL toggle that recolors the same RGB geometry (source:
   `orin-drone/flight-ui-static/static/scan-viewer.js`, `__arachnidSetThermal`, engine
   `pc-renderer.js`). The Viewer loads real `poses/` + trained splat/mesh (PLY/SOG/SPZ) and
   optional thermal appearance. `:8797` may **file-serve** that Viewer plus artifacts — it is
   not an engine console, FLOW rail, or studio job API. Gates and the verification suite
   (`wall_metric.py`, mesh chamfer, geo report) decide pass/fail and produce the e2e proof;
   the same golden runs are the future Metal port's parity oracle.
   `make_splat_sample.py` is prior-art fixture glue only (fake-orbit / CDR-mcap samples), not
   the product UI.

### Where each doc lives on this skeleton

| Region | Docs |
|---|---|
| Overview / orientation | #1 this doc · #2 `lichtfeld-subcomponent-inventory.md` · #3 `how-the-five-references-fit.md` · #4 `pipeline-and-gates.md` · #5 `FUTURE-metal-port.md` |
| LichtFeld as Trainer | #6 `training-losses-hookpoints.md` · #7 `io-and-dataset-contract.md` · #8 `automation-console-integration.md` · #9 `deploy-lichtfeld-cuda-l4.md` |
| Front-end (poses/depth) | #10 `glob3r-approach.md` · #11 `glob3r-integration.md` · #12 `nsl-slam-approach.md` · #13 `nsl-slam-integration.md` · #14 `prism-vo-approach.md` · #15 `prism-vo-integration.md` |
| Meshing | #16 `gaussianwrapping-approach.md` · #17 `gaussianwrapping-integration.md` · #18 `come-approach.md` · #19 `come-integration.md` · #20 `meshing-pipeline.md` |
| Cross-cutting | #21 `thermal-ride-along.md` · #22 `parity-and-e2e-verification.md` |

## Interfaces & contract touchpoints

- **Contract (`poses/`):** this doc defines no fields; it establishes the Contract as the one
  seam between Front-end, Trainer, and Mesher. Field-level detail is docs #4 and #7.
- **LichtFeld anchors referenced (verified against the Fork):** train loop
  `src/training/trainer.cpp:7540`; step `:5456`; rasterizer branch `:5915`; strategy registry
  `src/training/strategies/strategy_factory.cpp:31`; default mrnf
  `src/core/include/core/parameters.hpp:159`; loader service `src/io/loader_service.cpp:32`
  (`ColmapLoader` `:38`); exporter `src/io/include/io/exporter.hpp:59`; Device enum
  `src/core/include/core/tensor_fwd.hpp:17`; Python module `src/python/lfs/module.cpp:686`;
  MCP port 45677 `src/core/user_paths.cpp:282`; CLI `src/core/argument_parser.cpp`.
- **Existing ARACHNID scripts reused (cited, not reinvented):**
  `arachnid-ops/apps/engine/scripts/segment-align/splat_all_xt2.sh` (scaffold to evolve into
  `splat_all_v2`), `.../vggt_run.py` (VGGT depth — actual path
  `orin-drone/recon/vggt_run.py`), `.../colmap_pairs_geo.sh` (GPS/ENU georef),
  `.../fuse_thermal_rgb_cams.py`, `.../tsdf_fuse.py`, `.../wall_metric.py`,
  and `/Users/ben/Downloads/arachnid-thermal/scripts/slam_aerial.sh` (low-parallax params).
  `make_splat_sample.py` — prior-art fixture glue only, not Viewer UI.
- **Viewer:** stripped point-cloud / splat + THERMAL toggle. Source (cite, do not graft):
  `orin-drone/flight-ui-static/static/scan-viewer.js`, `__arachnidSetThermal`,
  `arachnid-ops/apps/engine/static/pc-renderer.js`. `:8797` file-serves Viewer + artifacts
  only. Denied as product surface: arachnid-flight, FLOW, maps/OSM, telemetry, bags/S3,
  INSPECT PiP, `/api/studio/*`, `studioRun`, Ops v2 (`CONTRACT.md` Viewer fence).

## Risks & open questions

- **Front-end selection.** Which engine (`colmap-tuned` / `gsfm` / `depthfirst`) wins for
  orbit/aerial vs handheld/indoor is unresolved; the Contract lets all three ship and be
  gated head-to-head (doc #4). Glob3r's code release is unconfirmed, so `gsfm` must be built
  from released parts (doc #11).
- **Depth de-bow target.** The 46 cm wall RMS must fall to ≤15 cm (doc #13); whether de-bow +
  depth supervision alone reaches that, or needs `depthfirst`/D455, is open.
- **GPLv3.** LichtFeld is GPLv3 — fine as an internal L4 tool; any redistributed derivative
  inherits the license. Flagged, not a blocker for the CUDA-on-L4 near-term.
- **Metal parity later.** The deferred port depends on the CUDA runs being reproducible enough
  to serve as a parity oracle (doc #5, #22); if golden runs drift, the oracle weakens.
- **L4 as a single point.** Trainer and Mesher both run on one VM; capacity/availability of
  `atl4s-l4-vm-1` bounds throughput (doc #9).
- **Viewer scope creep.** Temptation to pull flight-console chrome (maps, FLOW, bags, live
  Orin thermal) back into the delivery surface — blocked by the Viewer fence; keep the
  surface to cloud/splat + THERMAL appearance only.

## Citations

- `CONTRACT.md` — problem statement, three root causes, near-term decision, `poses/` contract,
  glossary (**Viewer** / Viewer fence), verified reference summaries, LichtFeld anchor list.
- `MANIFEST.md`, `TEMPLATE.md`, `README.md` — corpus structure and cross-references.
- Fork `~/dev/arachnid-lichtfeld` (branch `metal-port`), verified 2026-08-24:
  - `src/training/trainer.cpp` — 8493 lines; `Trainer::train` @ `:7540`; `train_step` @ `:5456`;
    `if (params_.optimization.gut)` @ `:5915`; FastGS path `!gut` @ `:5596`.
  - `src/training/strategies/strategy_factory.cpp:31` — `register_builtins()` (mcmc/mrnf/igs+).
  - `src/core/include/core/parameters.hpp:77,78,81` — strategy name constants; `:159` — default mrnf.
  - `src/io/loader_service.cpp:32` — loader registration (PLY/SOG/SPZ); `:38` — `ColmapLoader`.
  - `src/io/include/io/exporter.hpp:59` — `save_ply(...)`.
  - `src/core/include/core/tensor_fwd.hpp:17` — `Device { CPU=0, CUDA=1 }`.
  - `src/python/lfs/module.cpp:686` — `NB_MODULE(lichtfeld, ...)`.
  - `src/core/user_paths.cpp:282` — MCP HTTP port 45677.
  - `src/core/argument_parser.cpp` — CLI flags (file exists).
- ARACHNID reuse (verified paths):
  - `/Users/ben/Library/Mobile Documents/com~apple~CloudDocs/ARACHNID/arachnid-ops/apps/engine/scripts/segment-align/`
    — `splat_all_xt2.sh`, `colmap_pairs_geo.sh`, `fuse_thermal_rgb_cams.py`, `tsdf_fuse.py`,
    `wall_metric.py`; `make_splat_sample.py` as prior-art fixture glue only.
  - `/Users/ben/Library/Mobile Documents/com~apple~CloudDocs/ARACHNID/orin-drone/recon/vggt_run.py`.
  - `/Users/ben/Downloads/arachnid-thermal/scripts/slam_aerial.sh` — low-parallax COLMAP params.
  - Viewer source (cite, do not graft): `orin-drone/flight-ui-static/static/scan-viewer.js`,
    `__arachnidSetThermal` (THERMAL control in flight-ui-static),
    `arachnid-ops/apps/engine/static/pc-renderer.js`.
- Prior art (cited, not re-derived; **corpus supersedes** its Metal-first / Brush framing):
  `~/.claude/plans/we-are-having-so-snoopy-alpaca.md`.
- Reference URLs (from `CONTRACT.md`): Glob3r https://junyuandeng.github.io/Glob3r/ ·
  NSL-SLAM arXiv 2607.24495 · PRISM-VO https://prism-vo.github.io ·
  GaussianWrapping github.com/diego1401/GaussianWrapping · CoMe github.com/r4dl/CoMe.
