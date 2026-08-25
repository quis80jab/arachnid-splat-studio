# Shared contract, glossary & verified reference summaries

All 22 design docs align to this file. Use these terms and field names **verbatim**; do not
redefine them in individual docs.

## The problem this whole project solves

Splats from ARACHNID drone/handheld **video** keep failing. Measured root causes in the
current pipeline (`splat_all_xt2.sh` → COLMAP 4.1.1 CPU → Brush 0.3):
- **Poses**: COLMAP on orbit/aerial video hits the low-parallax trap (~4° real vs 16°
  default `init_min_tri_angle`), fragments into multiple models, drops frames. GPS/ENU
  alignment works only to 2.4–4.3 m median.
- **Depth**: VGGT-1B feed-forward depth has ~1%-of-range intra-frame error (46 cm wall RMS,
  bowed surfaces) that more frames cannot fix.
- **Trainer**: Brush 0.3 is a year-old black-box prebuilt binary — no logs, dangerous
  COLMAP-model autodiscovery, no depth supervision, no pose refinement.

## Near-term decision (2026-08-24)

Adopt **LichtFeld-Studio as-is (CUDA, on the L4 GPU VM) as the trainer, replacing Brush.**
Build a new **video→pose front-end**, **depth-supervision bridge**, and **meshing** around
it, folding in five research references. **The complete Metal port is DROPPED for now** and
captured only in `docs/00-overview/FUTURE-metal-port.md` (the CUDA-on-L4 trainer we ship now
becomes that future port's parity oracle).

## The `poses/` output contract (single source of truth downstream)

Every pose front-end (colmap-tuned | gsfm | depthfirst) emits this identical layout so the
trainer/mesher never care which engine produced it:

```
<site>/
  images/
  sparse/0/{cameras,images,points3D}.bin   # COLMAP binary — LichtFeld loader ingests directly
  depth/%04d.png     # 16-bit mm, 0=invalid, metric after per-frame affine
  conf/%04d.png      # 8-bit confidence
  meta/geo.json      # enu_origin_llh, T_enu_from_model, scale_source: gps|arkit|d455|none, gps_sigma_m
  meta/frames.json   # per-frame: timestamp, srt gps/baro, depth affine (a,b), pose_source
```

## Glossary

- **Trainer** = LichtFeld-Studio, CUDA build, run on the L4 (`atl4s-l4-vm-1`, 34.47.6.187 — reserved static, usually cost-stopped/powered off; the old 35.203.115.55 is dead). NOT Brush.
- **Front-end** = the pose/depth producer(s) under `arachnid-ops/apps/engine/scripts/poses/`.
- **Contract** = the `poses/` layout above.
- **Viewer** = a **stripped point-cloud / splat view plus a THERMAL toggle** that recolors the same RGB geometry from boresight-warped thermal appearance. Source (cite, do not graft the site): `orin-drone/flight-ui-static/static/scan-viewer.js` and the THERMAL control (`__arachnidSetThermal` / scan-inspect thermal-on-geometry); engine counterpart `pc-renderer.js`. Host locally on `:8797` only as a file server for that viewer + pipeline artifacts.
- **Console** (legacy word in older drafts) = the Viewer. It is **not** `https://arachnid-flight.vercel.app`, not the engine FLOW rail, not maps/OSM, telemetry, INSPECT PiP, iPad/Orin live thermal, or Ops v2. Splat Studio may browse and cache capture source files (MCAP, video, and SRT metadata) from local storage, synced Drive, GCS, or S3 through the existing presign broker; this is input selection, not flight-console functionality.
- **Fork** = the LichtFeld clone at `~/dev/arachnid-lichtfeld` (branch `metal-port`) — cite `file:line` against THIS.
- **Gates** = pass/fail thresholds per stage (see `docs/00-overview/pipeline-and-gates.md`).
- **L4** = the CUDA GPU VM; the trainer and any CUDA meshing run here now.

## Viewer fence — do not drag in arachnid-flight

`https://arachnid-flight.vercel.app` (`orin-drone/flight-ui-static/`) is a full operator console. **This corpus is not that product.**

**Allow (cite as source):**
- 3D point-cloud / splat viewing
- The THERMAL toggle that recolors the cloud (RGB geometry stays; thermal is appearance)
- Source-only capture browsing, indexed MCAP preview, synchronized video/SRT preview, and import through credential-free provider adapters

**Deny (do not specify wiring, grafting, or depending on):**
- Map/OSM, fleet/mission UI, telemetry chrome, flight-site upload/admin UI, embedded cloud credentials, mesh-worker HTTP, iPad/Orin live thermal feed, INSPECT PiP, Pipeline Studio FLOW rail, `local-server.mjs` `/api/studio/*` job APIs, Ops v2 grafting
- `make_splat_sample.py` fake-orbit / CDR-mcap **as the long-term viewer contract** — the viewer loads real `poses/` + trained splat/mesh (PLY/SOG/SPZ) and optional thermal appearance. Mention `make_splat_sample.py` only as prior-art fixture glue, not as the product UI.

If a sentence would only make sense on the flight site, delete it.

## Existing ARACHNID assets to reuse (cite these; do not reinvent)

- `arachnid-ops/apps/engine/scripts/segment-align/` — `splat_all_xt2.sh` scaffold (.done flags/gates),
  `vggt_run.py` (VGGT-1B on MPS + cams JSON), `colmap_pairs_geo.sh` (GPS/ENU georef),
  `xt2_dual_recon.py`/boresight chain, `fuse_thermal_rgb_cams.py`, `tsdf_fuse.py`,
  verification `wall_metric.py`/`wall_nframes.py`/`colmap_geo_report.py`, `make_splat_sample.py`.
- `/Users/ben/Downloads/arachnid-thermal/scripts/slam_aerial.sh` — proven low-parallax COLMAP params.
- Program plan (prior art, cite don't re-derive): `~/.claude/plans/we-are-having-so-snoopy-alpaca.md`.

## Verified reference summaries (fetched 2026-08-24)

1. **Glob3r** — https://junyuandeng.github.io/Glob3r/ (repo github.com/aigc3d/Glob3R).
   Global SfM: 3D-foundation-model priors (Pi3X mentioned) generate local geometry + dense
   correspondences in overlapping windows → reliable tracks → global association graph →
   rotation+translation averaging → BA → dense reconstruction. Input: ordered image seqs or
   retrieval pseudo-seqs. Output: refined poses + dense geometry. **Code release unconfirmed
   / placeholder** — reproduce from released parts (VGGT/Pi3 + RoMa v2 + GLOMAP/Instant-SfM).

2. **NSL-SLAM** — arXiv 2607.24495, "High-Fidelity Neural Structured-Light Depth for
   Practical SLAM and Reconstruction." Folds monocular depth priors into structured-light
   stereo decoding (**35% depth-RMSE cut on Replica-SL vs NSL**); depth-centric SLAM uses
   dense metric geometry as the **primary tracking signal**, sparse visual correspondences
   for degenerate cases; lightweight BA for drift. Results: best tracking on Replica-SL,
   +1.6 F-score; 43.3% lower trajectory deviation real-world; **20.9 FPS online**. Code
   release not indicated.

3. **PRISM-VO** — https://prism-vo.github.io. Photometric **plenoptic** bundle adjustment
   jointly optimizing poses + inverse depth in a **sliding window**; geometric depth from
   single plenoptic images + temporal multi-view constraints → drift-resilient, **metric
   scale** (solves monocular scale ambiguity) with no complex init. Input: focused-plenoptic
   sequences. **We have no plenoptic camera** → take the photometric-BA + metric-anchoring
   idea, substitute GPS/ARKit/D455 as the scale anchor. Code release not mentioned.

4. **GaussianWrapping** — github.com/diego1401/GaussianWrapping. Interprets 3D Gaussians as
   **stochastic oriented surface elements**; extracts watertight textured mesh via
   **occupancy isosurface** (transmittance threshold τ=0.5, `--isosurface_value`) and/or
   **Primal Adaptive Meshing (PAM)** (sample candidates from a mesh → gradient-descend onto
   the isosurface → Delaunay). Two rasterizers: "ours" median-depth (faster/better metrics)
   vs RaDeGS (smoother). Input: COLMAP datasets. Output: watertight `.ply`. **PyTorch +
   custom CUDA kernels** (from GGGS/SOF). Entry points: `train_and_extract_gw_ours.py`,
   `train_and_extract_gw_radegs.py`, `primal_adaptive_meshing_extraction.py`.

5. **CoMe** — github.com/r4dl/CoMe (ECCV 2026). **Confidence-based** mesh extraction from
   3DGS: confidence (from rendering quality) dynamically balances photometric vs geometric
   losses — high-confidence regions emphasize geometry, low rely on photometric. Auxiliary
   **color-variance** (`lambda_variance`) and **normal-variance** (`lambda_normal_variance`)
   losses, activated ~iter 15k. **Fast Marching Tetrahedra (FMT)** for unbounded scenes;
   TSDF for synthetic. **PyTorch + CUDA 12.1**, decoupled-fused-ssim, tetra-triangulation.
   Entry: `train.py`, `extract_mesh_tsdf.py`, `extract_mesh_tets.py`, `arguments/__init__.py`.

## LichtFeld architecture — the facts docs will cite (from memory `lichtfeld-studio-design.md`)

~630k lines, C++23/CUDA-12.8, GPLv3, SDL3 + Vulkan 1.3 + RmlUi (**ImGui fully removed, PR #1395**).
Modules: `core` (in-house tensor lib, NO libtorch; SplatData; params; `.resume`; LOD),
`training` (trainer.cpp = 8493-line god object; FastGS + gsplat + edge backends; strategies
mrnf[default]/mcmc/igs+; losses), `rendering` (Vulkan splat rasterizer + cuda_vulkan_interop),
`visualizer` (GUI, viewport renderer 9219 lines), `io` (loaders/exporters, `.licht` project),
`python` (nanobind `lichtfeld`, plugins via uv), `mcp` (native C++ MCP, HTTP :45677),
sequencer, tcp(ZMQ), preprocessing(ONNX depth priors), diagnostics.
Load-bearing anchors: outer train loop `src/training/trainer.cpp:7540`; step `:5456`;
rasterizer dispatch `if(params_.optimization.gut)` `trainer.cpp:5911`; strategy registry
`src/training/strategies/strategy_factory.cpp:31`; default mrnf `src/core/include/core/parameters.hpp:159`;
tensor Device enum `src/core/include/core/tensor_fwd.hpp:18`; loader reg `src/io/loader_service.cpp:32`;
export API `src/io/include/io/exporter.hpp:59`; Python module `src/python/lfs/module.cpp:686`;
CLI flags `src/core/argument_parser.cpp`. **Always re-verify against the fork before citing.**
