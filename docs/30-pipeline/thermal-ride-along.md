# Thermal ride-along (appearance on shared RGB geometry)

Thermal (LWIR) is carried through the pipeline as **appearance painted onto RGB-derived
geometry** — never as a geometry source. This doc specifies the offline v0 path that ships
immediately (project thermal through the boresight chain onto the v1 mesh as a second texture)
and the in-studio v1 path (thermal as a second per-gaussian appearance channel supervised by a
rigidly-attached thermal camera), with a verified verdict on whether LichtFeld can host that
channel today.

## Purpose

ARACHNID scans are dual-modal: an RGB sensor and a co-mounted LWIR sensor (M256 handheld /
FLIR Tau2 on the XT2 gimbal) see the same scene. Operators need the *temperature field* draped
on the reconstructed asset — a hot bearing, a delaminating panel, water ingress — not a
separate, worse geometry. Thermal **cannot** reconstruct geometry: it is low-resolution
(256×192), low-texture, and on orbit/aerial scans it fails the same low-parallax trap RGB does
(`CONTRACT.md` "problem this whole project solves"), only harder. The project already proved
this: thermal registers to colour "well enough to paint LWIR radiance onto colour-reconstructed
geometry — so a real thermal splat is achievable even though thermal cannot reconstruct
geometry itself" (memory `thermal-rgb-band-calibration.md`).

So the invariant for the whole pipeline is: **geometry is ALWAYS RGB-only. Thermal is a colour,
attached to geometry that already exists.** This doc is where that invariant is enforced and
where the two delivery tiers are specified.

## Current state

### The thermal↔RGB relation is solved and measured

Two co-mounted cameras centimetres apart with the subject metres away are related by a fixed
**infinite homography** `H = K_rgb · R · K_th⁻¹` — 6 unknowns (R plus thermal focal + principal
point) — fit jointly across many timestamp-synced pairs by maximising normalised
cross-correlation of Sobel edge maps (memory `thermal-rgb-band-calibration.md`). Measured on the
Abrams scan: rotation (thermal→colour) `[2.15, −2.39, 0.59]°`, thermal focal 249.9 px at 256×192
→ HFOV 54.2° (matches M256 spec independently), NCC fit 0.234 / holdout 0.219 /
**mismatched-pair control −0.021**. On the XT2 (boresighted gimbal) the same H is derived from
VGGT's own predicted intrinsics/extrinsics — no cross-modal image matching, which fails at night
(memory `xt2-splat-workflow.md`).

Critically, the same memory records the **limit** of the image-plane homography: the vertical
axis is unidentifiable from orbit scans and the vertical offset drifts with depth (+0.006 near →
+0.147 far over 2.1–19 m) — "parallax that an infinite homography cannot represent at close
range." The stated fix for per-point uses (i.e. painting 3D points/gaussians, not warping an
image) is **depth-aware projection**: project each 3D point into the thermal camera via the
validated mount extrinsics, not an image-plane H.

### Two reuse scripts already do the offline work

- `fuse_thermal_rgb_cams.py` (CONTRACT "assets to reuse", under
  `arachnid-ops/apps/engine/scripts/segment-align/`) — time-normalizes the thermal and RGB
  camera tracks and solves **Umeyama-with-scale** to place thermal in the raw RGB frame,
  inferno-tints thermal, concatenates; historically one crop+level via `make_splat_sample.py`
  (prior-art fixture glue only — not the Viewer product UI; memory `xt2-splat-workflow.md`:
  "solves Umeyama-with-scale → thermal in raw RGB frame … residuals 1.5–3% of track span").
  This is the non-shared-viewpoint path (iPad + drone).
- `register_thermal_rgb.py` / `calibrate_thermal.py` / `project_thermal.py` — the infinite-
  homography band calibration and per-gaussian projection with a coarse z-buffer occlusion
  reject and per-gaussian **median** over views (memory `thermal-rgb-band-calibration.md`: "99%
  coverage, median 32 views/gaussian").

> Verification note: these scripts are cited from `CONTRACT.md` and the memory files; the
> `arachnid-ops/apps/engine/scripts/segment-align/` tree was not present on this authoring
> machine (searched `~/dev` and the iCloud Development tree). Their behaviour is taken verbatim
> from the memory records above, which are ground truth for this corpus. Re-confirm the exact
> paths on the L4 / Viewer host before wiring v0.

### LichtFeld gaussian appearance — what the fork actually supports

Colour lives in `SplatData` as two SH tensors, `sh0` + `shN`, constructed together
(`splat_data.hpp:218`) and read back concatenated by `get_shs()` (`splat_data.hpp:237`). SH
**degree** is fully mutable — `increment_sh_degree()` (`splat_data.hpp:386`),
`set_active_sh_degree` / `set_max_sh_degree` (`splat_data.hpp:390-391`). So more SH *bands* are a
first-class operation.

The **colour channel count, however, is hardcoded to 3 (RGB)** everywhere colour is produced
from SH:

- The SH forward/backward kernels take `float* colors, // [..., 3]`
  (`gsplat/SphericalHarmonics.h:19`) and the CUDA kernel strides coefficients by 3:
  `v_coeffs[1 * 3 + c] = …` (`gsplat/SphericalHarmonicsCUDA.cu:94`).
- The fastgs backward arena sizes the colour-gradient helper at `n_primitives * 3`
  (`fastgs/rasterization/src/rasterization_api.cu:579`).
- There is **no** feature-channel / semantic-channel / appearance-embedding support in the tree
  (grep over `src/core` + `src/training` returns nothing).

One nuance matters for the design: the tile rasterizer's alpha-blend loop is **already
channel-parameterized** by render mode — `uint32_t channels = 3` (RGB), `= 1` (depth),
`= 4` (RGB+D) — at `gsplat/Rasterization.cpp:251` and `gsplat_rasterizer.cpp:264`. So the
compositor can carry N channels; what is fixed at 3 is the SH→colour production and the
per-gaussian colour storage.

Finally, LichtFeld **already has a per-image bilateral grid** for appearance correction:
`bilateral_grid_lr`, `bilateral_grid_X/Y/W` (`parameters.cpp:301,337`) and a checkpoint flag
`HAS_BILATERAL_GRID` (`checkpoint_format.cpp:97`). This is the exact mechanism v1 needs to
absorb thermal AGC / flat-field drift — it exists today and is reusable.

## What we take / change

- **v0 (offline, ships immediately):** reuse the existing thermal→RGB fusion and paint the v1
  mesh (see `meshing-pipeline.md`) as a **second texture**. No trainer change. This is the
  near-term deliverable and the fallback that always works.
- **v1 (in-studio):** thermal as a **second, 1-channel per-gaussian appearance channel**
  (SH degree 0–1), supervised by thermal frames treated as a rigidly-attached second camera
  (boresight `H`), gradients routed to the thermal channel only with geometry **detached**, and a
  per-frame bilateral-grid correction to absorb thermal AGC/flat-field drift.
- **We do NOT** ever let thermal touch geometry (means/scales/rotations/opacity) — no thermal
  depth loss, no thermal densification. The parallax memory (`thermal-rgb-band-calibration.md`)
  and the reconstruction-failure facts (`CONTRACT.md`) make that non-negotiable.
- **Verified deferral:** v1's extra SH channel is **not** a drop-in on the fork today. Adding a
  4th SH-evaluated appearance channel requires CUDA edits to the SH forward/backward kernels
  (hardcoded stride 3), the fastgs backward arena (sized `*3`), and `SplatData` allocation
  (sh0/shN are RGB). Because that is real trainer/kernel work, **v1 is gated behind a dedicated
  fork change and rides with the future Metal port's kernel work** (see
  `docs/00-overview/FUTURE-metal-port.md`); the CUDA-on-L4 trainer we ship now hosts only v0.
  We deliberately do NOT hack the RGB SH tensors to smuggle a thermal channel — that corrupts the
  RGB render and the export format.

## Design

### v0 — offline projection onto the v1 mesh (ships now)

```
inputs                                     outputs
------                                     -------
poses/<site>/sparse/0/ (RGB geometry) ──┐
poses/<site>/meta/frames.json (ts, pose)├─▶ fuse_thermal_rgb_cams.py ─▶ thermal cam track
thermal frames (256x192, radiometric) ──┘        (Umeyama-with-scale, RGB frame)
                                                        │
mesh v1 (.ply, from meshing-pipeline) ──────────────────┤
boresight extrinsics (R, K_th) ─────────────────────────┤
                                                        ▼
                                        depth-aware per-vertex projection
                                        (project vertex → thermal cam via mount
                                         extrinsics; coarse z-buffer occlusion
                                         reject @256x192, tol 0.25 m; MEDIAN over views)
                                                        │
                                                        ▼
                              <site>-THERMAL: mesh v1 + second appearance (LWIR)
                                        (Viewer: THERMAL toggle recolors same RGB geom)
```

Rules carried verbatim from the proven method:
- **Depth-aware projection, not an image-plane warp**, for per-vertex/per-point painting — the
  homography's vertical axis is unidentifiable and drifts with depth
  (`thermal-rgb-band-calibration.md`).
- **Occlusion reject** with a coarse per-frame z-buffer at 256×192 (`np.minimum.at`, tol
  0.25 m), then take the **median** of each vertex's samples so a few visibility errors can't
  shift the temperature.
- **Sync**: all streams share one epoch clock; only pairs within ~35 ms (≈3 cm camera motion)
  of a registered RGB frame are used.
- Ship geometry once + an n×3 uint8 (or n×1 for scalar temperature) colour array and swap the
  appearance in the Viewer, rather than a second full mesh/splat (the "viewer trick").

v0 outputs a **thermal appearance** on the shared RGB mesh/splat. The product UI is the
existing **THERMAL cloud-recolor toggle only** — cite (do not graft)
`orin-drone/flight-ui-static/static/scan-viewer.js` and `__arachnidSetThermal` / scan-inspect
thermal-on-geometry (CONTRACT.md Viewer + viewer fence). Not a live Orin thermal feed, not
INSPECT PiP, not `https://arachnid-flight.vercel.app`, and not `make_splat_sample.py` as the
long-term Viewer contract (that script remains prior-art fixture glue only; memory
`xt2-splat-workflow.md` `-DUAL`/`-THERMAL` naming is historical).

### v1 — thermal as a second per-gaussian appearance channel (in-studio, gated)

```
RGB frames ──▶ [ LichtFeld trainer: geometry + RGB SH ]  (unchanged; sh0/shN, 3ch)
                          │  means/scales/rot/opacity  (SHARED, frozen for thermal)
                          ▼
thermal frames  ──▶ [ thermal appearance head ]
  (as 2nd camera,        • per-gaussian sh0_th (+ sh1_th), 1 channel
   pose = RGB pose ∘ H)   • rendered via the SAME projected 2D gaussians
                          • loss = L1/SSIM(render_th, thermal_frame)
                          • gradients → sh_th ONLY; geometry detached (stop-grad)
                          • per-frame bilateral grid on the thermal render
                            (bilateral_grid_lr / X/Y/W) absorbs AGC + flat-field drift
                          ▼
        splat with dual appearance: RGB SH (3ch) + thermal SH (1ch)
        export → Viewer THERMAL toggle (__arachnidSetThermal) on identical geometry
```

Why this shape:
- **Second camera, not a second reconstruction.** The thermal camera pose is the RGB pose
  composed with the fixed boresight `H` (per the mount extrinsics), so every thermal frame
  supervises the *same* gaussians the RGB frames already placed. No new geometry is introduced.
- **Geometry detached.** The thermal loss must not move means/scales/rotations/opacity — only
  the thermal SH coefficients. This is the software realization of "thermal is appearance, never
  geometry." In LichtFeld terms this is a stop-grad on the shared parameters when the thermal
  loss backpropagates (the strategy dispatches which parameters receive grads; see
  `training-losses-hookpoints.md`).
- **1 channel, low degree.** Temperature/radiance is scalar and low-frequency; SH degree 0–1 is
  plenty and keeps the added storage tiny (1× the sh0 slot, optionally +3 sh1 slots per
  gaussian).
- **Bilateral grid for drift.** Uncooled LWIR sensors continuously re-normalize (AGC) and drift
  (flat-field), so the same gaussian legitimately reads different raw values frame to frame. The
  existing per-image bilateral grid (`parameters.cpp:301`) is the correct absorber — one grid
  per thermal frame corrects the low-frequency gain/offset without polluting the per-gaussian
  temperature.

**The fork gate.** As verified above, v1's SH-evaluated extra channel is not free on the current
fork: the SH kernels (`SphericalHarmonics.h:19`, `SphericalHarmonicsCUDA.cu:94`), the fastgs
backward arena (`rasterization_api.cu:579`), and `SplatData` storage (`splat_data.hpp:218`) all
assume 3 colour channels. Two implementation options, both fork changes:

1. **Separate thermal SH tensors + a 1-channel SH kernel pass** — cleanest; render thermal in its
   own pass (channels=1, which the compositor already supports via the render-mode path,
   `Rasterization.cpp:251`) using a 1-channel copy of the SH kernel. Storage: add `sh0_th`
   (+`shN_th`) tensors alongside `sh0`/`shN` in `SplatData`.
2. **Widen colour to 4 and slice** — treat channel 3 as thermal end-to-end; touches every `*3`
   stride and the RGB export slicing. More invasive, more regression surface. **Not preferred.**

We recommend option 1 and **defer both to the fork-change / Metal-port work**, keeping the
shipped CUDA-on-L4 trainer RGB-only. Until then, v0 is the product.

### Where it plugs into the pipeline

```
poses/ (RGB only) ─▶ LichtFeld trainer (RGB splat) ─▶ meshing-pipeline (mesh v1)
                                                              │
                                                              ▼
                                          v0 thermal ride-along (offline paint)
                                                              │
                                                              ▼
                     stripped Viewer: RGB geom + THERMAL recolor toggle
                     (scan-viewer.js / __arachnidSetThermal; :8797 = file host only)
   ── (later, gated) ──▶ v1 thermal appearance head inside the trainer ──────────┘
```

### Viewer surface (fence)

Per CONTRACT.md glossary **Viewer** and §"Viewer fence": the only operator UI this unit
specifies is the **stripped point-cloud / splat view** plus the **THERMAL toggle** that
recolors the same RGB geometry from boresight-warped thermal appearance.

- **Allow (cite as source, do not graft the flight site):**
  `orin-drone/flight-ui-static/static/scan-viewer.js`, THERMAL control
  `__arachnidSetThermal` / scan-inspect thermal-on-geometry, engine counterpart
  `pc-renderer.js`. Host locally on `:8797` only as a file server for that viewer + pipeline
  artifacts.
- **Deny:** `https://arachnid-flight.vercel.app` product wiring, iPad/Orin **live** thermal
  feed, INSPECT PiP, maps/OSM, telemetry, bags/S3, FLOW rail, `local-server.mjs`
  `/api/studio/*`, Ops v2, and `make_splat_sample.py` fake-orbit / CDR-mcap **as the product
  UI**.

If a sentence would only make sense on the flight site, delete it.

## Interfaces & contract touchpoints

**`poses/` contract fields read (never written by thermal):**
- `sparse/0/{cameras,images,points3D}.bin` — RGB geometry; the shared geometry thermal paints
  onto (v0 via the mesh, v1 via the shared gaussians).
- `meta/frames.json` — per-frame `timestamp` (thermal↔RGB sync within 35 ms), `pose_source`, and
  the RGB pose that the boresight `H` is composed with for the thermal camera pose.
- `meta/geo.json` — `scale_source` / `T_enu_from_model`; thermal inherits the RGB scale, it does
  not set it.

Thermal adds a **sidecar**, not a contract field: `meta/thermal.json`
(`boresight: {R, K_th, principal_point}`, `sync_ms`, per-frame AGC/flat-field notes,
`radiometric_scale`). Kept out of the core contract so trainer/mesher stay modality-agnostic.

**LichtFeld flags / hooks (v1 only):**
- Bilateral grid: `bilateral_grid_lr`, `bilateral_grid_X/Y/W` (`parameters.cpp:301,337`),
  checkpoint flag `HAS_BILATERAL_GRID` (`checkpoint_format.cpp:97`).
- SH degree control for the thermal head: `set_max_sh_degree` / `increment_sh_degree`
  (`splat_data.hpp:386,391`) — degree 0–1.
- Loss/strategy dispatch (stop-grad on shared geometry): see `training-losses-hookpoints.md`.

**Reuse (cite, do not reinvent):**
- `fuse_thermal_rgb_cams.py` — camera-track Umeyama-with-scale (v0 track alignment).
- `register_thermal_rgb.py` / `calibrate_thermal.py` / `project_thermal.py` — infinite-homography
  band calibration + depth-aware per-point projection with z-buffer + median.
- `make_splat_sample.py` — prior-art fixture glue only (`--plainply`, `--no-level`,
  `level_to_ground` crop+level); **not** the long-term Viewer contract. The Viewer loads real
  `poses/` + trained splat/mesh (PLY/SOG/SPZ) and optional thermal appearance
  (CONTRACT.md viewer fence).
- Viewer source (cite only): `orin-drone/flight-ui-static/static/scan-viewer.js`,
  `__arachnidSetThermal` / scan-inspect thermal-on-geometry, `pc-renderer.js`.
- Mesh target and exit metrics: `meshing-pipeline.md`.
- Supervision hookpoints and stop-grad mechanics: `training-losses-hookpoints.md`.

## Risks & open questions

- **Reuse paths unconfirmed on this machine.** `fuse_thermal_rgb_cams.py` and the calibration
  scripts were cited from `CONTRACT.md` + memory but the `segment-align` tree was not found
  locally. Confirm exact paths on the L4 / Viewer host before wiring v0.
- **Homography vs depth-aware projection.** The image-plane `H` is fine for image overlays but
  proven to drift with depth for per-point painting. v0 must use depth-aware projection for the
  mesh; do not "improve" the vertical homography axis from orbit data
  (`thermal-rgb-band-calibration.md`).
- **v1 needs a fork change.** The extra SH channel is not drop-in (verified: SH kernels + fastgs
  arena + SplatData are 3-channel). Scoping it (option 1 above) is real CUDA work carried with
  the future port; do not ship a hacked 4th-channel RGB tensor.
- **Radiometric consistency vs bilateral grid.** If the bilateral grid over-corrects it will
  flatten real temperature contrast. Needs the grid learning rate tuned low and validated
  against a known-hot control region.
- **Sync yield.** On some scans only ~135/515 thermal frames land within 35 ms of a *registered*
  RGB frame; enough for calibration but sparse for dense supervision — v1 may need looser
  gating or interpolated RGB poses.
- **Occlusion at 256×192.** The coarse z-buffer can leak temperature across thin/edge geometry;
  the median over ~32 views mitigates it but thin hot features (wires, edges) remain a failure
  mode.

## Citations

- `CONTRACT.md` — problem statement, `poses/` output contract, "assets to reuse" list;
  glossary **Viewer** + §"Viewer fence" (THERMAL cloud-recolor only; not arachnid-flight /
  live Orin feed / INSPECT PiP / `make_splat_sample.py` as product UI).
- `orin-drone/flight-ui-static/static/scan-viewer.js` — point-cloud / splat view source
  (cite; do not graft the flight site).
- `__arachnidSetThermal` / scan-inspect thermal-on-geometry — the only THERMAL UI this unit
  specifies; engine counterpart `pc-renderer.js`.
- `docs/30-pipeline/meshing-pipeline.md` — v1 mesh target + exit metrics (referenced by path).
- `docs/10-lichtfeld/training-losses-hookpoints.md` — supervision hookpoints, stop-grad
  (referenced by path).
- `docs/00-overview/FUTURE-metal-port.md` — where the v1 kernel work is carried.
- Fork `~/dev/arachnid-lichtfeld` (branch `metal-port`, HEAD `02f40876`), verified 2026-08-24:
  - `src/core/include/core/splat_data.hpp:218` — `SplatData(int sh_degree, means, sh0, shN, …)`.
  - `src/core/include/core/splat_data.hpp:237` — `get_shs()` returns concatenated sh0 + shN.
  - `src/core/include/core/splat_data.hpp:386,390,391` — `increment_sh_degree` /
    `set_active_sh_degree` / `set_max_sh_degree` (SH degree is mutable).
  - `src/training/rasterization/gsplat/SphericalHarmonics.h:19` — `float* colors, // [..., 3]`
    (colour channel count hardcoded to 3).
  - `src/training/rasterization/gsplat/SphericalHarmonicsCUDA.cu:94` — `v_coeffs[1 * 3 + c]`
    (coefficient stride of 3).
  - `src/training/rasterization/fastgs/rasterization/src/rasterization_api.cu:579` — colour-grad
    arena sized `n_primitives * 3`.
  - `src/training/rasterization/gsplat/Rasterization.cpp:251` and
    `src/training/rasterization/gsplat_rasterizer.cpp:264` — `channels` set by render mode
    (3 RGB / 1 D / 4 RGB+D); compositor is channel-parameterized.
  - `src/core/parameters.cpp:301,337` — `bilateral_grid_lr`, `bilateral_grid_X/Y/W`.
  - `src/core/checkpoint_format.cpp:97` — `CheckpointFlags::HAS_BILATERAL_GRID`.
  - No feature/semantic/appearance-embedding channel support (grep over `src/core` +
    `src/training`, none found).
- Memory `thermal-rgb-band-calibration.md` — infinite homography `H = K_rgb·R·K_th⁻¹`, measured
  values, mismatched-pair control, depth-aware projection for per-point painting, z-buffer +
  median, viewer trick, sync window.
- Memory `xt2-splat-workflow.md` — `fuse_thermal_rgb_cams.py` Umeyama-with-scale, boresight
  `H` from VGGT intrinsics/extrinsics, residuals 1.5–3% of track span; `make_splat_sample.py`
  flags / `-DUAL`/`-THERMAL` naming as prior-art fixture glue only.
- Memory `extrinsic-calibration.md` — boresight/mount extrinsics chain (`extrinsic.json`).
