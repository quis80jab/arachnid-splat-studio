# Glob3r — integration (`gsfm.py`)

The concrete build spec for a new `gsfm.py` global-SfM pose engine, one of the three
interchangeable front-ends that emit the `poses/` output contract.

## Purpose

The `colmap-tuned` front-end (A0 engine, `docs/20-references/glob3r-approach.md` explains why
we still keep it as the fallback) attacks the low-parallax trap by hand-tuning COLMAP. It
mostly works, but orbit and aerial **video** still fragment: incremental SfM chases the
strongest pair first, and when real parallax is ~4° against a default `init_min_tri_angle`
of 16° it drops frames and splits into several models. Glob3r's answer is to stop solving
incrementally: run a 3D-foundation model in overlapping windows to get local geometry and
dense correspondences everywhere, chain those into long tracks, and solve **all** poses at
once by global averaging + bundle adjustment. This doc specifies exactly how we build that
as `gsfm.py` from released parts, at COLMAP-DB granularity, so the real Glob3r release can
drop into stages (1)–(4) later without the trainer or mesher noticing. The approach itself
(what Glob3r does and what its released status is) lives in
`docs/20-references/glob3r-approach.md`; this doc is the buildable interface.

## Current state

- **Glob3r** (https://junyuandeng.github.io/Glob3r/, repo github.com/aigc3d/Glob3R) —
  global SfM with 3D-foundation-model priors: windowed feed-forward geometry + dense warps
  → tracks → rotation+translation averaging → global BA → dense reconstruction. Input:
  ordered image sequences or retrieval pseudo-sequences. Output: refined poses + dense
  geometry. **Code release unconfirmed / placeholder repo** (CONTRACT.md reference summary
  #1), so we reproduce the architecture from released parts and hold every stage boundary at
  the COLMAP DB / `poses/` contract level.
- **What we already have to build on** (all verified present, paths below):
  - `segment-align/vggt_run.py` — VGGT-1B feed-forward on MPS, one shot over up to
    `--max-frames` (default 36), writes camera JSON (`extri`/`intri`/`centers`) and a
    confidence-filtered PLY. This is the seed we refactor into windowed inference. It runs
    the whole clip in a single forward pass (`vggt_run.py:22` slices `[::every][:max]`,
    `:29` one `model(images)` call) — which is exactly what does not scale past ~40 frames.
  - `segment-align/colmap_pairs_geo.sh` — the GPS/ENU georeference recipe: it interpolates
    `.srt` GPS to each frame at `t=(k+0.5)*dur/n` (`colmap_pairs_geo.sh:30-33`), writes
    `geo_refs_*.txt`, and runs `colmap model_aligner --ref_is_gps 1 --alignment_type enu`
    (`:37-39`). We reuse this GPS-interpolation-and-ENU pattern verbatim for stage (5).
  - `segment-align/xt2_scan_mcap.py` — the Umeyama similarity fit (SVD of the cross-covariance
    of camera centres, reflection guard, scale from `trace(D·S)/var`, `xt2_scan_mcap.py:282-292`)
    that lands a foundation-model reconstruction into the georeferenced frame. Stage (5) calls
    this exact math.
  - `poses/srt_priors.py` — already writes the `poses/` contract sidecars: `meta/frames.json`
    (`srt_priors.py:210-215`) and `meta/geo.json` (`:216-225`), and inserts WGS84 pose priors
    into a COLMAP DB via `pycolmap.PosePrior` (`:107-124`). `gsfm.py` writes the **same**
    files, so downstream cannot tell which engine produced them.
  - `poses/model_gps_fit.py`, `poses/vertical_witness.py`, `poses/splat_all_v2.sh` — the
    driver, the metric-scale witness gate, and the ENU-fit helper the `colmap-tuned` engine
    already uses; `gsfm.py` plugs into the same `splat_all_v2.sh` slot via `ENGINE=gsfm`.
- **Prior art** — the program plan already scopes this engine as workstream **A1**
  (`~/.claude/plans/we-are-having-so-snoopy-alpaca.md:220-238`); this doc is the buildable
  spec for that section. Do not re-derive it — cite it.

## What we take / change

- **Take**: the global-SfM shape — feed-forward local geometry in windows, dense matching,
  union-find tracks, global averaging + BA — implemented from **VGGT/Pi3 + RoMa v2 +
  GLOMAP + pyceres**, the released parts CONTRACT.md #1 names.
- **Take**: COLMAP-DB granularity as the hard interface. Every stage reads/writes a COLMAP
  binary model or the `poses/` contract, never a private in-memory format. This is the whole
  point: when real Glob3r ships, it replaces stages (1)–(4) and still hands stage (5) a
  COLMAP DB.
- **Change / add**: windowing (`vggt_run.py` is single-shot; we need 32-frame windows, stride
  24), a `--device` flag (MPS on Mac for dev, CUDA on the L4 for batch), a switchable Pi3
  backbone, and GPS/baro/ARKit/gravity priors folded into a **post-BA** pyceres step because
  GLOMAP itself has no prior hook.
- **Skip / defer**: the **depth de-bowing** stage (per-frame robust affine fit that produces
  `depth/` + `conf/` and must beat 46 cm wall RMS) is the boundary with NSL-SLAM and is
  specified in `docs/20-references/nsl-slam-integration.md`. `gsfm.py` emits triangulated
  sparse depths as the anchor that stage consumes; it does **not** own the de-bowing. We also
  do not touch the trainer — LichtFeld ingests `sparse/0` directly (CONTRACT.md).
- **Do NOT**: swap COLMAP's per-frame poses into a VGGT reconstruction. `xt2_scan_mcap.py:266-273`
  documents why (pairing VGGT depth with an independently-solved pose set smears the scene into
  disjoint slabs); we move the whole reconstruction rigidly with one similarity instead.
- **Do NOT**: wire `gsfm.py` into arachnid-flight, the FLOW rail, or `:8797` studio job APIs.
  Optional sparse-cloud inspection is the stripped Viewer only (`CONTRACT.md` viewer fence).

## Design

### Pipeline slot

```
video → [gsfm.py] → sparse/0 + meta/{geo,frames}.json → depth de-bowing (nsl-slam-integration) → LichtFeld (L4)
              │
              └─ fallback on any gate miss: ENGINE=colmap-tuned  (A0 engine, splat_all_v2.sh)
```

`gsfm.py` is selected by `ENGINE=gsfm` in `poses/splat_all_v2.sh`; it is a drop-in peer of
the `colmap-tuned` path and shares its georef + witness gates.

### Stage (1) — windowed feed-forward: `vggt_run.py` → `vggt_windows.py`

Refactor `segment-align/vggt_run.py` into `poses/vggt_windows.py`. Instead of one forward
pass over the whole clip, tile the ordered frames into **32-frame windows at stride 24**
(8-frame overlap between adjacent windows — the overlap is what stages (2) and (3) chain on).

- Per window `w`, run the backbone forward pass (`vggt_run.py:28-29` pattern) → for each
  frame in the window: `depth[H,W]`, `points[H,W,3]`, `conf[H,W]`, and relative extrinsics
  `extri[3,4]` / intrinsics (decoded exactly as `vggt_run.py:32-39` via
  `pose_encoding_to_extri_intri`, camera centre `C = -R^T t`).
- **Backbone**: `--backbone {vggt,pi3}`. Default `vggt` (`facebook/VGGT-1B`, the model
  `vggt_run.py:25` already loads). `pi3` is the switchable Pi3X backbone CONTRACT.md #1
  mentions; same output tensors so the rest of the stage is backbone-agnostic.
- **`--device {mps,cuda}`**: `mps` for Mac dev (mirrors `vggt_run.py:21`), `cuda` for L4
  batch. Window size/stride are `--window 32 --stride 24` flags so the L4 can raise them.
- **Output**: `windows/NNNN.npz` per window (depth/points/conf/extri/intri/paths) — the
  only gsfm-private artifact, never seen downstream.

Windows are the fix for VGGT's ~40-frame ceiling: a 600 s orbit that VGGT-1B cannot ingest
whole becomes ~N/24 independently-solved windows glued by overlap.

### Stage (2) — dense matching: RoMa v2

Dense correspondences on three pair sets, ~10 k correspondences/pair weighted by RoMa's
certainty (plan A1.2, `we-are-having-so-snoopy-alpaca.md:225-226`):

1. **Sequential** — every frame `i` with `i±1..±k`.
2. **Window-overlap** — the 8-frame overlap regions between adjacent windows; this is what
   stitches window `w` to `w+1` into one global track graph.
3. **GPS-nearest** — all pairs within a fixed ENU radius, reusing the GPS-nearest pair logic
   `poses/srt_priors.py` already computes (`pairs_gps.txt`, `srt_priors.py:200-206`) and the
   `.srt` interpolation of `colmap_pairs_geo.sh:30-33`. These are the orbit loop closures the
   sequential matcher misses.

Each match carries `(kp_i, kp_j, certainty)`; keep the top ~10 k by certainty per pair.

### Stage (3) — tracks → COLMAP DB via pycolmap

Chain the pairwise matches into multi-view tracks by **union-find** over
`(image_id, keypoint_id)` nodes: a correspondence unions two nodes; each resulting set is one
3D track observed by every frame in it. Quantize keypoints to a small pixel grid so RoMa's
dense field collapses to reusable feature ids.

Write the result into a COLMAP database with `pycolmap` — the same API `srt_priors.py:107-124`
already uses (`pycolmap.Database.open`, keypoints/matches tables). Concretely:

- `cameras` — one `SIMPLE_RADIAL` (or `PINHOLE`) per intrinsics group (matches the
  `--ImageReader.camera_model SIMPLE_RADIAL --single_camera` choice in
  `colmap_pairs_geo.sh:11`).
- `images` + `keypoints` — the quantized union-find keypoints per frame.
- `matches` / `two_view_geometries` — verified pairwise matches.
- **pose priors** — reuse `srt_priors.write_db_priors` (`srt_priors.py:107-124`) to insert
  WGS84 GPS priors (`pycolmap.PosePriorCoordinateSystem.WGS84`, covariance
  `diag(gps_sigma², gps_sigma², baro_sigma²)`) keyed by image name, dropping landed frames.

At this point the DB is a normal COLMAP front-end output — the exact hand-off contract a real
Glob3r release must also produce.

### Stage (4) — global averaging + BA: GLOMAP → pyceres post-BA

- **GLOMAP** over the DB: rotation averaging → translation averaging → global positioning →
  global BA. GLOMAP builds on macOS (ceres/CPU) and on the L4. Output: a COLMAP binary model
  `sparse/0/{cameras,images,points3D}.bin`.
- **`ba_priors.py` post-BA (pyceres)** — GLOMAP has no prior hook (plan risk #2,
  `we-are-having-so-snoopy-alpaca.md:346-348`), so a second, prior-aware BA pins the gauge:
  - GPS/baro soft constraints, σ≈3 m / 1.5 m (from `meta/geo.json` `gps_sigma_m` /
    `baro_sigma_m`, `srt_priors.py:219-220`).
  - ARKit priors when present, σ≈3 cm / 0.5°.
  - gravity prior (the pre-arm horizon / `d455-imu` up vector) as a soft roll/pitch term.
  This is where Glob3r's global BA and **PRISM-VO's metric anchoring** land — GPS/ARKit/D455
  stand in for the plenoptic camera we do not have (see
  `docs/20-references/prism-vo-integration.md`). Writes the refined model back to `sparse/0`.

### Stage (5) — ENU similarity → `meta/geo.json`

Georeference the whole reconstruction rigidly with **one similarity** (scale + R + t) fitted
over camera centres vs GPS ENU — the Umeyama fit in `xt2_scan_mcap.py:282-292` (SVD of the
mean-removed cross-covariance, reflection guard `S[2,2]=-1` when `det U·det Vᵀ<0`, scale
`trace(diag(D)·S)/var`). Reuse `enu_track` / `read_srt` / `dequantize`
(`xt2_scan_mcap.py:40-87`) for the GPS side. Do **not** substitute per-frame COLMAP poses
(`xt2_scan_mcap.py:266-273`).

`model_aligner --ref_is_gps 1 --alignment_type enu` (as in `colmap_pairs_geo.sh:37-39`) may
be used first for a metric model; the Umeyama residual is then the georef-quality number.
Write `T_enu_from_model` into `meta/geo.json` (the field `srt_priors.py:225` leaves `None`
for the post-alignment step to fill) and set `scale_source` to `gps` (or `arkit`/`d455`/`none`
per the actual anchor, matching the contract enum).

### Stage boundary with depth

`gsfm.py` emits the georeferenced `sparse/0` (with triangulated sparse 3D points) and the
meta sidecars. It does **not** write `depth/` or `conf/` — those come from the depth de-bowing
stage, which consumes gsfm's triangulated sparse depths as the geometric anchor for the
per-frame robust affine fit (46 cm → ≤ 15 cm target). See
`docs/20-references/nsl-slam-integration.md`.

## Interfaces & contract touchpoints

**`poses/` output contract (verbatim from `CONTRACT.md`)** — every front-end emits this
identical layout; trainer/mesher never care which engine produced it:

```
<site>/
  images/
  sparse/0/{cameras,images,points3D}.bin   # COLMAP binary — LichtFeld loader ingests directly
  depth/%04d.png     # 16-bit mm, 0=invalid, metric after per-frame affine
  conf/%04d.png      # 8-bit confidence
  meta/geo.json      # enu_origin_llh, T_enu_from_model, scale_source: gps|arkit|d455|none, gps_sigma_m
  meta/frames.json   # per-frame: timestamp, srt gps/baro, depth affine (a,b), pose_source
```

**Writes (of that contract):**

| Contract path | Written by | Notes |
|---|---|---|
| `sparse/0/{cameras,images,points3D}.bin` | stage (3) DB → (4) GLOMAP/pyceres → (5) georef | COLMAP binary; LichtFeld loader ingests directly |
| `meta/frames.json` | reuse `srt_priors.py:210-215` | per-frame `timestamp`, `lat/lon/baro`, `pose_source` (`"gsfm"` or `"srt-gps"` for the prior source), `landed` |
| `meta/geo.json` | stage (5) fills `T_enu_from_model`; base from `srt_priors.py:216-225` | `enu_origin_llh`, `scale_source` ∈ `gps\|arkit\|d455\|none`, `gps_sigma_m`, `baro_temp_scale`, `T_enu_from_model` |

**Does NOT write:** `depth/%04d.png`, `conf/%04d.png` — owned by the depth de-bowing stage
(`docs/20-references/nsl-slam-integration.md`). `images/` is assumed already present from the
ingest/frame-extract stage upstream of `gsfm.py`.

**gsfm-private (not in the contract):** `windows/NNNN.npz`, `db.db`, `pairs_gps.txt`,
`geo_refs*.txt`.

**Reuses (verified paths):**

- `arachnid-ops/apps/engine/scripts/segment-align/vggt_run.py` → refactor to
  `poses/vggt_windows.py` (stage 1).
- `arachnid-ops/apps/engine/scripts/segment-align/colmap_pairs_geo.sh` — `.srt`
  interpolation + `model_aligner` ENU pattern (stages 2, 5).
- `arachnid-ops/apps/engine/scripts/segment-align/xt2_scan_mcap.py` — Umeyama similarity +
  `read_srt`/`dequantize`/`enu_track` (stage 5).
- `arachnid-ops/apps/engine/scripts/poses/srt_priors.py` — `write_db_priors` +
  `meta/{frames,geo}.json` writers (stages 3, 5).
- `arachnid-ops/apps/engine/scripts/poses/splat_all_v2.sh` — `ENGINE=gsfm` slot;
  `poses/vertical_witness.py` metric-scale gate; `poses/model_gps_fit.py`.

**Drives no LichtFeld flags directly** — the hand-off is the COLMAP model + sidecars the
trainer already loads (CONTRACT.md; see `docs/10-lichtfeld/io-and-dataset-contract.md`).

### Viewer fence (this unit)

`gsfm.py` ends at the `poses/` layout above. It does **not** graft
`https://arachnid-flight.vercel.app`, the engine FLOW rail, maps/OSM, telemetry,
bag/S3, INSPECT PiP, `local-server.mjs` `/api/studio/*`, or Ops v2. If a human
inspects the sparse cloud after this stage, that surface is the **stripped
point-cloud / splat Viewer** plus optional THERMAL appearance toggle only
(`CONTRACT.md` glossary + viewer fence) — cite
`orin-drone/flight-ui-static/static/scan-viewer.js` /
`__arachnidSetThermal` as source, do not wire the flight product. Host `:8797`
only as a local file server for that viewer + pipeline artifacts. Do **not** treat
`make_splat_sample.py` fake-orbit / CDR-mcap as the long-term viewer contract
(prior-art fixture glue only).
## Gates (pass/fail)

Tighter than the A0 `colmap-tuned` gates (which are reg ≥ 0.90, exactly 1 model, reproj ≤ 1.5 px,
ENU ≤ 4 m — `we-are-having-so-snoopy-alpaca.md:218`):

| Gate | Threshold | Checked by |
|---|---|---|
| Registered fraction | **≥ 0.95** of input frames in `sparse/0` | `regcount` in `splat_all_v2.sh` |
| Reprojection error | **≤ 1.2 px** mean | `reproj` in `splat_all_v2.sh` |
| Track length | **≥ 4** mean observations/point | union-find stats (stage 3) |
| Single model | exactly 1 model in `sparse/` | `splat_all_v2.sh` best-model pick |
| ENU georef | Umeyama residual within `alignment_max_error` (12 m ceiling, `colmap_pairs_geo.sh:39`); vertical scale agrees with baro | `vertical_witness.py`, sets `scale_source=none` on disagreement (`splat_all_v2.sh:305-316`) |

The corrected-depth wall-RMS ≤ 0.15 m gate belongs to the depth de-bowing stage, not gsfm.

**Fallback:** any gate miss → `splat_all_v2.sh` falls back to `ENGINE=colmap-tuned` (the A0
engine) for that site, so a hard clip never blocks the batch.

## Risks & open questions

- **MPS coverage for RoMa v2 / VGGT windows** — CPU-fallback ops could make `gsfm.py` slow on
  Mac (plan risk #3, `we-are-having-so-snoopy-alpaca.md:349`). Mitigation: `--device cuda` for
  batch on the L4; Mac is dev-only.
- **GLOMAP has no prior hook** — the gauge relies entirely on the pyceres post-BA (stage 4).
  If GPS is degraded, the prior weights need per-site tuning; the witness gate catches a bad
  scale (`vertical_witness.py`).
- **Glob3r releases and differs** — all stage boundaries are at COLMAP-DB / contract level, so
  a real release replaces stages (1)–(4) without touching stage (5), the trainer, or the
  mesher (plan risk #5, `we-are-having-so-snoopy-alpaca.md:353-354`). Open: whether Glob3r
  ships its own averaging or expects GLOMAP.
- **Union-find keypoint quantization** — too coarse a grid merges distinct features; too fine
  fails to reuse RoMa's dense field. Grid size is a tuning parameter, not yet fixed.
- **Window overlap sufficiency** — 8-frame overlap at stride 24 assumes adjacent windows share
  enough co-visible structure; fast pans could break the chain. `--stride` is a knob.
- **Pi3 backbone parity** — Pi3X output tensors are assumed drop-in with VGGT's; unverified
  until the backbone is wired.

## Citations

- CONTRACT.md — `poses/` output contract (verbatim layout above), glossary, Viewer fence,
  reference summary #1 (Glob3r), reuse-asset list.
- `docs/20-references/glob3r-approach.md` — the Glob3r approach and released-parts reproduction
  (companion doc).
- `docs/20-references/nsl-slam-integration.md` — depth de-bowing stage that consumes gsfm's
  triangulated sparse depths.
- `docs/20-references/prism-vo-integration.md` — metric anchoring via GPS/ARKit/D455 priors in
  the post-BA.
- https://junyuandeng.github.io/Glob3r/ ; repo github.com/aigc3d/Glob3R — Glob3r project page
  (code release unconfirmed).
- `arachnid-ops/apps/engine/scripts/segment-align/vggt_run.py:21-40` — VGGT-1B MPS
  feed-forward, camera JSON, single-shot inference (refactored to `vggt_windows.py`).
- `arachnid-ops/apps/engine/scripts/segment-align/colmap_pairs_geo.sh:11,30-33,37-39` —
  camera model, `.srt` GPS interpolation, `model_aligner` ENU.
- `arachnid-ops/apps/engine/scripts/segment-align/xt2_scan_mcap.py:40-87,266-273,282-292` —
  `read_srt`/`dequantize`/`enu_track`, no-pose-swap rationale, Umeyama similarity fit.
- `arachnid-ops/apps/engine/scripts/poses/srt_priors.py:107-124,200-206,210-225` —
  `write_db_priors` (pycolmap WGS84 priors), GPS-nearest pairs, `meta/{frames,geo}.json`.
- `arachnid-ops/apps/engine/scripts/poses/splat_all_v2.sh:261-316` — best-model pick, georef
  stage, vertical-witness gate / `scale_source=none`.
- `arachnid-ops/apps/engine/scripts/poses/{vertical_witness.py,model_gps_fit.py}` — metric
  witness gate and ENU/GPS fit helpers.
- `~/.claude/plans/we-are-having-so-snoopy-alpaca.md:220-238,346-354` — workstream A1 (this
  engine) and its risks.
