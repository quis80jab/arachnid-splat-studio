# NSL-SLAM — approach

What NSL-SLAM is, and why its two ideas — mono-prior-fused depth and depth-centric
tracking — are the principles behind our de-bowed VGGT depth and our depth-primary pose
front-end for the D455 and iPad.

## Purpose

Two of the three measured failure modes in the current pipeline are *depth* problems, not
just pose problems. VGGT-1B feed-forward depth carries ~1%-of-range intra-frame error — a
low-frequency bow that reads as 46 cm RMS on a flat wall and that **more frames cannot
fix** (`CONTRACT.md`, "The problem this whole project solves"). And COLMAP-only pose on
orbit/aerial video keeps hitting the low-parallax trap and fragmenting. NSL-SLAM (arXiv
2607.24495) is worth a doc in this corpus because it attacks exactly these two things with
two transferable ideas: (1) fold a monocular depth prior *into* the depth estimator so the
output geometry stops bowing, and (2) make dense metric depth the primary tracking signal
so pose no longer lives or dies on sparse visual correspondence. This doc is the "what it
is." The concrete D455/iPad wiring, the de-bow math, and the 46 cm → ≤15 cm target live in
[`nsl-slam-integration.md`](./nsl-slam-integration.md).

## Current state

NSL-SLAM is a research paper: **"High-Fidelity Neural Structured-Light Depth for Practical
SLAM and Reconstruction," arXiv 2607.24495** (`CONTRACT.md`, verified reference summary
#2). It has two contributions.

**Contribution 1 — higher-fidelity structured-light depth.** A neural structured-light
system decodes depth from the deformation of a projected light pattern seen by a camera.
NSL-SLAM's move is to fold **monocular depth priors into the structured-light stereo
decoding** stage rather than decoding the pattern in isolation. The mono prior supplies the
smooth, globally-consistent shape the pattern-decode alone tends to miss, while the pattern
supplies the metric, high-frequency detail the mono prior lacks. Reported result: a **35%
depth-RMSE cut on Replica-SL versus NSL** (`CONTRACT.md` #2).

**Contribution 2 — depth-centric SLAM.** The tracker uses **dense metric geometry as the
primary tracking signal**; **sparse visual correspondences are relegated to degenerate
cases** (low-texture, low-parallax, motion that starves photometric/geometric alignment);
and a **lightweight bundle adjustment** cleans up accumulated drift (`CONTRACT.md` #2).
This inverts the usual ordering — most visual SLAM tracks on sparse features and treats
depth as a byproduct; NSL-SLAM tracks on depth and treats features as the fallback.

**Reported quantitative results** (`CONTRACT.md` #2, verified 2026-08-24):

| Metric | Result | Setting |
|---|---|---|
| Depth RMSE reduction | **35%** vs NSL baseline | Replica-SL |
| Tracking accuracy | **best** among compared methods | Replica-SL |
| Reconstruction F-score | **+1.6** | Replica-SL |
| Real-world trajectory deviation | **43.3% lower** | real-world sequences |
| Online throughput | **20.9 FPS** | online operation |

**Inputs / outputs.** Input: a structured-light camera stream (projected pattern + camera)
plus, implicitly, the monocular RGB the depth prior runs on. Output: high-fidelity metric
depth per frame, a tracked camera trajectory, and a reconstruction.

**Code release status: not indicated** (`CONTRACT.md` #2). We treat NSL-SLAM as a source of
*principles and reported numbers*, not as a dependency to clone. Everything we borrow is
reconstructed from parts we already own (VGGT for the mono prior, the D455/iPad for metric
geometry, LichtFeld and COLMAP for the rest).

### Why this is not a drop-in for us

NSL-SLAM assumes a **true structured-light** sensor — an active projector casting a known
coded pattern. **We do not have one.** Our two depth-capable sensors are different animals:

- **RealSense D455** — an **active-stereo** camera. It projects an IR *texture* (a random
  dot pattern, not a decodable structured-light code) purely to give its stereo matcher
  something to correlate on featureless surfaces, then computes depth by stereo
  triangulation between two IR cameras. There is no pattern to *decode*; there is a stereo
  pair whose matching is made easier by projected texture.
- **iPad LiDAR / ARKit** — a **time-of-flight** depth sensor fused with ARKit's
  visual-inertial tracking. Depth comes from light travel time and a sparse ToF grid
  upsampled against the RGB frame, not from pattern deformation.

So NSL-SLAM's *literal* pipeline (decode a projected code, fuse a mono prior into that
decode) does not run on our hardware. What transfers is the *shape* of both ideas, which is
sensor-agnostic. That transfer is the subject of the next two sections.

## What we take / change

We take **both principles** and drop the structured-light-specific machinery.

**Idea 1 — fuse a monocular prior into the depth estimate, to de-bow VGGT.** NSL-SLAM's
general principle is: a monocular depth prior contributes smooth, globally-consistent shape,
and a metric geometric signal contributes correct scale and high-frequency detail; fusing
them beats either alone (the 35% RMSE cut, `CONTRACT.md` #2). Our failure is the mirror
image with the roles swapped. VGGT-1B *is* our monocular prior, and its pathology is a
**low-frequency bow** — locally plausible, globally wrong shape (46 cm wall RMS,
`CONTRACT.md`). The lesson we take is that a **metric geometric anchor** is exactly what
removes that bow: where NSL-SLAM adds a mono prior to a metric decode, we add a metric
anchor (D455 stereo depth, iPad LiDAR, or in the pure-video case COLMAP/GSfM triangulated
geometry) to the mono VGGT field. Same fusion, opposite direction, same reason it works.
The concrete anchoring — per-frame affine `(a,b)` fit against the metric source, low-order
bow term, confidence weighting — is derived in
[`nsl-slam-integration.md`](./nsl-slam-integration.md), not here.

**Idea 2 — a depth-primary pose path for the D455 and iPad.** Where a capture carries real
metric depth (D455 or iPad, not bare drone video), we adopt NSL-SLAM's tracking ordering:
**dense metric depth is the primary tracking signal, sparse visual correspondence is the
degenerate-case fallback, and a lightweight BA absorbs drift** (`CONTRACT.md` #2). This is
the direct antidote to the low-parallax trap: orbit and aerial motion starves *feature
parallax* (~4° real vs COLMAP's 16° `init_min_tri_angle` default, `CONTRACT.md`), which is
precisely the "degenerate case" a feature-first tracker cannot survive but a depth-first
tracker rides through — dense geometry aligns frame-to-frame even when triangulation angles
collapse. The output still lands in the standard `poses/` **Contract**, so the **Trainer**
(LichtFeld CUDA on the L4 — NOT Brush) never knows a depth-first **Front-end** produced it.

**What we deliberately do NOT do:**

- **No structured-light hardware, no pattern decoder.** We have active-stereo (D455) and
  ToF (iPad); we borrow the *fusion and tracking* logic, never the projector-decode stage.
- **No claim to NSL-SLAM's numbers on our data.** The 35% / +1.6 / 43.3% / 20.9 FPS figures
  are theirs on Replica-SL and their real-world set (`CONTRACT.md` #2). Our own target is a
  separate, measured number — 46 cm → ≤15 cm wall RMS — owned by the integration doc and
  verified with our own `wall_metric.py`.
- **No new monocular depth network.** VGGT-1B stays the prior; we correct it, we do not
  replace it. A better feed-forward depth model is a future concern, adjacent to the
  deferred Metal port.
- **No depth-first path for pure drone video.** With no metric sensor, there is no dense
  metric signal to track on. Those captures stay on the SfM/GSfM Front-ends (Glob3r
  approach) and lean on Idea 1 (VGGT de-bow) plus geometric anchoring instead.
- **No arachnid-flight product UI.** This approach doc does not wire maps/OSM, FLOW rail,
  telemetry, bags/S3, INSPECT PiP, live Orin thermal, or `local-server.mjs` `/api/studio/*`
  (`CONTRACT.md` viewer fence). Downstream inspection is the stripped **Viewer** only.

## Design

The "what it is" model. Two data flows, one per idea. Both are principle-level here; the
math and the exact contract fields belong to the integration doc.

### Idea 1 — mono-prior + metric anchor fusion (the de-bow principle)

```
        NSL-SLAM (theirs)                        ARACHNID (ours, roles swapped)
   ┌───────────────────────────┐          ┌────────────────────────────────────┐
   │ projected coded pattern   │          │ VGGT-1B monocular depth  (the prior) │
   │        │  decode          │          │        │  smooth but BOWED           │
   │        ▼                  │          │        ▼                             │
   │  structured-light depth   │          │  low-frequency bow, 46cm wall RMS    │
   │        ▲                  │          │        ▲                             │
   │  + monocular depth prior  │  ◄──────►│  + metric anchor (D455 / iPad LiDAR  │
   │    (adds smooth shape)    │  same    │    / SfM geometry) adds correct      │
   │        │  fuse            │  fusion  │    scale + removes the bow           │
   │        ▼                  │  idea    │        ▼  fuse                       │
   │  hi-fi metric depth       │          │  de-bowed metric depth → depth/*.png │
   │  (35% lower RMSE)         │          │  (target ≤15cm — see integration)    │
   └───────────────────────────┘          └────────────────────────────────────┘
```

The symmetry is the whole point: NSL-SLAM lacked smooth global shape and added a mono prior;
we lack a metric anchor and add one. In both, one signal supplies low-frequency truth and
the other supplies the correction, and the fused result beats either input. Feeds the
`depth/%04d.png` (16-bit mm) and `conf/%04d.png` fields of the contract; the per-frame
affine `(a,b)` recorded in `meta/frames.json` is the handle the fusion writes through.

### Idea 2 — depth-primary tracking (the degenerate-case principle)

```
  RGB-D stream (D455 / iPad+ARKit)
        │
        ▼
  ┌─────────────────────────────┐     dense metric depth aligns even when
  │ PRIMARY: dense-depth track   │     parallax collapses (orbit/aerial)
  │  (align geometry frame→frame)│
  └─────────────┬───────────────┘
                │ degenerate? (low texture / low parallax / fast motion)
                ▼ yes
  ┌─────────────────────────────┐     sparse features ONLY here — the
  │ FALLBACK: sparse visual corr │     escape hatch, not the main road
  └─────────────┬───────────────┘
                ▼
  ┌─────────────────────────────┐     absorbs accumulated drift, keeps
  │ lightweight bundle adjust    │     the trajectory globally consistent
  └─────────────┬───────────────┘
                ▼
  poses → sparse/0/{cameras,images,points3D}.bin   (standard poses/ contract)
```

Contrast with today's front-end, which is feature-*first*: COLMAP tries to triangulate
sparse correspondences, and when orbit parallax drops below `init_min_tri_angle` it
fragments into multiple models and drops frames (`CONTRACT.md`). NSL-SLAM's ordering makes
that same low-parallax situation a *fallback trigger* rather than a *fatal error*: dense
depth carries the track through, features step in only for the genuinely degenerate frame,
and BA keeps the whole thing from drifting. The scale anchor for our version comes from the
sensor itself (D455 stereo baseline / iPad LiDAR) recorded as `scale_source` in
`meta/geo.json`; there is no monocular scale ambiguity to solve when the depth is already
metric.

### How the two ideas relate for us

They are two uses of one asset — metric depth. Idea 1 *improves* the depth map (de-bow the
per-frame geometry). Idea 2 *tracks on* the depth map (use it as the primary pose signal).
On a D455 or iPad capture both run: fuse to get clean metric depth, then track on it. On
pure drone video, neither depth-first path applies — we keep only the fusion *lesson* (anchor
the mono prior against whatever geometry SfM can recover) and stay feature-based for pose.

### Where it plugs into the pipeline

Idea 2 is the `depthfirst` choice of the pose **Front-end**
(`arachnid-ops/apps/engine/scripts/poses/`); Idea 1 fills the Contract's `depth/` + `conf/`
sidecars. Both emit the identical `poses/` **Contract** so the **Trainer** (LichtFeld CUDA
on the L4) and mesher never care which engine ran. Downstream is always the same:
`poses/` → geo/train/mesh → a stripped point-cloud / splat **Viewer** with optional THERMAL
recolor (`CONTRACT.md` glossary + viewer fence) — not `https://arachnid-flight.vercel.app`,
the `:8797` engine console, FLOW rail, or `make_splat_sample.py` as the product surface.
(`make_splat_sample.py` remains prior-art fixture glue only if cited elsewhere.)

## Interfaces & contract touchpoints

This is the "what it is" doc, so it names the touchpoints; the integration doc drives them.
Glossary terms from `CONTRACT.md` used verbatim: **Trainer**, **Front-end**, **Contract**,
**Viewer**, **Gates**, **L4**.

- **Reads** — the monocular VGGT depth field (produced by `vggt_run.py`, reused per
  `CONTRACT.md` "Existing ARACHNID assets"); the metric depth stream from the D455 or
  iPad LiDAR; and `meta/geo.json` `scale_source` / `gps_sigma_m` to know which anchor is
  authoritative.
- **Writes (via the integration doc's tooling)** — `depth/%04d.png` (16-bit mm, 0=invalid,
  metric after per-frame affine) and `conf/%04d.png` (Idea 1 output); the per-frame affine
  `(a,b)` and `pose_source` in `meta/frames.json`; and, for the depth-first captures, the
  `sparse/0/*.bin` poses (Idea 2 output) — all fields defined in `CONTRACT.md`, "The
  `poses/` output contract."
- **Front-end selector** — Idea 2 is the `depthfirst` engine in the Front-end set
  (`colmap-tuned | gsfm | depthfirst`); it emits the identical Contract layout so the
  Trainer and mesher stay agnostic to which engine ran.
- **Reused ARACHNID scripts** — `vggt_run.py` (VGGT-1B mono prior), and the verification
  script `wall_metric.py` for the flat-wall RMS check the integration doc **Gates** on
  (`CONTRACT.md`, "Existing ARACHNID assets to reuse").
- **Trainer side** — none directly from this approach doc; depth supervision into the
  Trainer is specified in `docs/10-lichtfeld/training-losses-hookpoints.md`. Outputs populate
  the loader-visible Contract the Trainer already ingests; trained PLY/splat/mesh (and
  optional thermal appearance) load in the stripped **Viewer**, not arachnid-flight.

## Risks & open questions

- **Sensor mismatch is real, not cosmetic.** NSL-SLAM's fusion is tuned to a *decodable*
  pattern's error characteristics; D455 active-stereo error (correlation dropout on
  reflective/dark surfaces, quantization with range) and iPad ToF error (multipath, sparse
  ToF grid upsampling) have different statistics. The *principle* transfers; the fusion
  weights must be re-fit to our sensors' noise, not copied. Owned by the integration doc.
- **D455 depth range vs drone standoff.** Active stereo degrades with distance; at aerial
  standoff the D455's own depth may be too noisy to anchor VGGT, pushing that capture back
  toward the SfM front-ends. Where the crossover sits is unmeasured.
- **We cannot reproduce their numbers, only their method.** With no code release
  (`CONTRACT.md` #2) and different hardware, the 35% / +1.6 / 43.3% / 20.9 FPS figures are
  context, not promises. Our success criterion is the independent 46 cm → ≤15 cm wall-RMS
  target measured with our own `wall_metric.py`.
- **Degenerate-case detector is unspecified here.** Idea 2 needs a reliable "is this frame
  degenerate?" trigger to switch depth-first → feature-fallback. Getting that boundary wrong
  either drops the fallback when it is needed or leans on weak features when depth was fine.
  The detector's definition is deferred to the integration doc.
- **Lightweight BA vs Trainer pose refinement overlap.** NSL-SLAM's BA and any pose
  refinement inside the Trainer could fight or double-correct. Which stage owns final pose
  cleanup is an open decision, cross-referenced from
  `docs/20-references/prism-vo-integration.md` (photometric pose polish) and
  `docs/00-overview/pipeline-and-gates.md`.

## Citations

- **NSL-SLAM**, "High-Fidelity Neural Structured-Light Depth for Practical SLAM and
  Reconstruction," **arXiv 2607.24495** — the paper this doc summarizes.
- `CONTRACT.md`, verified reference summary **#2 (NSL-SLAM)** — source for every quantitative
  figure used here (35% depth-RMSE cut on Replica-SL; best tracking; +1.6 F-score; 43.3%
  lower real-world trajectory deviation; 20.9 FPS online; code release not indicated).
- `CONTRACT.md`, "The problem this whole project solves" — VGGT-1B ~1%-of-range / 46 cm wall
  RMS bow; COLMAP low-parallax trap (~4° real vs 16° `init_min_tri_angle`); GPS/ENU 2.4–4.3 m.
- `CONTRACT.md`, "The `poses/` output contract" — `depth/`, `conf/`, `meta/geo.json`,
  `meta/frames.json` fields and the `colmap-tuned | gsfm | depthfirst` Front-end set.
- `CONTRACT.md` glossary — **Trainer** (LichtFeld CUDA on L4, not Brush), **Front-end**,
  **Contract**, **Viewer**, **Gates**, **L4**.
- `CONTRACT.md` §"Viewer fence" — stripped point-cloud/splat + THERMAL toggle only; deny
  arachnid-flight / FLOW / `:8797` console / `make_splat_sample.py` as product UI.
- `CONTRACT.md`, "Existing ARACHNID assets to reuse" — `vggt_run.py`, `wall_metric.py`.
- [`nsl-slam-integration.md`](./nsl-slam-integration.md) — companion doc: D455/iPad wiring,
  de-bow affine math, degenerate-case detector, and the 46 cm → ≤15 cm target.
