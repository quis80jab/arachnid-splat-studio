# PRISM-VO — approach

Photometric sliding-window bundle adjustment that jointly refines camera poses and
inverse depth — and the one transferable idea we lift from a plenoptic method for which
**we own no plenoptic camera**.

## Purpose

Our poses come out of feature-based SfM (COLMAP), and on orbit/aerial **video** they break
in two ways the CONTRACT records: the low-parallax trap (~4° real parallax vs COLMAP's 16°
default `init_min_tri_angle`) fragments the reconstruction into multiple models and drops
frames, and GPS/ENU alignment only lands to 2.4–4.3 m median. Feature matching is exactly
what fails on the low-texture, self-similar facades and rooftops a drone sees. PRISM-VO's
core — a **direct (photometric)** sliding-window bundle adjustment that optimizes poses and
per-pixel **inverse depth** together — is the complement: it uses raw brightness, not
detected corners, so it can tighten pose and geometry precisely where SfM has nothing to
grab. This doc is the "what it is." The in-pipeline wiring lives in
[`prism-vo-integration.md`](./prism-vo-integration.md).

## Current state

**What PRISM-VO is** (https://prism-vo.github.io, per the verified CONTRACT summary fetched
2026-08-24): a visual-odometry method built for **focused plenoptic (light-field) cameras**.
Its pipeline:

- **Geometric depth from a single plenoptic image.** A focused plenoptic camera captures
  many micro-images of the same scene point through a microlens array, so one exposure
  already contains a small baseline of sub-aperture views. PRISM-VO decodes that into a
  geometric depth cue **without needing camera motion** — this is the plenoptic-specific
  part we cannot reproduce with our sensors.
- **Photometric sliding-window bundle adjustment.** Over a window of recent frames it
  **jointly optimizes camera poses and inverse depth** by minimizing a direct photometric
  residual (brightness-constancy between frames), rather than a reprojection error over
  matched features. Inverse-depth parameterization is used because it is well-conditioned
  for both near and far structure and behaves linearly under small pose changes.
- **Temporal multi-view constraints.** The single-image geometric depth is fused with
  multi-view constraints across the window, so estimates are consistent over time and the
  window slides forward as new frames arrive and old frames marginalize out.
- **Result: drift-resilient, metric-scale odometry.** Because the plenoptic depth cue is
  metric, PRISM-VO recovers **absolute scale** — it **solves the monocular scale ambiguity**
  (a single ordinary camera can only recover geometry up to an unknown global scale factor)
  and needs **no complex initialization** (no dedicated SfM bootstrap or hand-tuned init).

**Inputs / outputs.** Input: focused-plenoptic image sequences. Output: metric-scale camera
trajectory plus per-frame inverse depth, refined jointly and resistant to drift.

**Code release.** The CONTRACT summary states **code release is not mentioned**. Treat this
as a method to reimplement from the described mechanics, not a repo to clone.

## What we take / change

**We take the transferable core, and only the core:**

1. **Photometric sliding-window BA that jointly refines pose + inverse depth.** This is the
   idea we adopt. A direct residual over pixel brightness, optimized over a short window of
   frames, refining poses and a per-pixel inverse-depth field at the same time.

2. **Metric anchoring — but from our sensors, not from plenoptics.** PRISM-VO's scale comes
   from the plenoptic depth cue. **We have no plenoptic camera**, so we substitute the metric
   anchors the CONTRACT already names as our scale sources: **DJI `.srt` GPS**, **ARKit**, and
   **D455 depth**. These enter through the `poses/` contract — `meta/geo.json`
   (`scale_source: gps|arkit|d455|none`, `gps_sigma_m`, `enu_origin_llh`, `T_enu_from_model`)
   and `meta/frames.json` (per-frame `srt gps/baro`, depth affine `(a,b)`, `pose_source`).
   The photometric BA solves the *shape and relative pose* precisely; the anchors pin the
   *gauge and absolute scale* so the refined odometry is metric, the same way PRISM-VO's
   plenoptic cue does — different source, same role.

**What we deliberately do NOT do:**

- **No plenoptic hardware, no plenoptic depth decoder.** The single-image geometric-depth
  stage is out of scope permanently for our fleet; our depth cue is D455/ARKit/derived depth,
  detailed in the NSL-SLAM docs.
- **PRISM-VO is not a standalone front-end for us.** We do not replace COLMAP-based SfM with a
  from-scratch direct VO system. Photometric BA is a **refinement/polish** pass layered on top
  of feature-based poses, because direct methods need a decent initialization and a
  brightness-constancy assumption that holds only over short baselines. Feature SfM gives the
  coarse global structure; photometric BA sharpens it locally.
- **Metal port is deferred.** Any CUDA the refinement needs runs on the L4, consistent with
  the near-term decision; nothing here assumes the Metal trainer.

## Design

### Why direct (photometric) complements feature-based SfM for drone facades

Feature-based SfM detects sparse keypoints, matches them across frames, and minimizes
**reprojection** error. It fails when there are few reliable keypoints or when matches are
ambiguous — precisely the low-texture, repetitive drone target (blank walls, glass curtain
facades, uniform rooftops, sky-bordered silhouettes). This is one face of the same
low-parallax problem the CONTRACT measures.

Direct/photometric methods skip detection entirely. They align frames by minimizing the
**photometric** residual over pixels (all pixels, or a subset with usable gradient),
optimizing pose and inverse depth so that projecting one frame into another reproduces the
observed brightness. On a low-texture facade there is still a faint intensity gradient across
the surface, and a direct method can exploit it where a corner detector finds nothing. The
two are complementary:

| | Feature-based SfM (COLMAP) | Photometric BA (PRISM-VO core) |
|---|---|---|
| Primitive | Detected/matched keypoints | Raw pixel brightness |
| Objective | Reprojection error | Photometric (brightness) residual |
| Strong when | Textured, wide-baseline | Low-texture, small-baseline, sequential |
| Weak when | Low texture, repetition, small parallax | Large baselines, lighting change, needs init |
| Gives us | Coarse global poses + tracks | Locally sharpened pose + dense inverse depth |

So the design is **SfM first (global, robust to drift over long trajectories), photometric BA
second (local, sharpens pose and densifies/refines inverse depth on the hard surfaces)**,
with metric anchors holding the gauge throughout.

### Where it sits in the pipeline (conceptual)

```
video frames ──► feature SfM front-end (colmap-tuned | gsfm)
                        │  coarse poses + sparse points  (poses/ contract)
                        ▼
             ┌───────────────────────────────────────────┐
             │  photometric sliding-window BA (PRISM core) │
             │   • window of N recent frames               │
             │   • state: poses {T_i} + inverse depth {ρ}  │
             │   • residual: photometric (brightness)      │
             │   • priors: GPS / ARKit / D455 (gauge+scale)│
             └───────────────────────────────────────────┘
                        │  refined metric poses + inverse depth
                        ▼
             writes back into poses/ (sparse/0, depth/, meta/)
                        │
                        ▼
             LichtFeld trainer (CUDA, L4)  →  meshing
```

The concrete stage names, file interfaces, and gates are specified in
[`prism-vo-integration.md`](./prism-vo-integration.md); this doc fixes only the idea and its
boundaries.

### The joint optimization, sketched

State over a sliding window of the most recent frames:

- **Poses** `T_i ∈ SE(3)` for each frame `i` in the window.
- **Inverse depth** `ρ_p = 1/z_p` for a set of host-frame points `p` (per-pixel or on a
  gradient-selected subset).

Objective (conceptual, direct form):

```
minimize   Σ_i Σ_j Σ_p  w · ρ_photo( I_j( π( T_j · T_i⁻¹ · π⁻¹(x_p, ρ_p) ) ) − I_i(x_p) )
  {T}, {ρ}
         + λ_geo · geometric-depth-prior term      (from D455 / ARKit, in our version)
         + λ_anchor · pose/scale-prior term         (from GPS / ARKit, holds the gauge)
```

- `π` / `π⁻¹` are projection / back-projection; `I_i`, `I_j` are frame intensities.
- `ρ_photo` is a robust photometric cost (robustified against occlusion and lighting change).
- The **geometric-depth-prior** term is where PRISM-VO uses its plenoptic single-image depth;
  **we substitute D455/ARKit metric depth** carried by the contract's `depth/` +
  `meta/frames.json` affine `(a,b)`.
- The **anchor** term is the gauge/scale prior from GPS/ARKit — the thing that stops the
  direct solution from drifting off in scale or absolute pose.
- The window **slides**: as a new frame enters, the oldest marginalizes out, keeping cost
  bounded and the estimate temporally consistent (PRISM-VO's temporal multi-view constraint).

Inverse-depth is chosen deliberately: it keeps far points numerically stable (finite `ρ→0`
instead of `z→∞`), and it linearizes small-motion updates well — the regime a sliding window
lives in.

### The role split, stated plainly

- **Photometric BA does shape + relative pose.** It answers "given these frames, what small
  correction to each pose and each inverse depth makes the images agree pixel-for-pixel?"
- **The anchors do gauge + absolute scale.** GPS (`gps_sigma_m` weighting), ARKit, or D455
  answer "how big is all of this, and where is it in ENU?" This is exactly the substitution:
  PRISM-VO gets metric scale from plenoptics for free; we buy the same property with sensors
  we actually fly.

## Interfaces & contract touchpoints

This is a "what it is" doc, so it names touchpoints; the integration doc binds them.

- **Reads** from the `poses/` contract: coarse `sparse/0/{cameras,images,points3D}.bin`
  (initialization for the direct pass), `images/`, `depth/%04d.png` +
  `meta/frames.json` depth affine `(a,b)` (D455/ARKit geometric-depth prior term),
  `meta/geo.json` `scale_source` + `gps_sigma_m` + `enu_origin_llh` + `T_enu_from_model`
  (gauge/scale anchor).
- **Writes** back into the same contract: refined `sparse/0/images.bin` (poses), refined/
  densified `depth/%04d.png` + `conf/%04d.png`, and per-frame `pose_source` in
  `meta/frames.json` updated to reflect the photometric-BA refinement.
- **LichtFeld / Viewer:** none directly from this approach doc — the refined `poses/` is
  consumed by the trainer (LichtFeld CUDA on L4) exactly as any other front-end output.
  Downstream is `poses/` → train/mesh → a **stripped point-cloud / splat Viewer** with
  optional THERMAL recolor (`CONTRACT.md` glossary + viewer fence) — not the `:8797`
  engine console, FLOW rail, arachnid-flight, or `make_splat_sample.py` CDR bridge as the
  product surface. Stage wiring lives in [`prism-vo-integration.md`](./prism-vo-integration.md).
- **Reuse (named in CONTRACT, bound in integration doc):** the feature-SfM front-ends
  (`colmap-tuned` | `gsfm`) that provide the initialization, and the georef/verification
  scripts under `arachnid-ops/apps/engine/scripts/segment-align/`. Mention
  `make_splat_sample.py` only as prior-art fixture glue, not as the Viewer contract.

## Risks & open questions

- **Gauge/scale-drift risk — the central one.** The whole substitution rests on the anchors
  holding. If GPS is weak (`gps_sigma_m` large) and D455/ARKit depth is unavailable
  (`scale_source: none`), the photometric BA can slide in scale exactly as monocular VO
  does — the pathology PRISM-VO avoids via plenoptics and we avoid only if a metric anchor is
  present. Policy question for the integration doc: refuse/flag when `scale_source: none`
  rather than emit a silently unscaled result.
- **Brightness-constancy is fragile.** Auto-exposure, rolling shutter, HDR facades, sun glint
  on glass, and thermal cross-modality all break the direct residual. Needs photometric
  calibration / exposure compensation and robust cost; unquantified on our footage.
- **Initialization dependence.** Direct BA needs a reasonable starting pose; if feature SfM
  has already fragmented (the low-parallax trap), there may be no good init to polish. The
  ordering (SfM → photometric polish) assumes SfM at least produced a coarse model.
- **Convergence basin vs. window size / baseline.** Too wide a baseline in the window and the
  linearization/brightness-constancy assumptions fail; too narrow and there is no parallax to
  constrain depth. Window length is an open tuning parameter.
- **No reference code.** Code release is not mentioned, so this is a reimplementation from
  described mechanics; effort and fidelity are unproven. Compute lands on the L4 (CUDA);
  Metal is deferred.
- **Overlap with NSL-SLAM's depth path.** Both this and NSL-SLAM lean on D455/ARKit depth;
  the division of labor (depth-primary tracking vs. photometric pose polish) must be settled
  across the two integration docs so they compose rather than duplicate.

## Citations

- PRISM-VO — https://prism-vo.github.io (verified reference summary in `CONTRACT.md`,
  "Verified reference summaries," item 3, fetched 2026-08-24): photometric plenoptic bundle
  adjustment jointly optimizing poses + inverse depth in a sliding window; geometric depth
  from single plenoptic images + temporal multi-view constraints → drift-resilient, metric
  scale (solves monocular scale ambiguity), no complex init; we have no plenoptic camera →
  take photometric-BA + metric-anchoring, substitute GPS/ARKit/D455 as the scale anchor;
  code release not mentioned.
- `CONTRACT.md` — "The problem this whole project solves" (low-parallax trap ~4° vs 16°
  `init_min_tri_angle`; GPS/ENU 2.4–4.3 m); the `poses/` output contract
  (`sparse/0/*.bin`, `depth/%04d.png`, `conf/%04d.png`, `meta/geo.json`, `meta/frames.json`);
  glossary (Trainer = LichtFeld CUDA on L4; Front-end; Contract; **Viewer** = stripped
  point-cloud/splat + THERMAL toggle); "Existing ARACHNID assets to reuse"; **Viewer fence**
  (allow cloud/splat + THERMAL recolor; deny arachnid-flight / FLOW / `:8797` console /
  `make_splat_sample.py` as product UI).
- [`prism-vo-integration.md`](./prism-vo-integration.md) — companion doc: in-pipeline wiring,
  stage names, gauge held by GPS/ARKit priors, metric anchoring (this repo).
