# Reconstruction worker research — verified 2026-09-08

Research cutoff: **2026-09-08 23:00 UTC**. Scope: primary-source verification and a proposed implementation/evaluation order. This document does not claim that the research backends have run on ARACHNID captures. It changes no application code, job dispatch, capture, or model.

**Recommendation:** retain LichtFeld-Studio as the Trainer and the existing `poses/` Contract. First compare calibrated sensor depth, Depth Anything, and an RGB-only control on an identified F-15 or tank capture. Evaluate COLMAP 4.2 as a separately pinned Front-end. Use the surface-reconstruction papers as independent experimental backends before attempting to combine their objectives inside LichtFeld. Keep THERMAL as calibrated appearance on the same geometry.

The priorities and acceptance criteria below are **ARACHNID engineering proposals**, not reported paper results. Read alongside the existing [worker integration handoff](/Users/ben/work/splatstudio-build/orin-drone/splatstudio/WORKER-V2-INTEGRATION.md), which remains the implementation context rather than a claim that every path is deployed.

## 1. Every supplied link resolved

| Supplied reference | Verified identity / destination | Evidence and current disposition |
|---|---|---|
| [PRISM-VO](https://prism-vo.github.io/) | PRISM-VO: Scale-Aware Visual Odometry Using Photometric Plenoptic Bundle Adjustment; [arXiv 2607.00176](https://arxiv.org/abs/2607.00176) | Authors' project page and paper. Project page explicitly says code is forthcoming. Specialized plenoptic input. |
| [arXiv 2607.24495](https://arxiv.org/abs/2607.24495) | NSL-SLAM: High-Fidelity Neural Structured-Light Depth for Practical SLAM and Reconstruction | Authors' [full paper](https://arxiv.org/html/2607.24495v1). No official implementation or weights located in the checked sources. |
| [t.co/JMEsD3sKci](https://t.co/JMEsD3sKci) | **Glob3R**, redirected to [authors' project page](https://junyuandeng.github.io/Glob3r/); [paper 2607.09225](https://arxiv.org/abs/2607.09225) | HTTP redirect followed successfully. [Official repository](https://github.com/aigc3d/Glob3R) currently contains only its README. |
| [GaussianWrapping repository](https://github.com/diego1401/GaussianWrapping) | From Blobs to Spokes: High-Fidelity Surface Reconstruction via Oriented Gaussians; [paper 2604.07337](https://arxiv.org/abs/2604.07337) | Released training, extraction, and texture code. Mixed license files need scope clarification. |
| [t.co/Q0Ys6JjnIR](https://t.co/Q0Ys6JjnIR) | **CoMe**, redirected to [r4dl/CoMe](https://github.com/r4dl/CoMe); [paper 2603.24725](https://arxiv.org/abs/2603.24725) | HTTP redirect followed successfully. Released implementation, research-only usage restriction. |
| [zhenjun_zhao / 2090095689292529993](https://x.com/zhenjun_zhao/status/2090095689292529993?s=42) | **3DGART**, 3D Gaussian Accelerated Ray Tracing: Fast training through particle-based backward propagation | X's [syndication payload](https://cdn.syndication.twimg.com/tweet-result?id=2090095689292529993&lang=en&token=0) contains an expanded URL to [arXiv 2608.17298](https://arxiv.org/abs/2608.17298). No official implementation located. |
| [vincieye / 2090589775061262343](https://x.com/vincieye/status/2090589775061262343?s=42) | **CoMVS-GS**, Collaborative Multi-View Stereo and 3D Gaussian Splatting for Surface Reconstruction | X's [syndication payload](https://cdn.syndication.twimg.com/tweet-result?id=2090589775061262343&lang=en&token=0) expands the paper link to [arXiv 2608.18413v1](https://arxiv.org/abs/2608.18413v1). No official implementation located. |
| [radiancefields / 2094801813350301912](https://x.com/radiancefields/status/2094801813350301912?s=42) | **COLMAP 4.2.0** release announcement | X's [syndication payload](https://cdn.syndication.twimg.com/tweet-result?id=2094801813350301912&lang=en&token=0) names COLMAP 4.2, LoMa, AMD acceleration, and its browser viewer. Independently verified against [official release notes](https://github.com/colmap/colmap/releases/tag/4.2.0). |
| [alacritic_super / 2091428232474075274](https://x.com/alacritic_super/status/2091428232474075274?s=42) | **Ultralytics YOLO Depth**, now documented as YOLO26 depth models | X's [syndication payload](https://cdn.syndication.twimg.com/tweet-result?id=2091428232474075274&lang=en&token=0) names the product. Its long-post body is truncated and contains no expanded project URL. Identity is corroborated by [official task documentation](https://docs.ultralytics.com/tasks/depth) and released code/assets. |

Direct X pages returned 403. X's own syndication service returned the matching post IDs and authors, which was sufficient to resolve identity without relying on reposts or guessing. The two t.co destinations were established by HTTP redirects, not inferred from the older glossary. **No supplied link remains unidentified.** A missing code release is a separate unresolved issue.

## 2. What is actually available

Repository commits are observation pins, not promises that the current host can execute them. Paper distribution licenses do not establish a software license.

| Reference | Release / pin verified | Input → output; hardware evidence | License evidence / limitation |
|---|---|---|---|
| PRISM-VO | Paper v1; authors' page still says code forthcoming | Focused-plenoptic sequence → metric poses and sparse geometry. No runnable hardware profile verified. | No released implementation license verified; arXiv paper uses its non-exclusive distribution license. |
| NSL-SLAM | Paper v1; no linked official code/weights found | Calibrated patterned IR observations + synchronized RGB → depth, trajectory, online Gaussian map, final depth reprojection. Paper evaluates RTX 4090/TensorRT at 848×480. | Paper CC BY-NC-SA 4.0; implementation license unknown. |
| Glob3R | [README-only tree](https://github.com/aigc3d/Glob3R/tree/f3e772cf1e40b85517dd05ba9b7022a3778fe5ba), `f3e772cf…` | Ordered images or retrieval pseudo-sequences → globally refined poses and dense geometry. Paper describes GPU inference/optimization; deployment requirement not verified. | No repository license file, inference code, or evaluation script in the pinned tree. |
| GaussianWrapping | [Code pin](https://github.com/diego1401/GaussianWrapping/tree/11e3b6fb5ca6f0a54e2b5587a09693488f3655af), `11e3b6fb…` | COLMAP images/model → trained Gaussians and textured mesh. README provides CUDA 12.1/11.8 setup and custom rasterizers. | Root [LICENSE.md](https://github.com/diego1401/GaussianWrapping/blob/11e3b6fb5ca6f0a54e2b5587a09693488f3655af/LICENSE.md) is the Inria/MPII research license; nested [gaussian_wrapping/LICENSE](https://github.com/diego1401/GaussianWrapping/blob/11e3b6fb5ca6f0a54e2b5587a09693488f3655af/gaussian_wrapping/LICENSE) says Apache 2.0. Treat component scope and inherited kernels as unresolved for production bundling. |
| CoMe | [Code pin](https://github.com/r4dl/CoMe/tree/caf62f6402dd82a301f7aa9d43350209f7309911), `caf62f64…` | Posed image dataset → confidence-trained Gaussians and FMT/TSDF meshes. Ubuntu 22.04, PyTorch ≥2.1, CUDA 12.1 tested by authors. | [NOTICE](https://github.com/r4dl/CoMe/blob/caf62f6402dd82a301f7aa9d43350209f7309911/NOTICE.md) explicitly retains research-only restrictions. Some components have separate permissive licenses. |
| 3DGART | [Paper v1](https://arxiv.org/html/2608.17298v1); official code not located | Posed images → optimized ray-traced Gaussian scene. Reported experiments use RTX 4090; CUDA primitive-wise backward pass trades memory for speed. No export CLI verified. | Paper CC BY 4.0; software and kernel license unknown. |
| CoMVS-GS | [Paper v1](https://arxiv.org/html/2608.18413v1); official code not located | Calibrated multi-view images/MVS evidence → planar Gaussians and Delaunay graph-cut surface. Paper uses RTX 4090D and OpenMVS 2.3.0 CUDA depth estimation. | Paper CC BY 4.0; implementation license unknown. |
| COLMAP | [4.2.0](https://github.com/colmap/colmap/releases/tag/4.2.0), published **2026-09-01**, commit [be5e2916…](https://github.com/colmap/colmap/tree/be5e29168d4aff238409d60424812df66aac919f) | Images/rig calibration → sparse models, optional dense reconstruction, local browser inspection. CPU and feature-specific ONNX/CoreML/CUDA/HIP paths. | [BSD license for COLMAP itself](https://github.com/colmap/colmap/blob/4.2.0/COPYING.txt); dependencies and learned weights remain separately licensed. |
| YOLO Depth | [Ultralytics code pin](https://github.com/ultralytics/ultralytics/tree/1ba77f668344711bf1c8859fe318ce2cda81757d), `1ba77f66…`; [v8.4.0 assets](https://github.com/ultralytics/assets/releases/tag/v8.4.0) include depth PT and ONNX weights | RGB image → aligned float depth tensor; CPU ONNX and T4 TensorRT latency reported. No ARACHNID/Orin deployment measurement in this research pass. | Code [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/1ba77f668344711bf1c8859fe318ce2cda81757d/LICENSE); publisher offers [Enterprise licensing](https://www.ultralytics.com/license). Record the chosen distribution basis for code and weights. |

For NSL-SLAM, CoMVS-GS, and 3DGART, the abstract/full paper and exact-name GitHub repository searches did not locate an official release. This is a bounded discovery result, not proof that no unpublished or differently named implementation exists. Glob3R's README-only state and PRISM-VO's release notice are stronger direct evidence.

## 3. What each reference contributes

### PRISM-VO — sliding-window refinement, with a sensor constraint

**Verified:** it jointly refines pose and inverse depth using photometric plenoptic bundle adjustment. Its scale comes from the focused-plenoptic imaging model and intra-image geometry; ordinary RGB sequences do not provide that same measurement. [Paper](https://arxiv.org/abs/2607.00176), [project](https://prism-vo.github.io/).

**Proposed application:** add an optional Front-end window refinement after initial COLMAP or validated recorded poses. Use our actual camera projection, synchronized RGB, reliable sensor-depth anchors, and robust photometric residuals. GPS/ARKit/D455 can constrain scale only according to their measured uncertainty. Name this an ARACHNID refinement inspired by PRISM, not a PRISM implementation or inherited scale guarantee.

**Gate:** the refined window must preserve registration and scale evidence while reducing held-out reprojection/depth disagreement. Reject windows with inadequate parallax, texture, or usable depth. This belongs before the Trainer; it does not demonstrate pose refinement inside LichtFeld.

### NSL-SLAM — calibrated depth first, visual constraints when geometry degenerates

**Verified:** frozen **Depth Anything v2 features are inserted into iterative structured-light disparity decoding**. Input includes left patterned IR and right IR or a known projector pattern, with calibration. It is not an RGB depth-completion wrapper. The reported 35% depth-RMSE reduction is against NSL on Replica-SL. The 20.9 FPS full-system result is on RTX 4090; real trajectory comparisons use T265 as a reference, not ground truth. [Abstract](https://arxiv.org/abs/2607.24495), [paper §§3–4](https://arxiv.org/html/2607.24495v1).

**Proposed application:** reuse the system principle now: registered metric depth drives geometric alignment, sparse RGB correspondences stabilize large planes and weak geometry, then a windowed backend corrects drift. Full neural IR decoding must wait for an implementation and a bag containing the requisite IR topics/calibration. Check each bag; D455 hardware does not imply its recorder saved IR. Thermal is a different spectrum/camera and is not the missing stereo IR observation.

**Gate:** compare tracked trajectories and surfaces using identical input depth before crediting the tracking method. Report raw depth error separately from downstream alignment gains. Depth Anything RGB inference alone is an alternative depth producer, not an NSL-SLAM reproduction.

### Glob3R — global constraints instead of concatenated predicted chunks

**Verified:** a frozen Pi3X backbone is augmented with a trained matching head; predicted warps become multi-view tracks and globally optimized poses. The paper's matching head is learned, so substituting RoMa v2 plus an SfM solver is an inspired implementation, not an exact reproduction. The paper discusses training that head on 16 H20 GPUs; this is **training cost**, not an established inference requirement. [Abstract](https://arxiv.org/abs/2607.09225), [paper appendix C](https://arxiv.org/html/2607.09225v1).

**Proposed application:** add a `gsfm` experiment when long or low-parallax clips fragment: overlapping keyframes, cross-window tracks, loop associations, global averaging, final BA. Every engine still emits the same Contract. Current official code is not yet an executable dependency. [Pinned README](https://github.com/aigc3d/Glob3R/blob/f3e772cf1e40b85517dd05ba9b7022a3778fe5ba/README.md).

**Gate:** measure connected components, registered fraction, loop/scale drift and identical-view rendering against tuned COLMAP. A lower learned depth loss alone does not establish better poses.

### GaussianWrapping — explicit surface reconstruction and a thin-structure experiment

**Verified:** the released pipeline trains, extracts an occupancy surface, and refines texture. The alternatives are its median-depth rasterizer and RaDeGS; PAM refines candidates from an existing mesh toward the occupancy surface before Delaunay meshing. [README](https://github.com/diego1401/GaussianWrapping/blob/11e3b6fb5ca6f0a54e2b5587a09693488f3655af/README.md).

The supplied launch script passes an isosurface offset of **0.0**; in the exact-computation branch the threshold is `0.5 + offset`. The lower-level extractor also has an automatic-threshold sentinel, so invoking it directly is not equivalent to the launch script. Pin the actual arguments. [Launch script](https://github.com/diego1401/GaussianWrapping/blob/11e3b6fb5ca6f0a54e2b5587a09693488f3655af/gaussian_wrapping/scripts/train_and_extract_gw_ours.py), [extractor](https://github.com/diego1401/GaussianWrapping/blob/11e3b6fb5ca6f0a54e2b5587a09693488f3655af/gaussian_wrapping/pivot_based_mesh_extraction.py).

**Proposed application:** research branch for F-15 edges, rails, and other thin structures, compared with sensor TSDF. Its [PLY loader](https://github.com/diego1401/GaussianWrapping/blob/11e3b6fb5ca6f0a54e2b5587a09693488f3655af/gaussian_wrapping/scene/gaussian_model.py#L999) supports optional learned occupancy/filter attributes. Reading a generic LichtFeld PLY is not proof that it has the surface properties produced by this method's training. First run the released complete pipeline; separately test import/refinement compatibility.

**Gate:** measured surface distance, thin-feature completeness, edge sharpness, and false closures. Watertightness can conceal an unobserved opening; report evidence coverage alongside topology.

### CoMe — confidence learned from rendering, with configuration that matters

**Verified:** CoMe balances geometric and photometric optimization through learned rendering confidence, then extracts meshes using FMT or TSDF. It is not simply consuming our sensor `conf/` maps. [Paper](https://arxiv.org/abs/2603.24725), [repository](https://github.com/r4dl/CoMe).

At the pinned code, color confidence defaults **off**; color-variance and normal-variance weights default **0.0**, with activation iterations at **15,000**. The TNT preset explicitly enables confidence at iteration 500 and uses variance weights 0.5 and 0.005. A vanilla 7,000-step command would miss the method's later regularizers. [Arguments](https://github.com/r4dl/CoMe/blob/caf62f6402dd82a301f7aa9d43350209f7309911/arguments/__init__.py#L222), [TNT preset](https://github.com/r4dl/CoMe/blob/caf62f6402dd82a301f7aa9d43350209f7309911/scripts/run_tnt.py), [training implementation](https://github.com/r4dl/CoMe/blob/caf62f6402dd82a301f7aa9d43350209f7309911/train.py#L203).

**Proposed application:** benchmark the released research pipeline as a surface-quality branch, then decide whether its confidence objective merits implementation in the Trainer. The extractor expects a model directory and iteration; the PLY model may carry extra confidence/filter state. Do not present a generic splat conversion as equivalent CoMe training. [Extractor](https://github.com/r4dl/CoMe/blob/caf62f6402dd82a301f7aa9d43350209f7309911/extract_mesh_tets.py#L166), [model loader](https://github.com/r4dl/CoMe/blob/caf62f6402dd82a301f7aa9d43350209f7309911/scene/gaussian_model.py#L601).

**Gate:** confidence versus actual held-out error must be evaluated. A smooth reflective tank patch can be confidently wrong; measure accuracy and completeness separately. Production inclusion remains subject to its explicit research-only license.

### 3DGART — a later Trainer performance experiment

**Verified:** primitive-centric gradient accumulation reduces backward-pass contention for Gaussian ray tracing. The paper reports roughly 3–3.5× raw speedup over its pixel-based control and roughly 4× against 3DGRT on Mip-NeRF 360. These are not comparisons with our deployed LichtFeld build. [Abstract](https://arxiv.org/abs/2608.17298).

The method retains perspective projection bounds and explicitly excludes extreme wide-angle/nonlinear cameras such as fisheye in its current formulation. Extra buffers increase VRAM consumption with resolution and primitive count. [Paper §§5–6](https://arxiv.org/html/2608.17298v1).

**Proposed application:** keep this behind the reconstruction-quality work. Revisit when released code, license, and a reproducible build exist and profiling shows Trainer time dominates. A new ray tracer would need depth-loss derivatives and RGB/thermal/export parity; it will not repair bad poses or camera/depth registration.

**Gate:** same scene, images, seed/budget and quality targets; measure training time including loading/export, maximum VRAM, and actual exported rendering. Do not promise the paper's speed factor on L4, RTX 2080, or Orin.

### CoMVS-GS — geometry-supported initialization and a bounded feedback loop

**Verified:** it initializes flattened, normal-aligned Gaussians from dense MVS, feeds rendered depth/normals back into PatchMatch, and uses refined depths to supervise subsequent optimization. It extracts a Delaunay graph-cut surface instead of TSDF. [Abstract](https://arxiv.org/abs/2608.18413v1).

The experiment uses OpenMVS 2.3.0 CUDA at iterations 3k/6k/9k/12k/15k within a 30k run. Reflection/transparency and extra PatchMatch cost remain stated limitations. No official code link was found in the paper. [Paper §4–5](https://arxiv.org/html/2608.18413v1).

**Proposed application:** first test dense MVS initialization alone, then fixed MVS depth supervision, then one bounded render→PatchMatch→train update. Keep calibration, poses and evaluation views fixed across these ablations. Full feedback needs Trainer exports of registered depth/normals and a verified resume path; it is not supplied by a one-shot post-training mesh command.

**Gate:** validate updated depths against independent sensor pixels/views before feeding them back. Self-consistency between two mutually supervising systems is not independent evidence. Exclude moving objects and report specular-region failure.

### COLMAP 4.2 — the first concrete Front-end upgrade candidate

**Verified:** the September 1 release adds LoMa via ONNX, a local browser sparse-model viewer, HIP PatchMatch on supported AMD GPUs, improved rig pairing, nanosecond timestamp utilities, and cooperative cancellation. CoreML is an optional ONNX provider on macOS. It also changes global mapping to return multiple connected models by default. [Release notes](https://github.com/colmap/colmap/releases/tag/4.2.0).

**Proposed application:** build a parallel version profile and compare SIFT/LoMa plus incremental/global mapping on the same selected MCAP frames. Retain tuned 4.1.1 until parity passes. Explicitly choose and gate a connected component; never hand Trainer autodiscovery multiple arbitrary models. Check option-name changes against the new CLI and reopen exported binaries through the downstream checker.

**Gate:** registered fraction, reprojection error, independent scale checks, components and wall time. Test cancellation and rig extrinsics. The bundled browser viewer inspects sparse reconstruction; it does not replace the existing Gaussian splat Viewer. HIP PatchMatch support does not make LichtFeld an AMD build.

### YOLO Depth — an alternative producer, not calibrated range by assertion

**Verified:** released YOLO26 depth weights and prediction code exist. The predictor restores depth maps to input-image resolution. The task documentation describes a log-depth head with separate calibration and reports accuracy after alignment/TTA; reported inference latency excludes preprocessing/postprocessing. [Depth task](https://docs.ultralytics.com/tasks/depth), [predictor](https://github.com/ultralytics/ultralytics/blob/1ba77f668344711bf1c8859fe318ce2cda81757d/ultralytics/models/yolo/depth/predict.py).

The pinned calibration implementation stores `cal_a`/`cal_b` for a log-space transform. Its current automatic selection compares identity against **scale-only**, rejecting a free log-slope candidate because of observed generalization problems. It scores held-out **unaligned** depth. This is more specific than the broad two-parameter description in the task page. [Calibration code](https://github.com/ultralytics/ultralytics/blob/1ba77f668344711bf1c8859fe318ce2cda81757d/ultralytics/models/yolo/depth/calibrate.py#L63).

**Proposed application:** add an optional model-registry producer after the active Depth Anything test. Benchmark Nano for preview latency and a larger model only if needed. Test uncalibrated and independently calibrated outputs separately. Do not reuse CrackSeg masks/classes or treat a dense predicted image as unit confidence.

**Gate:** held-out raw metre error, bias by range/material, temporal drift, valid coverage and total latency. A benchmark using per-image ground-truth alignment cannot establish absolute scale on the F-15/tank. Store nonlinear model calibration separately; it must not silently redefine the Contract's per-frame linear `(a,b)`.

Release asset evidence: `yolo26n-depth.pt`, 12,998,295 bytes, published SHA256 `befed1b8561d8b2eaa66274b070cdfc9c44853bda6d6d62a04759f9383af74e9`; [release asset](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-depth.pt), [publisher metadata](https://api.github.com/repos/ultralytics/assets/releases/tags/v8.4.0). Metadata was read; weights were not downloaded or executed in this research pass.

## 4. Relationships, exclusions, and revised assumptions

| Tempting combination / claim | Decision supported by this review |
|---|---|
| “Depth Anything gives us NSL-SLAM.” | No. NSL injects DAv2 features into calibrated IR decoding. DA3 RGB inference is a distinct producer. |
| “All monocular depth models share one numeric output.” | No. DA3's main relative-depth models, DA3 metric variants, DAv2 disparity, and YOLO's calibrated log-depth behavior need explicit adapters. DA3 documents a focal-length conversion for its metric-large model. [DA3 upstream README](https://github.com/ByteDance-Seed/Depth-Anything-3). |
| “PRISM makes ordinary RGB metric.” | No plenoptic capture means no plenoptic scale observation. Use real metric anchors and report their uncertainty. |
| “Glob3R is already downloadable.” | The linked official tree has a README only. Released substitute components do not constitute the paper's trained matching head. |
| “CoMe and CoMVS-GS are the same method.” | Different mechanisms: rendering-confidence regularization versus MVS initialization and PatchMatch feedback. Evaluate separately before a combined experiment. |
| “GaussianWrapping, CoMe, and CoMVS can all be simple PLY converters.” | Their evidence depends on specialized training/geometry. File readability is not algorithmic parity. |
| “Watertight means geometrically correct.” | Unseen cavities/openings can be filled. Measure support and false closure explicitly. |
| “3DGART will make the existing Trainer four times faster.” | The comparison is with different ray-tracing controls; no current LichtFeld speedup demonstrated. |
| “COLMAP's new viewer is our splat viewer.” | It inspects sparse models. Keep it as a diagnostic reference and validate the actual Gaussian Viewer separately. |
| “THERMAL fixes the RGB reconstruction.” | None of these nine references supplies our RGB↔thermal calibration or radiometric validation. Preserve thermal as appearance until an independent fusion experiment proves more. |

The DA3 README lists Small/Base model weights as Apache 2.0 and distinguishes its relative-depth and metric families. Choose an exact checkpoint/revision; the product name alone does not define units or permitted distribution. [Model table and metric conversion](https://github.com/ByteDance-Seed/Depth-Anything-3#-model-zoo).

## 5. Proposed worker shape

This is an incremental plan around the existing Contract, not a replacement schema.

```mermaid
flowchart LR
  S[Real S3 or local MCAP] --> I[Decode and synchronize topics]
  I --> W[Weave collector preserves original topics]
  I --> C[RGB and camera calibration]
  I --> D[Recorded depth and calibration]
  I --> T[Thermal and rig calibration]
  C --> P[Validated poses or COLMAP Front-end]
  C --> A[Selectable learned depth producer]
  D --> V[Depth registration and validation]
  A --> V
  P --> R[Optional pose and depth refinement]
  V --> R
  R --> K[poses/ Contract]
  K --> L[LichtFeld Trainer]
  K --> B[Sensor TSDF baseline]
  L --> Q[Export and quality checks]
  Q --> M[Experimental mesh backend]
  Q --> H[Thermal appearance projection]
  T --> H
  B --> O[Validated artifact package]
  M --> O
  H --> O
  O --> U[Existing splat and mesh Viewer]
```

**Boundary rules for implementation:**

- Keep original MCAP payloads, schemas, channel identity and nanosecond timestamps. Derived poses/depth belong in explicitly identified outputs; the weave collector can include them with provenance. Duplicate timestamps require stable source-record identity, not “first match.”
- Camera Z versus ray distance, metres versus raw depth codes, distortion, crops and resolution must be explicit at every adapter. Validate registered depth in the same RGB pixel coordinates consumed by Trainer.
- Write research predictions outside canonical `depth/` until their units/affine and validity satisfy the Contract. Retain float outputs and calibration provenance for audit. Learned relative depth must not be labeled metric just to satisfy a filename convention.
- Preserve `scale_source: gps|arkit|d455|none`, `T_enu_from_model`, `enu_origin_llh`, and the existing per-frame `(a,b)` semantics. A learned prior is not a new unverified metric source. Any future schema extension needs a separate versioned contract decision.
- Keep uncertainty types separate: sensor validity, learned-depth score, geometric visibility, and CoMe rendering confidence are different quantities. Do not fabricate `conf/` from the mere existence of a prediction.
- Probe the deployed Trainer's help/build/export support. The tested Windows v0.5.3 exposes different depth-loss modes from the newer source fork. An inference completed successfully is not evidence that that build loaded and used the resulting depth maps.
- Use a fresh staging directory and the canonical gate/install mechanic. A rejected experiment leaves the previous good artifact intact. Persist execution exit state, provenance and evaluated iteration; never infer training success from a `.ply` filename alone.

## 6. F-15 / tank review and experiment sequence

**Current verified starting point:** the local [Orin RGB baseline report](/Users/ben/work/splat-glass-mockup/workspace/lichtfeld-test/orin32-rgb-20260908T224259Z-949639/REPORT.md) records a real 7,000-step RTX 2080 run: 162,339 Gaussians, 53.163 s, PSNR 22.133205 / SSIM 0.713576 on four held-out views. It is relative scale and RGB-only. Its report explicitly says the transferred PLY was validated but not independently rendered in the mockup. This is a baseline from another task, **not an F-15/tank result**. No F-15 or tank MCAP was fetched or trained by this research-only pass.

1. **Identify a genuinely usable capture.** Resolve the S3 object by take/capture metadata, inspect representative frames, and verify that it is the intended F-15 or tank. Record immutable object identity/hash, topics, sensor models, clocks, calibration and motion. A filename or prior visual success does not prove correct depth alignment or poses.
2. **Reopen and inspect every selected topic.** Preserve native nanoseconds; inventory RGB, depth, CameraInfo, pose, IMU and thermal. Check valid pose translations/rotations and source conventions. Select a coherent camera stream; combining two cameras as one calibration is not a valid shortcut.
3. **Freeze the evaluation dataset.** Make one frame/camera manifest and train/evaluation split. Include view separation and a held-out temporal block where coverage permits, not only adjacent-frame interpolation. Keep preprocessing and poses identical for the depth A/B tests. Use separate calibration frames/pixels from scoring frames/pixels.
4. **Render a bounded RGB baseline in the existing Viewer.** Reuse valid recorded poses when verified; recover with COLMAP when necessary. First check a short run and actual exported Gaussian rendering; increase the budget only after that path works. Save orbit video/screenshots, camera matches, parsing/renderer errors, and the evaluated iteration.
5. **Run depth branches independently.** A: RGB only. B: registered sensor depth. C: Depth Anything. D: sensor-supported Depth Anything where the calibration holds. E later: YOLO depth with frozen independent calibration. Record depth-loader/accepted-anchor coverage in addition to inference success.
6. **Test pose improvements separately.** Compare current tuned COLMAP versus 4.2 SIFT/LoMa and optional depth-assisted/window refinement. For each pose variant, train the same RGB baseline. This distinguishes a pose benefit from a depth-loss benefit.
7. **Compare surfaces.** Sensor TSDF remains a reference branch, not ground truth. Compare complete GaussianWrapping and CoMe research runs using documented presets and adequate iteration budgets. CoMVS-inspired static MVS initialization comes before iterative feedback. Obtain independent geometry measurements where available.
8. **Add calibrated THERMAL and review export parity.** Project thermal appearance with per-rig intrinsics/extrinsics, timestamps and occlusion checks. RGB↔THERMAL must preserve geometry. JPEG pseudo-color without radiometric metadata cannot support temperature claims. Only after quality checks register the package as the current good result.

For an F-15 capture, preselect visible thin edges/openings and broad surfaces as evaluation regions. For a tank capture, preselect curved/planar surfaces, reflective patches and any visible fittings. These are proposed tests contingent on what the actual frames contain, not assertions about an unseen capture.

## 7. Measurable acceptance gates

These gates are proposed experiment requirements. Existing calibrated stage thresholds remain authoritative; numerical production thresholds must be set before scoring a candidate.

| Stage | Evidence to persist | Promotion rule |
|---|---|---|
| Capture / weave | Object identity, channel counts, native clocks, schemas, camera assignments, payload hashes and reopened output | No fabricated topics, lost selected messages, mislabeled camera stream, or timestamp coercion. Declare intentionally filtered ranges. |
| Synchronization / registration | Pairing deltas and rejects, transform/crop provenance, calibration reprojections, sensor depth unit | Per-sensor tolerance is explicit and based on capture timing. Unknown extrinsics or contradictory pixel grids block metric comparison/supervision. |
| Poses | Registered/selected counts, components, reprojection distribution, scale/loop residuals, per-frame source | Explicitly selected coherent model; no silent largest-model autodiscovery. Keep current thresholds until calibrated replacements are justified. |
| Depth | Per-frame and whole-capture valid fraction, zeros, saturation, nonfinite values, range quantiles; calibrated and unaligned errors on held-out evidence | No conformance-only pass. Exclude invalid/far-clipped values; preserve unsupported pixels as invalid. A fitted scale score is labeled as fitted and not reused as an absolute-accuracy claim. |
| Trainer | Actual binary/hash, argv, input hashes, seed, exit status, completed iteration, accepted depth supervision, complete PLY validation | A prepared/config-only run never becomes trained. One final Gaussian count does not prove a trajectory-wide monotone-growth gate. |
| Appearance | Same evaluation views, PSNR/SSIM/LPIPS, frame comparisons, performance and failures | Use paired comparisons against the same-capture RGB control. Predeclare tolerable render regression when trading appearance for geometry. |
| Geometry | Independent surface distance/completeness, plane or cylinder residuals where suitable, thin-feature retention, false closure, evidence coverage | Improvement must persist on held-out evidence; agreement with depth used for training is reported separately. Repeat finalists with multiple seeds. |
| Thermal | Calibration/time residuals, visibility/coverage, masked unsupported geometry, geometry identity across toggle | No invented temperature or geometry change disguised as recoloring. |
| Viewer / install | Open actual splat and mesh, camera framing, RGB/THERMAL toggle, memory/latency, cancel/restart behavior | A real artifact renders correctly; failed/cancelled jobs cannot replace the last good artifact. |

Do not use a universal F-score tolerance borrowed from another dataset as an inspection accuracy target. Choose the distance threshold from measured reference accuracy and the asset's intended use. Report both accuracy and completeness: removing difficult geometry can improve one while making the result less useful.

## 8. Implementation order and unresolved work

| Order | Work item | Why / completion evidence |
|---|---|---|
| 0 | Finish the active DA3 and Orin test, then identify F-15/tank input and render its RGB baseline | Establish real inputs, camera/units and the functioning Viewer before assigning quality improvements to research methods. |
| 1 | Add a versioned COLMAP 4.2 adapter and compare with current Front-end | Released code; direct relevance to rig pairing, learned matching, component handling and cancellation. |
| 2 | Complete sensor-depth registration and depth-provider A/B harness | Makes DA3/YOLO/sensor comparisons and any downstream mesh claims meaningful. |
| 3 | Add YOLO depth as an optional producer with separate model calibration metadata | Released code/assets; evaluate actual speed and unaligned geometry on our hardware. Preserve existing segmentation models. |
| 4 | Benchmark GaussianWrapping and CoMe in isolated research environments | Released surface code; prove gains before attempting a Trainer port or production bundle. Resolve license scope first for product inclusion. |
| 5 | Prototype independently gated RGB-D window refinement and MVS initialization | Practical ideas from PRISM/NSL/Glob3R/CoMVS without misrepresenting unavailable implementations. |
| 6 | Evaluate bounded PatchMatch feedback and learned confidence inside a Trainer branch | Needs depth/normal exports, safe resume, derivatives and ablations. Avoid changing multiple objectives at once. |
| 7 | Reassess 3DGART after code release and profiling | Lowest immediate relevance to current pose/depth quality; requires a separate runtime and export parity evaluation. |

Open evidence gaps: official NSL-SLAM/CoMVS-GS/3DGART code and weights; PRISM-VO/Glob3R code releases; GaussianWrapping component license scope; raw IR availability in the chosen bag; camera/depth/thermal registration; real F-15/tank results; actual paired-depth loading on the deployed LichtFeld version; commercial deployment basis for research-restricted components. These gaps are named explicitly so the UI cannot turn them into apparently supported choices.

Research deliverable complete: all nine references identified, primary papers/code checked, release and license distinctions recorded, concrete experiments and gates proposed. Execution of the F-15/tank and new backends remains work for the main pipeline task.
