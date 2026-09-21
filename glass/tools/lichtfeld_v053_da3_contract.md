# DA3 relative-Z bridge to installed LichtFeld v0.5.3

The authorized experiment is **explicit legacy Pearson**. SSI-depth was the main task's preferred current-fork mode, not a user requirement. The earlier `workspace/lichtfeld-test/orin32-da3-paired-20260908T225757Z-50df72/bridge-report.json` records the initial SSI audit; actual legacy execution is described below. No trainer/UI/reconstruction source was changed.

## Verified binary and command

`scanstation2`, Windows RTX 2080, driver 610.88, 8192 MiB. Executable: `C:\Splat\LichtFeld-Studio\bin\LichtFeld-Studio.exe`; actual version `LichtFeld Studio v0.5.3 (d8c50c6a)`; SHA256 `8825d3ae6149089b5bea307f74ec06848ee9572944046786f9a84dfee75e770e`.

Actual help advertises `--use-depth-loss --depth-loss-mode pearson --depth-loss-weight 2.0`, plus `adaptive-warped-l1`. `--depth-loss-type` and `--seed` are rejected. `--depth-loss-mode ssi-depth` warns and silently selects adaptive-warped-l1: never use an unknown mode or describe Pearson as SSI. Current local fork source is not evidence of remote binary capability. Other configured GPU endpoints were tried once with bounded connections and were unavailable; none was powered on or provisioned.

Source audit uses exact commit `d8c50c6a` in `/Users/ben/dev/arachnid-lichtfeld`: `src/core/argument_parser.cpp:287-289`; `src/training/trainer.cpp:159-176`.

## Producer contract and split

Original source: `/Users/ben/work/splat-glass-mockup/workspace/reconstruction/7a1bb7d3-f9f8-4a50-b36b-3714deef0362/dataset`.

Use source-pixel float32 **relative camera Z**, not disparity or metres. Preserve raw NPY, original uint16 affine PNG, producer settings and RGB SHA256. Confidence PNG is empirical rank, not probability: no confidence threshold was applied.

Holdouts follow COLMAP serialization order with `--test-every 8`: `0027.jpg`, `0031.jpg`, `0016.jpg`, `0008.jpg`. DA3 inference windows must never mix these with train RGB. Separate real offline DA3Small MPS runs completed for train28 (18.2438 seconds) and test4 (5.3859 seconds). All 35 RGB/COLMAP files remain hash-identical to baseline. This removes DA3 conditioning leakage; the original all-frame COLMAP geometry is not independently held out.

Split-safe root: `/Users/ben/work/splat-glass-mockup/workspace/lichtfeld-test/orin32-legacy-pearson-20260908T230235Z-4260ea`. `bridge.json` records every source/raw/staged-depth hash. `producer-results/train28` and `producer-results/test4` preserve priors. `sparse-orientation.json` compares raw DA3 Z with COLMAP camera Z at observed landmark pixels: all 32 correlations positive, minimum 0.89114.

## PNG layout, encoding and pixel domain

Explicit 8-bit grayscale PNG: `<staged-dataset>/depth/<RGB-stem>.png`, e.g. `depth/0001.png` for `images/0001.jpg`, native 1280x720. The installed decoder requests UINT8, then divides bytes by 255; affine metadata is ignored. Direct uint16 input silently loses precision and may invalidate low codes.

Bridge encoding per frame:

```text
q = 1 + round(254 * (Z - min_valid_Z) / (max_valid_Z - min_valid_Z))
q = 0 only for invalid pixels
trainer target = float32(q) / 255
```

This is explicit positive-affine quantization to 1..255, no clipping/confidence filtering. Exact raw scale/offset remain in the manifest. Every reopened PNG is mode L/uint8 and preserves all positive finite raw pixels; minimum code standard deviation 31.74456. No metric-depth claim.

SIMPLE_RADIAL requires `--undistort`. Runtime remaps both RGB and depth using the same camera (1280x720 -> 1277x718). Inputs must match before remapping. Bilinear sampling uses zero outside image bounds. Do not pre-undistort only one side.

Source: `src/io/pipelined_image_loader.cpp:1408-1496`; `src/io/nvcodec_image_loader.cpp:895-933,1015-1027`; `src/io/cuda/image_format_kernels.cu:11,118-127`.

## Actual loss and runtime proof

Rendered depth is camera Z accumulated as `sum(transmittance * alpha * Z)`, **without dividing by total alpha**. Pearson computes `weight * (1 - abs(correlation))`, fixed weight 2.0. Positive-affine target scaling is appropriate, but this loss also rewards reversed correlation. It is neither signed SSI-depth nor alpha-normalized expected Z.

The kernel requires finite values, target > 0, rendered alpha > 0.001, active count > 1, variances > 1e-12. Missing/mismatched depth can warn and continue, so a startup flag does not prove supervision.

Stock binary diagnostics were verified in real CUDA execution:

```bat
set LFS_DEPTH_LOSS_DIAG=1
set LFS_DEPTH_LOSS_DIAG_INTERVAL=1
```

Anchored `[DEPTH_LOSS] iter=... mode=pearson camera='...'` lines report signed correlation, loss, active count/fraction, target/rendered depth/alpha summaries and gradients. Success requires positive signed correlations, finite nonzero loss/gradients, all 28 training cameras covered, zero holdout use and no skip/shape/missing warnings. Gaussian body size/count/finite values are checked separately.

Source: `src/training/rasterization/fastgs/rasterization/include/kernels_forward.cuh:97-104,243-244,451-470`; `src/training/trainer.cpp:3348-3473`; `src/training/kernels/depth_loss.cu:14-18,70-94,145-191,217-254`.

## Actual attempts and limits

First 100-step depth smoke: `workspace/lichtfeld-test/orin32-legacy-pearson-20260908T230738Z-e69ac2`. Exit 0, 15,784 validated Gaussians, 1.452 seconds, all 28 train views covered, no holdout depth or loading warnings, minimum active fraction 0.711. But 13/100 samples across four views had negative correlation (minimum -0.121793). Report correctly says `needs_review`.

A separate RGB 1000-step warmup completed in 5.411 seconds with 22,137 validated Gaussians: `workspace/lichtfeld-test/orin32-rgb-20260908T231509Z-ec3b5d`. The new 100-step Pearson check initialized with its PLY passed all 28 training views. The final 6000-step continuation also passed all 6000 positive-correlation/nonzero-loss/gradient checks. The shared-warmup RGB control had slightly higher PSNR/SSIM; see `workspace/lichtfeld-test/orin32-legacy-pearson-20260908T230235Z-4260ea/COMPARISON.md`. Warmup plus continuation is limited to 7000 total steps. This resets optimizer/refinement/SH schedules and is a separate two-stage experiment, not the original uninterrupted baseline.

Headless Python optimization parameters lack an attached parameter manager; fallback changes defaults, not the active trainer. `--resume` overrides only dataset/output paths and retains checkpoint optimization settings. Neither is claimed to provide a verified depth-weight warmup.

No controlled global baseline seed: sampler uses `std::random_device`, MRNF uses clock-derived seeds, despite tensor default seed 42. Independent runs remain stochastic. Evaluation must state exact local iteration separately from warmup; never relabel an emitted 6000 as an emitted 7000 evaluation.

Main reported independent SuperSplat rendering of the baseline PLY with car/body/engine visible and no errors; this worker has not inspected that screenshot. This establishes neither depth improvement nor external geometry accuracy.

Reports retain baseline schema: `sourceDataset` ORIGINAL prepared dataset; `trainingDataset` private stage; actual exit/body validation; explicit legacy mode; paths relative to `artifacts/`; actual train/splat/evaluation paths. No fake `.done`.

Owned execution/audit tools: `lichtfeld_cuda_baseline.py`, `lichtfeld_legacy_pearson.py`, `lichtfeld_depth_bridge_audit.py`. Existing DA3 producer was invoked, never modified. RTX 2080 is retained for the forthcoming split-safe tank dataset; that baseline must be labeled RGB training with RGB-D-seeded initialization, with ARKit scale caveat.
