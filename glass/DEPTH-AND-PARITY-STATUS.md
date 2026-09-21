# Studio depth and Apple GPU training — 2026-09-20

## What is working

- Previewing a model now captures the selected frame ordinal and clock before clearing the old result. Opening a saved result seeks a frame actually processed by that model. Capture/topic identity and duplicate timestamps remain checked.
- `Tank bag · depth review` contains a real S3 iPad bag with 105 Depth Anything Small outputs, generated on MPS. PRE/POST were checked at frames 13 and 15. The full-topic job is `ed09fa93-28c7-4edf-9826-bdbcd27b6a16`; its output is a verified MCAP, with the original recorder clocks.
- `Tank — local LichtFeld` also has its existing Depth Anything node refreshed over all 64 tank frames. Both workspaces are saved. Historic jobs whose capture bytes changed remain invalid; rerunning creates a new result.
- Native Apple training now accepts source-audited camera-z metric sensor depth. The tank exporter verifies original bag, calibration, image/pose/model hashes, recorder time, colour registration and pixel units. Relative Depth Anything predictions are not relabelled as metres.
- The original eight-camera holdout split is preserved. Earlier local runs used a different 32-camera split; those were not independent holdouts from the CUDA seed.

## Use it

Open `http://127.0.0.1:8798/`.

For Depth Anything: open the saved `Tank bag · depth review` workspace. Use **Run topic**, **View PRE / POST**, and the shared frame scrubber on the Depth Anything node. **Add to WEAVE** makes the model result available as a collector input. It retains its own output topic and representation.

For metric enhancement: open `Tank — local LichtFeld`, select **View splats** on `tank-256.mcap`, then **This Mac · Apple GPU (experimental)**. **Use recorded metric depth** is enabled for the audited dataset. Select a weight, enable experimental training and run. Unsupported captures show the missing qualification rather than guessing sensor alignment.

The verified depth-training job is `apple-99917d5c-aee8-4f5f-9422-4b8936e0f32d`. It produced a 500,000-Gaussian PLY; the actual viewer was opened and the tank renders upright. Its report and PLY remain available through the job links.

## Measured comparison

Two matched Apple runs: same prepared dataset, 248 training / eight original held-out cameras, same 500,000-Gaussian CUDA-trained seed, RNG seed 1, 100 steps, L1/SSIM objective. The RGB control uses zero depth weight but evaluates the same depth targets.

| Mean held-out metric | RGB only | RGB + recorded depth (weight 0.1) |
|---|---:|---:|
| PSNR | 15.4226 dB | 15.3082 dB |
| SSIM | 0.44919 | 0.44921 |
| Camera-z RMSE | 3.3850 m | 3.1053 m |
| Valid rendered surface coverage | 100% | 100% |
| Native time | 27.42 s | 36.49 s |

Mean depth RMSE is 8.26% lower; PSNR is 0.1144 dB lower. Absolute depth errors remain large and vary across views. This demonstrates an operational supervision path and a measured tradeoff, not generally accurate geometry, independent metric accuracy, reconstruction from scratch or CUDA training parity.

Evidence: `workspace/depth-repair-evidence/matched-depth-comparison.json`, `tank-rgb-control100/report.json`, `tank-depth-control100/report.json`, `studio-depth100-job.json` and `tank-sensor/manifest.json`.

## CUDA parity state

**Full CUDA training-feature parity is not complete.** The uint8 L1 target path now matches all 513 pinned CUDA gradient values exactly. The native program still advertises its actual supported features and refuses unsupported selections.

Native scale/opacity regularization also passes 12 actual pinned CUDA fixtures on the Apple GPU, including additive gradients and its interaction with RGB/depth backward and Adam. The CLI exposes `--scale-reg` and `--opacity-reg`; these remain zero by default and are not yet Studio controls.

Final validation: **23/23 native CTest targets**, **846 Studio tests passed / one skipped / zero failures**, 19 depth-preparation tests, eight CUDA fixture provenance tests and 15 source-freeze tests. The native executable has no CUDA runtime dependency. Tests qualify the implemented paths, not the missing full-parity features.

Remaining major contracts include FastGS/3DGUT/edge behavior, MRNF/MCMC/IGS+, production quantized optimizer integration, CUDA checkpoint transfer, masks/normal supervision, the pinned SSI depth variants, bilateral/PPISP/controller and sparsity. A full pinned CUDA application build and the three-seed acceptance matrix are also outstanding. The native status and frozen inventory are in `/Users/ben/dev/arachnid-lichtfeld/docs/`.
