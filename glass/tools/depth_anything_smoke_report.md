# Depth Anything 3 producer: real smoke, 2026-09-08

Implemented `depth_anything_export.py` and the contract in
`depth_anything_contract.md`. Tests: `tests/depth_anything_test.py`, **19 passing**,
including an actual subprocess SIGTERM that exits 143 and removes its staging.

## Real runs

| Capture | Frames | Device | Total | Network inference | Result |
| --- | ---: | --- | ---: | ---: | --- |
| Testing MCAP recovered RGB, initial smoke | 4 | MPS FP32 | 9.58 s | 4.40 s | 4 verified priors |
| S3 rig-orin-01 / June 13 bag, exported RGB | 8 | MPS FP32 | 6.96 s | 1.31 s | 8 verified priors |
| Testing MCAP exact LichtFeld dataset | 32 | MPS FP32 | 19.04 s | 3.73 s | 32 verified priors |

The later runs benefited from a warm Metal kernel cache. Total includes model
load, preprocessing, full-size resize, PNG/NPY/preview writing and disk reopen.
All frames had 100% positive finite predicted depth. None was constant. No PNG
used reserved code 65535. The minimum per-frame valid-code standard deviation
was 8725.81 in the S3 sample and 8120.20 across the 32 training frames.
All source SHA-256 values were independently rechecked after both runs.

Artifacts:
- `workspace/depth-anything-test/rig-orin-01-jun13-8frames/report.json`
- `workspace/depth-anything-test/orin32/report.json`
- Initial four-frame result: `tools/depth_anything_smoke/report.json`
- Progress logs: `tools/depth_anything_rig_smoke.log`, `tools/depth_anything_orin32.log`

These results prove execution and usable output, **not improved reconstruction**.
Sensor registration/comparison and the paired LichtFeld run are separate work.
Dense predicted pixels are not new measurements. Priors are relative Z, with
independent scales across four-frame windows, intended for `ssi-depth` only.
PNG values are not millimetres. Matching RGB/depth undistortion remains required.
Original model confidence scores are retained; the confidence PNG is an empirical
rank visualization, explicitly not calibrated probability.

## Reproducibility

- Python `/Users/ben/.venvs/depth-anything/bin/python` (3.12.13)
- torch 2.14.0, torchvision 0.29.0, numpy 1.26.4
- Official code `ByteDance-Seed/Depth-Anything-3`
  `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`, unmodified checkout
- Official model `depth-anything/DA3-SMALL`
  `e08cab65ca0ec38e7826075418411ab90cab4da3`
- Checkpoint 137,248,940 bytes; SHA-256
  `364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf`
- `process_res=504`, full-frame resize, window size 4, reference view `middle`
- Full output dimensions restored to source dimensions with mask-aware bilinear
  interpolation and the exact X/Y intrinsics scale recorded per frame.

The healthy VGGT environment was not modified. No gsplat, xformers, Open3D or
CUDA work was needed. The first attempt through upstream `api.py` aborted due
to an eagerly imported exporter's second OpenMP runtime. The depth-only adapter
loads the same official network/processors and the same strict safetensors
shared-tensor loader; it avoids exporter imports rather than allowing duplicate
OpenMP runtimes. One empty directory from that native abort was removed after
verification. Normal failure and SIGTERM remove incomplete staging automatically.

`depth_anything_requirements.txt` lists the minimal pinned depth-only dependencies.
The dedicated environment also contains unused packages installed while probing
the upstream API; the adapter does not import those exporters.
