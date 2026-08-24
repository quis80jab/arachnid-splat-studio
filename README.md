# ARACHNID Splat Studio — design corpus

The blueprint for a new video→splat→mesh pipeline that fixes "splats from video keep
failing." Near-term: adopt **LichtFeld-Studio as-is (CUDA, on the L4) as the trainer**
(replacing Brush), and build a video→pose front-end, depth-supervision bridge, and meshing
around it, folding in five research references (Glob3r, NSL-SLAM, PRISM-VO, GaussianWrapping,
CoMe). The full Metal port is deferred — see `docs/00-overview/FUTURE-metal-port.md`.

Start here: **`CONTRACT.md`** (shared terms + output contract + verified reference
summaries), then `MANIFEST.md` (all 22 docs), `TEMPLATE.md` (doc structure).

## Status

Each doc is authored by one worker as a separate PR. Table updated as PRs land.

| # | Doc | Status | PR |
|---|-----|--------|----|
| 1 | vision-and-architecture | pending | — |
| 2 | lichtfeld-subcomponent-inventory | pending | — |
| 3 | how-the-five-references-fit | pending | — |
| 4 | pipeline-and-gates | pending | — |
| 5 | FUTURE-metal-port | pending | — |
| 6 | training-losses-hookpoints | pending | — |
| 7 | io-and-dataset-contract | pending | — |
| 8 | automation-console-integration | pending | — |
| 9 | deploy-lichtfeld-cuda-l4 | pending | — |
| 10 | glob3r-approach | pending | — |
| 11 | glob3r-integration | pending | — |
| 12 | nsl-slam-approach | pending | — |
| 13 | nsl-slam-integration | pending | — |
| 14 | prism-vo-approach | pending | — |
| 15 | prism-vo-integration | pending | — |
| 16 | gaussianwrapping-approach | pending | — |
| 17 | gaussianwrapping-integration | pending | — |
| 18 | come-approach | pending | — |
| 19 | come-integration | pending | — |
| 20 | meshing-pipeline | pending | — |
| 21 | thermal-ride-along | pending | — |
| 22 | parity-and-e2e-verification | pending | — |
