# ARACHNID Splat Studio — design corpus

The blueprint for a new video→splat→mesh pipeline that fixes "splats from video keep
failing." Near-term: adopt **LichtFeld-Studio as-is (CUDA, on the L4) as the trainer**
(replacing Brush), and build a video→pose front-end, depth-supervision bridge, and meshing
around it, folding in five research references (Glob3r, NSL-SLAM, PRISM-VO, GaussianWrapping,
CoMe). The full Metal port is deferred — see `docs/00-overview/FUTURE-metal-port.md`.
The operator surface is a **stripped point-cloud viewer + thermal toggle**, not
`arachnid-flight.vercel.app` (see `CONTRACT.md` viewer fence).

Start here: **`CONTRACT.md`** (shared terms + output contract + verified reference
summaries), then `MANIFEST.md` (all 22 docs), `TEMPLATE.md` (doc structure).

## Status — all 22 docs merged (2026-08-24)

| # | Doc | PR |
|---|-----|----|
| 1 | vision-and-architecture | [#1](https://github.com/quis80jab/arachnid-splat-studio/pull/1) |
| 2 | lichtfeld-subcomponent-inventory | [#11](https://github.com/quis80jab/arachnid-splat-studio/pull/11) |
| 3 | how-the-five-references-fit | [#7](https://github.com/quis80jab/arachnid-splat-studio/pull/7) |
| 4 | pipeline-and-gates | [#2](https://github.com/quis80jab/arachnid-splat-studio/pull/2) |
| 5 | FUTURE-metal-port | [#3](https://github.com/quis80jab/arachnid-splat-studio/pull/3) |
| 6 | training-losses-hookpoints | [#13](https://github.com/quis80jab/arachnid-splat-studio/pull/13) |
| 7 | io-and-dataset-contract | [#16](https://github.com/quis80jab/arachnid-splat-studio/pull/16) |
| 8 | automation-console-integration | [#12](https://github.com/quis80jab/arachnid-splat-studio/pull/12) |
| 9 | deploy-lichtfeld-cuda-l4 | [#14](https://github.com/quis80jab/arachnid-splat-studio/pull/14) |
| 10 | glob3r-approach | [#6](https://github.com/quis80jab/arachnid-splat-studio/pull/6) |
| 11 | glob3r-integration | [#8](https://github.com/quis80jab/arachnid-splat-studio/pull/8) |
| 12 | nsl-slam-approach | [#4](https://github.com/quis80jab/arachnid-splat-studio/pull/4) |
| 13 | nsl-slam-integration | [#17](https://github.com/quis80jab/arachnid-splat-studio/pull/17) |
| 14 | prism-vo-approach | [#5](https://github.com/quis80jab/arachnid-splat-studio/pull/5) |
| 15 | prism-vo-integration | [#19](https://github.com/quis80jab/arachnid-splat-studio/pull/19) |
| 16 | gaussianwrapping-approach | [#9](https://github.com/quis80jab/arachnid-splat-studio/pull/9) |
| 17 | gaussianwrapping-integration | [#15](https://github.com/quis80jab/arachnid-splat-studio/pull/15) |
| 18 | come-approach | [#10](https://github.com/quis80jab/arachnid-splat-studio/pull/10) |
| 19 | come-integration | [#21](https://github.com/quis80jab/arachnid-splat-studio/pull/21) |
| 20 | meshing-pipeline | [#18](https://github.com/quis80jab/arachnid-splat-studio/pull/18) |
| 21 | thermal-ride-along | [#22](https://github.com/quis80jab/arachnid-splat-studio/pull/22) |
| 22 | parity-and-e2e-verification | [#20](https://github.com/quis80jab/arachnid-splat-studio/pull/20) |

## Post-merge corrections (2026-08-24 cross-read)

- L4 address corrected to `34.47.6.187` (reserved static, usually cost-stopped); old
  `35.203.115.55` is dead.
- `deploy-lichtfeld-cuda-l4.md`: trainer anchors corrected — `Trainer::train` =
  `trainer.cpp:7540`, `Trainer::train_step` = `:5456`.
- `come-integration.md`: clarified that the depth-loss `pixel_weight` slot exists but no
  loader reads a `conf/` folder today — routing confidence in is new front-end wiring.
