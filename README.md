# ARACHNID Splat Studio — design corpus

**Current implementation and continuation handoff (2026-09-21):** read
[AGENT-HANDOFF.md](AGENT-HANDOFF.md). The current localhost Studio source is now
versioned in [glass/](glass/); [app/](app/) is the earlier Electron implementation
that still supplies reusable adapters. The Apple GPU trainer lives in the
separate private `quis80jab/arachnid-lichtfeld` repository. The August design
corpus below is historical; the handoff records the user's subsequent UI and
Apple training decisions, current test results, and unfinished parity work.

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


## Viewer-fence pass (2026-08-24)

All 22 docs re-patched so the operator surface is the **stripped Viewer + THERMAL toggle**
only (`CONTRACT.md` viewer fence). Original unit PRs (#1–#22) remain the content baseline;
fence PRs below supersede console/FLOW/`make_splat_sample`-as-product language.

| # | Doc | Fence PR |
|---|-----|----------|
| 1 | vision-and-architecture | [#42](https://github.com/quis80jab/arachnid-splat-studio/pull/42) |
| 2 | lichtfeld-subcomponent-inventory | [#44](https://github.com/quis80jab/arachnid-splat-studio/pull/44) |
| 3 | how-the-five-references-fit | [#43](https://github.com/quis80jab/arachnid-splat-studio/pull/43) |
| 4 | pipeline-and-gates | [#39](https://github.com/quis80jab/arachnid-splat-studio/pull/39) |
| 5 | FUTURE-metal-port | [#31](https://github.com/quis80jab/arachnid-splat-studio/pull/31) |
| 6 | training-losses-hookpoints | [#28](https://github.com/quis80jab/arachnid-splat-studio/pull/28) |
| 7 | io-and-dataset-contract | [#27](https://github.com/quis80jab/arachnid-splat-studio/pull/27) |
| 8 | automation-console-integration | [#40](https://github.com/quis80jab/arachnid-splat-studio/pull/40) |
| 9 | deploy-lichtfeld-cuda-l4 | [#24](https://github.com/quis80jab/arachnid-splat-studio/pull/24) |
| 10 | glob3r-approach | [#25](https://github.com/quis80jab/arachnid-splat-studio/pull/25) |
| 11 | glob3r-integration | [#23](https://github.com/quis80jab/arachnid-splat-studio/pull/23) |
| 12 | nsl-slam-approach | [#37](https://github.com/quis80jab/arachnid-splat-studio/pull/37) |
| 13 | nsl-slam-integration | [#29](https://github.com/quis80jab/arachnid-splat-studio/pull/29) |
| 14 | prism-vo-approach | [#30](https://github.com/quis80jab/arachnid-splat-studio/pull/30) |
| 15 | prism-vo-integration | [#38](https://github.com/quis80jab/arachnid-splat-studio/pull/38) |
| 16 | gaussianwrapping-approach | [#33](https://github.com/quis80jab/arachnid-splat-studio/pull/33) |
| 17 | gaussianwrapping-integration | [#32](https://github.com/quis80jab/arachnid-splat-studio/pull/32) |
| 18 | come-approach | [#41](https://github.com/quis80jab/arachnid-splat-studio/pull/41) |
| 19 | come-integration | [#36](https://github.com/quis80jab/arachnid-splat-studio/pull/36) |
| 20 | meshing-pipeline | [#26](https://github.com/quis80jab/arachnid-splat-studio/pull/26) |
| 21 | thermal-ride-along | [#35](https://github.com/quis80jab/arachnid-splat-studio/pull/35) |
| 22 | parity-and-e2e-verification | [#34](https://github.com/quis80jab/arachnid-splat-studio/pull/34) |

### Cross-read notes (coordinator)

- Product-path scan: no `studioRun(` / `POST /api/studio` / `:8797 engine console` product wiring left in `docs/`.
- Metal mentions in units 6–22 are deferred/oracle language only (CUDA-on-L4 ships now).
- Flight mentions are cite-as-source or Deny lists; Viewer = scan-viewer.js + `__arachnidSetThermal`.
- LichtFeld anchors re-checked on `~/dev/arachnid-lichtfeld` (`metal-port`): `Trainer::train_step` @ `trainer.cpp:5456`, `Trainer::train` @ `:7540`, default strategy `mrnf` @ `parameters.hpp:159`; **0** `.metal` kernels.
- TEMPLATE: renamed `## The meshing math` → `## Design` in `gaussianwrapping-approach.md`.

## Post-merge corrections (2026-08-24 cross-read)

- L4 address corrected to `34.47.6.187` (reserved static, usually cost-stopped); old
  `35.203.115.55` is dead.
- `deploy-lichtfeld-cuda-l4.md`: trainer anchors corrected — `Trainer::train` =
  `trainer.cpp:7540`, `Trainer::train_step` = `:5456`.
- `come-integration.md`: clarified that the depth-loss `pixel_weight` slot exists but no
  loader reads a `conf/` folder today — routing confidence in is new front-end wiring.

## App shell (v0)

Standalone local studio lives in [`app/`](./app/) — node graph + dispatch stub + stripped
PLY viewer with THERMAL toggle. See [`app/README.md`](./app/README.md).

```bash
cd app && npm start   # http://127.0.0.1:8787
```
