# LichtFeld subcomponent inventory

The complete map of every module under LichtFeld-Studio's `src/` tree — responsibility, size,
CMake target(s), key files, and the load-bearing `file:line` anchors — so the whole corpus (and
the future Metal port) shares one reference index of what the trainer actually contains.

## Purpose

We are adopting **LichtFeld-Studio as-is (CUDA, on the L4) as the trainer**, replacing Brush 0.3
(the year-old black-box binary with no logs, no depth supervision, no pose refinement — see
`CONTRACT.md`). Before we can wire our `poses/` contract, depth-supervision bridge, meshing, and
automation into it, we need to know exactly what is inside it: which module owns the trainer loop,
where the rasterizer dispatch lives, how losses are structured as hookpoints, which loaders ingest
our sidecars, and what is CUDA vs CPU vs Vulkan. This doc is that catalog. It is the literal
"figure out all of the subcomponents of this" deliverable and doubles as the port oracle's index:
every module here is a future Metal-port work item, tagged by its CUDA surface.

## Current state

Inspected in the Fork (`~/dev/arachnid-lichtfeld`, branch `metal-port`) at head
`02f40876` (#1676). Project `LichtFeld-Studio VERSION 0.5.3`, C++23 / CUDA (declared as a
CMake language), GPLv3. Stack: SDL3 + Vulkan 1.3 + RmlUi (ImGui removed upstream). The single
delivered binary is the `${PROJECT_NAME}` executable defined at `CMakeLists.txt:709`, whose
sources are the seven `src/app/*.cpp` files. Everything else is a library target linked into it.

`src/` has **13 top-level modules**. Approximate sizes (counting `.cpp/.cu/.hpp/.h/.cuh` plus
shader sources; `find`+`wc` verified 2026-08-24):

| Module | Files | ~Lines | Primary CMake target(s) | Compute |
|---|---|---|---|---|
| `core` | 218 | ~83k | `lfs_core` (SHARED), `lfs_core_cuda`, `lfs_tensor_kernels`, `lfs_logger`, `lfs_event_bridge` | CPU + CUDA (18 `.cu`) |
| `training` | 180 | ~65k | `lfs_training`, `lfs_training_kernels`, `fastlfs_backend`, `gsplat_backend_lfs`, `edge_compute_backend`, `lfs_depth_anchor` | Mostly CUDA (37 `.cu`) |
| `rendering` | 73 | ~27k | `lfs_rendering` (INTERFACE), `lfs_rendering_tensor`, `lfs_vulkan_rasterizer` | Vulkan + CUDA interop (4 `.cu`) |
| `visualizer` | 382 | ~180k | `lfs_visualizer` | CPU/Vulkan (host GUI; 2 `.cu`) |
| `io` | 117 | ~64k code (+vendored hdrs) | `lfs_io`, `lfs_io_cuda`, `lfs_io_rad_quant_cuda`, `spz_lib`, `lfs_video` | CPU + some CUDA (5 `.cu`) |
| `python` | 114 | ~47k | `lfs_py` (nanobind), `lfs_python_runtime`, `lfs_python_utils` | CPU (C++ ↔ CPython) |
| `mcp` | 15 | ~3.7k | `lfs_mcp` (SHARED) | CPU (HTTP server) |
| `app` | 22 | ~13k | part of `${PROJECT_NAME}` exe | CPU |
| `sequencer` | 11 | ~1.5k | `lfs_sequencer` | CPU |
| `tcp` | 6 | ~0.9k | `lfs_tcp` | CPU (ZMQ) |
| `preprocessing` | 2 | ~1.3k | `lfs_preprocessing` | CPU (ONNX Runtime) |
| `diagnostics` | 5 | ~3.2k | `lfs_diagnostics` (SHARED) | CPU |
| `geometry` | 6 | ~0.3k | `lfs_geometry` | CPU |

Two shader-side helper targets also exist: `lfs_shader_compiler` (an `EXCLUDE_FROM_ALL`
executable, `visualizer/CMakeLists.txt:286`) and a `lfs_rmlui` stub.

Per the memory note (`lichtfeld-studio-design.md`) there is **no libtorch and no backend
abstraction** — CUDA is threaded through the public Tensor API and `lfs_core` links CUDA runtime
`PUBLIC`, so CUDA leaks transitively to nearly every target. That coupling is why "adopt as-is on
CUDA/L4" is the near-term plan and the Metal port is deferred.

## What we take / change

We take the whole tree **unmodified** and build it CUDA-on-L4. We do **not** fork module internals
for the near-term pipeline. What we build *around* it touches only four seams, each catalogued
below and specified in sibling docs:

1. **`io` loaders** — feed our `poses/` contract in through the existing COLMAP loader + depth/mask
   sidecars. No loader code change; we conform our output to what `loader_service.cpp` already
   registers. (See `docs/10-lichtfeld/io-and-dataset-contract.md`.)
2. **`training` losses/strategies** — drive depth/normal/mask supervision through existing loss
   hookpoints and CLI flags; pick the strategy. No new kernels near-term.
   (See `docs/10-lichtfeld/training-losses-hookpoints.md`.)
3. **`python` + `mcp`** — headless automation / stage control via nanobind ControlHooks and the
   native MCP server (`:45677`). Driven by `splat_all_v2` / the L4 job runner — **not** by
   arachnid-flight, FLOW, or `:8797` `/api/studio/*` job APIs. (See
   `docs/10-lichtfeld/automation-console-integration.md`; must respect the same Viewer fence.)
4. **`io` exporters** — consume `.ply/.spz` output for our meshing stage and for the stripped
   Viewer (real trained splat/mesh, not a CDR fixture).

Everything Vulkan/`visualizer`/`sequencer` we use only as-is (or headless-skip). The `rendering`
Vulkan rasterizer and the LichtFeld `visualizer` GUI are **not** on the near-term critical path —
training uses the CUDA `fastgs`/`gsplat` backends, not the Vulkan viewport renderer. They are
flagged here because they are the largest single Metal-port items
(`vksplat_viewport_renderer.cpp` alone is 9219 lines). Our operator surface is a separate
**stripped point-cloud / splat Viewer + THERMAL toggle** (cite
`orin-drone/flight-ui-static/static/scan-viewer.js` / `__arachnidSetThermal`; do not graft the
flight site) — see Viewer fence below.

## Design

Module-by-module inventory. For each: responsibility, size, target(s), key files, and CUDA/CPU/
Vulkan split.

### `core` — tensor library, SplatData, params, project/checkpoint plumbing

**Responsibility.** The foundation everything links: the in-house tensor library (no libtorch),
the `SplatData` model container, the parameter/argument system, camera/scene types, LOD, error
and crash handling, image I/O helpers. Size ~83k lines over 218 files; **18 `.cu`** (verified).

Sub-targets: `lfs_core` (SHARED, `core/CMakeLists.txt`), the CUDA static libs `lfs_core_cuda`
(`core/cuda/CMakeLists.txt:20`) and `lfs_tensor_kernels` (`core/tensor/CMakeLists.txt:24`), plus
`lfs_logger` (SHARED) and `lfs_event_bridge` (SHARED).

- **Tensor lib** (`core/tensor/`, ~38k lines, 62 files): `tensor.cpp` (3613), `tensor_ops.cu`
  (3361), `internal/tensor_impl.hpp` (3387), `tensor_unified_ops.cpp`, `tensor_masking_ops.cpp`,
  `tensor_warp_reduce.cu`, `internal/tensor_functors.hpp`. Expression templates for fusion,
  broadcasting/masking, warp reductions, DLPack, a lazy IR/executor. **Port Seam A.**
- **Device model**: `enum class Device { CPU, CUDA }` at
  `src/core/include/core/tensor_fwd.hpp:17`. This is the single place a Metal device would be
  added; there is no dispatcher, so `if (device()==CUDA)` sites are ad-hoc.
- **SplatData**: `core/splat_data.cpp` (2462) + `splat_data_mirror`, `splat_data_transform`,
  `splat_exportable_storage`, `splat_simplify`, `mesh2splat.hpp`.
- **Params / CLI**: `core/parameters.cpp` / `include/core/parameters.hpp` (default strategy
  `kStrategyMRNF` at `parameters.hpp:159`); `core/argument_parser.cpp` (1797 lines, ~142 `--`
  flags) is the CLI surface our automation drives.
- **Scene / camera / LOD**: `core/scene.cpp` (4753, largest core file), `core/camera.cpp`,
  `core/octree_lod.cpp`, `core/bhatt_lod.cpp`, `core/lod_merge_math.hpp`.
- **Checkpoint**: `core/checkpoint_format.cpp` (magic-checked binary; `.resume` import handled in
  `io`).
- **CUDA runtime helpers** (`core/cuda/`): `memory_arena.cu` (2117), `lanczos_resize`, `undistort`
  kernels, `tensor_debug.cu`.

### `training` — the trainer, strategies, losses, all training CUDA

**Responsibility.** Owns the optimization loop and every training-time kernel. ~65k lines, 180
files, **37 `.cu`** (verified) — the most CUDA-dense module. Subdirs: `components/`, `control/`,
`depth_anchor/`, `kernels/`, `losses/`, `metrics/`, `optimizer/`, `rasterization/`, `strategies/`.

Targets: `lfs_training` (STATIC), `lfs_training_kernels` (STATIC CUDA), plus three rasterizer
backends and `lfs_depth_anchor`.

- **Trainer** (`training/trainer.cpp`, **8493 lines** — the god object). Anchors:
  - outer training loop `Trainer::train` at `trainer.cpp:7540`;
  - per-step `Trainer::train_step` at `trainer.cpp:5456`;
  - **rasterizer dispatch** — the runtime `if (params_.optimization.gut)` gate that selects
    gsplat (3DGUT/distorted-camera path) vs FastGS (default) — in the forward render scope at
    `trainer.cpp:5915` (`train.rasterize_forward`); a second `gut` gate validates params at
    `:5491`, and the FastGS path flag is `const bool fastgs_path = !params_.optimization.gut;` at
    `:5596`.
- **Strategies** (`training/strategies/`): `istrategy.hpp` interface; built-in `mrnf` (2186
  lines, default), `mcmc` (1056), `improved_gs_plus` / igs+ (1374). Registered in
  `StrategyFactory::register_builtins` at `training/strategies/strategy_factory.cpp:31`;
  `register_creator` (`:48`) allows runtime registration, including from Python.
- **Rasterizer backends** (`training/rasterization/`):
  - `fastgs/` → `fastlfs_backend` (default; Hahlbohm hybrid-transparency + StopThePop +
    Taming-3DGS backward). **The fused Adam optimizer lives inside this backend**, not in
    `optimizer/`: `training/rasterization/fastgs/optimizer/src/adam_api.cu` (194 lines) with
    `adam_kernels.cuh`. Forward/backward in `rasterization/src/{forward,backward,rasterization_api}.cu`.
  - `gsplat/` → `gsplat_backend_lfs` (the `gut` path; distorted-camera/3DGUT projection;
    `Cameras.cuh` 1368, `Projection.cpp`, `IntersectTile.cu`). CMake hard-errors without CUDA.
  - `edge_compute/` → `edge_compute_backend` (forward-only edge weighting).
- **Losses as hookpoints** (`training/losses/` + `training/kernels/`): losses are thin Tensor
  wrappers over CUDA kernels — `photometric_loss`, `mask_loss` in `losses/`; kernels in
  `kernels/`: `ssim.cu` (2986, fused — do not port textually), `depth_loss.cu` (985) with
  `depth_loss.hpp` `enum class DepthPriorType { Auto, Disparity, Depth }` and a 10-slot partials
  buffer (`kModel`, `kScale`, `kShift`, `kSigmaP`, …), `normal_loss.cu`,
  `normal_consistency_loss.cu`, `bilateral_grid_{forward,backward,tv}.cu`, `regularization.cu`,
  `mcmc_kernels.cu`, `mrnf_kernels.cu`, `pruning_kernels.cu`, `densification_kernels.cu`,
  `roi_weight_map.cu`, `ppisp.cu`. These are the entry points our depth-supervision bridge drives.
- **Depth anchor** (`training/depth_anchor/`): `depth_anchor_cache.cpp` — caches per-frame depth
  priors; the natural home for our metric-depth sidecars.
- **Control API** (`training/control/`): `command_api.hpp` defines the training `TrainingPhase`
  enum (`Idle, IterationStart, Forward, Backward, OptimizerStep, SafeControl`,
  `command_api.hpp:40`) and `control_boundary.cpp` — the safe-mutation boundary the Python
  ControlHooks and MCP tools sit behind.
- **Optimizer / metrics / components**: `optimizer/adam_optimizer.cpp` (1858, host-side wrapper),
  `metrics/`, `components/ppisp.cpp` (1377), snapshotting (`training_snapshot_service.cpp` 2379),
  `checkpoint.cpp`, `training_setup.cpp`.

### `rendering` — Vulkan splat rasterizer + CUDA↔Vulkan interop

**Responsibility.** The **LichtFeld desktop viewer/preview** rasterizer (distinct from the
training backends and from our ARACHNID stripped Viewer). ~27k lines, 73 files, **4 `.cu`**.
Targets: `lfs_rendering` (INTERFACE), `lfs_rendering_tensor` (STATIC),
`lfs_vulkan_rasterizer` (STATIC).

- **Interop**: `cuda_vulkan_interop.{cpp,cu,hpp}` (1108 cpp) — external memory + timeline
  semaphores bridging trainer CUDA `SplatData` to the Vulkan renderer.
- **Vulkan rasterizer** (`rendering/rasterizer/vulkan/`): `gs_renderer.cpp` (3367),
  `gs_pipeline.cpp` (2350). **Slang** splat shaders + GLSL radix sort in `shader/src/slang/*` and
  `shader/src/radix_sort`. **Forward path only is compiled** — backward/trainer shaders are
  present on disk but excluded (`rendering/rasterizer/vulkan/CMakeLists.txt:182` comment
  "Forward path only: trainer / backward shaders are not compiled here").
- Other: `mesh2splat.cpp` (2063), `point_cloud_raster.cu`, `selection_ops.cu` (1336),
  `export_post_process.cu`, `screen_overlay_renderer.cpp`.

**Not on the near-term critical path** (training does not use it), but the biggest Vulkan surface
for the future port.

### `visualizer` — LichtFeld's desktop GUI (not our ARACHNID Viewer)

**Responsibility.** The interactive workstation UI shipped with LichtFeld. Largest module by far:
~180k lines, 382 files. Target `lfs_visualizer`. Subdirs: `core/`, `gui/`, `input/`, `internal/`,
`ipc/`, `operation/`, `operator/`, `project/`, `rendering/`, `scene/`, `selection/`, `sequencer/`,
`theme/`, `tools/`, `training/`, `window/`. Biggest files: `rendering/vksplat_viewport_renderer.cpp`
(**9219 — biggest file in the repo**), `gui/gui_manager.cpp` (7032),
`project/project_lifecycle.cpp` (6472), `scene/scene_manager.cpp` (5473),
`window/vulkan_context.cpp` (5098).

For our purposes the load-bearing piece is `visualizer/training/` (`training_manager.cpp`,
`training_state.cpp`) — the GUI↔trainer bridge — but we run **headless** on the L4, so this whole
module is used minimally near-term. It is the dominant Metal-port cost (SDL3 + Vulkan + RmlUi).
**Do not confuse with the ARACHNID stripped Viewer** (scan-viewer + THERMAL); that is outside
this `src/` tree.

### `io` — loaders, exporters, `.licht` project, video

**Responsibility.** All data in/out. ~64k lines of code (117 files; header count inflated by
vendored spz/tinyply). Targets: `lfs_io` (STATIC), `lfs_io_cuda`, `lfs_io_rad_quant_cuda`,
`spz_lib`, `lfs_video`.

- **Loader registry** (`io/loader_service.cpp`, 234 lines): `LoaderService` constructor registers
  the default loaders starting at `loader_service.cpp:32` — in order: PLY, Sog, Spz, USD, Rad,
  **Checkpoint** (`.resume`), **Colmap**, Blender, Mesh. **Our `poses/` contract enters through
  `ColmapLoader`** (`io/loaders/colmap_loader.cpp`), which ingests `sparse/0/{cameras,images,
  points3D}.bin` directly — no conversion needed on our side.
- **Loaders** (`io/loaders/`): the nine above.
- **Formats** (`io/formats/`): `colmap.cpp` (4202), `ply.cpp` (3644), `rad.cpp` (5858, quantized
  radiance), `sogs.cpp`, `spz.cpp`, `usd.cpp`, `transforms.cpp` (NeRF `transforms.json`),
  `html.cpp` (self-contained PlayCanvas HTML export), `nurec_usdz.cpp`.
- **Exporter API** (`io/include/io/exporter.hpp`): `save_ply` at `exporter.hpp:59`, plus
  `save_sog` (`:80`), `export_html` (`:97`), `save_spz` (`:114`), `save_usd` (`:130`),
  `save_nurec_usdz` (`:146`), `save_rad` (`:169`). **Our meshing stage consumes `save_ply`/
  `save_spz` output.**
- **`.licht` project** (`io/project/`): the only *written* project container — append-only
  generations, framed blocks with distinct magics (`project_writer.cpp:39-51`: SUPERBLOCK/HEAD/
  COMMIT/INDEX/BLOCK_CRC), zstd, CRC32c (`crc32c.cpp`). Big files: `project_container.cpp` (5374),
  `project_document.cpp` (4377), `project_chapters.cpp` (3489), `project_writer.cpp` (3263).
- **Video** (`io/video/`, `lfs_video`): `video_encoder.cpp`, `color_convert.cu`; plus
  `video_frame_extractor.cpp` / `video_player.cpp` and nvcodec image loading
  (`nvcodec_image_loader.cpp`, 2480). Relevant to our video→pose front-end.
- **Mesh** (`io/mesh/`): `openmesh_bridge.cpp` (assimp/OpenMesh), `texture_loader.cpp`.

### `python` — nanobind `lichtfeld` module, embedded CPython, plugins

**Responsibility.** The scripting/automation surface. ~47k lines, 114 files. Targets: `lfs_py`
(the nanobind module, `python/CMakeLists.txt:171`, built `NB_STATIC`), `lfs_python_runtime`
(SHARED), `lfs_python_utils` (STATIC).

- **Module entry**: `NB_MODULE(lichtfeld, m)` at `python/lfs/module.cpp:686` (module.cpp is 2894
  lines). Binding units: `py_tensor`, `py_splat_data`, `py_scene`, `py_cameras`, `py_command`,
  `py_operator`, `py_params`, `py_io`, `py_mesh`, `py_mesh2splat`, `py_pipeline`, `py_mcp`,
  `py_diagnostics`, `py_animation`, `py_gizmo`, `py_keymap`, `py_plugins`, `py_packages`.
- **Training ControlHooks**: `PyControlSession` binds five callbacks at `module.cpp:744-748`:
  `on_training_start`, `on_iteration_start`, `on_pre_optimizer_step`, `on_post_step`,
  `on_training_end`. **These are how our automation observes/steers a run.**
- **Plugins** (`python/lfs_plugins/`): a large set of Python-side panels (asset manager, bug
  report, account, preferences). `preferences_panel.py` holds the MCP port default (`45677`).
  Plugins install via `uv`.

### `mcp` — native C++ MCP server

**Responsibility.** Agent-facing control plane. 15 files, ~3.7k lines. Target `lfs_mcp` (SHARED,
`mcp/CMakeLists.txt:9`).

- HTTP server `mcp/mcp_http_server.{cpp,hpp}` — default **port 45677** (`mcp_http_server.hpp:27`).
- Protocol/server/tools: `mcp_protocol.cpp`, `mcp_server.cpp`, `mcp_tools.cpp`,
  `mcp_training_context.cpp`, `shared_scene_tools.cpp`, `llm_client.cpp`.
- **Resources** use the `lichtfeld://` URI scheme — e.g. `lichtfeld://scene/state`,
  `lichtfeld://training/loss_curve`, `lichtfeld://gaussians/stats` (`mcp/mcp_tools.cpp:679-734`),
  `lichtfeld://operators/registry` (`app/mcp_operator_tools.cpp:557`).
- Most MCP *tools* are actually authored in `app/` (see below): `mcp_gui_tools.cpp` is 285 KB.

### `app` — the executable

**Responsibility.** The `${PROJECT_NAME}` binary's own translation units. 22 files, ~13k lines.
Entry `app/main.cpp` (headless gate at `main.cpp:256` — `!headless && !render_path`),
`application.cpp` (61 KB), the headless `converter.cpp`, and the bulk of the MCP tool
implementations: `mcp_gui_tools.cpp` (285 KB), `mcp_runtime_tools.cpp` (60 KB),
`mcp_ui_registry_tools.cpp` (61 KB), `mcp_sequencer_tools.cpp` (32 KB), `mcp_operator_tools.cpp`,
`mcp_operator_schema.cpp`. Public headers in `app/include/app/` (`application.hpp`,
`converter.hpp`, `headless_run_coordinator.hpp`, …).

### `sequencer` — animation timeline

**Responsibility.** Keyframe/animation timeline for camera-path rendering and playback. 11 files,
~1.5k lines. Target `lfs_sequencer`. Files: `timeline.cpp`, `animation_track.cpp`,
`animation_clip.cpp`, `animation_value.cpp`, `interpolation.cpp`, `keyframe.hpp`. Used for
`--render-camera-path` style output; not near-term critical.

### `tcp` — ZMQ event server

**Responsibility.** External event pub/sub over ZeroMQ. 6 files, ~0.9k lines. Target `lfs_tcp`.
`tcp_responder.cpp` (request/reply) + `tcp_publisher.cpp` (pub/sub) + `tcp_server.cpp`; depends on
`cppzmq` (`tcp/CMakeLists.txt:15`). Optional side channel for training progress alongside MCP;
not wired into arachnid-flight or any FLOW / studio job API.

### `preprocessing` — ONNX depth/normal priors

**Responsibility.** In-tree monocular geometry priors. 2 files, ~1.3k lines. Target
`lfs_preprocessing`. `preprocess.cpp` runs **ONNX Runtime** (`#include <onnxruntime_cxx_api.h>`)
with default model `moge-2-vitb-normal.onnx` (`preprocess.cpp:61-63`, downloaded from the upstream
release). This overlaps our own depth story (VGGT/D455/iPad) — see
`docs/20-references/nsl-slam-integration.md` for how we reconcile.

### `diagnostics` — VRAM/perf profiling

**Responsibility.** Runtime instrumentation. 5 files, ~3.2k lines. Target `lfs_diagnostics`
(SHARED). `vram_profiler.cpp`, `vram_ledger_model.cpp`. Feeds the VRAM scopes seen in the trainer
(`LFS_VRAM_SCOPE`). Useful for L4 memory budgeting on large aerial scans.

### `geometry` — small CPU math library

**Responsibility.** Basic geometric types/ops. 6 files, ~0.3k lines. Target `lfs_geometry`.
`bounding_box.cpp` (43), `euclidean_transform.cpp` (81), `geometry_misc.cpp` (77). Pure CPU;
trivial to port.

## Load-bearing anchor index

Every anchor below was re-verified against the Fork at head `02f40876` on 2026-08-24.

| Concept | Anchor |
|---|---|
| Main executable target | `CMakeLists.txt:709` (`add_executable(${PROJECT_NAME} …)`) |
| Project name/version | `CMakeLists.txt:118` (`project(LichtFeld-Studio VERSION 0.5.3 …)`) |
| Outer training loop | `src/training/trainer.cpp:7540` (`Trainer::train`) |
| Per-step | `src/training/trainer.cpp:5456` (`Trainer::train_step`) |
| Rasterizer dispatch (fwd) | `src/training/trainer.cpp:5915` (`if (params_.optimization.gut)`) |
| FastGS path flag | `src/training/trainer.cpp:5596` (`fastgs_path = !…gut`) |
| Strategy registry | `src/training/strategies/strategy_factory.cpp:31` (`register_builtins`) |
| Runtime strategy registration | `src/training/strategies/strategy_factory.cpp:48` (`register_creator`) |
| Default strategy = mrnf | `src/core/include/core/parameters.hpp:159` (`kStrategyMRNF`) |
| Tensor `Device` enum | `src/core/include/core/tensor_fwd.hpp:17` (`enum class Device {CPU,CUDA}`) |
| Fused Adam (in rasterizer) | `src/training/rasterization/fastgs/optimizer/src/adam_api.cu` |
| Depth prior type enum | `src/training/kernels/depth_loss.hpp:12` (`DepthPriorType`) |
| Training phase enum | `src/training/control/command_api.hpp:40` (`TrainingPhase`) |
| Loader registration | `src/io/loader_service.cpp:32` (first `registerLoader`, PLY…Colmap) |
| Export API | `src/io/include/io/exporter.hpp:59` (`save_ply`, +sog/html/spz/usd/rad) |
| `.licht` block magics | `src/io/project/project_writer.cpp:39` |
| Python module | `src/python/lfs/module.cpp:686` (`NB_MODULE(lichtfeld, m)`) |
| Python ControlHooks | `src/python/lfs/module.cpp:744` (`on_training_start` … `on_training_end`) |
| MCP HTTP port | `src/mcp/mcp_http_server.hpp:27` (`port = 45677`) |
| MCP resource scheme | `src/mcp/mcp_tools.cpp:679` (`lichtfeld://scene/state`) |
| CLI flag parser | `src/core/argument_parser.cpp` (~142 `--` flags) |
| Headless gate | `src/app/main.cpp:256` |

## Compute split (CUDA vs CPU vs Vulkan)

- **CUDA (near-term, on L4).** `training` (37 `.cu`; fastgs + gsplat + edge backends, all
  losses/densification/pruning, fused Adam), `core` tensor/cuda helpers (18 `.cu`), `io` CUDA
  (`lfs_io_cuda`, rad quant, video color-convert; 5 `.cu`), plus CUDA↔Vulkan interop in
  `rendering` (4 `.cu`). This is what we run.
- **Vulkan.** `rendering` viewer rasterizer (Slang forward shaders + GLSL radix sort; backward
  not compiled) and LichtFeld `visualizer` (SDL3 + Vulkan + RmlUi). **Not used by headless
  training** — flagged as the dominant future-port surface, not a near-term dependency. Distinct
  from our ARACHNID stripped Viewer.
- **CPU.** `geometry`, `sequencer`, `tcp`, `diagnostics`, `mcp`, `app`, `python` glue, most of
  `io` (loaders/formats/project), and the host halves of `core`/`training`.

The near-term "adopt as-is on CUDA/L4" plan touches only the CUDA + CPU columns. The Vulkan column
is the deferred Metal-port scope (`docs/00-overview/FUTURE-metal-port.md`).

### Viewer fence (this unit)

This inventory catalogs **LichtFeld `src/`** only. The ARACHNID operator surface is **not**
LichtFeld's `visualizer/` GUI and **not** `https://arachnid-flight.vercel.app`.

**Allow (cite as source):** stripped 3D point-cloud / splat viewing + the THERMAL toggle that
recolors the same RGB geometry (`orin-drone/flight-ui-static/static/scan-viewer.js`,
`__arachnidSetThermal` / scan-inspect thermal-on-geometry; engine counterpart `pc-renderer.js`).
Host `:8797` **only as a file server** for that Viewer + pipeline artifacts (`poses/`, trained
PLY/SOG/SPZ, optional thermal appearance).

**Deny:** Map/OSM, fleet/mission UI, telemetry chrome, bag/S3, mesh-worker HTTP, iPad/Orin live
thermal feed, INSPECT PiP, Pipeline Studio FLOW rail, `local-server.mjs` `/api/studio/*` job
APIs, Ops v2 grafting, `studioRun`. `make_splat_sample.py` fake-orbit / CDR-mcap is prior-art
fixture glue only — not the long-term Viewer contract (Viewer loads real `poses/` + trained
splat/mesh).

## Interfaces & contract touchpoints

- **`poses/` contract in** → `ColmapLoader` via `loader_service.cpp:32`. Our
  `sparse/0/{cameras,images,points3D}.bin` is read directly; `depth/%04d.png` + `conf/%04d.png`
  feed the depth-supervision path through `training/kernels/depth_loss.*` and
  `training/depth_anchor/`.
- **CLI flags** (`core/argument_parser.cpp`, `parameters.hpp`) — strategy select (`kStrategyMRNF`
  default), `--headless`, depth/normal/mask loss toggles: the surface `splat_all_v2` / L4 job
  runner drives.
- **Python hooks** (`module.cpp:744`) — `on_post_step` / `on_iteration_start` for progress +
  gate checks in the headless runner (not arachnid-flight / FLOW).
- **MCP tools** (`lfs_mcp`, port 45677; resources `lichtfeld://…`) — alternative control /
  progress path for the L4 runner. Not a `:8797` studio POST API.
- **Exporters** (`exporter.hpp:59`+) — `save_ply`/`save_spz` output consumed by the meshing stage
  (`docs/30-pipeline/meshing-pipeline.md`) and by the stripped Viewer.
- **Viewer** — loads real `poses/` + trained splat/mesh (PLY/SOG/SPZ) and optional thermal
  appearance; THERMAL toggle only. Cite scan-viewer source; do not graft the flight product.
- **Reuses (ARACHNID side, do not reinvent):** `arachnid-ops/apps/engine/scripts/segment-align/`
  (`vggt_run.py`, `colmap_pairs_geo.sh`, and related) already produce COLMAP models that conform
  to the loader above. `make_splat_sample.py` is prior-art fixture glue only (`CONTRACT.md`
  Viewer fence) — not the product Viewer UI.

## Risks & open questions

- **Anchor drift.** trainer.cpp is 8493 lines and the tree moves fast (head #1676); line numbers
  will shift. Every sibling doc must re-`grep` symbol names, not trust these numbers blind.
- **CUDA-`PUBLIC` coupling.** Because `lfs_core` links CUDA runtime `PUBLIC` and `cudaStream_t` is
  in the public Tensor API, the "13 modules" are not cleanly separable — building any one drags
  CUDA in. Fine on L4; the core problem the Metal port must solve later.
- **`preprocessing` vs our depth.** LichtFeld ships its own ONNX MoGe-2 depth/normal prior. We
  have our own metric-depth sources; whether to disable the in-tree prior or route around it is an
  open decision (owned by `docs/20-references/nsl-slam-integration.md`).
- **Vulkan viewer parity.** We skip the Vulkan renderer near-term (headless CUDA training), so it
  is unexercised on our L4 image — a gap if we later want in-loop preview.
- **`gut` path.** The gsplat/3DGUT branch (distorted cameras) is a distinct code path from the
  default FastGS; our aerial/orbit intrinsics decide which we exercise, and only that one gets
  tested by our gates.

## Citations

Fork = `~/dev/arachnid-lichtfeld`, branch `metal-port`, head `02f40876` (#1676), verified
2026-08-24.

- `CMakeLists.txt:118` — `project(LichtFeld-Studio VERSION 0.5.3 …)`
- `CMakeLists.txt:709` — `add_executable(${PROJECT_NAME} …)`
- `src/training/trainer.cpp:7540` — `Trainer::train`
- `src/training/trainer.cpp:5456` — `Trainer::train_step`
- `src/training/trainer.cpp:5491`, `:5596`, `:5915` — `params_.optimization.gut` gates / `fastgs_path`
- `src/training/strategies/strategy_factory.cpp:31`, `:48` — `register_builtins` / `register_creator`
- `src/core/include/core/parameters.hpp:159` — default `kStrategyMRNF`
- `src/core/include/core/tensor_fwd.hpp:17` — `enum class Device {CPU,CUDA}`
- `src/training/rasterization/fastgs/optimizer/src/adam_api.cu` — fused Adam (194 lines)
- `src/training/kernels/depth_loss.hpp:12` — `DepthPriorType`
- `src/training/control/command_api.hpp:40` — `TrainingPhase`
- `src/io/loader_service.cpp:32` — loader registration (PLY, Sog, Spz, USD, Rad, Checkpoint, Colmap, Blender, Mesh)
- `src/io/include/io/exporter.hpp:59`, `:80`, `:97`, `:114`, `:130`, `:146`, `:169` — export API
- `src/io/project/project_writer.cpp:39` — `.licht` block magics
- `src/python/lfs/module.cpp:686` — `NB_MODULE(lichtfeld, m)`
- `src/python/lfs/module.cpp:744-748` — ControlHooks
- `src/python/CMakeLists.txt:171` — `nanobind_add_module(lfs_py …)`
- `src/mcp/mcp_http_server.hpp:27` — MCP port 45677
- `src/mcp/mcp_tools.cpp:679-734` — `lichtfeld://` resources
- `src/app/main.cpp:256` — headless gate
- `src/rendering/rasterizer/vulkan/CMakeLists.txt:182` — forward-only shaders (backward not compiled)
- `src/visualizer/CMakeLists.txt:286` — `lfs_shader_compiler` (EXCLUDE_FROM_ALL)
- `src/preprocessing/preprocess.cpp:61-63` — ONNX MoGe-2 depth/normal prior
- `src/tcp/CMakeLists.txt:15` — `cppzmq` dependency
- `CONTRACT.md` — `poses/` output contract, glossary, Viewer fence, reference summaries
- `orin-drone/flight-ui-static/static/scan-viewer.js` — Viewer + THERMAL toggle source (cite, do not graft)
- `~/.claude/projects/…/memory/lichtfeld-studio-design.md` — prior architecture sketch
- `~/.claude/plans/we-are-having-so-snoopy-alpaca.md` — program plan (prior art)
