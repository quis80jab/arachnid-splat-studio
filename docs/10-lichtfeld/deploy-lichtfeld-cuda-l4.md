# Build & run LichtFeld CUDA on the L4 (Brush replacement)

The concrete plan to stand up LichtFeld-Studio's CUDA build on the L4 GPU VM as the
production trainer, retire Brush 0.3, and capture seeded **golden runs** whose outputs become
the parity oracle for the future Metal port.

## Purpose

Brush 0.3 is the trainer that "video splats keep failing" through: a year-old black-box
prebuilt binary, no logs, dangerous COLMAP-model autodiscovery, no depth supervision, no pose
refinement (see `CONTRACT.md`, "The problem this whole project solves"). Replacing it means
we own a trainer we can build, instrument, and feed our `poses/` contract into. LichtFeld is
already a CUDA-12.8 / C++23 codebase; standing up its **stock CUDA build** on the L4 is the
lowest-risk way to get a supervised, logged, resumable trainer in production now, while the
complete Metal port is deferred (`docs/00-overview/FUTURE-metal-port.md`). This doc is the
build-and-run runbook plus the golden-run procedure that ties the two together.

## Current state

LichtFeld upstream builds a single native application, `LichtFeld-Studio`, that both trains
and visualizes. The relevant build facts, verified against the fork
(`~/dev/arachnid-lichtfeld`, branch `metal-port`):

- **Toolchain floor** (`docs/building_and_distribution.md:5-9`): CUDA Toolkit **12.8+**,
  cuDNN 9 for CUDA 12, CMake **3.30+**, vcpkg (`VCPKG_ROOT` set), GCC **14+** on Linux.
- **CMake minimum** is pinned twice: `CMakeLists.txt:14` (`cmake_minimum_required(VERSION
  3.30)`) and `CMakePresets.json:3-7` (`cmakeMinimumRequired 3.30.0`).
- **CUDA is a hard, versioned dependency**: `find_package(CUDAToolkit 12.8 REQUIRED)`
  (`CMakeLists.txt:479`). The project is declared `LANGUAGES CUDA CXX C` on the CUDA backend
  (`CMakeLists.txt:118`), version `0.5.3`.
- **Driver gate**: configure reads `nvidia-smi --query-gpu=driver_version` and hard-fails if
  the driver is `< 570` (`CMakeLists.txt:424-428`): "CUDA Toolkit 12.8 requires driver >=
  570." The README repeats this (`README.md:94`).
- **Standards**: `CMAKE_CXX_STANDARD 23`, `CMAKE_CUDA_STANDARD 20` (`CMakeLists.txt:390-391`).
- **Arch auto-detection** (`CMakeLists.txt:409-440`): configure runs `nvidia-smi
  --query-gpu=compute_cap`; for `nvcc < 13.1` it sets `LichtFeld-Studio_CUDA_ARCH` to
  `native` (`:434`), otherwise it strips the dot from the detected cap (`:432`). With no
  `nvidia-smi` (CI) it warns and defaults to `8.6` / arch `86` (`:437-439`). The resolved arch
  is forced into `CMAKE_CUDA_ARCHITECTURES` (`CMakeLists.txt:642-643`).
- **PTX-only / portable path** (`CMakeLists.txt:387-388, 447-463`): `BUILD_CUDA_MIN_SM`
  (default `75`) plus `-DBUILD_PORTABLE=ON` emits `${SM}-virtual` PTX that JITs at runtime;
  the comment enumerates `75=Turing, 80=Ampere, 86=GA102, 89=Ada, 90=Hopper`
  (`CMakeLists.txt:387`). **Ada / L4 is compute capability 8.9.**
- **Presets** (`CMakePresets.json`): the `build` preset is Release, Ninja generator,
  `binaryDir ${sourceDir}/build`, `BUILD_TESTS=OFF`, `ENABLE_COMPILER_CACHE=ON`, and
  "one locally detected CUDA architecture"; `debug` inherits it. Build presets pin `jobs: 6`.
- **vcpkg manifest** (`vcpkg.json`): manifest-mode, `builtin-baseline`
  `c3867e714dd3a51c272826eea77267876517ed99`. Core deps include cppzmq, curl, args, assimp,
  ffmpeg (with `nvcodec` on `!osx`), freetype, glm, libarchive (bzip2/lzma/zstd), libdeflate,
  libplacebo, libwebp, nanobind, nlohmann-json, openimageio, python3+extensions, rmlui+svg,
  sdl3+vulkan, spdlog, tbb, vulkan(+loader/vma/volk), glslang, shader-slang, usd, xxhash,
  zstd. A `tests` feature adds `gtest`; a `vulkan-validation` feature adds the validation
  layers (dev only).
- **Linux GUI-backend gate** (`docs/building_and_distribution.md:45-65`): configure fails
  early unless a usable X11 **or** Wayland stack is present, because SDL3 otherwise builds a
  binary that dies at startup with `No available video device`. A deliberately headless build
  passes `-DLFS_ENFORCE_LINUX_GUI_BACKENDS=OFF`.
- **Reference container** (`docker/Dockerfile`): `nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04`,
  gcc/g++/gfortran-14, ninja-build, nasm, autoconf-archive, vcpkg cloned + bootstrapped,
  CMake `4.0.3` installed from the Kitware .sh (`:107-110`). This is the canonical "what a
  clean build box needs" list.
- **Headless training already exists**: `--headless` is a real flag
  (`src/core/argument_parser.cpp:79`), the CLI examples show
  `lichtfeld-studio --headless --resume session.licht`
  (`src/core/argument_parser.cpp:309`), and there is an `app/headless_run_coordinator.hpp`
  plus `tests/test_headless_run_coordinator.cpp`. The outer train loop is
  `Trainer::train(std::stop_token)` at `src/training/trainer.cpp:7540`; a single optimization
  step is `Trainer::train_step` at `src/training/trainer.cpp:5456`.
- **Outputs**: PLY export via `save_ply(...)` (`src/io/include/io/exporter.hpp:59`), default
  stem `splat_<ITER>.ply` (`--output-name` overrides it,
  `src/core/argument_parser.cpp:341`); `.licht` project snapshot via `--save-project-at-iter`
  → `<output>/project.licht` (`src/core/argument_parser.cpp:480-487`); `.resume` checkpoints
  consumed/produced through `--resume` (`src/core/argument_parser.cpp:330`,
  fixture `tests/checkpoint_fixture.hpp` writes `checkpoint.resume`).
- **Default strategy** is `mrnf` (`src/core/include/core/parameters.hpp:159`); registry in
  `src/training/strategies/strategy_factory.cpp:31`. Default `iterations = 30000`
  (`src/core/include/core/parameters.hpp:125`).

## What we take / change

**Take, unchanged:** the stock CUDA build (`build` preset), the `--headless` training path,
COLMAP-binary ingestion, `.ply` / `.licht` / `.resume` outputs, and the whole vcpkg manifest.
We do **not** patch LichtFeld sources for this unit — "as-is" is the point. All ARACHNID
adaptation happens *around* the binary (front-end, sidecars, L4 job runner, Viewer) as
covered by the other units.

**Change vs upstream defaults on the L4:**

1. **Pin the arch explicitly to `89`** rather than trusting auto-detection. The L4 is Ada, CC
   8.9. Auto-detect resolves to `native` on `nvcc < 13.1` (`CMakeLists.txt:434`), which is
   correct but non-reproducible across VMs. For golden runs we want a named, stable target,
   so we pass `-DCMAKE_CUDA_ARCHITECTURES=89` at configure time. (This is honored:
   `CMakeLists.txt:642-643` only *forces* the detected value when `LichtFeld-Studio_CUDA_ARCH`
   is set, and an explicit cache value from the command line wins for the CUDA targets that
   read `CMAKE_CUDA_ARCHITECTURES`.)
2. **Headless configure**: the L4 has no display, so we pass
   `-DLFS_ENFORCE_LINUX_GUI_BACKENDS=OFF` (`docs/building_and_distribution.md:65`) OR run
   under `xvfb-run`. We prefer the OFF flag for the training box; keep GUI backends only on a
   workstation used for the visualizer.
3. **Retire Brush**: `splat_all_v2` stops shelling out to the Brush binary and instead submits
   an L4 job (see §6). Brush's COLMAP-model autodiscovery is replaced by the explicit
   `poses/sparse/0` contract path.

**Do NOT do now (deferred to the Metal port):** any Metal/MPS backend work, any change to the
in-house tensor lib, any attempt at bitwise cross-GPU determinism. The CUDA-on-L4 trainer we
ship here is precisely the reference the Metal port will be graded against.

## Design

### 1. Build box provisioning (L4 = `atl4s-l4-vm-1`, 34.47.6.187)

Mirror the Dockerfile package set (`docker/Dockerfile:8-56`) and the CI apt list
(`docs/building_and_distribution.md:52-58`):

```bash
sudo apt install \
  git curl unzip cmake gcc-14 g++-14 ccache ninja-build zip tar pkg-config \
  python3 python3-dev libxinerama-dev libxcursor-dev xorg-dev libglu1-mesa-dev \
  libwayland-dev libxkbcommon-dev libegl-dev libdecor-0-dev libibus-1.0-dev \
  libdbus-1-dev libsystemd-dev libgtk-3-dev nasm autoconf autoconf-archive \
  automake libtool
# CUDA 12.8+ toolkit + driver >=570 already present on the L4 (verify: nvidia-smi)
git clone https://github.com/microsoft/vcpkg ~/vcpkg && ~/vcpkg/bootstrap-vcpkg.sh -disableMetrics
export VCPKG_ROOT=$HOME/vcpkg && export PATH=$VCPKG_ROOT:$PATH
```

CMake 3.30+ is the floor (`CMakeLists.txt:14`); the container installs 4.0.3, which is fine.
`gcc-14` is mandatory (`docs/building_and_distribution.md:9`). `libgtk-3-dev` is required even
though we build headless because `nativefiledialog-extended` is compiled from source against
GTK (`docs/building_and_distribution.md:60-62`).

Prefer building **inside the repo's own container** (`docker/run_docker.sh`,
`docker/docker-compose.yml`) so the toolchain matches upstream exactly; the bare-metal path
above is the fallback when we want the binary on the host for the L4 job runner /
`splat_all_v2` train stage to invoke directly.

### 2. Configure & build (recommended preset)

```bash
cd ~/arachnid-lichtfeld
# Golden/production configure: named arch, headless, tests off, ccache on.
# --preset build already fixes the Ninja generator and binaryDir=build; layer -D overrides on top.
cmake --preset build \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DLFS_ENFORCE_LINUX_GUI_BACKENDS=OFF
cmake --build build -j "$(nproc)"     # preset pins jobs:6; -j overrides for the L4
./build/LichtFeld-Studio --help
```

The `build` preset already sets `CMAKE_BUILD_TYPE=Release`, `BUILD_TESTS=OFF`,
`ENABLE_COMPILER_CACHE=ON`, Ninja, and `binaryDir=build` (`CMakePresets.json:9-21`). We layer
the two overrides above on top. Expect the arch banner
`CUDA: native (89)` / `CUDA Archs: 89` from `CMakeLists.txt:468, 1380`.

For a **portable** artifact that runs on any Ada+ box without a matching toolkit, add
`-DBUILD_PORTABLE=ON` (PTX-only, `BUILD_CUDA_MIN_SM=80` or `89`,
`CMakeLists.txt:447-463`); native is faster to compile and is the default for the L4 trainer.

### 3. Headless run feeding the `poses/` contract

A front-end (colmap-tuned | gsfm | depthfirst) has already emitted a `<site>/` directory in
the shared layout (`CONTRACT.md`, "The `poses/` output contract"):

```
<site>/images/  sparse/0/{cameras,images,points3D}.bin  depth/%04d.png  conf/%04d.png
        meta/{geo.json,frames.json}
```

The production training invocation:

```bash
./build/LichtFeld-Studio --headless \
  -d /data/<site> -o /out/<site> \
  --strategy mrnf --iter 30000 \
  --use-depth-loss --depth-loss-weight <w> --depth-loss-mode <mode> \
  --save-project-at-iter 7000 --save-project-at-iter 30000 \
  --eval
```

- `-d/--data-path` and `-o/--output-path` (`src/core/argument_parser.cpp:339-340`) point at
  the contract dir and the output dir.
- LichtFeld's COLMAP loader ingests `sparse/0/*.bin` directly (`CONTRACT.md` glossary; loader
  registration `src/io/loader_service.cpp:32`) — no autodiscovery, we hand it the exact path.
- `--use-depth-loss` / `--depth-loss-weight` / `--depth-loss-mode`
  (`src/core/argument_parser.cpp:60-62`) consume `depth/` + `conf/`. The full supervision
  wiring (which loss reads which sidecar) is owned by
  `docs/10-lichtfeld/training-losses-hookpoints.md` and the sidecar plumbing by
  `docs/10-lichtfeld/io-and-dataset-contract.md`; this doc only fixes the invocation.
- `--strategy mrnf` is the default (`parameters.hpp:159`); named here for reproducibility.

### 4. Expected outputs / checkpoints

| Artifact | How | Anchor |
|---|---|---|
| `splat_<ITER>.ply` | final + interval PLY export | `exporter.hpp:59`; stem `argument_parser.cpp:341` |
| `project.licht` | `--save-project-at-iter N` → `<output>/project.licht` | `argument_parser.cpp:480-487` |
| `checkpoint.resume` | resumable checkpoint (LFKP stream) | `argument_parser.cpp:330`; `tests/checkpoint_fixture.hpp:17-19` |
| eval images / PSNR | `--eval` (+ comparison images unless `--no-save-eval-images`) | `argument_parser.cpp:476-477` |

The `.ply` is what the mesher (`docs/30-pipeline/meshing-pipeline.md`) and the Viewer
consume (stripped PLY/splat + THERMAL toggle — `CONTRACT.md` glossary / Viewer fence);
the `.licht`/`.resume` are what let a run be paused, inspected, and re-entered — the exact
capability Brush lacked.

### 5. Golden-run capture (the parity oracle)

A **golden run** is a fully-pinned training run on the L4 whose byte-level outputs we archive
so the future Metal port can be graded against them. LichtFeld has no single `--seed` CLI
flag today (only `--random` toggles random point init,
`src/core/argument_parser.cpp:53`), so determinism is achieved by pinning *every* input:

**Pin list**
1. **Fixed init geometry**: `--init <fixed sparse points3D>` with `--random` OFF, so the
   starting cloud is identical every run.
2. **Fixed hyperparameters**: `--strategy mrnf --iter 30000` and an explicit `--config` JSON
   (`argument_parser.cpp:342`) so no default drifts between builds.
3. **Fixed arch/toolchain**: arch `89`, recorded CUDA Toolkit version
   (`CMakeLists.txt:582` prints it), driver version (`:423`), and the vcpkg baseline
   `c3867e71…` (`vcpkg.json:2`). The build stamp string (`CMakeLists.txt:212`) already
   concatenates version|commit|build-type|compiler|CUDA|arch|triplet — archive it verbatim.
4. **Fixed dataset**: a small, checked-in fixture site. `make_splat_sample.py` is prior-art
   fixture glue only (`CONTRACT.md` Viewer fence) — not the product Viewer UI.

**Capture procedure**
```bash
# seed = fixed init + fixed config + arch 89; run under the L4 job runner / splat_all_v2
./build/LichtFeld-Studio --headless \
  -d /data/golden/<fixture> -o /out/golden/<fixture>-r1 \
  --config /golden/mrnf_30k.json --init /golden/init.ply \
  --save-project-at-iter 7000 --save-project-at-iter 30000 --eval
# archive: splat_30000.ply, project.licht, checkpoint.resume, eval PSNR/SSIM, build-stamp
sha256sum /out/golden/<fixture>-r1/*.ply /out/golden/<fixture>-r1/*.licht > golden.sha256
```

**Extend `tests/cuda_fixtures/` with a golden-dump mode.** Today `tests/cuda_fixtures/`
holds only negative-compile TU fixtures (e.g. `device_fault_negative_result.cu`) and
`tests/checkpoint_fixture.hpp` writes `checkpoint.resume` fixtures via
`serialize_checkpoint(...)`. The golden-run work adds a *dump* fixture: a gated test target
that runs a fixed micro-training on the L4 and writes a canonical numeric dump (per-Gaussian
xyz/opacity/SH at iter N + final PSNR) alongside the `.resume`, so the Metal port's parity
test (`docs/30-pipeline/parity-and-e2e-verification.md`) can diff against it with a tolerance
budget rather than expecting bit-exactness. The dump is produced **once, on the CUDA L4**, and
committed as the reference; it is never regenerated by the port.

### 6. Triggering a run from `splat_all_v2` / the L4 job runner

Training is kicked by **`splat_all_v2` on the L4** (or a thin L4 job runner that shells the
same headless CLI). That path replaces Brush. It is **not** triggered from
`https://arachnid-flight.vercel.app`, the FLOW studio rail, or `:8797` `/api/studio/*`
POST job APIs (`CONTRACT.md` Viewer fence).

```
splat_all_v2 / L4 job runner  ──▶  LichtFeld-Studio --headless -d … -o …
         ▲                                      │
         └──── poll status / stream stdout ◀────┘  (logs, unlike Brush)
```

**Viewer (separate):** a stripped point-cloud / splat view plus a THERMAL toggle that
recolors the same RGB geometry from boresight-warped thermal appearance. Cite (do not
graft) `orin-drone/flight-ui-static/static/scan-viewer.js` /
`__arachnidSetThermal`. Host locally on `:8797` **only as a file server** for that Viewer
+ pipeline artifacts (`poses/`, trained PLY/SOG/SPZ, optional thermal appearance) — never
as an engine console that POSTs training jobs. `make_splat_sample.py` is prior-art fixture
glue only, not the product UI.

How `splat_all_v2` sequences pose → train → mesh with `.done` gates, and which automation
surface (headless CLI vs MCP `:45677` vs nanobind) owns each stage, lives in
`docs/10-lichtfeld/automation-console-integration.md` — this doc defines *what* the L4
runner invokes (§3) and *what it gets back* (§4), not the wiring. Reuse the
`splat_all_xt2.sh` `.done`-flag scaffold (`CONTRACT.md` "Existing ARACHNID assets"); only
the trainer stage swaps Brush → LichtFeld.

### 7. NVIDIA deps that are fine on the L4 (would block a Metal port)

Because this trainer is CUDA-on-L4, we can freely use the NVIDIA-only paths that the Metal
port must later replace:

- **nvImageCodec** — vendored at `external/nvImageCodec` (`cmake/BuildStats.cmake:42-43`);
  GPU JPEG/JPEG2000 decode for fast dataset loading.
- **ffmpeg `nvcodec`** — enabled on `!osx` (`vcpkg.json:15-19`); GPU video decode for the
  video→frames front-end.
- **ONNX Runtime CUDA EP** — `cmake/SetupOnnxRuntime.cmake` pins ORT `1.23.2` and ships
  `libonnxruntime_providers_cuda.so`; `src/preprocessing/preprocess.cpp:751-754` constructs
  `OrtCUDAProviderOptions` and calls `AppendExecutionProvider_CUDA`. This powers the
  `preprocess` subcommand's depth/normal priors (`argument_parser.cpp:301`) — usable now on
  the L4, on the Metal port it becomes CoreML/MPS EP.

Note these as **explicitly acceptable** here; they are the load-bearing NVIDIA dependencies
the Metal port inventory (`docs/00-overview/FUTURE-metal-port.md`) must enumerate.

## Interfaces & contract touchpoints

- **Reads** the full `poses/` contract dir: `images/`, `sparse/0/{cameras,images,points3D}.bin`
  (via `-d`), `depth/%04d.png` + `conf/%04d.png` (via `--use-depth-loss`). `meta/geo.json` and
  `meta/frames.json` are read by the front-end/mesher, not the trainer directly.
- **Writes** `splat_<ITER>.ply`, `project.licht`, `checkpoint.resume`, eval images into `-o`.
- **LichtFeld CLI flags driven**: `--headless`, `-d/-o`, `--strategy`, `--iter`,
  `--use-depth-loss`/`--depth-loss-weight`/`--depth-loss-mode`, `--save-project-at-iter`,
  `--save-project-path`, `--eval`, `--config`, `--init`, `--random`, `--output-name`,
  `--resume` (all in `src/core/argument_parser.cpp`).
- **CMake knobs**: `--preset build`, `-DCMAKE_CUDA_ARCHITECTURES=89`,
  `-DLFS_ENFORCE_LINUX_GUI_BACKENDS=OFF`, `-DBUILD_PORTABLE=ON` (optional),
  `-DBUILD_CUDA_MIN_SM=…` (portable only).
- **Reuses ARACHNID scripts**: `splat_all_v2` / L4 job runner for the train stage;
  `splat_all_xt2.sh` `.done`-gate scaffold under
  `arachnid-ops/apps/engine/scripts/segment-align/` (`CONTRACT.md`).
  `make_splat_sample.py` only as prior-art fixture glue for golden datasets — not Viewer UI.
- **Viewer touchpoint**: loads real `poses/` + trained splat/mesh (PLY/SOG/SPZ) and optional
  thermal appearance; THERMAL toggle only. No arachnid-flight / FLOW / `:8797` studio job API.
- **Downstream docs**: L4 automation / stage surfaces →
  `docs/10-lichtfeld/automation-console-integration.md`; parity/e2e gates →
  `docs/30-pipeline/parity-and-e2e-verification.md`; supervision losses →
  `docs/10-lichtfeld/training-losses-hookpoints.md`; sidecar loaders →
  `docs/10-lichtfeld/io-and-dataset-contract.md`.

## Risks & open questions

- **No CLI seed flag.** Determinism relies on fixed init + config + arch + toolchain, not a
  single `--seed`. Full run-to-run bit-identity on one GPU is likely but unverified; the
  golden-dump parity test therefore uses a **tolerance budget**, not bit-exactness. Whether to
  add a real `--seed` to the fork later is an open question (would be a source patch → outside
  "as-is").
- **Arch override interaction.** We pass `-DCMAKE_CUDA_ARCHITECTURES=89`, but
  `CMakeLists.txt:642-643` *force*-sets that cache var from the detected value when
  `LichtFeld-Studio_CUDA_ARCH` resolves. On the L4 detection yields `89`/`native` anyway, so
  the values agree; if they ever disagree the FORCE wins — verify the configure banner
  (`CMakeLists.txt:1380`) prints `89` before trusting a golden run. Needs a smoke check on
  first build.
- **Headless SDL3 gate.** If `-DLFS_ENFORCE_LINUX_GUI_BACKENDS=OFF` is forgotten on a
  display-less L4, configure fails (or the binary dies with `No available video device`).
  `xvfb-run` is the fallback but adds a moving part; prefer the flag.
- **cuDNN / LibTorch.** cuDNN 9 is a runtime dep (`docs/building_and_distribution.md:6`).
  LibTorch is required **only** to configure the *test* build (it is the numeric oracle,
  `docs/building_and_distribution.md:100-120`), not the trainer — do not install it on the
  production trainer box unless we also want to run the C++ test suite there.
- **L4 operational reality.** `CONTRACT.md` names the L4 `atl4s-l4-vm-1` / 34.47.6.187; the
  live ops details (current static IP, SSH key, recurring cost-stop that leaves the VM
  powered off, read-only deploy key) live in the `meshworker-l4-deploy` memory and differ from
  the contract's placeholder address — reconcile against that memory before an actual deploy.
  A stopped VM is the single most common failure mode.
- **Build time / disk.** A cold vcpkg manifest build (ffmpeg, usd, openimageio, sdl3, …) is
  long and disk-hungry; budget the L4 accordingly or build in the repo container and cache the
  vcpkg binary cache.

## Citations

- `~/dev/arachnid-lichtfeld` (fork, branch `metal-port`) — all `file:line` below verified there:
  - `CMakeLists.txt:14` cmake_minimum_required 3.30; `:118` project LANGUAGES CUDA CXX C v0.5.3;
    `:212` build-stamp string; `:387-388` SM comment + `BUILD_CUDA_MIN_SM`; `:390-391` C++23/CUDA20;
    `:409-440` arch auto-detect; `:424-428` driver ≥570 gate; `:447-463` PTX-only/portable;
    `:479` `find_package(CUDAToolkit 12.8 REQUIRED)`; `:582` prints toolkit version;
    `:642-643` force `CMAKE_CUDA_ARCHITECTURES`; `:1380` CUDA Archs banner.
  - `CMakePresets.json:3-7` cmake min 3.30.0; `:9-21` `build` preset; `:33-44` jobs:6.
  - `vcpkg.json:2` builtin-baseline; `:3-90` deps; `:15-19` ffmpeg nvcodec `!osx`; `:91-97` tests feature.
  - `docs/building_and_distribution.md:5-9` prereqs; `:45-65` Linux GUI-backend gate;
    `:52-58` apt list; `:60-62` libgtk-3-dev; `:69-89` native/portable builds; `:100-120` LibTorch test oracle.
  - `docker/Dockerfile:1-2` CUDA devel base; `:8-56` packages; `:101-110` vcpkg + CMake 4.0.3.
  - `src/core/argument_parser.cpp:53` `--random`; `:60-62` depth-loss flags; `:79` `--headless`;
    `:299-320` subcommands/examples; `:330` `--resume`; `:339-341` `-d/-o/--output-name`;
    `:342` `--config`; `:343` `--init`; `:370` `--iter`; `:476-477` `--eval`/eval images;
    `:480-487` `--save-project-at-iter`/path.
  - `src/core/include/core/parameters.hpp:125` default iterations 30000; `:159` default strategy mrnf.
  - `src/training/trainer.cpp:7540` `Trainer::train`; `:5456` `Trainer::train_step`.
  - `src/training/strategies/strategy_factory.cpp:31` strategy registry.
  - `src/io/include/io/exporter.hpp:59` `save_ply`.
  - `src/io/loader_service.cpp:32` loader registration (COLMAP ingest).
  - `src/app/include/app/headless_run_coordinator.hpp`; `tests/test_headless_run_coordinator.cpp`.
  - `tests/checkpoint_fixture.hpp:17-19` `checkpoint.resume` fixture.
  - `tests/cuda_fixtures/device_fault_negative_result.cu` (current fixture content).
  - `cmake/BuildStats.cmake:42-43` nvImageCodec external module.
  - `cmake/SetupOnnxRuntime.cmake:7,29-35` ORT 1.23.2 + CUDA provider libs.
  - `src/preprocessing/preprocess.cpp:751-754` `OrtCUDAProviderOptions` / `AppendExecutionProvider_CUDA`.
- `CONTRACT.md` — problem statement, `poses/` output contract, glossary
  (Trainer/Viewer/L4), Viewer fence, existing-assets list, LichtFeld architecture anchors.
- `docs/10-lichtfeld/automation-console-integration.md` — `splat_all_v2` / L4 runner +
  MCP/nanobind stage surfaces (referenced; must respect the same Viewer fence).
- `docs/30-pipeline/parity-and-e2e-verification.md` — golden-run parity gates (referenced).
- `orin-drone/flight-ui-static/static/scan-viewer.js` — Viewer + THERMAL toggle source
  (cite only; do not graft the flight site).
- `~/.claude/plans/we-are-having-so-snoopy-alpaca.md` — program plan (prior art).
- Memory `meshworker-l4-deploy.md` — live L4 SSH/IP/cost-stop conventions.
