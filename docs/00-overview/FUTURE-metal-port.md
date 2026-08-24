# FUTURE: Metal port (tagged, out of scope now)

> **STATUS: DEFERRED / OUT OF SCOPE for the current build.** This is a condensed reference
> tag, not a work item. The near-term decision (see `CONTRACT.md`) is to adopt
> **LichtFeld-Studio as-is (CUDA, on the L4) as the trainer** and build the new front-end,
> depth bridge, and meshing around it. A full Apple-Silicon Metal port of the trainer is
> **not** being done now. This doc exists so the strategy and the known blockers are captured
> for later, and so the CUDA trainer we ship now is understood as this port's parity oracle.
> For the full detail, read the two prior-art files named in **Citations** — do not re-derive
> the plan here.

## Purpose

The trainer we ship (LichtFeld CUDA on the L4) fixes "video splats keep failing" without any
Metal work. But ARACHNID's edit/review surface is Apple hardware, and running the studio
natively on a Mac (unified memory, no L4 round-trip, LichtFeld's own Vulkan visualizer on
MoltenVK) is a real future want. This doc records *how* the port would be done and *what
blocks it on day 1*, so a later effort starts from measured facts rather than re-auditing
630k lines of C++/CUDA. It is a pointer and a warning label, nothing more.

**Viewer fence** (see `CONTRACT.md`): any "viewer" / MoltenVK / live-view language in this
doc means LichtFeld's in-process Vulkan/Slang splat visualizer under `src/visualizer/` —
orbit an L4-trained PLY, copy- or zero-copy splat snapshots. It is **not**
`https://arachnid-flight.vercel.app`, not the engine FLOW rail, maps/OSM, telemetry, or Ops
v2. The corpus Viewer (stripped point-cloud / splat + THERMAL toggle) is a separate surface.

## Current state

Upstream LichtFeld-Studio is C++23/CUDA-12.8, GPLv3, SDL3 + Vulkan 1.3 + RmlUi (ImGui removed,
PR #1395). It has its **own tensor library** (`src/core/tensor/`, no libtorch), a FastGS CUDA
rasterizer with a fused Adam *inside* the rasterizer backend, and a **Vulkan/Slang** splat
renderer whose forward path is already CUDA-free — CUDA only *produces* the splat data the
viewer consumes. Full subsystem map: `docs/00-overview/lichtfeld-subcomponent-inventory.md`.

The fork (`/Users/ben/dev/arachnid-lichtfeld`, branch `metal-port`) already carries
**uncommitted** working-tree edits that begin the port scaffolding (the `LFS_BACKEND` CMake
switch, the `project()` METAL language branch, the MoltenVK portability fix, the Apple-clang
arch-flag fix, ffmpeg `nvcodec` gated off on osx). As of re-inspection (2026-08-24) these are
working-tree changes, not commits, and **no `.metal` / `.mm` / MSL code exists yet** — the
scaffolding is real, the backend is not.

Because the working tree moves, several blockers the original plan listed as "day-1" are
**already partially addressed** in the fork. This doc flags each as [STILL OPEN] or
[ADDRESSED IN FORK] against what was actually on disk at inspection. **Always re-verify
`file:line` against the fork before acting** — the plan's older line numbers have drifted.

## What we take / change

**Take now: nothing.** The Metal backend is not built. We ship CUDA-on-L4.

**Take later (the strategy, unchanged):** two porting seams + a build-time device layer, and —
the key strategic pivot from the week-1 audit — **finish upstream's own Vulkan-native backward
rather than hand-writing Metal raster kernels**. LichtFeld already ships the backward/training
Slang shaders on disk, deliberately uncompiled ("Forward path only",
`src/rendering/rasterizer/vulkan/CMakeLists.txt:182`); upstream's `vulkan-elite-roadmap.md`
Phase 6 names the outcome as training on macOS via MoltenVK. So the smart path is
Slang→SPIR-V→MoltenVK for the rasterizer fwd/bwd, and the bespoke Metal effort concentrates on
the tensor library (Seam A) plus the Adam/SSIM/MCMC kernels and the device layer — a much
smaller surface than porting every raster kernel to MSL.

**Do NOT do (deliberately deferred):** any `.metal`/MSL kernels, MPS/MPSGraph shims,
AVFoundation ingest, CoreML masking EP, zero-copy `VK_EXT_metal_objects` interop, native Metal
replacement for LichtFeld's visualizer. All of this lives past M0 and is out of scope until
the port is greenlit. (Corpus Viewer / arachnid-flight are out of scope for this doc entirely
— see viewer fence above.)

## Design (condensed)

### The two seams + device layer

- **Seam A — the in-house tensor library** (`src/core/tensor/`, ~25k lines): one `Tensor`
  type, per-backend op implementations (pointwise / broadcast / reduce / matmul / random),
  eager, same signatures. matmul via MPS. The lazy IR layer is stubbed (eager-only). This is
  the largest and most ABI-sensitive seam.
- **Seam B — the kernel-launch level** for bespoke kernels (FastGS fwd/bwd, fused Adam, SSIM,
  depth/normal losses, bilateral grid, MCMC, densification, kmeans…): keep each module's host
  API header byte-identical and provide a sibling Metal implementation per CUDA file
  (`forward.cu` ↔ `metal/forward.metal`) so the trainer/strategies compile unchanged and
  L4-vs-Mac diffing stays mechanical.
- **Device layer** `lfs::gpu::{Device, Queue, Event, Arena}` with CUDA and Metal impls,
  selected at build time by the CMake **`LFS_BACKEND=CUDA|METAL`** switch. Support code:
  `metal-cpp` for the core backend; small Obj-C++ shims only where Apple frameworks demand it.
- Supporting pieces (all deferred): a warp→simdgroup compat header (`__shfl_*` →
  `simd_shuffle_*`, `__syncthreads` → `threadgroup_barrier`), a `packed_float3` `shared_types.h`
  with static_asserts on both sides (MSL `float3` is 16-byte aligned vs CUDA's packed 12), a
  custom MSL radix sort behind an `ISorter` interface, and `memory_arena` on
  `MTLStorageModeShared` unified memory.

```
                 LFS_BACKEND (CMake, build-time)
                 ┌──────────────┴──────────────┐
              =CUDA                          =METAL   (future)
                 │                              │
        lfs::gpu (CUDA impl)          lfs::gpu (Metal impl, metal-cpp)
                 │                              │
   Seam A: tensor ops .cu          Seam A: tensor ops .metal / MPS
   Seam B: fastgs/adam/ssim .cu    Seam B: sibling .metal kernels
                 │                              │
        viewer: Vulkan/Slang  ── same shaders ── viewer: Vulkan/Slang on MoltenVK
        (fwd compiled today; bwd on disk, uncompiled — finish this upstream)
```

### Milestones M0–M5 (one line each; full exit criteria in the plan)

- **M0** — `LFS_BACKEND` split, vcpkg on macOS, stub device layer, MoltenVK shell, PLY/COLMAP
  load, MCP+TCP compile. *Exit:* launch on Mac, orbit an L4-trained PLY at 60 fps/1080p.
- **M1** — real device layer + arena, tensor subset, radix sort v1, FastGS **forward** + SH +
  tile intersect + projection, golden-fixture harness. *Exit:* Metal forward matches CUDA
  golden (>45 dB PSNR).
- **M2** — FastGS **backward** + fused Adam, L1 + SSIM, remaining tensor ops, copy-based live
  view. *Exit:* train a 300-image scene e2e; final PSNR within 0.3 dB of CUDA; no NaNs/30k.
- **M3** — densification/pruning, MCMC + relocation, **depth_loss**, masks + ONNX, **bilateral
  grid**, AVFoundation ingest. *Exit:* parity vs L4 on a real drone dataset with
  masks+depth+bilateral on.
- **M4** — export (kmeans/morton/rad quant → PLY/SOG/SPZ). *Exit:* Mac exports round-trip vs
  L4, load in 3rd-party viewers.
- **M5** — Python plugins, zero-copy interop, sort v2, arena v2, fp16, profiling. *Exit:*
  training within 2–4× L4 wall-clock; plugins load.

Rough total from the plan: ~27–37 engineer-weeks (≈7–9 months solo). This is the single
biggest reason the port is deferred and the trainer is adopted as-is.

### The real day-1 blockers (verified against the fork, 2026-08-24)

| # | Blocker | Fork status | Anchor |
|---|---------|-------------|--------|
| 1 | `Device` is a **closed 2-value enum** — adding `METAL` is ABI-visible everywhere the enum is switched | [STILL OPEN] | `src/core/include/core/tensor_fwd.hpp:17` |
| 2 | `cudaStream_t` historically leaked into the **public tensor API** (and Python DLPack) | [ADDRESSED / REFACTORED IN FORK] — no longer present in any `src/core/include/core/tensor*.hpp`; verify the detail/impl surface before trusting this | (was `tensor_impl.hpp`, now absent) |
| 3 | `CUDA::cudart` / `CUDA::curand` linked **PUBLIC** on `lfs_core` → CUDA leaks transitively to every target | [STILL OPEN] | `src/core/CMakeLists.txt:127` |
| 4 | MoltenVK enumerates **no device** without the `VK_KHR_portability_enumeration` instance flag | [ADDRESSED IN FORK] — now enabled when available | `src/visualizer/window/vulkan_context.cpp:2135` |
| 5 | `VK_KHR_push_descriptor` **hard-required** on the hot path (throws if the proc addr is null) | [STILL OPEN] — unconditional requirement remains | `.../vulkan/src/gs_pipeline.cpp:295-300`, create bit `:1837` |
| 6 | `-march=native` breaks Apple clang on arm64 | [ADDRESSED IN FORK] — `APPLE` branch now uses `-mcpu=native` | `src/core/CMakeLists.txt:173-178` |
| 7 | `libsystemd` overlay port is **Linux-only** | [STILL OPEN] | `.github/overlays/libsystemd` |
| 8 | **ONNXRuntime hard-required** by preprocessing (masking) | [STILL OPEN] | `src/preprocessing/preprocess.cpp` |
| 9 | ffmpeg vcpkg feature **`nvcodec`** (NVIDIA video decode) | [ADDRESSED IN FORK] — gated `platform: "!osx"` | `vcpkg.json` ffmpeg features (was `:16`; now an object with `platform`) |
| 10 | `project(... LANGUAGES CUDA ...)` + `find_package(CUDAToolkit 12.8 REQUIRED)` force CUDA at configure time | [PARTIALLY ADDRESSED] — METAL branch drops CUDA from `project()`; CUDAToolkit still required on the CUDA path | `CMakeLists.txt:118` (CUDA) / `:121` (METAL) / `:479` |

Strategic finding restated: because the Vulkan/Slang **backward** shaders already exist on disk
(blocker-adjacent, not a blocker), the port's raster surface shrinks dramatically — finishing
upstream's Vulkan-native backward is preferred over writing Metal raster kernels
(`.../vulkan/CMakeLists.txt:182`; MoltenVK lacks `VK_EXT_shader_atomic_float` but
`slang/config.slang` already carries CAS emulation, per the plan). The two classic MoltenVK
killers — 64-bit atomics and `buffer_device_address` — are simply absent from the codebase.

## Interfaces & contract touchpoints

This doc **does not touch the `poses/` output contract** — it is downstream-neutral. Its only
live contract is the **parity oracle**: the CUDA-on-L4 trainer shipped now
(`docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md`) is what a future Metal backend must match.

- **Parity oracle:** golden fixtures generated on the L4 CUDA build (extend `tests/cuda_fixtures`
  with a seeded-RNG dump mode → `.npz` + manifest) become the per-kernel and full-run reference.
  Tiered tolerances: pointwise 1e-6 rel; reductions 1e-5; atomic-accumulated grads 1e-3 rel +
  0.1% outlier budget; stochastic kernels (MCMC/densification) compared distributionally.
  Integration tiers: single-step → 500-iter loss band → full-run PSNR within 0.3 dB. Keeping the
  `LFS_BACKEND=CUDA` path green via this same CI is what stops it rotting while Metal is deferred.
- **Cross-track interface the port would owe the research track** (flagged for M2/M3 if it ever
  runs, so the front-end/mesher docs can assume it): (1) camera-pose gradient backward path for
  PRISM-VO photometric polish; (2) depth/normal/confidence rendering with **pinned depth
  semantics** (median vs expected) consistent between training and meshing; (3) per-gaussian
  accumulator buffers (color var, normal var, depth consistency) exposed to the mesher;
  (4) dataset-loader extensions for the `depth/`, `conf/`, `meta/*.json` sidecars. None of these
  are built by this doc; they are the port's future obligations, listed so other docs know where
  the boundary sits.
- **No CLI flags / Python hooks / MCP tools are added by this doc.** The `LFS_BACKEND` CMake
  cache variable is the only new build-time surface, and it already exists in the fork.

## Risks & open questions

- **Scope is the whole risk.** 27–37 engineer-weeks is why this is deferred. The mitigation is
  structural: the CUDA trainer delivers all near-term value with zero Metal work.
- **Fork drift.** The working-tree scaffolding is uncommitted; if the branch is reset or
  rebased onto upstream, the `LFS_BACKEND` switch, the arch-flag fix, and the portability fix
  could vanish. Anyone reviving the port must re-verify every anchor in the blocker table —
  line numbers have already moved once since the plan was written.
- **cudaStream_t refactor is unconfirmed-complete.** It is gone from the public tensor headers,
  but the plan flagged ~170–190 real ops and DLPack exposure; the stream may still surface in
  detail/impl or Python paths. Do not assume the seam is clean without a fresh audit.
- **ssim.cu / backward float-atomic parity** remain the top *kernel-level* risks if Seam B is
  ever built (reference-SSIM-from-math first; tolerance/statistical parity for atomics).
- **Open decision:** if upstream ships Vulkan-native training first (their Phase 6), the
  bespoke Metal backend may never be needed beyond Seam A — re-evaluate the port's existence at
  that point rather than committing to the full M0–M5 track.

## Citations

- Prior art (full detail — read these, do not re-derive here):
  - `~/.claude/plans/we-are-having-so-snoopy-alpaca.md` — the 364-line program plan (two seams,
    device layer, M0–M5, week-1 audit, parity strategy).
  - `~/.claude/projects/-Users-ben-Library-Mobile-Documents-com-apple-CloudDocs-ARACHNID-Development/memory/lichtfeld-studio-design.md`
    — upstream architecture sketch (also cited from `CONTRACT.md`).
- LichtFeld fork anchors (re-verified 2026-08-24 at `/Users/ben/dev/arachnid-lichtfeld`,
  branch `metal-port`; **zero `.metal` / `.mm` kernel files on disk** — scaffolding only):
  - `src/core/include/core/tensor_fwd.hpp:17` — `enum class Device : uint8_t { CPU, CUDA }`.
  - `src/core/CMakeLists.txt:127` — `CUDA::cudart` / `CUDA::curand` PUBLIC on `lfs_core`.
  - `src/core/CMakeLists.txt:173-178` — `-march=native` guarded to `-mcpu=native` under `APPLE`.
  - `src/rendering/rasterizer/vulkan/CMakeLists.txt:182` — "Forward path only: trainer / backward
    shaders are not compiled here."
  - `src/rendering/rasterizer/vulkan/src/gs_pipeline.cpp:295-300` — `vkCmdPushDescriptorSetKHR`
    hard-required (throws on null proc addr); create bit at `:1837`.
  - `src/visualizer/window/vulkan_context.cpp:2135` — `VK_KHR_portability_enumeration` now enabled.
  - `CMakeLists.txt:97-104` — `LFS_BACKEND` cache var + validation; `:118` CUDA `project()`,
    `:121` METAL `project()`; `:479` `find_package(CUDAToolkit 12.8 REQUIRED)`.
  - `vcpkg.json` ffmpeg features — `nvcodec` gated `platform: "!osx"` (fork working tree).
  - `src/preprocessing/preprocess.cpp` — ONNXRuntime dependency for masking.
  - `.github/overlays/libsystemd` — Linux-only vcpkg overlay port.
  - `docs/METAL-PORT.md` — fork-local working notes (same strategy; status log).
- Upstream roadmap referenced by the plan: `docs/development/vulkan-elite-roadmap.md` Phase 6
  (Vulkan-native training on macOS via MoltenVK).
- Sibling docs: `docs/00-overview/lichtfeld-subcomponent-inventory.md` (subsystem map),
  `docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md` (the CUDA trainer = this port's parity oracle).
- `CONTRACT.md` — near-term decision (Metal DROPPED), glossary Viewer, viewer fence.
