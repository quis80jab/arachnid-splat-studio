# CUDA-to-Metal experiments on the Studio Mac

Executed September 11 local / September 12 UTC, 2026, on an **Apple M1 Pro**
with macOS 26.2 and the installed Xcode Metal toolchain. These are isolated
source builds and GPU experiments, separate from the production model runners.

**Result: selected CuMetal and CUDApple kernels execute correctly on this Mac.
CUDAM does not yet provide a working end-to-end translator. None of these tests
establishes local LichtFeld training or arbitrary CUDA-model compatibility.**

| Project | What actually ran | Outcome |
|---|---|---|
| [CuMetal](https://github.com/Lulzx/cuda-metal) | CUDA-source vector addition, original depth-to-XYZ kernel through 1080p, a real tank MCAP depth frame, shared-memory row reduction | Numerical checks and per-kernel Apple GPU provenance pass. No compiler/runtime source patch required; initialized its pinned VF64 dependency. |
| [CUDApple](https://github.com/thomaschlt/CUDApple) | Unedited generated Metal for vector addition and depth-affine conversion; repaired generated Swift host with explicit inputs | 108 native cases pass; 18 Swift-wrapper cases pass. A small host patch is retained. General parsing and index mapping remain limited. |
| [CUDAM](https://github.com/MEHDI342/CUDAM) | Stock install/CLI attempts, emitted lane helpers on the GPU, separately corrected helper controls | End-to-end translation blocked by missing/inconsistent modules and AST definitions. Stock helpers produce wrong numerical results. Restricted helper repairs pass; that does not repair the translator. |

## Reproducibility

Each directory contains pinned source, command logs, inputs, generated shaders,
patches where needed, CPU comparisons and machine-readable results:

- [CuMetal report](experiments/cumetal/RESULT.md),
  [results](experiments/cumetal/results.json),
  [reproduction](experiments/cumetal/reproduce.py).
- [CUDApple report](experiments/cudapple/RESULT.md),
  [results](experiments/cudapple/results.json),
  [reproduction](experiments/cudapple/reproduce.py).
- [CUDAM report](experiments/cudam/RESULT.md),
  [results](experiments/cudam/results.json),
  [reproduction](experiments/cudam/reproduce.sh).

Supervisor review reran CuMetal's vector plus real-tank checks, all 108 native
CUDApple cases, and CUDAM's expected failures plus restricted positive controls.
All findings reproduced. [Review record](experiments/supervisor/review.json).
For CUDAM, that explicitly means **translator pass = false**: its stock helpers
failed **2,634 of 3,996** numerical comparisons; the restricted correction passed
all 3,996. A successful reproduction process is not a successful compiler.

The source pins are CuMetal `a67d5d31f517e6d41558baf09a5ca23ff593eeb3`,
CUDApple `59f87574dbb25de95b5c02122a72edc86baa0b37`, and CUDAM
`8ca0c3b728770ac68f9af8c1462c35d14fb957a0`. The local LichtFeld fork, original
capture files and system environment were not modified. Builds were limited to
two CPU workers. No global CUDA shim or library-path override was installed.

## What CuMetal proved for reconstruction

The original kernel reads float depth with a row stride, applies scale/bias,
rejects invalid/range-excluded values, and writes camera-space XYZ plus validity.
Synthetic inputs include poisoned row padding, partial threadgroups, zero,
negative, NaN and infinite depth. Invalid outputs and output guards require
exact equality. Valid XYZ is compared with an independent scalar CPU oracle.
A direct Metal implementation provides an additional numerical/timing comparison.

The real-data check reads `/d455/depth` from the cached iPad tank recording,
preserving its recorded calibration and unit scale. It checks all **49,152
pixels**, including **14,194 invalid zeros**. Both backends pass, with maximum
coordinate error approximately **9.54e-7 m**. This checks camera-space arithmetic;
it does not validate the sensor calibration, pose registration, or a finished mesh.

The row-sum probe additionally exercises shared memory, barriers, partial lanes,
and padded strides. It is an original bounded primitive, not a qualified NN
layer, model, rasterizer or trainer.

**Do not infer a product speedup from kernel timings.** In this loaded-workstation
sample, CuMetal's 1080p GPU command took about 0.38 ms and a warm dispatch plus
synchronization took 0.58 ms. Upload + dispatch + readback took **74.3 ms**.
The deliberately unvectorized CPU oracle took 4.56 ms. These are different
measurement boundaries, not a fair optimized CPU/GPU throughput benchmark.
The existing synchronous copy path needs work before a production integration.

## What CUDApple proved, and what was repaired

An independent Objective-C++ harness supplied real nonzero inputs and validated
**857,124 outputs and 22,236 guard values** across 108 cases. The Metal shaders
were emitted by the unmodified translator. A retained host-only patch binds
integer/float scalars, bounds small-buffer debug reads, rejects unsupported
scalar types and makes caught errors return a failing status. Explicit callers
then exercised the patched generated Swift wrapper successfully.

The upstream demos initialize dimensions to zero and do not numerically validate
their output. Their successful exit status is not used as a correctness gate.
The host patch does not fix those demo inputs. Two ordinary source changes still
fail: `const float*` does not parse, and renaming the index to `pixel` produces
Metal with an undeclared identifier. Keep this limited to explicit source cases.

## Why CUDAM stays isolated

Minimal packaging/import fixes reach absent AST types rather than a working
translation. More seriously, its emitted all/any/ballot and shuffle helpers
return lane-local or constant values instead of the required cross-lane result.
Real mixed-lane GPU tests reproduce that defect. A restricted candidate using
Metal intrinsics passes the tested full-lane cases; a separate patch rejects
the unsafe helper path. These are component experiments, not general CUDA warp
semantics or a repaired compiler. Handwritten vector controls are labeled as
controls and are never counted as CUDAM-generated output.

## Consequences for Studio

1. **Depth/geometry:** CuMetal is now an executable candidate for selected
   source kernels. Next integration gate is a persistent-buffer worker that
   matches direct Metal and optimized CPU end-to-end, including transfer costs.
2. **NN/transformers:** keep the working MPS/CPU model adapters. Neither vector
   addition nor row reduction proves cuDNN, a PyTorch CUDA wheel, YOLO,
   SegFormer or Depth Anything can run through these translators.
3. **Playback and ROS/RealSense:** retain the indexed MCAP/bag readers. These
   compute experiments do not supply codec acceleration, ROS middleware,
   sensor USB transport or timestamp synchronization.
4. **Local LichtFeld:** full tensor/autodiff, backward rasterization, optimizer,
   CUDA libraries, build and graphics-interoperability closure remain untested.
   Keep the existing CUDA trainer dispatch. The complete Metal port remains
   parked; no production backend has been silently switched.

The [earlier source audit](ON-DEVICE-2026-09-11.md) remains useful for architecture
and licensing boundaries. This follow-up replaces its “no local execution”
limitation only for the specific experiments documented here.
