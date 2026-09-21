# CuMetal local experiment — PASS, bounded kernel evidence

Tested on **Apple M1 Pro (16 GPU cores), macOS 26.2**, on September 11 local time / September 12 UTC, 2026. This report describes our local executions. Upstream author CTest results are not local evidence and the upstream full test suite was not run.

- CuMetal source: `a67d5d31f517e6d41558baf09a5ca23ff593eeb3` from https://github.com/Lulzx/cuda-metal.
- VF64 submodule: `729021777455da72db8809d9ef1269c677d88b3f`.
- Release compiler/runtime built with **`-j2`**, LLVM 22.1.8 and the installed Apple toolchain. Initial configure failed because the source submodule was absent; fetching its pinned revision fixed configuration. **No compiler/runtime patch was needed**; `artifacts/source.patch` is empty.
- All files written for this experiment are in this directory. No production app or LichtFeld edit, global installation/settings change, model download, or private-data upload.

## Local numerical and GPU evidence

| Probe | Actual local result |
|---|---|
| Upstream CUDA vectorAdd | All **16,384** elements passed; actual M1 Pro GPU completion, `launch_success=true`; initial GPU duration **15,583 ns** |
| Original ARACHNID depth-affine + pinhole deprojection | All **10,755,632 float components** passed across 1×1, 37×1, 1031×1, 640×480, 641×479 and 1920×1080. Zero guard failures. All 60 dispatches have successful Apple-GPU provenance |
| Real saved tank depth | **49,152 pixels / 196,608 components** passed; **34,958 valid**, **14,194 zeros**. Maximum coordinate error **9.53674316e-7 m**. All 10 dispatches have successful Apple-GPU provenance |
| Original direct Metal comparison | Same six synthetic cases and real tank frame passed independently against the scalar oracle; all 70 command buffers completed with positive GPU timestamps |
| Optional original row-sum reduction, already completed | **1,257 row outputs**, five cases, exact dyadic sums; empty rows, 37/257/1031/769 columns, padded strides, masked lanes, 1 KiB shared memory and barriers. All five GPU launches succeeded. This qualifies only this reduction |

CuMetal traces name `Apple M1 Pro`, `device=apple_gpu`, `provenance=generic_nvvm_lowering`, `launch_success=true`, and positive GPU durations. CPU emulation was explicitly disabled. The log gate rejects missing launches, CPU fallback, failed completion, numerical failures, and missing PASS evidence.

The deprojection operation returns packed camera-coordinate X/Y/Z/valid. It exercises zero, negative, NaN, both infinities, 65535 sentinel, transformed-depth invalidation, mixed valid/invalid lanes, poisoned row padding, partial thread blocks and 128 untouched trailing guard floats. Positive-coordinate tolerance is `2e-5 + 2e-6*abs(reference)`; invalid outputs and validity flags must match exactly. The scalar CPU oracle uses independent double camera arithmetic, rounded to float32; its loop is deliberately unvectorized. GPU FMA contraction is disabled. Color association, distortion and camera/world transforms are outside this kernel.

## Timing — no production speedup established

**Concurrent parent UI/engineering work was running. System load was uncontrolled** (observed load averages included 9.44/10.92/15.76 and 6.67/9.67/14.62). These are bounded observations, not saturation tests or throughput benchmarks.

Preserved **initial 1920×1080 measurements** from `logs/deproject-run.log` and `logs/direct-run.log`:

| Measurement | CuMetal | Direct Metal |
|---|---:|---:|
| Resident GPU command duration, median | **0.38225 ms** | **0.374042 ms** |
| Warm dispatch + synchronize, median | **0.582333 ms** | **0.545208 ms** |
| Upload + launch/synchronize + output copy, one sample | **74.299166 ms** | **5.057333 ms** |
| Scalar CPU oracle, median | **4.557041 ms** | **4.758584 ms** |

Two warmups precede seven resident timing samples. Allocation, file decode, fixture generation and CPU checking are outside GPU timing. CuMetal wall dispatch timing includes its trace output; the direct implementation writes trace output after its timer. The copy figure is a single sample, not a percentile. The CPU oracle is not an optimized production implementation.

The initial GPU-only ratio was approximately **1.02× direct Metal** at 1080p; that observation does **not** satisfy an end-to-end production performance gate. In particular, **74.30 ms copied execution versus 0.582 ms resident dispatch and 4.557 ms scalar CPU** remains the practical concern. Source inspection found that synchronous `cudaMemcpy` stages the entire buffer and scans aligned words for embedded pointers (`source/runtime/rt/cuda_runtime.cpp`, around lines 3399–3444, helpers around 1313–1364). This is a plausible contributor, not a separately isolated causal measurement; it was not patched.

## Real frame provenance

Read-only export used the app's existing indexed MCAP reader and payload decoder:

- File: `/Users/ben/work/splat-glass-mockup/workspace/tank-test/ipad-may27-256-split/tank-real.mcap`.
- SHA256 verified in this run: `2985c79805552a69c2aaa0207569ee69325e0f0833a59bb62f91bb2d5ee6c8e9`.
- First `/d455/depth` message, exact timestamp **1779909273577651739 ns**; 256×192, raw uint16 depth. Raw-pixel hash and exact timestamp matched the preparation report.
- Raw depth SHA256: `dbcec307464a54387ffdfd7dcb8496ce6ff44878e18e9ded87d448a151642383`.
- Recorded scale **0.0010000000474974513 m/unit** and recorded intrinsics; bias zero. Valid raw range in this frame: 2666–24359. No synthetic holes or values added to the real frame.
- Source size and mtime were unchanged after reading. Full metadata, decoder hashes, exported original payload, and exact float conversion are retained in `artifacts/tank/`.

This establishes numerical execution of one recorded frame. It does not establish sensor accuracy, temporal alignment, scene reconstruction quality, or freshness of the original bag's inherited provenance.

## Review and reproduction

From this directory, quick review of vectorAdd + the real tank frame on both backends:

```sh
python3 reproduce.py --run-only --quick
```

Full rebuild and rerun (existing local dependencies; at most `-j2`):

```sh
python3 reproduce.py
```

Re-export the tank from the read-only source MCAP when desired:

```sh
python3 reproduce.py --run-only --quick --reexport-tank
```

Each replay writes a fresh `logs/repro-<UTC>/` directory with exact command arrays, scoped environment overrides, exit codes, wall times, raw logs and its own strict-gated `results.json`. It preserves this report's initial measurements. The retained real-frame export permits quick replay without re-reading the capture. Exporting again requires the existing app reader and local source MCAP.

Primary machine-readable evidence: **`results.json`**. Toolchain: `artifacts/environment.json`. Original CUDA/MSL, independent CPU fixture and direct Metal host: `src/`. Retained generated MSL, host LLVM/registration sources, metallibs and executables: `artifacts/`. Full source clone and build are retained.

**Decision:** proceed only with isolated, resident-buffer kernel evaluation if useful. This demonstrates two original CUDA kernels on the M1 Pro, not a complete NN runtime or trainer. No PyTorch/CUDA wheels, cuDNN model, atomics-heavy trainer, backward rasterizer, optimizer, Vulkan interop, or full LichtFeld port is qualified. No CUDAM or CudApple result is asserted by this sidecar.
