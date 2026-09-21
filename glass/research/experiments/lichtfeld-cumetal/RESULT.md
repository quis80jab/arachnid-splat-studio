# LichtFeld through CuMetal: production pruning passes; Adam and app integration blocked

Tested September 11 local / September 12 UTC, 2026 on **Apple M1 Pro**, macOS 26.2, LLVM **22.1.8** and the installed Metal toolchain. No downloads or installations. Compiler jobs were serial, within the requested **-j2** limit. This sidecar only wrote under `/Users/ben/work/splat-glass-mockup/research/experiments/lichtfeld-cumetal/`.

**Verified:** two actual LichtFeld Gaussian-pruning CUDA kernels compiled and executed on the Apple GPU. **Not qualified:** Adam, the LichtFeld application, the tensor runtime, or training.

## Source identity and relevance

- LichtFeld commit: `02f40876803a2cfb78c9602be2dc05a4e433280f`.
- CuMetal commit: `a67d5d31f517e6d41558baf09a5ca23ff593eeb3`; existing compiler/runtime, no source patch or rebuild.
- Compiler SHA256: `b0c2358b2e6fb905fc0f5e4c4db46f62182f48af06bbf1e5ed4090ea2894e795`.
- Original `src/training/kernels/pruning_kernels.cu` SHA256: `f6352a3ed69c1c08542d845b207da259b642b31f1d6f6f35fe7f9ffc153db756`.
- Original `adam_api.cu` SHA256: `b96644cd39c8e45d5384cab0d8110028a2049989d4803add1bc56fa8de8ff340`.
- All 17 snapshotted LF files were checked against both their initial hashes and the pinned Git objects. They remained unchanged. `artifacts/provenance.json` records all hashes, runtime hash, and before/after dirty-state listings. Parent work added other files during the experiment; no claim that the whole repository stayed unchanged.

The two kernels are `compute_dead_mask_kernel` (original lines 13–32) and `compute_near_zero_rotation_mask_kernel` (59–71). They compute actual boolean tensors used by `src/training/strategies/strategy_utils.cpp` at calls on lines 349 and 366. The source is included in the training target. These are production Gaussian validity/pruning operations, not a renamed vector-add example.

## Actual results

| Probe | Result and evidence |
|---|---|
| Entire unchanged pruning `.cu`, real LF headers, stock CuMetal device compilation | **PASS**, validated metallib with both production symbols. `logs/stock-pruning-device.log` |
| That exact stock metallib, standalone direct Metal harness | **PASS**, 134,748 output mask bytes matched exactly; 16 real M1 Pro GPU completions. `logs/stock-metallib-run.log` |
| Byte-for-byte extracted production kernel definitions, standalone CUDA harness through CuMetal runtime | **PASS**, same 134,748 outputs; 16 traces with `device=apple_gpu`, `provenance=generic_nvvm_lowering`, `launch_success=true`, positive durations. `logs/exact-pruning-cuda-run.log` |
| Complete original Adam `.cu`, real headers | **FAIL**, unsupported LLVM/NVVM intrinsic `__nv_min`. `logs/stock-adam-device.log` |
| Isolated Adam copy, one integer-min expression changed to a ternary | **FAIL**, next unsupported intrinsic `__nv_fast_logf`. No Adam numerical execution. `logs/adam-min-port-device.log`, `artifacts/adam-min.patch` |
| Complete original pruning host TU through stock executable driver | **FAIL**, driver forces C++17; real LF diagnostic headers use `consteval` and `requires`. `logs/stock-pruning-host.log` |
| Same host TU with isolated C++20 invocation adapter | Host/device compilation succeeds, **link fails** on four real `lfs_core` functions. No stubs supplied. `logs/stock-pruning-host-cxx20-opt.log` |

The first adapter attempt could not locate LLVM `opt` beside the adapter. An experiment-local symlink to the installed `opt` fixed discovery; the initial failure remains in `logs/stock-pruning-host-cxx20.log`. Exact original/effective Clang arguments are in `logs/clang-cxx20-invocations.jsonl`.

The runtime CUDA probe uses exact original device definitions and its own allocation, launch, synchronization, and checking harness. It does **not** call the LF host launchers. The separate stock-metallib run verifies code compiled from the whole unchanged translation unit. Neither harness replaces LF diagnostics or current-stream functions.

## Numerical/GPU gate

Eight synthetic fixture sizes: **0, 1, 37, 255, 256, 257, 1031, 65537**. Twenty repeating edge patterns cover opacity below/equal/above its threshold, zero and near-threshold quaternions, multiple quaternion components, NaN, positive/negative infinity, negative values and signed zero. All output bytes must equal an independent scalar CPU reference; no tolerance is used for these masks.

Both paths check prefix/suffix guard bytes, padded final blocks, output-buffer pointer offsets, and byte-for-byte unchanged input arrays including padding. Each path checks 2,048 guard bytes. The zero-size fixture deliberately dispatches a block to test the device bounds guard; the real LF host wrapper instead returns early for zero size.

**32 initial GPU dispatches**, all valid completion/timing evidence; CPU emulation explicitly disabled. The standalone Metal harness requires completed command buffers, no command errors, and positive GPU timestamps. `collect.py` strictly gates traces, device, kernel names, launch counts and numeric success before writing `logs/gpu-results.json`. One quick replay also passed; its evidence is preserved under `replays/20260912T012826980890Z/`.

These are synthetic input checks of real production kernels. No scene training, optimizer state update, performance benchmark, or full-app success is asserted. The stock device-only emitter printed `-ffp-contract=fast` despite requested `--fmad=false`; the mask cases passed, but float-training contraction semantics still need investigation.

## Next blockers for the parent build

1. **Adam lowering:** implement/validate CuMetal handling for integer `__nv_min`, then `__nv_fast_logf`; later errors may exist. The one-line local minimum port is insufficient.
2. **C++20 and real host linkage:** preserve C++20 in the executable driver, then integrate actual `lfs_core` implementations of `getCurrentCUDAStream`, `record_cuda_breadcrumb`, `cuda_sync_debug_enabled`, and `handle_cuda_launch_check_slow_path`. Current linker errors reflect the intentionally absent LF library, not proof those functions are unportable.
3. **Further qualification:** tensor libraries, CUB/Thrust, random-number paths, full rasterization/backward kernels, stream behavior and end-to-end training remain untested here. Check the observed contraction-flag discrepancy before float-sensitive qualification.

## Commands, replay, and changed files

`logs/commands.jsonl` contains every compile/run command array, working directory, scoped environment, exit status, duration and log path. Raw compiler diagnostics, generated MSL/LLVM, registration sources, object files, validated metallibs and executables are retained. No CUDA SDK is needed for these probes.

From this experiment directory, quick replay of the two GPU validations:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 reproduce.py
```

Rebuild both probes and recheck the stock/ported compatibility failures using the existing local toolchain:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 reproduce.py --compile
```

Replay verifies source/compiler/runtime hashes, uses a fresh directory, and fails if an expected compile outcome or GPU/numeric gate changes. The quick replay was executed; the full replay mode was syntax-checked, while each constituent compile command was executed separately as recorded above.

**Files changed:** only new files in this experiment. Authored drivers: `probe.py`, `prepare.py`, `collect.py`, `reproduce.py`. Harnesses/adapters: `src/pruning_fixture.hpp`, `src/pruning_cuda_probe.cu`, `src/pruning_stock_metal.mm`, `src/pruning_stock_host.cu`, `src/clang_cxx20.py`, and local `src/opt` symlink. Generated source: `src/pruning_device_exact.cuh` and four `src/adam-min-port/` files. Evidence: `snapshot/`, `artifacts/`, `logs/`, `replays/`, `results.json`, `RESULT.md`, and `FILES.sha256`. The file manifest enumerates retained files with hashes and symlink targets.

No edits to `/Users/ben/dev/arachnid-lichtfeld/`, the existing CuMetal tree, or global environment/settings were made by this sidecar.
