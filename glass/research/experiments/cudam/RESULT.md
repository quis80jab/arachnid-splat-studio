# CUDAM: real-device experiment result

**Stock CUDAM does not reach CUDA-to-Metal translation. Its emitted warp helpers demonstrably produce wrong GPU results.** A small restricted helper correction works on the tested M1 Pro cases, but the project remains blocked by missing/inconsistent AST definitions. This is not a working CUDAM backend or a neural-network compatibility result.

Experiment date: September 11, 2026 local time (September 12 UTC). Upstream [MEHDI342/CUDAM](https://github.com/MEHDI342/CUDAM/tree/8ca0c3b728770ac68f9af8c1462c35d14fb957a0) was cloned at current HEAD **8ca0c3b728770ac68f9af8c1462c35d14fb957a0**. `source/` is pristine; `repaired/` holds isolated edits. Exact commit metadata is in `logs/commit.txt`; an offline source archive and SHA-256 manifest are retained.

## Measured results

| Probe | Result | Evidence |
|---|---|---|
| Stock local install | Fails: no `.egg-info` directory; `setup.py` never calls `setup()` | `logs/stock_install.log` |
| Stock CLI and supplied example | Import failures before the original kernel is parsed | `logs/stock_cli.log`, `logs/stock_example.log` |
| Minimal packaging repair | Wheel builds and installs in local venv; installed CLI still fails on missing `core` import | `logs/repaired_packaging.log`, `logs/repaired_installed_cli.log` |
| Targeted import repairs | Fix logger `Any`, translator relative paths, and misplaced type-map import; next blocker is missing `CUDANode` (and other requested AST classes) | `logs/repaired_parser_deeper.log`, `logs/repaired_translator_deeper.log` |
| Exact upstream SIMD helper definitions, explicitly qualified caller | Real Metal execution completes; **2,634 wrong outputs / 3,996 checked**, nine cases | `logs/final_gpu_upstream.log` |
| Ordinary unqualified helper calls | Metal compile fails: `simd_ballot`, `simd_all`, `simd_any` collide with Metal builtins | `logs/final_gpu_unqualified.log` |
| Restricted corrected helpers | **0 wrong outputs / 3,996 checked**, nine cases, guards intact | `logs/final_gpu_candidate.log` |
| Handwritten vector control | **1,506 elements checked exactly**, zero error, seven lengths, guards intact | `logs/final_gpu_vector.log` |
| Conservative refusal patch | All 16 tested warp names explicitly rejected, including masked `_sync` variants | `logs/final_semantic_patches.log` |
| Full reproduction runner | Reproduces expected failures, restricted successes, and all four patch applicability checks | `logs/full_reproduction.log`, `reproduction.json` |

## What actually ran

Hardware: **Apple M1 Pro**, unified memory, 32-lane SIMD width queried from the real pipeline, 1,024 maximum threads per threadgroup. OS: macOS 26.2 (25C56). Xcode: 26.6 (17F113); clang 21.0.0. The handwritten Objective-C++ harness calls `MTLCreateSystemDefaultDevice`, compiles source through `newLibraryWithSource`, creates a compute pipeline, dispatches a command buffer, waits for completion, and compares every defined output with an analytical CPU oracle. The logs retain device registry ID, completion status and GPU timestamps. Timings are provenance, **not a performance benchmark**.

The original CUDA input is `inputs/vector_depth.cu`: `out[i] = a[i] * 0.25f + b[i]`, guarded by `i < n`. A separate libclang 18.1.1 syntax control parsed it with zero diagnostics using the small handwritten declarations in `inputs/cuda_parse_support.h`. This proves the fixture and libclang work; it does not exercise CUDAM's parser. **No CUDAM-generated vector kernel was produced.**

`generated/upstream_simd_helpers.metal` is the exact returned string from upstream `KernelTranslator._generate_simd_utilities`, lines 985–1014, extracted with Python `ast.literal_eval`. Its hash and origin are in `generated/provenance.json`. The dispatch fixtures, CPU oracle, vector control and corrected helper bodies were written for this experiment. The explicit `::simd_*` caller selects the upstream definitions to expose their numerical behavior; the separate unqualified variant exposes the compile collision.

Warp tests cover all-false, all-true and mixed predicates across 32, 64 and 96 threads, with one, two or three SIMD groups in a single threadgroup. Values and mixed-predicate masks differ between groups to detect accidental cross-group results. Operations are ballot, all, any, shuffle-to-lane-7, shuffle-up-1, shuffle-down-1 and shuffle-xor-1. Invalid source-lane boundary outputs for up/down are **excluded**, so the count is 3,996 defined outputs. On the first mixed 32-thread case, ballot reports `0xffffffff` instead of `0x49249249`; all is wrong on 11 lanes and any on 21. Shuffle-to-7 returns 100 at lane 0 instead of 121.

The vector control tests lengths **1, 31, 32, 33, 127, 257, 1,025**, signed dyadic FP32 inputs, rounded-up 64-thread dispatches, every output, and 16 sentinel elements beyond the valid range. All outputs equal the CPU oracle exactly. This control establishes the local GPU/harness, not translator correctness.

## Repairs and boundary

- `patches/packaging-only.patch`: minimal setuptools metadata, package mapping and console entrypoint. Installation succeeds; import and translation remain broken.
- `patches/import-repair.patch`: three source import corrections. Diagnostic namespace mounting bypasses broken eager package initializers but fabricates no missing AST types. It reaches the absent `CUDANode` definition; `CUDAKernel`, `CUDAParameter` and other requested classes are also absent in the expected module. Repairing that class/API mismatch would exceed this bounded experiment.
- `patches/restricted-helpers-candidate.patch`: replaces the seven stubs with explicit Metal intrinsic wrappers and qualifies mapper outputs to avoid collisions. **Only the full, converged 32-lane uint32 cases and valid source lanes above are validated.** It is an experimental alternative, not the recommended compatibility default.
- `patches/reject-unsafe-warp.patch`: conservative alternative that raises `CudaTranslationError` for the 16 tested warp functions and refuses helper generation. This avoids silently emitting the known wrong implementations. Rejection was tested on isolated reviewed methods because the full package still cannot import.

Do not combine the two alternative semantic patches. Both apply individually to the pinned upstream source. Masked warp operations, divergent/inactive/partial groups, custom shuffle widths, out-of-range source lanes, other shuffle types, FP64, reductions, atomics, CUDA libraries and full framework/model execution remain unsupported or unverified. No NVIDIA runtime or device comparison was performed. No full LichtFeld or inference framework was built.

## Reproduce

From this directory, run:

```sh
./reproduce.sh
```

It requires the retained `.venv39/`, `source/` and `repaired/`. For a fresh environment on a Mac with `/usr/bin/python3` and Xcode, inspect and run `./bootstrap.sh` first. Bootstrap installs only pinned small tool dependencies into the local venv and clones the exact source revision. `requirements-repro.txt` records dependency pins; `commands.jsonl` contains exact argument arrays, statuses, timestamps and log paths. `commands.txt` also records early bootstrap attempts. The initial Homebrew Python 3.14/3.12 venv attempts failed because their `platform.mac_ver()` result was empty and ensurepip failed; the existing system Python 3.9.6 worked. No interpreter or system setting was changed.

**A zero reproduction exit code means the findings reproduced, not that CUDAM works.** `results.json` explicitly sets `cudam_end_to_end_translation_pass` to false. The runner expects upstream numerical failure (exit 10), the compile collision (exit 5), and import/packaging failures; it checks restricted controls separately.

All authored files, clones, venvs, caches, source and logs stay in this experiment directory. One Objective-C++ translation unit was compiled, with the runner setting `MAKEFLAGS=-j2`, `CMAKE_BUILD_PARALLEL_LEVEL=2`, and `OMP_NUM_THREADS=2`. No production app/LichtFeld edits, global installs, settings changes, private data uploads or model-weight downloads occurred.
