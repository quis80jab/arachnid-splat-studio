# CUDApple experiment result

**Native Metal correctness passed for two small translated kernels. The upstream demo's success messages did not validate computation. General CUDA/trainer compatibility remains blocked.**

Tested on 2026-09-12 UTC (2026-09-11 local), Apple M1 Pro, 16 GPU cores, unified memory, macOS 26.2 build 25C56. Runtime device registry ID: 4294969608; Metal thread execution width: 32; maximum 1,024 threads per group. Device evidence is in `native-results.json` and `logs/device-system.log`.

Source: [thomaschlt/CUDApple](https://github.com/thomaschlt/CUDApple), pinned to [59f87574dbb25de95b5c02122a72edc86baa0b37](https://github.com/thomaschlt/CUDApple/commit/59f87574dbb25de95b5c02122a72edc86baa0b37), the current checkout fetched for this experiment. That commit is dated 2025-06-10. `source-commit.json`, `repository.json`, and `SOURCE_COMMIT.txt` preserve provenance.

## Stock path: builds, launches, but does not validate

The unmodified Rust source built with `cargo build --locked -j 2` in 35.4 seconds, including small crate downloads. The README's `--run` route compiled Swift and launched native Metal for both vector and depth-affine inputs; both commands exited zero.

That is **not a correctness pass**. The generated demos initialize their arrays to zero and pass `dim = 0` / `n = 0`. Every GPU thread skips the guarded body. The depth demo also omits its float `scale` and `bias` bindings. The demos print only a few outputs and do no elementwise CPU comparison. Their generated `main.swift` also catches errors without setting a failing exit status.

Exact evidence: `logs/stock-vector-run.log` shows `Buffer 3 (UInt32): 0`; `logs/stock-depth-run.log` shows `Buffer 2 (UInt32): 0`, and only three buffers for a five-buffer shader. Original generated source and Swift hosts are preserved in `generated/stock-vector/` and `generated/stock-depth/`. The unmodified translator binary is retained as `bin/cudapple-stock`.

## Actual GPU correctness

`Probe.mm` is a **handwritten Objective-C++ support harness**. It loads CUDApple's unedited generated `.metal` files, compiles them with native Metal (MSL 2.4, fast math disabled), binds explicit inputs and scalars, dispatches the GPU, waits for completed command buffers, and checks every output plus guard regions and unchanged input buffers.

The CPU oracle compiles the **exact same original CUDA bodies** as C++ with synthetic `blockIdx`, `blockDim`, and `threadIdx`; the CPU compile disables floating-point contraction. No CUDA compiler, CUDA runtime emulation layer, or handwritten replacement Metal algorithm supplies the GPU result.

- `vectorAdd`: unmodified upstream `source/src/examples/vector_add.cu`.
- `depthAffine`: original synthetic CUDA input authored for this experiment in `kernels/depth_affine.cu`. It applies `max(scale * depth + bias, 0)` only when input depth is positive; zero and negative input depth yield exactly zero. This is not code extracted from LichtFeld.

| Kernel | Cases | Output elements checked | Guard elements checked | Mismatches | Maximum absolute error |
|---|---:|---:|---:|---:|---:|
| Upstream vector add | 27 | 214,281 | 5,559 | 0 | 0 |
| Experiment depth affine | 81 | 642,843 | 16,677 | 0 | 0.0000038146973 |
| Total | 108 | 857,124 | 22,236 | 0 | 0.0000038146973 |

Sizes: `0, 1, 17, 255, 256, 257, 1003, 4099, 65539`; threadgroups: `32, 64, 256`. The affine coefficients were `(1.25, -0.25)`, `(-0.5, 2.0)`, and `(1.003, -0.017)`. These cover nonmultiple sizes, multiple groups, a logical zero-length dispatch, signed inputs, clamping, and fractional arithmetic. For `n = 0`, one fully guarded GPU group is deliberately dispatched into padded storage.

All vector outputs were bit-exact. Depth had 603,954 of 642,843 outputs bit-exact; every remaining error satisfied `abs_error <= 2e-6 + 2e-6 * abs(cpu)`. The 91,872 zero-invalid and 50,085 negative-invalid input checks across depth cases produced exactly zero. Guards must remain exactly at their sentinel. Counts include repeated datasets across launch sizes and coefficient sets.

Per-case command status, GPU timestamps, numerical error, guard checks, and device properties are in `native-results.json`. Recorded GPU times are single correctness dispatches on a loaded workstation; they are **not benchmarks or speedup evidence**.

## Small local host repair

`patches/swift-host-support.patch` modifies only three host-generation files in the experiment clone: 26 inserted lines, three removed lines. It binds `Int32` and `Float` scalars, rejects unsupported scalar types before dispatch, bounds debug buffer reads for short arrays, includes float parameters in generated calls, and returns a failing status from caught demo errors.

It does not change the parser, shader generator, original CUDA kernels, or generated Metal. Stock and patched `.metal` files are byte-identical and their SHA-256 hashes are recorded in `results.json`.

The handwritten callers in `support/vector/main.swift` and `support/depth/main.swift` invoke the patched **generated Swift wrapper** with explicit nonzero dimensions and data. All 18 cases passed, including lengths 1–4 and nonmultiple lengths; both callers also confirmed unsupported scalar rejection before GPU dispatch. Results are in `swift-vector-results.json` and `swift-depth-results.json`.

**The patch does not fix the upstream demo's zero input/dimension generation.** Those demos remain unsuitable for validation; the separate callers and native harness provide the correctness evidence.

## Confirmed remaining blockers

1. Adding ordinary input `const float*` qualifiers to the upstream vector kernel fails CUDA parsing: `error at 3:27: expected one of ")", "float", "int", "void"`. Input and log: `kernels/vector_const.cu`, `logs/const-input-translation.log`.
2. Merely renaming the CUDA index variable `i` to `pixel` translates successfully but generates Metal referring to undeclared `pixel`. Apple's Metal compiler reports four errors. Input, output, and log: `kernels/vector_renamed_index.cu`, `generated/renamed-index/kernel.metal`, `logs/renamed-index-metal-compile.log`.

The second failure follows the generator's removal of a thread-index declaration while its later substitutions depend on recognized variable names. These limits were left intact and reproduced; fixing general parsing/index mapping would exceed the bounded host repair.

This supports experimenting with selected simple kernels, not using CUDApple as a general CUDA replacement. No full trainer, rasterizer, backward pass, optimizer, real capture, or LichtFeld integration was tested. NaN, infinity, subnormal, and uint16 export semantics were not tested.

## Reproduce and inspect

Run from this directory:

```sh
python3 reproduce.py
```

The script archives the pinned commit into a new experiment-local directory, rebuilds stock offline with two workers, reruns the stock demos and native probe, applies the saved host patch to a separate clean copy, rebuilds and runs the Swift checks, verifies shader byte identity, and repeats both expected translation failures. It completed successfully; `latest-replay.json` points to the clean-reproduction summary. Its full transcript is `logs/reproduction-transcript.log`.

`results.json` is the machine-readable summary; `commands.jsonl` contains bounded command arguments, working directories, local cache settings, elapsed times and exit codes. `COMMANDS.md` records setup/inspection and the shorter probe command. `SHA256SUMS.txt` records retained source, logs, and result hashes.

All writes were confined to this experiment directory. Cargo/Xcode were already installed. Crate downloads totaled 3,362,487 compressed bytes; no global installs or toolchain downloads were performed. Builds used at most two workers with `nice 10`; GPU probes ran serially. Initial load was about 11 on 10 CPU cores and declined while source inspection and small builds proceeded. No nested agents were created. The active app, sibling experiments, and local LichtFeld fork were not modified.
