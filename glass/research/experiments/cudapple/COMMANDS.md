# Setup and execution commands

All commands were run within `/Users/ben/work/splat-glass-mockup/research/experiments/cudapple/` unless a working directory is recorded otherwise. No Git operations targeted the active app.

## Setup before the command recorder was added

```sh
curl -fsSL https://api.github.com/repos/thomaschlt/CUDApple -o repository.json
git clone --depth 1 https://github.com/thomaschlt/CUDApple.git source
git -C source rev-parse HEAD > SOURCE_COMMIT.txt
git -C source checkout --detach
```

Clone output is saved in `logs/clone.log`; detached checkout output in `logs/pin.log`. Verified source commit: `59f87574dbb25de95b5c02122a72edc86baa0b37`.

Before executing repository code, the experiment inspected ancestor instruction-file locations and searched the clone for `AGENTS.md`, `CLAUDE.md`, and instruction files (none found). Read README, Cargo manifest, CLI entry point, parser grammar/AST interface, shader generator, host generator/templates, vector example, and the example test script. No upstream example test script was executed: its status-based validation was insufficient for this task.

System checks: `sw_vers`, `uname -m`, `uptime`, `sysctl -n hw.ncpu`, `xcode-select -p`, `xcrun --find clang`, `xcrun --find metal`, `cargo --version`, `rustc --version`. Detailed GPU, Swift, and Metal versions are preserved through logged commands.

## Short numerical probe

```sh
python3 run_logged.py native-build 90 nice -n 10 xcrun clang++ \
  -std=c++17 -O2 -ffp-contract=off -fobjc-arc \
  -framework Metal -framework Foundation Probe.mm -o Probe
python3 run_logged.py native-check 90 ./Probe \
  generated/stock-vector/kernel.metal \
  generated/stock-depth/kernel.metal native-results.json
```

## Full clean reproduction

```sh
python3 reproduce.py
```

`reproduce.py` uses the existing pinned Git object and experiment-local Cargo cache; it does not fetch or install anything. Prerequisites are the already installed macOS Xcode/Metal SDK, Cargo/Rust, Python 3.12+, and the retained local crate cache. Fresh copies and logs remain under this experiment directory. It deliberately expects nonzero exit codes for the two unsupported CUDA variants; those are recorded limitations, not accidental ignored failures.

`python3 summarize.py` rebuilds `results.json` from the original probe evidence and latest reproduction pointer. It does not run GPU work. `create_swift_probes.py` regenerates only the handwritten Swift caller files.

All build and probe commands after setup were run through `run_logged.py` and are in `commands.jsonl`. The recorder preserves previous logs by adding numeric suffixes on reruns, enforces timeouts, and keeps `CARGO_HOME`, `CARGO_TARGET_DIR`, compiler module caches, and temporary files local. Files before the recorder gained a `log_file` field use `logs/<label>.log`.
