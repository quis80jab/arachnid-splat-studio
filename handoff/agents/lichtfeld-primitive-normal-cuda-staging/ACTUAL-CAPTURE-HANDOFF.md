# Genuine CUDA pair ready for parent native integration

Evidence: `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/evidence/20260921T045124229209Z`.
Slot released at **2026-09-21T04:51:53.940268Z**, before offline audit. The supervisor
completed and waited for the owned child; no timeout, retry or live capture child.
`gpu-slot-release.json` records termination. Both prior failures remain immutable.

Actual **RTX 2080 sm_75**, NVRTC **12.8** from verified cached **12.8.93** package,
CUDA driver API **13030**, Windows CPython **3.12.10** with UTF-8 mode. Compiler
log empty; zero downloaded bytes. Peak explicitly owned buffer/guard bytes:
**312,236** (limit 1,048,576; compiler/context/module allocations separate).

Two fresh GPU allocation/initialization workloads completed: **108 cases and 328
launches each**, 656 launches total. Every case input, output/trace, guard, read-only
snapshot and per-array hash passed the offline structural/provenance audit. There
were **zero inter-repeat raw output word differences**. This validates recorded
execution and repeat observations; it is not an Apple numerical comparison.

Both fixtures are **1,278,465 bytes**:

| Actual CUDA artifact | SHA256 |
|---|---|
| `fixtures-run-1.bin` | `40b23bec60a56989aece43a1acc05b38e2701aebbe0b05cc4042b7c1c47d2a85` |
| `fixtures-run-2.bin` | `e0415f14cc1738897074eb03a3a5df68444c828f6db296a87f76e844076ced01` |

The repeat field differs in the binary headers, so file hashes differ even though
all repeated output words agree. `capture_binding.hpp` binds both SHA256 identities
and the exact request/source/policy; preserve both files and the binding unchanged.
Paths are absolute in the generated binding. `ACTUAL-CAPTURE-HANDOFF.json` records
its hash, both fixture identities, evidence manifest hash and verification paths.

Unchanged source pin: `02f40876803a2cfb78c9602be2dc05a4e433280f`.
Source SHA: `00928a1968d4506567ba0b12e6f6c07b333b63004546517300e743a90f136cd1`.
Request SHA: `9a3e380c559511054d99b188c184457eef62728ded1eebc3b820dd114ac61f5b`.
Numerical policy SHA: `d68ba25d92e9244b5bac2f5c0a227399e36930dd76549ccde2d2c00a060c620e`.
Actual PTX SHA: `b0614675f0ea4b7075d276dce5280d3f6cf61003abf91995a6ce314cab5f1d96`.
Actual CUBIN SHA: `89aea21d29d3c87c288f610d32153e5e77141aa90f6d98985d4ed6a444b04177`.
Compiler DLLs, cached package identities, driver hash/options and actual host metadata
are retained in the raw result and `compiler-provenance.json`.

Post-capture **CPU only** verification passed:
`verification/capture-20260921T045320015625Z/verification.json`.
Both genuine binaries pass the native parser normally and with ASan/UBSan. The
actual generated binding loads/validates the pair normally and with ASan/UBSan.
The full native comparator passes strict C++ syntax using this actual binding,
without syntax placeholders. No GPU Session was run for these checks. No central
build/CTest integration was changed; parent owns its repeat-safe CTest wrapper.

Build/run instructions remain in `CAPTURE-HANDOFF.md`: use the evidence directory
as an include path for `capture_binding.hpp`, and the stage as an include path for
the parser/comparison helpers. Link the parent's verified unchanged Foundation/runtime.
Use normal GPU-comparator compilation, without parser/syntax-only defines; invoke
`--shader-dir <verified shaders> --report <new exclusive JSONL path>`. Preserve all
numeric differences and refusal results. No bounds changed in this capture.

The fixture contains **22 forward / 33 backward declared native-refusal cases** per
repeat. Source CUDA results for those inputs are observations, not a claim that the
stricter native API must accept them. The authored native comparator must verify
its own declared refusals and output preservation during parent qualification.

These are genuine executions of **extracted pinned scalar CUDA device excerpts**.
Tile visibility and covariance-matrix adjoints remain authored seam inputs; final
normal image compositing, original CUDA host wrappers, fused Adam, renderer/strategy/
checkpoint continuation and complete CUDA/Mac parity are excluded. No CPU-produced
normal/gradient was promoted to a CUDA reference. Apple comparison is pending and
**full parity remains false**.
