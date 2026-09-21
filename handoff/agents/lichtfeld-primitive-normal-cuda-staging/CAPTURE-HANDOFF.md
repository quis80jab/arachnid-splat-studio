# Primitive camera-normal oracle: offline capture-ready handoff

Prepared 2026-09-21. **No SSH, remote probe, CUDA execution, Apple GPU execution,
central build, install, repair, or download was performed in this delivery.**
There are **zero actual CUDA captures** here. Full parity remains false.
`PAUSED-HANDOFF.md` and `FROZEN-SHA256.json` remain the historical paused record.
All 14 pinned full source blobs, all 12 unchanged extraction bodies, the extraction
script, authored input generator, reviewed snapshots, and prior primitive delivery
are unchanged. Pin: `02f40876803a2cfb78c9602be2dc05a4e433280f`.

## Sealed request

- Directory: `prepared/20260921T042438098192Z` (0555; files 0444).
- Request SHA-256: `1b87a6616b71b7efcedb0a6fc532522de3f5aa5fd1d68af5a4f0a7c134e776fb`.
- Assembled CUDA source: `00928a1968d4506567ba0b12e6f6c07b333b63004546517300e743a90f136cd1`.
- Frozen numerical policy: `d68ba25d92e9244b5bac2f5c0a227399e36930dd76549ccde2d2c00a060c620e`.
- Worker: `da3ff940f7d24d4e9c1c1ce8b4950ed22225df9ef940e44f43353f9f5f64b73d`.
- Admission policy: `20f80641771df261fb50466f461cc0b86da20b3c47cce69975c885c9a0910cd0`.

`verify_prepared()` requires the manifest, exact pinned extraction, exact input
workload, fixed limits, unchanged current controller/audit/comparator/test hashes,
regenerated worker and bootstrap. Hashes identify trusted local bytes; they do not
authenticate arbitrary client assertions or prove GPU execution. The explicit
request digest supplied with a future grant is the trust anchor. The prepared
artifact contains the passing offline verification and all owned code snapshots.

## Actual offline verification

`verification/20260921T042336204152Z/verification.json` records commands and logs:

- 60 Python tests pass: immutable source inventory, exact request/workload, strict
  JSON, malformed types/words, aggregate budgets, duplicate cases, cache/provenance
  metadata, refusal-before-publication, bit hashes, read-only guards, symlink and
  hardlink refusals, bounded stdout/stderr, timeout/reaping, and no-grant refusal.
- Independent native byte construction: **1,292** parser/SHA/policy checks pass
  normally and under AddressSanitizer + UndefinedBehaviorSanitizer. Every prefix
  truncation and every single-byte mutation of a base synthetic record is exercised;
  valid arbitrary payload mutations may parse, malformed structure must refuse.
  Cases cover bad versions/counts/repeat/authority/digests, duplicate names, extents,
  aggregate work, seed/trace preservation, trailing bytes and >16 MiB files.
- Native parser CLI interoperates with Python's explicitly synthetic writer normally
  and with sanitizers. Synthetic files use `LFPNTS01`, zero authority flags, and
  `*.synthetic.bin`; they are not native/CUDA-produced output.
- Frozen independent geometric/FD/metadata CPU suite: **1,154 checks**, zero numeric
  failures, normally and with sanitizers. No changes to that reference or its bounds.
- Full native GPU comparator passes strict C++23 syntax against the frozen API and
  current read-only runtime headers. It was not linked to or run with the GPU runtime.
- Exact extracted CUDA text passes offline Clang CUDA device-frontend syntax using
  **substitute vector/builtin/header declarations**. This is neither NVRTC qualification
  nor proof of the real CUDA vector ABI. Actual NVRTC/PTX/CUBIN compilation remains
  part of the granted capture. The source has real-runtime sizeof/alignof assertions.
- `otool -L` confirms the CPU test executables have no Vulkan/CUDA linkage. Sanitizers
  cover CPU code only; LeakSanitizer is disabled on Darwin, ASan/UBSan halt on error.

Reproduction (CPU/static only, writes a new verification subdirectory):

```sh
cd /Users/ben/work/lichtfeld-primitive-normal-cuda-staging
python3 -B verify_offline.py
```

## Native fixture/parser and comparison API

`mac_primitive_normal_cuda_fixture.hpp` is STL-only. `load(path, Expected)` and
`parse(span, Expected)` require independent nonzero SHA-256 identities for the
entire file, prepared request, exact extracted source, numerical policy, explicit
repeat (1 or 2), and synthetic/genuine envelope kind. File bytes are hashed before
parsing; counts/extents are checked before allocation. The parser rejects partial,
extra, unknown-version, mismatched-provenance and over-budget input. FNV remains
secondary exported bookkeeping only; admission uses SHA-256.

Wire layout is fieldwise little endian, never a C++ struct dump:

1. 8 bytes `LFPNCU01` (actual envelope) or `LFPNTS01` (synthetic parser-only).
2. u32 version=1, case count, repeat; then request/source/policy SHA256 (32 bytes each).
3. Per case: u32 ASCII name byte count, name, 9 u32 metadata fields in `META` order.
4. 19 arrays in `ARRAYS` order, each u32 word count then exact u32 bits. Extents are
   explicit in the parser and `primitive_normal_common.py`; camera=12, center=3.
5. No padding or trailing bytes.

`primitive_normal_sha256.hpp` implements bounded SHA-256 with standard empty/abc/
multiblock/million-a vectors, plus independent Python/native interoperability.
`primitive_normal_compare.hpp` freezes existing bounds and norm scaling. Every
visible finite comparison uses those bounds; invisible/refusal state uses exact
bits. Identical NaNs do not pass finite comparisons. Signed-zero differences are
retained even when numerically accepted. No case names influence bounds.

`mac_primitive_normal_cuda_test.cpp` has separate modes:

- `PRIMITIVE_NORMAL_CUDA_PARSER_ONLY`: no Session, only explicit parser inputs and
  clearly labeled parser-only result. Even parsing an actual envelope is not a
  claim that this invocation executed CUDA.
- Normal build: requires `capture_binding.hpp` from a **successful post-capture
  offline audit**. Both repeat files are checked before Session creation, with
  matching identities and identical inputs. Both captures are compared separately;
  no best-repeat selection. Each case uploads exact original words and seeds,
  invokes unchanged Foundation forward/backward (one or two additions), checks
  expected native refusal vs success, all input bits and output preservation.
  Refusal exceptions must be the Foundation's explicit input/arithmetic/visibility
  refusal; driver/other exceptions fail the test. A fresh exclusive JSONL report
  retains every bit difference and failure, then reports counts. Numerical failures
  do not skip remaining cases.
- `PRIMITIVE_NORMAL_CUDA_SYNTAX_ONLY`: throwing binding placeholders solely for
  offline compilation; no fake reference outputs and cannot run a comparison.

After a genuine capture, the parent can add a C++23 target with this stage's include
path and the audited evidence directory (for `capture_binding.hpp`), link the same
native training/runtime dependencies as its primitive normal test, and compile
with strict warnings and `-ffp-contract=off`. Default primitive API header is the
frozen `reviewed/primitive_normal.hpp`; parent may define `PRIMITIVE_NORMAL_HEADER`
to its verified unchanged integrated header. Do not define parser/syntax macros
for the real comparator. Run later under the parent's serialized Apple slot:

```text
<parent-built-comparator> --shader-dir <verified primitive SPIR-V directory> --report <new exclusive JSONL path>
```

No target/CMake/runtime integration was changed here. Verify the integrated
Foundation/shader/build identities separately; an identical API header alone does
not attest a linked binary. SHA checks cover the captured fixture bytes, not the
running Apple binary. Keep the independent CPU/FD target separate.

## Bounded future capture plan — approval still required

Request **one serialized scanstation2 remote slot**, at most **117 seconds** for
transport phases: one fresh read-only admission (12 s), then one capture SSH command
(105 s) supervising one child (90 s). Deadline cleanup may add a short local
kill/reap interval. No automatic retry. No Mac GPU is needed for this capture.

1. Parent grants the exact sealed request identity below. Historical owned-worker
   cleanup evidence is not a fresh idle result.
2. Revalidate local prepared request/code. Consume an exclusive attempt marker;
   an unchanged retry refuses, including after a capacity refusal.
3. Run the unchanged admission script once immediately before launch: RTX 2080,
   utilization <=10%, used <=1024 MiB, free >=256 MiB, no unknown compute processes.
   Only freshly verified exact System32 LogonUI/dwm executable identities are allowed
   by the already reviewed policy; uncertainty refuses. No process mutation.
4. In a new owned Windows temp directory, use only the hash-pinned cached NVRTC
   12.8.93 and CCCL 12.8.90 wheels. No network downloads, installers or repair.
   The worker independently verifies package SHA/publisher metadata, source hash,
   exact schema/workload before any dependency extraction/compiler/device work.
5. Compile exact source with NVRTC `--std=c++20 --gpu-architecture=sm_75
   --use_fast_math` plus the verified local CCCL include path. Record DLL/driver
   hashes, NVRTC/driver versions, device/host, options/log, lowered names, PTX/CUBIN.
6. Execute **two fresh allocation/initialization workloads in one owned child**:
   108 cases, 3,928 primitives per repeat; **328 launches/repeat, 656 total**.
   Each repeat independently starts from the original seeds. This is two genuine
   launch/readback captures, not two processes, and equality is not required.
   Exact geometry, flags, raw/clamped/first/final adjoints, intermediate traces,
   device guards, read-only snapshots and per-array SHA256 are retained.
7. Release/record owned child state before offline auditing. Only a reaped owned
   child, or a supervisor proving no child started, proves slot release. An SSH
   timeout/disconnect leaves remote state **unknown**; parent investigates owned
   evidence before granting more work. No global task/process termination.
8. Audit all metadata, limits, hashes, guards, snapshots, inputs and two complete
   repeats before publishing `fixtures-run-{1,2}.bin` and `capture_binding.hpp`.
   Partial/failing evidence is retained with no accepted fixture/continuation claim.

Fixed ceilings: 192 cases, 2,048 primitives/case, 8,192 aggregate/repeat,
640 launches/repeat, 1 MiB explicitly owned device payload+guards at peak,
16 MiB binary fixture, 32,000,000 stdout/JSON bytes, 65,536 stderr bytes, 2,000,000
bytes per compiler artifact/log. The current exact workload is lower. Driver,
compiler and module/context allocations are outside the 1 MiB buffer accounting.
Cached wheel bytes total 76,525,781; reviewed extraction checks limit each wheel
to 10,000 entries/400,000,000 uncompressed bytes. Those limits and admission are
separate from CUDA numerical tolerances. Output is bounded while reading; timeout
and output-overflow kill/reap only the direct owned subprocess.

**Do not execute without a new explicit coordinator slot grant:**

```sh
python3 -B /Users/ben/work/lichtfeld-primitive-normal-cuda-staging/cuda_primitive_normal_reference.py capture \
  --prepared /Users/ben/work/lichtfeld-primitive-normal-cuda-staging/prepared/20260921T042438098192Z \
  --request-sha256 1b87a6616b71b7efcedb0a6fc532522de3f5aa5fd1d68af5a4f0a7c134e776fb \
  --gpu-slot-authorized
```

## Source/API limits retained

Exact excerpts cover clamped activated-variance argmin/ties (not flatten raw
argmin), forward quaternion gate/floor 1e-8 vs backward floor 1e-7, recomputed
backward facing sign, zero/signed-zero and cancellation boundaries, tile visibility,
normal camera transform, normal-to-matrix contribution, quaternion Jacobian and
source +/-1e4 clamp ordering. Cases include source caps, raw/nonunit/zero quaternions,
invisible nonfinite/seed payloads, high uint64 visibility, additive seeds, opposing
matrix contributions, and native stricter finite/subnormal/overflow refusals.

Final touched-tile counts and covariance-to-rotation matrix adjoints are authored
seam inputs, not renderer outputs. Source forward/backward scalar excerpts are
unchanged; observation flags/traces and separate additive accumulation are authored
adapters. Fused Adam, original wrappers, covariance/tile construction, image normal
compositing, losses, strategy, renderer integration, checkpoint continuation and
complete CUDA/Mac parity are **not** established. No CPU-produced normal/gradient is
used as a CUDA reference. Actual CUDA results may expose failures; retain them and
request source diagnosis without tolerance widening or case-specific branches.

## Changed paths (this resumed task only)

Modified staging files:

- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/cuda_primitive_normal_reference.py`
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/primitive_normal_common.py`
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/primitive_normal_audit.py`
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/mac_primitive_normal_cuda_fixture.hpp`

New staged code/tests/handoff:

- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/primitive_normal_protocol.py`
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/primitive_normal_process.py`
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/primitive_normal_sha256.hpp`
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/primitive_normal_compare.hpp`
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/mac_primitive_normal_cuda_test.cpp`
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/primitive_normal_fixture_test.cpp`
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/test_primitive_normal_oracle.py`
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/verify_offline.py`
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/CAPTURE-HANDOFF.md`
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/OFFLINE-READINESS.json`
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/DELIVERY-SHA256.json`

Generated CPU/static logs, executables, synthetic parser fixtures and syntax artifacts
are under `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/verification`. The sealed request and source/code snapshots
are under `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/prepared/20260921T042438098192Z`.
No files outside this stage were written. Existing `attempts/` and `evidence/` remain empty.
