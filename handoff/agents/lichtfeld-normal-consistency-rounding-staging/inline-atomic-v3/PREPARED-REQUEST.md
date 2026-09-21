# Ready for one explicit Apple-only grant — no device run yet

Prepared against parent build **8ba461b44c524b1d20c2b5029948a1e36da5d8d83b566b9d36aedd6552f54b61** after the startup-descriptor/masked-CLI build. Parent normal Foundation/shader and comparator were checked unchanged. This supersedes the earlier `NEXT-EXPERIMENT.md` statement that linking/sealing awaited a baseline; that historical document remains intact.

Request: `/Users/ben/work/lichtfeld-normal-consistency-rounding-staging/inline-atomic-v3/prepared-v1/request.json`

SHA256: **4955fb51116375ad4b6dac658f12e947a602c083703e68db767137ed1fd3027f**

Candidate executable SHA256: `5bb692497258c72dc013b465aa780bc10d381b15418d1a539813b47b9c10ffa5`.

Read-only admission passes **1,352 file hashes /12 resolved aliases**, covering the exact executable, staged source/SPIR-V, compiler/link dependencies, central static libraries, shared libraries/ICD, renderer SPIR-V, baseline identity and both original CUDA fixtures. A preflight refusal consumes the one attempt. No repairs, downloads, remote commands, central builds, process inventory or retry. Only owned children may be killed/reaped on a deadline.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 /Users/ben/work/lichtfeld-normal-consistency-rounding-staging/inline-atomic-v3/inline_probe.py \
  --request /Users/ben/work/lichtfeld-normal-consistency-rounding-staging/inline-atomic-v3/prepared-v1/request.json \
  --request-sha256 4955fb51116375ad4b6dac658f12e947a602c083703e68db767137ed1fd3027f
```

**Execution requires a new explicit grant for this hash.** Only after that grant, append `--execute-after-coordinator-grant` to the exact command above. No attempt directory exists now; no GPU-linked executable has been invoked during this preparation.

Proposed bounded device scope: **one candidate × two repeats**,119cases/repeat, <=234Foundation calls/1170compute dispatches,256MiB Session, <=60s slot with hard30s total device deadline. Reports<=16MiB each, logs<=256KiB total; largest fixture1056pixels. Numeric failure exit1 is retained and permits only the designed second repeat; a structural error stops immediately. All raw discrepancies and repeat differences remain reported. Expected release path, written immediately after owned-child reap:

`/Users/ben/work/lichtfeld-normal-consistency-rounding-staging/inline-atomic-v3/prepared-v1/attempt/gpu-slot-release.json`

The controller records admitted five-module path hashes immediately before and after each child. These records are file admission, **not per-dispatch GPU instrumentation**. Static binary audit in `prepared-link-audit.json` confirms the staged Foundation evaluate and seven transfer calls including private seed initialization. `validation-v1/` confirms CAS lives only in gradient, bindings11/12, and the other three unaffected shaders retain their executed bytes.

Private GPU destinations receive original caller depth/alpha seeds before dispatch, and gradient declares them ComputeReadWrite. Caller normal/depth/alpha/loss/diagnostics are published only after successful global status readback. Shape/alias/budget guards and the existing refusal checks in the unmodified comparator remain. Moving arithmetic-adjacent CAS into the gradient pass is a generic source-structure change; scheduling remains unqualified. Contribution/active scratch writes remain authored scaffold behavior. No numerical helper, source threshold, fixture or CUDA bound changes.

Acceptance remains: “Match pinned CUDA behavior; retain the mathematical deviation as a separate diagnostic.” The unchanged CUDA gate must pass both fixed captures. Existing 1,048 primary failures remain open until actual new results; original mathematical/finite-difference criteria and failures remain separate and unchanged.

Offline checks:

- Five SPIR-V modules compile/validate; strict C++ syntax and isolated executable link pass.
- **Nine sealed-request/controller tests pass**, including wrong-hash refusal, exact closure/limits, fixture/policy identity, private-buffer publication, module admission and CPU-mocked numeric-failure repeat/timeout reap. `preparation-tests.log` contains explicitly mocked release messages under temporary `cpu-mock-*` directories; they are not actual GPU execution/release records.
- The prior12-test result-audit log remains immutable; one historical test checks the pre-seal absence of a request. The new sealed-state test supersedes that readiness predicate. It does not change numerical predicates. The new tests verify every file in the prior100-file delivery manifest remains unchanged.

Recheck the current sealed preparation without GPU execution:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 /Users/ben/work/lichtfeld-normal-consistency-rounding-staging/inline-atomic-v3/test_prepared.py
```

Source/patch detail remains in `NEXT-EXPERIMENT.md`, `incremental.patch`, `source-manifest.json`; the live handoff for this prepared request is `HANDOFF-PREPARED.json`. This is staged only, with no fork/CMake/Studio edits and no partial candidate integration.
