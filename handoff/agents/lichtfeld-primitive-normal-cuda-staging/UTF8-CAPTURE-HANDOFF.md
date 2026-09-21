# UTF-8 portability fix — new offline-qualified capture request

This supersedes the **readiness and command** in `CAPTURE-HANDOFF.md`; its source,
API, numerical policy and exclusion documentation still applies. The first granted
attempt remains preserved in `evidence/20260921T042848267591Z`, with confirmed slot
release and no child launch. It returned no CUDA output. This fix made **no new
remote call, probe or capture**, no GPU run, central build, install or repair.

## New immutable identity

Directory:
`/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/prepared/20260921T043510210571Z`

Request SHA256:
`c51671d35759b69035800eb013a8fa75033a453a18bc240cc69c05af39acb0ff`

Worker SHA256:
`710490a93c7bafabbc66b2b63b53f7bc053c90c15e64b6278a58b7196c1a7dae`

Unchanged exact extracted source SHA256:
`00928a1968d4506567ba0b12e6f6c07b333b63004546517300e743a90f136cd1`

Unchanged numerical policy SHA256:
`d68ba25d92e9244b5bac2f5c0a227399e36930dd76549ccde2d2c00a060c620e`

`UTF8-OFFLINE-READINESS.json` verifies the immutable failed-attempt manifest, both
prepared manifests, unchanged 14 blobs/12 excerpts, and byte-identical `extracted.cu`.
The only changed top-level request fields are `attempt_identity` and
`owned_code_sha256`. Inputs, numerical policy, bounds, source, admission, package
identities and exclusions are identical. New prepared directory/files are 0555/0444.
There is no attempt marker for the new digest. The old marker is preserved.

## Encoding audit and changes

Only these existing authored code/test files changed:

- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/cuda_primitive_normal_reference.py`
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/primitive_normal_common.py`
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/primitive_normal_audit.py`
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/test_primitive_normal_oracle.py`
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/verify_offline.py`

The generated bootstrap writes `worker.py`, `request.json` and supervisor results
as explicitly UTF-8 encoded **bytes**, with no locale encoding or newline translation.
Request bytes exactly match local canonical JSON + LF. It reads partial observations
with explicit UTF-8. The generated worker's final `result.json` writer is transformed
to UTF-8 bytes, while the reviewed original snapshot remains unchanged. Worker source
is still handed to NVRTC as UTF-8 bytes; source excerpts are unchanged.

Every authored controller/common/verifier text read specifies `encoding='utf-8'`.
Verifier text output either uses UTF-8 bytes or explicit UTF-8 with LF. Subprocess
text logs use explicit UTF-8 decoding. Binary outputs, JSON byte readers, and
`str.encode()` uses already default to UTF-8 independently of locale. AST regression
checks require an explicit encoding on every `read_text`/`write_text` call in the
controller, common helpers, verifier, generated worker and generated bootstrap.

The **frozen** extraction module still calls `read_text()` without an encoding.
Its existing `verify_sources()` call now refuses a non-UTF-8 effective startup
encoding before it reaches any source text read; the frozen extraction script is
not edited. A regression forces cp1252 and confirms that refusal. Frozen reviewed
controllers not executed by this capture remain untouched.

Both remote Python entry points use `python -E -X utf8 -c ...`, decode stdin bytes
as UTF-8, and the owned child uses `sys.executable -E -X utf8 -B ...`. `-E` ignores
Python-specific environment encoding overrides; it does not alter host environment
variables or other processes. Worker metadata records `sys.flags.utf8_mode` and
stdin/stdout encodings; accepted provenance requires UTF-8 startup. Tests set
`PYTHONIOENCODING=cp1252` and `PYTHONUTF8=0` and verify the explicit child flags win.
Use `python3 -E -X utf8 -B` for local reproduction and capture commands as below.

## Actual offline verification

Commands/logs:
`/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/verification/20260921T043419994834Z/verification.json`

- **66 Python tests passed**, adding six encoding regressions. A real TextIOWrapper
  with cp1252 and Windows CRLF reproduces the saved failure at position 1,405,122
  using the actual failed worker text, including the preserved U+2248 comment.
- The actual generated bootstrap executes under simulated default Windows text I/O,
  with process creation deterministically blocked. It writes exact UTF-8 worker and
  request bytes, reaches the correct child argv, and retains an honest boundary
  failure. This is a synthetic transport test, not a CUDA execution.
- **1,292 native parser/SHA/policy checks** pass normally and with ASan/UBSan;
  native parser CLI interoperability passes in both builds.
- Unchanged independent CPU geometric/FD suite: **1,154 checks**, zero failures,
  normally and with ASan/UBSan.
- Strict native comparator C++ syntax and offline Clang CUDA frontend syntax pass.
  CUDA syntax still uses substitute builtin/header declarations: **not NVRTC or
  real CUDA ABI qualification**. No native GPU Session was run.

New machine-readable readiness: `UTF8-OFFLINE-READINESS.json`.
New SHA inventory: `UTF8-DELIVERY-SHA256.json`.
Failure diagnosis: `CAPTURE-ATTEMPT-20260921T042848-{HANDOFF.md,RESULT.json}`.
Generated new artifacts are confined to this stage's `verification/` and
`prepared/20260921T043510210571Z/`. Prior evidence and original prepared request
remain immutable. Full parity is false; no genuine fixture/native binding exists yet.

## Request for the next explicit grant

One serialized scanstation2 slot under the **same limits**: 12-second fresh exact
read-only idle/UI admission, then 105-second capture transport supervising one
90-second child; <=117 seconds transport total. Two fresh workloads of 108 cases /
3,928 primitives / 328 launches each; 656 launches total. Fixed bounds, cache-only,
no retries/download/install/repair/global process actions/numerical changes.

The previous grant is consumed and is **not** authorization for this command.
Do not run until the coordinator grants this new exact request hash:

```sh
python3 -E -X utf8 -B /Users/ben/work/lichtfeld-primitive-normal-cuda-staging/cuda_primitive_normal_reference.py capture \
  --prepared /Users/ben/work/lichtfeld-primitive-normal-cuda-staging/prepared/20260921T043510210571Z \
  --request-sha256 c51671d35759b69035800eb013a8fa75033a453a18bc240cc69c05af39acb0ff \
  --gpu-slot-authorized
```

Fresh admission is mandatory immediately before launch. After execution/refusal,
record owned-child state and slot release before audit. SSH ambiguity means unknown
ownership; no release claim or retry based merely on a local timeout. Native Mac
comparison still needs the parent's later independent build/integration/GPU grant.
