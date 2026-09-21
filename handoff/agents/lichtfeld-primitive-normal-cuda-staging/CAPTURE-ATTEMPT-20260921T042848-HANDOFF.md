# Granted capture failed before child launch; slot released

The coordinator's one exact grant for request
`1b87a6616b71b7efcedb0a6fc532522de3f5aa5fd1d68af5a4f0a7c134e776fb`
was consumed once. No retry or additional remote query was made.

Evidence directory:
`/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/evidence/20260921T042848267591Z`

- Fresh unchanged exact idle/UI admission passed: RTX 2080, 0% utilization,
  21 MiB used of 8,192 MiB, no refusal reasons. Preflight elapsed 0.11 seconds.
- The remote bootstrap returned `UnicodeEncodeError`: its implicit-locale
  `Path.write_text(WORKER)` could not encode U+2248 (`≈`) at character 1,405,122.
  This character occurs in the preserved source comment carried inside the worker.
- Supervisor reports `supervisor_child_started:false`. The write occurs before
  `child_started=True` and the owned subprocess invocation. Thus no compiler/device
  child was launched; no termination was necessary and no CUDA runs occurred.
- `gpu-slot-release.json` recorded `slot_released:true` at
  `2026-09-21T04:28:50.685973+00:00`, before offline finalization. No SSH ambiguity.
- Offline local `worker.replace('\n', '\r\n').encode('cp1252')` reproduces the exact codepoint and position, including Windows newline translation.
  This is an offline reproduction, not an independently queried remote locale.
- The complete saved evidence manifest and the original prepared artifact were
  reverified locally. Original request, code, numerical bounds, source/excerpts,
  prior deliveries, and original SHA manifest were not edited during this attempt.
- Audit correctly reports `no_complete_actual_cuda_pair`; no genuine fixture or
  `capture_binding.hpp` was published. Full parity remains false.

The failed capture exposed a bootstrap portability defect: use explicit UTF-8 bytes
for worker serialization (e.g. `write_bytes(WORKER.encode('utf-8'))`) and regression
check the actual generated bootstrap under a simulated legacy Windows encoding.
Before any further remote attempt, a separately reviewed offline fix must pass the
CPU/static checks and create a NEW immutable prepared request/digest. The consumed
request must not be reused, its attempt marker must not be removed, and the previous
grant must not be treated as authorization for retry. No code repair was made in
this exact-request execution turn. A new grant and fresh admission are required.

Remote owned scratch retained by the bootstrap:
`C:\Users\VFL\AppData\Local\Temp\lfs-cuda-primitive-normal-20260921T042848267591Z`.
Cached wheels may have been copied before the failing source write; there was no
install/download/repair or cleanup of unrelated files/processes. This turn did not
perform remote scratch cleanup or any subsequent remote action.

Machine-readable result:
`/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/CAPTURE-ATTEMPT-20260921T042848-RESULT.json`.
