# UTF-8 corrected grant consumed: request-read refusal; owned child reaped

Request: `c51671d35759b69035800eb013a8fa75033a453a18bc240cc69c05af39acb0ff`.
Source: `00928a1968d4506567ba0b12e6f6c07b333b63004546517300e743a90f136cd1`.
Numerical policy: `d68ba25d92e9244b5bac2f5c0a227399e36930dd76549ccde2d2c00a060c620e`.

The exact newly granted command was invoked once. Fresh idle/UI admission passed
(RTX 2080, 0% utilization, 21 MiB / 8192 MiB, no refusal reasons). The supervisor
successfully serialized the UTF-8 worker/request and launched its child. The child
exited 1; the supervisor waited for it. `supervisor_child_completed:true`,
`supervisor_child_timeout_killed:false`, and no transport failure were returned.

**The slot was released before audit** at `2026-09-21T04:37:00.960229+00:00`:
`/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/evidence/20260921T043658254239Z/gpu-slot-release.json`.

The saved child stderr shows `ValueError: File changed during read` at:

```python
request = strict_json(read_regular(request_path))
```

The helper refuses if its descriptor pre/post identity, descriptor/path identity, or
byte-count check differs. **It does not report the component that differed.** This
is not evidence establishing a concurrent file mutation, and no Windows-specific
cause is claimed yet. Validation stopped before `validate_request()` and before
calling `remote_worker()`: no NVRTC/compiler/device routine was entered. The Python
child's successful startup is the only runtime progress beyond the first attempt.

Planned workload remained 2 x 108 cases / 328 launches. Actual CUDA counts:
**0 workloads, 0 cases, 0 launches**. No PTX/CUBIN, genuine fixture or native capture
binding exists from this attempt. Audit returned `no_complete_actual_cuda_pair`.
Full parity remains false. Native/Apple comparisons remain pending.

Evidence directory:
`/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/evidence/20260921T043658254239Z`.
The original raw response, child stderr tail, preflight, request, exact transport,
slot record and summary are covered by its verified `manifest.json`. The original
first-attempt manifest and new prepared manifest/code hashes were reverified after
completion. Neither prepared artifact, prior attempt, source, numerical policy nor
code was changed in-slot or after the refusal. No additional remote probe, retry,
repair, install, central build or GPU invocation occurred.

No follow-up capture grant is requested yet: the request identity refusal needs a
bounded offline portability review and deterministic regression first. The currently
saved evidence is insufficient to say which Windows stat field or byte-count check
triggered it. Do not weaken identity/provenance checks speculatively. Any required
future diagnostic must be separately authorized and restricted to its newly owned
request file, with exact observed fields and no unrelated filesystem/process scan.
Both consumed request attempt markers remain intact; a changed audited request and
new explicit grant would be needed for another capture.

Remote owned scratch (retained, no cleanup probe):
`C:\Users\VFL\AppData\Local\Temp\lfs-cuda-primitive-normal-20260921T043658254239Z`.

Machine-readable result:
`/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/CAPTURE-ATTEMPT-20260921T043658-RESULT.json`.
