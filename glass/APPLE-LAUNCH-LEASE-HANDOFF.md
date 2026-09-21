# Cooperative Apple training launch lease

Implemented 2026-09-21 in `apple-training-launch-lease.mjs`, with job lifecycle
integration in `apple-training.mjs`. This protects one server-configured job
root across cooperating Studio processes. It does not enable checkpoint resume.

## Ownership and lifecycle

`acquireAppleTrainingLease({jobsRoot, id, purpose})` exclusively creates
`<jobsRoot>/.apple-training-lease.json` with mode 0600. The root must be a
canonical, server-owned POSIX directory without group/other write permission.
The module holds descriptors for the root and its ancestors, checks directory
identity, and binds the reservation's inode, nanosecond stamps, private mode,
single-link count and exact bytes. The fresh UUID, PID, purpose and nonce are
diagnostics, not caller-supplied authority. HTTP bodies cannot supply this
configuration or a lease token.

Training takes ownership before creating its new job directory or launching a
child. Checks run at phase boundaries, before publication, and every 250 ms
while a job is active. Observed ownership loss aborts preparation or signals the
owned child process group; artifacts and checkpoints are withheld. Normal
cancellation retains ownership until the child closes and terminal verification
and persistence finish. Release only removes the original unchanged reservation.

Restoration also takes ownership before rewriting interrupted records. If
another process holds the reservation, Studio still starts: recording, graphs
and viewers remain available. Apple history/admission returns a visible busy
error, and capability checks explain the unavailable state. A later request
retries restoration after the owner releases the reservation. It cannot cancel
another process's work or rewrite that process's live history.

Existing or stale reservations are never stolen using PID or age heuristics.
After a crash, Apple admission stays blocked until explicit recovery verifies
that the prior training process and its children have stopped and the original
reservation can be removed. No automatic recovery endpoint is added here.
Lost/replaced reservations are preserved, and in-memory jobs report failure
with `leaseRecoveryRequired`; persistence may itself be refused on ownership
loss. An interrupted disk record is not a completed run.

## Resume staging seam

The same lease can satisfy the stager's synchronous callback:

```js
const lease = acquireAppleTrainingLease({jobsRoot, id: plan.id, purpose: 'resume'});
const stager = await createAppleResumeStager({
  plan, jobsRoot, originalScopes,
  assertLaunchLease: ({plan: p, jobsRoot: root}) =>
    root === lease.jobsRoot && lease.isHeldFor(p.id),
});
```

The future launcher must retain the lease after staging and through child exit
and verification. Staging tests now use the real reservation both for success
and for replacement during a copy. Their checkpoint and native-inspection
fixtures are synthetic; they do not establish successful native continuation.

## Verification and limits

The lease module has 27 real-filesystem tests, including independent Node
process contention and a process that exits without releasing its reservation.
Job tests use explicitly fake children to exercise two service instances,
delayed cancellation, restoration contention, release on native refusal, root
permissions, and lease loss before launch or during training. The two new
staging tests preserve original bytes and quarantine incomplete copies after
ownership loss. Logs are under `workspace/apple-launch-lease-*.log`.

Final full regression: **1,470 pass, zero failed, one opt-in missing-recording
skip** (31.80 seconds), `workspace/apple-launch-lease-final-tests.log`.
The first live preflight found a new user import, so refresh was deferred.
After the import finished, a fresh idle check permitted a graceful refresh.
At 06:08:54 UTC the site returned HTTP 200, the actual native capability probe
was available, the restoration lease was released, and all eight saved
workspace document hashes matched. No user browser page was reloaded. Evidence:
`workspace/apple-launch-lease-refresh-{admission,result}.json`.

This is cooperative job-root exclusion, not an OS `flock`, a GPU-wide lock,
hostile-writer protection or an exclusive lock over source/runtime files.
Processes using other roots or native CLI tools remain outside its scope.
Runtime observations still do not prove loaded-page equality, late library
closure or driver identity. Historical provenance, full resume admission,
native process integration, CUDA checkpoint transfer and UI continuation
remain separate work. No full-parity or resume-authorized capability changed.
