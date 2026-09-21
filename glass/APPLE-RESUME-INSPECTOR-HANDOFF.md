# Studio CPU checkpoint inspection adapter

Coordinator verification, 2026-09-20: all **75 adapter tests** independently
passed. A real successful adapter call also inspected the actual tank's
500,000-Gaussian, 372,008,226-byte native checkpoint in **2.14 seconds**, with
the adapter's deliberately missing Vulkan driver. All eight checks passed,
16 prepared payloads were revalidated, stderr was empty and scratch was empty
after cleanup. Evidence:
`/Users/ben/work/lichtfeld-local-build/training-evidence/tank-studio-inspector-process-20260920.{json,log}`.
This was standalone inspection with a preserved native executable, not a
historical provenance seal or an authorized/launched Studio resume.

This deliverable owns only `apple-training-resume-inspector.mjs`,
`apple-training-resume-inspector.test.mjs`, and this document. It composes the
existing policy and read-only IO helpers without changing them. It executes the
attested native **inspection** mode and writes only a private temporary request.
It does not authorize a job, stage copies, install anything, prepare data, launch
training or retrofit historical proofs. Existing jobs, PLYs and checkpoints are
read only. No native build or GPU fixture generation was run.

The protocol was checked against the actual `resume_inspection.cpp`,
`train_main.cpp` and
[/Users/ben/dev/arachnid-lichtfeld/docs/MAC-RESUME-INSPECTION.md](/Users/ben/dev/arachnid-lichtfeld/docs/MAC-RESUME-INSPECTION.md).
The native CPU inspection API now exists. The earlier policy handoff's statement
that it was missing describes that earlier milestone and is superseded here.
LFVKCP01 envelope v1/v2 with a complete current recipe-v2 is supported for
inspection, under pin `02f40876803a2cfb78c9602be2dc05a4e433280f`. This is
experimental same-build Apple state; it makes no CUDA `.resume` or parity claim.

## API and trust boundary

Exports:

- `createAppleResumeInspector(configuration)`: async constructor which pins
  executable, input and scratch roots through `createAppleResumeIO`.
- `AppleResumeInspectorError`: `code`, `message`, `statusCode:422` and, when
  relevant, bounded diagnostics and cleanup recovery information. Existing
  policy/IO errors propagate with their original codes.
- `APPLE_RESUME_INSPECTOR_LIMITS`: frozen default transport/process ceilings.

The returned frozen object has one method: `inspect({signal} = {})`. No path,
proof, argument, environment, native JSON or job option can be supplied to it.
Unknown constructor and invocation options refuse. One invocation per instance
is allowed at a time (`BUSY`); a safely cleaned instance can be reused.

```js
import {createAppleResumeInspector} from './apple-training-resume-inspector.mjs';

// Every variable is resolved by authenticated server orchestration, under its
// writer-exclusion lock. This is NOT an HTTP request-body schema.
const inspector = await createAppleResumeInspector({
  binary: {
    root: approvedRuntimeDirectory,
    file: {relative: 'lichtfeld_mac_train', expected: {
      bytes: sealedExecutableBytes, sha256: sealedExecutableSHA256
    }}
  },
  inputs: {
    root: approvedParentJobDirectory,
    checkpoint: {relative: 'output/state.lfapple', expected: {
      bytes: sealedCheckpointBytes, sha256: sealedCheckpointSHA256
    }},
    dataset: {relative: 'prepared/dataset.json', expected: {
      bytes: sealedDatasetBytes, sha256: sealedDatasetSHA256
    }}
  },
  capabilities: attestedNativeCapabilities,
  scratchRoot: approvedPrivateScratchDirectory,
  // Optional trusted limits; defaults shown.
  limits: {requestBytes: 1048576, stdoutBytes: 1048576, stderrBytes: 65536,
    timeoutMs: 60000, graceMs: 1000, reapMs: 3000}
});
const evidence = await inspector.inspect({signal: cancellationSignal});
```

Roots must already be canonical, absolute and free of symlinks in every
component. All input files must be bounded, regular and single-linked. The
scratch root must exist, be owned by the process's real user
(`process.getuid()`), have exact mode 0700, and not overlap either input scope
in either direction. The adapter does not create, chmod or discover these roots.
Configuration values are copied before asynchronous IO can observe mutations.

Capabilities must identify schema 1, `apple-vulkan-experimental`, this pin, a
64-digit lowercase build SHA, `checkpointInspection:'apple-resume-inspection-v1'`,
`experimentalTraining:true`, `productionTraining:false`, `fullTrainingParity:false`
and `cudaRuntimeRequired:false`. The parent must bind these capabilities to its
selected, sealed native executable and runtime. This module does not probe
capabilities or authenticate a capability object received over HTTP. Likewise,
computing a new hash or supplying a matching hash does not establish original
job provenance or authenticate untrusted bytes.

`spawnImpl` and `killGroup` are optional **trusted deterministic test seams**.
Production callers omit both. Neither may come from client input, plugin code
selected by a request, or an untrusted dependency injection container. The
adapter is a server API, not a subprocess sandbox for arbitrary executables.

## Exact request and validation

The inspector hashes the executable, reads the checkpoint prefix while hashing
the whole file, and reads the bounded raw dataset JSON. It checks the saved
recipe/build and saved dataset hash before selecting any prepared payload. It
never follows the manifest's source path. Payloads receive a new explicit IO
allowlist from unique direct-child names, dimensions and hashes in that bound
manifest. The list preserves frame order and each frame's RGB32, optional RGB8,
then optional depth32; it is not sorted by filename. Missing/legacy recipes,
unknown recipe state, unsafe names and invalid extents refuse without a child.

Exactly this request is serialized to UTF-8:

```js
{
  schema: 'apple-resume-inspection-request-v1',
  binary: {path, bytes, sha256},
  checkpoint: {path, bytes, sha256},
  dataset: {path, bytes, sha256},
  preparedFiles: [datasetProof, ...orderedPayloadProofs], // same three keys each
  recipeArguments: appleResumeRecipeArguments(checkpointMetadata),
  expectedRecipeJSON: JSON.stringify(checkpointMetadata.schedule_state.recipe)
}
```

All original depth, regularization, loss, learning-rate, strategy and refinement
flags come from the existing policy helper. No defaults or seed, output,
iteration, budget or training-mode overrides are inserted. Recipe hashing uses
the exact JS serialization above, not a presumed equivalent native JSON dump.

Success requires child `close`, exit code zero and no signal. Stdout must parse
as one bounded, valid UTF-8 JSON value using the policy's duplicate-key, depth,
unsafe-number and trailing-data checks. The entire object must equal the
independently expected `apple-resume-inspection-v1` response: no missing or extra
fields, the exact schema, complete true, GPU initialization false, pin/build/
binary identity, checkpoint path/size/full/header/metadata SHA, dataset/recipe/
RNG SHA, original recipe arguments and ordered prepared proofs. All eight
native checks must be true: CRC32, finite payload, all Adam moments, strategy
state, RNG round-trip, recipe match, dataset payloads and camera order.

After a reaped child, the request, executable, checkpoint, manifest and every
payload are fully rehashed and their path/device/inode/change stamps compared
with the original local observations. This runs for native refusals too.
Cancellation or an unreaped process produces no evidence and skips those
potentially expensive postchecks. A successful-looking native SHA never replaces
the local checks. Native code separately validates the opened checkpoint's CRC,
all state and shared trainer semantics; the Node prefix reader itself still has
`fullValidation:false`.

Result:

```js
{
  nativeInspection,             // exact deeply frozen native response
  binary,                      // FileProof for build.file in the policy
  checkpoint,                  // existing readCheckpoint() result
  prepared: {manifest, files},  // existing JSON proof and ordered payload proofs
  requestSha256, stderr,        // request receipt and bounded diagnostic text
  inspectionOnly: true,
  resumeAuthorized: false
}
```

`checkpoint`, `prepared` and `nativeInspection` fit the existing policy's
corresponding trusted fields; `binary` fits `build.file`. The parent still must
supply authenticated `parent`, `source`, complete `build` and `destination`
evidence to `prepareAppleResumePlan`. This adapter does not call that planner
with invented evidence. Returned metadata/JSON Buffers remain server-owned and
mutable as in the IO helper; do not deserialize this result from a client.

## Process, bounds and temporary writes

One random `inspection-UUID` directory is created with exclusive, nonrecursive
`mkdir` under the approved scratch root. It is held open and checked as mode
0700. Its only written file is `request.json`, created with
`O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW`, mode 0600, synced, closed and independently
hashed. The executable is revalidated immediately before spawn and must be
executable without setuid/setgid bits. The exact invocation is:

```js
spawn(attestedBinaryPath, ['--inspect-resume-json', privateRequestPath], {
  shell: false, detached: true, cwd: privateRequestDirectory,
  stdio: ['ignore', 'pipe', 'pipe'],
  env: {
    PATH: '/usr/bin:/bin:/usr/sbin:/sbin', LANG: 'C', LC_ALL: 'C',
    VK_DRIVER_FILES: privateRequestDirectory + '/no-vulkan-drivers.json',
    VK_ICD_FILENAMES: privateRequestDirectory + '/no-vulkan-drivers.json'
  }
});
```

That driver path is deliberately absent. No parent environment, loader override,
shell command, training argument or output directory is inherited/constructed.
Attested runtime libraries and platform loader resolution remain parent-owned
trust requirements; `shell:false` is not a substitute for runtime provenance.

| Resource | Limit |
|---|---|
| Request / stdout | 1 MiB each; caller can lower |
| stderr | 64 KiB; caller can lower |
| Native executable / serialized recipe | 512 MiB / 64 KiB |
| Checkpoint / metadata / dataset JSON | 8 GiB / 1 MiB / 16 MiB |
| Frames / dimensions / prepared aggregate | 256 / 4096×4096 / 8 GiB |
| Inspection deadline | 60 s default, 300 s ceiling |
| TERM grace / KILL reap wait | 1 s / 3 s default, 5 s / 10 s ceiling |

Hashing is streamed through the existing IO helper (256 KiB chunks, with its
30-second per-operation deadline); no checkpoint tensor arrays are loaded by
Node. The native CLI has its documented state-validation memory bounds. Output
byte counters saturate and retained chunks never exceed their cap, including
when the child keeps writing after termination begins. Cancellation, timeout,
output overflow and pipe errors send SIGTERM to the detached process group,
escalate to SIGKILL if needed, and wait a bounded time for `close`. The attested
native inspection implementation is a single process and does not launch work.

Success is returned only after scratch cleanup. Cleanup verifies the private
directory and created request inode again, unlinks only that single-linked
regular file and removes only the empty directory. It never recursively deletes
or follows a replacement. Failures before allocation create nothing; normal
native refusal, spawn failure, cancellation and timeout also clean their request
once process closure is observed.

If the process cannot be reaped, or files/directories have been replaced,
hardlinked or populated unexpectedly, cleanup fails closed with
`CLEANUP_REQUIRED`, `cleanupRequired:true`, `scratchDirectory`, `cause` and
`cleanupCause`. For an unreaped child, `cause.code` is `PROCESS_NOT_REAPED` and
`cause.processGroupId` identifies the group needing recovery. The bounded request
is retained when still present; that instance rejects future work with
`INSPECTOR_QUARANTINED`. Parent recovery must confirm process death and directory
ownership before removing anything. Do not retry by bypassing quarantine or
recursively deleting a path from an error. Tests verify foreign entries survive.

Other useful refusals include `INVALID_ATTESTATION`, `INCOMPATIBLE_CAPABILITY`,
`INCOMPATIBLE_BUILD`, `DATASET_MISMATCH`, `INVALID_DATASET`, `UNSAFE_SCRATCH`,
`SPAWN_FAILED`, `NATIVE_REFUSED`, `INVALID_NATIVE_RESPONSE`, `OUTPUT_LIMIT`,
`PROCESS_IO_FAILED`, `CANCELLED`, `TIMEOUT`, and the existing IO/policy codes.
`NATIVE_REFUSED` includes exit code/signal and bounded stderr. Keep diagnostic
paths/text within trusted server logging rather than reflecting them as HTML.

The filesystem checks are optimistic Node pathname observations, not atomic
`openat`/`fexecve` transactions. Parent-owned private roots and locks must exclude
writers throughout inspection; the adapter cannot prevent a malicious same-UID
or privileged writer from racing a checked path. It does not qualify network
filesystems with unreliable change stamps. Deadlines/cancellation cannot preempt
a stalled in-flight kernel filesystem call; cleanup can extend past the deadline
but cannot publish a late successful result. Real process evidence here is on
macOS; Windows is refused by the underlying IO helper.

## Verification and remaining integration

Run from this project:

```sh
node --test apple-training-resume-inspector.test.mjs
node --test apple-training-resume-inspector.test.mjs apple-training-resume-io.test.mjs apple-training-resume.test.mjs
```

Results on this checkout: **75/75 adapter tests passed**, and the combined run
passed **255/255** (75 adapter + 65 IO + 115 policy), with zero failures or skips.
The real CPU refusal and the existing bounded real-file IO checks ran.

The adapter suite uses real temporary files, actual streaming proofs and private
requests. Only the process boundary is faked for success/fault tests. Synthetic
independent v1/v2 fixtures cover fixed/growth, RGB8 and optional depth, regularized
SSIM recipes, frame order, every response proof/check, bad JSON, stale builds,
links, races, bounded output, cancellation, escalation, unreaped processes and
cleanup refusal. Synthetic checkpoint RNG text is deliberately invalid: those
mocked success replies are **not** native validation or real GPU-created state.

One bounded test executes the existing known
`/Users/ben/work/lichtfeld-local-build/training/lichtfeld_mac_train` without
copying or rebuilding it. It hashes that executable as a current byte observation
and submits a synthetic CRC-corrupt checkpoint with drivers unavailable. The
actual CLI refuses with exit 2 and `CRC32 checksum mismatch`; no training output
is created and temporary transport is removed. Its fixture capability/build
values serve only the negative test's preflight, not a capability discovery or
historical build attestation. This test skips when that fixed evidence path or
macOS is absent; it never searches for another executable.

The coordinator separately reports 14 native tests passing on actual
GPU-created fixed/v1 and refine/v2 checkpoints with drivers unavailable and a
failing normal-training control. Those results are documented in the native
protocol handoff, not rerun or relabeled as this adapter's success evidence.
The parent will perform a real successful process-adapter check after handoff.

Remaining parent work: authenticate terminal/quiescent original job provenance,
bind runtime/capabilities and complete source/prepared/build inventories to
historical seals, hold writer-exclusion locks, consume this inspection evidence
in the policy, allocate an exclusively new job, stage and revalidate isolated
copies, preserve total-iteration/camera/config/RNG constraints, validate staging
and launch under the same lock. API/job/UI integration and genuine Studio resume
remain separate. A previously completed job with missing original provenance
does not become eligible by passing inspection now.
