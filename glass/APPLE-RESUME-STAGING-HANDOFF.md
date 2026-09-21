# Exclusive Apple resume copy staging

Owned files only:

- `apple-training-resume-staging.mjs`
- `apple-training-resume-staging.test.mjs`
- `APPLE-RESUME-STAGING-HANDOFF.md`

The adapter composes the existing policy and IO modules without modifying them.
It reserves the policy's fresh job directory, streams exclusive copies, verifies
the complete staged tree and original proofs, then returns the existing policy's
launch description. It never spawns anything, probes capabilities, builds,
prepares data, changes original jobs/checkpoints/PLYs, or writes provenance.
Success means **staging validated under the parent lease**, not Studio
authorization, a native training launch, completed continuation or CUDA parity.

## Parent API

Exports are `createAppleResumeStager`, `AppleResumeStagingError`, and the frozen
`APPLE_RESUME_STAGING_LIMITS`. The async constructor binds one original plan,
trusted roots/file registrations, and a parent-owned lease callback. It returns
a frozen object with `stage({signal} = {})`.

```js
const stager = await createAppleResumeStager({
  plan, // actual prepareAppleResumePlan() result in this policy module instance
  jobsRoot: canonicalServerJobsRoot,
  originalScopes: [
    {root: canonicalParentJobRoot, files: registeredParentRelativeFiles},
    {root: canonicalSourceRoot, files: registeredSourceRelativeFiles},
    {root: canonicalBuildRoot, files: registeredBuildRelativeFiles},
    {root: canonicalShaderRoot, files: registeredShaderRelativeFiles}
  ],
  assertLaunchLease({plan: checkedPlan, jobsRoot: checkedRoot, phase}) {
    // Illustrative parent interface: implement this against the real server
    // lease already acquired for this operation, not a request boolean.
    return checkedPlan === plan && checkedRoot === canonicalServerJobsRoot
      && parentLease.isHeldFor(plan.id);
  },
  // Optional trusted limits; defaults shown.
  limits: {chunkBytes: 256 * 1024, timeoutMs: 60000, cleanupTimeoutMs: 30000}
});
const launch = await stager.stage({signal: parentCancellationSignal});
// Keep this SAME parent lease held for subsequent parent-owned orchestration
// and any eventual spawn. This adapter does not acquire, renew or release it.
```

`parentLease.isHeldFor` above illustrates the interface the parent must supply;
it is not an implemented central lock service. The callback must synchronously
return literal `true` only while its actual lease is held. False, undefined,
objects, promises and thrown errors refuse with `LEASE_LOST`. It must be fast,
nonblocking and free of filesystem mutations. Never use `() => true` as a
production substitute for a lock. The callback receives `{plan,jobsRoot,phase}`
and is checked during construction, before reservation and writes, during
copying and validation, during cleanup, and immediately before policy
consumption. The final `launchLockHeld` value comes from this assertion; no
await or external callback occurs between that assertion and the policy call.

The parent must authenticate the original job, bind historical source/runtime/
checkpoint identities, obtain native inspection, and call
`prepareAppleResumePlan` before constructing this adapter. No HTTP path, hash,
plan, callback, lease boolean or supplied native response is trust authority.
`stage()` accepts only cancellation input. All other operation options refuse.

Scope registrations are explicit server-selected **relative file names** under
canonical roots. Their union must equal `plan.originalFiles` exactly, with no
missing, extra, duplicate or multiply registered path. Nested roots are allowed
if their registered files are disjoint. Register job record, checkpoint, seed,
report, completed PLY where applicable, depth provenance, prepared manifest and
payloads, source inventory, executable and all planned runtime files. These
include files which will be revalidated but not copied. The adapter does not
derive approved roots by taking the dirname of arbitrary plan/client paths.
Configuration arrays/limits are copied before asynchronous IO; mutation of the
caller configuration cannot redirect a pending operation.

The jobs root must already exist, be canonical and owned by the process's real
UID, and have no group/other write bits. Original scopes and every component
must be free of symlinks. A source scope cannot be inside the new job. The
adapter neither creates nor chmods any preexisting root. Its new private
directories must result in exact mode 0700 and its files in mode 0600 under the
server umask; unsupported permissions refuse rather than being repaired.

## Original plan membership and one attempt

The policy keeps issued plans in an internal WeakMap and exports no separate
membership query. Before any filesystem mutation, this adapter calls
`validateAppleResumeStaging(plan, undefined)` and accepts only its specific
`UNSAFE_DESTINATION` refusal, which the current implementation reaches **after**
checking plan membership. The probe supplies no fabricated stage or lock truth,
does not consume the plan, and propagates `UNTRUSTED_PLAN` for clones,
serialized/deserialized plans, foreign module instances and consumed plans.
This dependency is explicit and covered by tests; a changed policy refusal
contract must be reviewed, not silently bypassed. No policy edit was needed.

Each original plan permits one staging attempt across all stager instances in
this module. A local WeakSet claims it at `stage()` entry. A safely cleaned
failure still cannot be retried with that plan (`STAGING_ALREADY_ATTEMPTED`);
the parent must obtain fresh authenticated evidence and a fresh plan. Successful
final policy validation consumes the policy's WeakMap entry too. The returned
object is exactly its frozen `apple-resume-launch-v1` result:

```js
{schema: 'apple-resume-launch-v1', readyToLaunch: true,
 plan, stagedFiles, invocation: plan.invocation}
```

The adapter cannot prevent the parent from replaying an already returned JS
description to a process API. Exactly-once job/launch bookkeeping and continued
lease ownership remain parent responsibilities. Never treat a serialized launch
object as fresh authority.

## Reservation, copies and validation

1. Recheck the parent lease, canonical jobs root and absence of the exact
   `plan.directory`, a direct `apple-UUID` child. Rehash every original through
   its registered `createAppleResumeIO` scope and require its exact original
   path/device/inode/stamp/size/SHA proof. An absent-path observation alone is
   not reservation authority.
2. Reserve only that directory using nonrecursive, exclusive `mkdir(0700)`.
   Existing files, directories and symlinks refuse without adoption, removal or
   chmod. If a competitor wins between absence and mkdir, EEXIST leaves the
   winner untouched. Create only required ancestor directories derived from
   the existing plan's copy paths: currently `resume-input`, `prepared` and
   optional `sensor-depth`. Do not create `output` or `job.json`.
3. Open sources read-only with `O_NOFOLLOW|O_NONBLOCK`; open destinations with
   `O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_NONBLOCK`, mode 0600. Hold checked
   directory descriptors for all components across each copy. Recheck source
   path/descriptor identity and nanosecond stamps before/after reads. Destination
   path/descriptor identity, single-link status, ownership and permissions are
   checked around bounded writes. Explicit positions and partial-write loops
   copy exactly the declared extent; an extra EOF probe refuses source growth.
4. Hash actual source chunks as written. Sync each complete destination, close
   its descriptor, then independently read/hash every destination using the IO
   helper. Require the expected SHA/size **and** the exact newly created inode
   and change stamp, not just matching bytes. Policy validation also rejects
   any destination inode shared with an original or another copy. No links,
   clones, copy shortcuts or dataset/manifest rewrites are used.
5. Rehash **all** original proofs again, including uncopied source, binary,
   runtime, report and completed-PLY evidence. Validate the whole bounded new
   directory tree, comparing both file paths and directory paths with the exact
   planned set. Unknown empty directories and a preexisting empty `output`
   refuse. Confirm `output` absent and perform a last path-identity pass over
   every staged file and original after hashing earlier files.
6. Close owned directory handles, assert the parent lease one final time, and
   call `validateAppleResumeStaging` synchronously. The stage's exclusive
   reservation, mode, canonical path, output-absence and proofs come from the
   operations above. Return only its successful one-use launch description.

All copies preserve original bytes. The checkpoint, prepared camera ordering,
RGB32/RGB8/depth, saved seed and optional depth provenance are carried forward
exactly as the existing plan specifies. The native invocation, recipe flags and
absolute total iterations are the original plan's objects, unchanged. Original
optimizer/strategy/RNG values are neither reconstructed nor reset here. Native
state validation remains the inspection prerequisite enforced by the policy.

Reads can update filesystem atime normally; this module performs no explicit
mutation of any original inode, permissions, timestamps, manifest or record.

## Failure cleanup and quarantine

Before reservation, failure writes nothing. After reservation, ordinary faults,
abort and timeout can clean only this operation's proven owned tree, while the
parent lease is still asserted. Cancellation stops staging but does not cancel
the separate bounded cleanup. Cleanup never reacquires or invents a lost lease.

The adapter records every successful exclusive directory/file creation and
each known completed write's inode, full stat stamp, written extent and SHA.
Before deleting anything it checks the complete owned name set and rehashes
every owned file, including partial files and a just-created empty file. It
requires unchanged ownership, type, link count, stamp and content. It then
unlinks only those individual unchanged files and removes only its empty
directories in reverse order, with parent/path identity and lease checks. No
recursive removal, glob, symlink following, foreign-entry deletion or original
source deletion exists in production code.

Unowned content, missing/replaced entries, modified copied bytes, new hardlinks,
changed permissions, uncertain partial writes, lost leases or cleanup failure
produce `CLEANUP_REQUIRED` with:

- `cleanupRequired:true`, `directory`: the attempted job path;
- `cause`: the original staging failure; `cleanupCause`: the cleanup refusal;
- `ownershipReceipts` when available: recorded directory device/inode/mode and
  file device/inode/stamp/bytes/SHA/uncertain observations for parent recovery.

Receipts describe observations, not current ownership or a deletion warrant.
They may describe entries already removed before a later cleanup fault, or an
original inode which was renamed away from the recorded path. An uncertain
write's recorded digest covers only its last confirmed extent. The parent must
quarantine the operation, inspect receipts under an appropriate recovery lease,
and verify present identities. Never recursively remove `error.directory` or
blindly follow a replacement. The attempted-plan guard remains active whether
cleanup succeeded or failed. A crash can also leave a private partial directory;
there is no persistent staging journal or automatic startup recovery here.

## Bounds and filesystem limits

| Resource | Default / ceiling |
|---|---|
| Individual original file | 8 GiB |
| All original files / copies | 32 GiB / 24 GiB + 16 MiB |
| Original files / copied files | 2304 / 772 |
| Registered scopes / files per scope | 16 / 1024 |
| Copy buffer | 256 KiB default; 1 MiB ceiling |
| Required private subdirectories | 32 maximum |
| Final tree enumeration | copied-file limit + 32 entries; depth 8 |
| Staging deadline | 60 seconds default; 300 seconds ceiling |
| Cleanup deadline | separate 30 seconds default; 300 seconds ceiling |

Byte/count bounds can only be lowered. Time/buffer overrides can rise only to
the listed ceilings. Aggregate original/copy limits are preflighted before any
reservation. Hash/copy/cleanup loops are bounded by recorded extents and use
streaming buffers; no full checkpoint or tensor payload is retained by staging.
Per-operation IO deadlines share the configured staging timeout. The overall
timer propagates cancellation into those IO calls, while direct copy operations
check monotonic deadlines and lease status between filesystem operations.

These checks use Node POSIX pathname APIs and held descriptors. They are not an
atomic `openat`/`fexecve` transaction or a protection against hostile same-UID or
privileged writers. The parent must enforce exclusive writer exclusion for the
source/runtime and new job throughout staging and any later spawn, and must
reject filesystems with unreliable mutation reporting. macOS was tested;
Windows is refused by the underlying IO helper. In-flight stalled kernel calls
cannot be forcibly interrupted. Trusted test hooks or lease callbacks must not
block indefinitely. No successful result is published after the observed staging
deadline or lost lease.

## Tests and remaining orchestration

Tests use actual temporary directories, byte fixtures, streamed reads/writes,
hashes, permissions, hardlinks, symlinks and inode replacements. Fixture cleanup
is confined to each test's independently owned temporary root. The adapter's
optional `hooks(event)` is a deterministic trusted test seam; it cannot replace
IO results or supply a fabricated proof, and production callers should omit it.
Events cover reservation, directory/file creation, reads/writes, copy completion
and final validation/revalidation. The lease callback itself is exercised for
loss before reservation, mid-copy, before validation and at the final commit.

Success fixtures are **synthetic**, independently framed LFVKCP01 v1/v2 bytes
with deliberately invalid native RNG text and explicitly mocked native
inspection. They use real original policy plans and real filesystem proofs;
they do not claim native-created state, native validation, historical provenance
or successful continuation. Fixed/refinement, optional depth, cancelled and
completed parent shapes, recipe flags, independent inodes and byte-for-byte
source preservation are checked. Refusals cover cloned/consumed plans, caller
config mutation, scope gaps/overlap/traversal, bounds, links, replacement races,
unexpected empty directories, changed uncopied originals, cancellation, timeout,
partial-copy cleanup, lease loss, quarantine and concurrent duplicate attempts.

```sh
node --test apple-training-resume-staging.test.mjs
node --test apple-training-resume-staging.test.mjs apple-training-resume-io.test.mjs apple-training-resume.test.mjs
```

Results: **55/55 staging tests passed**. The combined run passed **235/235**
(55 staging + 65 IO + 115 policy), with zero failures or skips. The regression
run includes the existing bounded real-file read-only IO/policy checks, but
staging itself used only its controlled temporary fixtures. No native process,
build, GPU work or training launch was run in this task.

Parent work remains: authenticate historical provenance; retain the real native
inspection evidence; obtain and maintain a genuine launch lease with writer
exclusion; select registered canonical scopes; reserve the UUID in server
bookkeeping without precreating its filesystem directory; invoke staging; and
own subsequent new-job metadata, process launch, interruption/recovery and UI.
Keep the lease held after `stage()` returns. Recheck or discard evidence if
launch is delayed or any relevant state changes. Do not retry a consumed plan,
reuse an old output directory or reinterpret a current hash as historical proof.
The parent separately verified the real inspector process; this staging slice
does not rerun native inspection or stage a historical production job.

2026-09-21 follow-up: `apple-training-launch-lease.mjs` now supplies a real
cooperative job-root reservation, integrated into fresh training and restoration.
Two additional staging tests exercise that reservation and its loss. See
`APPLE-LAUNCH-LEASE-HANDOFF.md`. This resolves the hypothetical callback for
cooperating Studio instances; it does not provide exclusive writer protection
for source/runtime files or complete the remaining resume admission work.
