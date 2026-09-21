# Read-only Apple resume IO handoff

Added only `apple-training-resume-io.mjs`, `apple-training-resume-io.test.mjs`,
and this handoff. The existing policy, job manager, server/UI, native sources and
build configuration are unchanged by this task. Existing jobs, checkpoints,
prepared data and PLYs are read only. No process launch, copying, installation,
metadata retrofit, native/GPU build or resume execution is implemented here.

The adapter produces **current filesystem observations**. Neither hashing a
file nor successfully parsing it authenticates a caller, establishes historical
provenance or proves that training can resume. Parent-owned authorization,
original provenance, native inspection and orchestration remain mandatory.

## API

Exports: `createAppleResumeIO`, `AppleResumeIOError`, `APPLE_RESUME_IO_LIMITS`.
Creation is asynchronous because it verifies and pins the trusted root and all
its existing ancestor directory identities.

```js
const io = await createAppleResumeIO({
  root: approvedCanonicalJobDirectory, // server registry, never an HTTP path
  files: {
    record: {relative: 'job.json', maxBytes: 16 * 1024 ** 2},
    manifest: {relative: 'prepared/dataset.json'},
    checkpoint: {
      relative: 'output/state.lfapple',
      maxBytes: 8 * 1024 ** 3,
      expected: {bytes: authenticatedCheckpointBytes, sha256: authenticatedSHA}
    }
  },
  directories: {job: '', prepared: 'prepared'},
  // Optional LOWER bounds; defaults shown. None are request-body options.
  chunkBytes: 256 * 1024, inventoryBytes: 8 * 1024 ** 3,
  directoryEntries: 2048, directoryDepth: 32, timeoutMs: 30000
});
```

The constructor copies the allowlists; later mutations of the configuration
cannot redirect a read. Keys are opaque server-selected names. File methods
accept only registered keys, not relative/absolute paths. Directory discovery
and absence checks require their own explicit directory keys. `root` must
already be absolute, normalized, canonical and free of symlinks at every level.
The adapter never resolves an untrusted symlink into an approved target.

Every method accepts optional `{signal: AbortSignal}` as its final argument:

| Method | Result |
|---|---|
| `hashFile(key, opts?)` | Whole-file SHA-256 `FileProof`, streamed from one checked descriptor. |
| `readJSON(key, opts?)` | `FileProof` plus `data:Buffer` and parsed `value`. Exact raw JSON bytes are hashed. Uses the policy's duplicate-key/UTF-8/depth/number checks; requires an object root. |
| `readCheckpoint(key, opts?)` | `{file:FileProof, header, metadataBytes, envelope, fullValidation:false}`. Reads validated prefix and hashes **all** checkpoint bytes, including the CRC trailer, from the same descriptor. Does not validate CRC or payload/RNG semantics. |
| `readCheckpointPrefix(key, opts?)` | Explicit `kind:'checkpoint-prefix-only'` observation, header/metadata/envelope, stat identity, `fileBytes`, `bytesRead`, `fullValidation:false`, `expectedHashChecked:false`. No `file`, `sha256`, or policy-compatible file proof. |
| `inventory(keys, opts?)` | `{root, files, bytes, identity, completeTree:false}`. Preflights every extent and aggregate limit, hashes all selected files, and rechecks their identities before returning. Preserves caller file order. |
| `revalidate(key, previousProof, opts?)` | Rehashes the complete file and requires all previous path/device/inode/stamp/size/SHA fields to match. Previous proof must come from server-owned evidence. |
| `listDirectory(directoryKey, opts?)` | Bounded recursive **metadata** listing of the explicit scope, including empty directories. Returns `entries`, file-relative `files`, `directories`, root mode/identity, `completeTree:true`, `hashed:false`. Never follows symlinks or discovers unrelated roots. |
| `checkAbsent(directoryKey, opts?)` | Checks one registered path under existing, verified parent directories. Returns `{path, absent:true, parent, parentStamp, reserved:false}`. Any existing entry, including a dangling symlink, refuses. Does not reserve or create anything. |

Whole-file proofs match the existing policy exactly:

```js
{
  path, canonicalPath: path, kind: 'file', links: 1, stable: true,
  device: '...', inode: '...', bytes, sha256,
  stamp: 'posix-stat-v1:dev:ino:mode:uid:gid:nlink:size:mtimeNs:ctimeNs'
}
```

The stamp encodes decimal bigint fields, with nanosecond mtime/ctime. Atime is
excluded: ordinary reads can update it at the filesystem's discretion. The
module performs no explicit write, chmod, utimes or metadata repair. Buffers
returned by JSON/prefix reads are independent allocations but mutable by their
caller; retain them within the trusted server boundary. The policy independently
checks JSON bytes against their proof when planning.

`expected` is optional for observation and mandatory where parent provenance
requires an existing authenticated identity. If supplied it must contain both
size and SHA. Size is checked before reading; SHA is checked after a full read.
A prefix-only read explicitly **does not check expected SHA** and can never be
used as the checkpoint proof. Results do not invent `authorized`/`verified`
claims. A client-supplied hash is still a client claim.

Inventory `identity` uses the existing `appleResumeInventoryIdentity` helper:
SHA-256 of UTF-8 `JSON.stringify` of `[relativePath, bytes, sha256]` rows sorted
by JS string code-unit ordering. Tests also independently construct the exact
wire JSON. Configure the scope root to match the policy's `source.root` or
`build.runtimeRoot`; changing that root changes relative names and the digest.
An explicit selected-file inventory is not proof that the complete directory
was inventoried. Multiple selected paths aliasing the same inode are refused.

## Filesystem checks and bounds

For each operation, the adapter opens each directory component from `/` using
`O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK`, holds those descriptors
during the read, and compares path/descriptor identities. It rejects a changed
approved root/ancestor rather than silently accepting its replacement.

Before reading payload bytes it lstats the leaf, requires a nonempty regular
file with `nlink == 1`, opens with `O_RDONLY | O_NOFOLLOW | O_NONBLOCK`, and
compares complete path/descriptor stat identities. `NONBLOCK` prevents a FIFO
replacement between lstat and open from hanging the open. Size and hardlink
checks repeat on the descriptor after each chunk. Final checks compare both
descriptor and path identities, canonical path, and held directory identities.
All acquired handles close on success, parser failure, cancellation or IO error.

Within the approved root, directory stamps also include size, links, mode,
ownership and mtime/ctime, so additions/removals during a read invalidate the
operation. Above the root, only directory identity/mode/ownership are pinned;
unrelated changes to siblings in shared ancestors such as `/private/tmp` do not
invalidate the scope. Directory link counts greater than one are normal; the
single-hardlink rule applies to regular files. Directory snapshots recheck every
observed nested file and directory before returning a complete listing.

Limits (constructor overrides cannot raise the listed byte/count ceilings):

| Resource | Bound |
|---|---|
| Registered files / directory keys | 1024 / 64 |
| Individual file / aggregate selected inventory | 8 GiB / 8 GiB |
| JSON / checkpoint metadata | 16 MiB / 1 MiB |
| Streaming chunk | 256 KiB default; at most 1 MiB |
| Recursive directory entries / depth | 2048 / 32 |
| Absolute path components held at once | 128 per guard |
| Cooperative deadline | 30 seconds default; configurable to 300 seconds |

Full reads additionally make one one-byte EOF probe. File growth cannot turn
hashing into an unbounded append-following loop. Declared checkpoint lengths use
bigint arithmetic and are checked against actual file size before allocating
metadata. Header magic/version/length/extent failures stop after at most 32
bytes. Full checkpoint hashing has bounded resident buffers; no tensor payload
is retained or interpreted by this adapter. JSON parsing can use memory in
addition to the bounded raw buffer; it follows the existing policy parser.

Darwin and Linux with the required POSIX flags and bigint nanosecond stat fields
are permitted. Tests here ran on macOS; Windows is refused, not emulated.
Empty files, symlinks (even pointing inside), file hardlinks, special files,
missing/non-directory ancestors, unsupported stat fields, excess sizes, changed
identities, unknown keys/options and incomplete observations fail closed.

These are optimistic stable-snapshot checks using Node's pathname APIs, **not
an atomic `openat`/`openat2` traversal or filesystem transaction**. Parent locks
and private ownership must exclude concurrent writers during authentication,
staging and launch. The adapter cannot prevent mutation after return or prove
that an unrelated privileged writer cannot race it. Network/FUSE filesystems
with unreliable/coarse change reporting, stat spoofing and hostile privileged
writers are not qualified by these tests; the parent must refuse that execution
environment or supply stronger native IO. Do not describe `stable:true` as a
future immutability guarantee. Cancellation/deadlines are checked between IO
operations; they cannot preempt an in-flight stalled kernel filesystem call.

## Parent orchestration still required

1. Authenticate the job ID against the server registry, verify terminal status
   and quiescence, and select approved canonical job/source/build roots. Obtain
   historical record/checkpoint/source/runtime identities from trusted evidence.
   Creating a new observation does not retrofit those missing original seals.
2. Read job/report/manifest JSON by registered keys. Read the checkpoint with
   `readCheckpoint`, using its historical SHA/size where available. A successful
   full SHA does **not** substitute for the parent-owned native CRC/tensor/Adam/
   strategy/RNG/recipe inspection. Retain the raw metadata and exact manifest.
3. After authenticating the prepared manifest's hash against checkpoint dataset
   identity, validate direct-child payload names/dimensions with the policy and
   construct a new explicit payload allowlist. Each expected SHA/size comes from
   that authenticated manifest. The IO module never follows its absolute
   `source` field or discovers/reprepares source data automatically.
4. Collect source/runtime inventories under their original roots and compare
   original sealed digests. Runtime selection remains the parent's decision:
   hash every actually selected shader/library plus executable and bind the
   environment/resolution context. One successful shader proof is not a complete
   build inventory. The module never probes capabilities or launches native code.
5. The parent performs any new-directory allocation and exclusive copies. For
   validation, configure another scope for the new job, list its entire bounded
   tree, and hash precisely the planned copies. Compare `listing.files` with
   plan destinations **and compare `listing.directories` with only the required
   ancestor directories**. Unexpected empty directories must not disappear from
   the check. In particular, an existing empty `output` is not “absent.” Use a
   fresh `checkAbsent('output')` under the held parent lock.
6. Rehash all original inputs via `revalidate`, verify staged-copy identities,
   and assemble the existing policy's `stage` object. `exclusivelyReserved` and
   `launchLockHeld` are parent-owned facts, not inferred from mode 0700 or an
   absence result. An absent-path observation reserves nothing. Keep ownership
   and the lock through any later launch; only the parent may launch/integrate.

## Coordinator native request contract

The coordinator has supplied the request schema for its CPU-only
`--inspect-resume-json` implementation in `train_main` and
`resume_inspection.{hpp,cpp}`. This adapter does not implement, invoke or claim
validation of that command. Native tests and experimental capability exposure
remain coordinator-owned. Its `apple-resume-inspection-v1` response is intended
for the existing policy's `nativeInspection` field.

Request assembly from the IO results is deliberately explicit; strip observations
to just the requested path/size/SHA fields rather than serializing Buffer data,
parsed JSON or local stat fields into the wire request:

```js
import {appleResumeRecipeArguments} from './apple-training-resume.mjs';

// All values below are trusted server-owned observations. checkpointRead MUST
// come from readCheckpoint(), never readCheckpointPrefix(). binaryProof is the
// proof of the actual native executable selected by the coordinator.
const wireFile = ({path, bytes, sha256}) => ({path, bytes, sha256});
const metadata = checkpointRead.envelope.metadata;
const nativeRequest = {
  schema: 'apple-resume-inspection-request-v1',
  binary: wireFile(binaryProof),
  checkpoint: wireFile(checkpointRead.file),
  dataset: wireFile(datasetJSONProof),
  preparedFiles: [datasetJSONProof, ...orderedPayloadProofs].map(wireFile),
  recipeArguments: appleResumeRecipeArguments(metadata),
  expectedRecipeJSON: JSON.stringify(metadata.schedule_state.recipe)
};
```

`orderedPayloadProofs` must follow the **original** manifest frame order, with
each frame's rgb32, then optional rgb8, then optional depth32. Do not sort by
filename or reuse the sorted inventory digest rows for this list. `inventory`
preserves its input key order, so its `files` can supply this list when the parent
registered/selected keys in that exact order. `preparedFiles[0]` and `dataset`
must identify the same exact raw manifest file. Before selecting payloads, bind
its SHA to the saved `schedule_state.dataset_id` and validate each payload name
as a direct child (the policy's `[A-Za-z0-9][A-Za-z0-9_.-]*` subset), size and
declared SHA. Do not use the manifest's absolute source path as an IO root.

The native implementation rechecks actual executable identity, checkpoint
CRC/finite state, the shared parsed CLI recipe, shared dataset/camera validation,
strict RNG and topology. Keep the files quiescent and the same binary selected
through request generation and inspection; revalidate after the child completes.
`expectedRecipeJSON` is the exact JS serialization specified by the coordinator,
not a separately canonicalized or C++-dumped substitute. An old/incomplete recipe
will still fail `appleResumeRecipeArguments`; the adapter adds no defaults.

The parent decides how to transmit the request, bound subprocess stdout/time,
verify the native response and clean temporary transport files. No request file
is written and no child is started by this module. Successful request assembly
is not authorization to launch training or evidence of completed native tests.

Useful refusal codes include `NOT_ALLOWLISTED`, `INVALID_ALLOWLIST`,
`UNSAFE_PATH`, `UNSAFE_FILE`, `ROOT_CHANGED`, `UNSTABLE_PATH`, `UNSTABLE_FILE`,
`MISSING_FILE`, `PATH_EXISTS`, `ACCESS_DENIED`, `IDENTITY_MISMATCH`, `SIZE_LIMIT`,
`TRUNCATED_FILE`, `ABORTED`, `TIME_LIMIT`, `UNSUPPORTED_PLATFORM`,
`UNSUPPORTED_FILESYSTEM` and `IO_FAILURE`. Existing `AppleResumeError` parser
codes propagate unchanged. No partial proof/list is returned on refusal.

## Evidence and tests

Read-only inspection was confined to previously known paths:

- `workspace/apple-training/apple-03254992-dfde-406e-8459-3c0d2add8c48`:
  `job.json`, `seed.ply`, flat `prepared` and `output` directories. The saved
  manifest has 256 frames and legacy rgb32 payloads without rgb8. The tests read
  job/manifest JSON, hash only `prepared/0000.rgb32` (589,824 bytes), and inspect
  only 7,893 bytes of the 372,007,897-byte checkpoint. Its recipe-v1/iteration-63
  prefix remains ineligible under the existing policy. No full native state
  validation or full hash of that large real checkpoint is claimed.
- `/Users/ben/work/lichtfeld-local-build/training/training-shaders`: direct SPIR-V
  files. The test hashes only the known `depth_loss.spv`, bounded to 1 MiB. The
  observed preview app bundle had no Resources directory; native preview shader
  selection may use an environment override or compiled development path.
  `find_shaders` was read, not executed. These observations do not establish a
  complete runtime/build identity.

Fixed real-path tests skip when their explicitly identified evidence is absent;
they do not search for alternatives. All checkpoint bytes written by tests are
independent **synthetic** LFVKCP01 fixtures, not native/GPU outputs. Native RNG,
optimizer/payload semantics and CRC acceptance are never fabricated here.

Tests use real private temporary directories, files, symlinks, hardlinks, FIFOs,
permission changes, reads, writes and inode replacements. Only those temporary
fixtures are mutated. Trusted optional `hooks(event)` permit deterministic race
or error injection around actual IO; they cannot override stat/read results or
supply a fake proof. Hooks must never be wired to request input or enabled as a
production callback mechanism. Events include file open/read/final validation/
close, inventory final validation, directory enumeration/validation and absence
probes. Fault/cancellation tests verify real handle cleanup and later reuse.

Run `node --test apple-training-resume-io.test.mjs apple-training-resume.test.mjs`.
Result here: **180/180 passed** (65 IO tests plus 115 existing policy tests), zero
failed/skipped; this includes the two bounded real-path IO checks. The IO and
existing policy suites are the bounded validation target; no shared
integration, training launch or completed-continuation parity claim is made.
