# Studio Apple resume policy handoff

This deliverable is a **pure policy foundation**, not an enabled resume route.
Only `apple-training-resume.mjs`, `apple-training-resume.test.mjs`, and this file
are owned/added. No filesystem writes, process launches, native builds, GPU work,
network calls, UI/server changes, or changes to existing jobs/PLYs occur in the
policy. The test's one real-artifact read is described below. No commits/push.

**Coordinator integration update, 2026-09-21:** the local trainer now provides
`--inspect-resume-json`, returning before Vulkan initialization or filesystem
writes. Its native tests and the Studio inspection/IO/staging adapters are
implemented; see `APPLE-RESUME-INSPECTOR-HANDOFF.md` and
`APPLE-RESUME-STAGING-HANDOFF.md`. The combined adapter suite passed 310 tests,
and inspection of the real 372 MB tank checkpoint passed in 2.14 seconds.
Missing inspection still fails with `NATIVE_INSPECTION_REQUIRED`; a metadata-only
success cannot authorize a launch. Original launch provenance, actual lease
ownership and process/job integration remain open, so Studio resume is disabled.

## Exact APIs

All exports are from `./apple-training-resume.mjs`:

| API | Result / responsibility |
|---|---|
| `APPLE_RESUME_PIN`, `APPLE_RESUME_LIMITS` | Pinned provenance and fixed policy bounds. |
| `AppleResumeError` | `code`, human-readable `message`, `statusCode:422`. |
| `parseResumeJSON(Buffer, maximum?)` | Bounded UTF-8 JSON; rejects duplicate/escaped duplicate keys, excessive nesting, nonfinite/unsafe numbers and trailing input. |
| `inspectAppleCheckpointMetadata({header, metadataBytes, fileBytes})` | Exact 32-byte `LFVKCP01` v1/v2 envelope, complete JSON prefix and scene/array schema. Returns immutable metadata, byte counts and prefix hashes, always `fullValidation:false`. Recipe/schedule checks belong to planning; CRC, payload floats and RNG semantics require native inspection. |
| `appleResumeRecipeArguments(metadata)` | Complete current recipe to native flag pairs; immutable array. Refuses incomplete/legacy/unknown recipes. No defaults for missing persisted state. |
| `appleResumeInventoryIdentity(root, files)` | SHA-256 of UTF-8 `JSON.stringify` of sorted `[relativePath, bytes, sha256]` rows. Sort uses JS string code-unit ordering, not locale. Does not hash files itself. |
| `prepareAppleResumePlan(trusted, request)` | Validates authenticated snapshots, native inspection and identities. Returns immutable copy list, original-file revalidation list, identities, exact invocation; always `readyToLaunch:false`. No allocation/copy/launch. |
| `validateAppleResumeStaging(plan, stage)` | Requires the original in-process plan, fresh original/staged proofs and parent's held launch lock. Returns a one-use immutable launch description with `readyToLaunch:true`. Consumes that plan on success; reconstructed/persisted plans are rejected. Does not spawn or assert a training result. |

`request` accepts **exactly** `{parentId, totalIterations}`. No request path,
recipe, loss, source, native report, build, environment, seed or output override
is accepted. Totals are absolute, 1..1000, strictly beyond checkpoint iteration
and at least the original job goal. For example, a cancelled 63/1000 job resumes
toward 1000, not another 1000 iterations. A completed 100/100 job needs a total
greater than 100. A completed 1000-step job cannot extend within this Studio cap.

## Trust boundary and input schema

`trusted` and `stage` are **server-internal adapter outputs**, never HTTP JSON.
This pure module cannot attest a filesystem, prove who supplied a hash, acquire
a lock or verify a native executable by itself. A caller inventing successful
proof objects would bypass the trust boundary. The parent must build snapshots
from its authenticated job/source registry and actual read-only IO, and invoke
the native inspector itself. Do not accept a user's inspection JSON or spread a
request into these objects. An unkeyed SHA is a byte identity, not a signature.

Every `FileProof` has:

```js
{
  path, canonicalPath,          // identical absolute normalized paths
  kind: 'file', links: 1, stable: true,
  device: '123', inode: '456',  // decimal strings, from fstat
  stamp: 'opaque adapter stat identity',
  bytes, sha256                // whole file, not just header
}
```

The adapter must use no-follow/opened-file checks, reject symlinks in **every
path component**, nonregular files and hardlinks, prove canonical containment,
and compare descriptor/path device, inode, size, ctime/mtime at nanosecond
resolution before/after streaming SHA-256. `stamp` must include those mutation
indicators. Enforce bounds before reads and recheck after reads; reject races.
JSON proofs additionally supply the exact `data:Buffer`, independently hashed
and parsed by this module. Non-JSON proof byte verification belongs to the IO
adapter/native inspector. Bounded streaming is appropriate for large files.

The top-level snapshot is:

```js
{
  parent: {
    id, jobsRoot, authorized: true, quiescent: true,
    recordSha256, record,       // FileProof + data for job.json
    report,                    // FileProof + data for output/report.json
    seed,                      // FileProof for original seed.ply
    trainedPLY,                // required only for completed parent
    depthManifest,             // FileProof + data if prepared metric depth exists
    binarySha256, runtimeIdentity, sourceIdentity, budgetMiB
  },
  checkpoint: {
    file,                      // FileProof at parent/output/state.lfapple
    header, metadataBytes      // Buffers read from that very file, bounded
  },
  prepared: {
    manifest,                  // FileProof + exact data for prepared/dataset.json
    files                      // exactly all consumed rgb32/rgb8/depth32 proofs
  },
  source: {
    authorized: true, runId, root, identity, files,
    seed: {verified: true, bytes, sha256, gaussians}
  },
  build: {
    file, capabilities,        // executable proof + fresh --capabilities result
    runtimeRoot, runtimeFiles  // complete original shader/runtime asset inventory
  },
  nativeInspection,            // schema below, obtained via trusted execution
  destination: {
    jobsRoot, rootCanonical, id, absent: true // fresh server UUID, same job root
  }
}
```

`parent.authorized` is an authorization decision by the server registry, after
matching the requested ID/run and approved source training. `quiescent` means
the original child/process group is gone and no writer owns its files; a saved
terminal status alone does not prove that. `recordSha256` is the authenticated
record's digest, not a hash offered by a client. The module also checks its IDs,
terminal report, published proofs, progress, exit code, original configuration
and native state. Failed, active or restart-interrupted jobs are refused.

The **original** source/runtime inventories, executable hash and resource
budget must be bound by a server-owned provenance record at original launch (or
recovered from independently trusted historical evidence). Source inventory
must cover all preparation inputs, including model/calibration files, source
images, and saved evaluation split/points3D files when used. The policy checks
the required paths and the original inventory digest; it cannot discover omitted
files. Runtime inventory must cover the actual selected shaders/libraries and
their resolution context, not an arbitrary sample. Capabilities must come from
the exact hashed executable before/after the probe. The same source build ID
alone does not pin mutable external shader bytes.

For depth, the prepared manifest's SHA and registration remain unchanged, all
prepared target hashes are checked, and the original sensor manifest must match
the job's `depthSource` proof and prepared provenance. No sensor exporter,
registration, resizing, depth regeneration or zero-weight substitution is run.
Raw sensor files are not consumed again by the trainer. Their historical audit
remains a prerequisite of the authenticated parent, not a newly inferred audit.

Current bounds: checkpoint 8 GiB, metadata 1 MiB, JSON 16 MiB, nesting 64, 2M
Gaussians, 256 prepared frames of at most 4096x4096, 8 GiB prepared/source input
bytes, at most 1024 source and 256 runtime proofs. These are policy limits, not
claims that any such maximum fits a particular GPU. The parent preserves the
original 64..24576 MiB budget and must retain its admission/concurrency checks.

## Native introspection API contract

Implemented mode: `lichtfeld_mac_train --inspect-resume-json REQUEST.json`.
The native executable advertises `checkpointInspection: apple-resume-inspection-v1`.
The contract below remains required: parse it and return **before constructing Session,
Vulkan/Metal/device state, output directories or training objects**. Exit
nonzero on any unsupported or incomplete validation. Bound stdout, memory,
request/metadata/file sizes and execution time. The current `--resume` path
constructs Session before checkpoint loading, so it must not be used as a probe.

Input needs the exact checkpoint path, prepared manifest path, all bounded file
identities, build identity, and explicit recipe argument vector. Also send the
UTF-8 bytes of `JSON.stringify(parsedMetadata.schedule_state.recipe)` as
`expectedRecipeJSON`. Native code must parse and semantically compare this JSON
with both saved recipe and the recipe constructed by the real argument parser;
hash these provided JSON bytes for `recipeSha256`. Do not independently dump
nlohmann JSON and assume its numeric serialization matches JS byte-for-byte.

Reuse/refactor the CPU `load_checkpoint` validation and the actual trainer's
recipe, schedule, camera and RNG checks. Required evidence:

1. Same opened stable regular checkpoint: full SHA/size, exact LFVKCP01 v1/v2
   envelope, exact metadata/array ordering and lengths, CRC32 over all bytes
   except its trailing little-endian CRC, no truncation/trailing bytes.
2. All scene arrays and six groups' **m and v** finite and correctly sized,
   physical SH padding included; v2 scores finite/nonnegative and N-sized.
3. Full schedule/topology/strategy state consistent. Do not initialize missing
   counters, moments or scores. Recipe equality uses real parsed FP32/double
   semantics; all flags and current build must match.
4. Deserialize `mt19937_64` with the **same executable's C++ library**, consume
   the entire serialized string (apart from permitted whitespace), and validate
   a lossless serialization round-trip. Do not advance, reseed, substitute
   another RNG, or assume another standard library's state representation.
5. Exact raw dataset SHA plus every prepared payload's SHA/size; finite RGB in
   [0,1], uint8/FP32 equivalence when present, finite nonnegative metric depth,
   valid-pixel counts and registration. Validate complete camera/order/split
   semantics with the same trainer routines. No reordering or subsampling.
6. Return identity proofs tied to the current binary and checkpoint/manifest
   bytes. Partial inspections never return `complete:true`.

Required output accepted by the policy:

```js
{
  schema: 'apple-resume-inspection-v1', complete: true, gpuInitialized: false,
  pinnedRevision, buildIdentity, binarySha256,
  checkpoint: {path, bytes, sha256, headerSha256, metadataSha256},
  datasetId, recipeSha256, rngStateSha256, // SHA of decoded RNG UTF-8 string
  recipeArguments,                       // exactly appleResumeRecipeArguments()
  preparedFiles: [{path,bytes,sha256}, ...],
  checks: {
    crc32: true, finitePayload: true, allAdamMoments: true,
    strategyState: true, rngRoundTrip: true, recipeMatch: true,
    datasetPayloads: true, cameraOrder: true
  }
}
```

`preparedFiles` order is manifest, then each frame's rgb32, optional rgb8,
optional depth32, in original frame order. Header hash covers all 32 bytes;
metadata hash covers the exact metadata bytes. Native recipe arguments exclude
dataset/resume/output/iterations/budget and match the helper's ordered flag list.
Checks are assertions of actual completed validation, never inferred from magic
or CRC alone. Nonnegative Adam second moments, if required by a future trainer,
should be part of that version's native contract; this slice follows the current
serializer's finite moment checks without inventing new checkpoint contents.

## Staging and launch ownership

The plan contains `copies`, `originalFiles`, `identities`, `recipe` and
`invocation:{file,args,cwd,shell:false}`. Arguments include original loss,
`lr-scale`, `depth-weight`, `scale-reg`, `opacity-reg`, applicable `ssim-weight`,
strategy and all five applicable refinement flags. SSIM flags are omitted for
non-SSIM losses because the native parser rejects them. Fixed-count cannot
receive refinement flags. FP32 values use exact round-trip decimal values;
subnormals/negative zero are conservatively refused because `std::stof` error
behavior is not a safe implicit conversion contract.

`--resume` restores saved moments, scores, schedule and RNG; no `--seed-ply` or
`--seed` is passed. The original initial seed is not persisted and is not
invented. Preserving the full saved RNG state is the continuation requirement.
The checkpoint is never converted to/from CUDA `.resume` or `.lfapple` variants.
The original `seed.ply` and optional sensor-depth manifest are also copied as
provenance for a later resume of the new job. They are not seed/training inputs
in this invocation. The parent must persist the copied sensor manifest's new
owned path in the new job's `depthSource` descriptor, preserving SHA/size.

Parent integration sequence:

1. Authenticate/snapshot the existing job, its original provenance and current
   build/source. Run the new CPU inspector. Build the immutable review plan.
2. Under the parent launch/allocation lock, create the new UUID job directory
   exclusively, mode 0700. Exclusively copy each plan input to its prescribed
   path (no hardlink/symlink, no overwriting). Preserve dataset.json **bytes**;
   its old absolute `source` remains provenance, while trainer inputs are the
   new manifest's direct-child prepared payload copies. Do not call preparation.
3. Stream-verify the copies, rehash/re-stat every `plan.originalFiles` entry,
   and confirm output remains nonexistent. Include all file entries (recursively,
   excluding only the required parent directories) in the stage snapshot:

   ```js
   {
     directory: plan.directory, canonicalDirectory: plan.directory,
     exclusivelyReserved: true, mode: 0o700, outputAbsent: true,
     launchLockHeld: true,
     entries: plan.copies.map(c => c.relative), // actual complete disk inventory
     originals: [/* fresh FileProofs for ALL originalFiles */],
     files: [/* fresh FileProofs for ALL copies at new paths */]
   }
   ```

4. Call `validateAppleResumeStaging`. Keep private ownership and the lock through
   spawning the returned exact argv with `shell:false`, sanitized environment
   and cwd. No extra files/job.json are permitted in the verified staging
   inventory; persist new job state after this check using the held lock. Keep
   source resolution and runtime environment identical to the attested build;
   no environment-based shader override. Helpers do not close OS races against
   an unrelated privileged writer; the adapter must enforce exclusive ownership.
5. Publish a new job and outputs only. Retain parent linkage, total/completed
   counts, all plan identities and full provenance for future resumes. Native
   output publication/verification/cancellation remain parent responsibilities.
   On failure, clean only the new staging area, never old jobs or published PLYs.

## Existing records and supported scope

Supported policy: Apple `LFVKCP01` envelope v1 for fixed-count and v2 for
gradient-refine, **only the complete current recipe version 2**, same binary,
build/runtime assets, source/prepared data, camera set and original options.
RGB, uint8 targets, depth (including zero-weight controls), SSIM, activated-mean
regularization and refinement flags are preserved. Header versions and recipe
versions are different concepts; a recipe version number alone is insufficient.
Unknown/missing recipe fields and older version-2 recipes lacking later
regularization/depth fields refuse. This strict module does not change existing
training, completed-job viewing or `.lfapple` support elsewhere.

As of 2026-09-21, `apple-training.mjs` publishes checkpoint SHA/size for both
verified cancelled and completed jobs. These descriptors validate the header
and bytes; `nativeStateValidated:false` and `resumeAuthorized:false` remain
explicit. Cancelled `artifactVerified:false` is expected and does not by itself
prohibit checkpoint inspection. Restoration retains and verifies an original
checkpoint descriptor when present; older completed jobs do not gain one merely
because `state.lfapple` exists beside their PLY.

New jobs also save original source observations and, when advertised by the
native build, executable/shader observations. See `APPLE-SOURCE-PROVENANCE.md`
and `APPLE-RUNTIME-PROVENANCE.md`. Their sidecar hashes and versioned identities
survive restoration. These are still incomplete runtime proofs: loaded dynamic
libraries, the Vulkan driver/OS, writer exclusion and a held launch lease remain
unobserved. They do not authorize resume or qualify CUDA checkpoint transfer.

Do not compute current hashes and call them historical proofs, silently migrate
missing recipes, or reset state. Historical jobs lacking required original
evidence remain ineligible for continuation even when their outputs still view
correctly. Native state inspection and the complete admission/launch transaction
remain required before a resume endpoint can consume these observations.

Stable refusal categories include `FOREIGN_JOB`, `NONTERMINAL_JOB`,
`INCOMPATIBLE_JOB`, `CHECKPOINT_PROOF_MISSING`, `STALE_ARTIFACT`, `STALE_JOB`,
`STALE_DATASET`, `FOREIGN_SOURCE`, `UNSUPPORTED_RECIPE`, `INCOMPATIBLE_CONFIG`,
`INCOMPATIBLE_BUILD`, `ITERATION_CONFLICT`, `CORRUPT_CHECKPOINT`, `CORRUPT_STATE`,
`CORRUPT_JSON`, `SIZE_LIMIT`, `UNSAFE_PATH`, `UNSAFE_DESTINATION`,
`NATIVE_INSPECTION_REQUIRED`, `NATIVE_INSPECTION_FAILED`, `STALE_STAGING` and
`UNTRUSTED_PLAN`. Exceptions contain a specific human-readable reason.

## Evidence and validation

Read actual local `apple-training.mjs`, its tests, and native
`src/training/vulkan/train_main.cpp`, `checkpoint.cpp/.hpp`, refinement behavior
and `tools/mac_training/prepare_dataset.py`. The pinned reference is
`02f40876803a2cfb78c9602be2dc05a4e433280f`; the Mac experimental serializers and
recipe are local working-source behavior, **not claimed to be CUDA checkpoint
serializers at that upstream pin**. Read-only source SHA-256 observations:

| Source | SHA-256 |
|---|---|
| Studio `apple-training.mjs` | `02e1adcd57d2afaaf8d761f70e9bbb9dba59bbe8a5ff6c940defd218ccfccd1c` |
| Native `train_main.cpp` | `8ca5be600ce444431652c66f6ab5fe9d41ab63c6210f96e5b550e39a3e03beb0` |
| Native `checkpoint.cpp` | `740dd78f30d035e42d89cc58ce93a71c643d27764d13587268b79b9a490ce87b` |
| `prepare_dataset.py` | `514c6543ec626b720992e9da4172fe0919f04ffe84b603aafca98b1f7ad3aad8` |

Local binary `/Users/ben/work/lichtfeld-local-build/training/lichtfeld_mac_train`
was initially queried with read-only `--capabilities`: build identity
`391e110a62a6d73decc757d5d879bb750cb72da3a5b3ee43894a4da672a5d2be`,
no inspection mode/capability. A final read-only probe observed
`0d9c4944096c6e2f1057ed99f4a7180b7d9bb58ebca64ed606a2bf66d3d1af2e`
after concurrent parent work; still no inspection capability. No training was
run by this task. These are observations, not proof a binary matches every
current dirty source file. Shared `server.mjs` also changed concurrently; it was
not edited by this task.

The explicitly identified saved checkpoint
`workspace/apple-training/apple-03254992-dfde-406e-8459-3c0d2add8c48/output/state.lfapple`
was read for its 32-byte header and 7,861-byte metadata only. File size:
372,007,897; envelope v1, iteration 63, 500,000 Gaussians, old recipe v1/build
`b82aad8f6e727def45d1c81a2e6805085e3c7a913da1857ec5bf4c3571e3f01e`.
The test confirms `fullValidation:false` and explicit recipe refusal. It neither
authenticates the large payload/CRC nor claims that this checkpoint can resume.
This fixed-path test skips if absent on another machine; no discovery scan.

All success-path checkpoint bytes and native inspection results in unit tests
are **synthetic**, with an explicitly mocked native adapter. The independent
fixture writer uses the verified little-endian layout, explicit physical tensor
dimensions and an independent CRC implementation; it does not use production
envelope/argument helpers to construct expected results. Tests cover real-prefix
refusal, framing/overflow/truncation, escaped duplicate JSON keys, SH padding,
complete option preservation, missing state, current/foreign/corrupt proofs,
recipe/build/source changes, all native validation gates, and copy isolation.
No native-produced success fixture or GPU continuation equivalence is claimed.

Validation: `node --test apple-training-resume.test.mjs` — **115/115 passed**,
zero skipped here (including the bounded real prefix test).
`node --test apple-training.test.mjs apple-training-depth.test.mjs` — **302/302
passed**. Existing regression tests use fake training children plus read-only
capability/Pillow probes; no native training was executed.
The parent still needs native CPU inspection, trusted original provenance,
filesystem/staging integration, and a bounded same-build stop/resume comparison
on Apple hardware before enabling Studio resume. None of those dependencies
may be replaced with synthetic evidence or a new initialized optimizer/RNG.
