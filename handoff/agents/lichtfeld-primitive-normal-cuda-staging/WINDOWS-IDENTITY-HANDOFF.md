# Windows request identity portability fix — sealed offline delivery

No CUDA or Apple GPU ran. One explicitly authorized <=30-second SSH **file-only**
diagnostic ran, after eight deterministic local legacy-reader tests passed. Both
failed captures and both consumed attempt markers remain unchanged. The new native
Windows handle-opening path is CPU-mocked/static-tested, not yet exercised remotely.
A fresh capture grant remains necessary. Full parity remains false.

## New immutable request

`/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/prepared/20260921T044917932653Z`

- Request SHA256: `9a3e380c559511054d99b188c184457eef62728ded1eebc3b820dd114ac61f5b`
- Worker SHA256: `bc41d8bb5d5d9140d7512dbb79911f38ef8e310e578a195cff511fcee4105abe`
- Unchanged source SHA256: `00928a1968d4506567ba0b12e6f6c07b333b63004546517300e743a90f136cd1`
- Unchanged numerical policy SHA256: `d68ba25d92e9244b5bac2f5c0a227399e36930dd76549ccde2d2c00a060c620e`

`WINDOWS-IDENTITY-READINESS.json` verifies source byte equality, all 14 blobs and
12 excerpts, prepared read-only permissions, both failed-attempt manifests, and
unchanged workload/admission/limits. Only `attempt_identity` and `owned_code_sha256`
changed in the request. This supersedes the readiness/command in the earlier
UTF-8 handoff; prior source, comparator and semantic exclusions still apply.

## Observed cause, not an inferred mutation

The saved bootstrap and supervisor identified exactly:
`C:\Users\VFL\AppData\Local\Temp\lfs-cuda-primitive-normal-20260921T043658254239Z\request.json`.
The diagnostic queried only that file and returned metadata/hash, never contents.
It used a 30-second transport bound, 10-second read bound and 16 MiB byte bound.
No NVIDIA/process/runtime query, dependency action, write, cleanup or retry occurred.

Actual host observation: Windows 10 build 19045, CPython 3.12.10, MSC v.1943 x64.
All pre/post identity fields were stable within each API. **Only cross-API
`st_ctime_ns` differed**:

| Field | fstat (before and after) | stat/lstat (before and after) |
|---|---:|---:|
| st_ctime_ns | 1789965419685554100 | 1789965419676875300 |
| st_mtime_ns | 1789965419685554100 | 1789965419685554100 |
| st_birthtime_ns | 1789965419676875300 | 1789965419676875300 |

The path API's ctime equals birthtime; descriptor ctime equals the observed mtime.
No general claim is made about every Windows/Python version's ctime semantics.
Byte count was **1,282,906** and SHA256 was exactly the consumed request's
`c51671d35759b69035800eb013a8fa75033a453a18bc240cc69c05af39acb0ff`.
The old compound refusal was an API representation mismatch in this observation,
not evidence of changed file bytes.

All raw pre/post stat/fstat/lstat fields and comparison labels, script, startup
marker, transport result, pre-diagnostic local tests and SHA manifest are in:
`/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/diagnostics/request-stat-043658/`.
The transport completed with exit 0 and its local owned process reaped. This was
exactly one read-only diagnostic; no second query was made.

## Why the proof retains change detection

`primitive_normal_windows_file.py` uses the existing admission adapter's ctypes
`WinDLL` / `GetFinalPathNameByHandleW` / `msvcrt.get_osfhandle` pattern. It adds
read-only `CreateFileW` with `OPEN_EXISTING`, `FILE_SHARE_READ` only and
`FILE_FLAG_OPEN_REPARSE_POINT`. No file is created, truncated or modified. This
refuses incompatible existing writers and denies new writes/deletes while held.
The resulting handle transfers once to a binary, non-inheritable CRT descriptor;
owned handles/descriptors close on success and every tested exception path.

The proof is now:

1. Require a canonical absolute DOS path; refuse UNC/device paths, alternate streams,
   noncanonical components, missing identity fields or unbounded paths/bytes.
2. `lstat` every component before reading; refuse all reparse points/junctions and
   non-directory ancestors. Record the file's complete path-stat identity.
3. Open and hold the read-only share-locked descriptor. Require a regular disk file,
   one link, bounded size, nonzero volume/file identifiers, no reparse attributes,
   and a final handle path matching the intended canonical path.
4. Read bounded binary bytes. Check the same held descriptor **before vs after**.
5. Keep the first descriptor held and reopen the path with the same read-only flags.
   Compare **fstat of descriptor 1 vs fstat of descriptor 2**, plus final handle paths.
6. Recheck components and path-stat metadata against their pre-read values using the
   **same path API**, then check both descriptors again and require exact byte count.

Every original descriptor field (`dev`, `ino`, size, mtime_ns, **ctime_ns**, nlink)
is still compared exactly, now across the same API. Mode, birthtime, file attributes
and reparse tag are also exact. Path ctime remains independently checked pre/post.
No ctime tolerance, platform-wide ignored field, timestamp substitution, or weak
size/hash-only fallback is introduced. Missing/zero identity support refuses.
Last-access time is excluded, as before, because reading itself may update it.

This addresses the observed semantic mismatch without defining new Windows raw
struct layouts or pretending a mocked Win32 call is a native qualification. The
new Windows opening/handle proof still needs actual execution during a future
separately authorized capture. Posix read behavior and CUDA math are unchanged.

## Changed code and actual tests

Changed existing files:

- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/primitive_normal_common.py` — dispatch Windows reads to the stronger platform-specific proof; Posix implementation unchanged.
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/cuda_primitive_normal_reference.py` — include the self-contained Windows helper and tests in owned hashes, embed the helper into the remote worker.
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/verify_offline.py` — run the identity regression suite with the existing qualification.

New code/tests:

- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/primitive_normal_windows_file.py`
- `/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/test_primitive_normal_file_identity.py`

New proof/handoff: `WINDOWS-IDENTITY-{HANDOFF.md,READINESS.json,DELIVERY-SHA256.json}`;
new artifacts remain inside `verification/`, `diagnostics/` and the new prepared directory.

Verification:
`/Users/ben/work/lichtfeld-primitive-normal-cuda-staging/verification/20260921T044826298666Z/verification.json`.

- **99 Python tests pass**, including 33 identity tests. The local suite covers the
  actual observed API metadata disagreement, every retained identity field on the
  held descriptor and reopened descriptor, independent path-stat field changes,
  transient descriptor changes even when final state would be restored, final-proof
  races, redirection/replacement, hardlinks/reparse ancestors, unavailable metadata,
  short/growing reads, byte limits, CRLF/control-Z byte preservation, handle conversion,
  sharing refusal and cleanup on faults. These use deterministic injected Win32
  boundaries and synthetic bytes; no native Win32 reader execution is claimed.
- **1,292** parser/hash/policy checks pass normally and with ASan/UBSan; parser CLI
  interoperability passes in both builds.
- **1,154** independent CPU/FD checks pass normally and with ASan/UBSan.
- Strict full native comparator C++ syntax and offline CUDA frontend syntax pass.
  CUDA syntax uses substitute builtin/header declarations, not actual NVRTC/ABI proof.

## Exact next grant request

Request one changed-request serialized scanstation2 capture, **not yet authorized**:
12-second fresh exact idle/UI admission, 105-second capture transport, 90-second
owned child, <=117-second transport total; two fresh 108-case / 328-launch workloads.
All existing fixed limits, no retries/download/install/repair/global process action
or numerical changes. Record owned-child termination and release before audit.
No Mac GPU or central build is authorized by this handoff.

```sh
python3 -E -X utf8 -B /Users/ben/work/lichtfeld-primitive-normal-cuda-staging/cuda_primitive_normal_reference.py capture \
  --prepared /Users/ben/work/lichtfeld-primitive-normal-cuda-staging/prepared/20260921T044917932653Z \
  --request-sha256 9a3e380c559511054d99b188c184457eef62728ded1eebc3b820dd114ac61f5b \
  --gpu-slot-authorized
```
