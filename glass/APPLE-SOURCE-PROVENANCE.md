# Original Apple training source observations

New jobs now observe their source before dataset preparation. The server records
all regular files under `images/`, the two required COLMAP camera/image binaries,
and `points3D.bin` and `meta/evaluation-split.json` when present. The bounded
read-only IO adapter hashes complete file contents and captures inode/change
stamps; links, unstable files and oversized inventories refuse. File-set changes
are also checked, including addition of a previously absent evaluation split.

`apple-training-source-provenance.mjs` supplies this live observation and its
revalidator. `apple-training.mjs` writes a new private, exclusive, synchronized
`source-provenance.json` before preparing data. Its hash and identity are retained
in the saved job record. All original sources are rehashed before the native
training launch and after the child exits, including native cancellation.
Changed source pixels can no longer produce a verified completion just because
camera files and the exported PLY are unchanged. Verification failures preserve
the evidence and publish no verified artifacts.

Saved-job restoration verifies the original sidecar against its recorded hash
and retains its descriptor. This preserves a historical observation; it does
not assert that every historical source is still current or authorize resume.
Older jobs without the sidecar remain readable and gain no retroactive proof.

The record deliberately says `runtimeAttested:false` and
`resumeAuthorized:false`. Full executable/shader/driver identity, held launch
lease, writer exclusion, native checkpoint inspection, and exactly-once resume
orchestration remain separate unfinished requirements. POSIX observations are
not an atomic transaction against external writers. This change does not enable
a resume endpoint or CUDA checkpoint transfer, restart the live server, or
alter source recordings and existing good output.

Verification, 2026-09-21:

- 325 tests pass across the new source tests and both existing Apple job suites.
  Training subprocesses in those suites are explicitly fake. Real temporary
  files exercise pixel/model changes, identical-byte rewrites, replacement,
  added/removed images, split changes, links, cancellation, in-read mutation,
  persisted evidence and refusal before launch or publication.
- The real tank dataset at `workspace/tank-test/ipad-may27-256-split/dataset`
  was read and revalidated: 260 files, 41,787,294 bytes; 1.63 s capture and 3.18 s
  total. No training, source writes or historical job adoption occurred.
- Evidence: `workspace/apple-source-provenance-verified-tests-20260921.log` and
  `workspace/apple-source-provenance-tank-20260921.json`. The initial test log
  is also retained: its only failures were two existing message assertions
  (and their parent suite) after the earlier source guard intercepted mutation.
  The clearer production error now retains the established wording; assertions
  were not weakened.
