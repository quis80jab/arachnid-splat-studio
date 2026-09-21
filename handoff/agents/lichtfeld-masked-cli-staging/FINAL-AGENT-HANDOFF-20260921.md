# Masked CLI handoff — frozen, no active child or device grant

Work root: `/Users/ben/work/lichtfeld-masked-cli-staging`.
Current evidence is under `integration-verification-v1/` (abbreviated `IV/`
below). No central fork/build/Studio file was edited in this final work. No push
or commit was performed. All owned children are reaped; no retry is queued.

## Current outcome

The integrated CLI source delivery remains unchanged. The initial harness RNG
refusal was **a verifier bug**: libc++ emits 312 rotated mt19937_64 words without
a cursor. The matching-compiler CPU probe exactly reproduced the genuine saved
state after seed 1/two draws, round-tripped it and matched 16 future draws.
The corrected first output passes retrospective artifact audit. **36 offline
Python tests pass**, and the isolated C++ probe passes strict compilation and
ASan/UBSan. These checks predate this final packaging; no new workload ran now.

The newly granted corrected request ran once:

- **17 successful real Apple training processes**, two iterations/one Gaussian
  each; 17 genuine checkpoints individually parsed/audited.
- Overall matrix **FAILED**, unchanged, at exact zero-alpha state/moment control.
- 19 children total (including two CPU discovery); all reaped/groups gone.
  Slot released **2026-09-21 06:07:57.072155 UTC**.
- Four post-GPU native inspection checks were **not executed**.

Zero-alpha/None differs in **12 Adam-moment words**, max absolute
6.912159733474255e-11; raw scene parameters, RNG and losses match. Offline
zero-opacity/None comparison has 13 moment differences. Comparing the two
genuine **identical None** runs also finds **21 moment differences** with equal
binary, inputs/options and scene/RNG. This disproves the verifier's assumption
of bitwise full-training repeatability; it does not prove the auxiliary routes
correct or establish a new numerical acceptance bound.

The source supports the finite zero-auxiliary identity at the loss/image-adjoint
boundary. Apple raster backward subsequently accumulates per-pixel FP32 values
with unordered CAS atomics; this is a concrete possible source of repeat
variation, not measured localization. **No native route defect is demonstrated;
no native fix or tolerance change was made.** Pinned CUDA trainer AlphaConsistent
hard-codes weight 10: weight zero is a lower-level primitive/Apple CLI control,
not a reached pinned trainer setting. Details and 12 source blobs/excerpts:
`IV/zero-weight-route-audit-v1/DIAGNOSIS.md` and `source-provenance.json`.

## Exact evidence and SHA256

All paths below are relative to `IV/`:

| File | SHA256 |
| --- | --- |
| `prepared/20260921T060504084846Z-67955765/request.json` — **consumed** | `1e8b8dfce127d7749764d348e20e162e45a9161eed4f1600722fbaf1ca4294be` |
| `runs/gpu-9580d29744624f24ae08d668de507c1e/summary.json` | `e0886abe1a495c1fea5a3f8a427e3efb32b32a33ba6b18165dbed402ba98e50f` |
| same run `RELEASE.json` | `60ac52a48763ff4a7a7a97d48bd4442ceb96c98fa965871bf35ac580a4d8335f` |
| `gpu-attempt-v2-audit/audit.json` — every raw difference | `596b4619f6cf3e314c95da99aaecb6c3d7d1e6abab9b1b053fe80f764e9f8f3a` |
| `GPU-ATTEMPT-v2-SHA256.json` — 93 run/audit/handoff entries | `deed740037504fff68712810a58ffabfee213f552e4bea878a836e5af2f954b6` |
| `CORRECTION-DELIVERY-SHA256-v2.json` — 375 correction entries | `3e3e2b352c35ac5fc7b74df36301a26800f6756cedc6ce956a3b0799eee5156a` |
| `zero-weight-route-audit-v1/DIAGNOSIS.md` | `513c6eea59dd0113e5e3fd5d678fbf6bef4f19af80281c2e98446acd25f7065f` |
| `zero-weight-route-audit-v1/source-provenance.json` | `7944d0f3484850bf29ced517f048a34b836f1a17f7a35a4f9365d928568c5543` |

The original failed GPU attempt is preserved at
`IV/runs/gpu-8f7e9a7503074d9fb113e31bd60fde35`; its 352 file/link records and old
prepared request remain unchanged. Retrospective correction is separate at
`IV/offline-correction-v2/offline-audit.json`. Native binary and all 119 runtime
proofs matched after the latest release; frozen original 32-entry source
delivery and consumed request still verify. Older handoffs/request plans are
historical snapshots; this handoff is the current state.

Native binary: `/Users/ben/work/lichtfeld-local-build/training/lichtfeld_mac_train`.
Build ID `8ba461b44c524b1d20c2b5029948a1e36da5d8d83b566b9d36aedd6552f54b61`;
binary SHA `ad5c236f6ab71dd805735672f0ce550334dbe39ab2f20349f9462f1540ced64d`.
Do not rebuild or launch it without coordinator admission.

## Minimal next action

Read the diagnosis, then stage a **new standalone same-resident-state boundary
diagnostic** for parent compilation/review: one 17x15 forward; three repeats each
of None/zero-alpha/zero-opacity loss with exact scalar/HWC4 output capture; three
backward repeats with one fixed image adjoint, capturing xy/cov/RGB/raw gradients.
No optimizer or training loop. Proposed bound: one child, 12 seconds, 256 MiB,
nine loss calls/three backward calls, <1 MiB output. This is an unimplemented
plan, **not a sealed request or grant**. It separates route equality before
atomics from same-input backward variation. Do not rerun the full failed matrix
or fit tolerances to existing errors. The four missing inspection checks can
later use existing genuine artifacts in a separately authorized CPU-only run.

## Safe source/test/evidence commit scope

Use `FINAL-SAFE-COMMIT-MANIFEST-20260921.json` as the exact staged-file allowlist.
It includes the frozen original source/patch/tests, current harness/tests/docs,
sealed requests/source snapshots/authored fixtures, real process/checkpoint/PLY
evidence, raw comparisons and source/probe logs. Genuine checkpoints and packed
RGB/mask fixtures are data, not compiled executables. Keep original failures,
false support claims and provenance intact; do not overwrite parent-integrated
native files from an older patch.

Excluded from the allowlist: Python caches/bytecode, Mach-O/ELF/PE executables,
compiled libraries/objects/SPIR-V, debug-symbol bundles and transient caches.
They remain local; nothing was deleted. Historical full evidence manifests can
refer to excluded local compiled probes; the **safe commit manifest** describes
the portable archive subset. The selected header dependency text remains as
compiler ABI evidence. Git does not preserve fixture hardlinks: archived prepared
requests are historical, and any future executable request must be freshly
prepared/reviewed instead of repairing/reusing consumed archives. Parent owns
repository selection, integration and all commit/push actions.

All full parity, CUDA checkpoint transfer and masked continuation claims remain
false. The CLI stays experimental/unsupported pending qualification.
