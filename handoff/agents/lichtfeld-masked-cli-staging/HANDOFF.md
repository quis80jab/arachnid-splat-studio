# Masked CLI foundation — staged CPU/static delivery

Ready for parent review/integration. All new-task writes are inside
`/Users/ben/work/lichtfeld-masked-cli-staging`. No fork, CMake, shaders,
Operations, native inspection implementation, Studio or runtime deployment was
edited. No native application build, training, GPU or remote execution occurred.
Public capabilities still list masks as unsupported; this remains experimental
and unqualified until the parent runs the integrated GPU path.

## Patch and source paths

- `patches/masked-cli.patch`: portable `git apply` patch, including exact binary
  fixtures. Edits only `src/training/vulkan/train_main.cpp` and adds the files below.
- `new/src/training/vulkan/masked_cli.hpp`
- `new/src/training/vulkan/masked_cli.cpp`
- `new/tests/mac_masked_cli_test.cpp`
- `new/tests/fixtures/mac_masked_cli/`: authored synthetic metadata, raw Float32,
  UInt8 and bool8 payloads, independent Python-hashlib SHA inventory and README.
- `candidate/src/training/vulkan/train_main.cpp`: review copy, not a replacement
  instruction. Apply the focused patch, preserving other concurrent work.
- `base/train_main.cpp`, `BASE-SHA256.json`: reviewed original and hashes of the
  15 source/docs dependencies. All were unchanged at the last CPU verification.
- `make_patch.py`, `verify.py`, `test_patch_contract.py`: offline reproduction.
- `DELIVERY-SHA256.json`: delivery inventory (generated last).

No arithmetic shader or training strategy is introduced. The exact native seam
is `Operations::masked_loss(MaskedLossRequest)`, followed by the existing
`backward` and fixed-count dense FP32 optimizer. The patch retains the original
trainer loop, checkpoint writer, camera/RGB validation, RNG and optimizer logic.

## API and data flow

Namespace `lfs::training::vulkan::masked_cli`:

- `is_option(string_view)` is the five-option CLI allowlist. Existing native
  parsing still refuses unknown, missing and duplicate CLI options.
- `parse(Arguments)` returns `optional<Config>`; absent `--mask-mode` means the
  original unmasked route. Inactive auxiliary options are refused.
- `admit(config, loss, ssim_weight, strategy, depth_weight, scale_reg,
  opacity_reg, resume, inspection)` validates this first slice before Session.
- `load(manifest, canonical_manifest_path, config, Read, Hash, Limits)` validates
  all new metadata first, then bounded-loads complete mask/ROI planes. It returns
  ordered `Frame{width,height,optional<Plane> mask,optional<Plane> roi}` values.
  `Plane{dtype,words}` contains exact Float32 or packed byte bits. Failure returns
  no partial result and does not alter a previously held caller result.
- `recipe(original_json, config)` copies the existing recipe unchanged when
  unmasked. With masks it adds `masked_loss` and changes recipe version 2 to 3.

`Read` and `Hash` are native trusted-code callbacks, not client-supplied proofs.
The trainer binds the existing `read_stable_input` and `input_sha256`. That reader
checks every path component, regular-file/single-link status, open descriptor and
path identities before/after its bounded read. The new loader additionally
rejects leaf symlinks/hard links and duplicate/case-folded alias filenames. No
payload path is canonicalized through a symlink. Hashes bind bytes to this exact
manifest; they do not authenticate an untrusted HTTP request or establish job
provenance. Studio authorization/provenance remains outside this delivery.

The loader checks new mask/ROI configuration, complete metadata and bytes before
Session/output creation. The existing RGB/camera/seed loader still has its
existing lifecycle (including some checks after Session creation); this patch
does not claim to have moved every historical native input check before Session.

Prepared bytes are uploaded once during frame loading. The training loop calls
only the existing GPU operation for composition, HWC-to-CHW target transpose,
mask/ROI weights, coupled photometric loss, auxiliary alpha, and HWC4 adjoint.
There is no CPU image arithmetic or image/gradient readback in the new loop.
Float32 finite validation and opaque byte packing happen once during CPU loading.
Existing bounded status reads and scalar progress logging remain.

The bridge applies `prediction = accumRGB + T*background` and
`dT = dot(dRGB,background) - auxiliary_dAlpha` once. The patch does not pre-mask
RGB, call mask preprocessing, call a second background adjoint, or reapply alpha.
The target remains HWC, using the original exact `rgb8` bytes when declared,
otherwise the original Float32 `rgb` words. Original RGB8/RGB32 agreement checks
are retained. Masked lambda=0 still dispatches masked loss; it never falls into
the unmasked border/normalizer route.

## Strict opt-in CLI and prepared format

Existing `--experimental`, dataset/seed/output/iteration flags remain required.
New flags (all take values):

| Flag | Meaning / restrictions |
|---|---|
| `--mask-mode` | `none`, `segment`, `ignore`, `segment-and-ignore`, `alpha-consistent` |
| `--mask-opacity-power` | finite Float32; default 2; only Segment/SegmentAndIgnore |
| `--mask-opacity-scale` | finite nonnegative Float32; default 1; same modes |
| `--mask-alpha-weight` | finite Float32, including negative; default 10; AlphaConsistent only |
| `--mask-background` | exactly three finite decimal Float32 values `r,g,b`; default black |

The source's finite auxiliary value ranges are retained; no extra [0,1] clamp is
invented. Whitespace, suffixes, overflow/underflow outside the decimal parser's
Float32 range, unknown modes and ignored auxiliary flags refuse.

Supported first slice: fixed-count, `--loss l1` or `--loss l1-ssim`, existing
SSIM weight [0,1], zero depth/scale/opacity regularization weights, constant
color background, already-prepared contiguous HW mask/ROI. None and
AlphaConsistent require an actual explicit ROI on every frame. None refuses a
user mask; other modes require one. Segment/Ignore/SegmentAndIgnore may omit ROI.
No implicit all-ones plane is fabricated. All frames, including holdouts, must
have the declared plane contract.

Unsupported: L2 masked training; gradient-refine or other strategies in the
masked branch; any metric-depth manifest/payload; nonzero regularizer weights;
CHW image/random backgrounds; decoupled appearance; raw mask decode, geometric
resize, threshold, invert or preparation-path equivalence; strided/batched/1HW
planes; unknown metadata fields; masked continuation/inspection admission.
Unmasked versions of previously available options remain unchanged.

New top-level discriminator:

```json
{
  "schema_version": 2,
  "kind": "lichtfeld-apple-experimental-masked-rgb",
  "rgb_encoding": "uint8-div-255-no-gamma-transform",
  "masked_loss": {
    "schema": "apple-prepared-masks-v1",
    "preparation": "evaluate-ready-no-transform",
    "rgb_layout": "HWC"
  },
  "frames": ["same RGB/camera record, with explicit planes below"]
}
```

The `frames` line above is schematic; a complete valid synthetic example is
`new/tests/fixtures/mac_masked_cli/dataset.json`. Each frame's `prepared_mask`
and optional `roi` is an object with exactly:

```json
{
  "file": "frame.mask32",
  "bytes": 24,
  "sha256": "64-lowercase-hex-characters-for-the-exact-payload",
  "dtype": "float32-le",
  "layout": "HW",
  "shape": [2, 3]
}
```

Shape equals that frame's camera height/width. Mask dtype is `float32-le`, `uint8`
or `bool8` (literal 0/1); ROI must be `float32-le`. Float32 words must be finite
but are not clamped; soft, negative, signed-zero, subnormal and raw band values
retain their bits. UInt8 0..255 bytes are preserved, not divided by 255 or
binarized on CPU. The existing GPU mode supplies its declared nonzero/band
interpretation. Explicit prepared inputs do not prove whether Camera or Pipeline
preparation produced them; no such source-path parity is claimed.

Filenames must be portable ASCII direct children, 1..160 characters, with no
slashes, backslashes, colon or NUL; duplicate names are checked case-insensitively
for default APFS. New masked frames reject missing RGB hash pairs and unsupported
extra fields. Manifest parsing still uses the existing duplicate-key/nesting
strict JSON reader. Full RGB payload/camera semantic validation remains native.

Limits: 256 frames, dimensions 1..4096, 64 MiB per new plane and 256 MiB cumulative
new mask/ROI file bytes. Callers can lower these limits, never raise them. Packed
storage adds at most three zero padding bytes per byte plane; one bounded input
plane can coexist with accumulated output words while loading. These are CPU
new-plane limits, separate from the existing Session GPU allocation ledger and
existing RGB read bounds. No training-loop re-read or preparation occurs.

## Recipe/checkpoint/inspection boundary

Unmasked recipe JSON uses the exact original initializer and unchanged version
2; there is no added null/false field. CPU compilation of the original and
patched expressions confirmed identical `.dump()` bytes for 48 combinations of
loss, strategy, depth, regularization and rates, with the same executable ID.
A rebuilt executable naturally has a different build identity; this test does
not bypass existing same-build checkpoint admission.

Masked recipe version 3 retains all original fields and adds schema
`apple-masked-recipe-v1`, mode, every auxiliary value, constant background,
explicit layout/dtype selection/preparation/ROI conventions and
`continuation_supported:false`. Existing dataset SHA binds the exact manifest
and therefore its ordered mask/ROI file hashes. Existing checkpoint metadata
already serializes arbitrary recipe JSON; no binary checkpoint ABI or metadata
retrofit is needed or supplied. Optimizer moments and RNG are saved through the
unchanged writer, never reconstructed or reset by this patch.

**Masked resume is deliberately not admitted in this slice.** `--mask-mode` with
`--resume` refuses before Session/output. The unchanged inspection option
allowlist rejects mask flags. A masked v2 dataset supplied without those flags
also refuses in the new CPU loader; a mismatching saved masked recipe cannot
match the unmasked recipe. Inspection never creates a Session/output in its
existing control flow. A masked state file is not advertised as resumable merely
because it contains moments/RNG/recipe.

Next parent prerequisite for genuine masked continuation: extend and version
native inspection recipe arguments and exact ordered prepared-file inventory,
including every mask/ROI hash/size/path and target encoding; validate the new
recipe against checkpoint and requested dataset before Session/output; retain
all existing CRC/finite/moment/RNG/camera/topology checks; then extend Studio
policy/proofs/staging and same-build authorization. Current inventory admits at
most dataset + 3*256 payloads and has no mask recipe flags. Simply adding flags
or incrementing that cap is not sufficient. This patch does neither.

Progress reports label the masked scalar `maskedLoss` with scope
`coupled-photometric-plus-auxiliary-alpha`; `rgbLoss` is null there because the
operation returns a combined scalar. No CPU readback is added to separate it.
Holdout MSE/PSNR/SSIM remain explicit unmasked full-image metrics with the same
recipe background, labelled in the report. They are not masked validation loss.
Unmasked progress/report serialization is unchanged in content.

## Actual verification

- **446 CPU checks passed**, strict C++23 `-Wall -Wextra -Werror`.
- **The same 446 checks passed with AddressSanitizer + UBSan**, halt on error;
  leak detection disabled on Darwin. No Vulkan linkage/Session/GPU in these tests.
- **4 patch-contract tests passed**, including exact portable patch application
  and every new text/binary file byte, independent fixture SHA verification,
  admission/dispatch ordering, unchanged advertised capabilities and **48 exact
  original/patched unmasked recipe serializations**.
- Patched `train_main.cpp` passed isolated strict syntax checking using the
  existing read-only compile database's include/define flags. The existing
  unused-function warning was suppressed; no native executable was linked/run.
- All 15 reviewed source/doc dependency hashes remained unchanged.

Primary evidence:
`verification/20260921T051547809034Z/results.json`, corresponding strict/sanitizer
logs and `base-recheck.json`; `verification/patch-contract.log`.
Earlier compile-error logs are retained and superseded by this passing run.
Fixtures are synthetic authored bytes, not actual CUDA or renderer outputs.
No end-to-end native CLI or new masked GPU qualification is claimed.

## Parent integration steps

1. Review `BASE-SHA256.json` and the focused trainer diff. Apply only the patch
   after checking it against the intended dirty tree; do not replace train_main
   with the complete candidate copy. `git apply --check` and `git apply` work
   without `--binary` because the patch carries Git binary fixture hunks. The
   staging verifier applied it successfully to a private copy.
2. In parent-owned CMake add
   `target_sources(lichtfeld_mac_train PRIVATE src/training/vulkan/masked_cli.cpp)`.
   Existing Operations/mask/bridge/photometric shader registrations are reused;
   no shader/runtime-file addition is needed. Parent owns build-identity refresh.
3. Build the CPU test from `tests/mac_masked_cli_test.cpp` and
   `src/training/vulkan/masked_cli.cpp`, C++23, include `src` and nlohmann JSON.
   macOS uses system CommonCrypto; a non-Apple CPU test build uses OpenSSL SHA256
   and needs `-lcrypto`. The helper itself has no platform crypto/Vulkan linkage.
   Invoke with `FIXTURE_DIR NEW_EMPTY_TEMP_DIR`; the second argument must be an
   operation-owned empty directory. The test only modifies files copied there.
4. Run existing native inspection/checkpoint/runtime regression tests. Add
   native binary CPU refusal checks for masked resume, ignored flags, wrong
   dataset kind, corrupt/hash-mismatched/linked mask files and new-mode options.
   Confirm specific refusal and absent output with Vulkan drivers unavailable.
5. In a separately authorized GPU slot, parent should run small real native
   CLI fixtures covering all admitted modes, ROI, nonblack background, both RGB
   dtypes, lambda 0/.2/1, mixed dimensions/holdouts and zero auxiliary weights.
   Compare dispatch to the existing operation tests, confirm additive optimizer
   updates and saved version-3 recipe/RNG/moments, refusal without old artifact
   changes, and ensure no successful masked resume/Studio claim slips through.
6. Keep public mask support unsupported until that real integration check.
   Depth/regularizer ordering, refinement, mask preparation provenance and
   checkpoint admission each need a subsequent explicit qualification slice.

Read-only source references: `docs/MAC-MASKED-OPERATIONS.md`,
`MAC-MASKED-IMAGE-BRIDGE.md`, `MAC-MASKED-PHOTOMETRIC-ABI.md`, `MAC-MASK-ABI.md`;
current `masked_loss`, mask/bridge/photometric headers and implementations;
`tools/mac_training/prepare_dataset.py` HWC RGB emission; `train_main.cpp`;
checkpoint and resume-inspection declarations/readers. Pinned component reference
remains `02f40876803a2cfb78c9602be2dc05a4e433280f`. This patch integrates those
existing foundations; it does not redefine or requalify their CUDA arithmetic.
