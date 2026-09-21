# Offline zero-auxiliary diagnosis — frozen at handoff

No device/native/remote execution occurred for this source audit. The actual
matrix remains failed at the original strict zero-alpha control. No acceptance
bound or route implementation was changed, and no new test run was started.

## Established observations

The exact actual word differences are in
`../gpu-attempt-v2-audit/audit.json`. Zero-alpha versus None has **12 differing
Adam-moment words**, maximum absolute difference 6.912159733474255e-11, and **zero
scene-word differences**. RNG and both loss values are identical. Zero-opacity
has 13 moment differences, no scene differences; that comparison is an offline
diagnostic because the stopped online gate never reached it. The two actual
None runs have **21 moment differences**, maximum 6.984919309616089e-10, despite
equal binary, fixture inventory and case options; their scenes/RNG match.

That repeated identical-mode control directly disproves the verifier's implicit
assumption that these independent full training processes are bitwise repeatable
through optimizer moments. It does not prove the zero-auxiliary route is correct,
identify the exact origin of the differences, or justify a tolerance.

## Pinned CUDA semantics versus Apple route

`source-provenance.json` records three complete pinned blobs, SHA-verified against
the documented pin `02f40876803a2cfb78c9602be2dc05a4e433280f`, plus nine read-only
current Apple source blobs and exact numbered excerpts. These are source proofs,
not CUDA execution results.

| Anchor | Load-bearing behavior |
| --- | --- |
| Pinned trainer.cpp:1745,1759-1769,1847-1857 | None and AlphaConsistent do not use the user mask as the photometric weight; both retain a real ROI. AlphaConsistent's trainer weight is hard-coded **10**, not configurable. |
| Pinned mask_loss.cpp:52-60,85-113 | No photometric user mask returns the ROI; Segment plus mask/ROI fuses mask weight times ROI. |
| Pinned mask_preprocess.cu:144-174,232-252 | Alpha primitive accepts a weight; dAlpha is sign(alpha-mask) times ROI times weight/N, scalar is weight times mean(abs difference times ROI). Zero weight can yield signed zero; it does not use an opacity-style memset shortcut. |
| Pinned mask_preprocess.cu:195-225 | Opacity scale zero explicitly zeroes its gradient/loss and returns. |
| Apple train_main.cpp:535-552 and masked_loss.cpp:104-140 | Same composition, transpose, weight/auxiliary evaluation, photometric call, single background/alpha adjoint, and scalar addition for all these admitted routes. No second mask application. |
| Apple mask.slang:81-123,133-154 | None weights=ROI; AlphaConsistent weights=ROI, with dAlpha scaled by alpha_weight/N; Segment weights=mask*ROI and opacity-scale zero bypasses its penalty. |
| Apple masked_image_bridge.slang:75-88 | HWC4 gradient contains dRGB and dT=dot(dRGB,background)-dAlpha, applied once. |

For the saved controls, both frames' RGB/camera/ROI and background/lambda agree;
ROI and the auxiliary controls' prepared masks are all Float32 ones. Thus their
finite photometric objective and image-adjoint identity are supported at the
loss boundary. Alpha weight zero may produce -0 while None emits +0; signed-zero
differences must remain visible in any future raw-byte diagnostic. They are not
permission to discard other differences.

**Scope distinction:** zero-alpha is a lower-level primitive/experimental Apple
CLI control, not a setting reached by pinned CUDA's trainer, which fixes 10.
Zero-opacity is reached by the pinned scale-zero wrapper. No full trainer/CUDA
equivalence is established by either control or by their identical losses.

## Why full optimizer bytes are a different contract

Current Apple CMake selects per-pixel backward with
`USE_EMULATED_F32_ATOMIC=1`. `operations.cpp:177-215` clears the image-space
gradient accumulators, runs raster backward, then projection backward. In
`alphablend_shader_bwd_per_pixel.slang:126-175`, participating pixels atomically
add to the same Gaussian's xy/covariance/RGB gradients. The selected
`config.slang:100-124` CAS loop computes each update as an FP32 addition, with no
fixed inter-pixel order. It is race-safe but does not make floating-point sums
order-independent. Adam then updates m/v from those gradients
(`adam.slang:25-47`); tiny gradient differences can survive in m/v while the raw
parameter update rounds to the same value.

This is a concrete source mechanism consistent with the observed identical-None
variation, **not a measured localization of this particular failure**. The saved
CLI artifacts do not contain per-step rendered pixels, HWC4 gradients, projected
gradients or pre-Adam moments, so they cannot separate loss-route arithmetic,
forward variation and raster accumulation. No actual native route defect has
been demonstrated; a native patch is not justified by the current evidence.

## Minimal next action for the next owner

Keep this consumed request and its failed matrix unchanged. Prepare one small
standalone native diagnostic in a **new staging directory** against the existing
public Session/Operations API, for parent review/compile and a separate grant:

1. Load the same exact seed/camera/RGB/ROI/background. Render once at 17x15, retain
   that resident forward state, and do not optimize or update the scene.
2. On those identical resident inputs evaluate None, AlphaConsistent(weight=0),
   Segment(opacity_scale=0), three repeats each. Capture exact scalar and all
   1,020 HWC4 image-gradient words. Compare route and within-route repeats
   separately, retaining signed zeros and every raw difference. Public
   `Operations::masked_loss` exposes this boundary without native CLI edits.
3. Reuse one fixed image adjoint/forward state for three `Operations::backward`
   calls (no optimizer). Capture its cleared/recomputed xy/cov/RGB and raw
   parameter gradients to localize accumulation variability. Do not infer this
   from final m/v alone.
4. Proposed ceiling: one native child, <=12 seconds, 256 MiB, nine loss calls,
   three backward calls, no training iterations/Adam/checkpoints, <1 MiB output,
   exact binary/source/input binding, existing owned cleanup, stop on refusal.
   This is a **plan**, not an executable sealed request or grant. Review the
   diagnostic artifact before requesting a slot; do not rerun the full matrix.

If pre-backward routes differ beyond explainable signed zero, investigate that
specific boundary. If they match and same-input backward differs, the strict
cross-process moment gate is misplaced: propose a separately reviewed boundary
test rather than deriving new tolerances from these observed outputs. The four
skipped native inspection checks can later consume existing genuine artifacts
under a separately bounded CPU-only request; no new training is needed for them.
