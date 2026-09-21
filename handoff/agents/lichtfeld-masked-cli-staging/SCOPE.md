# Initial scope and seam — masked CLI staged integration

Owner writes only `/Users/ben/work/lichtfeld-masked-cli-staging` for this new task.
The active fork `/Users/ben/dev/arachnid-lichtfeld` is read-only. No central builds,
CMake application, GPU/remote work, training, Studio edits or strategy rewrites.
Parent owns integration, build identity, capabilities/admission and GPU qualification.

Current seam observed before coding:

- `src/training/vulkan/train_main.cpp` owns CLI parsing, Frame/prepared JSON loading,
  canonical recipe construction, checkpoint recipe comparison and the training loop.
  It currently accepts l1/l2/l1-ssim, refuses unknown flags, and advertises masks unsupported.
- `Operations::masked_loss(MaskedLossRequest)` already composes the GPU bridge,
  prepared mask/ROI foundation, coupled masked L1/SSIM and HWC4 image gradient.
  It publishes `loss_scalar` and `image_gradient` atomically for existing `backward`.
- The operation requires an actual photometric mask or ROI. None/AlphaConsistent
  without ROI are the unmasked route; decoupled appearance and invented all-ones
  substitutes are unsupported. Background is applied by this operation exactly once.
- Existing dataset/recipe/checkpoint and CPU resume-inspection admission do not yet
  represent this path. Loader/proof and recipe compatibility must be explicit before
  Session/output creation; historical unmasked recipes/checkpoints must not change.

Planned portable patch destinations (not written centrally):

1. New small CPU-only masked CLI/recipe/prepared contract helper(s) under
   `src/training/vulkan/` (exact filenames finalized after reading loader/ABI).
2. A focused `src/training/vulkan/train_main.cpp` patch for strict opt-in flags,
   prepared mask/ROI/background loading, serialization and existing Operations dispatch.
3. New focused CPU tests under `tests/` plus independent malformed/binary fixtures.
4. Parent-only integration/build and capability notes. No whole trainer replacement,
   no new shaders/Operations implementation, no normal/depth/strategy feature expansion.

Before implementation, inspect the current full train_main loader/recipe/checkpoint
and resume-inspection contracts and all mask/photometric request types. Unsupported
combinations will refuse explicitly. Preserve unmasked options and byte/recipe meanings;
do not silently resize, invert, threshold or normalize prepared masks/targets. Changes
are staged source additions and portable patches tied to reviewed base hashes.
