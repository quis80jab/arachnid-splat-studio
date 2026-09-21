# Depth Anything 3 producer CLI

```
~/.venvs/depth-anything/bin/python tools/depth_anything_export.py \
  --images DIR --out NEW_DIR --model da3-small --max-frames 8 \
  --device auto --window-size 4 --process-res 504
```

`--max-frames 0` means all sorted JPG/JPEG/PNG images. No existing output directory
is overwritten. Windows contain up to four images by default; their relative
scales are independent. The producer does not emit metric depth or `.done`.
Cancellation exits nonzero and removes its incomplete staging directory.
`--min-valid-fraction 0.5` refuses any frame below 50% positive finite pixels;
constant predictions also refuse. This is a usability check, not a geometry gate.

stdout is JSON lines with `stage`, `status`, `completed`, `total`, `message` and
optional timing. Third-party diagnostics go to stderr. Exit 0 means all selected
frames were produced, validated and atomically installed; exit 2 is a refusal;
SIGTERM/SIGINT exit 143/130 respectively. A quality gate must still measure
registration, calibration, and reconstruction quality before downstream use.

Output `report.json` schema `arachnid.depth-producer/v1`:
- `producer: depth-anything-3`, `model: da3-small`, `representation: depth`,
  `units: relative`, `isMetric: false`, `lichtfeldDepthMode: ssi-depth`.
- `modelRepository`, `modelRevision`, `codeRepository`, `codeRevision`,
  checkpoint SHA-256, runtime/device, inference settings, elapsed seconds.
- `frames[]`: `name` (exact source basename), `sourceSha256`, `depthPath`,
  `rawDepthPath`, `previewPath`, optional `confidencePath` and
  `rawConfidencePath`, `width`, `height`, `validFraction`, `encoding`,
  resize mapping and quality statistics. All artifact paths are relative to output.

`raw/*.npy` preserves full-resolution float32 relative depth. `depth/*.png` is
uint16 with 0 invalid, 65535 reserved, and per-frame invertible affine encoding
on codes 1..65534, with parameters in each frame's `encoding`. These PNGs are
**not millimetres** and must not be copied into a metric `poses/depth/` contract.
They can be used only through an explicit relative-depth/SSI bridge.

`conf/*.png` is a rank visualization of real model confidence scores, not a
calibrated probability. Original confidence floats are in `raw-confidence/`.
If the model supplies no confidence, neither confidence field is emitted.
Preview RGB images use near-dark/far-light false colour, with invalid pixels black.

Pinned source: ByteDance-Seed/Depth-Anything-3
`3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`.
Pinned model: depth-anything/DA3-SMALL
`e08cab65ca0ec38e7826075418411ab90cab4da3` (137,248,940-byte checkpoint).

Runtime uses the official network, `InputProcessor`, `OutputProcessor` and
strict safetensors loader, through a small no-pose adapter in the producer.
Importing upstream `api.py` eagerly imports unused exporters; on this Mac its
pycolmap/torch combination aborts with duplicate OpenMP runtimes. The adapter
avoids these imports and leaves the pinned upstream source unchanged. FP32
avoids the upstream API's CUDA-derived autocast choice on CPU/MPS.

Only no-pose depth inference is implemented. The source images remain in their
original distortion domain (`distortionCorrected: false`). A trainer must apply
the same undistortion to RGB and priors; a producer report is not evidence of
sensor registration or calibrated intrinsics. Input dimensions must match, so
upstream batch shape unification cannot introduce an unreported crop.
