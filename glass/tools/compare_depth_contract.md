# Calibrated bag depth comparison

```sh
~/.venvs/vggt312a/bin/python tools/compare_depth.py \
  --sample-report workspace/depth-studies/ID/inputs/inputs.json \
  --prediction workspace/depth-studies/ID/prediction \
  --out workspace/depth-studies/ID/comparison
```

`--out` must not exist. The tool stages then installs `report.json`,
`comparison.png`, and `diagnostic-affine/*.npy`. stdout contains JSON progress
(`stage: comparison`, `frame`, `name`, `rmseM`) followed by `status: complete`.
Exit 2 is a refusal. No `.done` or accepted training depth is produced.

The sample report must be from `sampleRigBag`, with exact timestamps, registered
color-camera sensor depth, and `frames[].sourceSha256`. The prediction report
must use the DA3 producer contract (`representation: depth`, `units: relative`).
Names and source image file hashes must agree between both reports and disk;
relative paths may not escape their report directory. Missing sensor frames
are listed in `skipped`; unknown registration or mismatches refuse.

Output `report.json` schema `arachnid.depth-comparison/v1`:

- `aggregate`: `frames`, `heldoutPixels`, `rmseM`, `absRel`, `delta1`, `bySensorZ`.
- `frames[]`: `name`, `timestamp_ns`, `sourceSha256`, `deltaMs`, `fit` (`a`, `b`,
  method, training pixels, weighted correlation), `comparisonState: measured`,
  `qualityVerdict: not-assessed`, `split`, `validity`, `heldout`, `diagnosticAffinePath`.
- `heldout`: `rawUnalignedDiagnostic`, `scaleOnly`, `affineAligned`, each with
  `pixels`, `rmseM`, `absRel`, `maeM`, `medianAbsErrorM`, `delta1`. The raw
  diagnostic explicitly mixes relative units and metres; never label its
  numerical difference an accuracy improvement.
- `contactSheet: comparison.png` is relative to the comparison directory.
- `heldout.bySensorZ` and `aggregate.bySensorZ` partition all held-out sensor
  pixels into `[0,3)`, `[3,8)`, and `[8,infinity)` metre bands. Each records
  `pixels`, `rmseM`, `absRel`, `maeM`, `medianAbsErrorM`, `delta1`. Empty bands
  carry zero pixels and null metrics. Nothing is clipped or winsorized.
- `sampleReport`, `predictionReport` and both report SHA-256 values preserve
  exact evidence; `source` preserves S3 bag identity.
- `metricScaleVerified: false`, `reconstructionImproved: null`, and
  `limitations[]` prevent a per-frame comparison from becoming a reconstruction
  gate or a claim about holes without sensor observations.

Training uses 16×16 spatial tiles; one in seven tiles is held out. Huber IRLS
fits positive `a,b` on training pixels only. The held-out metrics retain every
jointly valid D455/predicted pixel, including sensor outliers. There is no
acceptance flag, quality gate, or threshold on these agreement measurements.
Unknown/nonpositive affine fits refuse because scale cannot be estimated.

Contact sheet: RGB, registered D455 Z, relative DA3, affine diagnostic Z, and
absolute error at sensor-observed locations. Depth display clips at 8 m and
error display at 1 m; metrics are not clipped. Black means invalid/unobserved.
