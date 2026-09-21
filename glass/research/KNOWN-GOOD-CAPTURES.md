# Known-good capture and true splat viewer discovery

Verified 2026-09-08. Read-only discovery for the next reconstruction experiment. No COLMAP, GPU job, shared-code edit, training claim, or synthetic capture was made in this task.

**Immediate handoff:** No import or background read is running; restarting localhost `:8798` is safe from this task's perspective. Use the original cached iPad tank below. For its next rendered output, prioritize the bundled LichtFeld SuperSplat viewer: its `GSplatHandler` directly supports ordinary **PLY**, including higher SH, so a SOG export is not a prerequisite. Main is taking that integration.

## Recommended next capture: the cached iPad tank

**Use `/Users/ben/Downloads/orin-bags/ipad-tank.bag`.** This is a real posed RGB-D capture of an outdoor tank. A decoded source frame was inspected visually. It is ROS1 bag v2, **not an MCAP**; its real contents can be converted into a provenance-preserving MCAP before testing the new worker.

| Evidence | Verified value |
| --- | --- |
| Local bytes | 2,328,204,276 |
| S3 source | `ipad-pro-m4/arachnid-2026-05-27T19-14-33Z/scan.bag` |
| S3 source bytes | 2,328,204,276 |
| Source identity | First and last 65,536 bytes match local file exactly through independent HTTP 206 presigned range requests |
| First-range SHA256 | `ebde5e142204feb146c5f1e0dab767526d8a524ef547dddc814365bde34a32ab` |
| Last-range SHA256 | `97a6197b1786fb80386462cb0bc0456e3fa8de6ebeaf3479d3e66f2b4f55dbf1` at offset 2,328,138,740 |
| Indexed duration | 198.148 seconds, 3,654 chunks, 25 connections |
| Color/depth/pose counts | 10,960 each; approximately 55.31 Hz in the bag index |
| Color | `/device_0/sensor_1/Color_0/image/data`, `sensor_msgs/Image`, `bgra8`, 256 × 192 |
| Depth | `/device_0/sensor_0/Depth_0/image/data`, `sensor_msgs/Image`, `mono16`, 256 × 192, step 512 |
| Moving pose | `/device_0/sensor_2/Pose_0/pose/transform/data`, `geometry_msgs/Transform` |
| Calibration | `/device_0/sensor_0/Depth_0/info/camera_info` and `/device_0/sensor_1/Color_0/info/camera_info` |
| Both camera intrinsics | fx = fy = 213.5940399169922, cx = 127.72672271728516, cy = 95.6592788696289, 256 × 192 |
| First image capture time | Approximately `2026-05-27T19:14:33.577652Z`, agreeing with the S3 scan ID |
| Translation sanity sample | 12 chunks spread through the capture: 12 moving poses, bounding diagonal 16.5787633940 in recorded ARKit units |
| Quaternion norms, those 12 samples | 0.9999999211–1.0000000630 |
| First depth frame only | 71.1222% nonzero/non-65535 pixels; 0 saturated; raw uint16 range 2,666–24,359 |

The source manifest says `source: ipad_lidar_via_software_device`, `format: ros1bag`, `streams.pose: 6DOF`, and Z16 depth. This supplies a much better initial pose candidate than the previous testing MCAP's all-zero translation stream. It does **not** yet establish drift-free poses, the complete trajectory quality, depth units from an actual calibration field, or a passed reconstruction gate. The 256 × 192 RGB resolution limits recoverable visual detail. Inspect full motion/pose jumps before selecting views.

Two static `*/tf/*` messages are also classified as pose by the general browser. They are camera extrinsics, **not** the time-varying trajectory. Select the explicit `Pose_0/pose/transform/data` topic.

### Clock/provenance requirements

The bag log clock is relative elapsed time (first metadata timestamp 1 ns). Image headers contain epoch timestamps. Do not label bag-relative time UTC. Preserve `sec` and `nsec` as exact integer fields/BigInt; the shared JS preview decoder exposes a Number and rounds large nanosecond values. Read-only discovery used that Number only to match the scan to the second. Pose messages have no stamped header, so align them on recorder time and carry the image-header mapping into the MCAP provenance.

The S3 manifest's `captured_at_ts` is a later June 21 value and several unrelated manifests repeat the same location/time. It is not the original frame clock. Do not use those fields to prove the photographed subject or capture epoch.

### Smaller S3 derivatives available, if needed

For the same scan, the broker lists:

- `scan-preview.bag`: **647,363,051 bytes**.
- `scan-mobile.bag`: **31,260,864 bytes**.
- `mesh.ply`: 438,532,987 bytes; mesh GLBs at desktop/tablet/mobile sizes.
- `overview.png`, `path.png`, `splat.png`, reports and defect artifacts.

Use the cached **original** for training. The derivatives' generation methods and preserved sensor fidelity were not audited here. A file called `splat.png` is a rendered image, not a Gaussian model. No `scan.mcap`, `.sog`, `.spz`, Gaussian PLY, or HTML splat artifact is listed for this S3 scan. No download is required to use the original already on disk.

## A second tank capture: high-resolution rig + thermal

The existing `thermal-splat/README.md:3` explicitly identifies its demonstrated M1 Abrams reconstruction as **`rig-orin-01/orin-2026-06-29T19-13-32Z`**. It records 484 registered color views and about 218k Gaussians with RGB/thermal appearance on shared geometry. Those are historical results, not rerun in this discovery.

The healthy S3 broker currently lists:

| Part | Bytes |
| --- | ---: |
| `scan.bag` | 6,833,657,985 |
| `thermal.bin` | 40,310,448 |
| `arkit.jsonl` | 382,765 |
| `manifest.json` | 266 |
| `imu.jsonl` | 0 |
| `mesh-request.json` | 218 |

This is ROS1 bag plus sidecars, not an MCAP. The bag exceeds the delegated <2 GB download limit, so it was not downloaded. No matching local full bag or ready `tank_rgb3/sparse/0` dataset was located in the inspected capture roots. It is the better follow-up for thermal registration after the cached iPad RGB-D test succeeds.

## Existing actual splat artifacts

| Artifact | Verified state |
| --- | --- |
| `/Users/ben/Downloads/tank_crop.ply` | 12,201,586 bytes; binary LE Gaussian PLY; 217,879 vertices; quaternion, log scales, opacity logit and SH DC fields. Useful immediate renderer fixture. No adjacent source-provenance manifest located, so do not relabel as output of the new test. |
| `~/Library/CloudStorage/GoogleDrive-ben@arachnidsys.com/My Drive/splats/tank/splat_30000.ply` | 28,936,683 bytes; binary LE Gaussian PLY; 116,674 vertices; SH DC + 45 `f_rest_*` floats, scale/opacity/quaternion. |
| Same Drive folder `metrics_report.txt` | Historical output `C:\Splat\splat-sites\tank\out`; final iteration 30,000, PSNR 22.2437, SSIM 0.6225, 116,674 Gaussians. Measured in that old training run, not revalidated here. |
| Same Drive folder `culled.ply` | 22,957,154 bytes; `culled.json` reports 92,563 retained from 116,674. Prefer unculled artifact for reconstruction/viewer parity. |
| Drive `splats/tank-thermal/` | Contains `splat_30000.ply`, `culled.ply`, metrics and preview video. Geometry/order parity with the RGB artifact has **not** been checked. Never assume they are interchangeable appearance arrays. |
| Drive `splats/f15/` | Only `preview.mp4`, 3,630,011 bytes. No capture/model located there. |
| `/Users/ben/Downloads/tankCrop.html`, `tank splat.ply`, `Tank.ply` | **Zero-byte files**; unusable. |

The current `scanstation2` `C:\Splat\splat-sites` directory was listed read-only. It no longer contains `tank` or `f15`; old metrics paths are not live datasets. The new Orin 32-frame test and XT2 datasets are present.

No verified F-15 capture ID was established. Neither filenames nor the broadly configured `tanksense` segmentation model identify a capture's subject. The real, visually confirmed tank above is the next test; do not substitute the F-15 preview movie as source data.

## The true splat viewer already exists

All paths in this section are under:

`/Users/ben/Library/Mobile Documents/com~apple~CloudDocs/ARACHNID/Development/`

### Reuse now: `thermal-splat/viewer/viewer.js`

This is a self-contained WebGL2 Gaussian rasterizer, **not a point-center renderer**:

- `viewer.js:68`: 3D covariance `R S Sᵀ Rᵀ` from each splat's scale and quaternion.
- `:78`: perspective projection of covariance to a 2D ellipse.
- `:334`: depth counting sort.
- `:217`: `create(canvas, buf, opts)`.
- `:527`: `setColors(rgbBytes)` changes appearance and preserves geometry/trained opacity.
- `:562`: global `SplatViewer = { create, parseASPL, lookAt, perspective }`.

Minimal integration, served by the current local artifact server:

```js
// Load viewer.js as a normal script, then:
const viewer = SplatViewer.create(canvas, await response.arrayBuffer(), {
  up: verifiedSceneUp,
  target: verifiedSceneCenter,
  opaque: false,
  autorotate: false,
  surfaceSlab: 0
});
viewer.start();
// Only if appearance has verified matching count/order/geometry hash:
viewer.setColors(thermalRgbUint8); // exactly 3 × viewer.count bytes
viewer.restoreColors();
viewer.stop();
```

`opaque:false` is useful for standard trained Gaussian alpha-compositing parity. Existing deck defaults use opaque coverage normalization and optional near-surface compositing; those can change appearance, so expose them as presentation choices rather than use them in held-out metric comparisons.

Input is **ASPL**, header 24 bytes then 24 bytes/Gaussian: float16 position, float16 positive scales, int16 normalized xyzw quaternion, uint8 RGB and alpha. `thermal-splat/scripts/ply_to_packed.py` packs PLY to this format; it exponentiates `scale_*`, sigmoid-transforms opacity, and swaps wxyz to xyzw.

Important packing/integration limitations:

1. ASPL contains **SH band 0 only**, not the higher SH coefficients of the current LichtFeld model. It is true anisotropic splatting but not full SH parity with the trainer.
2. The existing converter defaults to alpha filtering, radial trimming and a 250k cap, despite its docstring warning about thinning. For a parity fixture, use `--min-alpha 0 --trim-percentile 100 --max-splats <input_count>` and no alpha boost, then verify finite values/counts and report the float16 quantization. Preserve the source PLY.
3. The converter only handles binary LE PLY with the expected vertex element and a small scalar-type table. It is not a general SOG/SPZ loader.
4. `setColors` does not validate byte length; the caller must verify 3N bytes and stable Gaussian identity/order.
5. `stop()` stops animation but does not remove event listeners or free all WebGL resources. The current module has no `dispose()`. Isolate it in a replaceable iframe/canvas for the first reuse, or add owned lifecycle cleanup before repeated modal mounts.
6. No separate open-source license is present in `thermal-splat/` or a root license for this ARACHNID module. It is tracked internal source (`be4dd44` is the last file commit). Do not invent a third-party dependency/license; public redistribution requires provenance/license review.

Reuse **the renderer only**, with local artifacts and the existing THERMAL control contract. Do not graft the old deck or flight operator console. `orbit12.html` contains a hardcoded POST to a screenshot server and tank-specific camera values; it is reference/test glue, not the app entry point.

### Full SH / SOG route already in LichtFeld

The fork `/Users/ben/dev/arachnid-lichtfeld/src/io/formats/html_viewer_resources.hpp:6` contains the generated **SuperSplat Viewer / PlayCanvas** runtime. Its template accepts `?content=...`, `?settings=...`, `?noui`, and `?noanim`, and creates a `pc-app` with a splat entity. `src/io/formats/html.cpp:73` assembles the standalone page; `:119` exports a SOG-backed HTML artifact and embeds the SOG payload.

Prefer a **real current-LichtFeld HTML export in an artifact iframe** when full higher-SH rendering/export parity is required. The compiled v0.5.3 CUDA binary must first be checked for its actual export interface; do not assume the dirty local fork's newest CLI exists on that host. The fork source/header identify GPL-3.0-or-later. The embedded runtime is generated from SuperSplat resources; preserve its generated notices and separately verify its upstream dependency notices before repackaging it outside the exported artifact.

**Follow-up source verification:** The ungenerated files are directly available in `/Users/ben/dev/arachnid-lichtfeld/src/visualizer/gui/resources/viewer/`: `viewer_template.html`, `index.js` (3.2 MB), `index.css`. This lets the current app serve the existing bundle read-only, with a local artifact URL, without building/exporting another artifact. `index.js:84306` registers `ply`, `sog`, `json` SOGS and octree parsers. `:83887` `PlyParser` handles ordinary float/general PLY as well as compressed PLY. `:102377` loads `config.contentUrl` as a real `gsplat` asset. It uses the URL pathname for type selection (unknown extension falls back to PLY), so normal artifact endpoints work for PLY; give SOG an actual `.sog` pathname. The bundle is PlayCanvas Engine 2.13.6, revision e43e870 (`index.js:3`).

Bootstrap URL: `<served-viewer>/viewer_template.html?content=<encoded-local-PLY-url>&settings=<encoded-settings-json-url>&noanim`. Omit `noui` to retain orbit/fly controls, include it for an embedded chrome-free panel. V1 settings from `html.cpp:89` are `{ "camera": { "fov": 50, "position": [2,2,-2], "target": [0,0,0], "startAnim": "none" }, "background": { "color": [0,0,0] }, "animTracks": [] }`; derive position/target from the actual scene. `importSettings` at `index.js:99714` migrates this v1 form, or accepts explicit version 2. There is no shipped `settings.json`; the host must provide it. `viewer_template.html:336` awaits pc-app readiness, camera readiness and settings, then calls exported `main(app, cameraEntity, settingsJson, config)`.

The loaded entity is rotated `(0,0,180)` in `loadGsplat`; account for that when constructing its scene camera. Ordinary PLY data is Morton-reordered by default (`PlyParser` `data.reorderData()`), so do **not** apply a preordered thermal byte array to this runtime without preserving/remapping Gaussian identities. Neither full runtime rendering nor a thermal mutation hook was exercised in this read-only discovery.

Neither the integrated Studio `renderer/splat/ply.js:15` nor current mockup `lichtfeld-review-ui.js` supplies this renderer: both explicitly render Gaussian **centers**. The current source audit found no Spark/GaussianSplats3D import in those app paths. `flight-ui-static/static/pc-renderer.js` is a point renderer too.

## Existing conversion and pose code to use, with explicit gaps

- `arachnid-splat-studio/app/lib/rosbag.mjs`: `fileSource`, `indexBag`, `readChunkMessages`, `decodeRosImage`, `decodeRosCameraInfo`, `firstFrames`. Index-first reads decoded the tank's first RGB/depth/calibration from one chunk. Honors row padding in preview conversion.
- Canonical `orin-drone/flight-ui-static/scripts/segment-align/make_ipad_sample.py`: **real bag → sampled MCAP**. Reads exactly the tank's RGB/depth/pose topics, selects a continuous trajectory segment, uses real RGB/depth data, emits `/d455/color`, `/d455/depth`, `/d455/depth/camera_info`, `/arkit/pose`, and relay provenance. Its imported test generator is used for binary encoders/schema definitions; the payloads come from the real bag. This is different from `make_splat_sample.py`'s fake orbit and is not a synthetic model input.
- Example after review: `python make_ipad_sample.py --bag /Users/ben/Downloads/orin-bags/ipad-tank.bag --out <new-workspace>/tank-real.mcap --frames 240 --segment longest --site-id ipad-pro-m4`. Do not run as a blind drop-in: it lacks a color CameraInfo channel, rewrites the relay scan ID from local basename, assumes 0.001 m depth units, and needs sidecar hashes/time-domain provenance. Its color conversion uses `step // width` reshaping; padding assumptions need checking for other inputs. No command was executed here.
- `thermal-splat/scripts/export_poses.py` writes a COLMAP **text** model from real `ArkitTrack` plus fixed extrinsics; it is not a general MCAP dataset builder and emits empty points3D. Reuse its matrix convention only after checking the input track/extrinsic basis. Seed real geometry from validated RGB-D or triangulated tracks; empty SfM geometry should not accidentally pass the new trainer preparation gate.
- Canonical worker `mesh-worker/defects/grid.py:47`: `build_T_cw` uses camera-to-world pose and post-multiplies `FLIP_YZ` to convert optical camera coordinates to ARKit convention. For COLMAP, form the verified optical-camera-to-world transform, then invert it to world-to-camera; quaternion ordering differs between ROS xyzw and COLMAP wxyz.
- New mockup `tools/rig_bag_sample.mjs` exports exact ROS timestamps, camera/transform parsing, calibrated depth projection, and PNG encoding. Its real source/header provenance and zero-invalid conventions are reusable. Audit iPad-specific scale calibration and moving poses rather than assume its D455 depth-unit detection fits this software-device bag.

No ready, general **posed-MCAP → populated COLMAP binary dataset** exporter was verified in the inspected paths. The existing testing MCAP path uses CPU COLMAP recovery. For the tank, retain the valid recorded poses, depth and intrinsics; implement/adapt the small dataset bridge, validate reprojection and coordinate handedness, and only use COLMAP refinement/recovery where measured pose quality requires it.

## Next experiment acceptance

1. Convert a documented 120–240-view subset of the original tank bag into a real MCAP with source SHA256, exact clock mapping, original topic/ordinal mapping, and both camera calibrations. Reopen/count/time-validate it. Include pose discontinuity checks and representative RGB/depth inspection.
2. Build `images/` + `sparse/0/*.bin` from verified ARKit optical poses and metric depth, with finite point seeds, or refine/triangulate if reprojection fails. Track scale as `arkit` only after unit/basis checks.
3. Run the existing real CUDA baseline runner adapted to the new dataset/profile. Keep RGB-only and Depth Anything/sensor-depth variants on the same view split and budget. Compare final-iteration render metrics and depth/geometry evidence; counts alone are not quality.
4. View the delivered Gaussian artifact through the **existing anisotropic renderer**, with explicit SH0 limitation, or through a real full-SH LichtFeld HTML/SOG export. Keep RGB/thermal geometry identity and confidence checks separate.

Only this research note was added. No capture import, conversion, shared UI edit, server restart, COLMAP invocation, GPU work, or worker deployment was performed.
