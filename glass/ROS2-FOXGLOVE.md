# ROS 2 recordings, Foxglove layouts, cuVSLAM pose sources

Added 2026-11-19 for `wag5a3_playback.mcap` (ROS 2 bag MCAP, CDR, 910 MB, 216 s) and its
Foxglove layout `slam_playback.layout.json`.

## Decoding
- `ros2-cdr.js` is a generic ROS 2 CDR (XCDR1, LE/BE) decoder. It compiles each channel's own
  `ros2msg` schema text, including the `MSG:` dependency blocks, constants, defaults and bounded
  types. It has built-in definitions for the standard types when a schema has no text.
  `ros2View()` maps CompressedImage/Image, Odometry/PoseStamped/TransformStamped, NavSatFix,
  Marker, Path, TFMessage, QuaternionStamped, Vector3Stamped and Float32 to the shapes the Studio
  viewers already use. 64-bit values stay exact: they come out as a number when it is a safe
  integer, otherwise as a decimal string. Header stamps come out as `stampNs` strings.
- `review-data.js decodeMessage` sends every `cdr` channel with a `pkg/msg/Type` / `ros2msg`
  schema to it. All existing panes (PRE preview, topics, map) therefore read ROS 2 recordings.
  Mono JPEG (IR) renders through the same `createImageBitmap` path as colour JPEG.
- `mcap-sparse.mjs` (server) reads only the wanted channels through the MessageIndex. On
  uncompressed chunks it reads each Message record in place. The 2.5 s summary of the 910 MB file
  reads a few MB and peaks at about 180 MB RSS.

## Layout page (`foxglove-view.js`, `foxglove-layout.js`)
- **Layout** tab. Its preset picker has "SLAM playback (Foxglove layout)", which is the bundled
  `layouts/slam_playback.layout.json`, and "Load layout JSON…" for any Foxglove layout. The
  mosaic tree, split percentages, panel configs and playback speed are imported.
- **3D:** visualization_msgs/Marker (POINTS, LINE_STRIP, LINE_LIST, SPHERE_LIST and CUBE_LIST as
  point sprites; CUBE, SPHERE, CYLINDER and ARROW as simple solids), MarkerArray, nav_msgs/Path,
  Odometry, and /tf frames as axes. It renders in the `followTf` frame through /tf. With
  `follow-none` the camera stays put. The view uses the grid layer and the Foxglove orbit camera
  (distance/phi/thetaOffset, Z up). Topic toggles start from the layout's visible flags. Topics
  that the layout has no setting for start hidden, as in Foxglove.
- **Image:** any CompressedImage/Image topic. **Map:** the Studio pose map (OSM basemap). It
  shows the NavSatFix track, or, when the GPS never has a fix, the server's dead-reckoned ground
  velocity track, labelled "NOT GPS".
- Any other panel type shows a "Not supported in Studio" placeholder.
- All panes follow `studio-playhead`, the transport clock at 1×. Each topic reads the latest
  message at or before the playhead, one indexed chunk at a time. Channel indexes in a merged MCAP
  are not always in time order (this file's /tf is three back-to-back runs), so lookups use a
  time permutation (`timeOrder`).

## cuVSLAM odometry → SLAM pose sources
- `ros2-recording.mjs` analyses the file once and caches the result
  (`workspace/ros2-cache/<sig>.json`). `POST /api/ros2/odometry-pose {id, topic}` writes a
  verified `/arachnid/pose_ros2odom` capture. The capture is camera→world in Studio **ARKit**
  axes, in metres, with the exact u64 log clocks, and its origin is moved to the centroid of the
  camera centres. This is the same contract as RGB-D odometry, so the SLAM viewer reads it as a
  metric `vio` track and the drift tools read it as convention `arkit`.
- Choose the track in three places:
  - the Studio SLAM node: Pose source "ROS 2 odometry (metric)", then the track picker. A recorded
    Odometry topic that is wired in or picked automatically also goes through this conversion.
  - the recording workspace, Advanced SLAM "Pose anchor": the "ROS 2 odometry (metric,
    converted)" entries.
  - restored Advanced SLAM graph nodes.
- **How the convention was decided** (per track, stored as `evidence`):
  1. Frame names. The child frames are `slam_cuvslam*` and the /tf children are
     `cuvslam*_camera`, which are link frames. No `_optical_frame` appears, so the frames read as
     REP-103 body FLU.
  2. Gravity. The D455 IMU (`d455_imu_optical_frame`) is rotated into the odometry world under
     each hypothesis. As FLU the world vector stays constant (spread 0.22–0.45 m/s²). As optical it
     spins with the camera (6.1 m/s²). This result is decisive and agrees with the frame names.
  3. The `slam_odom` world is the first camera pose. It is tilted 15–20° from gravity because the
     rig starts pitched down.
- **Camera↔body extrinsic:** /tf has only `slam_odom → cuvslam{15_stereo,17_stereo,17_vio}_camera`.
  There is no link from `d455_color_optical_frame` or `d455_infra1_optical_frame`, so no colour
  offset is applied, and the poses are the tracked camera's (stereo: the left IR imager). When a
  recording has that /tf link, it is composed automatically.
- **Scale:** stereo cuVSLAM is metric, so no scale is fitted.
- **No depth topic.** Every depth-based tool refuses with `noDepthReason()`: the live map, Drift
  check, Refine, Optimise and Make metric dataset. The poses can still drive a COLMAP-free splat
  dataset when depth is supplied, or seed a COLMAP run with known poses.

## Track comparison (this recording)
| run | path | end→start | vs height_above_takeoff |
| --- | --- | --- | --- |
| cuvslam15_stereo | 32.44 m | 1.75 m (5.4 %) | RMSE 0.32 m, r 0.90, slope 0.60 |
| cuvslam17_stereo | 32.53 m | 1.95 m (6.0 %) | RMSE 0.37 m, r 0.89, slope 0.56 |
| cuvslam17_vio | 35.63 m | **0.45 m (1.3 %)** | **RMSE 0.10 m, r 0.98, slope 0.89** |

Pairwise: 15_stereo↔17_stereo SE3 0.061 m (Sim3 0.059 m, s 1.005);
15_stereo↔17_vio SE3 0.368 m (s 0.962); 17_stereo↔17_vio SE3 0.412 m (s 0.955).

GPS: `/m210/gps_position` has 10,811 messages, all NO_FIX at 0/0, so a GPS comparison is not
possible. The stand-in is the dead-reckoned `/m210/velocity` (ground ENU) plus height. It drifts
19 m end to start, which makes it a weak reference: every track gets Sim3 about 4.7 m and 1 s
relative error about 0.22 m. **Verdict: cuvslam17_vio is the best track.** It closes the loop
best and follows the measured height best. The two stereo runs agree with each other to 6 cm but
overstate the vertical motion by about 1.7×.

## Depth for a pose-only recording (wag5a3, 2026-11-20)
The recording has no depth topic and no camera_info, so the metric map, drift tools and the
metric dataset refused it. A derived recording now supplies them: catalog item `wag5a3-depth`,
`workspace/derived/wag5a3-depth/wag5a3_depth.mcap` (1.03 GB).

| topic | content |
| --- | --- |
| `/arachnid/color/image` (+ `/camera_info`) | all 3237 colour frames, undistorted to pinhole, JPEG q95, exact source clocks |
| `/arachnid/depth_grounded` (+ `/camera_info`) | 976 frames (colour 56–1031, the moving part, 4–68 s), Z16 mm on the colour grid |
| `/arachnid/pose_color/cuvslam17_vio` | VIO track converted to the colour camera, ARKit camera→world, at colour clocks |
| `/arachnid/pose_color/colmap` | COLMAP colour poses (976), metric by the hand-eye scale, Kabsch-aligned to the VIO track |
| `/arachnid/pose_color/cuvslam1{7,5}_stereo` | stereo runs with their own hand-eye |

After about 68 s the rig lies still on a bed for 148 s. Those frames are in the colour topic but
have no depth.

**Tracked camera = left IR.** The cuVSLAM `/visible` landmarks are projected through the odometry
pose (FLU→optical) and scored by the image corner response at the projected pixels. The response
is 11.6× the image mean on IR (`fx 386.8, cx 314.8, cy 244.9`) and at most 5× on colour.

**Colour intrinsics.** COLMAP OPENCV self-calibration on 242 frames, exhaustive matching, 0.58 px:
fx 383.90, fy 384.22, cx 322.95, cy 243.62, k1 −0.0426, k2 0.0354. Registering all 976 frames and
running BA changes fx by 0.13 % (0.52 px). D455 nominal: colour 90° HFOV at 1280×800 gives
fx ≈ 640, and the 0.6× 640×480 mode gives ≈ 384. The estimate agrees.

**Colour↔IR extrinsic.** Relative-motion hand-eye (AX = XB) on COLMAP pairs 1–3 frames apart
(2922 pairs) against cuvslam17_vio. Result: t = (6.15 ± 0.25 cm, 0, 0), rotation (−0.32, 0.89,
−0.40)°, clock offset dt +13.6 ms, COLMAP→metres scale 0.9685. Residuals are 0.15° and 4.9 mm
(median). The data do not constrain y or z: a free fit moves y to 4.8 cm with no change in the
residual, so both are fixed at 0. The stereo runs give t_x 6.8–7.1 cm, dt −2.7 ms and scale 0.953.

**Depth** (`tools/pose_depth_ground.py`, generic). DA3-SMALL, window 4, runs on the distorted
frames. The depth is then undistorted. Anchors are the cuvslam17_vio `/visible` landmarks within
±50 ms (about 250 per frame), put through the colour pose. The fit uses one robust log-scale per
DA3 window. Windows share one scale, but their scales are independent: |Δlog a| is 1.2 % inside a
window and 6 % across a boundary. Each frame gets a correction that is shrunk toward the window
scale and limited to ±3 % (median 0.13 %).

Results:
- Held-out landmarks: 7.4 % median, 27.7 % p90 (0.20 m / 0.95 m).
- Independent COLMAP points: 6.7 % / 22 %.
- The landmarks and the COLMAP points disagree by 6.1 % / 24 % at the same pixel, so most of the
  error is in the anchors themselves.

**Map coherence** (`tools/oneoff/wag5a3/mapcheck.py`). Depth of one frame is reprojected into
another frame:
- Adjacent frames: 1.2 % median for both pose tracks.
- Revisit pairs (more than 15 s apart): VIO 17 % (p90 56 %), COLMAP 5.2 % (p90 8.7 %).
- The VIO colour track differs from COLMAP by 16 cm and 1.7° (median) and has one 6 m/s jump
  near 25 s. Use the COLMAP track for splats.

**Code.** `pose-depth-mcap.mjs` and `pose_depth_ground.py` work for any recording with colour,
metric poses and sparse metric points. The anchor builder, hand-eye and COLMAP steps are
one-off scripts in `tools/oneoff/wag5a3/`. No server route was added.

`reconstruct-request.mjs` used to verify slam-metric datasets only against `/d455/color`. It now
uses the colour topic recorded in the dataset's `meta/frames.json`.

**Studio checks** (clone on :8911). SLAM node wired to colour + depth + `cuvslam17_vio` pose:
976/976 frames accumulate. Drift check on the VIO track: revisit drift 29.7 cm / 2.20° (58/60),
frame-to-frame 2.6 cm / 0.41°, loop gap 31.2 cm / 2.21° over 33.8 m. This agrees with the offline
revisit test: the VIO track is locally good and globally off by about 30 cm.

**Splats** (scanstation2, LichtFeld 0.5.3, mrnf, 7000 it, 500k, depth loss off, seedStride 30 for
about 180k seeds, 512 of 976 frames, test every 8th):
| poses | dataset | PSNR | SSIM |
| --- | --- | --- | --- |
| cuvslam17_vio (colour) | prepared:8f25a7ae… (509 frames) | 24.79 | 0.828 |
| COLMAP (metric) | prepared:109a47b8… (512 frames) | **29.16** | **0.919** |
The held-out renders made with the VIO poses are shifted against the real frames, which is the
pose error and not a depth error. The COLMAP renders line up. The comparison image is
`~/work/studio-sketch-shots/wag5a3-splat-eval.png`.
