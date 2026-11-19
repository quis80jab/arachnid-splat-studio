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
