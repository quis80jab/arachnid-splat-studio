# Prepare from existing / SLAM poses (bypass COLMAP pose estimation)

Adds a pose-source choice to dataset preparation: instead of always estimating
camera poses with COLMAP, the user can pick **existing recorded poses** already
in the workspace — a pose topic in the same capture, or a separate pose/SLAM
recording (e.g. a `recovered-poses.mcap`, an ARKit/odometry track).

Branch: `claude/studio-video-ingest`. Not pushed, not deployed.

## What "use existing poses" does

The pose-estimating COLMAP **mapper** is bypassed. The recorded poses are written
into a fixed COLMAP model and COLMAP only **triangulates** points from them
(`feature_extractor` → `sequential_matcher` → `point_triangulator`, poses held
fixed). This reuses the existing `prepareRecoveredDataset` + `recoveredModel`
gate unchanged: the recorded poses must still yield ≥30 points at ≤1.5px mean
reprojection over ≥0.9 of the frames. If they don't, it refuses — so bad or
mis-scaled poses never silently produce a dataset.

Nothing is faked. The pose provenance (`slam`/`arkit`/`odometry`/`colmap`) is
carried honestly into the dataset; scale is treated as relative
(`scale_source:'none'`, RGB-SfM) because metric scale still needs the
depth/registration pipeline.

## Pipeline

`reconstruction-prepare.mjs` `submit` spec is now
`{id, topic, maxFrames, poseSource: {captureId, topic} | null}` (null = COLMAP as
before). When `poseSource` is set it calls `recoverWithExistingPoses` instead of
`recoverPose`, and threads the honest provenance into `prepareRecoveredDataset`.

`recorded-pose-recovery.mjs`:
- `readPoseTrack({file,kind,topic})` reads an **MCAP** pose track:
  `arachnid.geometry.PoseStamped` (json) and ros1 `geometry_msgs/PoseStamped`,
  `PoseWithCovarianceStamped`, `nav_msgs/Odometry`. Carries `pose_source` /
  `scale_source` from the payload. Bag pose sources and non-pose topics are
  refused with the exact reason.
- `pairFramesToPoses(frames, poses, {toleranceNs=50ms})` pairs each sampled color
  frame to the nearest pose by timestamp and **refuses if any frame is not
  covered**, naming the frame and the gap.
- `colmapImageFromCenterQuat(C, q)` converts a recorded (camera centre, camera→
  world quaternion) into COLMAP's world→camera `{qvec,tvec}` — **round-tripped**
  through the same `cameraCenter`/`cameraQuaternion` readers the rest of the
  pipeline uses.
- `writeColmapModel` writes `cameras.bin`/`images.bin`/`points3D.bin` the COLMAP
  readers accept; `recoverWithExistingPoses` orchestrates extraction, pairing,
  triangulation and the gate, returning a `recoverPose`-shaped result with
  provenance.

`reconstruction.mjs` `prepareRecoveredDataset`/`baselineRequest` now take an
optional `provenance = {pose_source, scale_source}` (default
`colmap-tuned`/`none`) and write it into `meta/geo.json`, `meta/frames.json` and
the request instead of hardcoding COLMAP.

`reconstruct-request.mjs` — the RGB-SfM audit's pose-provenance whitelist is
extended from `['colmap-tuned','colmap']` to also accept
`slam`/`arkit`/`odometry`/`existing`. This is provenance labelling only; every
geometric, hash and exact-timestamp check is unchanged.

## UI (`reconstruction-prepare-ui.js`)

A **Pose source** selector: "Recover with COLMAP (default)", the same
recording's pose topics, and separate pose recordings discovered from the
catalog (recovered/SLAM/odometry recordings, with their pose topics). Selecting
one sends `poseSource:{captureId,topic}`; the server verifies the topic and
refuses honestly if it is absent or not a pose topic.

## Tests

- `recorded-pose-recovery.test.mjs` — geometry conversion round-trips through the
  COLMAP readers; `writeColmapModel` round-trips; timestamp pairing + coverage
  refusal; `readPoseTrack` decodes arachnid-JSON and ros1 poses and refuses bag /
  non-pose sources.
- `reconstruction-prepare.test.mjs` — `poseSource` routes to existing-pose
  recovery (never COLMAP), threads provenance, and validates the spec shape.
- `reconstruction-prepare-ui.test.mjs` — `poseTopics`, `posePickerOptions`,
  `parsePoseSourceKey`, `buildPreparePayload` with `poseSource`, and the
  pose-source refusal.

Full suite: 1529 pass / 0 fail / 6 pre-existing skips (1535).

## Validation boundary (honest)

The pure logic — pose decoding, pairing, coverage, the geometry conversion
(round-tripped against the exact readers the gate uses), the COLMAP binary
writers, and the prepare routing/provenance — is unit-tested. The actual COLMAP
`point_triangulator` run and the full end-to-end (real capture + real poses →
gated dataset) run on live data with COLMAP installed; the recovery gate
(≥30 points, ≤1.5px) protects against a wrong conversion by refusing rather than
shipping a bad dataset.

## Limitations

- MCAP pose sources only (bag pose sources refused for now).
- Needs recorded pinhole intrinsics (a `camera_info` topic); without them it
  refuses and points the user to "Recover with COLMAP".
- Scale is treated as relative (`scale_source:'none'`); metric scale from SLAM/
  ARKit poses is not propagated pending the depth/metric pipeline.
