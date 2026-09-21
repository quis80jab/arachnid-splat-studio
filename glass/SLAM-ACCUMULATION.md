# SLAM bag point-cloud accumulation

Branch `claude/studio-slam`, 2026-09-21. Scope: the BAG · SLAM pane in the
viewer rail (`viewer-rail.js`), its data layer (`slam-preview-data.js`) and
the pure state helpers (`viewer-rail-state.js`).

## 1. Why accumulation did not work

Investigated on real cached recordings through the live app's read-only
`/api/bag/index` and `/api/bag/message` (nothing on the live app was
modified). Numbers below come from `bag-inspect.mjs`/`slam-probe.mjs`
runs of the browser code path in Node against those endpoints.

### 1a. The render path never accumulated

`viewer-rail.js` drew each playhead frame with `renderer.setPoints(points)`,
which replaces the LIVE layer only. Nothing was ever appended to the
renderer's ACCUM layer. "Overview" built a fresh array of at most 24
frames × 5,500 points and pushed it with `setWorldFrame([],points,null)`,
which *replaces* the accum layer every time and is discarded on the next
run. The renderer was mounted with `maxPoints:180000`, and its
`addToAccum` truncates silently at that capacity. So even with perfect
poses there was no persistent world cloud, no budget accounting and no
progress/cancel path.

### 1b. iPad `scan-mobile.bag`: valid poses refused

`ipad-pro-m4/arachnid-2026-05-27T19-14-33Z/scan-mobile.bag` (31 MB; live
catalog id `a73835b7…`, several duplicates):

| stream | messages | chunks | clocks |
| --- | --- | --- | --- |
| `/device_0/sensor_0/Depth_0/image/data` (256×192 mono16) | 105 | 27 | 0.000 – 197.446 s, median gap 1.900 s |
| `/device_0/sensor_2/Pose_0/pose/transform/data` | 2192 | 27 | 0.005 – 198.081 s, 2192 distinct, strictly increasing in physical order, median interval 87.0 ms, 0 sentinel (2^29 ns) values |
| `/device_0/sensor_1/Color_0/image/data` | 105 | 27 | |

Physical record order (chunk, offset) is `D P×21 D P×21 …` for all 27
chunks (first records `D0@c0:5144 P0@c0:300243 P1@c0:300345 …`). The
recorder kept every ARKit pose and decimated depth ~21:1.

`posePairing()` required equal depth/pose counts for the native profile
and returned `unavailable: depth/pose counts differ; decimation is not
inferred`, so every frame had `pose:null`, the pane showed "Camera frame ·
no usable pose" and Overview threw. Measured evidence that the pairing
*is* determinable without inference:

* nearest depth→pose clock gap: min 0.49 ms, median 0.68 ms, p95 0.90 ms,
  max 5.41 ms, against a pose interval of 87 ms (half-interval 43.5 ms);
* for every one of the 105 depth records the clock-nearest pose is the
  pose record physically adjacent to it (the one written immediately
  after it in the chunk).

Note `reader/scan-viewer.js` says the scan-mobile pose clocks are
librealsense sentinels and pairs proportionally. That is not what this
bag contains: its pose clocks are real. Proportional pairing is still not
used anywhere in Studio.

### 1c. Rig / drone D455 bags: no poses at all

* `rig-orin-01/orin-2026-06-12T04-59-31Z/scan-mobile.bag` (id
  `eda0c9b0…`): 18 depth frames (848×480), 18 color, only static
  `Depth_0/tf/0` / `Color_0/tf/0` transforms. No `Pose_0` stream.
* `orin-drone/orin-2026-06-12T04-34-04Z/scan.bag` (id `664d5073…`): 198
  depth / 199 color, no `Pose_0`.
* `rig-orin-01/orin-2026-06-29T19-13-32Z/scan.bag` (id `29105c40…`,
  6.8 GB): 1906 depth / 1909 color, no `Pose_0`.
* `rig-orin-01/orin-2026-06-16T15-06-11Z/*` and the June-13 rig
  `scan.bag` are catalogued as "cache replaced — reimport" and cannot be
  read.

The D455 rs-record profile has no tracking sensor, so these recordings
carry no pose track. Accumulation for them is refused with
`Accumulation refused: No pose stream`. Timestamp pairing cannot help:
there is nothing to pair with. Recovering poses (`/api/recover-pose`)
is the only route and is out of scope here.

### 1d. iPad `scan.bag` already paired

`ipad-pro-m4/arachnid-2026-06-05T19-40-17Z/scan.bag` (id `642d7be6…`, 966
depth / 966 poses, strict `D P D P …` interleave, real clocks) and
`ipad-pro-m4/arachnid-2026-06-05T19-24-13Z/scan.bag` (id `92d45029…`,
190/190) were already `native-ordinal`. Only 1a blocked them. (For
`642d7be6` the nearest-clock gap reaches 54.8 ms, above the 22 ms pose
half-interval, so lockstep ordinal evidence, not clocks, is the right
pairing there; the code keeps that precedence.)

## 2. Pose pairing change (`posePairing`)

Unchanged: the native profile check (BagSource transport, exact ROS1
topics/types, one native pose stream, complete chunk/offset/ordinal
identity, no duplicate physical records) and, for equal counts, the
lockstep-interleave requirement (`native-ordinal`).

New `native-timestamp` mode, only for the native profile with unequal
counts. All of the following must hold or the mode is `unavailable` with
a reason:

1. at least two poses; pose clocks strictly increasing in physical order
   (sentinel or chunk-write clocks fail here);
2. depth clocks non-decreasing in physical order;
3. window = min(150 ms, half the median pose interval);
4. for each depth record whose clock-nearest pose is inside the window,
   that pose must be the pose record immediately before or after the
   depth record in physical order; any violation refuses the whole
   pairing;
5. at least one frame paired.

Frames whose nearest pose is outside the window stay unpaired (counted
in `posePairing.unpaired`); their `frame().pose` is `null`, no pose
message is read for them, and accumulation skips them. `posePairing`
now also reports `paired`, `unpaired` and `windowMs`.

Real-bag result: `scan-mobile.bag` → `{mode:'native-timestamp', paired:105,
unpaired:0, windowMs:43.5}`; sampled poses span 12.8 × 1.5 × 13.5 m of
translation (a walk around the tank, not a static cone).

`createSlamSource` additionally exposes `sequence`: depth frame indexes
in physical (chunk, offset) order, falling back to timeline order for
sources without physical identity. Accumulation steps in that order.

## 3. Accumulation

`slam-preview-data.js`

* `createAccumulator({budget, voxel})` — bounded world cloud. One point
  per voxel cell; `add(points)` returns exactly the points it kept, and
  counts `duplicates` (voxel already filled) and `dropped` (budget
  reached). Keeps compact `Float32Array`/`Uint8Array` copies and running
  bounds for Fit.
* `createAccumulation(slam, {budget, voxel, framePoints, onFrame,
  onProgress, yieldFrame})` — refuses immediately when
  `posePairing.mode === 'unavailable'` (with the reason). `start(from)`
  steps `slam.sequence` from a position, loads each frame through the
  existing `frame()` cache, and for frames with a pose adds
  `viewer.pointsForRenderer(0,{world:true, colorSource:rgb|heatmap,
  maxPoints:framePoints})` (each frame rotated/translated by its own
  recorded pose; frames without a pose are counted as `skipped`, never
  placed at the origin). It yields between frames, supports
  `pause()/resume()/cancel()/clear()`, tolerates `AbortError` from a
  disposed source, and `addFrame(f)` lets the playhead feed the same
  accumulation (frames are counted once).

`viewer-rail.js`

* Controls row under the BAG · SLAM canvas: **Accumulate / Pause /
  Resume**, **Clear**, point budget (100k–800k) and voxel size (1/2/5 cm)
  selects, plus a status line (`accumulationSummary`). Preferences persist
  in `localStorage` (`studio-viewer-accum-v1`).
* Accumulate starts at the displayed frame's physical position; kept
  points go to `renderer.addToAccum` incrementally (renderer accum
  capacity = largest budget, so nothing truncates silently), the camera
  marker follows the frame, the view frames the first posed frame.
* Once started (until Clear or recording change) the accumulation is
  armed: every playhead frame drawn is added too.
* Playhead scrubbing keeps the single-frame preview on the LIVE layer;
  a failing single frame no longer resets the accumulated cloud.
* Overview clears the accumulation first (it replaces the accum layer).
* Fit frames the accumulated bounds when there are any.
* Without usable poses the Accumulate button is disabled and titled with
  the refusal reason.

## 4. Real-data evidence

Data layer, browser code run in Node against the live read-only API
(`accum-probe.mjs`), budget 400k, voxel 2 cm, 6,000 points/frame:

| bag | pairing | frames | posed / skipped | points | voxel dups | dropped | speed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| iPad `scan-mobile.bag` `a73835b7` | native-timestamp ±43.5 ms | 105 | 105 / 0 | 336,588 | 132,048 | 0 | 28 ms/frame, 2.9 s, longest stretch between yields 50 ms |
| same, budget 100k | native-timestamp | 105 | 105 / 0 | 100,000 (full at frame 25) | 11,889 | 356,747 | 27 ms/frame |
| iPad `scan.bag` `642d7be6` | native-ordinal | 966 | 966 / 0 | 400,000 (full at frame 93) | 17,498 | 3,531,776 | 24 ms/frame, 23.3 s |
| rig `scan-mobile.bag` `eda0c9b0` | unavailable | — | — | refused: `No pose stream` | | | |

Points pushed to the renderer callback equal the accumulated count in
every run.

Browser (own instance, `PORT=8799`, empty workspace, `scan-mobile.bag`
imported from S3 through `/api/source-import`, 1400×900 viewport):

* after import the pane shows `Recorded poses · 1/105 · … · RGB`;
* **Accumulate** → `Accumulated · 105/105 frames · 336,588 pts · 132,048
  voxel dups`; pane status `Accumulated · 105 posed frames · 336,588
  points · clock-paired poses ±43.5 ms`; tooltip `0 frames skipped
  without a pose · 0 points dropped at the 400,000 budget`; the expanded
  pane shows the full RGB walk-around of the tank with the ground ring;
* **Clear** → `Ready to accumulate · 0/105 frames · 0 pts`; four
  Next-frame steps → `Accumulated · 4/105 frames · 15,678 pts · 196 voxel
  dups` (playhead-following);
* no console errors during the run.

Screenshots were taken in the Browser pane during the session; they are
not stored in the repository.

## 5. Limitations

* Rig/drone D455 bags have no pose stream; accumulation is refused until
  poses are recovered. This is a property of the recordings.
* `native-timestamp` applies to the native librealsense ROS1 profile
  only. Non-native sources keep the existing 150 ms nearest-timestamp
  rule.
* Depth is not range-clipped: the iPad `scan.bag` frames above hold
  ~90 % of pixels near 24 m, so its world cloud spans ~30 × 21 × 36 m and
  fills a 400k budget after 93 of 966 frames. Raise the budget or voxel
  size for such scans; a range clip would be a separate, documented
  decision.
* Voxel dedupe keeps the first point seen per cell (no averaging).
* The accumulation lives in the renderer and the accumulator; it is not
  saved with the workspace and not exportable yet.
* Frame throughput is bounded by the server's per-message decode
  (~23–28 ms per 256×192 frame with RGB; ~200 ms per 848×480 frame).

## 6. Server note

`server.mjs` rejected module-script requests from any instance not on
port 8798 (`Origin` check hard-coded to `:8798` → 403 for
`viewer-rail.js`, `mcap.js`, `appearance.js`, fonts), which made the
documented "use a free port" path unusable. Minimal additive fix: the
same-host origin (`http://${host}`) is accepted as well.
