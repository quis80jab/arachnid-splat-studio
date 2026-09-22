# Video ingest — add a video, run an NN, combine with pose, weave

Lets a plain video (`.mp4`/`.mov`/…) become a first-class recording that flows
through every existing Studio path: open as a node, list topics, run an NN,
recover poses, depth, and weave — including combining with pose data from
another capture.

Branch: `claude/studio-video-ingest` (off `codex/studio-apple-handoff-20260921`).
Not pushed, not deployed. Live workspace and port 8798 untouched.

## Root cause (confirmed)

On upload a video is tagged `kind:'video'` (graph-main.js `upload()`), but every
downstream path is gated to `mcap`/`bag`:

- `canOpen` (graph-main.js) — video not openable
- `imports.decode` — `throw 'Choose an MCAP or rosbag recording'` for non-mcap
- `connectTopic`, `captureRevision`, recover-pose, depth, model-node — all check
  `['mcap','bag']`

So a video could never become a node, run an NN, or weave.

## Design — convert once, don't special-case

Instead of teaching every pipeline about video, the video is converted **once**
on import into a single indexed MCAP with one real image topic. It then flows
through all existing paths unchanged.

`glass/video-ingest.mjs` `ingestVideoToMcap()`:

1. `ffprobe` the video for fps / duration / dimensions.
2. `ffmpeg` extracts JPEG frames at a capped fps (`fps=<min(native,10)>`,
   optional `scale='min(1280,iw)':-2`).
3. Writes `<name>.video.mcap` with the sibling `app/` `@mcap/core` `McapWriter`
   (same boilerplate recover-pose.mjs uses), one message per frame on topic
   **`/video/image`**, schema **`sensor_msgs/CompressedImage`** (ros1msg +
   md5sum `8f7a12909da2c9d3332d540a0977563f`), `messageEncoding:'ros1'`.
4. `verifyMcap` (app reader) must pass before the `.part` file is renamed in.
5. Returns `{path, topic:'/video/image', frames, fps, width, height, verified,
   thumbnail, source}`. The first frame is kept as a `.thumb.jpg`.

### ros1 CompressedImage byte layout (matches the consumer's decoder)

`u32 seq | u32 sec | u32 nsec | string frame_id | string format(="jpeg") | u32 len | jpeg bytes`

This is exactly what `model-node-weave.mjs decodeRos` and the app
`rosbag.mjs decodeRosCompressedImage` decode; the message ends exactly after the
JPEG bytes (the model-node decoder requires no trailing bytes). A round-trip
test encodes a frame and decodes it back through the app's own decoder.

### Timestamps (synthetic, documented)

Frames carry no real capture clock, so a synthetic monotonic clock is used:
`t0 = VIDEO_EPOCH_NS (1_600_000_000 s)` and `t_i = t0 + round(i / fps · 1e9)` ns,
`frame_id = "video"`. Monotonic within the channel (verifyMcap requires it).
Pose alignment with a combined source is the operator's concern — see limitations.

## Wiring (import → catalog as `kind:'mcap'`)

`glass/server.mjs`:

- `catalogImported(...)` (S3 / Drive / GCS / async cloud import) — when the
  imported file is a video, it is ingested and the produced `.video.mcap` is
  registered as `kind:'mcap'`, retaining `sourceVideo` and `thumbnail`.
- `POST /api/upload` (local upload) — same: a video is written, ingested, and the
  MCAP is the catalog item returned to the client. Upload/import extension
  allowlists gained `.webm`/`.mkv`.

`glass/graph-main.js`:

- `canOpen()` now accepts video kinds/extensions, so a dropped/opened/picked
  video routes through the normal open path. Because the **server** returns a
  `kind:'mcap'` item, `imports.decode` opens it as an MCAP unchanged — the
  standard topic list, SLAM preview, model node, recover-pose and weave all run.
- `input.accept` gained `.webm,.mkv`.

No pipeline code was special-cased for video; the ingested MCAP is an ordinary
recording.

## NN + pose-combine + weave (verified)

- **NN input**: the model-node service reads frames via
  `openModelRecording(capture).messages('/video/image')`. The test drives that
  exact reader and asserts every frame decodes back to a valid JPEG at the
  expected synthetic timestamps — this is the path the NN consumes.
- **Weave / combine with pose**: `/video/image` is a normal topic;
  `weaveTopics` merges it with a pose-bearing topic from another recording
  (another bag/mcap or a `recovered-poses.mcap`). The test weaves the ingested
  video together with a separate pose MCAP and asserts both topics survive with
  the right counts. A model-node NN output on `/video/image` weaves the same way.

A live end-to-end NN run additionally needs a model file + the Python/CoreML
runtime; that is exercised by the existing model-node suites. This feature adds
the missing input surface (the ingested MCAP), which those paths already accept.

## Tests — `glass/video-ingest.test.mjs`

- `encodeCompressedImage` round-trips through the app's own ros1 decoder; exact
  seq/sec/nsec offsets and no trailing bytes.
- `jpegDimensions` / `isVideoName` units.
- Ingest a tiny synthetic `ffmpeg testsrc` clip → the MCAP has `/video/image`
  with N `sensor_msgs/CompressedImage` ros1 messages at the expected timestamps,
  each decodes to a JPEG via the model-node reader, and `verifyMcap` passes.
- Combine: the ingested video topic weaves together with a pose topic from a
  separate MCAP.

The ffmpeg tests skip when `/opt/homebrew/bin/ffmpeg`/`ffprobe` are absent.
Full Studio suite: `cd glass && npm test` → 1500 pass / 0 fail / 6 pre-existing
skips (1506 total). No test binds the live port.

## Limitations

- **Synthetic timestamps** — frames have no real capture time; poses must come
  from a combined source and time-alignment with it is the operator's job.
- **fps cap** — default 10 fps (configurable), image width capped to 1280 by
  default, at most 6000 frames.
- **No audio, no per-frame intrinsics** — a video carries no camera calibration;
  recover-pose (COLMAP) can still estimate poses from the frames.
- **Progress** — `ingestVideoToMcap` emits `probing / extracting frames /
  writing mcap / verifying` phases; the raw `/api/upload` request surfaces them
  as a single busy state (the card shows "Importing…"). Threading per-phase
  progress into the async import job is a follow-up.
- **Rotation** — ffmpeg auto-orients on decode; reported width/height are read
  from the first extracted JPEG.
