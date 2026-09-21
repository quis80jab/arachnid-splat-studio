# ARACHNID Splat Studio — Electron app

Standalone macOS studio per `HANDOFF.md` §4:

- **FlowForge editor** — draggable nodes, pan/zoom, port wiring, edit/operate modes
- **Mac UI** — per-node params, `where` target, explicit graph save
- **Stage bar** — the pipeline node list runs along the bottom, one chip per stage in
  pipeline order with its `where` target and status; the canvas keeps the full width
- **Status vocabulary** — green = done/rendered, orange blinking = a job running now,
  dim = idle, red = failed, the same on the stage chip, the canvas node, the inspector
  badge and the OUTPUT chips (`public/status.js`)
- **Adjustable windows** — inspector width, drawer height, artifact-viewer height and
  stage-bar height are drag handles; sizes persist per site, double-click resets
- **FILE menu** — new / open / save / save as / recent over named pipelines under
  `<site>/pipelines/` and an app-wide library, with a dirty indicator on the title
- **Runners** — local ffmpeg ingest, LichtFeld config emit + train CLI, real VGGT depth + TSDF mesh spawns
- **Dispatch** — one submit/sync contract; `2080` / `l4` use SSH + rsync when host env is set
- **Viewer** — PLY + THERMAL (`window.__arachnidSetThermal`); pre/post artifact bindings from disk. Trained 3DGS splat PLYs (`f_dc_0..2`, no red/green/blue) are detected from the header and read by a dedicated streaming parser (`public/gaussian-ply.js`) that converts SH band-0 to RGB — the stock PLYLoader path never finds a color property for these and drew nothing; a status line under the viewer tracks fetch/parse progress and says so if the display is subsampled past `MAX_SPLAT_POINTS` (2,000,000).
- **GEO panel** — full-colour Google Photorealistic 3D Tiles + a north-locked 2D top-down of the same scene, with the site's pose track over both
- **Capture feeds** — hierarchical Local, synced Google Drive, S3-presign, and `gcloud` source adapters. S3 lists ingestible takes (mcap / video / srt) instead of every scan artifact. Selecting a video auto-fetches the same-take thermal, Z30, XT2 color, and SRT pose so you can hand-weave MCAPs with the camera model visible.
- **Bag decode** — a `.bag` reads like an MCAP: topics, counts, rates, and a real first frame per camera stream, indexed in place with no file transfer
- **MCAP assembler** — `mcap-merge` welds 2 colour videos + 1 thermal video + SRT and/or reconstruction poses into one indexed `inputs/assembled.mcap`
- **COMBINE tray** — five named slots for assembling feeds from different takes and providers on purpose, with a visible same-take / overlapping / NO OVERLAP verdict and user-forced provenance
- **Models** — a MODELS panel beside FEEDS lists every `.pt` / `.onnx` / `.mlpackage` across the local registry, the synced Drive `Models/` folder, and `<site>/models/`; probes each out of process for its real task and classes; imports one with provenance; and binds it to the `segment` stage, which runs actual ultralytics segmentation into `seg/masks`, `seg/overlay`, and `seg/summary.json`
- Node state derived from `.<stage>.done` + artifacts
- **OUTPUT surface** — a normalised record per stage (gate verdict with its numbers,
  artifacts, job log, timings) behind the inspector's `OUTPUT` tab, plus a site-wide
  `REPORT` page with `Copy as Markdown`
- **Design kit** — monochrome canvas, Inter hierarchy, hairline structure, red/amber semantics

Not arachnid-flight / FLOW / `:8797` `/api/studio/*`. See root `CONTRACT.md`.

## Run

```bash
cd app
npm install
npm start
```

`npm start` launches Electron. For browser-only backend development, use
`npm run start:server` and open `http://127.0.0.1:8787`.

```bash
SPLAT_STUDIO_SITE=/path/to/site \
SPLAT_STUDIO_2080_HOST=user@2080-box \
SPLAT_STUDIO_L4_HOST=user@34.47.6.187 \
SPLAT_STUDIO_HOSTINGER_HOST=hostinger-gpu \
LICHTFELD_BIN=/path/to/lichtfeld-studio \
SPLAT_STUDIO_DRY_RUN=0 \
npm start
```

- `SPLAT_STUDIO_LOCAL_ROOT` changes the browser-visible local root.
- `SPLAT_STUDIO_GDRIVE_ROOT` changes the synced Drive root (the default is
  `~/Library/CloudStorage/GoogleDrive-ben@arachnidsys.com/My Drive`).
- `SPLAT_STUDIO_FLIGHT_BASE` changes the S3 presign broker. AWS credentials
  never enter the app. GCS uses the active `gcloud` CLI session and reports a
  disconnected state when reauthentication is required.
- `SPLAT_STUDIO_S3_DOWNLOAD_TIMEOUT_MS` sets the S3 object-copy deadline;
  imports default to 45 minutes so multi-gigabyte bags are not cut off by the
  short broker/listing request timeout.
- Imported MCAP, video, and SRT captures and `*.source.json` provenance sidecars are stored under
  `<site>/inputs/`; the selected input is persisted in `studio-graph.json`.
- Saved editor positions, wiring, target choices, and parameters live in
  `<site>/studio-graph.json`. Stage IDs and runner entrypoints remain locked to
  `graph/default-graph.json`.
- Pack an unsigned local `.app` with `npm run pack`; output is
  `dist/mac-arm64/ARACHNID Splat Studio.app`.
- The packaged app defaults to
  `~/Library/Application Support/arachnid-splat-studio-app/samples`.
- Without `LICHTFELD_BIN` on PATH, **train** emits `lichtfeld-train.json` + CLI line and marks `.train.done` (Mac probe / dry path).
- Set `SPLAT_STUDIO_USE_SPLAT_ALL=1` to shell `splat_all_v2.sh --redo frames|colmap|geo` for poses/georef/ingest (uses hardcoded flight table in that script — site name must match).
- Remote: rsync site → host → run → rsync back (same code path for 2080, L4, and Hostinger).
- Hostinger uses the `hostinger-gpu` SSH alias (`ubuntu@4.71.129.62:32554`)
  with `~/.ssh/hostinger_gpu_ed25519`.

## OUTPUT tab and RUN REPORT

"Where do I check output?" used to be answered by three lines of graph metadata.
The evidence was always on disk — sentinels, `meta/depth-audit.json`,
`mesh/audit.json`, `inputs/assembled.report.json`, `lichtfeld.log`, PLY headers,
`jobs/*.log` — and none of it reached the UI. It does now.

`GET /api/output/:node` returns one record: `status`, `sentinel`, `artifacts`
(path, bytes, mtime, kind, plus per-directory group totals), `gate`
(`{verdict, reason, metrics[], evidence[], detail}`), the latest `job` for that
node with its log tail, and `timings`. `GET /api/output` returns every stage in
pipeline order (a topological sort of the graph) with a status/gate roll-up.

Two rules hold throughout `lib/output.mjs`:

- **A number is reported only when a file carries it.** Anything unmeasured is
  `null` with a `reason` naming what is missing and where it would have come
  from — never a zero, never an invented default.
- **A gate is `pass` only when every clause this app can check passed.** A
  clause nothing measures makes the verdict `partial` and the unchecked clause
  is printed. `not-run` and `no-gate` are their own verdicts, so a stage that
  never ran can never read as passing.

What each gate reads:

| stage | read from | verdict clauses |
| --- | --- | --- |
| video-ingest | `images/`, `meta/frames.json` | none declared — the counts are the evidence |
| mcap-merge | `inputs/assembled.report.json` | reopened through the app's own reader · pose messages > 0 |
| poses | `sparse/*/images.bin`, `images/` | registration ratio ≥ 0.95 · exactly one model (reprojection error is unchecked: COLMAP leaves it in the mapper's stdout) |
| georef | `meta/geo.json` | `enu_alignment.mean_m` ≤ 4 m · `scale_source` ≠ none |
| depth | `meta/depth-audit.json`, `meta/frames.json`, `depth/`, `conf/` | frames with a metric affine, plus a **measured** validity fraction (wall RMS is unchecked — nothing in a site measures a wall) |
| train | `lichtfeld.log`, `train/*.ply` | gaussians in the final checkpoint · every run exited 0; PSNR/SSIM/wall time reported |
| mesh | `mesh/audit.json`, `mesh/mesh.meta.json` | the PLY exists (wall RMS and chamfer are unchecked) |
| segment | `seg/summary.json`, `seg/overlay-meta.json`, `modela.json` | always `partial` — the gate is an operator review and no file records that it happened |
| viewer | `meta/geo.json` | `scale_source` ≠ none |

**Depth validity is measured, not counted.** A frame can exist and be empty, so
`lib/png-gray.mjs` decodes a strided sample of the 16-bit `depth/` and 8-bit
`conf/` PNGs and reports the fraction of non-zero depth pixels and the fraction
of confidence samples at or above the gate. On `dji0014-0829` that is 60.0%
valid depth and 53.9% conf ≥ 32 over 3 of 242 frames at 1/7 pixels — the
sampling is stated beside the number.

**Train shows the curve it actually followed.** Checkpoint PLY headers give
`iter → gaussians` (405,847 at 2,000 → 1,500,000 by 8,000 on that site) as a
small inline chart plus a table; the trainer log gives PSNR, SSIM, per-run wall
time, and whether any run exited non-zero. A trailing number is only read as an
iteration when the name says so — `dji0014-0829.ply` is not iteration 829.

**Job logs are attributable.** `/api/dispatch/submit` now writes
`jobs/<id>.json` beside `<id>.log` carrying the node id, target, and timestamps,
so a log survives the process that could explain it and the OUTPUT tab can tail
the right one. Both are gitignored.

In the UI: the inspector's `INPUT → OUTPUT` heading is now two tabs, and the
`OUTPUT` tab shows the verdict banner, the metric rows with ✓/✗, the stage
detail (growth chart, validity table, topic table), the artifact table — click a
row to open it: PLY into the artifact viewer, PNG/JPG into a scrubber over its
siblings, JSON pretty-printed, logs tailed — and the job log, which polls while a
run is in progress. `REPORT` in the top bar opens the whole site in pipeline
order with `COPY AS MARKDOWN`; when the clipboard is unavailable the markdown is
rendered in the page instead of being lost.

Two papercuts fixed alongside: the FEEDS drawer remembers open/closed in
`localStorage` and defaults to **closed** once a site has imported inputs
(it used to open over the graph on every load), and the stage list selects and
centres its node — the click is handled by delegation, because selecting
re-renders the list and used to destroy the button mid-click.

## Shell — stage bar, status, splitters, pipelines

The pipeline node list is a **bottom stage bar**, not a left rail: one chip per
stage in topological order (`pipelineOrder` in `public/bottom-bar.js`), each
showing its `where` target and status, clicking one selects and centres that
node. The canvas gets the width the rail used to take.

**Status** is one vocabulary everywhere (`public/status.js`): `done`/`ready` →
green, `running` → orange and blinking, `idle` → dim, `failed` → red. Running
and failed come from the live job record on the server, never from a guess in
the browser — `/api/state` takes the newest job for each stage, and the browser
polls at 900 ms while anything runs and 5 s when quiet. `prefers-reduced-motion`
swaps the blink for a solid orange dot with a ring.

**Splitters** (`public/splitters.js`) make the inspector width, drawer height,
artifact-viewer height and stage-bar height draggable. Sizes are stored per site
under `arachnid.splat-studio.layout:<site>`, re-clamped against the window that
exists now rather than the one they were chosen on, and double-click removes the
override so the stylesheet default returns. The graph re-fits, debounced, when
the canvas box changes.

**Pipelines** are named graph files — the same JSON as `studio-graph.json`.
`FILE` offers `NEW` (the shipped default graph), `OPEN…`, `SAVE`, `SAVE AS…`
and the last ten opened or saved across every site; the title beside the button
carries `●` while there are unwritten edits. Files live in `<site>/pipelines/`
or, for the app-wide library, under `SPLAT_STUDIO_APP_DIR` (default
`~/Library/Application Support/ARACHNID Splat Studio`), with `recent.json`
beside the library. Names are slugged before they touch the filesystem — a
traversal name becomes an ordinary filename inside `pipelines/`, and a name that
slugs to nothing is refused. Opening a pipeline applies it through
`PUT /api/graph`, so the node normalisation and param migrations run in exactly
one place and a pipeline written by an older build still loads.

API: `GET /api/pipelines` (catalogue + recent), `GET|PUT
/api/pipelines/:scope/:name` where scope is `site` or `library`,
`GET|POST /api/recent`, and `GET /api/graph?defaults=1` for `NEW`.

## GEO panel

A Google-Earth-style view of where the site actually is, in the inspector
under the artifact viewer. `3D | 2D` switches the camera over **one** scene, so
both views read the same tiles, the same track, and the same origin; `EXPAND`
takes the panel over the workspace.

- **3D** — photorealistic tiles as textured geometry (no wireframe or edges
  pass), orbit controls centred on the site.
- **2D** — the same scene from an orthographic camera locked north-up, pan and
  zoom only.
- **Track** — the pose track as a time-gradient polyline (dim at t=0 → armed
  red at the end), a small camera frustum every 12th frame, and a plumb-line
  marker at the ENU origin. Frustums are only drawn where the track carries a
  real orientation; the SRT path gets plain crosses rather than an invented
  heading.
- **Attribution** — the tileset's own copyright string is rendered in the
  panel corner, which Google's terms require. Without tiles the corner credits
  OpenStreetMap in 2D and stays empty in 3D.

### Data

`GET /api/geo/track` merges `meta/geo.json` + `meta/frames.json` for the
current `SPLAT_STUDIO_SITE` into `{name, t, lat, lon, alt, enu, q?}` per frame.

- Altitude is `enu_origin_alt + (baro - baro[0])`. The SRT barometer is
  relative, so this is a height above the site origin, not an AMSL fix.
- When `sparse_geo/images.bin` parses, its refined camera centres win
  (`source: "sparse_geo"`, with camera orientation); otherwise the SRT GPS does
  (`source: "srt"`). The sparse model is ENU-*oriented* but carries its own
  origin, so it is anchored to `enu_origin_llh` by the median GPS offset and
  the fit is reported in `anchor` — a residual over 30 m is refused and the
  track falls back to SRT rather than shipping a silently displaced flight.
  On `dji0014-0829` the anchor is ~145 m east / 26 m north at 3.97 m residual,
  matching that site's recorded `enu_alignment.mean_m` of 3.40.

`GET /api/geo/config` reports `{hasKey, origin, tilesetUrl, attribution}`.

### Tiles key

Set `SPLAT_STUDIO_GOOGLE_TILES_KEY` (or `GOOGLE_MAPS_KEY`). If neither is in
the environment, the same names are read from
`~/Library/Mobile Documents/com~apple~CloudDocs/ARACHNID/secrets/arachnid-secrets.env`
(plain `KEY=VALUE` lines; `SPLAT_STUDIO_SECRETS_FILE` overrides the path). Add
the key to that file as `SPLAT_STUDIO_GOOGLE_TILES_KEY=…` — it is resolved
server-side and handed to the panel at runtime, and **no key is ever written
into a file this repo tracks**.

No key is a supported state, not a failure: the panel keeps the pose track and
falls back to a graticule ground in 3D and the existing OSM raster map in 2D,
with a visible "tiles are off" note. A rejected key does the same and names the
env var.

```bash
SPLAT_STUDIO_GOOGLE_TILES_KEY=… \
SPLAT_STUDIO_SITE=/path/to/site \
npm run start:server
```

`3d-tiles-renderer` and the Draco decoder are served from the local vendor
routes (`/vendor/3d-tiles-renderer/`, `/three-addons/libs/draco/`) — no CDN,
same as three. `npm run vendor:three` refreshes the addon copies.

## Bag decode

`lib/rosbag.mjs` is a rosbag1 v2.0 reader ported from the flight UI's proven
`parseBag()`, with two departures. It uses the **spec's** op codes — 0x02
MessageData, 0x05 Chunk, 0x06 ChunkInfo; the flight UI's table has those slots
swapped and calls the result "librealsense's non-standard flavour", which
misreads a perfectly standard bag. And it never reads the whole file: the topic
list comes off the trailing index, and message bytes are inflated only for the
one chunk holding a frame someone asked to see.

Selecting a `.bag` in FEEDS now shows topics and first frames like an MCAP.
`USE TAKE` still imports the file with a `*.source.json` provenance sidecar.

- `GET /api/bag/index?provider=&id=` — connections, per-topic counts, rates,
  time span, chunk offsets, and which route produced them (`trailing-index` or
  `sequential-walk`).
- `GET /api/bag/frames?provider=&id=&maxWidth=` — one decoded first frame per
  colour / depth / thermal / camera_info topic, base64 on the wire.
- Any provider that honours a byte range works, including S3 presign; a
  provider that cannot refuses by name rather than downloading the capture.
- Compression: `none` and `lz4` in-process, `bz2` through the system `bzip2`.
  Anything else is a visible refusal, not a short topic list.
- Raw frames honour the message's own `step`. librealsense pads rows, and
  reading `width × channels` per row shears the picture instead of failing.
- Classification is by message **type**, not topic name: a librealsense bag
  carries `…/Depth_0/image/metadata` as `diagnostic_msgs/KeyValue`.

Measured on `~/work/xt2-live/dji0014-0829/inputs/scan.bag` (712 MB, 398
chunks, 100 connections): 16 ms to index, 14 ms and 5 inflated chunks for the
first colour + depth + camera_info frames.

## MCAP assembler (`mcap-merge`)

`lib/assembler.mjs` welds a take's separate files into one indexed MCAP on the
fleet channel conventions, so every viewer that plays a scan plays it too.

| topic | schema | encoding |
| --- | --- | --- |
| `/xt2/color`, `/z30/color` | `arachnid.sensor.ColorImage` | cdr, jpeg enum |
| `/color/<n>` | `arachnid.sensor.ColorImage` | cdr — a 3rd+ colour camera |
| `/thermal/image` | `arachnid.sensor.ThermalImage` | json, jpeg payload |
| `/aircraft/telemetry` | `arachnid.meta.Telemetry` | json |
| `/aircraft/pose` | `arachnid.geometry.PoseStamped` | json (SRT GPS) |
| `/arachnid/pose_refined` | `arachnid.geometry.PoseStamped` | json (sparse_geo) |
| `/arachnid/meta/relay_info` | `arachnid.meta.RelayInfo` | json (provenance) |

Node params:

- `videos` — an **ordered list** of `{ path, role, label }`, site-relative.
  `role` is `rgb` | `z30` | `thermal` | `unknown`. This replaced the three
  fixed `color` / `z30` / `thermal` params: three slots are a guess about one
  rig, and a take with a second aircraft plus a Z30 pass plus a thermal clip
  had nowhere to put the fourth file. A saved graph carrying the old keys is
  migrated on load and on save (`lib/param-migrations.mjs` →
  `public/videos.js migrateVideoParams`), and the old keys are dropped so the
  params form cannot show two competing answers.
- `metadata` — the SRT, site-relative. Blank is **discovered**, not invented:
  the bound input whose stem matches the primary video, else the only bound
  SRT, else the clip's own sibling. A param that names a file the disk does
  not have is a refusal.
- `poseSource` — `srt` | `reconstruction` | `both`. `both` emits both pose
  channels.
- `reconstruction` — a poses tree with `sparse_geo/images.bin` +
  `meta/frames.json`; defaults to the site itself when it has one.
- `fps` (4), `thermalFps` (8 — the M256/XT2 imagers run ~8–9 Hz), `maxFrames`,
  `maxWidth` (1280), `ffmpegThreads` (0 = unset, or
  `SPLAT_STUDIO_FFMPEG_THREADS`), `output` (`inputs/assembled.mcap`).

The stage earns `.mcap-merge.done` only after the output is **reopened through
`public/mcap/scan-viewer.js`** — the app's own indexed reader — and the topic
list, per-topic counts, and monotonic log times all check out. It also writes
`inputs/assembled.report.json`.

**Channel naming.** The first `rgb` row keeps `/xt2/color` and the first
`z30` row keeps `/z30/color` — the channels every existing viewer already
reads. Every other colour camera is numbered by its **place in the list**
(`/color/3` for the third row), which is the only stable name a third camera
has, and which means adding a fourth camera never renames the first three.
The thermal row is unchanged on `/thermal/image`. `relay_info` carries a
`camera` field per stream, because a numbered topic on its own does not say
which camera it was.

Refusals, all visible: a pose source that was asked for and is not there
(never a quiet downgrade to the other one), an unreadable video (caught by
ffprobe before a frame is extracted), zero extracted frames, past
`MAX_COLOR_STREAMS` (8 — each stream is a full ffmpeg extraction into its own
staging dir), a non-video input, the same file listed twice, two cameras
claiming one channel, a listed video that is not on disk, and a row nobody
typed (`unknown` is a refusal, not a default — a video that lands on the
wrong topic is worse than one that never lands).

**Time base.** `t0` is the SRT's own recorded wall clock when there is one,
then the container's `creation_time`, then the assembly clock — and which of
the three it was is written into the provenance as `t0_source`. Secondary
streams are offset by their creation stamps when both containers carry one,
and by a **labelled** zero (`assumed-same-start`) when they do not.

*Known ambiguity:* DJI writes local time in the SRT (`2026.08.29 08:01:56`,
no zone) and stamps the container's `creation_time` with a `Z` that is not
reliably UTC — on `DJI_0014` the two differ by exactly the EDT offset. The
assembler treats the SRT string as local, which puts the take at 12:01:56Z.
If the container turns out to be the truthful clock, this is a 4 h shift, and
`t0_source` in the provenance is what makes that recoverable.

**Poses.** SRT poses are ENU metres from the first fix (`x` east, `y` north,
`z` up), carry an identity rotation, and say `orientation_source: "none"` —
no heading is invented. Altitude is relative; the SRT barometer is not an AMSL
height. Refined poses are sparse_geo camera centres and camera→world
quaternions, timestamped from that tree's `meta/frames.json`; an image the
model dropped gets no pose invented for it.

## COMBINE tray

`USE TAKE` binds what the take engine already decided belongs together. The
**COMBINE** tray — the toggle sits next to `USE TAKE` in FEEDS — is the
surface for the other case: deliberately welding feeds that come from
different takes, different providers, or different days.

`lib/take-groups.mjs` names this as the designed escape hatch ("under-merge
is the designed failure mode — the user can multi-select"). Until now there
was nowhere to actually do it.

Five slots: **COLOR 1** (XT2/RGB), **COLOR 2** (Z30/zoom), **THERMAL**,
**POSE** (the SRT, plus `SRT · RECONSTRUCTION · BOTH` chips and a
reconstruction-tree path), and an optional **CAPTURE** (bag/mcap/thermal.bin,
carried in provenance only — mcap-merge does not transcode captures yet).

- Any browsed row from **any** provider tab (LOCAL / GDRIVE / S3 / GCLOUD)
  goes to a slot through its `→` control. Checkboxes plus **FILL SLOTS BY
  ROLE** do a whole multi-selection at once, routed by the take engine's own
  role classification; a second claimant for one slot is a named conflict,
  never a silent overwrite.
- Filling a slot **imports on the spot** (the same `/api/sources/import` path
  `USE TAKE` takes) and probes it: resolution and duration from the container,
  cue count and the recorded wall clock from the take's SRT.
- Each card shows the name, a source badge, the probe line, and where the
  clock came from — `SRT CLOCK` or `MTIME (WEAK)`, because mtime is never
  identity.

### The verdict

The header states what the evidence supports, never more:

| verdict | meaning |
| --- | --- |
| `SAME TAKE` | the grouping engine merged these already, or every strong clock starts inside one 8 s window |
| `OVERLAPPING` | the recorded intervals intersect, but nothing confirms one take |
| `NO OVERLAP` | the intervals are disjoint — shown in armed red, with the gap |
| `CLOCK UNVERIFIED` | fewer than two slots carry a real clock |

`NO OVERLAP` does **not** block assembly. The button becomes `ASSEMBLE
(FORCED)` and the graph records `combine.forced: true` with a timestamp and
the gap, so a later reader knows a human overrode the clock evidence.

### Binding

Filling a slot writes the node's `mcap-merge` params (`videos`, `metadata`,
`poseSource`, `reconstruction`) and a `graph.inputs` row per member, exactly
as `USE TAKE` does — the graph stays the source of truth and the inspector
shows the slots **by name** with badges plus an `OPEN COMBINE` link.

The tray and the node's **ADD VIDEO** list are one model, in both directions:
`videosFromSlots` writes the tray's three video slots into the ordered list,
and `slotsFromVideos` reads a list built on the node back into the slots on
boot (along with the SRT, pose mode and reconstruction). The tray holds five
slots and the list holds N, so when the list is the wider of the two the
inspector names the videos the slot view cannot show rather than pretending
they are not there.

One addition makes cross-take assembly possible at all: the tray stamps every
row it binds, and `params.group`, with an assembly id `cb_<16 hex>` derived
from the member paths. Without it `resolveAssembleInputs` refuses a graph
whose inputs span two takes — which is precisely what a deliberate combine
produces. Each row keeps its **origin** take in `originGroupId` and in its
`*.source.json` sidecar, so the merge never erases where a file came from.

Clearing a slot clears the param **and** drops that `graph.inputs` row.
Leaving the row behind would let the runner rediscover the file by role and
quietly reassemble what the user just removed. A row another slot still holds,
or one `USE TAKE` wrote, is never touched.

### Assembling

**ASSEMBLE** runs the existing `mcap-merge` runner down the same
`/api/dispatch/submit` path as `RUN`, streaming status into the tray. The
rate row (`fps`, `thermalFps`, `maxFrames`, `maxWidth`, `ffmpegThreads`) edits
the same node params. On success the tray renders the reopen-verification
topic table, the output size, and the clock provenance, then previews
`inputs/assembled.mcap` in the feeds scrubber.

Measured end to end through the tray: COLOR 1 = `DJI_0014.mp4` (LOCAL,
3840×2160, 302.1 s), THERMAL = `DJI_0015.mov` (Google Drive, 640×512), POSE =
`DJI_0014.srt` with `BOTH` against the `dji0014-0829` reconstruction, at 2 Hz
with `maxFrames 300` and 2 ffmpeg threads. The two clips are separate takes
to the engine (`tk_7c9187fe02cb` local, `tk_ddfca63daa1a` on Drive) and their
SRT wall clocks agree to 0 ms, so the verdict is `SAME TAKE`. Result:
`inputs/assembled.mcap`, 76 MB, 1451 messages, 19 chunks, 303 s,
`t0_source=srt-recorded-at`.

| topic | schema | count |
| --- | --- | --- |
| `/xt2/color` | `arachnid.sensor.ColorImage` | 300 |
| `/thermal/image` | `arachnid.sensor.ThermalImage` | 300 |
| `/aircraft/pose` | `arachnid.geometry.PoseStamped` | 304 |
| `/aircraft/telemetry` | `arachnid.meta.Telemetry` | 304 |
| `/arachnid/pose_refined` | `arachnid.geometry.PoseStamped` | 242 |
| `/arachnid/calibration` | `arachnid.calibration.CameraSet` | 1 |
| `/arachnid/meta/relay_info` | `arachnid.meta.RelayInfo` | 1 |

Swapping THERMAL for `DJI_0019.mp4` — a flight 961 s later — flips the header
to `NO OVERLAP · color1 and color2 are 961 s apart`, which is the point.

## ADD VIDEO — N videos into one MCAP

The `mcap-merge` inspector carries the ordered `videos` list directly
(`public/video-list.js`). **ADD VIDEO…** opens the input picker in
multi-select; each added row is imported through `/api/sources/import`, typed
by the take engine's own role classification (narrowed to `rgb` / `z30` /
`thermal`, `unknown` when nothing classified it) and probed for its wall
clock the same way a COMBINE slot is.

Each row shows, in place:

- the **channel it will land on**, resolved by the same `colourStreams` the
  assembler uses — so "what will this produce" is answered before a
  five-minute ffmpeg run, not after it;
- a role dropdown, because the engine's guess is a guess and the operator
  overrides it;
- **↑ / ↓ / ×** — order is the channel numbering, so it is editable;
- the **same-take verdict** from `combine.js overlapVerdict`: row 1 carries
  the whole list's verdict and every later row is judged against row 1. A
  take welded out of two flights is allowed; being unable to see that it is,
  is not.

A duplicate path is refused by name rather than added twice, and the list is
capped at `MAX_VIDEOS` (8).

Measured end to end on a scratch site, three real videos plus an SRT, added
through the picker and run from the node context menu at 1 Hz with
`maxFrames 20`:

| row | file | role | channel | frames |
| --- | --- | --- | --- | --- |
| 1 | `DJI_0014.mp4` (3840×2160, 302.1 s) | rgb | `/xt2/color` | 20 |
| 2 | `DJI_0016.mov` (640×512, 475.9 s) | thermal | `/thermal/image` | 20 |
| 3 | `DJI_0019.mp4` (3840×2160, 33.4 s) | rgb | `/color/3` | 20 |

`inputs/assembled.mcap` — 7,047,559 bytes, 2 chunks, 670 messages,
`t0_source=srt-recorded-at`, reopened and verified through the app's own
indexed reader. `/aircraft/pose` and `/aircraft/telemetry` carry 304 each
from `DJI_0014.srt`. Provenance names the camera behind every channel
(`/color/3 → camera color3, file DJI_0019.mp4`).

These are deliberately **three separate recordings**, and the app said so
before the run: row 3's verdict is `NO OVERLAP · #1 DJI_0014.mp4 and #3
DJI_0019.mp4 are 961 s apart — they are not one recording`, and row 2's is
`CLOCK UNVERIFIED` because `DJI_0016.mov` has no SRT. The assembly still
happens — that is the escape hatch — and the alignment offsets in the
provenance (`+1266 s`, `−949436 s`) are the honest consequence.

## Input picker — clicking an input, not typing a path

Every file a stage consumed used to be a path typed into the inspector's
params form. A typo produced a runner refusal three clicks later, and nothing
in the UI said what the legal answers were.

`public/input-picker.js` declares what each path-valued param takes and
offers only candidates that kind can come from:

| kind | params | candidates |
| --- | --- | --- |
| `video` | `video-ingest.input` / `.z30` / `.thermal`, `mcap-merge.videos` | site `inputs/` (with the `graph.inputs` provenance), the take-engine group from the last browsed source, recent choices |
| `srt` | `*.metadata` | the same three, filtered to `.srt` and the `srt`/`metadata` roles |
| `model` | `segment.model` | the model registry, **by id** — never a path; an unprobed or unsupported model says so |
| `poses-site` | `mcap-merge.reconstruction` | trees carrying `sparse_geo/images.bin` — this site and its siblings (`GET /api/sites/poses`, `lib/poses-sites.mjs`) |

Anything else (`output`, `fps`, `configFile`) stays a typed field: `output` is
a destination the operator names, not a file that exists.

- A path param renders as a **named chip** with a CHANGE button, and a node's
  **input port** opens the picker for its slots. A stage that only consumes
  upstream artifacts has no slots and its port stays inert rather than opening
  a modal with nothing in it.
- **CHOOSE FILE…** falls back to the same native picker bridge FEEDS uses
  (`window.splatStudio.pickSources` / `pickModels`), or to an upload in a
  plain browser.
- Choosing writes the param **and** the `graph.inputs` row on exactly the
  contract `USE TAKE` and COMBINE write, importing through
  `/api/sources/import` when the file is outside the site — so a picked file
  is indistinguishable downstream from one the take engine bound.
- Recent choices are remembered per site and per kind, and a remembered path
  that is no longer in `graph.inputs` re-imports instead of binding a path the
  runner would only refuse later.

## Node context menu

Right-click a canvas node (or a stage in the list) for the actions that used
to exist only in the inspector, and only for the one node it was showing.
`openNodeMenu(nodeId, x, y)` in `public/context-menu.js` is the export any
other stage surface can call.

| action | what it does |
| --- | --- |
| SETTINGS / TWEAK… | select the node and focus its params form |
| RUN | this stage |
| RUN FROM HERE | this stage and everything downstream, in dependency order, stopping at the first failure rather than running the rest against an output that was never produced |
| CLEAR OUTPUTS… | see below |
| OPEN OUTPUTS | the inspector's OUTPUT tab |
| CHOOSE MODEL… | `segment` only — the picker in model mode |

Every entry is always present; one that cannot act is disabled and says why
(`viewer has no runner`, `nothing downstream of this stage`, `a job for this
stage is already running`). Escape and a click outside dismiss it, arrows move
through it, and it is clamped inside the viewport.

### CLEAR OUTPUTS — the safety list

Re-running is only honest if the artifacts **and** the `.done` marker go
together: leaving the marker makes the app claim a result the new run has not
produced yet, and leaving the old artifacts lets a half-failed re-run be read
as the new one.

What may be deleted is an **explicit per-stage table** in
`lib/clear-outputs.mjs`, deliberately *not* the stage's
`ARTIFACT_BINDINGS.post` globs — those are a display contract and are loose on
purpose (`viewer.post` is `**/*.ply`, which would sweep the whole site;
`mcap-merge.post` ends in `inputs/*.mcap`, which would eat an imported
capture). Two further fences hold whatever a table says: `inputs/` is never
clearable apart from the two files `mcap-merge` itself writes there
(`assembled.mcap`, `assembled.report.json`), and a path that escapes the site
or names `studio-graph.json` is refused.

`GET /api/outputs/clear?nodeId=` returns the plan, so the confirm names every
delete, every **keep** (`db.db` — the COLMAP feature database a re-run reuses
rather than re-extracting) and every refusal *before* anything goes. `POST`
re-derives the plan from disk, so a doctored body cannot widen it, and refuses
while a job for that stage is running. `viewer` writes nothing of its own and
has no plan at all.

## Depth and mesh (real tools)

Both stages spawn tools that live outside this repo and are read-only to it.
Neither writes a `.done` the tool did not earn: the artifacts are validated
first, and a refusal is the stage's visible failure.

**depth** runs `depth_export.py` (VGGT-1B → per-frame 16-bit-mm `depth/`,
8-bit `conf/`, and a robust metric affine `(a, b)` fitted against `sparse/0`).
It stages into `<site>/.depth-staging` and only then installs, because the
tool's `meta/frames.json` merge emits `{"frames": […]}` alone — writing it
straight into the site would drop the ingest manifest's top-level keys. The
install merges per-frame `a` / `b` / `depth_fit` forward, records the tool's
own `pose_source` as `depth_source`, and leaves the SRT provenance in place.
Validation: non-empty `depth/` + `conf/` PNGs (real PNG signature) and at
least one frame carrying a finite `(a, b)`. Exit 2 (no torch, no vggt) surfaces
verbatim.

```bash
SPLAT_STUDIO_DEPTH_TOOL=…/orin-drone/splatstudio/tools/depth_export.py \
SPLAT_STUDIO_DEPTH_PYTHON=~/.venvs/vggt312a/bin/python \
VGGT_REPO=~/dev/vggt-repo \
npm start
```

- `SPLAT_STUDIO_DEPTH_TOOL` — default
  `/Users/ben/work/splatstudio-build/orin-drone/splatstudio/tools/depth_export.py`.
- `SPLAT_STUDIO_DEPTH_PYTHON` — default `~/.venvs/vggt312a/bin/python`
  (torch 2.13 + MPS). Any interpreter without torch makes the tool refuse.
- `VGGT_REPO` — passed through to the child; defaults to `~/dev/vggt-repo`
  when that exists. The tool's own relative lookup does not find a checkout
  from the splatstudio tree, so this is effectively required.
- `SPLAT_STUDIO_DEPTH_TOOL_REMOTE` / `SPLAT_STUDIO_DEPTH_PYTHON_REMOTE` —
  the same two for the 2080 / L4 / Hostinger route (remote python defaults to
  `python3`). The host runs the tool; the artifacts rsync back and are
  validated and installed **locally**, so the `.done` is still earned here.
- Node params: `stride`, `maxFrames`, `confPct`, `model` (the tool's
  `SUPPORTED_MODELS` is `("vggt",)` — it loads `facebook/VGGT-1B` itself).

**mesh** runs a TSDF mesher into `<site>/mesh/mesh.ply`:
`splat_tsdf_mesh.py` when a trained splat PLY exists (TSDF over the poses
tree's `depth/`, gated by `conf/`), or `tsdf_fuse.py` as the depth-only fuse
over a bound scan `.mcap`. Both need Open3D, which **cannot import on this
Mac** — that refusal is the honest local result, and the remote dispatch path
is the real route. Validation: `mesh.ply` exists, is non-empty, starts with
the PLY magic, and does not declare zero vertices.

- `SPLAT_STUDIO_MESH_TOOL` — overrides the choice; the mode is read off the
  basename (`tsdf_fuse*` → depth-only fuse, anything else → splat + poses).
- `SPLAT_STUDIO_MESH_PYTHON` — default `python3`; needs Open3D.
- `SPLAT_STUDIO_MESH_TOOL_REMOTE` / `SPLAT_STUDIO_MESH_PYTHON_REMOTE` — the
  GPU-host paths for the rsync route.
- Node params: `voxel`, `depthMode` (`median` | `expected`), `orbitViews`,
  `minConfidence`, `maxDepth`, `mcap`; `method: "preview"` (or
  `preview: true`) keeps the old decimated splat reducer instead.

Post artifacts bind straight from disk — `depth/*.png`, `conf/*.png`,
`meta/frames.json`, `meta/depth-audit.json` on the depth node; `mesh/mesh.ply`
(ahead of any `preview.ply`), `mesh/mesh.meta.json`, `mesh/audit.json` on the
mesh node.

Emit config only:

```bash
node scripts/emit_lichtfeld_config.mjs /path/to/site --iters 30000 --strategy mrnf
```

## Models and segment (real inference)

"Where do I add a model?" has an answer: the **MODELS** button in the top bar,
next to FEEDS. The panel lists every `.pt` / `.onnx` / `.mlpackage` across three
roots and hands one to the `segment` node.

| root | where | writable |
| --- | --- | --- |
| `local` | `~/Library/Application Support/arachnid-splat-studio-app/models` | imports land here |
| `gdrive` | the synced Drive `Models/` folder | read-only |
| `site` | `<site>/models/` | read-only |

A model id is `<root>/<relative path>` — `gdrive/CrackSeg-YoloV8n-best.pt` —
so it is readable, stable, and resolvable without consulting a cache. That id
is what `segment`'s `model` param holds.

### Probes — no fabricated cards

Enumeration is filesystem-only and never spawns anything: a model shows its
**cached** probe or reads as `UNPROBED`. **PROBE** runs `tools/model_probe.py`
out of process (a `.pt` is a pickle; only that interpreter unpickles one) and
caches the result in `models/registry.json`, keyed by size + mtime, so a
changed file re-probes. Four states, no fifth:

- **drivable** — an ultralytics checkpoint whose task is `segment`
- **UNSUPPORTED** — read fine, cannot be driven, with the probe's own reason
- **PROBE FAILED** — could not be read at all, with the interpreter's error
- **UNPROBED** — never loaded, and shown as exactly that

Measured against the three real Drive models:

| file | probe |
| --- | --- |
| `CrackSeg-YoloV8n-best.pt` | ultralytics · `segment` · 1 class `crack` · imgsz 640 |
| `best-081926.pt` | ultralytics · `segment` · 11 classes (rivet, liquid, screws, oil, …) · imgsz 768 |
| `RustSeg-SegFormer-b2.pt` | **unsupported** — SegFormer semantic-segmentation weights; needs a transformers runner. Its own `id2label` (`background`, `rust`), `num_classes`, and `nvidia/mit-b2` are still reported, read from the checkpoint rather than guessed. |

**IMPORT** copies a model into the local registry with a `*.model.json`
sidecar carrying the source path, source id, sha256, and the probe taken at
import. The probe runs against the **installed** file, not the `.part` it was
staged as — ultralytics dispatches on the file suffix, so probing `…​.pt.part`
would file a false "unknown format" against a good checkpoint. **CHOOSE FILE**
imports from anywhere through the Electron picker (the renderer never names a
path: main authorizes the file and returns a short-lived token, the same shape
the capture picker uses).

**USE FOR SEGMENT** sets the segment node's `model` param and saves the graph.
It is disabled for anything the probe has not cleared.

### The segment stage

`lib/segment.mjs` spawns `tools/segment_run.py` over `<site>/images/*` and
writes, under `<site>/seg/`:

```
masks/%04d.png     mono8 confidence mask (per-pixel max instance confidence, 0 = nothing)
overlay/%04d.jpg   the source frame with the mask washed on + per-instance box and label
summary.json       per-frame instances / pixel fraction / max conf / ms, plus totals
audit.json         model id, probe, interpreter, argv, totals
```

Node params: `model`, `conf`, `stride`, `tile` (0 = whole frame), `imgsz`
(0 = the model's own), `maxFrames`.

`.segment.done` is earned, not assumed. The runner validates first — masks and
overlays both count equal to the frames `summary.json` claims, every path in
the summary exists and is non-empty, and the first mask really is a PNG — and
throws otherwise. Refusals, all visible and none of them a completed stage:

- no model bound, or a model id that escapes / is not on disk
- a model whose probe says it cannot be driven (checked **before** anything spawns)
- no `images/` frames — run video-ingest first
- no torch / ultralytics in the interpreter (the tool's own `segment_run.py: …` line surfaces verbatim)
- a stale `seg/` from an earlier run is cleared first, so it cannot pad the count

`where=l4` / `2080` still refuse honestly — modelaseg is not wired yet.

The inspector's POST strip is `seg/overlay/*.jpg` and its PRE strip is the
source frames, **both taken from `summary.json`**: at any stride > 1 a
scrubber built from `images/*` against `seg/overlay/*` would silently
misalign. Under the scrubber is that frame's own readout (instances, pixel
share, max confidence, ms, per-class counts) and the run's totals; the MODEL
section above PARAMETERS shows the bound model's card, the interpreter the
stage would actually use, and the last run's numbers.

### Env

```bash
SPLAT_STUDIO_MODELS_ROOT=…      # the Drive Models folder
SPLAT_STUDIO_MODELS_LOCAL=…     # the local registry
SPLAT_STUDIO_SEGMENT_PYTHON=…   # default ~/.venvs/crackseg/bin/python (ultralytics 8.4 + torch/MPS)
SPLAT_STUDIO_SEGMENT_TOOL=…     # default app/tools/segment_run.py
SPLAT_STUDIO_MODEL_PROBE_PYTHON=…  # defaults to the segment interpreter
SPLAT_STUDIO_MODEL_PROBE_TOOL=…    # default app/tools/model_probe.py
```

`SPLAT_STUDIO_MODELS_ROOT` is unset by default and **derived**: the Drive root
is often pointed at a captures folder, so `Models` is looked for beside it,
then under it, then under the default Drive mount. A root that is nowhere
reports `exists: false` rather than being invented.

### Measured

Real run, `dji0014-0829` (242 ingested frames, 1920×1080), CrackSeg weights,
stride 24 → 11 frames, conf 0.15, MPS:

- 11 instances of `crack` across 4 of 11 frames, max confidence 0.90,
  mean 0.51% of pixels, peak 2.60%
- 7.2 s total. First frame 5.27 s (model load), then 78–650 ms per frame;
  frames with no detections settle at ~80 ms
- Those detections are on warehouse roofs, at a threshold of 0.15, from a
  model trained on close-range crack imagery. The plumbing is real; treat the
  low-confidence aerial hits as what they are.

```bash
SPLAT_STUDIO_SITE=/path/to/site \
SPLAT_STUDIO_MODELS_ROOT="…/My Drive/Models" \
SPLAT_STUDIO_SEGMENT_PYTHON=~/.venvs/crackseg/bin/python \
npm run start:server
```

`tools/test_segment_run.py` covers the pure parts — argv, frame selection,
tile geometry, totals, checkpoint classification — and needs no torch:

```bash
python3 tools/test_segment_run.py
```

## Layout

```
app/
  electron-main.mjs       # secure BrowserWindow + local backend lifecycle
  preload.cjs             # native MCAP file picker bridge
  server.mjs
  lib/runners.mjs         # stages + SSH/rsync + LichtFeld emit + depth/mesh tool spawns
  lib/output.mjs          # per-stage OUTPUT records: gates, artifacts, jobs, timings
  lib/png-gray.mjs        # 8/16-bit grayscale PNG reader — measured depth validity
  lib/models.mjs          # model registry: roots, enumeration, probe cache, import provenance
  lib/segment.mjs         # segment stage: spawn, progress, artifact validation
  lib/sources.mjs         # Local, Drive, S3, and GCS providers
  lib/geo-track.mjs       # /api/geo/track merge + sparse anchor + tiles-key resolution
  lib/colmap-bin.mjs      # minimal images.bin reader (ported from the poses/ contract)
  lib/rosbag.mjs          # rosbag1 index + lazy chunk decode + first-frame previews
  lib/assembler.mjs       # multi-input MCAP writer + reopen verification
  tools/model_probe.py    # load one weights file, report what it actually is
  tools/segment_run.py    # ultralytics segmentation over images/ → seg/
  tools/test_segment_run.py
  scripts/emit_lichtfeld_config.mjs
  scripts/vendor_mcap_reader.mjs
  graph/default-graph.json
  dispatch/targets.json
  public/                 # node editor, feed UI, indexed MCAP and Three.js viewers
  public/models-panel.js  # MODELS drawer + model-cards.js / segment-summary.js pure parts
  public/geo-frame.js     # WGS84/ECEF/ENU math + tile magic-byte sniffing (shared with lib/)
  public/geo-view.js      # GEO panel: tiles, 3D/2D cameras, track, attribution
  public/combine.js       # COMBINE tray: slots, clock verdict, bind + assemble
  public/videos.js        # the mcap-merge videos list: roles, channel naming, migration (pure)
  public/video-list.js    # ADD VIDEO surface: rows, roles, order, per-row verdict
  public/input-picker.js  # input picker modal: param specs + candidate resolution (pure) + UI
  public/context-menu.js  # node menu: item model, downstream order, clamping (pure) + UI
  lib/clear-outputs.mjs   # CLEAR OUTPUTS per-stage table + safety fences
  lib/poses-sites.mjs     # reconstruction trees the `reconstruction` param may name
  public/output-report.js # shared formatting + the RUN REPORT markdown (pure)
  public/output-view.js   # OUTPUT tab + RUN REPORT overlay
  public/inspector-ux.js  # feeds-drawer default + stage click resolution (pure)
  public/bottom-bar.js    # bottom stage bar + pipelineOrder (pure)
  public/status.js        # the status → tone/label vocabulary + poll cadence (pure)
  public/splitters.js     # pane sizes: clamp, per-site persistence, drag handles
  public/file-menu.js     # FILE: new / open / save / save as / recent
  lib/pipelines.mjs       # named pipeline files, slugged paths, recent rotation
  test/                   # generated MCAP fixture + provider/reader tests
  server.test.mjs         # backend, local assets, source APIs, graph persistence
```

## Next

1. ~~Wire VGGT / NSL depth + `tsdf_fuse` mesh for real post artifacts~~ — **done**
   for the spawn/validate/bind contract (see *Depth and mesh* above). Still
   unproven end-to-end against real data: the depth path has not been run
   against a real site on this Mac, and no mesh has been produced anywhere
   because Open3D does not import locally. Next real check is a strided depth
   run plus one remote mesh on the L4.
2. Teach `splat_all_v2` a first-class `train` stage (replace `brush`) in arachnid-ops
3. ~~Segment node → real model + MODELS registry~~ — **done** on the Mac
   (see *Models and segment* above), proven end to end on `dji0014-0829`.
   Still open: modelaseg on the L4 for the `where=l4` route, a transformers
   runner so the SegFormer rust weights stop reading as unsupported, tiled
   inference is implemented but unmeasured against a whole-frame pass, and
   back-training UI.
4. Bag decode is first-frame only. A `.bag` cannot be scrubbed in FEEDS the
   way an indexed MCAP can — the per-chunk timeline exists in `indexBag()` but
   nothing reads it yet. Wire `decodeFeedFrame` to it for a real bag timeline.
5. Settle the DJI clock question above against a take with a known wall time,
   then stop hedging in the provenance.
6. The assembler has no `camera_info` channel. Emitting one would mean
   inventing intrinsics for a clip that carries none; the honest fix is to
   read them from the poses tree's `sparse_geo/cameras.bin` when
   `poseSource` includes `reconstruction`.
7. The `thermal` stage now refuses (no `.thermal.done`, no empty `thermal/`) until a
   thermal-appearance producer is wired — the v0 paint step in
   `docs/30-pipeline/thermal-ride-along.md` over `inputs/assembled.mcap`'s
   `/thermal/image` and a trained splat. Remote dispatch likewise refuses for any node
   without a real remote runner instead of writing a `.done` nothing earned.
8. Saved graphs are migrated on load (`lib/param-migrations.mjs`): legacy `segment`
   params `modelVersion` (dropped) / `tileSize` (→ `tile`) no longer linger in the form.
