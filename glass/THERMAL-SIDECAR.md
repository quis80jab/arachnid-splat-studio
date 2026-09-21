# Thermal sidecar (`thermal.bin`, ATH1) as a Studio topic

The rig (Jetson Orin capture node, AMPBANK M256 LWIR camera) uploads a
`thermal.bin` next to `scan.bag`. This note documents the file format from
evidence, how Studio attaches it to a cached rosbag, and what the synthetic
`/thermal/image` topic honestly is. Everything below was checked on
2026-09-21 against the two real files named in the evidence section.

## Format: ATH1

```
magic   4 bytes   "ATH1"
record  repeated  [f64 LE t_ms][u32 LE len][len bytes of JPEG]
```

- `t_ms` is the capture host's epoch clock in milliseconds (`time.time()*1000`,
  Python `float`). It is the same host clock the bag and `imu.jsonl` use.
- `len` is the JPEG byte count. The JPEG is the camera feed's hardware-encoded
  frame (v4l2 YUYV 256×386, cropped to 256×192, Jetson `nvjpegenc`).
- Records are appended at ~4 fps (writer sleeps 250 ms). A recording killed
  mid-write can end with a truncated final record; that record is dropped and
  reported, never repaired.
- **There is no radiometric data.** The JPEG carries the camera's 8-bit AGC
  (white-hot) intensity; the JPEG has 3 components whose chroma is exactly zero.
  No temperature, scale, offset or emissivity exists anywhere in the file.
- The `extract_frames.py` comment "16-byte header" is the 4-byte magic plus the
  first 12-byte record header; the writer and every parser use a 4-byte magic.

Studio therefore does **not** expose `mono16` frames. Fabricating a
radiometric scale for AGC JPEGs would be false. The topic is a JPEG image
topic, previewed with a documented false-colour stretch, and every message and
report says `radiometric: false`.

### Evidence

Writer (read on the Orin itself, read-only over SSH, and identical in the
Development checkout `orin-drone/capture-node/capture_node.py`):

```python
f.write(b"ATH1")
...
f.write(struct.pack("<dI", time.time() * 1000.0, len(jb)))
f.write(jb)
```

Canonical readers that agree: `orin-drone/capture-node/tools/ath1.py`
(`iter_ath1`), `model-playground/scripts/bagfs_ws.py` (`_carve_thermal`) and
this repository's `app/public/ath1.js` (`parseAth1Prefix`). The drone fold
`tools/bag_to_mcap.py` writes the frames to MCAP as `/thermal/image` with
schema `arachnid.sensor.ThermalImage` (JSON, `encoding: "jpeg"`), which Studio
reuses verbatim for woven output.

Real files (fetched read-only through the S3 presign broker, walked with the
independent script in this branch's test writer logic):

| file | bytes | records | walk consumed | JPEG | span | Δt min / median / max |
| --- | --- | --- | --- | --- | --- | --- |
| `rig-orin-01/orin-2026-06-13T00-24-52Z/thermal.bin` | 647,290 | 51 | 647,290 (0 left) | 256×192, 3 comp, all SOI/EOI framed | 2026-06-13T00:24:54.271Z → 00:25:06.846Z (12.575 s) | 250.2 / 250.4 / 294.4 ms |
| `rig-orin-01/orin-2026-06-16T15-06-11Z/thermal.bin` | 250,429 | 54 | 250,429 (0 left) | 256×192, 3 comp, all SOI/EOI framed | 2026-06-16T15:06:13.304Z → 15:06:26.614Z (13.310 s) | 250.2 / 250.3 / 270.8 ms |

Both files: timestamps strictly increasing, first stamp ≈ 2 s after the scan
folder's start time, decoded frames have chroma 0 (pure grayscale), luma range
0–255 and 1–98 respectively for the sampled frames. Frame count × mean frame
bytes matches the file size exactly, so nothing else is in the container.

## Attachment

- **Import.** Importing an S3 `*.bag` through the async import route also
  fetches `<site>/<scan>/thermal.bin` into the same cached input directory as
  `thermal.bin`, validates it, and writes `thermal.bin.source.json`
  (provider, sourceId, importedAt, bytes, sha256, frames, first/last ns,
  truncated-tail report). A missing or invalid sidecar is logged and never
  fails the bag import. The catalog entry gets `thermal: {relativePath, bytes,
  sha256, frames}`.
- **Existing cached bags.** Attaching is an **explicit action**, not automatic
  on open (opening a recording must not download from S3). The bag's source
  node shows `thermal.bin · not attached · available from S3` and an
  **Attach thermal.bin** button (`POST /api/bag/thermal/attach {id}`); on
  success the recording is reopened so the topic node appears.
  `GET /api/bag/thermal?id=` reports the state.
- Discovery is by sibling file: `<dir>/thermal.bin`, then `<stem>.thermal.bin`.
  Files that fail validation are refused with a reason and, on attach, removed.

## Topic

`/api/bag/index` appends one synthetic channel when a sidecar is attached:

```
{id: 1000000 (first free id ≥ 1e6), topic: "/thermal/image",
 schemaId: <new>, messageEncoding: "ath1", thermal: true}
schema {name: "arachnid.sensor.ThermalImage"}
timeline entries {t: "<exact ns>", chunk: -1, off: <byte offset>, ordinal: i}
```

and an `index.thermal` summary (frames, width/height, first/last ns, span,
alignment, format facts, sidecar hash + provenance, truncated tail).

`/api/bag/message?channel=<id>&index=i` returns

```
{timeMs, timeNs, decoded: {type: "arachnid.sensor.ThermalImage", encoding: "jpeg",
  compressed: true, width, height, data: <base64 JPEG>,
  thermal: {radiometric: false, source, sensor, pixels, temperature: "unavailable …",
            clock: "host epoch milliseconds …", tMs, frame, frames, sidecarSha256}}}
```

The browser treats it as any image topic (`topicIsVisual`, NN＋ button,
`rgbInput`). PRE decodes the JPEG, takes luma (chroma is zero), stretches the
frame's min…max through the inferno palette (`thermal-preview.js`) and captions
`256 × 192 · thermal · not radiometric · JPEG AGC 8-bit · intensity a–b (mean m)
· false colour inferno display a–b`. `preview-pixels.js` is untouched because
the sidecar never carries raw `mono16` pixels.

### Time base

`ns = floor(t_ms)·10⁶ + round(frac(t_ms)·10⁶)` (integer and fractional parts
converted separately so nothing leaves the f64 safe range; f64 resolution at
1.78e12 ms is ≈0.24 µs). The sidecar's stamps are absolute host epoch, so they
are used **as recorded**; nothing is anchored or re-stamped. `index.thermal.
alignment` reports the relation to the bag's record times:

- `mode: "epoch"` — both clocks are epoch; `offsetStartSec`, `overlapSec`,
  `overlaps` say how they relate.
- `mode: "epoch-via-header-stamps"` — the bag's record times are relative
  (librealsense `rs_record` bags start near 0) but its image messages carry
  host-epoch `std_msgs/Header` stamps, read from the first and last message of
  the first image channel (two bounded chunk reads, cached per bag signature).
  The report gives `headerStamps` (topic, first/last epoch ns, matching record
  ns, `recordToEpochOffsetNs`), `thermalStartVsFirstFrameSec` and the overlap
  in the shared epoch clock. Timelines still carry their recorded clocks: the
  shared playhead in Flow spans both, so scrub the thermal topic by frame.
  Real data (`orin-2026-06-16T15-06-11Z/scan-mobile.bag`): record times
  0.000–12.889 s, depth header stamps 15:06:13.989–15:06:26.292 Z, thermal
  15:06:13.305–15:06:26.615 Z → overlap 12.30 s, thermal starts 0.68 s before
  the first depth frame. Nothing is re-stamped; a follow-up could offer an
  explicit, labelled display anchor using `recordToEpochOffsetNs`.
- `mode: "disjoint-clocks"` — the bag's record times are not an epoch clock
  and no epoch header stamps exist. The thermal stamps are still the recorded
  epoch values; the UI note says so. No synthetic anchoring is performed.

## NN input

`openModelRecording` exposes the topic for rosbag captures. Each frame yields
the exact clock (`logTime = publishTime = ns`, `sequence = ordinal`) and
`sourcePayloadSha256` of the JPEG. The service decodes the JPEG through the
existing ffmpeg path into an 8-bit RGB PNG (grayscale content, no rescale, no
colormap) so YOLO/SegFormer/ONNX and the RF-DETR adapter see ordinary images.
The job `result.thermal` records the mapping:

```
{frames, source: "ATH1 thermal sidecar (thermal.bin)", sensor, encoding,
 decode: "JPEG → 8-bit RGB PNG via ffmpeg (grayscale content, no rescale, no colormap)",
 range: {lo: 0, hi: 255, units: "8-bit AGC intensity as encoded"}, colormap: "none",
 radiometric: false, temperature: "unavailable …", clock, sidecarSha256: [...]}
```

`inputs.json` carries the same facts per frame.

## Weave

The collector accepts rosbag recordings. At weave time the server stages the
selected bag topics into an indexed MCAP (`outputs/<job>/staged-<id>.mcap`,
`stageBagForWeave`), then the unchanged `weaveTopics` merges it:

- ROS topics: schema `{name: <ros type>, encoding: "ros1msg", data: <message
  definition from the bag CONNECTION record>}`, channel `messageEncoding:
  "ros1"`, payload bytes copied unchanged; rosbag record time → `logTime`,
  `std_msgs/Header.stamp` → `publishTime`, `Header.seq` → `sequence` for
  header-bearing types.
- `/thermal/image`: the canonical drone schema `arachnid.sensor.ThermalImage`
  (jsonschema) with `{timestamp_ns: <exact integer digits>, frame_id:
  "thermal", width, height, encoding: "jpeg", data: <base64 JPEG>}`,
  `logTime = publishTime = ns`. Channel metadata carries `radiometric=false`,
  the sidecar sha256 and the alignment report.

The woven MCAP reopens in Studio: the thermal channel previews through the
JSON/jpeg path, ros1 image channels through `decodeRos1Preview`
(`review-data.js`). Model-node *replacement* of a rosbag source topic is still
refused (pre-existing rule); adding model output as a separate topic works.

## Limits and refusals

- Sidecar > 512 MiB, a frame > 4 MiB, > 2,000,000 frames: refused.
- Wrong magic, non-JPEG record, unparsable JPEG header, mixed frame geometry,
  backwards timestamps, timestamps outside 2001–2286 epoch: refused with the
  record number. Only a truncated final record is tolerated (and reported).
- Temperature values are never derived. Users who need radiometry need a
  different capture path (raw 16-bit rows of the M256, which the node crops).

## Tests

`thermal-sidecar.test.mjs` (independent writer; parse/validate/refuse,
index/message via `BagSource`, model-node extension, service PNG export +
report, staging + weave round-trip read back with `@mcap/core`, attach with a
fake registry) and `thermal-preview.test.mjs` (luma, stats, false colour,
caption, node note). Real-data verification: see the branch report.
