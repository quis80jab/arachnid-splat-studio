# ARACHNID Splat Studio — Electron app

Standalone macOS studio per `HANDOFF.md` §4:

- **FlowForge editor** — draggable nodes, pan/zoom, port wiring, edit/operate modes
- **Mac UI** — per-node params, `where` target, explicit graph save
- **Runners** — local ffmpeg ingest, LichtFeld config emit + train CLI, real VGGT depth + TSDF mesh spawns
- **Dispatch** — one submit/sync contract; `2080` / `l4` use SSH + rsync when host env is set
- **Viewer** — PLY + THERMAL (`window.__arachnidSetThermal`); pre/post artifact bindings from disk
- **GEO panel** — full-colour Google Photorealistic 3D Tiles + a north-locked 2D top-down of the same scene, with the site's pose track over both
- **Capture feeds** — hierarchical Local, synced Google Drive, S3-presign, and `gcloud` source adapters. S3 lists ingestible takes (mcap / video / srt) instead of every scan artifact. Selecting a video auto-fetches the same-take thermal, Z30, XT2 color, and SRT pose so you can hand-weave MCAPs with the camera model visible.
- Node state derived from `.<stage>.done` + artifacts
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

## Layout

```
app/
  electron-main.mjs       # secure BrowserWindow + local backend lifecycle
  preload.cjs             # native MCAP file picker bridge
  server.mjs
  lib/runners.mjs         # stages + SSH/rsync + LichtFeld emit + depth/mesh tool spawns
  lib/sources.mjs         # Local, Drive, S3, and GCS providers
  lib/geo-track.mjs       # /api/geo/track merge + sparse anchor + tiles-key resolution
  lib/colmap-bin.mjs      # minimal images.bin reader (ported from the poses/ contract)
  scripts/emit_lichtfeld_config.mjs
  scripts/vendor_mcap_reader.mjs
  graph/default-graph.json
  dispatch/targets.json
  public/                 # node editor, feed UI, indexed MCAP and Three.js viewers
  public/geo-frame.js     # WGS84/ECEF/ENU math + tile magic-byte sniffing (shared with lib/)
  public/geo-view.js      # GEO panel: tiles, 3D/2D cameras, track, attribution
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
3. Segment node → modelaseg on L4 + back-training UI
