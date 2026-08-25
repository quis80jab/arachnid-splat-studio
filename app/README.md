# ARACHNID Splat Studio — Electron app

Standalone macOS studio per `HANDOFF.md` §4:

- **FlowForge editor** — draggable nodes, pan/zoom, port wiring, edit/operate modes
- **Mac UI** — per-node params, `where` target, explicit graph save
- **Runners** — local ffmpeg ingest, LichtFeld config emit + train CLI, depth/mesh scaffolds
- **Dispatch** — one submit/sync contract; `2080` / `l4` use SSH + rsync when host env is set
- **Viewer** — PLY + THERMAL (`window.__arachnidSetThermal`); pre/post artifact bindings from disk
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
  lib/runners.mjs         # stages + SSH/rsync + LichtFeld emit
  lib/sources.mjs         # Local, Drive, S3, and GCS providers
  scripts/emit_lichtfeld_config.mjs
  scripts/vendor_mcap_reader.mjs
  graph/default-graph.json
  dispatch/targets.json
  public/                 # node editor, feed UI, indexed MCAP and Three.js viewers
  test/                   # generated MCAP fixture + provider/reader tests
  server.test.mjs         # backend, local assets, source APIs, graph persistence
```

## Next

1. Wire VGGT / NSL depth + `tsdf_fuse` mesh for real post artifacts
2. Teach `splat_all_v2` a first-class `train` stage (replace `brush`) in arachnid-ops
3. Segment node → modelaseg on L4 + back-training UI
