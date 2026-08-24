# ARACHNID Splat Studio — app shell

Standalone local studio per `HANDOFF.md` §4:

- **Mac UI** — pipeline node graph, params, `where` toggle
- **Runners** — local ffmpeg ingest, LichtFeld config emit + train CLI, depth/mesh scaffolds
- **Dispatch** — one submit/sync contract; `2080` / `l4` use SSH + rsync when host env is set
- **Viewer** — PLY + THERMAL (`window.__arachnidSetThermal`); pre/post artifact bindings from disk
- Node state derived from `.<stage>.done` + artifacts

Not arachnid-flight / FLOW / `:8797` `/api/studio/*`. See root `CONTRACT.md`.

## Run

```bash
cd app
npm start
# http://127.0.0.1:8787
```

```bash
SPLAT_STUDIO_SITE=/path/to/site \
SPLAT_STUDIO_2080_HOST=user@2080-box \
SPLAT_STUDIO_L4_HOST=user@34.47.6.187 \
LICHTFELD_BIN=/path/to/lichtfeld-studio \
SPLAT_STUDIO_DRY_RUN=0 \
npm start
```

- Without `LICHTFELD_BIN` on PATH, **train** emits `lichtfeld-train.json` + CLI line and marks `.train.done` (Mac probe / dry path).
- Set `SPLAT_STUDIO_USE_SPLAT_ALL=1` to shell `splat_all_v2.sh --redo frames|colmap|geo` for poses/georef/ingest (uses hardcoded flight table in that script — site name must match).
- Remote: rsync site → host → run → rsync back (same code path for 2080 and L4).

Emit config only:

```bash
node scripts/emit_lichtfeld_config.mjs /path/to/site --iters 30000 --strategy mrnf
```

## Layout

```
app/
  server.mjs
  lib/runners.mjs         # stages + SSH/rsync + LichtFeld emit
  scripts/emit_lichtfeld_config.mjs
  graph/default-graph.json
  dispatch/targets.json
  public/                 # UI + Three.js viewer
  jobs/                   # per-job logs
```

## Next

1. Wire VGGT / NSL depth + `tsdf_fuse` mesh for real post artifacts
2. Teach `splat_all_v2` a first-class `train` stage (replace `brush`) in arachnid-ops
3. Segment node → modelaseg on L4 + back-training UI
