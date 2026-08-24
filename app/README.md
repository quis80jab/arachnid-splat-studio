# ARACHNID Splat Studio — app shell (MVP)

Standalone Mac-local shell for the pipeline in `HANDOFF.md` / `CONTRACT.md`.

**This is not arachnid-flight.** Operator surface = node graph + stripped PLY/splat
viewer + THERMAL appearance toggle. No maps, FLOW rail, bags/S3, or `/api/studio/*`.

## Run

```bash
cd app
npm start
# → http://127.0.0.1:8787
```

Optional:

```bash
SPLAT_STUDIO_PORT=8787 \
SPLAT_STUDIO_SITE=/path/to/site \
SPLAT_STUDIO_2080_HOST=user@2080-box \
SPLAT_STUDIO_L4_HOST=user@34.47.6.187 \
npm start
```

`SPLAT_STUDIO_SITE` defaults to `../samples` (repo `samples/`). Drop `.ply` / `.spz`
there to appear in the artifact picker. Node status is derived from `.<stage>.done`
flags and artifact presence (disk-derived, not stored).

## What's in this MVP

| Piece | Status |
|-------|--------|
| App shell + local file host (`:8787`) | done |
| Pipeline graph from HANDOFF (ingest → poses → … → viewer) | done |
| Per-node `where`: mac \| 2080 \| l4 \| mac→2080 | done (UI + stub) |
| Dispatch submit/sync (one contract for remote targets) | stub |
| Stripped Three.js PLY viewer + `__arachnidSetThermal` | done |
| Real LichtFeld / splat_all_v2 / SSH artifact sync | not yet |
| FlowForge full editor / segment back-training | not yet |

Next build steps follow `HANDOFF.md` §4 (dispatch SSH+rsync, `splat_all_v2` train stage,
config-file emit for LichtFeld, pre/post artifact bindings).
