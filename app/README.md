# ARACHNID Splat Studio — app shell (v0)

Standalone local studio per `HANDOFF.md` §4.0:

- **Mac UI** with the HANDOFF pipeline node graph
- **Switchable `where`:** `mac` | `2080` | `l4` | `mac→2080` (one submit/sync contract; remote is stubbed until hosts are set)
- **Stripped Viewer:** PLY point cloud + **THERMAL** appearance toggle (`window.__arachnidSetThermal`)
- Node state derived from the site dir (`.done` flags / artifacts) — not stored in the graph

This is **not** `arachnid-flight` / FLOW / `:8797` `/api/studio/*`. See root `CONTRACT.md` viewer fence.

## Run

```bash
cd app
npm start
# open http://127.0.0.1:8787
```

Point at a site tree (poses/ + trained PLY):

```bash
SPLAT_STUDIO_SITE=/path/to/site npm start
```

Optional remote hosts (dispatch stub only until runners land):

```bash
SPLAT_STUDIO_2080_HOST=user@2080-box
SPLAT_STUDIO_L4_HOST=user@34.47.6.187
SPLAT_STUDIO_PORT=8787
```

Drop a `.ply` under the site dir (or `samples/`) and pick it in the Viewer artifact menu.

## Layout

```
app/
  server.mjs              # UI + /artifacts + /api/dispatch stub
  graph/default-graph.json
  dispatch/targets.json
  public/                 # studio shell + three.js PLY viewer
```

## Next (HANDOFF §4)

1. Real SSH/rsync (or job daemon) behind `/api/dispatch/submit` for 2080/L4
2. Teach `splat_all_v2` `--redo train|ingest|depth|mcap-merge` and emit LichtFeld config
3. Pre/post bindings to real artifacts (depth PNGs, sparse COLMAP, mesh)
4. Segment node UI against existing L4 `modelaseg`
5. Optional Electron/Tauri wrapper (shell is browser-local for now)
