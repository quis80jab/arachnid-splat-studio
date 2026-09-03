## Handoff Spec: ARACHNID Splat Studio (parked 2026-09-03)

Source of truth for this document: the working tree at `main` @ `cab9c09`, tagged
`ui-parked-2026-09-03`, branch `park/ui-2026-09-03`. Every number, colour, string and
behaviour below was read out of `app/public/*`, `app/graph/default-graph.json`,
`app/server.mjs`, `app/electron-main.mjs` and `app/preload.cjs`. Where the code says
nothing, this document says "unspecified — inherits" rather than inventing a value.

---

### Overview

**What the app is.** A single-window desktop studio for turning drone/rig captures into
3D Gaussian splats and meshes. It is a *node-graph pipeline studio* with four layers:

```
FEEDS (capture sources)  →  GRAPH (10 stages, edges, params)  →  RUNNERS (jobs, local or SSH)  →  VIEWER (PLY/mesh + GEO)
```

- **FEEDS** browses four providers (Local, Google Drive, S3, GCloud), previews a take
  (video + SRT + OSM track, or an indexed MCAP/bag's topics and first frames), and
  *imports* chosen files into `<site>/inputs/` with a provenance sidecar.
- **GRAPH** is a fixed set of ten stages (`video-ingest`, `mcap-merge`, `poses`,
  `georef`, `depth`, `train`, `mesh`, `thermal`, `segment`, `viewer`) laid out on a
  pan/zoom canvas. The user edits edges, positions, `where` targets and params. The
  graph is one JSON document saved to `<site>/studio-graph.json`, and can be saved
  under a name as a *pipeline*.
- **RUNNERS** — `POST /api/dispatch/submit` starts one stage; the browser polls the job
  until it is `complete` or `failed`. A stage's success is recorded on disk as
  `.<run>.done` plus its artifacts.
- **VIEWER** — a Three.js point/mesh viewer for `.ply`, with THERMAL and DEPTH
  appearance recolours, plus a GEO panel (Google Photorealistic 3D Tiles, or a
  graticule + OSM fallback) showing the site's pose track.

**The user.** One operator, on one Mac, working one site at a time. Not a
multi-tenant web app; there is no auth, no accounts, no sharing. The server binds
`127.0.0.1` only. In Electron it is a single-instance window (1500×940, min 1080×700,
`titleBarStyle: "hiddenInset"`, `backgroundColor: #0a0c0e`); in a browser it is
`http://127.0.0.1:8787`.

**The site concept.** A *site* is one directory on disk (`SPLAT_STUDIO_SITE`, default
`<userData>/samples`). Everything is relative to it: `inputs/`, `images/`, `sparse/`,
`depth/`, `train/`, `mesh/`, `seg/`, `meta/`, `pipelines/`, `.<stage>.done` markers,
and `studio-graph.json`. The server serves exactly one site per process; the top bar's
right-hand `#site-path` shows which. Layout and picker-recent `localStorage` keys are
namespaced *per site*.

**What "parked" means.** The UI is frozen at this commit and handed to a UX overhaul.
Nothing below is aspirational: it is a description of behaviour that exists and works
today, written so a designer can rebuild every component without opening the code and a
developer can diff the rebuild against the old behaviour.

**What the overhaul may NOT change**

| Frozen | Why |
| --- | --- |
| The `/api/*` surface (methods, paths, request and response shapes — see *Data & API Contracts*) | `server.mjs` and `server.test.mjs` are the contract; the runners, dispatch and provenance all sit behind it |
| The graph JSON shape: `{version, site, bindings, nodes[], edges[][], inputs[], combine}` and the ten node ids | `normalizeGraph()` merges any submitted graph over `graph/default-graph.json`; unknown node ids and unknown edges are *dropped*, not stored |
| `where` values and `whereOptions` per node | `resolveWhere()` maps them to `dispatch/targets.json`; a value outside `whereOptions` is silently reverted to the default |
| `.done` / artifact semantics: status is derived from `.<run>.done` markers + `ARTIFACT_BINDINGS` globs + the newest live job record | The blink means a real job is in flight; green means a file exists |
| The `graph.inputs[]` provenance contract (`relativePath` under `inputs/`, `provider`, `sourceId`, `role`, `roleSource`, `groupId`, `boundNode`) | USE TAKE, COMBINE and the input picker all write the same row so a picked file is indistinguishable downstream |
| The Viewer fence in the root `CONTRACT.md` | Allowed: point-cloud/splat viewing, the THERMAL appearance recolour, source-only capture browsing + indexed MCAP preview + video/SRT preview + credential-free import. Denied: fleet/mission UI, telemetry chrome, upload/admin UI, embedded cloud credentials, mesh-worker HTTP, live thermal feed, INSPECT PiP, Pipeline Studio FLOW rail, `local-server.mjs` `/api/studio/*`, Ops v2 grafting. Note the GEO panel *does* ship a map — it is an in-app inspector view of the site's own pose track, not the flight console's map UI; keep it that way. |
| `MAX_VIDEOS = 8`, the `videos[]` role vocabulary (`rgb` / `z30` / `thermal` / `unknown`) and channel naming (`/xt2/color`, `/z30/color`, `/color/N`, `/thermal/image`) | The assembler reads these |
| `COMBINE_SLOTS` (5 slots, their ids, params and roles) and `POSE_MODES` | `graph.combine` provenance is restored from them |
| The status vocabulary in `public/status.js`: `idle`/`ready`/`running`/`done`/`failed` → four tones | Every surface paints through it |

**What the overhaul may change** — all of the visual language: colours, type, spacing,
layout, iconography, chrome; the arrangement of regions; how the graph is drawn; how
FEEDS is organised (single-take vs N-video list is explicitly open, see *Known Debt*);
whether panels are drawers, tabs or a different shell entirely; keyboard model;
responsive strategy; accessibility. Any of the JS module boundaries in `public/` may be
rewritten — the pure modules (`status.js`, `bottom-bar.js`, `splitters.js`,
`inspector-ux.js`, `videos.js`, `output-report.js`, `segment-summary.js`,
`model-cards.js`, the pure halves of `combine.js` / `input-picker.js` /
`context-menu.js`) are worth keeping because `node --test` pins them.

---

### Layout

Three fixed rows plus overlays. `html, body { height: 100%; margin: 0; overflow: hidden }`
— **the document itself never scrolls**; only the regions named below do.

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ .top  58px   [brand 180–240px | toolbar 1fr | meta = --inspector-w]          │
├───────────────────────────────────────────┬──────────────────────────────────┤
│ #graph-canvas                              ║ .inspector  (--inspector-w)     │
│  (grid background, pan/zoom world,         ║   head · tabs · PRE/POST        │
│   nodes + SVG edge layer, help line)       ║   ARTIFACT VIEWER (--viewer-h)  │
│                                            ║   GEO (250px)                   │
│  .workspace height = 100% − 58px − --stage-bar-h   MODEL (segment only)      │
│                                            ║   PARAMETERS · RUN LOG          │
├───────────────────────────────────────────┴──────────────────────────────────┤
│ #stage-bar  --stage-bar-h (74px)   [PIPELINE label | chips (scroll-x) | legend] │
└──────────────────────────────────────────────────────────────────────────────┘
   overlays (fixed):  #feeds-drawer / #models-drawer   → bottom: var(--stage-bar-h)
                      #report-overlay, body.geo-expanded, .picker-backdrop,
                      .file-menu / .file-overlay, .node-menu-layer
```

**Shell regions and their defaults**

| Region | Selector | Size (from CSS) | Notes |
| --- | --- | --- | --- |
| Top bar | `.top` | `height: 58px`, grid `minmax(180px,240px) 1fr var(--inspector-w)` | `-webkit-app-region: drag` (Electron title-bar drag); buttons/inputs opt out with `no-drag` |
| Brand | `.brand` | `padding 0 15px`, `gap 11px`, right hairline | 3×3 dot mark, 5px dots, 3px gap; 3 of 9 dots are `.off` (transparent) |
| Toolbar | `.toolbar` | `gap 7px`, `padding 0 14px`, right-aligned | Pipeline name pushed left by `margin-right: auto` |
| Meta | `.meta` | left hairline, `padding 0 14px` | `#site-path` ellipsised; `#health` fixed |
| Workspace | `.workspace` | `height: calc(100% − 58px − var(--stage-bar-h))`, grid `minmax(0,1fr) var(--inspector-w)` | |
| Canvas | `#graph-canvas` | fills 1fr, `overflow: hidden`, `cursor: grab` | 22×22px hairline grid via two linear-gradients |
| Inspector | `.inspector` | `--inspector-w: min(430px, 35vw)`, `overflow: auto`, left hairline | The only vertically scrolling column |
| Artifact viewer | `.viewer-host` | `height: var(--viewer-h)` = `250px`, bg `#050505`, hairline border | |
| GEO host | `.geo-host` | `height: 250px` (hardcoded, **not** a token), bg `#050505` | |
| Stage bar | `#stage-bar` | `--stage-bar-h: 74px`, grid `auto minmax(0,1fr) auto`, `gap 14px`, `padding 0 14px`, top hairline, bg `--panel` | |
| FEEDS drawer | `#feeds-drawer` | `height: min(var(--feeds-h), calc(100vh − 110px))`, `--feeds-h: 440px`; `bottom: var(--stage-bar-h)`; bg `rgba(0,0,0,.98)` | Closed = `translateY(calc(100% + var(--stage-bar-h) + 2px))`; open = `translateY(0)` |
| FEEDS with COMBINE open | `.feeds-drawer.combining` | `height: min(700px, calc(100vh − 84px))` | Overrides `--feeds-h` |
| MODELS drawer | `#models-drawer` | same `.feeds-drawer` shell, `z-index: 21` | Opening it force-closes FEEDS |
| REPORT overlay | `#report-overlay` | `inset: 0`, bg `rgba(0,0,0,.985)` | |
| GEO expanded | `body.geo-expanded .geo-section` | `inset: 58px 0 0` (under the top bar) | `.geo-host { flex: 1 }` |

**Splitters** — `public/splitters.js`, four handles, each a `[data-splitter="<id>"]`
element. Hit area 7px straddling the border (`::after` inset 3px on the cross axis, so
the visible feedback is a 1px-ish hairline). Nothing is visible until hover.

| id | CSS var | axis | dir | min | max | target measured |
| --- | --- | --- | --- | --- | --- | --- |
| `inspector` | `--inspector-w` | x | −1 | 300 | `max(360, min(860, width × 0.62))` | `.inspector` width |
| `feeds` | `--feeds-h` | y | −1 | 180 | `max(220, height − 150)` | `#feeds-drawer` height |
| `viewer` | `--viewer-h` | y | +1 | 140 | `max(200, height − 220)` | `#viewer` height |
| `stage-bar` | `--stage-bar-h` | y | −1 | 48 | 220 | `.stage-bar` height |

- Handle placement: `.workspace > .splitter-x { right: var(--inspector-w); margin-right: -3px }`;
  `.stage-bar > .splitter-y` and `.feeds-drawer > .splitter-y` `{ top: 0; margin-top: -3px }`;
  `.viewer-section > .splitter-y { position: relative; height: 9px; margin: 0 -16px }` (it sits
  *below* the viewer, bleeding into the section's 16px padding).
- The `feeds` handle exists twice (FEEDS drawer and MODELS drawer) and drives one size.
- **Persistence**: `localStorage["arachnid.splat-studio.layout:<site>"]` = `{inspector, feeds, viewer, stage-bar}` in integer px. Written on pointer-up, not during the drag.
- **Reset**: double-click removes the stored size *and* the inline custom property, so
  the stylesheet default returns.
- **Re-clamp**: `window.resize` re-clamps every stored size against the current viewport
  and re-applies if any changed.
- Dragging adds `body.splitting` + `body.splitting-x|y` → `user-select: none` and a
  forced `col-resize`/`row-resize` cursor on `*`.
- Any canvas box change re-fits the graph, debounced 120 ms (`scheduleCanvasFit`), via a
  `ResizeObserver` on `#graph-canvas` that ignores its own first (attach) callback.

**z-order**

| z | Layer |
| --- | --- |
| 2 | `.port` (on a node) |
| 12 | `.splitter` |
| 20 | `#feeds-drawer` |
| 21 | `#models-drawer` |
| 40 | `#report-overlay`, `body.geo-expanded .geo-section` |
| 55 | `.node-menu-layer` |
| 60 | `.file-menu`, `.picker-backdrop` |
| 61 | `.file-overlay` (OPEN / SAVE AS / UNSAVED CHANGES dialogs) |

**What scrolls**: `.inspector` (y), `.stage-chips` (x, thin scrollbar), `.source-list`
(y), `.feed-strip` (x), `.recent-inputs` (y), `.combine-tray` (y, `max-height: 60%`),
`.model-table` (y), `.model-detail-pane` (y), `.report-body` (y), `.picker-list` (y),
`.file-dialog-body` (y), `.output-text` (y, `max-height` 240 / 120 / 200px),
`.inspector-strip` (x), `.feed-data` (y). Nothing else.

---

### Design Tokens Used

All 19 custom properties, defined once on `:root` in `app/public/studio.css`. There is
no light theme, no `prefers-color-scheme` branch, and no `[data-theme]`. The app is
dark-only.

| Token | Value | Where it is used |
| --- | --- | --- |
| `--bg` | `#000` | `body` background; `.inspector` background; `.combine-slot` background |
| `--panel` | `#080808` | `.stage-bar`, `.node`, `.feed-card`, `.file-menu`, `.file-dialog`, `.picker`, `.node-menu`, `.output-gate`, `.output-chart`, `.output-preview`, `.combine-tray`, `.picker-group` sticky backing |
| `--panel-2` | `#101010` | Hover/selected fill: `.stage-chip:hover/.selected`, `.source-item:hover/.selected`, `.model-row:hover/.selected`, `.picker-row:hover`, `.node-menu-item:hover`, `.recent-input.selected`, `.provider-tabs button:hover/.active`; also the fill of `.param-chip`, `.picker-search`, `.video-role` |
| `--text` | `#fff` | Primary text; `.tool.primary` border; focused input underline; `.node.selected` border |
| `--text-2` | `rgba(255,255,255,.66)` | Secondary body text: `.tool` idle, `.pane-body`, `.output-table td`, `.source-item`, `.model-row`, `.picker-row`, `.node-menu-item`, `.file-item`, `#health`, `.combine-badge` |
| `--dim` | `rgba(255,255,255,.42)` | Labels and captions: `.section-label`, `.brand small`, `.pipeline-name`, `.meta`, `.node-where`, `.node-body`, `.stage-chip small`, `.legend`, all `.param-field` captions, `.viewer-status`, `.geo-status`, `.output-block-label`, `.output-table th`, `.model-root`, table/th text, `.status-chip.idle`, `.verdict-chip.unknown/.not-run/.no-gate` |
| `--faint` | `rgba(255,255,255,.18)` | `.status-dot` base (idle), `.combine-slot-empty`, `.metric-mark` neutral, `.node-menu-item:disabled`, `.video-controls button:disabled`, `.model-root.missing` |
| `--hair` | `rgba(255,255,255,.12)` | Every 1px structural rule: top-bar bottom, brand/meta dividers, section dividers, table row rules, node head divider, canvas grid lines, card borders, `.tool` idle border |
| `--hair-2` | `rgba(255,255,255,.22)` | The "one step brighter" hairline: `.node` border, dialog/menu/picker borders, `.tool:hover` border, `select` underline, splitter hover fill, `.output-gate.pass` border, `.source-tools` bottom rule, `.model-roots` bottom rule, `.combine-tray` top rule, `.art-link` underline |
| `--armed` | `#ff2200` | FAILED / destructive / refused: `.status-dot.failed`, `.node.failed`, `.status-chip.failed` (white on red), `.verdict-chip.fail`, `.output-gate.fail` border, `.metric-mark`/`.metric-value` bad, `.transfer-state.error`, `.combine-*.error`, `.combine-verdict.no-overlap`, `.combine-slot-clear:hover`, `.node-menu-item.danger:hover`, `.video-controls .danger:hover`, `.model-probe.failed`, `.file-note.error`, `.picker-note.error`, `#models-status.error` |
| `--warn` | `#ffcc00` | Amber caution: `.verdict-chip.partial`, `.combine-verdict.overlapping/.unverified`, `.combine-notes`, `.geo-note`, `.model-probe.unsupported`, `.model-root.missing em`, `.model-section .model-line.warn`, `.picker-badge.warn`, `.video-badge.warn`, `#thermal-btn.on` background |
| `--live` | `#00ff88` | DONE / READY green: `.status-dot.live`, `.node-status.live`, `.status-chip.live` (black on green). Derivatives used inline: `.node.live` border `rgba(0,255,136,.45)`, `.stage-chip.live small` `rgba(0,255,136,.72)` |
| `--busy` | `#ff9500` | RUNNING orange: `.status-dot.busy`, `.node-status.busy`, `.status-chip.busy` (black on orange), `.node.busy` border, `.stage-chip.busy small`; reduced-motion ring `rgba(255,149,0,.35)` |
| `--sans` | `"InterVariable", "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif` | `body` (14px/1.45, `letter-spacing: -0.005em`), headings, `.picker-row b`, `.video-name` |
| `--mono` | `"SFMono-Regular", Consolas, "Liberation Mono", monospace` | `.mono` (with `font-variant-numeric: tabular-nums`) and every label/chip/table/param/log surface |
| `--inspector-w` | `min(430px, 35vw)` | `.top` grid 3rd column, `.workspace` grid 2nd column, `.workspace > .splitter-x { right: … }`. Overridden to `380px` under 1150px, and to a px value by the splitter |
| `--stage-bar-h` | `74px` | `.stage-bar` height, `.workspace` height subtraction, `#feeds-drawer { bottom }` and its closed transform |
| `--feeds-h` | `440px` | `#feeds-drawer` height (via `min(…, calc(100vh − 110px))`) |
| `--viewer-h` | `250px` | `.viewer-host` height |

**Colours used outside the token set** (a designer rebuilding should decide whether to
tokenise these):
`#fff` / `#000` literals for inverted chips and the canvas port fill; `#030303`
(inspector thumbnails, `.feed-card canvas/video`, pose-track canvas fill, `.output-text`
background); `#050505` (`.viewer-host`, `.geo-host`); `#12161c` (`.osm-host`);
`#7ec8ff` (`#depth-btn.on`); `rgba(255,255,255,.38)` (SVG edge stroke) and `.46`
(`.node:hover` border) and `.55`/`.62` (pose-track polyline, OSM credit);
`rgba(255,48,0,.28)` (segment overlay stub tint); `rgba(0,0,0,.72)` (picker + file
overlay scrim), `.78` (geo note/attribution backing), `.98` (feeds drawer), `.985`
(report overlay); shadows `0 24px 60px rgba(0,0,0,.8)` (picker) and
`0 18px 44px rgba(0,0,0,.85)` (node menu). Three.js scene backgrounds `0x0a0c0e`
(artifact viewer) and `0x050506` (GEO); grid helper `0x2a323a` / `0x1a222a`; Electron
window `backgroundColor: "#0a0c0e"`.

**Typography scale actually used** (px, exactly as written)

| Size | Weight / family | Tracking | Elements |
| --- | --- | --- | --- |
| 20 | 600 sans, `line-height: 1` | `-0.02em` | `.inspector h1` (`#node-title`) |
| 18 | 500 sans | `-0.01em` | `.report-head h2` |
| 14 | 400 sans, `1.45` | `-0.005em` | `body` base |
| 13 | 400 sans | — | `.feed-preview-head strong` (`#capture-title`), `.output-preview-close` |
| 12 | 600 sans | — | `.node-title` |
| 12 | 500 sans | — | `.file-row b` |
| 12 | 400 sans | `0.14em` | `.brand b` |
| 12 | 400 sans | — | `.picker-slot` |
| 12 | 400 mono | — | `.file-field input` |
| 11 | 500 sans | — | `.stage-chip b`, `.picker-row b`, `.video-name` |
| 11 | 400 mono | — | `.model-name`, `.take-area input` |
| 10 | 400 sans | — | `.pane-body`, `.output-pane` base |
| 10 | 400 mono | — | `select`, `.param-field input`, `.param-chip`, `.picker-search`, `.output-metric .metric-value` |
| 10 | 500 mono | — | `.combine-slot-body b` |
| 10 | 400 mono `line-height 1` | — | `.video-controls button` |
| 9.5 | 400 sans | — | `.output-metric .metric-label`, `.report-table` |
| 9 | 600 mono `line-height 1` | `0.2em` | `.section-label`, `.pane-tab` |
| 9 | 600 mono `line-height 1` | `0.12em` | `.tool`, `#thermal-btn`, `#depth-btn`, `.geo-mode`, `#geo-expand`, `.file-item` (`1.3`) |
| 9 | 600 mono `line-height 1.2` | `0.1em` | `.node-menu-item` |
| 9 | 400 mono | `0.1em` | `.provider-tabs button`, `.source-tools button/input` |
| 9 | 400 mono | — | `.node-body` (`1.35`), `.art-link`, `.feed-card header strong`, `.feeds-head strong`, `.combine-title strong`, `.combine-slot header strong` (`0.12em`), `.output-table`, `.output-art-link`, `.model-section .model-line`, `.output-preview-head` |
| 9 | 400 sans | `0.1em` | `.brand small` (`line-height 1`, `0.2em`), `.pipeline-name` (`0.1em`), `.meta` (`0.08em`), `.log`, `.model-card`, `.file-note` (`0.06em`), `.output-gate-id` / `.output-gate-reason` |
| 8.5 | 400 sans | `0.07em` | `.viewer-status`, `.geo-status` |
| 8.5 | 400 mono `1.5` | — | `.output-text` |
| 8.5 | 400 sans | `0.08em` | `.geo-note` (uppercase) |
| 8.5 | 400 sans | — | `.output-metric .metric-reason` |
| 8 | 600 mono `line-height 1` | `0.16em` | `.status-chip`, `.verdict-chip`, `.output-block-label` (uppercase) |
| 8 | 600 mono | — | `.video-role`, `.param-chip-change` (`0.1em`) |
| 8 | 400 mono | `0.08–0.14em` | `.node-where` (`0.1em`), `.stage-chip small` (`0.06em`), `.legend` (`0.08em`), `.where-label` (`0.12em`), `.artifact-pane h2` (`0.14em`), `.param-field` (`0.06em`), `.bind-label` (`0.08em`), `.combine-slot header small`, `.combine-badges`/`.combine-rate-field`, `.model-root`, `.model-runtime`, `.model-section .model-totals`, `.inspector-readout`, `.file-field` (`0.14em`), `.node-menu-head` (`0.16em`), `.picker-note`, `.picker-row small`, `.video-detail`, `.feed-data` (`1.5`), `.feed-card header small` (`0.08em`) |
| 8 | 400 sans | `0.05–0.08em` | `.geo-attrib` (`0.05em`), `.source-path`, `.transfer-state`, `.feed-meta`, `.recent-input-list`, `.combine-*` notes/progress/tables, `.output-note` (`0.06em`), `.output-chart-scale`, `.output-preview-caption`, `.report-gate-id`, `.file-item small` (`0.1em`), `.file-empty` (`0.1em`), `.file-row small` (`0.08em`) |
| 7.5 | 600 mono `1.4` | `0.06–0.08em` | `.picker-badge`, `.video-badge` |
| 7 | 400 mono | `0.06–0.08em` | `.combine-badge`, `.combine-chip` |

The scale is deliberately tiny and mono-heavy: everything that is a *label*, *status*,
*measurement* or *path* is monospace and uppercase with wide tracking; everything that is
a *name* (node title, take title, file name, model name) is Inter. That is the whole
typographic rule of the app.

**Spacing rhythm.** No spacing scale variable exists; the values that actually recur:

- Section padding: `14px 16px` (`.inspect-section`), `12px` (drawer panes), `20px 24px 40px` (report body), `14px 16px 12px` (picker), `13px 15px` / `14px 15px` (file dialog).
- Button padding: `6px 10px` (`.tool`, `#geo-expand`), `5px 11px` (`.geo-mode`), `7px 12px` (`.node-menu-item`), `8px 14px` (`.file-item`), `3px 7px` (chips), `2px 5px` / `2px 4px` (badges).
- Gaps: 6–8px inside a component, 10–14px between components, 16–18px between groups.
- Row padding in lists: `6px 4px` (`.source-item`, min-height 38px), `9px 4px` (`.model-row`), `7px 8px` (`.picker-row`), `7px 0` (`.video-row`), `5px 6px 5px 0` (`.output-table` cells), `9px 10px 9px 0` (`.report-table` cells).
- Border radii: **0 everywhere** except a deliberate 2px (`.param-chip`, `.param-chip-change`, `.picker-slot-chip`, `.picker-search`, `.picker-badge`, `.picker-row`, `.video-role`, `.video-controls button`, `.video-badge`) and 3px (`.picker`, `.node-menu`). Status dots and ports are `border-radius: 50%`. Buttons and inputs explicitly reset `border-radius: 0`.

**Hairline rules.** One weight (`1px solid var(--hair)`) for structure inside a panel;
`var(--hair-2)` for the edge of a floating surface (menu, dialog, picker, node) and for a
hover-raised border. Inputs are underline-only (`border: 0; border-bottom: 1px solid
var(--hair|--hair-2)`), and focus turns the underline `#fff`. The canvas grid is the same
`--hair` at 22px pitch. `.combine-slot.optional` uses `border-style: dashed`; so does
`.param-chip.empty`.

---

### Components

28 components follow. For each: **Purpose · Anatomy · Variants · Props/Inputs · States · Notes**.

---

#### 1. Top bar

**Purpose.** Identity, document verbs, global view actions, and the two facts that never
change scope: which site, and whether the backend is up.

**Anatomy.**
1. `.brand` — `.dotmark` (3×3 grid of 5px dots, 3px gap; dots 3, 7 are `.off` i.e. transparent — the ARACHNID mark), then `ARACHNID` (12px, `0.14em`) over `SPLAT STUDIO` (9px mono, `0.2em`, `--dim`).
2. `.toolbar` — `#file-btn` **FILE**, `#pipeline-name`, then right-aligned: `#mode-btn` **EDIT**, `#fit-btn` **FIT**, `#feeds-btn` **FEEDS**, `#report-btn` **REPORT**, `#models-btn` **MODELS**, `#save-btn` **SAVE GRAPH**, `#run-btn` **▶ RUN** (`.primary`).
3. `.meta` — `#site-path` (ellipsised absolute path) and `#health`.

**Variants.** `.tool` (outline, `--text-2`), `.tool.active` (white fill, black text),
`.tool.primary` (white 1px border, `--text` text; hover inverts to white fill).

**Props/Inputs.** `#site-path` and `#health` from `GET /api/health` → `{ok, site, port,
bindings, dryRun}`; `#health` renders `LOCAL · :<port>` when ok, `DOWN` when not,
`error` if `boot()` threw, and starts as the literal `CONNECTING` in the markup.
`#pipeline-name` from `pipelineTitle(current, dirty)` in `file-menu.js`.

**States.**
- `#run-btn` — `disabled` at boot (markup), and set on every `selectNode` to `!node.run`; the `viewer` node has `run: null`, and boot selects `viewer`, so RUN starts disabled.
- `#save-btn` — text `● SAVE GRAPH` + `.active` (white fill) while `state.dirty`, `SAVED` and no `.active` when clean.
- `#mode-btn` — starts `EDIT` + `.active`. Clicking toggles `state.editorMode`, sets `document.body.dataset.editorMode`, sets the text to the *new* mode (`EDIT` ↔ `OPERATE`) and keeps `.active` only in edit mode. So the button **labels the current mode, not the action** — in operate mode it reads `OPERATE` and is un-highlighted, and `body[data-editor-mode="operate"] .port { display: none }` hides every port.
- `#feeds-btn` / `#models-btn` / `#combine-btn` — `.active` mirrors `aria-expanded`.
- `.tool:hover` → border `--hair-2`, text `--text`. `.tool:disabled` → `opacity: .28`, `cursor: default`.
- `#pipeline-name.dirty` → colour lifts from `--dim` to `--text`.

**Notes.** The whole bar is an Electron drag region; only `button, select, input` inside
it are `no-drag`. `#pipeline-name` truncates at `max-width: 240px` with an ellipsis and
carries the pipeline path as its `title`.

---

#### 2. FILE menu (`public/file-menu.js`)

**Purpose.** Give the graph the four verbs a document deserves — New / Open / Save /
Save As — plus a recent list, over named pipeline files.

**Anatomy.** A `position: fixed` `.file-menu` panel (min-width 240px, 6px vertical
padding, `--panel` on a `--hair-2` border) placed at `button.left`, `button.bottom + 4`.
Items in order: `NEW`, `OPEN…`, `SAVE`, `SAVE AS…`, a `.file-sep .section-label` reading
`RECENT` (6px 14px 4px margin, 8px top padding, top hairline), then up to ten
`.file-item.file-recent` rows (name on the left, `SITE` / `LIBRARY` / `LIBRARY · <site
basename>` in 8px mono on the right), or `.file-empty` reading `NONE YET`.

**Variants.** `.file-item` (uppercase, `0.12em`) vs `.file-item.file-recent` (regular
weight, `0.06em`, not uppercased).

**Props/Inputs.** `GET /api/pipelines` → `{site, appDir, pipelines: [{scope, name,
savedAt, bytes, path}], recent: [{site, scope, name, at}]}`. `recentRowState(entry,
site)` decides each recent row's detail and whether it is disabled.

**States.**
- Item hover (enabled): **inverts** — `color: #000; background: #fff`, and a nested `small` goes `rgba(0,0,0,.62)`.
- Disabled item: `opacity: .34`, `cursor: default`. A recent entry with `scope: "site"` from a *different* site is disabled with the title "Saved in another site (…) — open that site to load it"; a `library` entry from another site stays enabled.
- Open/close: click the FILE button toggles; a document-level click outside the menu closes it; `window.resize` re-places it while open. `aria-expanded` tracks it, and the button carries `aria-haspopup="menu"`.

**Dialogs** (`.file-overlay` scrim `rgba(0,0,0,.72)` → `.file-dialog`, `min(520px, 90vw)`
wide, `max-height: 76vh`, head + scrolling body):

| Dialog | Title | Body |
| --- | --- | --- |
| OPEN | `OPEN PIPELINE` | `.file-list` of `.file-row` buttons: name (12px/500) over `SITE|LIBRARY · <savedAt "YYYY-MM-DD HH:MM"> · <bytes> B`. Empty state: "No named pipelines yet. SAVE AS… writes the first one to `<site>/pipelines/`." Catalog error renders as `.file-note.error`. |
| SAVE AS | `SAVE PIPELINE AS` | `.file-form`: `NAME` text field (placeholder `orbit-tuned`, pre-filled with the current name), `WHERE` select (`THIS SITE` / `APP LIBRARY`), the note `Saved as <where>/pipelines/<name>.json`, and a `SAVE` submit button. Errors replace the note text and add `.error`. Enter submits. The name input is focused on open. |
| UNSAVED CHANGES | `UNSAVED CHANGES` | "This graph has edits that are not written to disk yet." + `DISCARD AND CONTINUE` (plain `.tool`) and `KEEP EDITING` (`.tool.primary`). Dismissing it any other way resolves as *keep editing*, watched by a `MutationObserver` on `document.body`. |

**Verb behaviour.**
- `NEW` — confirm-discard, then `GET /api/graph?defaults=1` → `applyGraph`, clears the current pipeline, status `NEW · default pipeline applied`.
- `OPEN` — confirm-discard, `GET /api/pipelines/:scope/:name` → `applyGraph(record.graph)`.
- `SAVE` — **always** writes the project graph (`applyGraph(getGraph(), {keepSelection: true})`), then additionally `PUT /api/pipelines/:scope/:name` if a pipeline is open. With none open the status is `SAVED · project graph`.
- `SAVE AS` — `PUT /api/pipelines/:scope/:name` with the current graph body; the server slugs the name.
- Every failure writes `<VERB> FAILED · <message>` into the RUN LOG via `onStatus`.

**Notes.** Opening a pipeline goes through `PUT /api/graph`, so server-side node
normalisation and param migrations run in exactly one place. A pipeline file is byte-for-byte
the same JSON as `studio-graph.json`.

---

#### 3. Graph canvas

**Purpose.** The spatial view of the pipeline: what feeds what, where each stage runs,
and what state it is in.

**Anatomy.** `#graph-canvas` (clipped, `cursor: grab`, 22×22 hairline grid) →
`#graph-world` (`transform-origin: 0 0`, `transform: translate(x,y) scale(k)`) → an
`#edge-layer` SVG (1×1px with `overflow: visible`, `pointer-events: none`) containing
`#edges` and `#wire-preview`, plus `#graph` holding the absolutely-positioned node
cards. A `.canvas-help` line sits bottom-left at `left: 14px; bottom: 12px`, 8px,
`0.06em`, `--dim`, `pointer-events: none`, reading:

> `PAN · DRAG CANVAS   ZOOM · WHEEL   LINK · DRAG NODE PORT   DELETE LINK · DOUBLE-CLICK`

**Props/Inputs.** `state.graph.nodes[]` (`id`, `label`, `where`, `whereOptions`,
`params`, `viewer.{pre,post}`, `gate`, `run`, `corpus`, `position`) and
`state.graph.edges[][]` from `GET /api/graph`; `state.nodeState[]` from `GET /api/state`.

**States / interactions.**
- **Pan** — `pointerdown` on the canvas but *not* on a `.node`, left button only; adds `.grabbing` (`cursor: grabbing`); tracked on `window` `pointermove`/`pointerup`.
- **Zoom** — `wheel` (non-passive, `preventDefault`), `k' = clamp(0.25, 2.2, k · exp(−deltaY × 0.0015))`, anchored at the pointer.
- **FIT** — `fitGraph()` computes the node bounding box, pads 70px each side, sets `k = clamp(0.28, 1.15, …)` and centres. Called on boot (`requestAnimationFrame`), by the FIT button, and 120 ms after any canvas resize.
- **Seeded positions** — a node without a `position` gets `{x: 60 + column × 270, y: 55 + row × 125}` where `column` is its longest-path depth over the edge list.
- **Link** — see *Ports* below; a dropped wire is refused if it targets the same node, duplicates an existing edge, or would create a cycle (`wouldCreateCycle` DFS).
- **Delete link** — `dblclick` on `#edge-layer` hitting a `.edge`, edit mode only.
- Nothing about the canvas is keyboard-reachable.

---

#### 4. Node card

**Purpose.** One pipeline stage as an object you can point at, move, wire, select and
right-click.

**Anatomy.** `article.node`, `width: 220px`, `min-height: 88px` (`NODE_W`/`NODE_H` in JS
must match), `--panel` on `--hair-2`, `user-select: none`:

```
 ◯in  ┌───────────────────────────────┐  out ◯
       │ ● status-dot  node-title  where│   ← .node-head, min-height 34px, padding 8px 10px,
       ├───────────────────────────────┤     bottom hairline, cursor: grab (→ grabbing on :active)
       │ <viewer.post>        STATUSWORD│   ← .node-body, grid 1fr auto, padding 9px 10px, 9px/1.35 mono
       └───────────────────────────────┘
```
- `.node-title` — 12px/600, ellipsised.
- `.node-where` — 8px mono, `0.1em`, uppercase, `--dim`.
- `.node-body span` — `node.viewer.post` or the literal `artifact`.
- `.node-body strong` — `.node-status <tone>` carrying `statusLabel(status)`.

**Variants / states** (class set by `renderGraph`, `node <tone>[ selected]`):

| State | Border | Extra |
| --- | --- | --- |
| default | `--hair-2` | |
| `:hover` | `rgba(255,255,255,.46)` | |
| `.selected` | `#fff` | |
| `.live` | `rgba(0,255,136,.45)` | dot + word green |
| `.failed` | `--armed` | dot + word red |
| `.busy` | `--busy`, **animated** `status-blink-edge` 900ms `steps(1,end)` infinite (border alternates `--busy` ↔ `--hair-2`) | dot + word orange, both blinking `status-blink` |
| `.idle` | `--hair-2` | dot `--faint`, word `IDLE` |

Only the **edge** blinks on a node — the card contents deliberately do not, so the text
stays readable while you watch a job.

**Interactions.** Click anywhere → `selectNode`. `pointerdown` on `.node-head` (edit
mode, left button) → drag, which also selects, live-repositions, re-renders edges and
sets dirty. `contextmenu` → select + open the node menu at the pointer.

---

#### 5. Ports

**Purpose.** The input port is *where a file enters the pipeline*; the output port is the
wire handle.

**Anatomy.** 10×10px circles, `border: 1px solid #fff`, `background: #000`, vertically
centred (`top: 50%; margin-top: -5px`), `z-index: 2`. `.port.in { left: -6px }`,
`.port.out { right: -6px; cursor: crosshair }`.

**Variants.**
- `.port.in.pickable` — `cursor: pointer`, and `:hover` fills the dot white. Applied when `inputSlotsFor(node).length > 0` — i.e. the node has at least one param in `PARAM_SPECS` (`video-ingest`, `mcap-merge`, `segment` only). Clicking opens the input picker on the *first* slot, anchored at the click.
- `.port.in` not pickable — inert, `title: "upstream artifacts only — nothing to choose here"`.
- Pickable title: `choose input · <slot labels joined by " / ">`.
- In operate mode every port is `display: none`.

**Wire drag.** `pointerdown` on `.port.out` starts `#wire-preview` — a white 1.5px
dashed (`5 4`) cubic bezier from the port to the pointer, `bend = max(45, |dx| × 0.5)`,
`display: block` while dragging. On pointer-up the drop target is
`event.target.closest(".node")`.

---

#### 6. Edges

**Anatomy.** `path.edge` in `#edges`, `fill: none`, `stroke: rgba(255,255,255,.38)`,
`stroke-width: 1.5`, `pointer-events: stroke`, `cursor: pointer`. Hover →
`stroke: #fff; stroke-width: 2.5`. Geometry: `M x0,y0 C x0+bend,y0 x1−bend,y1 x1,y1`
from the source node's right-middle (`x + 220`, `y + 44`) to the target's left-middle,
`bend = max(45, |x1−x0| × 0.5)`.

**Notes.** Edges are re-rendered wholesale (`innerHTML`) on every graph render and on
every node-drag pointermove — the single most obvious perf smell in the canvas.

---

#### 7. Bottom stage bar and chips (`public/bottom-bar.js`)

**Purpose.** The pipeline node list, moved out of a 190px left rail and along the bottom
so the canvas keeps the full width. One chip per stage, in pipeline order.

**Anatomy.** `#stage-bar` grid `auto minmax(0,1fr) auto`: the `PIPELINE` `.section-label`,
`#stage-chips` (flex, `gap: 0`, full height, `overflow-x: auto`, `scrollbar-width: thin`),
and `.legend`. A `.splitter-y` sits at `top: 0`.

**Chip** — `button.stage-chip`, grid `7px auto` with `gap: 8px`, full height, `padding:
0 13px`, `border-left: 1px solid var(--hair)` (and a right hairline on the last chip):
`<i class="status-dot">` then a `<span class="stage-chip-text">` of `<b>` (node label,
11px/500, nowrap) over `<small>` (`<where> · <STATUS LABEL>`, 8px mono, uppercase,
`0.06em`, `margin-top: 3px`).

**Props/Inputs.** `pipelineOrder(graph.nodes, graph.edges)` — a bounded topological
layering, ties broken by declaration order, with any node the sweep never settles kept in
place rather than dropped. Status from `state.nodeState`. `title` =
`<label> · where=<where> · <STATUS>`.

**States.**
| State | Chip |
| --- | --- |
| idle | text `--text-2`, `small` `--dim`, dot `--faint` |
| `:hover` | text `--text`, background `--panel-2` |
| `.selected` | text `--text`, background `--panel-2`, `box-shadow: inset 0 -2px 0 #fff` (a 2px underline) |
| `.live` | `b` goes `--text`, `small` goes `rgba(0,255,136,.72)` |
| `.busy` | `small` goes `--busy`; dot blinks |
| `.failed` | `small` goes `--armed` |

**Interactions.** Click (delegated from `[data-node-id]` via `railNodeIdFrom`) → select
*and* centre the node on the canvas. Right-click → the same node context menu as the
canvas. Delegation exists because selecting re-renders the list and used to destroy the
button mid-click; `render()` also re-*orders in place* with `appendChild` rather than
rebuilding, so hover and focus survive the 900 ms/5 s refresh poll.

**Legend.** `.legend` — four `span`s each `<i class="status-dot <tone>"></i>` + word:
`IDLE`, `RUNNING`, `LIVE`, `FAILED`; 8px mono, `0.08em`, `--dim`, `gap: 12px`. Hidden
entirely under 1150px.

---

#### 8. Inspector head

**Anatomy.** `.inspector-head` — flex, `align-items: end`, `padding: 16px`, bottom
hairline. Left: `SELECTED NODE` `.section-label`, then `h1#node-title` (20px/600,
`margin: 7px 0 0`), then `#node-status` `.status-chip` (`margin-top: 8px`). Right:
`.where-label` — the word `WHERE` (8px mono, `0.12em`, `--dim`) over
`select#where-select`.

**Props/Inputs.** `node.label`; `nodeState.status`; `node.whereOptions || [node.where]`.

**States.**
- Boot / no selection: title `NO SELECTION`, chip `IDLE`, select `disabled` and empty. (In practice boot immediately selects `viewer`, so this state is only ever a flash.)
- `#node-status` is repainted by `renderInspectorStatus` on every graph render, so it blinks orange with the rest while a job runs.
- `select` — `max-width: 150px`, `border: 0` with a `--hair-2` bottom rule, `padding: 5px 20px 5px 0`, `background: #000`, 10px mono; `:disabled` → `opacity: .35`. Changing it writes `node.where`, sets dirty, and re-renders the graph (so the canvas node and the chip both update immediately — but it is **not** saved until SAVE GRAPH).

**Notes.** `whereOptions` per node come straight from `default-graph.json`: most stages
are `["mac"]`; `poses` and `depth` offer `mac, 2080, l4, hostinger, mac→2080`; `train`
and `mesh` offer `mac, 2080, l4, hostinger`; `segment` offers `mac, l4, 2080, hostinger`.
The server refuses any value outside the node's own list.

---

#### 9. Pane tabs — INPUT → OUTPUT / OUTPUT

**Anatomy.** `.pane-tabs` (flex, bottom hairline) with two `button.pane-tab`: `INPUT →
OUTPUT` and `OUTPUT`. 600 9px mono, `0.2em`, uppercase, `padding: 0 0 8px`,
`margin-right: 18px`, transparent bottom border.

**States.** `:hover` → `--text-2`. `.active` → `--text` and `border-bottom-color: #fff`.
Panes are toggled by the `hidden` attribute (`#io-pane[hidden], #output-pane[hidden] {
display: none }`).

**Notes.** Switching to `OUTPUT` immediately paints `READING <NODE> OUTPUT…` and fetches
`/api/output/:node`; switching away clears the live-tail timer. A run started from
anywhere calls `output.follow(nodeId)`, which forces the OUTPUT tab open and starts
tailing.

---

#### 10. PRE / POST artifact panes

**Purpose.** Show, for the selected stage, what went in and what came out — as real
frames, not filenames.

**Anatomy.** `.prepost` — a 2-column grid inside a `--hair` box, `margin-top: 11px`.
Each `.artifact-pane` (`min-height: 80px`, `padding: 9px`, left hairline on the second)
has an `h2` (`PRE` / `POST`, 8px mono, `0.14em`, `--dim`) and a body that `mountInspector`
replaces with a `.inspector-pane`:

1. `.bind-label` — the node's `viewer.pre` / `viewer.post` word (`video`, `frames`, `sparse-cloud`, `splat`, `seg-overlay`, …).
2. `.inspector-strip` — horizontal scroller of up to 24 `.inspector-thumb` buttons (72×54, `--hair` border, `#030303`; `.selected`/`:hover` → white border) or a `<video controls muted playsinline>` or an `.inspector-ath1` `<img>`.
3. `canvas.inspector-frame` — hidden until painted; `width: 100%`, `max-height: 160px`, `object-fit: contain`, `#030303`.
4. `input.inspector-scrub` — `width: 100%`, `height: 16px`, `accent-color: #fff`; `disabled` when `max < 1`.
5. `.inspector-meta` (muted) — e.g. `FRAME 4/242`, `images · 37 PROCESSED`, `THERMAL.BIN · ATH1 SIDECAR · DECODED OUT OF PROCESS`.
6. `.inspector-readout` (8px mono) — the per-frame segment numbers.
7. `.inspector-files` — up to 24 paths; `.ply` renders as an `a.art-link` that loads it into the artifact viewer on click, everything else as `<code>` (9px mono). Empty renders `<span class="muted">no matching inputs yet</span>` / `no matching outputs yet`.

**Per-node behaviour** (`mountInspector` + `node-frames.js`):

| Node | PRE | POST |
| --- | --- | --- |
| `viewer` | meta reads `artifact viewer only`; nothing else mounts | — |
| `mesh`, `train` | first PLY in bindings auto-loads into the 3D viewer | — |
| `poses`, `georef` | image strip from `bindings.pre` | post PLY auto-loads into the viewer |
| `video-ingest` | a `<video controls>` for the first bound `.mov/.mp4/.m4v/.webm` | image strip + scrubber |
| `depth`, `thermal` | image strip | image strip; both scrubbers bound to `max(pre, post)` |
| `mcap-merge` / any node with a bound capture | an indexed MCAP session: real decoded frames via `decodeFeedFrame`, both scrubbers and the FEEDS timeline bound to `frameCount − 1` | same session, depth on the right where available |
| `segment` | if `seg/summary.json` exists, PRE = `frame.image[]` from the summary and POST = `frame.overlay[]` (never `images/*` + `seg/overlay/*` independently — at stride > 1 those misalign) | totals line under POST |
| `segment` with no summary | source images | `NO seg/summary.json — SEGMENT HAS NOT RUN HERE`, plus a stub overlay (the pre frame with `rgba(255,48,0,.28)` painted over it) |

Deferred capture kinds print instead of decoding: `.bag` → `BAG · IMPORT TO PROJECT ·
DECODED OUT OF PROCESS`; `thermal.bin` → `THERMAL.BIN · ATH1 SIDECAR · …` (plus the first
ATH1 JPEG when a 64 KB range read yields one); an MCAP with no range index → `NO RANGE
INDEX · WILL NOT DOWNLOAD THE FILE INTO THE UI`.

**Notes.** `state.inspector.gen` is a generation counter: every `selectNode` bumps it and
every await checks it, so a slow decode from a previous selection cannot paint over the
current one.

---

#### 11. Parameters form

**Purpose.** Every tunable on the selected stage, in one grid.

**Anatomy.** `#params-form.params-form` — 2-column grid, `gap: 10px 12px`, `margin-top:
12px`. One `label.param-field` per key in `node.params`:
- caption `<span>` = `KEY.toUpperCase()`, 8px mono, `0.06em`, `--dim`;
- `<input>` = underline-only (`border-bottom: 1px solid var(--hair)`), 10px mono, `padding: 6px 0`, transparent; `:focus` → `border-color: #fff`.
- Type: `checkbox` for booleans, `number` for numbers, `text` otherwise. A boolean field becomes `.param-field.boolean` — a full-width row (`grid-column: 1 / -1`) with the label and the checkbox pushed apart, `accent-color: #fff`, its own bottom hairline.
- Numbers coerce with `Number(input.value)` on `input`; every edit sets dirty.

**Path chips** (`paramChip` in `input-picker.js`). Any param in `PARAM_SPECS` renders as a
chip instead of a text box, in a full-width `.param-chip-field`:
- `.param-chip` — flex-1, `padding: 6px 8px`, `--panel-2` on `--hair`, radius 2px, 10px mono, ellipsised, left-aligned. Filled shows the *basename*; the full path is the `title`.
- `.param-chip.empty` — `--dim` text, **dashed** border, label `CHOOSE <SLOT LABEL>…`.
- `.param-chip-change` — a fixed `CHANGE` (or `…` when empty) button, 600 8px mono, `0.1em`.
- Both open the picker for that param, anchored at the click.

The chip'd params, from `PARAM_SPECS`:

| Node | Param | Kind | Slot label |
| --- | --- | --- | --- |
| `video-ingest` | `input` | video | `COLOUR VIDEO` |
| `video-ingest` | `z30` | video | `Z30 / ZOOM VIDEO` |
| `video-ingest` | `thermal` | video | `THERMAL VIDEO` |
| `video-ingest` | `metadata` | srt | `SRT TELEMETRY` |
| `mcap-merge` | `videos` | video, **multiple** | `VIDEOS` (rendered by the videos list, not a chip) |
| `mcap-merge` | `color` / `z30` / `thermal` | video, legacy | `… (LEGACY)` — only present on graphs saved by older builds |
| `mcap-merge` | `metadata` | srt | `SRT TELEMETRY` |
| `mcap-merge` | `reconstruction` | poses-site | `RECONSTRUCTION / POSES SITE` |
| `segment` | `model` | model | `SEGMENT MODEL` |

Everything else (`fps`, `stride`, `undistort`, `maxFrames`, `area`, `poseSource`,
`thermalFps`, `maxWidth`, `ffmpegThreads`, `output`, `engine`, `initMinTriAngle`,
`gpsSigmaM`, `scaleSource`, `ssiMode`, `confGate`, `strategy`, `iters`, `useDepthLoss`,
`configFile`, `saveProjectAtIter`, `resplatPass`, `method`, `isosurfaceTau`,
`pointStride`, `maxPoints`, `boresight`, `conf`, `tile`, `imgsz`) is a plain field.

**Empty state.** A node with no params (`viewer`) renders
`<span class="muted mono">NO TUNABLE PARAMETERS</span>`.

**Flash.** `SETTINGS / TWEAK…` from the node menu scrolls the form into view
(`behavior: "smooth"`, `block: "center"`), adds `.flash` for 900 ms — `@keyframes
params-flash` animates an inset 1px white ring to transparent over `0.9s ease-out` — and
focuses the first input or button.

**Order.** The form is followed by the videos list (mcap-merge only) then the COMBINE
bound block (mcap-merge only).

---

#### 12. Videos list — ADD VIDEO (`public/video-list.js` + `public/videos.js`)

**Purpose.** `mcap-merge` takes N colour/thermal videos, not three fixed slots. This is
the surface that edits the ordered `videos[]` list.

**Anatomy.** `.video-list` (full-width, `margin-top: 12px`, `padding-top: 12px`, top
hairline):
- `.video-list-head` — `VIDEOS · <n>` (or `VIDEOS · 8 (FULL)`) `.section-label` and an `ADD VIDEO…` `.tool` button (disabled at `MAX_VIDEOS = 8`).
- `.video-empty` when the list is empty: `NO VIDEOS · ADD ONE, OR BIND A TAKE FROM FEEDS`.
- One `.video-row` per entry — grid `16px minmax(0,1fr) 92px auto`, `gap: 4px 8px`, `padding: 7px 0`, bottom hairline:
  1. `.video-ordinal` — 1-based index, 9px, `--dim`.
  2. `.video-name` — `<b>`, 500 11px sans, ellipsised, `title` = full path.
  3. `.video-role` — a `<select>` of `RGB / Z30 / THERMAL / UNKNOWN`, `max-width: 92px`, 600 8px mono, `--panel-2` on `--hair`, radius 2px. Title: "How this video is typed — the take engine's guess, yours to override".
  4. `.video-controls` — `↑`, `↓`, `×`, each 20×20, `--hair` border, radius 2px; `×` carries `.danger` (hover → `--armed`).
  5. `.video-badges` (wraps to `grid-column: 2 / -1`) — the resolved topic (`.topic`), `PICK A ROLE` (`.warn`) when the role is unknown, and the row's same-take verdict (`.ok` for `SAME TAKE`, `.warn` for `NO OVERLAP`, plain otherwise).
  6. `.video-detail` — the verdict's own sentence, 8px mono, `--dim`.
- `.video-problems.error` — `REFUSED · <line>` per problem, from `videoListProblems()`.

**Props/Inputs.** `node.params.videos[]` = `{path, role, label, provider?, sourceId?,
groupId?, bytes?, startMs?, endMs?, durationS?, weakTime?, timeSource?}`.
Topics from `colourStreams()`: first `rgb` → `/xt2/color`, first `z30` → `/z30/color`,
anything else → `/color/<1-based list index>`, `thermal` → `/thermal/image`.
Verdicts from `rowVerdicts()`: row 0 is judged against the whole list, every later row
against row 0 alone, using the same `overlapVerdict` the COMBINE tray uses.

**Refusals** (`videoListProblems`): a path that is not `.mov/.mp4/.m4v/.webm/.mkv`; a row
with role `unknown`; a list with no colour and no thermal stream. (`exists` checking is
implemented but the UI passes no `exists` function, so "not on disk" never fires here.)

**States.** `↑` disabled on the first row, `↓` on the last; `ADD VIDEO…` disabled at 8.
`addVideos` refuses a duplicate path ("already in the list") and anything past
`MAX_VIDEOS`, reporting each into the RUN LOG as `SKIPPED · <path>: <reason>`.

**Notes.** Adding rows probes each candidate through the same `probeItemEvidence` the
COMBINE tray uses, so both surfaces agree about the clock. Every edit commits
immediately: writes `node.params.videos`, sets dirty, `PUT /api/graph`, re-renders.

---

#### 13. COMBINE bound block (in the inspector)

**Purpose.** Answer "what am I about to assemble" by name, inside the inspector, and
offer the way back into the tray.

**Anatomy.** `.combine-bound` (top hairline, `margin-top: 12px`, `padding-top: 10px`):
- `COMBINE SLOTS` `.section-label`.
- Either `NO SLOTS BOUND · params resolve from the take engine` (muted mono), or one `.combine-bound-row` per filled slot — grid `66px minmax(0,1fr) auto`, 8px: slot label (`<b>`, `--dim`, `0.1em`), file name (ellipsised, `title` = path), and a `.combine-badge` of `PROVIDER · ROLE`.
- `.combine-bound-verdict` — `<VERDICT LABEL>[ · USER-FORCED] · POSE <MODE>`, coloured by verdict class (`.no-overlap` → `--armed`, `.overlapping`/`.unverified` → `--warn`).
- An overflow note when the node's `videos[]` carries more rows than the tray's five slots can show: `<n> MORE VIDEO(S) ON THE NODE THAN THE TRAY'S SLOTS SHOW · <labels>`.
- An `OPEN COMBINE` `.tool` button (`margin-top: 6px`).

**Props/Inputs.** `graph.combine` (the saved provenance) or the live tray model.

---

#### 14. MODEL section (segment only)

**Purpose.** State which model is bound, whether it has been probed, what the runner
would use, and what the last run measured — with nothing inferred.

**Anatomy.** `#model-section.inspect-section.model-section` (grid, `gap: 6px`),
`hidden` unless the selected node is `segment`:
- `.section-row` — `MODEL` label, and a `MODELS…` button (`title: "Open the model registry"`) that opens the MODELS drawer.
- `#segment-model.model-line` — 9px mono, `overflow-wrap: anywhere`.
- `#segment-runner.model-totals` — 8px mono, `--dim`.
- `#segment-totals.model-totals` — 8px mono, `--dim`.

**Props/Inputs and states.**

| Condition | `#segment-model` | Class |
| --- | --- | --- |
| `params.model` empty | `NO MODEL SELECTED — OPEN MODELS AND PRESS USE FOR SEGMENT` | `.warn` |
| Bound id not in the registry | `<id> · NOT FOUND UNDER ANY MODEL ROOT` | `.warn` |
| Found | `ID <id> · TASK <task> · CLASSES <n · list> · IMGSZ <n> · REFUSED <reason> · PROBE <note>` — whichever of those `modelCardFields` produced | `.warn` unless the probe state is `ok` |

`#segment-runner` = `runtimeLine()`: `PYTHON <path>` / `NO PYTHON AT <path>` ·
`segment_run.py READY` / `NO segment_run.py AT <path>` — or `RUNNER UNKNOWN`.
`#segment-totals` = `NO RUN YET`, or `<summaryModelLine> · <totalsLine>` from
`seg/summary.json`, e.g.
`yolo11m-seg.pt · TASK SEGMENT · crack, corrosion · CONF 0.25 · STRIDE 1 · ON MPS ·
242 FRAMES · 118 INSTANCES IN 61 · MEAN 0.412% PX · MAX CONF 0.87 · 340 MS/FRAME`.

**Per-frame readout** (`.inspector-readout` under each scrubber, `frameReadout`):
`3 INST · 1.24% PX · MAX CONF 0.81 · 220 MS · CRACK 2 CORROSION 1`, or
`NO DETECTIONS · 0.00% PX · MAX CONF —`, or `—`. The PRE side shows
`<image path> · <i+1>/<count>`.

---

#### 15. RUN LOG

**Anatomy.** `.log-section` (`min-height: 120px`) → `RUN LOG` `.section-label` →
`#job-log.mono.log` — 9px, `--text-2`, `white-space: pre-wrap`, `overflow-wrap: anywhere`,
`margin-top: 10px`.

**Content.** On selection:
```
Corpus: <node.corpus>
Gate: <node.gate>
Status: <status>
Measured result, artifacts, and job log: the OUTPUT tab above.
```
On a run: `Submitting <id> → where=<where>…`, then `job <id> · <status> ·
target=<target>[@host]`, then the polled `job <id> · <status>[\nERROR: …]\n---\n<last 80
log lines>`. A `RUN FROM HERE` chain that fails appends `CHAIN STOPPED at <id> (i/n)` and
lists the stages not run; a chain that completes appends `CHAIN COMPLETE · a → b → c`.
It is also the app's general status line: picker failures, graph-save failures, CLEAR
OUTPUTS results, FILE-menu outcomes and video-list refusals all land here.

**Notes.** The seed line is the only place `node.corpus` (a docs path) is surfaced. This
pane is not a scroll region of its own — it grows and the inspector scrolls.

---

#### 16. OUTPUT view (`public/output-view.js`)

**Purpose.** The evidence surface: gate verdict with its numbers, artifacts you can
open, stage-specific detail, and the job log tailing live.

**Anatomy** (`#output-pane`, `padding-top: 12px`, base 10px), top to bottom:

1. **`.output-head`** — a `.status-chip`, then three muted mono spans: the `where`
   target, the finish time (`YYYY-MM-DD HH:MM:SSZ`) or `never run here`, and the duration
   or `duration unknown`.
2. **Gate banner** — `.output-gate.<verdict>`, `padding: 11px 12px`, `--panel` on
   `--hair` (`.pass` → `--hair-2`, `.fail` → `--armed`).
   - `.output-gate-head` — a `.verdict-chip` and `.output-gate-id` (the gate's declared id, e.g. `reg≥0.95 · 1 model · reproj≤1.2px`, or `no gate declared`).
   - `.output-gate-reason` (9px, `--dim`; `.bad` → `--armed`).
   - `.output-metrics` — one `.output-metric` per clause: grid `12px minmax(0,1fr) auto`, `padding: 6px 0`, bottom hairline (none on the last). `.metric-mark` is `✓` (`.ok` → `#fff`), `✗` (`.bad` → `--armed`) or `·` (`--faint`). `.metric-label` 9.5px, `.metric-value` 10px mono nowrap (red when bad), and an optional `.metric-reason` spanning columns 2→end at 8.5px `--dim`.
3. **Notes** — `TIMING · <reason>` and `SENTINEL · <flag> @ <at> (<source>)` as `.output-note` (8px mono, `0.06em`).
4. **Stage detail blocks**, each `.output-block` with an `.output-block-label`:
   - `train` — **GROWTH**: an inline SVG `viewBox="0 0 300 92"`, `preserveAspectRatio="none"`, `role="img"`, `aria-label="gaussian count against training iteration"`, in a `.output-chart` (height 92px, `--hair` border, `--panel`). A `polyline.chart-line` (white, 1.2px, `vector-effect: non-scaling-stroke`) with a `circle.chart-dot` (r=2, white) per point carrying a `<title>` of `iter <n> · <n> gaussians`. Padding `l/r 4, t 8, b 14`. Below it `.output-chart-scale` (8px, `--dim`, space-between): `iter <first> → <max>` and `<first> → <last> gaussians`. **No axes** — deliberately, so nothing implies a scale that was not measured.
   - `train` — **CHECKPOINTS**: table `ITER | GAUSSIANS | SIZE | PLY`.
   - `train` — **TRAINER LOG · `<file>`**: table `RUN | WALL | RATE`, plus a `.output-text.small` of errors.
   - `depth` — **VALIDITY · `<sampled> of <of> frames · 1/<pixelStride> pixels`**: table `FRAME | VALID DEPTH | CONF ≥ <gate> | MAX`.
   - `mcap-merge` — **TOPICS**: `TOPIC | MESSAGES`.
   - `segment` — **CLASSES**: `CLASS | COUNT`.
5. **ARTIFACTS** block — label `ARTIFACTS · <n> file(s) · <bytes>`. Empty:
   `nothing on disk matches this stage's post bindings`. With more than one directory
   group, a `WHERE | KIND | FILES | SIZE` table first. Then the file table
   `FILE | KIND | SIZE | MODIFIED`, each file name a `button.output-art-link` (9px mono,
   `--text`, bottom hairline that turns white on hover). Truncated lists append
   `newest <n> shown of <total>`.
6. **JOB** block — label `JOB <id> · <STATUS>[ · TAILING][ · <logPath>]` and a
   `pre.output-text.job-log` (`max-height: 200px`, auto-scrolled to the bottom on the
   next frame) of the log tail, or `(log is empty)`. `record.job.error` renders above it
   as `.output-gate-reason.bad`. With no job: `no job for this stage in this jobs
   directory — the artifacts came from elsewhere`.
7. **Artifact preview** (`#output-preview`, appended last and *kept* across re-renders) —
   `.output-preview` with a head (name, a muted right-aligned note, and a `×` close),
   then by kind:
   - `ply` → note `loaded into the ARTIFACT VIEWER above`, and the PLY goes into the 3D viewer.
   - `image` → an `img.output-image` plus an `input.output-scrub` range over **every image artifact in the same directory**, sorted; the head and a `.output-preview-caption` follow the scrub. Disabled when there is one frame.
   - `json` → pretty-printed into `pre.output-text` (raw text if it will not parse).
   - `log` → the **last 400 lines**, scrolled to the bottom.
   - anything else → `open in a new tab` (`a.output-plain-link`, `target="_blank"`).

**Props/Inputs.** `GET /api/output/:nodeId` → `{nodeId, label, where, status, sentinel,
timings:{startedAt, finishedAt, durationMs, reason}, gate:{id, verdict, reason,
metrics[{label, value, unit, ok, reason}], evidence[], detail}, artifacts:{files[{path,
kind, bytes, mtime}], groups[{dir, kind, count, bytes}], total, totalBytes, truncated},
job:{id, status, error, logPath, startedAt, tail[]}}`. `?tail=` clamps 1…500, default 80.

**States.** Live tail: while `job.status` matches `/running|queued/` **and** the OUTPUT
tab is the visible one, the record is re-fetched every **900 ms** (`LIVE_POLL_MS`). Fetch
failure renders `output read failed: <message>` as `.output-gate-reason.bad`.

**Verdict chips.** `.verdict-chip.pass` = black on white; `.fail` = white on `--armed`;
`.partial` = `--warn` text on a `--warn` border; `.unknown` / `.not-run` / `.no-gate` =
`--dim`. Labels: `PASS`, `FAIL`, `PARTIAL`, `NOT RUN`, `NO GATE`, `UNKNOWN`.

**Formatting rules** (`output-report.js`, shared with the markdown): `null`/`undefined`/`""`
render as `—`, never `0`. Bytes: `<1024` as `N B`, then KB/MB/GB/TB with `.1` precision
below 100 and rounded above. Durations: `<1 s` → `N ms`; `<60 s` → `N.N s`/`N s`;
`<60 m` → `Nm SSs`; else `Nh MMm`. Metric units: `fraction`/`ratio` → percent to 1 dp;
`s` → duration; `m` → metres (3 dp under 10); `px` → 2 dp; `dB` → 3 dp; no unit → integer
with thousands separators, or 4 dp.

---

#### 17. REPORT overlay

**Purpose.** The whole site in pipeline order on one page, built to be pasted into a
handoff.

**Anatomy.** `#report-overlay` — full-screen `rgba(0,0,0,.985)`, column:
- `.report-bar` — `min-height: 58px`, `padding: 0 20px`, bottom hairline: `RUN REPORT` `.section-label` (pushed left by `margin-right: auto`), then `COPY AS MARKDOWN` and `CLOSE` `.tool` buttons.
- `.report-body` — `padding: 20px 24px 40px`, scrolls:
  - `.report-head` — `h2` `"<siteName> — RUN REPORT"` (18px/500), the absolute site path (9px mono muted), a `.report-roll` of status chips (`<count> <LABEL>`) and verdict chips (`<count> <VERDICT>`), and `generated <ISO timestamp>`.
  - `table.output-table.report-table` (9.5px, roomier cells) with columns `# | STAGE | WHERE | STATUS | GATE | NUMBERS | DURATION | ARTIFACTS`. The stage name is a `button.output-art-link` that closes the overlay and selects+centres that node. GATE shows a verdict chip over a `.report-gate-id` (8px, `--dim`). NUMBERS lists up to 4 non-null metrics as `label: value`, or `no numbers on disk` (muted). ARTIFACTS is `<count> · <bytes>` or `—`.

**Props/Inputs.** `GET /api/output` → `{site, siteName, generatedAt, counts{}, gates{},
nodes[<the same record shape>]}`.

**States.** Loading: `READING EVERY STAGE…` (muted mono). Failure: `report failed:
<message>` as `.output-gate-reason.bad`. `COPY AS MARKDOWN` flips its label to `COPIED`
for 1600 ms; if the clipboard API refuses, it instead **prepends the markdown** into the
body as `pre.output-text.report-markdown` (`max-height: 40vh`) and the label becomes
`SELECT ABOVE` — the report is never lost. Escape closes the overlay when it is visible.

**Notes.** The markdown is `renderReportMarkdown()` — a status table, then a section per
stage with gate clauses, the train growth table, mcap topics, timing, sentinel, artifact
groups, the last job and the evidence paths. It is pinned by `node --test`.

---

#### 18. Artifact viewer

**Purpose.** Render a PLY (point cloud, trained 3DGS splat, or mesh) with two appearance
recolours.

**Anatomy.** `.viewer-section` (`padding-bottom: 16px`):
- `.section-row` — `ARTIFACT VIEWER` label, `select#artifact-select`, `#thermal-btn`, `#depth-btn`.
- `#viewer.viewer-host` — `height: var(--viewer-h)`, `overflow: hidden`, `#050505`, `--hair` border; hosts the WebGL canvas.
- The `viewer` `.splitter-y` (9px tall, bled `0 -16px` into the section padding).
- `#viewer-status.viewer-status` — 8.5px, `0.07em`, `--dim`, `margin-top: 6px`.

**Props/Inputs.** `#artifact-select` is rebuilt on every `refreshState()` from
`GET /api/state → artifacts[]`; the first option is `Load artifact…` (value `""`), then
one per artifact as `<path> (<KB> KB)`. The previously selected value is restored after
the rebuild.

**States / behaviour.**
- Selecting a non-`.ply` path does **not** load: the RUN LOG gets `Viewer MVP loads PLY for now. Selected: <path>`.
- Selecting a `.ply` → RUN LOG `Loading <p>…` then `Loaded <p>` or `Load failed: <message>`.
- `#viewer-status` narrates the whole load: `fetching <name>…` → `fetching 12.4 MB / 380.2 MB…` (streamed via a `ReadableStream` reader, so byte progress is real) → `parsing 3DGS splat…` / `parsing PLY…` → `parsing 431,204 / 1,502,331 splats…` → the final line.
- Final lines: `<n> splats`; `showing <n> of <total> splats (subsampled)` when the file exceeds `MAX_SPLAT_POINTS = 2,000,000` (uniform stride, **never a silent thin**); `mesh · <n> vertices` when the PLY has faces; `<n> points` otherwise. Failures: `fetch failed: <message>`, `parse failed: <message>`.
- If WebGL init throws, `#viewer` is replaced with `3D VIEWER UNAVAILABLE<br><message>` in `.muted.mono` at 12px padding.

**THERMAL / DEPTH toggles.** Both are `.tool`-shaped (they share the `.tool` rule).
Mutually exclusive tri-state (`rgb` / `thermal` / `depth`): pressing an active one
returns to `rgb`.
- `#thermal-btn.on` — `background: var(--warn)`, black text; label becomes `THERMAL ✓`. Title: "Recolor same RGB geometry from thermal appearance".
- `#depth-btn.on` — `background: #7ec8ff`, black text; label becomes `DEPTH ✓`. Title: "Recolor same RGB geometry from depth".
- Both are *appearance only*: the geometry never changes. THERMAL maps luminance to a warm ramp; DEPTH maps normalised Y to a blue→orange ramp. `window.__arachnidSetThermal(bool)` is exposed for scripted control.

**Notes on the 3D scene** (for a rebuild that keeps parity): `WebGLRenderer({antialias:
true, preserveDrawingBuffer: true})`, `pixelRatio min(devicePixelRatio, 2)`, scene
background `0x0a0c0e`, `PerspectiveCamera(50, aspect, 0.01, 5000)` at `(2.5, 1.8, 3.2)`,
`OrbitControls` with damping, `AmbientLight(0.85)` + `DirectionalLight(0.55)` at
`(2,4,3)`, a `GridHelper(4, 16, 0x2a323a, 0x1a222a)` at `y = -0.01`. Loaded geometry is
uniformly scaled to `2.2 / maxDimension` and recentred with a **pre-scaled** offset;
points use `PointsMaterial({size: 0.012, sizeAttenuation: true})`, meshes use
`MeshStandardMaterial({roughness: .82, metalness: .04, side: DoubleSide})`. A
`ResizeObserver` keeps the camera aspect honest.

---

#### 19. GEO panel (`public/geo-view.js`)

**Purpose.** Where the site actually is, with its pose track over it.

**Anatomy.** `.geo-section` (`padding-bottom: 16px`):
- `.section-row` — `GEO` label; a `.geo-modes` segmented control (`role="group"`, `aria-label="Geo view mode"`) of `#geo-3d` / `#geo-2d` inside a single `--hair` box with an internal divider; and `#geo-expand`.
- `#geo-panel.geo-host` — `height: 250px`, `#050505`, `--hair` border. It hosts `canvas.geo-gl` and `canvas.geo-2d` (one visible at a time via `hidden`), plus `.geo-overlay` (`pointer-events: none`) containing `.geo-note` and `.geo-attrib`.
- `#geo-status.geo-status` — 8.5px, `--dim`, `margin-top: 8px`.

**Variants.** `.geo-mode` — 600 9px mono, `0.12em`, `padding: 5px 11px`, `--dim`;
`:hover` → `--text`; `.active` → white fill, black text. `#geo-expand` is a `.tool`-shaped
outline button whose label flips `EXPAND` ↔ `COLLAPSE`.

**Props/Inputs.** `GET /api/geo/config` → `{ok, hasKey, key, keySource, keyEnv,
tilesetUrl, attribution, site, origin, note}` and `GET /api/geo/track` → `{ok, frames[],
origin, source, anchor, note}`. 2D tiles are proxied through
`GET /api/geo/tile/:z/:x/:y` (server-side, cached a day).

**States.**
| State | Panel | `.geo-note` | `.geo-attrib` | `#geo-status` |
| --- | --- | --- | --- | --- |
| Not yet mounted | — | — | — | `GEO STANDBY` |
| No site origin | inert controller | `<track.note>` or `NO SITE ORIGIN — RUN GEOREF` | empty | mode · `0 POSES` |
| No tiles key | graticule (3D) / OSM raster (2D) | `<config.note>` or `NO TILES KEY — GRATICULE + OSM FALLBACK` | 3D empty; 2D `© OpenStreetMap contributors` | `3D · NO TILES KEY · 214 POSES · SRC SRT …` |
| Tiles live | photorealistic tiles | hidden | the tileset's own copyright, `© <joined attributions>`, falling back to `© Google` | `… · GOOGLE 3D TILES · …` |
| Tiles refused | graticule restored | `TILES REFUSED (<status>) — CHECK SPLAT_STUDIO_GOOGLE_TILES_KEY` | cleared | as above |
| Module failed to import | `GEO VIEW UNAVAILABLE<br><message>` | — | — | `GEO FAILED` |

`#geo-status` joins the non-null parts of: `<MODE>`, `GOOGLE 3D TILES` / `NO TILES KEY`,
`<n> POSES`, `SRC <SOURCE>`, `ANCHOR ±<n>M`, and the renderer stats string.

`.geo-note` styling: absolutely positioned `top/left/right: 8px`, `padding: 4px 6px`,
backing `rgba(0,0,0,.78)`, `--warn` text, 8.5px, `0.08em`, uppercase. `.geo-attrib`:
`right/bottom: 8px`, `max-width: 80%`, same backing, right-aligned, `--text-2`, 8px,
`0.05em`, `display: none` when empty.

**EXPAND.** Toggles `body.geo-expanded`, which fixes `.geo-section` to `inset: 58px 0 0`
at `z-index: 40` on `--bg` and lets `.geo-host` fill it (`flex: 1; height: auto`).

**Notes.** The module is **lazily imported** on first use, so a session that never opens
GEO never pays for the tiles renderer or the Draco decoder — but `bindGeo()` calls
`ensureGeoPanel()` at boot, so in practice it always loads. Attribution in the corner is a
Google terms requirement; keep it. The panel runs `rAF` plus a 40 ms watchdog because the
tiles renderer can starve the main thread and a hidden panel throttles `rAF` to zero.

---

#### 20. FEEDS drawer shell

**Purpose.** Find a capture, look at it honestly, and put it in the project.

**Anatomy.** `#feeds-drawer.feeds-drawer` (fixed, full width, above the stage bar):
- A `feeds` `.splitter-y` at the top edge.
- `.feeds-head` — `min-height: 54px`, grid `minmax(190px,1fr) auto 36px`, `gap: 16px`, `padding: 8px 12px 8px 16px`, bottom hairline: `CAPTURE SOURCES` label over `#source-status` (`strong.mono`, 9px, `--text-2`, `margin-top: 6px`); the `#provider-tabs` nav; and `#feeds-close`.
- `.feeds-body` — grid `minmax(300px,34%) minmax(420px,1fr) minmax(150px,19%)`, filling the rest: source browser | take view | recent inputs. The first two carry a right hairline; all three `padding: 12px`.
- `#combine-tray` at the bottom, `hidden` until COMBINE is open.

**Provider tabs.** Four buttons, `data-provider` = `local | gdrive | s3 | gcs`, labels
`LOCAL`, `GDRIVE`, `S3`, `GCLOUD`. Full height, `min-width: 78px`, `padding: 0 11px`,
`border-left: 1px solid var(--hair)`, 9px mono, `0.1em`, `--dim`. `:hover` and `.active`
→ `--text` on `--panel-2`; `.active` additionally gets `box-shadow: inset 0 -1px #fff`.
Each button's `title` is the provider's own detail string, and a provider reporting
`ready: false` is `disabled`.

**`#source-status`.** `CHECKING PROVIDERS` at boot; then `CONNECTED · <detail>` or
`DISCONNECTED · <detail>`; on API failure `SOURCE API ERROR · <message>`.

**`#feeds-close` / `.drawer-close`.** 36px square, `--hair` border, `--text`, 18px `×`,
`aria-label="Close feeds"`.

**Open/close.** `#feeds-btn` toggles; state persisted to
`localStorage["arachnid.splat-studio.feeds-open"]` as `"1"`/`"0"`. The boot default
(`feedsOpenDefault`) is: a remembered choice always wins; with no memory, **closed** if
the site already has imported inputs, **open** if it has none. Opening MODELS force-closes
FEEDS (they share the same shelf).

**Notes.** The markup ships with `class="feeds-drawer open"` so the drawer is painted
open before JS settles it — a designer should expect a possible one-frame flash.

---

#### 21. Source browser

**Anatomy.** `.source-browser` (flex column):
- `.source-tools` — grid `28px minmax(0,1fr) auto`, bottom `--hair-2` rule: `#source-up` (`↑`, `title: "Parent folder"`), `#source-search` (`type="search"`, placeholder `SEARCH CAPTURES…`, `autocomplete="off"`, 9px mono, borderless), `#local-pick` (`CHOOSE FILE`), and a hidden `#local-upload` `<input type="file" multiple>` accepting `.mcap,.bag,.bin,.mov,.mp4,.m4v,.webm,.srt,video/*,application/octet-stream`. Buttons `min-height: 31px`, `padding: 0 8px`, `border-left` hairline (removed on the first).
- `#source-path.source-path` — 8px, `--dim`, ellipsised; the current prefix or `/`.
- `#source-list.source-list` — `role="listbox"`, `flex: 1`, scrolls, top hairline.

**Rows.** Each item is a `div.source-row` (flex, bottom hairline) wrapping a
`button.source-item` (`role="option"`, `min-height: 38px`, grid `14px minmax(0,1fr) auto`,
`gap: 8px`, `padding: 6px 4px`):
1. A single-character type glyph: `□` folder, `▶` video, `≡` metadata/SRT, `T` thermal, `■` bag, `●` mcap, `·` other.
2. The name (ellipsised).
3. A `<small>` (8px mono, `--dim`) of `<CAMERA> · <detail or formatted bytes>`.

`:hover` and `.selected` → `--text` on `--panel-2`.

**States.** Loading → `LOADING…` (`.feed-empty.mono`). Empty → `NO CAPTURE SOURCES
FOUND`. Error → the message in the same slot. Clicking a folder navigates into it;
clicking a file with an `unsupported` reason writes that reason to the transfer line in
error styling instead of selecting; otherwise it previews.

**`→ slot` controls.** While the COMBINE tray is open (and only then),
`decorateSourceRow` prepends a `.source-pick` checkbox (`accent-color: #fff`,
`title: "Select for FILL SLOTS BY ROLE"`) and appends a `.slot-send` `<select>`
(`min-width: 62px`, `padding: 3px 4px`, 8px mono, `--dim`; hover → `--text` +
`--hair-2`) whose first option is the literal `→` and whose remaining options are the
five slot labels. Choosing one fills that slot and immediately resets the select to `→`.
Folders and unsupported rows get neither.

**Props/Inputs.** `GET /api/sources` → `{providers: [{id, ready, detail}]}`;
`GET /api/sources/:provider/items?prefix=&q=` → `{provider, items: [{id, name, kind,
bytes, detail, camera, sourceType, unsupported?, modifiedAt?}]}`.

**Search.** Debounced 220 ms, re-lists at the current prefix. `#source-up` walks one path
segment up (no-op at the root).

**CHOOSE FILE.** In Electron → `window.splatStudio.pickSources()` (a native
`showOpenDialog` with `openFile` + `multiSelections`, filtered to
`mcap, bag, bin, mov, mp4, m4v, webm, srt`), whose returned tokens are imported through
`POST /api/sources/import`. In a browser → clicks the hidden file input and uploads each
file through `POST /api/sources/upload?name=`. Either way the browser list is *replaced*
by the picked items and the first video (else mcap/bag/thermal, else the first) is
previewed.

**Boot fallback.** If the `local` provider lists nothing and `s3` reports ready, the
browser switches itself to `s3`.

---

#### 22. Take view (feed preview)

**Purpose.** Look at the take — the video, its track, its topics — before committing it
to the project.

**Anatomy.** `.feed-preview` (flex column):
- `.feed-preview-head` — left: `CAPTURE FEEDS` label over `#capture-title` (`strong`, 13px, `max-width: 480px`, ellipsised; default `SELECT AN MCAP`). Right: `.feed-preview-actions` with `#combine-btn` (`COMBINE`, `aria-controls="combine-tray"`) and `#use-source` (`.tool.primary`, disabled).
- `.take-area` — grid `auto minmax(0,1fr) auto`, `min-height: 32px`, bottom hairline: an `AREA` `.section-label`, `#take-area` (11px mono, borderless, placeholder `garage, tank farm…`), and `#rename-area` (`RENAME FOLDER`, `.tool`, `min-height: 28px`, disabled).
- `#transfer-state.transfer-state` — `min-height: 25px`, `padding: 7px 0`, 8px, `--dim`; `.error` → `--armed`.
- `#feed-strip.feed-strip` — horizontal card scroller, `gap: 8px`, `flex: 1`. Empty state: `TOPICS AND FIRST FRAMES APPEAR HERE` (`.feed-empty`, 9px, `--dim`, auto-margined to centre).
- `#feed-timeline.feed-timeline` — `type="range"`, `width: 100%`, `height: 18px`, `accent-color: #fff`, `aria-label="Source timeline"`, disabled by default.
- `#feed-meta.feed-meta` — `min-height: 17px`, 8px, `--dim`.

**Feed cards.** `article.feed-card` — 190px wide, `--hair` border on `--panel`; header
(`padding: 7px 8px`, bottom hairline) with a `<strong>` (9px mono, ellipsised, `title` =
full topic) and a `<small>` (8px mono, `--dim`); then a `canvas` / `video` /
`pre.feed-data` / `.feed-placeholder`, each `flex: 1`, `min-height: 90px`, `#030303`,
`object-fit: contain`. `.feed-card.wide` → `min(420px, 52vw)`; `.feed-card.map` →
`min(520px, 58vw)` with `min-width: min(420px, 52vw)`.

Which cards appear:

| Source kind | Cards |
| --- | --- |
| Video / SRT take | one card per video in the take (header = filename, sub = camera role), `wide` when there is exactly one; then an `OSM` map card (`<n> GPS FIXES`) **or** a `POSE TRACK` card (`<n> SRT FIXES`) when the SRT has poses but no GPS; then a `METADATA` card (`<n> cues · SRT`) holding a live JSON dump of the current cue |
| Indexed MCAP | one card per canonical feed: header `<family> · <topic>` and `<family> · <n> messages`; the first `MAX_FEED_THUMBS = 8` colour/depth/thermal feeds get a live canvas, the rest a `.feed-placeholder` reading `<schema>\nINDEXED` |
| `.bag` | a leading header card `<name>` / `ROSBAG1 · <n> CHUNKS · <n>s · <via>` with a placeholder listing connections/topics and either the decode errors or `INDEXED IN PLACE · NO FILE TRANSFER`, then the topic cards with real first frames |
| Deferred (no index / thermal.bin / bag that failed to index) | one card: `<name>` / `<KIND> · IMPORT TO PROJECT`, with a placeholder explaining why, and for `THERMAL.BIN` the first ATH1 JPEG if a 64 KB range read yields one |
| Nothing previewable | `NO PREVIEWABLE VIDEO OR METADATA` / `NO CANONICAL CAMERA FEEDS IN INDEX` |

**OSM map card.** `.osm-host` (`flex: 1`, `min-height: 160px`, background `#12161c`) with
a full-bleed canvas and an `.osm-copy` credit pinned bottom-right (`© OpenStreetMap`,
8px mono, `rgba(255,255,255,.62)`, `pointer-events: none`). The track is drawn from up to
400 sampled GPS cues; tiles come through the server proxy at zoom 12–18 with 24px padding.

**Pose-track card.** A 380×180 canvas: `#030303` fill, the ENU polyline in
`rgba(255,255,255,.55)` at 1px with 14px insets, and a 4px-radius white dot at the cue
nearest the current time.

**Timeline.** For media it is a 0–1000 proportional scrub (`duration × value / 1000`)
that seeks every video in the take and repaints the metadata/pose/OSM cards; for an
indexed MCAP it is a 0…`frameCount − 1` frame index; for a bag or a deferred capture it
is disabled. `#feed-meta` reads `TIME 12.40 / 92.00 S · 921 METADATA SAMPLES` for media,
`FRAME 41/242 · 2026-08-29T13:02:11.000Z · 18 RANGE REQUESTS` for an MCAP,
`FIRST FRAMES · 3/7 TOPICS · 12 CHUNKS INFLATED` for a bag.

**`#transfer-state` vocabulary.** `NO TRANSFER` (initial) → `READING <MODE>` →
`CACHING GCLOUD SOURCE FOR PREVIEW` → `READY · 412 MB · d455 + thermal · 7 TOPICS` /
`READY · XT2 + SRT · 921 SRT CUES` / `READY · BAG · DECODED OUT OF PROCESS`; then on
import `IMPORTING <names>` → `BOUND XT2 inputs/… + SRT inputs/… → VIDEO-INGEST`.
Errors (`.error`): `PREVIEW FAILED · <message>`, `IMPORT FAILED · <message>`,
`RENAME FAILED · <message>`, `<KIND> INDEX FAILED · <reason> · STILL IMPORTABLE`.

**AREA.** Auto-suggested from the take's own recorded area, else reverse-geocoded from
the first GPS fix via `GET /api/geo/area?lat=&lon=` (Nominatim; failure is silent). Typing
sets `areaTouched`, which permanently stops the suggestion for that selection.
`RENAME FOLDER` (`POST /api/takes/area`) renames the take's folder at the source and is
disabled unless something is selected *and* the field is non-empty.

**USE IN PROJECT / USE TAKE.** `#use-source` is `USE IN PROJECT` for a single file and
`USE TAKE` when the server's `related` call returned more than one member. Pressing it:
imports every member (`POST /api/sources/import`, carrying `role`, `roleSource`,
`groupId`, `groupKind`), binds each to a node — capture roles (`bag`, `mcap`,
`thermal-bin`, `imu`, `pose`, `arkit`) and `.mcap`/`.bag`/`thermal.bin` paths go to
`mcap-merge`, everything else to `video-ingest` — fills the first-of-role params on those
nodes, appends every member to `graph.inputs`, saves the graph, and selects the primary
node. Duplicate roles are **not** resolved here; every member still lands in
`graph.inputs` and the runner surfaces the conflict at resolve time.

---

#### 23. RECENT INPUTS

**Anatomy.** `aside.recent-inputs` (`padding: 12px`, scrolls): a `RECENT INPUTS`
`.section-label` and `#recent-input-list.recent-input-list` (8px, `--dim`,
`overflow-wrap: anywhere`, `margin-top: 10px`). Each row is a full-width
`button.recent-input` (`padding: 8px 6px`, bottom hairline, left-aligned,
`title: "Open this capture in FEEDS"`) with a `<b>` of the relative path (`--text-2`,
500, `margin-bottom: 3px`) over a `<span>` of `<CAMERA> → <provider> → <boundNode>`.

**Props/Inputs.** `graph.inputs`, reversed, capped at 12.

**States.** Empty → the literal text `NONE`. `:hover` → `--text`; `.selected` (the row
matching the current selection) → `--text` on `--panel-2`. Clicking re-opens FEEDS,
previews that file from the project provider, and re-renders the list.

**Notes.** Hidden entirely under 1150px.

---

#### 24. COMBINE tray (`public/combine.js`)

**Purpose.** The deliberate escape hatch: assemble one MCAP out of feeds from different
takes, sources and days, with a visible verdict about whether they actually share a clock.

**Anatomy.** `#combine-tray.combine-tray` — `max-height: 60%`, scrolls,
`padding: 10px 16px 12px`, top `--hair-2` rule, `--panel`:
- `.combine-head` — left: `COMBINE` label over `#combine-verdict` (9px mono); right: `.combine-actions` = `FILL SLOTS BY ROLE`, `CLEAR ALL`, `ASSEMBLE` (`.tool.primary`, disabled).
- `#combine-slots.combine-slots` — grid `repeat(auto-fit, minmax(178px, 1fr))`, `gap: 8px`, `margin-top: 10px`.
- `#combine-notes.combine-notes` — 8px, `--warn`, `pre-wrap`, hidden when empty; `.error` → `--armed`.
- `#combine-rate.combine-rate` — wrapping flex, `gap: 10px`, `margin-top: 9px`.
- `#combine-progress.combine-progress` — `min-height: 16px`, 8px, `--dim`; `.error` → `--armed`. Initial text `IDLE`.
- `#combine-result.combine-result`.

**The five slots** (`COMBINE_SLOTS`, order fixed):

| id | Label | Hint | Param written | Accepted roles |
| --- | --- | --- | --- | --- |
| `color1` | `COLOR 1` | `XT2 / RGB` | `color` | `xt2`, `color`, `video` |
| `color2` | `COLOR 2` | `Z30 / ZOOM` | `z30` | `z30` |
| `thermal` | `THERMAL` | `LWIR` | `thermal` | `thermal` |
| `pose` | `POSE` | `SRT · RECONSTRUCTION · BOTH` | `metadata` | `srt`, `metadata` |
| `capture` | `CAPTURE` | `BAG / MCAP / THERMAL.BIN — provenance only` | *(none)*, `optional` | `bag`, `mcap`, `thermal-bin`, `imu`, `pose-jsonl`, `arkit` |

**Slot card** — `article.combine-slot`, `min-height: 118px`, `--hair` border on `--bg`;
`.filled` → `--hair-2` border; `.optional` → dashed border. Header (`padding: 6px 8px`,
bottom hairline): label (9px mono, `0.12em`) over hint (8px mono, `--dim`). Body
(`padding: 7px 8px`, `gap: 5px`):
- Empty: `.combine-slot-empty` centred — `EMPTY · SEND A ROW WITH →` (8px mono, `--faint`).
- Filled: file name (`<b>`, 500 10px mono, ellipsised, `title` = path); `.combine-badges` of three `.combine-badge`s — `<PROVIDER>`, `<ROLE>`, and the clock evidence (`SRT CLOCK` / `MTIME (WEAK)` / `NO CLOCK`); a `<small>` detail line (`1920×1080 · 92.4s · 921 cues · 412 MB`); and a `CLEAR` button pushed to the bottom (`margin-top: auto`, hover → `--armed`).
- The `pose` slot additionally carries `.combine-chips` — three equal-width `.combine-chip` buttons `SRT` / `RECONSTRUCTION` / `BOTH` (7px mono; `.active` → `--text` text and border) — and a `.combine-recon` text input (placeholder `reconstruction / poses site…`).

**The verdict.** `#combine-verdict` reads `<LABEL> · <detail>` and takes the verdict as a
class:

| Verdict | Label | Colour | Meaning |
| --- | --- | --- | --- |
| `empty` | `NO SLOTS FILLED` | `--dim` | |
| `single` | `ONE SLOT` | `--dim` | nothing to cross-check |
| `same-take` | `SAME TAKE` | `--text` | one shared take id, or every strong clock starts inside the 8 s slop window (`COMBINE_START_SLOP_MS = 8000`) |
| `overlapping` | `OVERLAPPING` | `--warn` | intervals intersect but starts differ |
| `unverified` | `CLOCK UNVERIFIED` | `--warn` | fewer than two slots carry a real clock |
| `no-overlap` | `NO OVERLAP` | `--armed` | the intervals are disjoint — assembly is still allowed, and stamped `forced: true` |

**ASSEMBLE.** Label becomes `ASSEMBLE (FORCED)` when the verdict is `no-overlap`.
Disabled while `!readiness.ok` or a job is running. `title` = the blocking reasons, else
the warnings, else "Run mcap-merge on these slots". `combineReadiness` blocks on: no
video in COLOR 1/2/THERMAL; POSE mode asking for SRT with an empty POSE slot. It warns
on: a blank RECONSTRUCTION under a reconstruction pose mode; COLOR 2 filled with COLOR 1
empty; a filled CAPTURE slot (provenance only, not transcoded); `no-overlap`; `unverified`.
`#combine-notes` prints blocking lines as `REFUSED · <line>` (in `--armed`) above the
warnings (in `--warn`).

**Rate fields.** Five `.combine-rate-field` labels (8px mono, `--dim`) each with a small
bordered number input: `FPS` (46px), `THERMAL FPS` (46), `MAX FRAMES` (62),
`MAX WIDTH` (56), `FFMPEG THREADS` (46). They write `mcap-merge` params directly. A
trailing `.combine-rate-out` shows `→ <params.output || "inputs/assembled.mcap">`.

**Progress and result.** `#combine-progress` cycles `SUBMITTING mcap-merge · <VERDICT>`
→ `<STATUS> · <last two log lines>` (polled every **500 ms**) →
`ASSEMBLED <path> · PREVIEWING` → `ASSEMBLED <path> · t0_source=<source>`, or
`ASSEMBLE FAILED · <reason>` / `REFUSED · <blocking>` in error styling.
`#combine-result` renders a `.combine-result-head` summary line
(`inputs/assembled.mcap · 412 MB · 88 CHUNKS · 41,208 MESSAGES · t0_source=srt · t0=…`)
and a `table.combine-topics` of `TOPIC | SCHEMA | COUNT` (8px, hairline rows,
`th` in `--dim` with `0.1em`), plus `.combine-issues.error` when the reopen verification
found any.

**FILL SLOTS BY ROLE.** Probes every checked row, then first-of-role wins each slot; a
second claimant is reported as a conflict rather than silently overwriting, and a row with
no matching slot is reported as skipped. With nothing checked:
`PICK ROWS FIRST · the checkboxes feed FILL SLOTS BY ROLE` in error styling.

**Notes.** Every slot change commits immediately (params + `graph.inputs` +
`graph.combine` + `PUT /api/graph`). The tray adopts the saved `graph.combine` on boot;
with none, it derives slots from the node's `videos[]` list and records the leftovers as
`runtime.overflow` (surfaced in the inspector block). `graph.combine` records
`verdict`, `verdictDetail`, `verdictEvidence`, `forced`, `forcedAt` and a per-slot
provenance array — a forced assembly stays recoverable.

---

#### 25. MODELS drawer (`public/models-panel.js`)

**Purpose.** Where a model comes from and what it actually is.

**Anatomy.** `#models-drawer` reuses the `.feeds-drawer` shell at `z-index: 21`:
- `.feeds-head` — `MODELS` label over `#models-status` (`READING ROOTS` initially); a `.provider-tabs` nav (`aria-label="Model actions"`) of `RESCAN` / `PROBE` (disabled) / `IMPORT` (disabled) / `CHOOSE FILE`; and `#models-close`.
- `.models-body` — grid `minmax(420px,1fr) minmax(300px,34%)`.
- `.model-list-pane` — `#model-roots` then `#model-table` (`role="listbox"`, scrolls).
- `.model-detail-pane` — `.model-detail-head` (`MODEL CARD` label + `USE FOR SEGMENT` `.tool.primary`, disabled), `#model-card`, a `SEGMENT RUNNER` label, `#model-runtime`.

**Roots.** `#model-roots` — a grid of `.model-root` rows (`62px minmax(0,1fr) auto`,
8px, `--dim`, bottom `--hair-2` rule): `<b>` label, the path (ellipsised), and an `<em>`
of `<n> models` or `not on this Mac` (in `--warn`, with the whole row at `--faint`).

**Table.** `button.model-row` per model — grid `minmax(0,1.4fr) 58px 108px
minmax(0,1.6fr) 62px`, `gap: 8px`, `padding: 9px 4px`, bottom hairline; every cell
ellipsised:

| Column | Class | Content |
| --- | --- | --- |
| Name | `.model-name` | `model.rel` (11px mono) |
| Source | `.model-badge` | `LOCAL` / `GDRIVE` / `SITE` label (`0.1em`) |
| Probe | `.model-probe.<tone>` | `UNPROBED` · `SEGMENT · ultralytics` · `UNSUPPORTED` (`--warn`) · `PROBE FAILED` (`--armed`); `ok` → `--text` |
| Detail | `.model-detail` | `press PROBE to load it once` / the class summary (up to 4 names then `+N`) / the refusal reason |
| Size | `.model-size` | right-aligned, `B/KB/MB/GB` |

`:hover` and `.selected` → `--text` on `--panel-2`. Empty:
`NO .PT / .ONNX / .MLPACKAGE UNDER ANY ROOT`.

**Card.** `#model-card` — a grid of `.model-field` rows (`92px minmax(0,1fr)`, 9px):
`<b>` label in `--dim` `0.1em`, `<span>` value in `--text-2` with `overflow-wrap:
anywhere`. Fields, in order, only when known: `ID`, `SOURCE` (`<label> · <rel>`), `SIZE`,
`FRAMEWORK`, `TASK`, `CLASSES` (`<n> · <names>`), `IMGSZ`, `ARCH`, `REFUSED` (reason),
`PROBE` (`not taken — this card shows only what the file system knows`), `SHA256` (first
16 chars), `IMPORTED FROM`. With nothing selected: a single row `MODEL / none selected`.

**States.** `#models-status` — `<n> MODELS · <n> PROBED`, or a working line
(`PROBING <name>…`, `IMPORTING <name>…`, `IMPORTING <n> FILE(S)…`,
`IMPORTED <id> · sha256 <12 chars>`, `SEGMENT NODE SET TO <id>`), or the error message in
`--armed`. Buttons: `PROBE` enabled only with a selection and not busy; `IMPORT` enabled
only with a selection whose source is not already `local`; `USE FOR SEGMENT` enabled
**only** when the selected model has a probe with `supported: true` — its `title`
otherwise reads "Only a probed ultralytics segment model can drive the segment stage".
`CHOOSE FILE` outside Electron sets the status to `NATIVE PICKER IS ELECTRON-ONLY — copy
the file into a listed root instead` in error styling.

**Props/Inputs.** `GET /api/models` → `{roots[{id, label, path, exists}],
models[{id, rel, name, source, sourceLabel, bytes, probe, provenance}], runtime{python,
pythonExists, tool, toolExists}}`; `POST /api/models/probe {id, force}`;
`POST /api/models/import {id | token}`.

**USE FOR SEGMENT.** Writes `segment.params.model = id`, sets dirty, saves the graph
immediately, and selects the `segment` node — so the panel and the runner cannot disagree
about which model is bound.

**Notes.** Under 1150px the whole detail pane is hidden and the body collapses to one
column — the model card, `USE FOR SEGMENT` and the runner line become unreachable.

---

#### 26. Input picker modal (`public/input-picker.js`)

**Purpose.** A path param is *chosen*, never typed. The modal offers exactly the
candidates the param can legally take.

**Anatomy.** `.picker-backdrop` (fixed, `rgba(0,0,0,.72)`, centred) →
`section.picker[role="dialog"][aria-modal="true"][aria-label="Choose an input"]`:
`width: min(560px, 100vw − 32px)`, `max-height: min(560px, 100vh − 60px)`,
`padding: 14px 16px 12px`, `gap: 10px`, `--panel` on `--hair-2`, radius 3px,
shadow `0 24px 60px rgba(0,0,0,.8)`.
- `.picker-head` — `<NODE LABEL> · INPUT` `.section-label` over `.picker-slot` (the active slot's label, 12px), and a `.picker-close` `×` (18px, `--dim` → `--text`, `aria-label="Close"`).
- `.picker-slots` — hidden when the node has fewer than 2 slots; otherwise a wrapping row of `.picker-slot-chip` buttons (600 8px mono, `0.1em`, `--hair` border, radius 2px; `.active` → `--text` text and border) to switch slots without closing.
- `.picker-search` — `type="search"`, placeholder `SEARCH CANDIDATES…`, `--panel-2` on `--hair`, radius 2px, 10px mono; `:focus` → white border. Focused on open.
- `.picker-list[role="listbox"]` — `flex: 1`, `min-height: 120px`, scrolls. Group headers are `.picker-group.section-label`, **sticky at `top: 0`** on a `--panel` backing.
- `.picker-row[role="option"]` — grid `minmax(0,1fr) auto`, `gap: 3px 10px`, `padding: 7px 8px`, transparent 1px border with a `--hair` bottom rule: `<b>` name (500 11px sans, ellipsised, `title` = the full path/id), a right-aligned `.picker-badges` group, and a `<small>` detail spanning both columns (8px mono, `--dim`). `:hover` → `--text` on `--panel-2`; `.selected` → `--text` and a full `--text` border.
- `.picker-foot` — top hairline: `.picker-note` (8px, `--dim`; `.error` → `--armed`) and `.picker-actions` = `CHOOSE FILE…`, `CANCEL`, `USE` (`.tool.primary`, disabled until something is selected).

**Badges.** `.picker-badge` — 600 7.5px mono, `0.08em`, `--hair` border, radius 2px:
`<ROLE>` (`.role`, `--text-2`), `<PROVIDER>`, `IN SITE` (`.ok`, `--text` on `--hair-2`),
and for a model slot `UNUSABLE` (`.warn`) when the probe does not report `supported`.

**Candidate groups**, deduped in this precedence order:

| Slot kind | Groups |
| --- | --- |
| `video` / `srt` | `BOUND IN THIS SITE` (from `graph.inputs`), `LAST BROWSED TAKE` (the current source list + its related items), `RECENT` (localStorage) |
| `model` | `MODEL REGISTRY` — every model by id, detail `<source label> · <task> · <n> classes` or `REFUSED · <reason>` or `UNPROBED` |
| `poses-site` | `RECONSTRUCTION TREES` — from `GET /api/sites/poses`, `<name> (this site)` for the current one, detail `<n> images · <path>` |

Acceptance: a `video` slot takes any `.mov/.mp4/.m4v/.webm/.mkv` **or** anything whose
role is one of `xt2, color, video, z30, thermal`; an `srt` slot takes `.srt` **or**
role `srt`/`metadata`.

**States.** No candidates → `NO CANDIDATES — USE CHOOSE FILE…` (`.feed-empty.mono`).
Note line during work: `CHOOSING…`, `IMPORTING <names>`, `BINDING…`, `<n> SELECTED ·
<names>`, or the error in `.error`. `USE` is disabled while nothing is selected and while
binding.

**Multi-select.** Only the `mcap-merge` `videos` slot sets `multiple: true` (and the
`ADD VIDEO…` button passes it explicitly). In that mode a row toggles rather than
replacing the selection, and the result is handed to the videos list, which owns the
write.

**Positioning.** When opened from a click with real coordinates, the panel is switched to
`position: fixed` and anchored at `(x + 12, y − 20)` clamped 8px inside the viewport;
otherwise it stays centred. `(0,0)` — what a synthetic click reports — is explicitly not
treated as an anchor.

**Dismissal.** Escape (capture-phase), the `×`, `CANCEL`, or a `pointerdown` on the
backdrop itself.

**CHOOSE FILE… fallback.** Model slots require Electron (`native picker is Electron-only
— put the file under a model root and RESCAN`). Otherwise Electron's `pickSources()` is
used, and in a browser a synthetic `<input type="file">` with
`accept=".srt"` or `.mov,.mp4,.m4v,.webm,.mkv` uploads through
`POST /api/sources/upload`.

**Notes.** Choosing writes the param **and** the `graph.inputs` provenance row on exactly
the contract USE TAKE and COMBINE write, then saves. A remembered "recent" entry that
claims to be in the site but is no longer in `graph.inputs` is downgraded to
`imported: false`, so it re-imports rather than binding a path the runner would refuse.
Recents are per site *and per kind*, newest-first, max 8.

---

#### 27. Node context menu (`public/context-menu.js`)

**Purpose.** Act on a stage where you are, instead of clicking into the inspector.

**Anatomy.** A full-screen `.node-menu-layer` (`z-index: 55`) holding
`nav.node-menu[role="menu"][aria-label="<label> actions"]` — `min-width: 210px`,
`padding: 6px 0`, `--panel` on `--hair-2`, radius 3px, shadow `0 18px 44px
rgba(0,0,0,.85)`. First a `.node-menu-head` (the node label, uppercased, 8px, `0.16em`,
`--dim`), then items and `hr.node-menu-sep` rules.

**Items** — every entry is **always present**; one that cannot act is disabled and says
why in its `title`, because a menu that changes shape per node teaches nothing:

| id | Label | Enabled when |
| --- | --- | --- |
| `settings` | `SETTINGS / TWEAK…` | always |
| — | *separator* | |
| `run` | `RUN` | the node has a runner and no job is running |
| `run-from-here` | `RUN FROM HERE` / `RUN FROM HERE (<n> STAGES)` | runnable, not running, and something is downstream |
| — | *separator* | |
| `clear-outputs` | `CLEAR OUTPUTS…` (`.danger`) | runnable, not `viewer`, not running |
| `open-outputs` | `OPEN OUTPUTS` | always |
| — | *separator* (segment only) | |
| `choose-model` | `CHOOSE MODEL…` | segment only, always |

Disabled reasons, verbatim: `<id> has no runner`, `a job for this stage is already
running`, `nothing downstream of this stage`, `<id> writes no outputs of its own`,
`a job for this stage is running`.

**Item styling.** 600 9px mono, `0.1em`, `padding: 7px 12px`, `--text-2`;
`:hover:not(:disabled)` and `:focus-visible` → `--text` on `--panel-2` with `outline: 0`;
`:disabled` → `--faint`, `cursor: default`; `.danger:hover` → `--armed`.

**Behaviour.**
- Positioned with `clampToViewport(x, y, w, h, innerWidth, innerHeight, pad = 8)`.
- The first enabled item is focused on open. `ArrowDown`/`ArrowUp` cycle enabled items (wrapping); `Escape` closes (capture-phase, `stopPropagation`). A `pointerdown` outside the menu closes it. The layer suppresses its own `contextmenu`.
- `RUN FROM HERE` runs `runnableChain()` — Kahn over the reachable induced subgraph, so a diamond (`georef` and `depth` both into `train`) runs `train` last, exactly once; anything a cycle held back is appended rather than dropped. The chain selects each node as it runs and **stops at the first failure**.
- `CLEAR OUTPUTS…` first `GET /api/outputs/clear?nodeId=` for a plan, then shows a **native `window.confirm`** carrying every line before anything goes:
  ```
  CLEAR OUTPUTS · <label>

  DELETE images/frame_0001.png · 1.2 MB
  DELETE .frames.done (the done marker)
  KEEP inputs/…
  REFUSED <path> · <reason>

  This cannot be undone.
  ```
  Then `POST /api/outputs/clear {nodeId}` and a report of `CLEARED <ID> · <n> path(s) + <n> marker(s)` into the RUN LOG. A refused plan reports `CLEAR REFUSED · <reason>`; an empty one reports `nothing on disk to clear — this stage has not written anything here`. The server re-derives the plan on POST, so a doctored body cannot widen the delete, and refuses with 409 while a job for that stage is running.

**Notes.** The `window.confirm` is the only native dialog in the app and the only place
the house style breaks. Replacing it with an in-app dialog is an obvious overhaul target —
but the *content* (an itemised delete list before any delete) must survive.

---

#### 28. Status system (dots, chips, words)

**Purpose.** One vocabulary, four tones, every surface — so the same state never reads
two ways in two places.

**Mapping** (`public/status.js`, pure and test-pinned):

| Server status | Tone | Label | Colour |
| --- | --- | --- | --- |
| `idle` | `idle` | `IDLE` | `--faint` dot, `--dim` text |
| `ready` | `live` | `LIVE` | `--live` |
| `done` | `live` | `DONE` | `--live` |
| `running` | `busy` | `RUNNING` | `--busy`, blinking |
| `failed` | `failed` | `FAILED` | `--armed` |
| anything else | `idle` | the status uppercased, else `IDLE` | dim |

`ready` maps to `live` **on purpose**: the server only emits it for the `viewer` node and
it means "a trained splat or mesh is on disk and can be rendered" — the rendered case, not
the waiting case. Note the OUTPUT surface's own `STATUS_LABEL` in `output-report.js`
prints `ready` as the word **`READY`** while `status.js` prints `LIVE`; both paint the
same green. That is a real inconsistency, deliberately recorded here.

**Surfaces.** `.status-dot` (6px circle) in the stage chip, the canvas node head and the
legend; `.node-status` (the word in a node's body); `.status-chip` (the inspector badge
and the OUTPUT head and the report roll-up) — 600 8px mono, `0.16em`, uppercase,
`padding: 3px 7px`, `--hair-2` border; `live` = black on green, `busy` = black on orange
(blinking), `failed` = white on red, `idle` = `--dim` text on the plain border.

**Poll cadence.** `pollDelay()` returns **900 ms** while anything is `busy`, **5000 ms**
when quiet.

---

### States and Interactions

**Per-element state table**

| Element | State | Behaviour |
| --- | --- | --- |
| `.tool` | hover | border `--hair-2`, text `--text` |
| `.tool` | disabled | `opacity: .28`, `cursor: default` |
| `.tool.active` | on | white fill, black text |
| `.tool.primary` | hover (enabled) | white fill, black text |
| `#run-btn` | selected node has no `run` | disabled (true for `viewer`, the boot selection) |
| `#save-btn` | dirty | `● SAVE GRAPH` + `.active`; clean → `SAVED` |
| `#mode-btn` | operate | label `OPERATE`, `.active` removed, all `.port` hidden |
| `#pipeline-name` | dirty | `●` prefix and colour lifts to `--text` |
| `.file-item` | hover (enabled) | **inverts** to black-on-white |
| `.file-item` | disabled | `opacity: .34` |
| `.node` | hover / selected / live / busy / failed | see *Node card* |
| `.node-head` | `:active` | `cursor: grabbing` |
| `.port.in.pickable` | hover | fills white |
| `.port` | operate mode | `display: none` |
| `.edge` | hover | stroke `#fff`, width 2.5 |
| `#graph-canvas` | panning | `.grabbing`, `cursor: grabbing` |
| `.stage-chip` | hover / selected / tone | see *Stage bar* |
| `.pane-tab` | hover / active | `--text-2` / `--text` + white underline |
| `select` | disabled | `opacity: .35` |
| every underline input | focus | `border-color: #fff` |
| `.inspector-thumb` | hover / selected | white border |
| `.param-chip` | empty | `--dim`, **dashed** border, `CHOOSE <LABEL>…` |
| `.param-chip` | hover | border `--hair-2` |
| `#params-form` | after `SETTINGS / TWEAK…` | `.flash` for 900 ms, scrolled into view, first control focused |
| `.source-item` | hover / selected | `--text` on `--panel-2` |
| `.source-item` | unsupported file clicked | reason to `#transfer-state` in `.error`; not selected |
| `.slot-send` | after choosing | resets to `→` |
| `#use-source` | no selection / mid-import | disabled |
| `#use-source` | take has >1 member | label `USE TAKE`, else `USE IN PROJECT` |
| `#rename-area` | no selection or blank area | disabled |
| `#feed-timeline` | bag or deferred capture, or zero duration | disabled |
| `#combine-assemble` | blocking readiness or busy | disabled; `title` carries the reasons |
| `#combine-assemble` | verdict `no-overlap` | label `ASSEMBLE (FORCED)` |
| `.combine-slot-clear` | hover | text + border `--armed` |
| `.combine-chip` | active | `--text` text and border |
| `.model-row` | hover / selected | `--text` on `--panel-2` |
| `#model-use` | unprobed / unsupported / busy | disabled with an explanatory `title` |
| `#model-probe` / `#model-import` | no selection / busy / already local | disabled |
| `.picker-row` | hover / selected | `--panel-2` / full `--text` border |
| `.picker-use` | nothing selected | disabled |
| `.node-menu-item` | hover / focus-visible | `--text` on `--panel-2`, `outline: 0` |
| `.node-menu-item` | disabled | `--faint`, `title` = the reason |
| `.node-menu-item.danger` | hover | `--armed` |
| `.video-controls button` | first/last row | `↑`/`↓` disabled, `--faint` |
| `.splitter` | hover or dragging | `::after` fills `--hair-2` (120 ms) |
| `.output-art-link` | hover | underline turns white |
| `#report-copy` | after copy | `COPIED` for 1600 ms, or `SELECT ABOVE` on clipboard failure |
| `#thermal-btn` / `#depth-btn` | on | filled amber / `#7ec8ff`, black text, `✓` appended |

**Keyboard**

| Key | Where | Effect |
| --- | --- | --- |
| `Escape` | node context menu | closes (capture-phase listener, `stopPropagation`) |
| `Escape` | input picker | closes (capture-phase) |
| `Escape` | any FILE dialog | closes (a `{once: true}` document listener registered per dialog) |
| `Escape` | REPORT overlay | closes, when the overlay is not `hidden` |
| `ArrowDown` / `ArrowUp` | node context menu | cycle the enabled items, wrapping |
| `Enter` | SAVE AS name field | submits the form |
| Tab | everywhere | native order only — see *Accessibility Notes* |

There is **no** keyboard model for the canvas, the stage bar, the artifact viewer, GEO, or
any of the drawers beyond native tabbing. No shortcuts (no ⌘S, no ⌘O, no space-to-pan).

**Right-click targets.** `.node` on the canvas; any `[data-node-id]` in the stage bar.
Both open the node context menu at the pointer. The menu layer suppresses its own
context menu; everywhere else the native browser menu appears.

**Drag**

| Gesture | Target | Behaviour |
| --- | --- | --- |
| Left-drag | canvas background | pan; `.grabbing` while held |
| Wheel | canvas | zoom about the pointer, `k ∈ [0.25, 2.2]` |
| Left-drag | `.node-head` (edit mode) | move the node; live edge redraw; sets dirty |
| Left-drag | `.port.out` (edit mode) | draw a wire; drop on a `.node` to link |
| Double-click | `.edge` (edit mode) | delete that edge; sets dirty |
| Double-click | any splitter | reset that pane to its stylesheet default |
| Left-drag | any splitter | resize; persisted on pointer-up |
| Drag a file **into** the app | — | **not implemented** — see *Known Debt* |

**Persistence**

| Key | Scope | Holds |
| --- | --- | --- |
| `arachnid.splat-studio.feeds-open` | app | `"1"` / `"0"` — the FEEDS drawer's last explicit open state |
| `arachnid.splat-studio.layout:<site>` | per site | `{"inspector": px, "feeds": px, "viewer": px, "stage-bar": px}` |
| `arachnid.splat-studio.picker-recent.<site>.<kind>` | per site, per slot kind (`video`, `srt`, `model`, `poses-site`) | newest-first array of up to 8 candidate objects |

Every read and write is wrapped in `try/catch` — a private window loses the memory, never
the feature. Everything else persists **server-side**: `<site>/studio-graph.json`
(graph + inputs + combine), `<site>/pipelines/*.json` and the app library's
`pipelines/*.json` + `recent.json`, `<site>/inputs/*` plus `*.source.json` provenance
sidecars, `jobs/<id>.json` + `<id>.log`, and the model registry's probe cache.

---

### Responsive Behavior

**The app is desktop-only, and only one breakpoint exists.**

`@media (max-width: 1150px)`:
- `--inspector-w` becomes a flat `380px`.
- `.stage-bar .legend { display: none }` — the status key disappears.
- `.toolbar .tool:not(.primary) { display: none }` — **FILE, EDIT, FIT, FEEDS, REPORT, MODELS and SAVE GRAPH all vanish**; only `▶ RUN` survives. There is no overflow menu. Below 1150px the app cannot open a pipeline, toggle mode, fit the graph, open FEEDS or MODELS, open the report, or save the graph from the top bar. (FEEDS can still be reached if it happens to be open; MODELS cannot be reached at all except through the segment inspector's `MODELS…` button.)
- `.feeds-body { grid-template-columns: 280px 1fr }` and `.recent-inputs { display: none }` — RECENT INPUTS is gone.
- `.models-body { grid-template-columns: 1fr }` and `.model-detail-pane { display: none }` — the model card, `USE FOR SEGMENT` and the runner line are gone.

**Minimum sensible viewport.** Electron enforces `minWidth: 1080, minHeight: 700`, which
is already inside the broken band. In practice the app wants **≥1150 px wide** for a
complete toolbar and **≥1400 px** to be comfortable: the FEEDS body alone asks for
`300 + 420 + 150 = 870px` of minimums plus two hairlines and 36px of padding, and the
inspector takes another 380–430.

**What breaks below the floor.** Under ~1080px (browser only): the FEEDS grid columns
overflow their container and the drawer scrolls horizontally in a way nothing accounts
for; the `.combine-slots` auto-fit grid collapses to one column and the tray's 60%
max-height starts clipping; `.feed-card.wide` / `.map` fall back to their `52vw`/`58vw`
minimums and the strip becomes a long horizontal scroll. Under ~700px tall the FEEDS
drawer's `min(var(--feeds-h), calc(100vh − 110px))` squeezes the source list to nothing
and the splitter's own 180px minimum starts fighting it.

There are **no** mobile, tablet, touch or portrait considerations anywhere in the CSS or
the JS. Pointer events are used throughout (so a stylus or touch drag technically works),
and `.splitter` sets `touch-action: none`, but nothing else is sized or spaced for touch —
the smallest hit targets are 20×20 (`.video-controls`), and most chips and badges are
smaller than that.

---

### Edge Cases

| Case | What happens today |
| --- | --- |
| **Empty site** (fresh directory) | `/api/state` returns no artifacts and every node `idle`; the stage bar is all dim; the artifact select holds only `Load artifact…`; `graph.inputs` is empty so RECENT INPUTS reads `NONE` and the FEEDS drawer **opens by default** (`feedsOpenDefault` with no memory and zero inputs) |
| **No inputs on a node** | The PRE/POST panes read `no matching inputs yet` / `no matching outputs yet`; the videos list reads `NO VIDEOS · ADD ONE, OR BIND A TAKE FROM FEEDS`; the OUTPUT artifacts block reads `nothing on disk matches this stage's post bindings` |
| **No GEO key** | Supported state, not an error: `hasKey: false` → the 3D view falls back to a graticule under the track and 2D to the OSM raster; `.geo-note` reads `NO TILES KEY — GRATICULE + OSM FALLBACK`; `#geo-status` says `NO TILES KEY`; attribution credits OpenStreetMap in 2D and is empty in 3D. Never a blank panel and never a fabricated globe |
| **GEO key rejected / expired** | `load-error` at the tileset root → the graticule comes back, `.geo-note` reads `TILES REFUSED (<status>) — CHECK SPLAT_STUDIO_GOOGLE_TILES_KEY`, attribution is cleared |
| **No site origin** | `NO SITE ORIGIN — RUN GEOREF` and an inert controller reporting `0 POSES` |
| **No model probe** | The row reads `UNPROBED` / `press PROBE to load it once`; the card's last field is `PROBE: not taken — this card shows only what the file system knows`; `USE FOR SEGMENT` stays disabled; the segment inspector line goes `.warn` |
| **Unsupported model** | Probe tone `unsupported` → `UNSUPPORTED` in `--warn` with the server's reason; the picker adds an `UNUSABLE` badge but still lists it; `USE FOR SEGMENT` stays disabled |
| **Probe failed** | `PROBE FAILED` in `--armed` with the reason |
| **No-overlap takes** | The verdict chip goes red with `<slot> and <slot> are <n> s apart — they are not one recording`; assembling is *still allowed*, the button relabels `ASSEMBLE (FORCED)`, and `graph.combine` records `forced: true` + `forcedAt` |
| **Fewer than two clocks** | `CLOCK UNVERIFIED` in amber; the per-slot badge says `MTIME (WEAK)` or `NO CLOCK` so it is visible *why* |
| **Very large PLY** | Above `MAX_SPLAT_POINTS = 2,000,000` the reader subsamples by a uniform stride and the status line says `showing <n> of <total> splats (subsampled)` — **never a silent thin**. Progress is reported by real streamed bytes and then by parsed splats |
| **Trained 3DGS PLY** | Detected from the header (`f_dc_0..2` present, no `red/green/blue`) and parsed by `gaussian-ply.js` rather than three's `PLYLoader` — the stock loader finds no colour property and drew nothing. SH band-0 is converted to RGB with `SH_C0 = 0.28209479…` |
| **PLY with no colour at all** | Filled with a flat `(0.75, 0.78, 0.82)` grey |
| **Long names** | Truncation is `overflow: hidden; text-overflow: ellipsis; white-space: nowrap` on: `.pipeline-name` (max 240px), `#site-path`, `.node-title`, `.stage-chip b`/`small`, `.source-item span`, `.feed-preview-head strong` (max 480px), `.feed-card header strong`, `.combine-slot-body b`, `.combine-bound-row span`, `.model-row span`/`small`, `.model-root span`, `.picker-row b`, `.video-name`, `.param-chip`, `.source-path`. Everything path-shaped that *must* stay readable instead uses `overflow-wrap: anywhere` (`.pane-body`, `.output-table td`, `.output-gate-id`, `.metric-reason`, `.output-note`, `.model-field span`, `.model-runtime`, `.picker-note`, `.picker-row small`, `.video-detail`, `.recent-input-list`, `.log`). Where a name is truncated, the full value is on the element's `title` |
| **Missing artifacts** | Nothing is invented: a metric with no file renders `—` plus the server's `reason` naming what is missing; a gate with an unmeasurable clause is `partial`, never `pass`; a stage that never ran is `not-run` |
| **Server down / refreshState fails** | `refreshState()` throws inside the poll loop, which catches it, logs `state refresh failed` to the **browser console**, and reschedules. **There is no user-visible indication** — the stage bar simply stops updating and `#health` keeps whatever it last said. If the server is down at boot, `boot()` rejects: `#health` reads `error` and the RUN LOG reads `Startup failed: <message>`. Restarting the server mid-session therefore produces a stream of silent console errors until it comes back. |
| **A fetch inside a component fails** | Each component has its own line: `#source-status` → `SOURCE API ERROR · …`; `#transfer-state` → `PREVIEW FAILED · …`; `#models-status` → the message in red; `#geo-status` → `GEO FAILED`; the OUTPUT pane → `output read failed: …`; everything else → the RUN LOG |
| **Stale graph params** | `PUT /api/graph` runs `normalizeGraph`, which merges the submitted graph over `default-graph.json` and applies `migrateParams`: `mcap-merge` folds legacy `color`/`z30`/`thermal` into `videos[]` and deletes the old keys; `segment` renames `tileSize` → `tile` and drops `modelVersion`. Unknown keys are **kept** (several nodes carry dynamic params like `group` and `area`). Unknown node ids and edges touching them are dropped |
| **Unknown `where`** | Silently reverted to the node's default |
| **`graph.inputs` outside `inputs/`** | Filtered out entirely by `normalizeGraph`; `..` is refused; the list is capped at 100 |
| **A picked "recent" file that has gone** | Downgraded to `imported: false` so it re-imports rather than binding a path the runner would refuse |
| **Duplicate video path** | `addVideos` refuses with `already in the list` |
| **More than 8 videos** | Refused with `the list carries at most 8 videos`; `ADD VIDEO…` disables at 8 |
| **A clear while a job runs** | The server returns 409 `clear refused: a <node> job is still running`; the menu item is already disabled in that state |
| **Remote target with no host** | The submit returns 409 and the job is marked failed with `Remote host unset. Set SPLAT_STUDIO_<TARGET>_HOST.` |
| **A `.bag` that will not index** | Falls through to the deferred card carrying the reason, and stays importable: `BAG INDEX FAILED · <reason> · STILL IMPORTABLE` |
| **A pipeline saved in another site** | Its recent row is disabled with an explanatory title; library-scoped recents stay openable |
| **A name that slugs to nothing** | The server refuses the pipeline write; the error replaces the dialog's note in red |

---

### Animation / Motion

Every animation and transition in the app. There are **six**, total.

| Name | Target | Definition | Purpose |
| --- | --- | --- | --- |
| `status-blink` | `.status-dot.busy`, `.node-status.busy`, `.status-chip.busy` | `@keyframes { 0%,100% { opacity: 1 } 50% { opacity: .18 } }`, `900ms steps(1, end) infinite` | A job is running now. `steps(1, end)` makes it a hard on/off, not a fade — it reads as an instrument, not a pulse |
| `status-blink-edge` | `.node.busy` | `@keyframes { 0%,100% { border-color: var(--busy) } 50% { border-color: var(--hair-2) } }`, `900ms steps(1, end) infinite` | The same beat on a node card's **border only** — a whole card flashing at 0.18 opacity makes its own text unreadable while you watch a job |
| `params-flash` | `.params-form.flash` | `@keyframes { 0% { box-shadow: inset 0 0 0 1px var(--text) } 100% { box-shadow: inset 0 0 0 1px transparent } }`, `0.9s ease-out` | "Here is the form you asked for" after `SETTINGS / TWEAK…`. The class is also removed by JS after 900 ms |
| splitter feedback | `.splitter::after` | `transition: background 120ms ease` | The handle fades to `--hair-2` on hover and while `body.splitting` |
| drawer open/close | `.feeds-drawer` | `transition: transform 160ms ease` between `translateY(0)` and `translateY(calc(100% + var(--stage-bar-h) + 2px))` | The only "modal open" motion in the app |
| smooth scroll | `#params-form` | `scrollIntoView({block: "center", behavior: "smooth"})` | Paired with the flash |

**Everything else is instantaneous.** The picker, the node menu, the FILE menu, the FILE
dialogs, the REPORT overlay and the GEO expand all appear and disappear with no transition
at all. `.tool`, `.stage-chip`, `.node`, `.source-item`, `.model-row`, `.picker-row` and
every other hover state changes with no `transition` property — **unspecified — inherits**
the browser default of none.

**`prefers-reduced-motion: reduce`** is handled, once, and only for the blink:
```css
.status-dot.busy, .node-status.busy, .status-chip.busy, .node.busy { animation: none; }
.status-dot.busy { box-shadow: 0 0 0 2px rgba(255, 149, 0, 0.35); }
```
The meaning is kept — a running stage stays solid orange and the dot grows a ring instead
of pulsing. `params-flash`, the drawer transform and the splitter transition are **not**
covered by the media query; a rebuild should cover them.

**Continuous rendering (not CSS).** The artifact viewer runs an unconditional
`requestAnimationFrame` loop with `OrbitControls` damping, forever, whether or not
anything is loaded. The GEO panel runs `rAF` **plus** a 40 ms `setInterval` watchdog that
steps the frame if `rAF` has not fired in 120 ms (the tiles renderer can starve the main
thread, and a hidden panel throttles `rAF` to zero). Both are real battery cost and worth
revisiting.

---

### Accessibility Notes

**What exists today**

| Present | Where |
| --- | --- |
| `role="separator"` + `aria-orientation` + `aria-label` | all four splitters (`Resize inspector`, `Resize capture drawer`, `Resize artifact viewer`, `Resize stage bar`) |
| `role="tablist"` / `role="tab"` | `.pane-tabs` and its two buttons |
| `role="dialog"` + `aria-modal="true"` + `aria-label="Choose an input"` | the input picker panel |
| `role="menu"` + `aria-label="<node> actions"` + `role="menuitem"` | the node context menu |
| `aria-haspopup="menu"` + `aria-expanded` | the FILE button |
| `aria-expanded` | `#feeds-btn`, `#models-btn`, `#combine-btn` (which also has `aria-controls="combine-tray"`) |
| `role="listbox"` / `role="option"` | `#source-list` + its rows, `#model-table`, `.picker-list` + `.picker-row` |
| `role="group"` + `aria-label="Geo view mode"` | the GEO 3D/2D pair |
| `aria-label` on regions | `Editable pipeline graph`, `Pipeline stages`, `Capture source browser`, `Model registry`, `Site run report`, `Combine feeds into one assembly`, `Source provider`, `Model actions`, `Source timeline` |
| `aria-label` on icon buttons | `#feeds-close` (`Close feeds`), `#models-close` (`Close models`), `.picker-close` (`Close`) |
| `aria-hidden="true"` | `.dotmark`, `#edge-layer` |
| `role="img"` + `aria-label` | the train growth chart SVG (`gaussian count against training iteration`) |
| `title` as the reason a control is disabled | node menu items, `#model-use`, `#combine-assemble`, disabled recent rows, `.port.in` |
| `:focus-visible` styling | `.node-menu-item` **only** |
| Focus management | node menu focuses its first enabled item and traps arrow keys; the picker focuses its search; SAVE AS focuses its name input; `SETTINGS / TWEAK…` focuses the first control in the params form |
| Escape dismissal | node menu, picker, FILE dialogs, REPORT overlay |
| Reduced motion | the status blink only |

**What is missing — be explicit, this is a handoff**

1. **No focus ring anywhere except `.node-menu-item`.** Every other button, input and
   select uses the UA default outline over a near-black background, and several rules
   (`outline: 0` on inputs and selects) remove it outright. Tabbing through the app is
   effectively invisible.
2. **No focus trap.** The picker declares `aria-modal="true"` but Tab escapes it into the
   page behind. The FILE dialogs, the REPORT overlay and the node menu are the same. No
   focus is restored to the trigger on close.
3. **`role="listbox"` without the rest of the pattern.** `#source-list`, `#model-table`
   and `.picker-list` are listboxes made of `<button>`s with no `aria-selected`, no
   `aria-activedescendant`, no `tabindex` management and no arrow-key navigation.
4. **`role="tablist"` without `aria-selected`, `aria-controls` or `tabindex`
   roving.** The panes are toggled with the `hidden` attribute, which is correct, but the
   tabs do not announce which is active.
5. **The canvas is entirely unreachable by keyboard.** Nodes cannot be selected, moved,
   wired or unwired; edges cannot be deleted; there is no pan or zoom without a pointer.
   The graph — the primary surface of the app — is pointer-only.
6. **No live regions.** `#health`, `#transfer-state`, `#combine-progress`,
   `#viewer-status`, `#geo-status`, `#models-status`, `#source-status` and the RUN LOG all
   change asynchronously with no `aria-live`, so a screen reader is never told a job
   finished, an import completed or a preview failed.
7. **Status is colour-plus-motion.** The four tones are distinguished by hue and by a
   blink. The stage chip and the OUTPUT chips do carry the status *word* as text, which
   rescues most cases — but the canvas node's `.status-dot`, the legend swatches and the
   `.metric-mark` (`✓`/`✗`/`·`) rely on colour alone, and the `.status-dot` has no
   accessible name at all.
8. **Contrast.** `--dim` (`rgba(255,255,255,.42)`) on `--bg` is roughly 4.0:1 — under
   WCAG AA for normal text, and it is used at **8px** for most labels in the app.
   `--faint` (`.18`) is around 1.9:1 and is used for real content (`.combine-slot-empty`,
   disabled menu items). The 7px and 7.5px badges are below any reasonable minimum size.
   A rebuild should treat the whole small-mono label layer as the primary accessibility
   debt.
9. **Native `window.confirm`** for CLEAR OUTPUTS — accessible, but stylistically and
   behaviourally out of band with everything else.
10. **No skip links, no landmarks beyond the implicit `header`/`main`/`footer`, no
    `lang` variation, no reduced-transparency handling, no forced-colors handling.**
11. **Inputs rely on adjacent text, not `<label for>`.** Several are wrapped in a
    `<label>` (params fields, combine rate fields, the WHERE select, the AREA field) which
    is fine; but `#source-search`, `#artifact-select`, `#feed-timeline` (has an
    `aria-label`), `.picker-search` and `.combine-recon` have placeholder text as their
    only name.
12. **`.inspector-scrub` and `.output-scrub` range inputs** have no accessible name and no
    `aria-valuetext`, so a scrubber announces "slider, 41" and nothing about the frame.

**Focus order today** follows DOM order, which is: brand → toolbar (FILE, EDIT, FIT,
FEEDS, REPORT, MODELS, SAVE GRAPH, RUN) → canvas (nodes are not focusable, so it is
skipped entirely) → inspector (WHERE select → tabs → PRE/POST controls → artifact select
→ THERMAL → DEPTH → GEO controls → MODEL button → params → log) → stage bar chips →
FEEDS drawer (provider tabs → source tools → rows → take controls → COMBINE tray) →
REPORT overlay → MODELS drawer. Overlays are appended to `document.body`, so they land
**after** everything in tab order regardless of where they visually sit.

---

### Data & API Contracts the UI depends on

Every `/api/*` call the browser makes, plus the static routes it relies on.

| Method + path | Called from | Purpose | Response shape (summary) |
| --- | --- | --- | --- |
| `GET /api/health` | `boot()` | Is the backend up, and which site | `{ok, site, port, bindings[], dryRun}` |
| `GET /api/graph` | `boot()` | The current site graph | `{version, site, bindings{}, nodes[], edges[][], inputs[], combine?}` |
| `GET /api/graph?defaults=1` | FILE ▸ NEW | The pristine shipped graph | same shape, from `graph/default-graph.json` |
| `PUT /api/graph` | SAVE GRAPH, every auto-commit (`saveGraph`), `applyGraph` | Normalise, migrate and persist to `<site>/studio-graph.json` | the normalised graph |
| `GET /api/targets` | `boot()` | Dispatch targets | `dispatch/targets.json` verbatim — **fetched at boot into `state.targets` and then never read by any UI code**; the server resolves `where` on its own at submit time |
| `GET /api/state` | `refreshState()`, every 900 ms/5 s | Per-stage status and the artifact list | `{site, nodes:[{id, status, where, gate, doneFlag, bindings:{pre[], post[], patterns}}], artifacts:[{path, bytes, mtime}]}` |
| `GET /api/pipelines` | FILE menu open, and after every save/open | Catalogue + recent | `{site, appDir, pipelines:[{scope, name, savedAt, bytes, path}], recent:[{site, scope, name, at}]}` |
| `GET /api/pipelines/:scope/:name` | FILE ▸ OPEN, recent row | Read one pipeline | `{scope, name, graph, recent[]}` |
| `PUT /api/pipelines/:scope/:name` | FILE ▸ SAVE / SAVE AS | Write one pipeline | `{scope, name, path, bytes, savedAt, recent[]}` |
| `GET /api/output` | REPORT | Every stage in pipeline order | `{site, siteName, generatedAt, counts{}, gates{}, nodes[<record>]}` |
| `GET /api/output/:nodeId[?tail=N]` | OUTPUT tab (and its 900 ms live tail) | One stage's evidence | `{nodeId, label, where, status, sentinel{flag, at, source}, timings{startedAt, finishedAt, durationMs, reason}, gate{id, verdict, reason, metrics[{label, value, unit, ok, reason}], evidence[], detail}, artifacts{files[{path, kind, bytes, mtime}], groups[{dir, kind, count, bytes}], total, totalBytes, truncated}, job{id, status, error, logPath, startedAt, tail[]}}` |
| `GET /api/outputs/clear?nodeId=` | node menu ▸ CLEAR OUTPUTS | The plan, before anything goes | `{clearable, reason, entries[{path, bytes}], markers[], keeps[], refused[{path, reason}]}` |
| `POST /api/outputs/clear` | node menu ▸ CLEAR OUTPUTS (after confirm) | Execute; 409 while a job runs | `{removed[], markers[]}` |
| `POST /api/dispatch/submit` | RUN, RUN FROM HERE, ASSEMBLE | Start one stage | `202 {id, nodeId, where, target{id, kind, host}, status, createdAt, logFile}`; `409` + the job record when a remote host is unset |
| `GET /api/dispatch/job/:id` | the run poll (400 ms) and the COMBINE poll (500 ms) | Follow a job | `{id, nodeId, where, target, status, createdAt, finishedAt, error, result, logTail[≤80]}` |
| `GET /api/sources` | `refreshSources()` | Provider readiness | `{providers:[{id, ready, detail}]}` |
| `GET /api/sources/:provider/items?prefix=&q=` | source browser | List/search one prefix | `{provider, items:[{id, name, kind, bytes, detail, camera, sourceType, unsupported?, modifiedAt?}]}` |
| `GET /api/sources/:provider/related?id=` | preview, COMBINE probe, video-list probe | The take a file belongs to | `{provider, items[], take{area, title, …}, group{groupId, kind, members[{id, role, roleSource}]}}` |
| `GET /api/sources/:provider/content?id=` | every preview and probe (range-aware) | Stream bytes (`sourceUrl()`) | the file, with `Accept-Ranges`/`Content-Range` |
| `POST /api/sources/import` | USE TAKE, COMBINE fill, picker, CHOOSE FILE, GCS preview cache | Copy into `<site>/inputs/` with a provenance sidecar | `201 {relativePath, provider, sourceId, bytes, camera, role, roleSource, groupId, importedAt}` |
| `POST /api/sources/upload?name=` | browser file input, picker fallback | Upload a local file body | same provenance shape |
| `POST /api/takes/area` | RENAME FOLDER | Rename the take's folder at the source | the updated take record |
| `GET /api/geo/area?lat=&lon=` | AREA suggestion | Reverse geocode | `{area}` (failure is swallowed) |
| `GET /api/geo/config` | GEO mount | Tiles key + origin | `{ok, hasKey, key, keySource, keyEnv, tilesetUrl, attribution, site, origin, note}` |
| `GET /api/geo/track` | GEO mount | The pose track | `{ok, frames[], origin, source, anchor, note}` |
| `GET /api/geo/tile/:z/:x/:y` | the 2D OSM fallback | Proxied raster tile | image bytes, `Cache-Control: public, max-age=86400` |
| `GET /api/bag/frames?provider=&id=&maxWidth=` | `openBagFeed()` | Rosbag1 index + first frames, decoded server-side | `{ok, index{topics[], chunkCount, durationSec, connectionCount, via}, chunksRead, errors[], frames[]}` |
| `GET /api/models` | MODELS panel | Roots, models, runtime | `{roots[{id, label, path, exists}], models[{id, rel, name, source, sourceLabel, bytes, probe, provenance}], runtime{python, pythonExists, tool, toolExists}}` |
| `POST /api/models/probe` | PROBE | Load the file once, out of process | `{id, cached, probe{ok, supported, framework, task, classes[], nclasses, imgsz, architecture, reason}}` |
| `POST /api/models/import` | IMPORT, CHOOSE FILE | Copy into the local registry with a sha256 | `201 {id, sha256, sourcePath, …}` |
| `GET /api/sites/poses` | picker (`poses-site` slot) | Reconstruction trees with a real `sparse_geo` | `{sites:[{name, path, relative, images, self}]}` |
| `GET /artifacts/<relpath>` | PLY loads, image thumbs, JSON/log previews, `seg/summary.json` | Serve a file from inside the site (path-fenced by `safeJoin`) | the file |

**Exists on the server but the UI never calls it:** `GET|POST /api/recent`
(recents arrive inside `/api/pipelines`), `POST /api/lichtfeld/config`,
`GET /api/bag/index`, `GET /api/dispatch/job/:id/log`. Static: `/vendor/three/*` and
`/vendor/3d-tiles-renderer/*` (cached a year), everything else in `public/`
(`Cache-Control: no-cache`, deliberately — heuristic caching used to serve a stale
`studio.js` after an edit).

**Native bridges** (`preload.cjs` → `window.splatStudio`, only in Electron):

| Bridge | IPC | Returns |
| --- | --- | --- |
| `pickSources()` | `sources:pick` | `showOpenDialog({properties:["openFile","multiSelections"], filters:[mcap,bag,bin,mov,mp4,m4v,webm,srt]})` → an array of `{token, name}` authorisation tokens (the renderer never sees a real path) |
| `pickModels()` | `models:pick` | the same for `pt`/`onnx` |
| `isElectron` | — | `true` |

Both IPC handlers `assertTrustedSender(event)` against the studio's own origin. The
window is `contextIsolation: true`, `nodeIntegration: false`, `sandbox: true`,
`webSecurity: true`, denies all `window.open`, and blocks any `will-navigate` off-origin.
Every browser-only code path checks `window.splatStudio?.pickSources` /
`?.pickModels` and degrades to an HTML file input (sources) or an explanatory refusal
(models).

**Graph JSON shape**

```jsonc
{
  "version": 1,
  "site": "/abs/path/to/site",          // stamped by the server on every read/write
  "bindings": { "<nodeId>": { "pre": ["glob", …], "post": ["glob", …] } },  // server-supplied
  "nodes": [{
    "id": "video-ingest",               // one of the ten; anything else is dropped
    "label": "video-ingest",            // editable
    "where": "mac",                     // must be in whereOptions or it reverts
    "whereOptions": ["mac"],
    "params": { … },                    // merged over the defaults, then migrated
    "viewer": { "pre": "video", "post": "frames" },
    "gate": null | "reg≥0.95 · 1 model · reproj≤1.2px",
    "run": "ingest" | null,             // null ⇒ not runnable (viewer)
    "corpus": "docs/…",
    "position": { "x": 60, "y": 55 }    // editor-owned, seeded if absent
  }],
  "edges": [["from", "to"], …],         // deduped, self-edges and unknown ids dropped
  "inputs": [{                          // ≤100, every relativePath under inputs/
    "relativePath": "inputs/DJI_0014.MOV",
    "provider": "s3", "sourceId": "…", "importedAt": "…", "bytes": 0,
    "camera": "xt2", "role": "xt2", "roleSource": "filename",
    "groupId": "tk_… | cb_…",           // tk_ = take engine, cb_ = a COMBINE assembly
    "originGroupId": null, "groupKind": "combine-member | picker | …",
    "combineSlot": "color1" | null,
    "boundNode": "video-ingest"         // defaults to video-ingest if unknown
  }],
  "combine": {                          // written by the COMBINE tray
    "version": 1, "groupId": "cb_…", "poseSource": "srt|reconstruction|both",
    "reconstruction": null, "verdict": "same-take", "verdictDetail": "…",
    "verdictEvidence": ["Δt=120ms"], "forced": false, "forcedAt": null,
    "slots": [{ "slot": "color1", "name": "…", "provider": "…", "sourceId": "…",
                "relativePath": "inputs/…", "role": "xt2", "roleSource": "filename",
                "originGroupId": "tk_…", "startMs": 0, "endMs": 0,
                "timeSource": "srt-recorded-at|file-mtime|none", "detail": {…} }]
  }
}
```

The ten node ids, in declaration order: `video-ingest`, `mcap-merge`, `poses`, `georef`,
`depth`, `train`, `mesh`, `thermal`, `segment`, `viewer`. The fourteen default edges are
listed in `graph/default-graph.json`.

**`.done` and artifact semantics.** `deriveNodeState` reads `<site>/.<name>.done`
markers, where `<name>` is the node's `run` value, its `id`, or one of three aliases
(`video-ingest`→`frames`, `poses`→`colmap`, `georef`→`geo`). `viewer` becomes `ready`
when any `.ply`/`.spz` exists; `train` becomes `done` when a `train/*.ply` or `splat*.ply`
exists. Then the **newest job record for that node** overrides: `running`/`queued` →
`running`, `failed` → `failed` unless the marker already says `done` (so a successful
rerun clears the red from the one before it). `ARTIFACT_BINDINGS` supplies the pre/post
globs per stage; their **order matters** — `mesh/mesh.ply` is listed before
`mesh/**/*.ply` so the real TSDF surface outranks the decimated preview, `depth/**`
before `conf/**` so the post strip's index lines up with the pre strip's, and
`seg/overlay/*.jpg` before the masks for the same reason.

---

### Known Debt / Overhaul Input

**The reviewer's complaints that drove the last round** (`app/UI-TODO.md`, all seven
landed and each names its commit):

| # | Complaint | Fix that shipped |
| --- | --- | --- |
| T1 | The pipeline list was a left rail eating canvas on every screen | Bottom stage bar, one chip per stage in pipeline order — `98c4e03` |
| T2 | Status did not mean the same thing in two places | One vocabulary: green live / orange blinking busy / dim idle / red failed, everywhere — `fa180ea` |
| T3 | A 13" laptop and a 32" display got the same 430px inspector | Four drag handles with per-site persistence and double-click reset — `28267e9` |
| T4 | The app could only ever hold one graph | FILE menu over named pipelines + an app library + recents + a dirty indicator — `78bbd9d` |
| T5 | Every input was a path you typed | Click an input port or a chip → a picker modal listing only the legal candidates, with a CHOOSE FILE fallback — `dea8ce1` |
| T6 | Every action needed a trip through the inspector | Right-click a node (or a chip) → settings / run / run from here / clear outputs / open outputs / choose model — `91b9f9a` |
| T7 | `mcap-merge` had three fixed video slots, so a fourth camera had nowhere to go | One ordered `videos[]` list, N rows, typed by the take engine, with per-row same-take verdicts — `e7fe53f` |

**What is still rough**

1. **Single-take FEEDS vs the N-video list.** T7 gave `mcap-merge` an N-video list, but
   FEEDS still thinks in *one selected item plus its related take*, and the COMBINE tray
   still has exactly **five** slots. The three surfaces now disagree about the same data:
   the node can hold 8 videos, the tray can show 5, and the inspector has to print
   `<n> MORE VIDEO(S) ON THE NODE THAN THE TRAY'S SLOTS SHOW`. This is the single biggest
   structural question for the overhaul.
2. **Drag-in is missing.** T7's brief said "multi-select from feeds, **drag-in**"; the
   drag-in half was never built. There is no drop target anywhere in the app — not on the
   canvas, not on the videos list, not on a COMBINE slot. Files arrive only through the
   browser, the picker, or a native dialog.
3. **`ready` → green is an unsettled decision.** `status.js` maps `ready` to the `live`
   tone with a long comment defending it, and `output-report.js` prints the same status as
   the word `READY` while `status.js` prints `LIVE`. Two different words, one colour, for
   one state. Decide, and make both files agree.
4. **Desktop-only, with one breakpoint that removes function.** Under 1150px the entire
   toolbar except `▶ RUN` disappears with no overflow affordance, and the MODELS card and
   RECENT INPUTS are hidden rather than reflowed. Nothing below 1080px was ever designed.
5. **No keyboard navigation on the canvas.** The primary surface of the app cannot be
   used without a pointer: no node selection, no move, no wire, no delete, no pan, no
   zoom. See *Accessibility Notes* for the rest.
6. **Console noise on server restart.** `refreshState()` failures are caught and logged
   to the console every 5 s with no user-visible indication; restarting the backend
   mid-session leaves the UI silently stale and the console full of `state refresh
   failed`. There is no reconnect state, no offline banner, and `#health` is never
   updated after boot.
7. **The label layer is too small and too dim.** 7–9px monospace at
   `rgba(255,255,255,.42)` is the app's dominant text and it is under AA contrast at a
   size below any reasonable minimum. Every list, chip, badge and table depends on it.
8. **`window.confirm` for CLEAR OUTPUTS** — the one native dialog, stylistically out of
   band.
9. **Edges are re-rendered with `innerHTML` on every pointermove** during a node drag.
10. **Two always-on render loops** (the artifact viewer's unconditional `rAF`, the GEO
    panel's `rAF` plus a 40 ms watchdog) run whether or not anything is visible.
11. **The FEEDS drawer ships `class="open"` in the markup** and is corrected by JS after
    boot — expect a flash.
12. **`#mode-btn` labels the current mode, not the action**, which reads as an
    off-by-one to anyone who expects a verb.
13. **`.geo-host` height is a hardcoded `250px`**, not a token, and unlike the artifact
    viewer it has no splitter — the one pane you cannot resize.
14. **No empty state for "no site selected"** — the server serves exactly one site and
    there is no UI to change it. Site switching is an environment variable and a restart.
15. **Bag decode is first-frame only.** A `.bag` cannot be scrubbed in FEEDS the way an
    indexed MCAP can; the per-chunk timeline exists in `indexBag()` and nothing reads it.

**Do-not-regress checklist** — behaviours the overhaul must keep, whatever the visual
language becomes:

- [ ] **Nothing is ever invented.** An unmeasured number renders as `—` with the reason it is missing. A gate is `pass` only when every clause the app can check passed; an unmeasurable clause makes it `partial`. `not-run` and `no-gate` are distinct verdicts.
- [ ] **Green means a file exists; orange means a job is in flight right now.** Running and failed come from the server's live job record, never from an optimistic guess in the browser.
- [ ] **The blink is the only motion in the shell,** so it means exactly one thing — and `prefers-reduced-motion` keeps the meaning without the motion.
- [ ] **A node card blinks its border, not its contents.**
- [ ] **A destructive action states exactly what goes, before it goes** (the CLEAR OUTPUTS itemised list, including the `.done` marker, the keeps and the refusals).
- [ ] **A path param is chosen, not typed** — and choosing writes the same `graph.inputs` provenance row that USE TAKE and COMBINE write.
- [ ] **A menu entry that cannot act is disabled and says why,** rather than disappearing.
- [ ] **A no-overlap COMBINE is allowed but stamped** `forced: true` + `forcedAt` in `graph.combine`, and the button relabels `ASSEMBLE (FORCED)`.
- [ ] **The clock evidence is visible per slot** (`SRT CLOCK` / `MTIME (WEAK)` / `NO CLOCK`) — mtime is never identity.
- [ ] **A video with no role is refused at assemble time,** never defaulted onto a topic.
- [ ] **A large splat is subsampled with the label saying so** — never a silent thin. Progress is real streamed bytes.
- [ ] **Nothing downloads a capture into the UI to preview it.** An unindexable MCAP says `NO RANGE INDEX · WILL NOT DOWNLOAD THE FILE INTO THE UI`; bags and ATH1 sidecars are decoded out of process; a bag that fails to index is still importable and says why.
- [ ] **The segment scrubber is driven by `seg/summary.json`,** not by pairing `images/*` with `seg/overlay/*` — those misalign at any stride > 1. With no summary the UI says `SEGMENT HAS NOT RUN HERE`.
- [ ] **`USE FOR SEGMENT` is enabled only for a probed, supported model,** and an unprobed model's card says it is unprobed rather than showing a plausible card.
- [ ] **GEO with no key is a supported state,** never a blank panel and never a fabricated globe; tile attribution is rendered whenever tiles are on screen.
- [ ] **Pane sizes persist per site, re-clamp against the current window, and double-click resets to the stylesheet default.**
- [ ] **The stage list is click-safe under a refresh poll** — chips are reordered in place, and clicks are resolved by delegation from the event target.
- [ ] **The FEEDS drawer remembers its state, and defaults to closed once a site has imported inputs.**
- [ ] **Opening a pipeline goes through `PUT /api/graph`,** so normalisation and param migrations run in exactly one place and an older file still loads.
- [ ] **`SAVE` always writes the project graph,** whether or not a named pipeline is open.
- [ ] **Unsaved edits are worth exactly one question,** and only when there are any; dismissing that question any other way means "keep editing".
- [ ] **A recent pipeline from another site is disabled with a reason,** not offered and then failed.
- [ ] **`RUN FROM HERE` runs the chain in dependency order and stops at the first failure,** naming what was not run.
- [ ] **A stale inspector decode never paints over the current selection** (the generation counter).
- [ ] **The report survives a clipboard refusal** by rendering into the page.
- [ ] **Every truncated name carries its full value in a `title`.**
- [ ] **Every `localStorage` read and write is wrapped** — a private window loses the memory, never the feature.

---

*Written 2026-09-03 against `main` @ `cab9c09`. Nothing in this document was inferred from
intent; where the code is silent, this document says so.*
