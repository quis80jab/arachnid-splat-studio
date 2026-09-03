# UI TODO — 2026-09-03 (from Ben's review)

Tick items as they land; each ticked item names its commit.

## Shell / layout  (branch `feat/ui-shell`)
- [x] **T1 Bottom bar, not left rail.** The pipeline node list leaves the left rail and becomes a compact bottom bar (one chip per stage, in pipeline order). Left side is reclaimed for canvas. — `98c4e03`
- [x] **T2 Status colours.** Chip + canvas node status: **green** = live/rendered/done, **orange blinking** = processing/running, dim = idle, red = failed. Same semantics everywhere (bottom bar, canvas node, inspector badge). — `fa180ea`
- [x] **T3 Adjustable windows.** Inspector width, feeds/combine drawer height, viewer height, and the bottom bar are drag-resizable with persisted sizes (localStorage per site); double-click a splitter resets. — `28267e9`
- [x] **T4 Open / Save / Save As / Recent pipelines.** Pipeline = graph JSON (`studio-graph.json` + named pipeline files under `<site>/pipelines/` and an app-level library). Top-bar FILE menu: New, Open…, Save, Save As…, Recent (last 10, app-level), with dirty-state indicator. — `78bbd9d`

## Interaction  (branch `feat/ui-interact`)
- [x] **T5 Click an input → picker modal.** — `dea8ce1` Clicking a node's input port/param (video, srt, thermal, model, poses site…) opens a small modal listing candidates from the right source (site inputs, take engine, model registry, recent), with a CHOOSE FILE fallback. No more typing paths.
- [x] **T6 Right-click a node → settings.** — `91b9f9a` Context menu: Settings/Tweak (params sheet), Run, Run from here, Clear outputs (re-do), Open outputs, and for `segment`: Choose model… (opens the model picker).
- [x] **T7 Multiple videos → one MCAP, first-class.** — `e7fe53f` `mcap-merge` accepts N colour videos (not two fixed slots): an ADD VIDEO list on the node/modal (multi-select from feeds, drag-in), each row typed by the take engine (rgb/z30/thermal), ordered, removable; assemble emits `/color/<n>` topics for extra cameras. The COMBINE tray uses the same list.
