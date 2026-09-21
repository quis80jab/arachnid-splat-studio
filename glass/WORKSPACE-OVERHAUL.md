# Workspace overhaul — 2026-09-11

Implemented in `/Users/ben/work/splat-glass-mockup`, served at
http://127.0.0.1:8798/. The parked Electron app is the source of existing
capture/model adapters; its UI and packaged binary were not changed by this pass.

## Completed checklist

- [x] Replace glass chrome with a neutral dark editing surface, compact controls,
  consistent typography, docked sources/review, and a status bar.
- [x] File → New, Open / recent, Save, Save as; Cmd/Ctrl shortcuts and dirty state.
- [x] Durable versioned workspace files, atomic installation, optimistic revision
  conflicts, bounded JSON and browser draft recovery.
- [x] Capture recording/topic nodes, model configuration and routing, WEAVE inputs,
  node positions, notes, markers/playhead, map mode, canvas and pane preferences.
- [x] Window → visibility, Editing/Review/Compact presets, maximize/restore/reset.
  Mouse and keyboard dividers resize Sources, dock height and PRE/POST/map widths.
- [x] Collapsible non-visual feed group and individual schema/details disclosure.
  Inspect at playhead displays actual decoded data; folding does not drop topics.
- [x] Export/import portable workspace recipes with explicit media relinking.
  Recipients choose their model weights; completed-run trust is not imported.
- [x] Verify with real tank MCAP, its saved SegFormer/Depth Anything results,
  model connections, synchronized frame 3, 3D track and named marker.
- [x] Audit CuMetal, CUDAM and native Apple alternatives; record implementation
  evidence, boundaries and proposed experiments in the research report.

## Browser acceptance

Used the in-app browser at its normal 1280×720 viewport, with the cached
`ipad-tank-may27` recording (`tank-real.mcap`, 18,914,591 bytes, 64 image frames,
six topics). No new model inference or CUDA training was required.

1. Imported the recording into an empty workspace; two visual topics remained
   exposed while four non-visual topics folded into Data feeds.
2. Expanded the group and `/arkit/pose`; the details panel displayed its actual
   schema, encoding and count. The panel expanded from 28 to 117 layout pixels.
   Fixed an inherited CSS rule and a pointer-capture handler that blocked this.
3. Resized Sources using both arrows and pointer drag (saved width 320 px),
   changed review height to 290 px, hid/restored POST, and maximized/restored POST
   and the map. Playback remained on frame 3 at 00:06.292.
4. Saved **Tank — model review**, reloaded and reopened it. Recording and model
   nodes, WEAVE replacement/add routing, frame 3, **Inspect turret seam** marker,
   3D mode and pane dimensions returned. PRE and POST showed the matching real
   frame and SegFormer overlay. The saved run IDs were revalidated by existing
   model APIs; opening did not submit a job.
5. Downloaded `tank-model-review.arachnid-workspace.json` using File → Share,
   imported that actual download, explicitly relinked both media references,
   and verified the same frame/marker and two model nodes. Checkpoint selection
   and trusted job connections were cleared. Depth Anything retained its built-in
   runtime choice. The imported copy is a separate workspace.
6. Created an unsaved note, opened another tab, recovered the draft and saved it
   as **Tank — review handoff**. New challenged unsaved changes; discarding the
   test draft produced an empty workspace without deleting recordings or saves.
7. Imported a deliberately incompatible shared recipe that requires a missing
   topic. Opening refused with the missing topic name and restored the previous
   workspace, both model nodes, frame 3 and its POST overlay.
8. Final verification tab reported no browser console errors.

Visual evidence:

- [Saved review workspace](workspace/pro-overhaul/review-workspace.png)
- [Window options](workspace/pro-overhaul/window-options.png)

## Verification

- `npm test`: **442 tests, 441 pass, 0 fail, 1 optional large-bag skip**.
- New tests: workspace persistence (25), pane geometry/state (20), portable
  workspace normalization (10). Existing reconstruction/model/weave tests pass.
- `node tools/workspace-http-smoke.mjs 19afe13e-8e86-4026-9c2e-60231fc330fa`:
  eight live HTTP checks passed, including a real snapshot roundtrip, Unicode
  names, stale revision 409, invalid version rejection without overwriting,
  sanitized share export, foreign-origin refusal, and request-size limits.
  The script removes only the temporary workspace it creates.
- [HTTP evidence](workspace/pro-overhaul/http-verification.json)
- [Test log](workspace/pro-workspace-tests.log)

Changes are retained on disk; this prototype directory is not a Git repository.
The original files are retained in `workspace/backups/pro-workspace-20260911/`.

## Boundaries

Sharing is a portable file workflow, not a cloud-hosted link or simultaneous
editing. Files include media names, processing configuration, review notes and
markers; they do not bundle recordings, model weights or outputs. Store and
runtime-owned paths, URLs, credentials and trusted job IDs are omitted. User
authored notes remain user authored content. Missing media must be explicitly
relinked; incompatible/missing topics refuse instead of silently losing nodes.

Window controls manage panes within this browser window. Native detached windows
and a new Electron package are not part of this prototype pass. Workspace saves
retain requested pane sizes while the renderer clamps them to the available
window. Source-library favorites/folders remain personal library preferences.

The [on-device report](research/ON-DEVICE-2026-09-11.md) is research and a proposed
roadmap, not a claim that CoreML, CuMetal, CUDAM or local LichtFeld training was
implemented here. Prioritize worker playback and qualified native inference;
keep CUDA training on its existing worker contract. The full Metal port remains
parked pending separate evidence and scope.
