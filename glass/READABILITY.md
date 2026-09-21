# Text sizing and source-browser legibility

Implemented in the active localhost app, `/Users/ben/work/splat-glass-mockup`.

- [x] Window → Text & readability: interface 12–18 px, source-browser 12–20 px.
- [x] Live preview, keyboard-operated sliders, per-device persistence, reset.
- [x] Independent Comfortable/Compact spacing and full-filename wrapping.
- [x] IBM Plex Mono, higher-contrast names and metadata, distinct file-type label.
- [x] Flexible-height source cards; filenames and origin remain available on hover.
- [x] Search, source import, favorites, multi-select and drag hooks retained.
- [x] Narrow-pane provider tabs wrap rather than overprinting one another.
- [x] Cmd/Ctrl shortcuts pass through focused pane controls; playback arrows
  remain isolated from sliders and dividers.

## Verification

`npm test`: **445 tests, 444 passed, zero failed, one optional large-bag skip**.
Three new tests cover preference bounds, malformed/blocked storage and independent
round-trip/reset. Existing 20 pane-layout checks pass. Eight live workspace HTTP
checks also pass. The active app is served directly by Node, with no compile
step; no claim is made about a new packaged Electron binary.

Verified in the actual in-app browser against the saved tank MCAP workspace:

- Interface 18 px / browser 20 px visibly apply and survive a saved reload.
- Frame remains at **00:06.292**, with the matching original and SegFormer result.
- At 180 px Sources width, cards have no horizontal overflow; Local/Drive/S3
  wrap to multiple rows. Both 1280×720 and the normal viewport were inspected.
- Compact/no-wrap toggles work; ellipsized names retain their full title.
- Reset restores 13/14 px; final review uses 14/16 px with comfortable spacing.
- Source search `tank` returns six real cached capture/output rows.
- A focused Sources divider accepts Cmd+S and reaches Saved.
- Browser console has no new warnings or errors.
- Measured source-card contrast: filename 12.68:1, metadata 8.08:1 against
  the default row background (computed from the actual rendered colors).

Artifacts: `workspace/readability/text-settings.png`,
`workspace/readability/source-browser.png`, `workspace/readability/verification.json`,
`workspace/readability/tests.log`. Previous files are retained under
`workspace/backups/readability-20260911/`.

Display preferences use `arachnid-studio:appearance:v1` in localStorage.
Unavailable storage leaves the setting active for the session and reports that
it could not be saved. Source files, model settings and capture clocks are not
rewritten by a text-size change. Graph zoom remains a separate control.
