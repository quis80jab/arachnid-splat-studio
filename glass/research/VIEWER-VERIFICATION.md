# Full Gaussian Viewer verification

Observed 2026-09-08, after the RGB CUDA report was written. That earlier report
correctly says its author had not independently rendered the exported PLY. This
follow-up supplies the subsequent evidence without rewriting that earlier result.

- Scene: `orin32-rgb-20260908T224259Z-949639`, 162,339 Gaussians.
- Artifact: `artifacts/train/orin32-rgb-7000.ply`, 40,261,603 bytes,
  SHA256 `d68b8a1c40c2c4adccb872519e123283c9a17adeeb22117122a80e6a17fdf2aa`.
- Existing viewer: the unchanged bundle under
  `~/dev/arachnid-lichtfeld/src/visualizer/gui/resources/viewer/`.
  Console identifies SuperSplat Viewer 1.9.0 and PlayCanvas 2.13.6 (`e43e870`).
- Data route: `/api/lichtfeld/runs/<runId>/scene.ply`.
- Camera route: `/api/lichtfeld/runs/<runId>/viewer-settings`.
  `lichtfeld-viewer.mjs` derives a real COLMAP camera and applies the default
  180-degree Z display transform for this relative COLMAP scene. Position, gaze
  and FOV are tested.

The separate viewer tab rendered the car, headlight, hood/engine bay, road and
vegetation in full color. Fine details and reflected surfaces remain softened.
The embedded viewer in the reconstruction review rendered the same scene. Browser
logs contained the viewer startup messages and no errors. These were visual checks
of the exported Gaussian asset, not its training comparison PNGs.

Closing the review removed its iframe; a DOM check observed zero open dialogs and
zero embedded Gaussian viewer iframes. Switching runs removes the previous iframe.
The standalone viewer remains independently usable. No FPS benchmark, metric accuracy,
thermal appearance parity, packed Electron launch or cloud deployment is claimed.

Implementation: `lichtfeld-review-ui.js`, `lichtfeld-viewer.mjs`, `server.mjs`.
Regression checks: `viewer-review.test.mjs` (camera transform, FOV, recorder-clock
honesty, evaluated-result ordering).

## Subsequent ARKit tank check

The 64-frame run `tank64-rgb-depth-seeded-20260908T232802Z-0f3cfd` was opened at
training camera `0002.png` through the same full renderer. Its initial upside-down
appearance was traced to the viewer's fixed Z180 convention. The preparation's
`meta/geo.json` explicitly declares `coordinateFrame: "arkit_world"` (Y-up).

`adaptViewerTemplate()` now adds a small pre-`main()` hook for that declared frame
only: the scene root's synchronous `childinsert` event changes the `gsplat` entity
rotation to identity before loading resolves and scene bounds are calculated.
Camera position and gaze stay in ARKit world coordinates. Other scenes retain the
original convention. The source fork, Gaussian bytes, SH coefficients and complete
`index.js` renderer bundle are unchanged; the served HTML template is adapted.
An unknown upstream template refuses instead of silently missing the hook.

Browser verification after the fix showed the tank upright, tracks below the body,
and sky above, with no console errors. Severe streaking and softened detail remain
even at the selected training camera. Separately, the 256-frame native evaluation
and final training-camera images show the same class of reconstruction limitations.
The orientation correction is display-only and does not change quality metrics.

The final 256-frame asset was then opened from its actual MCAP's reconstruction
dialog and in a separate full viewer. Artifact:
`tank256-rgb-depth-seeded-20260908T234145Z-740471/artifacts/train/tank256-rgb-depth-seeded-7000.ply`,
124,001,531 bytes, 500,000 Gaussians, SHA256
`085a2b03b36cf874ab028a7744cf6cc43a0b4b8b3f8d692df52ac1249c24556b`.
The full scene rendered upright in color with recognizable body panels and tracks;
rails, edges and wheels remain visibly smeared. No browser errors occurred. Studio
shows the `poor` quality finding alongside the final PSNR/SSIM, distinct from successful
execution and verified artifact bytes. The native trainer comparison images, rather
than the freely sized viewer viewport, are the source for pixel-aligned evaluation.

Regression tests exercise both coordinate conventions, exact camera selection,
the hook's ordering before bounds, unrelated-entity preservation and changed-template
refusal. The adapter deliberately requires explicit coordinate-frame metadata; an
ARKit scale label alone does not choose an orientation.
