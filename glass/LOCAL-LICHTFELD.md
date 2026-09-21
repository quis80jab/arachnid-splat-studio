# Local LichtFeld rendering in Studio

The active Studio at `http://127.0.0.1:8798` can use the experimental native
LichtFeld Mac renderer on a verified trained Gaussian PLY. This integration
renders existing trained artifacts; it does not add local training.

## Workflow

1. Import or reopen the recording that owns a completed LichtFeld run.
2. Click **View splats** on its recording node.
3. Select the trained run, then a recorded camera under **LichtFeld · This Mac**.
4. **Render in Studio** displays an actual PNG produced by the native Vulkan /
   MoltenVK renderer. **Open native viewer** opens the same artifact and camera
   for orbiting. `R` restores the selected recorded view.

Changing cameras or runs removes the previous frame. Render failure stays an
error; no stock thumbnail or cached image from another camera is substituted.
The existing browser Gaussian viewer and configured CUDA training remain
available alongside the Mac renderer.

## Configuration and boundaries

Default executable:
`~/Applications/LichtFeld Mac Preview.app/Contents/MacOS/LichtFeld-Mac-Preview`.
Set `SPLAT_STUDIO_LOCAL_LICHTFELD_BIN` on the server to override it.
Missing builds are shown as unavailable. The current native app depends on the
Homebrew libraries used by its build, so this is a local development integration.

The browser sends a verified run id and a recorded image name. It cannot supply
an executable, shell command, arbitrary PLY path or camera transform. The server
revalidates the original run and resolves its PLY and COLMAP calibration. Camera
intrinsics must be PINHOLE or SIMPLE_PINHOLE; unsupported distorted calibration
is refused rather than reinterpreted as pinhole. Source PLYs and poses are read-only.

The server bounds render concurrency and runtime and stores disposable camera /
render files under `workspace/local-lichtfeld/`. Rendered previews are discrete
camera views; continuous orbit uses the native window.

## API

- `GET /api/lichtfeld/local`: local build availability; training is false.
- `GET /api/lichtfeld/runs/:id/local-preview`: availability and recorded cameras.
- `POST /api/lichtfeld/runs/:id/local-preview`: `{imageName}` → actual PNG.
- `POST /api/lichtfeld/runs/:id/local-open`: `{imageName}` → native launch status.

All launch/render POSTs require JSON and are restricted to the local Studio
request boundary. Opening a results panel does not submit training or rendering.

## Native fix

The previous first orbit movement discarded the recorded view, then applied a
generic world axis. The fix preserves the recorded camera orientation when
entering orbit; it does not rotate the trained geometry or flip output pixels.
Native source and tests are in `~/dev/arachnid-lichtfeld/src/mac_preview/`.

## Verification

Verified on 2026-09-19 on the Apple M1 Pro:

- Studio: **523 Node tests passed, zero failed, one skipped** (baseline 444 passed).
- Native: **5/5 CTest suites passed**, including recorded-camera orbit continuity,
  GPU orientation markers, PLY loading, CLI refusals and actual GPU rendering.
- Real HTTP acceptance: six checks passed against the tank run, including request
  boundaries, camera selection, nonblank PNG output and repeat-render identity.
  The uncached 256×192 render took 0.67 seconds.
- The browser displayed the real upright **500,000-Gaussian tank** from recorded
  cameras 0002 and 0034. Changing the camera cleared the previous image. No browser
  console errors were reported during the final check.
- **Open native viewer** launched that same artifact from Studio and reported
  success only after `LFS_PREVIEW_READY`, emitted after a successful GPU frame.
  Keyboard orbit and R reset were visually verified. Automated mouse dragging
  could not acquire the native window; orbit math is covered by CPU/GPU tests.
- A separate **Tank — local LichtFeld** workspace is saved; the user's original
  **Tank — model review** workspace was not overwritten.

Evidence: `~/work/lichtfeld-local-build/verification/studio-integration/`.
Installed binary SHA-256:
`32e93cfd88492dfc91902bc8f241daeb051aa49b9303e716e2eee2acef160ff1`.

The tank reconstruction still has its recorded quality limitations (soft wheels,
ghosting and low held-out metrics). Correcting camera orientation does not improve
the trained geometry. This remains a renderer integration; CUDA training,
backpropagation and densification have not been ported to the Mac.
