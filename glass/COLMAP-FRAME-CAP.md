# COLMAP prepare — higher frame cap with adaptive sampling

Raises the pose-recovery sample ceiling from ~120 to **400** frames so denser,
better-geometry reconstructions are possible, with adaptive (uniform) sampling
across the whole capture and a COLMAP runtime bound that scales with the frame
count so more frames actually finish. The pose-recovery gate is unchanged.

Branch: `claude/studio-video-ingest`. Not pushed, not deployed.

## Changes

- `recover-pose.mjs`
  - `MAX_RECOVERY_FRAMES = 400` (was an inline 120). `sampleIndices(count, limit,
    max = MAX_RECOVERY_FRAMES)` keeps the uniform sampler
    `round(i·(count-1)/(n-1))`, the lower bound of 8, and the default of 32 when
    no limit is given; the ceiling is now configurable.
  - The COLMAP mapper runtime bound scales with the number of extracted frames:
    `--Mapper.max_runtime_seconds = clamp(frames·12, 600, 3600)` (was a fixed
    600), so a 400-frame run has time to converge instead of timing out.
- `reconstruction-prepare.mjs` — submit accepts `8–400` frames (was `8–120`).
- `reconstruction-prepare-ui.js` — the Sample-frames input allows up to 400 and
  shows the note "More frames = slower COLMAP, better geometry (8–400; 32 is a
  fast default)". Default stays 32 (the user opts into more).

## Gate unchanged

`recoveryGate` still requires ≥8 registered frames, ≥0.9 registered fraction,
≤1.5px mean reprojection, and ≥30 points; `recoveredModel` enforces the same. A
denser run that does not converge still refuses honestly.

## Tests — `recover-pose-sample.test.mjs`

`sampleIndices` accepts the new higher counts and spreads them uniformly (first
0, last count-1, even spacing), honors the default 32 and a configurable max,
caps at 400, never exceeds the available frames, and keeps the min of 8; the
gate thresholds are asserted unchanged. Existing prepare/prepare-ui bound tests
updated to 8–400. Full suite: 1515 pass / 0 fail / 6 pre-existing skips (1521).
