# ARACHNID Splat Studio: handoff, 2026-11-22

This is the current-state handoff for the Splat Studio work from 2026-10-06 to 2026-11-22: the Studio
page, SLAM/drift tools, depth models, Run on max on the RTX 2080, ROS 2 / wag5a3, and the online relay.
It replaces nothing older. `AGENT-HANDOFF.md` (the Apple-GPU parity programme) and `HANDOFF.md`
(the original app brief) are still valid for their own scopes.

Branch: `claude/slam-viewer-2` on `quis80jab/arachnid-splat-studio`, HEAD `7203e5d` (pushed).

## 1. Where things run

| What | Where |
|---|---|
| Live Studio | `http://127.0.0.1:8798`, served **flat** from `/Users/ben/work/splat-glass-mockup` (a copy of `glass/`, not a checkout) |
| Integration clone | `~/work/studio-wt-merge3`. Branch new work from here. Agents use plain clones `~/work/studio-wt-*`, never `git worktree` |
| Supervisor (restart + tunnel + online relay) | `~/arachnid-studio-online/supervisor.sh` + `lib.sh`. **Not autostarted.** After every Mac reboot run: `cd ~/arachnid-studio-online && (nohup ./supervisor.sh >/dev/null 2>&1 &)`. Backend boot takes 6–70 s. `install-autostart.sh` exists but was never installed |
| Online access | Vercel relay (repo `~/work/studio-wt-models`, `web/middleware.js` + `api/web/mac/link.js`) forwards to the Mac through a Cloudflare quick tunnel; the supervisor heartbeats the current tunnel URL to `/api/web/mac/link` |
| RTX 2080 | `scanstation2` (Windows). Trainer task uses **S4U** logon. Use pwsh 7 or cmd, **never Windows PowerShell 5.1**. Remote jobs have a 1200 s deadline. DA3 venv `Q:\lfs-ref\nn\venv-da3` |
| Python venvs (Mac) | `~/.venvs/slam-refine` (open3d 0.19, no pytest), `~/.venvs/depth-anything`, `~/.venvs/depthpro2` |

## 2. Deploy routine

1. Work on a branch in a clone, then fast-forward `studio-wt-merge3` to it.
2. Set `BASE=<live commit>` in `~/work/deploy-foxlayout.sh` and run it. It refuses if any live file differs
   from `BASE` (it skips tests, fixtures and `.md`), backs up to `~/work/studio-deploy-backups/`,
   runs `node --check` and copies `glass/` files flat into the mirror. Current live base: `7203e5d`.
3. Restart: `kill $(lsof -tiTCP:8798 -sTCP:LISTEN)`. The supervisor restarts it. Check `/api/build-id`.
   (`build-id` does not cover every file, so confirm the PID changed.)
4. `git push origin claude/slam-viewer-2`.

Tests: `cd glass && SPLAT_STUDIO_APP=$HOME/work/studio-wt-sketch-ui/app node --test <files>`. Use `$HOME`,
not `~`. The `studio-wt-merge3/app` path makes several suites fail at import; use the sketch-ui app.

Gotchas: in zsh write `${BASE}:glass/$f` (bare `$BASE:glass` triggers the `:g` modifier). Never
`pkill`/`killall`; kill by PID. Don't run broad `find` over `$HOME`.

## 3. What landed (by area)

- **Studio page (from Ben's sketch)**: Sources | node canvas over playback | palette | details
  (`studio-sketch*.js/css`). Depth Enhance is its own node.
- **SLAM drift tools**: drift metric, frame-to-map ICP refine, pose-graph loop closure,
  noise-weighted odometry chaining, RGB-D odometry pose source. Results: Orin drift 4.46 → 0.68 cm;
  tank loop revisit 20.5 → 7.0 cm.
- **Pose conventions**: ARKit → optical is `q_opt = [w, z, −y, −x]` (xyzw: `{x:w, y:z, z:−y, w:−x}`);
  verified on 1000 samples. The splat viewer picks its up axis from the cameras (`worldUpFromCameras`).
- **File signatures v2** (no `st_dev`) + `sameFileSignature()`: reboots no longer invalidate captures.
- **Rosbag / ROS 2 everywhere**: one cached bag→MCAP conversion; ROS 2 CDR decoders; one shared
  image decoder (`capture-image-decode.mjs`) so nothing JSON-parses binary.
- **Foxglove layout + cuVSLAM**: `slam_playback.layout.json` imports into Studio; cuVSLAM odometry
  topics are pose sources (see `ROS2-FOXGLOVE.md`).
- **wag5a3 metric depth** (`9d1e021`): the recording has no depth and no camera_info. A derived
  MCAP (`wag5a3-depth`) adds undistorted colour + COLMAP intrinsics (fx 383.90) + DA3 depth grounded
  on cuVSLAM landmarks + ARKit-axis colour-camera pose tracks.
- **Depth models** (`depth-model-registry.mjs`, pins in `tools/depth_model_profiles.json`):

  | id | licence | output | s/frame (MPS) | orin-jun13 abs-rel median after grounding |
  |---|---|---|---|---|
  | da3-small (default) | Apache-2.0 | relative | 0.08 | 5.8 % |
  | da3-base | Apache-2.0 | relative | 0.16 | **4.3 %** |
  | da3mono-large | Apache-2.0 | relative | 0.26 | 4.8 % |
  | da3metric-large | Apache-2.0 | metric (focal·net/300) | 0.28 | 8.2 % |
  | depthpro2-s/b/l | **apple-amlr, research only** | metric | 0.3 / 0.8 / 2.3 | L: 7.2 % |

  Depth Pro 2 is off by default and requires a one-time workspace acknowledgement (HTTP 428
  `RESEARCH_ACK_REQUIRED`). Its outputs are flagged `license: apple-amlr-research-only`. It must
  never be used in customer deliverables or as a default. DA3-LARGE/GIANT are CC BY-NC and were deliberately not added.
- **Run on max** (Depth Anything on the 2080): frame bundles instead of whole captures; checkpoints
  staged via the resumable sha256 transfer and cached on the 2080. DA3 Metric Large verified there
  2026-11-21 (1.3 GB first staging, ~4 min at ~5 MB/s; `focalSource: camera_info`).
- **CameraInfo fix** (`d659625`, `7203e5d`): metric models read the colour topic's camera_info with the
  message decoder (`decode: 'payload'`). Before this, every metric run on a RealSense bag failed.

## 4. Latest result: wag5a3 splat with Depth Enhance (Metric Large)

| Step | Id | Notes |
|---|---|---|
| Depth Enhance, da3metric-large, aggression 0, dense stride 3 | job `8b17f99c…`, catalog `grounded-8b17f99c-c6ee-469c-9722-f6b064443ae2` | 325 frames registered. Metric Large needed ×1.156 median scale vs the landmark-grounded depth; 140/325 frames hit the ±0.15 log clip |
| Dataset | `prepared:967310e0-21f9-4b4a-9f09-ff7fe8cb7a0d` | colour + depth above + `/arachnid/pose_color/colmap`, **`convention: 'arkit'`**, seedStride 30, 114 400 seeds |
| Train on 2080 | run `v2-003f56a7-c1e9-47ec-b6c5-c862828c907d` | 7000 it, 500k Gaussians, 77 s. **PSNR 28.60 / SSIM 0.912** |

View it: `http://127.0.0.1:8798/splat-viewer/viewer_template.html?content=%2Fapi%2Flichtfeld%2Fruns%2Fv2-003f56a7-c1e9-47ec-b6c5-c862828c907d%2Fscene.ply&settings=%2Fapi%2Flichtfeld%2Fruns%2Fv2-003f56a7-c1e9-47ec-b6c5-c862828c907d%2Fviewer-settings&noanim=`
Eval renders: `workspace/lichtfeld-test/v2-003f56a7-…/artifacts/train/eval_step_7000/`.

Comparison on the same poses: earlier landmark-grounded dataset `109a47b8…`: 29.20 (2026-11-20), 28.93 (control rerun 2026-11-21).

**Caveat, read before quoting this result.** At aggression 0 Depth Enhance keeps the reference depth
wherever it exists. wag5a3's reference depth is 100 % dense, so the output equals the reference
(abs-rel 0.0 on a checked frame) and **this splat does not use Metric Large's depth**. To actually test
Metric Large, rerun Depth Enhance at aggression 1 and train again.

**API footgun found:** `POST /api/slam-viewer/dataset` defaults `pose.convention` to `optical`. Passing an
ARKit-axis track without `convention: 'arkit'` builds a dataset with every camera rotated 180°. The
self-projection check still passes because seeds use the same wrong pose. That run (`v2-19fc8b74…`) scored
PSNR 15.0 (smeared). The Studio UI sends the flag; direct API callers must too. Fix candidate:
infer the convention from the track (pose_color / ARKit tracks), or refuse when it's missing.

Training-request gotcha: `/api/reconstruction/run` options accept **only** `iterations` (≤7000) and
`maxGaussians` (50k–1.5M); anything else → "Invalid bounded RGB training options".

## 5. Open items (priority order)

1. **Pose-convention guard** on `/api/slam-viewer/dataset` (above).
2. **Metric Large at aggression 1 on wag5a3**, then compare its raw metres against held-out cuVSLAM
   landmarks. That settles whether the 15 % shortfall is the model or the reference (reference is 7.4 %
   median on held-out landmarks; focal is solid).
3. **Supervisor autostart**: the Mac reboots often and the Studio is down until someone starts it.
4. **S3 presign broker** (`arachnid-flight.vercel.app /api/aws/*`) returns 500
   FUNCTION_INVOCATION_FAILED; deployment is 57+ days old, probably expired AWS credentials. Not
   investigated (Ben interrupted). Ask before resuming.
5. CameraInfo from **ROS 2** recordings not yet exercised on real data (only RealSense bags).
6. Apple-GPU training runs don't carry the Depth Pro 2 research-only flag yet.
7. Depth Pro 2 can't Run on max (no venv on the 2080, by design for now).
8. Training job doesn't detect a trainer that never started (only the 1200 s deadline catches it).
9. Arachnid-only readers remain: `reconstruction.mjs:64`, `reconstruct-request.mjs:320/330`,
   `slam-refine.mjs:92`.
10. Frame-range control on the Studio Depth Anything node for Run on max.
11. Rig capture fix branch `rig-pose-imu-fix` is local only (the Development remote is PUBLIC; don't push it there).

## 6. Things not to delete

- `~/work/studio-wt-wagdepth`: the live catalog entry `wag5a3-depth` points into its
  `glass/workspace/derived/`. Registering/moving those files into the live workspace is an open offer.
- `~/work/studio-deploy-backups/`: rollback copies for every deploy.
- `~/work/studio-wt-foxlayout/glass/workspace/inputs` (3.4 GB) is a stale duplicate; an automated rm of it was blocked, so Ben deletes it by hand if wanted.

## 7. Update 2026-12-11

- **Pose-convention guard shipped** (`a3c24c6`, deployed, pushed). `/api/slam-viewer/dataset` no longer
  defaults to optical: the convention comes from the request or from the pose channel's
  `camera_convention` metadata (`pose-convention.mjs`). They must agree, and with neither the request is
  refused. Verified live: a request saying `optical` for the wag5a3 ARKit track is refused; omitting it
  builds a dataset whose rotations match the known-good one exactly (max 0.0 deg). Open item 1 is closed.
- **Metric Large at aggression 1**: Depth Enhance output `grounded-c68d12f7-fffa-4c32-8490-e20419da350c`
  (325 frames, verified; same ×1.155 applied scale, 140 frames clipped). Dataset
  `prepared:6ee77ff5-ba18-48a3-b2b6-b78ffe4f24ac` is built and checked. **Training it is blocked:
  scanstation2 has been offline on the tailnet since ~2026-11-29** (job `v2-2c1f740d…` failed at SSH).
  When the 2080 is back: `POST /api/reconstruction/run {"id":"wag5a3-depth","datasetId":"prepared:6ee77ff5-ba18-48a3-b2b6-b78ffe4f24ac","targetId":"scanstation2","profileId":"lichtfeld-v0.5.3-windows-cuda","options":{"iterations":7000,"maxGaussians":500000}}`
  and compare with 28.60 (reference-depth seeds).
- Studio was down again after a reboot; supervisor autostart (open item 3) is still the cheapest fix.
