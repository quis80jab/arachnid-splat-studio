# CUDA reference trainer bridge

Trains a Studio reconstruction on **scanstation2's freshly built CUDA LichtFeld
reference binary** so "Run LichtFeld" produces a real splat on real CUDA.

- Binary: `Q:\lfs-ref\build\LichtFeld-Studio.exe` — `v0.5.3-269-g02f40876`
  (commit `02f40876`), verified over SSH.
- Host: `scanstation2` (RTX 2080), SSH alias already in `~/.ssh/config`.

## Modules

| File | Role |
|------|------|
| `glass/cuda-trainer.mjs` | The bridge: capability probe + `train()`. Uploads a prepared COLMAP dataset, launches the trainer detached on the host, polls a host-side log for progress, copies the trained PLY + `metrics.csv` + `project.licht` back, and verifies them. All transport is injectable. |
| `glass/cuda-trainer-service.mjs` | Job lifecycle around the trainer (persist / progress / cancel), mirroring `reconstruction-prepare.mjs`. This is the run path the server drives. |
| `glass/cuda-trainer.test.mjs` | Unit tests (mock SSH/scp) + a guarded live `--version` integration test. |
| `glass/cuda-trainer-service.test.mjs` | Service lifecycle tests with an injected fake trainer. |

### Relationship to the existing `reconstruct_v2` worker

`tools/reconstruct_v2_worker.py` + `reconstruction-service.mjs` are a stricter,
tar + `request.json` pipeline pinned to an **older** build
(`C:\Splat\LichtFeld-Studio\bin\LichtFeld-Studio.exe`, SHA `8825d3…`) with a
detailed artifact verifier (`reconstruction-output.mjs`). That path is left
**untouched**. The CUDA reference bridge is **additive**: a direct-SSH backend
that talks to the new `Q:\lfs-ref\build` binary using its native CLI. Both are
advertised as selectable targets; the app shows CUDA is available from the real
`--version`/GPU probe.

## What it runs on the host

Dataset is uploaded to `Q:\lfs-ref\studio-runs\<runId>\dataset`. A generated
`run.cmd` wrapper (uploaded, not pasted onto a command line) runs:

```
set "PATH=%CUDA_PATH%\bin;Q:\lfs-ref\build\vcpkg_installed\x64-windows\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;%PATH%"
"Q:\lfs-ref\build\LichtFeld-Studio.exe" -d "…\dataset" --images images --headless --eval -i <iters> --strategy <mcmc|mrnf|igs+> -o "…\out" > "…\train.log" 2>&1
echo %ERRORLEVEL% > "…\exit.code"
```

The wrapper is launched **detached** with `wmic process call create` so it
survives the SSH channel. Progress is read by polling `train.log` and the
`exit.code` sentinel over short, bounded SSH calls — no channel is held open for
the whole run. `project.licht` lands under `-o` (`--save-project-path` default);
the splat is the binary's `splat_<iter>.ply`.

> PowerShell is broken on this box (.NET init failure over SSH), so launch and
> log-tail are pure `cmd.exe` + `wmic`. Do not reintroduce a PowerShell dependency.

## Honesty / safety gates

- **Never infers success from files.** Completion requires a real `exit.code` of
  `0`, then a non-empty verified `.ply` (and, by default, `metrics.csv` +
  `project.licht`). Non-zero exit → job error with the log tail.
- **Never disrupts the console user.** The preflight probe reads GPU utilization
  and refuses to start when it is at/above `gpuBusyPercent` (default 50%). Set
  `skipGpuGate` only for a deliberate override. Cancellation issues a
  `taskkill` on the run's own PID only — it never touches other processes.
- SSH-unreachable, GPU-busy, launch failure, timeout and training crash are all
  distinct, reported errors — no fake success.

## Configuration (env)

| Env var | Default |
|---------|---------|
| `STUDIO_CUDA_HOST` | `scanstation2` |
| `STUDIO_CUDA_BINARY` | `Q:\lfs-ref\build\LichtFeld-Studio.exe` |
| `STUDIO_CUDA_RUNS_DIR` | `Q:\lfs-ref\studio-runs` |
| `STUDIO_CUDA_PATH_PREFIX` | the `%CUDA_PATH%\bin;…;%PATH%` string above |
| `STUDIO_CUDA_IMAGES_SUBDIR` | `images` |
| `STUDIO_CUDA_SSH_OPTIONS` | `-o BatchMode=yes -o ConnectTimeout=10 …` (space-separated) |
| `STUDIO_CUDA_GPU_BUSY_PCT` | `50` |
| `STUDIO_CUDA_POLL_MS` | `5000` |
| `STUDIO_CUDA_TRAIN_TIMEOUT_MS` | `21600000` (6 h) |
| `STUDIO_CUDA_SKIP_INTEGRATION` | set `1` to skip the live `--version` test |

No secrets are stored; auth is the existing key-based SSH config.

## HTTP surface (server.mjs, additive)

- `GET  /api/reconstruction/cuda-ref/worker` — probe (real version + GPU).
- `POST /api/reconstruction/cuda-ref/run` — body `{ id, datasetId:"prepared:<uuid>", strategy, iterations, seed? }`.
- `GET  /api/reconstruction/cuda-ref/jobs?id=<captureId>` and `/jobs/<id>`.
- `POST /api/reconstruction/cuda-ref/jobs/<id>/cancel`.
- `GET  /api/reconstruction/worker` also lists the `scanstation2-ref` target
  alongside the existing `scanstation2` (Python) and `l4` targets (30 s cache).

`datasetId` is `prepared:<uuid>` from a completed dataset-preparation job; the
server maps it to `<WORK>/reconstruction/<uuid>/dataset`. The trained splat
(`.ply`/`.licht`) is written under `<WORK>/cuda-reconstruction/<runId>/out` and
is viewable by the existing `.ply`/`.licht` viewer.

## Programmatic use

```js
import {createCudaTrainer, cudaTrainerConfigFromEnv} from './cuda-trainer.mjs';
const trainer = createCudaTrainer(cudaTrainerConfigFromEnv());
const cap = await trainer.probe();            // {available, version, gpu, …}
const res = await trainer.train({
  runId, datasetDir, outDir,
  strategy:'mrnf', iterations:7000, eval:true,
  onProgress: p => …,                          // {state, stage, progress, iteration, …}
  signal,
});                                            // {ply, metricsCsv, projectLicht, metrics, …}
```

## Limitations

- **Single host / single GPU**, shared with Ben's console session — one run at a
  time; the GPU-busy gate protects the console.
- **Dataset upload cost**: the whole COLMAP dataset (images + sparse) is scp'd
  per run; large captures take real upload time (bounded by `uploadTimeoutMs`).
- **No `--seed`**: this binary build exposes no seed flag, so `seed` is recorded
  as provenance only, not passed to the trainer.
- `metrics.csv` / `project.licht` are required by default (`requireMetrics` /
  `requireProject`); relax in config if a future build renames them.
- Full end-to-end training is **coordinator-deployed** — the automated tests
  never run a real training (only the live `--version` probe).
