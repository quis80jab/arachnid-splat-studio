# NN "Run on max" — the same node on scanstation2's RTX 2080, full-res scan

The Studio keeps the light proxy (e.g. `scan-mobile.bag`) for the map and interactive
work. **Run on max** sends the node's request — model, weights, topic, frame selection
(one frame or a time window / whole topic) and `tiling` — to scanstation2 and runs it
on the RTX 2080 against the **full-res** recording of the same S3 scan folder. The full
scan never passes through the Mac; only results come back, and they load into the normal
playback aligned to the proxy's timeline.

Branch `claude/nn-tiling`. Not deployed.

## Flow

1. **Frame selection on the proxy.** The service reads the proxy topic's clocks
   (`openModelRecording`, no decoding). "Frame on max" sends the proxy frame's capture
   clock (`targetNs`); "Run on max" sends the node's window as absolute clocks
   (`startNs`/`endNs`) plus stride / max frames.
2. **Full-res source** (`createFullScanResolver`): the largest recording in the capture's
   S3 scan folder (`model-node-max-source.mjs pickMaxSibling`, listing `site/scan`). When the
   capture already is the full scan that is the same file. The Studio asks the presign
   broker (`/api/aws/bag/get-url`) for a URL and the **host downloads it itself** into
   `Q:\lfs-ref\nn\scans\<hash>-<key>` (cached by key + size; sha256 recorded). A capture with
   no S3 folder is scp'd from the Mac instead, and the run says so.
3. **Admission + locks** (`createRemoteNnExecutor`): take `/Users/ben/work/.scanstation2.lock`
   (mkdir; refuse if held), run a read-only admission query
   (`nvidia-smi` GPU + compute apps, `query session`) and refuse with
   **"RTX 2080 busy — Ben's session is using the GPU"** when a user session is Active and
   anything beyond the Windows UI (LogonUI/dwm) holds the GPU or it is above 10 % busy, or
   when any other process holds a GPU context. Then take `Q:\lfs-ref\scanstation2.lock`
   (atomic mkdir; owner line written by its own command). Both are released in `finally`,
   the box lock only when its owner line is ours.
4. **Stage**: runtime files (`model_node_runtime.py`, `segmentation_runtime.py`,
   `nn_tiling.py`, `nn_remote_job.py`) to `Q:\lfs-ref\nn\runtime\<digest>\` (once per
   version); weights to `Q:\lfs-ref\nn\models\<sha256>\<name>`, verified by sha256 on the host
   and cached; `job.json` + `run.cmd` to `Q:\lfs-ref\nn\runs\<runId>\`.
5. **Run** detached (`wmic process call create`), exactly like `cuda-trainer.mjs`.
   `tools/nn_remote_job.py` downloads, indexes the topic, extracts the selected frames
   (same identity as the Studio: ordinal, record time, header stamp/seq, payload sha256),
   runs `model_node_runtime.run()` with the node's request (device `cuda`, tiling as
   sent) and writes `status.json` continuously. The Studio polls it every 2 s (stage,
   n/N frames, download bytes, planned frame clocks).
6. **Return**: `out\` is tarred and copied back: `prediction\` (runtime result),
   `inputs.json`, `plan.json`, `provenance.json`, and for JSON runs the extracted frames
   (Annotation exports need the source pixels). The run directory is removed; scans,
   weights and runtime stay cached. Cancel kills only the PID this job started.
7. **Same gate**: the returned prediction passes the unchanged `runtimeGate` (hashes,
   shapes, weights sha256 == the local file's), the MCAP writer/reopen verification and
   artifact sealing. Payload `source.origin = 'full-res'` with the full-scan key/sha; MCAP
   metadata records `target`, `tiling`, `runtime` (GPU, driver, torch, CUDA) and the source.
8. **Alignment**: each result frame gets `alignedOrdinal`/`alignedGapNs` — the nearest proxy
   frame by capture clock. PRE shows the proxy frame, POST the full-res result aligned to it
   (or the nearest full-res result within 1.5× the result spacing), with the gap in the
   caption. "Open full-res result" opens the output MCAP as its own recording to play the
   full-res overlay itself. A full-res run cannot *replace* the proxy topic in WEAVE (it is
   a different recording); it is added as its own topic.

## Host runtime (installed by this work)

`Q:\lfs-ref\nn\setup.cmd` (log `setup.log`) created an isolated venv
`Q:\lfs-ref\nn\venv` (Python 3.12.10 from the user install, no system changes) with
torch 2.11.0+cu128 / torchvision 0.26.0+cu128 (sm_75 kernels, driver 610.88), ultralytics
8.4.135, transformers 5.17.0, rfdetr 1.10.1, rosbags, mcap, numpy, pillow. pip cache and
TEMP are under `Q:\lfs-ref\nn\`. `YOLO_CONFIG_DIR` is set to `Q:\lfs-ref\nn\yolo-config` for
jobs.

### Per-checkpoint rfdetr venvs

RF-DETR checkpoints run in the venv of their recorded `rfdetr_version` line
(`rfdetr-interpreters.mjs`, `remoteVenvFor`): 1.10.x and older use `venv` above;
1.11.x uses `Q:\lfs-ref\nn\venv-rfdetr-1.11`, created by
`tools/scanstation2/setup-venv-rfdetr-1.11.cmd` (staged as
`Q:\lfs-ref\nn\setup-venv-rfdetr-1.11.cmd`, log next to it): same Python 3.12.10 user
install and `torch 2.11.0+cu128` / `torchvision 0.26.0+cu128` as `venv`, plus
`rfdetr 1.11.2`, `transformers 5.17.0`, rosbags, mcap, lz4, zstandard; no ultralytics.
The original `venv` (rfdetr 1.10.1) is untouched. `run.cmd` names the chosen venv, a
missing venv refuses before launch (`NN_REMOTE_UNAVAILABLE`, naming the setup script),
and `provenance.venv` / `runtime.venv` record which one ran. Weights staging (sha256
verify) still uses `venv`'s Python, which only needs hashlib.

## Routes

- `POST /api/model-nodes/run-on-max` — the normal run request; runs with `target: 'rtx2080'`.
- `GET /api/model-nodes/remote[?fresh=1]` — reachability, runtime present, admission verdict.
- `GET /api/model-nodes/runs/:id/plan` — planned/processed frame clocks for the coverage strip.
- `POST /api/model-nodes/run-on-max-local` — the previous behaviour (import the largest
  sibling scan and run it on this computer), kept as an option.
- Polling, cancel and artifacts are the normal `/api/model-nodes/runs/:id…` routes.

## UI

- NN node: **Run on max · RTX 2080 · scan.bag 4.5 GB** (whole topic / window) and
  **Frame on max** (the frame in view); same buttons in the recording workspace. A confirm
  names the source and the tiling cost; an unavailable or busy RTX 2080 refuses with its
  reason before submitting.
- Under the scrub bar: the run's stage (finding full scan → downloading on 2080 →
  extracting → running n/N → returning → done), a percentage, cancel, and a coverage strip
  on the recording timeline (processed frames fill in as the host reports them). Local runs
  use the same bar.

## Tests

`model-node-remote.test.mjs` (admission parsing and refusal, lock handling, job
serialization with tiling + frame selection, poll/launch/cleanup/kill, result ingestion
through the real service, alignment, full-scan resolver) and `tools/test_nn_remote_job.py`
(ROS1 image parsing incl. writer padding, frame selection).
