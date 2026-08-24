# Automation & minimal Viewer integration

How we drive LichtFeld-Studio without a human at the keyboard, how `splat_all_v2`
calls the headless train stage, and how trained PLY/splat artifacts load in the
stripped Viewer (point-cloud / splat + optional thermal appearance toggle).

## Purpose

The Trainer (LichtFeld-Studio, CUDA on the L4) replaces Brush inside an already-
automated pipeline: `splat_all_v2` runs stage-by-stage, and a **minimal Viewer**
loads the resulting splat (and optional thermal appearance) for inspection.
LichtFeld must be drivable three ways — a batch CLI for the unattended train
step, a live control channel for monitoring a running job, and an in-process
hook layer for injecting confidence/pose logic mid-training. Upstream already
ships all three (headless CLI, native C++ MCP on `:45677`, nanobind
`ControlHooks`). This doc assigns each surface to a pipeline stage and specifies
the Viewer load path: real `poses/` + trained PLY/SOG/SPZ (not a CDR-mcap
product UI). It fixes the Brush complaint from `CONTRACT.md` directly: Brush is
"a year-old black-box prebuilt binary — no logs"; LichtFeld's CLI logs, MCP job
model, and Python hooks make the train step observable and steerable.

## Current state

### LichtFeld surface (a): headless CLI

`src/core/argument_parser.cpp` defines a flat CLI whose training options are
declared once in an `OPTIMIZATION_CLI_BINDINGS` array and reused everywhere.

- `--headless` (bool) — `OptimizationCliBinding{"--headless", "headless", Bool}`
  (`src/core/argument_parser.cpp:79`; flag wiring `:494`). Headless mode is
  validated: it requires `--data-path` or `--resume` (`:824-826`).
- `-d, --data-path` — `ValueFlag<std::string> data_path` (`:339`); training mode
  "requires both `--data-path` and `--output-path`" (`:851-854`).
- `-o, --output-path` — `ValueFlag<std::string> output_path` (`:340`).
- `-i, --iter` — `OptimizationCliBinding{"--iter", "iterations", Integer}`
  (`:40`; flag `:370`).
- `--strategy` — `OptimizationCliBinding{"--strategy", "strategy", String, false,
  "; legacy aliases: mnrf, lfs"}` (`:41`). Default display reads
  `OptimizationParameters::mrnf_defaults()` (`:88`).
- Loss flags used as our supervision knobs: `--use-depth-loss` (`:60`),
  `--depth-loss-weight` (`:61`), `--depth-loss-mode` (`:62`), `--use-normal-loss`
  (`:63`), `--normal-loss-weight` (`:64`), `--bilateral-grid` (`:73`), `--eval`
  (`:78`).
- `--save-project-at-iter <N>` and `--save-project-path <path>` — snapshot the
  training state to a `.licht` project mid-run; path default
  `<output>/project.licht` (`ValueFlag<uint32_t> save_project_at_iteration`
  `:480-483`; `ValueFlag<std::string> save_project_path` `:484-487`; applied at
  `:1116-1117`).
- `--output-name` — "Output filename (replaces default `splat_ITER.ply` stem)"
  (`:341`).
- `--resume <checkpoint>` — "Resume training from a `.resume` checkpoint or
  `.licht` project" (`:330`).
- `--render-camera-path <path.json>` — renders a JSON camera-keyframe path to
  video, "headless (no GUI/window). Requires `--render-load` and
  `--render-output`" (`:331`; validation `:700-712`; `--render-load` `:357`,
  `--render-output` `:358`).

Documented invocations (`:307-315`) confirm the shapes we depend on:

```
lichtfeld-studio -d ./data -o ./output --save-project-at-iter 7000
lichtfeld-studio --headless --resume session.licht
lichtfeld-studio --render-camera-path path.json --render-load model.ply --render-output out.mp4
```

### LichtFeld surface (b): native C++ MCP server (`:45677`)

`AGENTS.md` is the authoritative guide. Default port is `45677`
(`src/mcp/mcp_http_server.hpp:27,51`; also seeded in user prefs
`src/core/user_paths.cpp:282`). Endpoint `http://localhost:45677/mcp`, bridge
launcher `scripts/lichtfeld_mcp_bridge.py` behind `.mcp.json` (`AGENTS.md:7-9`),
discovery: "Initialize first, then use `tools/list` and `resources/list`"
(`AGENTS.md:10`). Discovery resources include `lichtfeld://runtime/catalog`,
`lichtfeld://runtime/state`, and per-job `lichtfeld://runtime/jobs/<job_id>`
(`AGENTS.md:12-27`).

Runtime jobs are named; the one we care about is `training.main`
(`AGENTS.md:43`). Documented "Load Dataset And Train" playbook:
`scene_load_dataset` → read `lichtfeld://scene/state` → `training_start` →
"watch `training.main` through `runtime_job_*` or `runtime_events_tail`"
(`AGENTS.md:52-57`). For long-running work, pair the mutating call with
`runtime_job_describe`, `runtime_job_wait`, or `runtime_events_tail`
"instead of sleeping" (`AGENTS.md:35`).

Query tools register directly — `training.get_state`
(`src/mcp/mcp_tools.cpp:446`), `training.list_operations` (`:603`),
`training.get_loss_history` (`:640`) — via `ToolRegistry::register_tool`
(`:128`). Command tools derive from operators at runtime:
`ToolRegistry::operation_to_tool` names them `target + "." + op.name`
(`:286-290`), which is why `training_start` / `scene_load_dataset` appear in
the playbook but not as literal strings in the tool table. Tool metadata lives
under `_meta` keys such as `app.lichtfeld/long_running` and
`app.lichtfeld/runtime` (`AGENTS.md:34`); standard
`readOnlyHint`/`destructiveHint` hints are separate.

### LichtFeld surface (c): nanobind Python `ControlHooks`

The nanobind module is `lichtfeld` (`NB_MODULE(lichtfeld, m)`,
`src/python/lfs/module.cpp:686`). Five hook points are exposed as an enum
`lichtfeld.Hook` (`module.cpp:735-740`): `training_start`, `iteration_start`,
`pre_optimizer_step`, `post_step`, `training_end` — backed by
`ControlHook::{TrainingStart,IterationStart,PreOptimizerStep,PostStep,TrainingEnd}`
(`module.cpp:409-413`).

Two registration styles exist:

- **Decorator functions** — `on_training_start`, `on_iteration_start`,
  `on_post_step`, `on_pre_optimizer_step`, `on_training_end`
  (`module.cpp:2241-2275`), each calling `register_hook(ControlHook, cb)`
  (`module.cpp:660-668`). `_clear_training_hooks` is registered with `atexit`
  (`module.cpp:2276-2277`).
- **Scoped session** — `lichtfeld.ControlSession` (`PyControlSession`, bound at
  `module.cpp:742-749`) with the same five `on_*` methods (`module.cpp:409-413`);
  its destructor unregisters every callback (`clear()`, `module.cpp:400-407`).

Hook payloads are a plain dict — `build_python_hook_payload` sets
`iter`/`iteration`, `loss`, `num_splats`/`num_gaussians`, and `is_refining`
(`module.cpp:374-383`). Inside a hook the C++ side exposes the live
trainer/scene through `get_scene_internal`, which in headless mode resolves via
`g_current_trainer` (`module.cpp:677`), so a hook can read and write the
Gaussians of the run it is attached to.

### Viewer surface (stripped load path)

Per `CONTRACT.md` Viewer fence, the product surface here is **not** the full
`arachnid-flight` operator console. Cite these as the load/render sources:

- `orin-drone/flight-ui-static/static/scan-viewer.js` — point-cloud / splat
  decode + visualize layer (engine copy under
  `arachnid-ops/apps/engine/static/scan-viewer.js`).
- `arachnid-ops/apps/engine/static/pc-renderer.js` — Three.js point-cloud /
  mesh renderer (`mountPointCloudRenderer`, `PLYLoader` for vertex-colored
  PLY at `:840+`).
- Thermal appearance toggle: `window.__arachnidSetThermal(bool)` /
  `__arachnidThermalOn` (`orin-drone/flight-ui-static/static/scanner-client.js:289-293`;
  engine twin `arachnid-ops/apps/engine/static/scanner-client.js:289-293`).
  Scan-inspect thermal-on-geometry is the prior-art appearance path to strip
  down to — RGB geometry stays; thermal is recolor only.

`:8797` may host that Viewer plus pipeline artifact files (trained PLY/SOG/SPZ,
`poses/` sidecars) as a **static file server only**. It is not a job-control
product surface.

## What we take / change

- **Rename the train stage in `splat_all_v2`.** Today's `brush` stage
  (`arachnid-ops/apps/engine/scripts/poses/splat_all_v2.sh:19,113-119,328-368`)
  becomes a `train` stage that invokes `lichtfeld-studio --headless` against a
  `poses/` directory. That is the structural fix for Brush's
  "auto-discovers the COLMAP model with NO flag" and "prints NOTHING when run
  headless" faults (`CONTRACT.md`; `splat_all_v2.sh:23,331-334`).
- **CLI is the batch spine; MCP is for observability; hooks are for
  supervision.** We do **not** run the L4 trainer through the MCP
  `training_start` operator in the batch path — that playbook assumes a running
  GUI app with a loaded scene (`AGENTS.md:52-56`). The unattended stage is one
  headless CLI process. MCP attaches read-mostly to watch `training.main`.
  Hooks load into the CLI process to inject confidence/pose logic.
- **Viewer load = trained splat + optional thermal appearance.** The long-term
  contract is: load real `poses/` + trained splat/mesh (PLY/SOG/SPZ) in
  `scan-viewer.js` / `pc-renderer.js`, with `__arachnidSetThermal` flipping
  appearance. We deliberately do **not** treat CDR mcap, FLOW rail,
  `studioRun` / `/api/studio/*`, or `make_splat_sample.py` as the product UI.
  `make_splat_sample.py` remains prior-art fixture glue only (cite, do not
  graft as the Viewer).
- **We take `--save-project-at-iter` as the mid-run snapshot source** (export
  PLY for early Viewer preview) and `--render-camera-path` as an optional
  server-side preview render — not as a console job API.
- **We do NOT** build bespoke IPC or re-implement progress reporting: MCP
  `runtime_events_tail` + `runtime_job_wait` already exist (`AGENTS.md:35`). We
  also do **not** port any of this to Metal now — the CUDA-on-L4 automation
  here is the parity oracle for the future Metal port (`CONTRACT.md`,
  `docs/00-overview/FUTURE-metal-port.md`).

## Design

### Stage → surface assignment

| Pipeline stage (`splat_all_v2`) | Automation surface | Why |
|---|---|---|
| `frames` | shell (ffmpeg) | no LichtFeld involvement |
| `colmap` / `geo` | front-end (`poses/`) | produces the `poses/` contract; see `pipeline-and-gates.md` |
| **`train`** (was `brush`) | **(a) headless CLI** + **(c) hooks** | one unattended process; hooks inject depth-confidence/pose logic |
| train monitoring | **(b) MCP** `training.main` | live loss / gaussian count without touching the run |
| Viewer inspect | static serve + `scan-viewer.js` / `pc-renderer.js` | load trained PLY/splat (+ optional `__arachnidSetThermal`) |

### (a) The headless train invocation

The `train` stage runs one command on the L4 against a `poses/` directory that
already satisfies the contract (`sparse/0/*.bin`, `depth/`, `conf/`, `meta/`):

```
lichtfeld-studio \
  --headless \
  --data-path  <site>/ \
  --output-path <site>/train/ \
  --output-name <site> \
  --iter 30000 \
  --strategy mcmc \
  --use-depth-loss --depth-loss-weight <w> --depth-loss-mode <mode> \
  --eval \
  --save-project-at-iter 7000 \
  --save-project-path <site>/train/project.licht
```

Every flag above is verified in `argument_parser.cpp` (see Current state). The
COLMAP model is selected by `--data-path` — the fix for Brush autodiscovery.
The depth-loss triple is the hookpoint the depth bridge fills (values owned by
`training-losses-hookpoints.md`); this doc only guarantees the flags are stable
CLI surface. `--save-project-at-iter 7000` drops a mid-run `.licht` we can
export to PLY for an early Viewer preview.

Resume path (crash / spot-instance preemption on the L4): `--headless --resume
<site>/train/project.licht` (`argument_parser.cpp:309,824-826`). Because
`splat_all_v2 --redo train` is idempotent over `.done` flags, a resumed run
rejoins the same stage slot.

### (c) The hook module

We inject supervision by pointing LichtFeld at a small Python hook module
(loaded through the embedded interpreter / plugin path). The
`iteration_start` / `pre_optimizer_step` hooks are where confidence and pose
logic land; `post_step` is where we stream progress to a sidecar file; 
`training_end` finalizes.

```python
import lichtfeld as lf

sess = lf.ControlSession()          # RAII: unregisters on GC (module.cpp:400-413)

@sess.on_iteration_start            # ControlHook::IterationStart (module.cpp:410)
def _gate(iteration, loss, num_gaussians, is_refining):
    # CoMe/NSL confidence + PRISM-VO pose polish read/write the live scene
    # via get_scene_internal → g_current_trainer (module.cpp:677).
    ...

@sess.on_post_step                  # ControlHook::PostStep (module.cpp:412)
def _beat(iteration, loss, num_gaussians, is_refining):
    emit_progress(iter=iteration, loss=loss, num_splats=num_gaussians)
```

Callback arity matches the C++ binding: the scoped-session path calls
`fn(ctx.iteration, ctx.loss, ctx.num_gaussians, ctx.is_refining)`
(`module.cpp:421-427`), while the decorator path receives the dict payload
(`build_python_hook_payload`, `module.cpp:374-383`). We standardize on the
scoped `ControlSession` for the batch job so cleanup is deterministic and does
not rely on the `atexit`-registered `_clear_training_hooks`
(`module.cpp:2276-2277`).

The specific confidence/pose math is owned by the reference-integration docs
(`come-integration.md`, `nsl-slam-integration.md`, `prism-vo-integration.md`);
this doc fixes only the hook contract they plug into.

### (b) MCP monitoring bridge

While the CLI job trains, a thin monitor attaches over MCP to surface progress
without perturbing the run:

```
initialize
resources/read  lichtfeld://runtime/catalog        # discover job ids (AGENTS.md:12)
resources/read  lichtfeld://runtime/jobs/training.main   # job state (AGENTS.md:27,43)
tools/call      training.get_loss_history           # mcp_tools.cpp:640
runtime_events_tail  training.main                  # AGENTS.md:35,57
```

`training.get_state` (`mcp_tools.cpp:446`) and `training.get_loss_history`
(`mcp_tools.cpp:640`) are read-only query tools, so polling them cannot corrupt
the run. Progress lands in a sidecar / log the operator (or a thin status page)
can read — **not** into a FLOW rail or studio job API.

Ports never collide: LichtFeld MCP is `:45677`; the optional static Viewer host
is `:8797`. When the L4 runs headless with no GUI, the MCP monitor path is
optional; the `post_step` progress sidecar is the always-on channel, and MCP is
the richer view when the app/bridge is up.

### Viewer load (PLY/splat + thermal appearance)

```
 poses/<site>/  ──(a) headless CLI──▶  <site>/train/<site>_30000.ply
      │                                 <site>/train/project.licht  (--save-project-at-iter)
      │                                        │
      │            (b) MCP training.main ◀─────┤  live loss / gaussians
      │            (c) hooks post_step  ───────┘  progress sidecar
      ▼
 :8797 static files  ──▶  scan-viewer.js + pc-renderer.js
                              load PLY / SOG / SPZ (+ poses/ for context)
                              optional __arachnidSetThermal(on)  # appearance only
```

The Viewer:

1. Fetches the trained splat artifact (PLY at minimum; SOG/SPZ when exported)
   and renders via `pc-renderer.js` (`PLYLoader` / point buffer path).
2. Optionally applies thermal appearance over the **same** RGB geometry via
   `__arachnidSetThermal` — geometry does not change; colors do.
3. Does **not** depend on arachnid-flight routes, map/OSM, telemetry chrome,
   bag/S3 upload, INSPECT PiP, live Orin thermal feed, or Pipeline Studio FLOW.

Early preview: export PLY from the `--save-project-at-iter 7000` `.licht` and
serve that file the same way while the full run continues.

## Interfaces & contract touchpoints

**`poses/` contract fields consumed (read-only):**
- `sparse/0/{cameras,images,points3D}.bin` → LichtFeld `--data-path` loader.
- `depth/%04d.png`, `conf/%04d.png` → depth-loss flags (`--use-depth-loss`
  etc.); the hook layer reads `conf/` for confidence weighting.
- `meta/geo.json` (`scale_source`, `T_enu_from_model`) → metric framing for
  Viewer load / verification (not a fixture-UI contract).
- `meta/frames.json` (`pose_source`, depth affine) → available to the
  pose-polish hook.

**LichtFeld surfaces driven:**
- CLI: `--headless`, `-d/--data-path`, `-o/--output-path`, `-i/--iter`,
  `--strategy`, `--use-depth-loss`/`--depth-loss-weight`/`--depth-loss-mode`,
  `--use-normal-loss`, `--eval`, `--save-project-at-iter`, `--save-project-path`,
  `--output-name`, `--resume`, `--render-camera-path`/`--render-load`/
  `--render-output`.
- MCP: resources `lichtfeld://runtime/catalog`,
  `lichtfeld://runtime/jobs/training.main`; tools `training.get_state`,
  `training.get_loss_history`, `training.list_operations`; helpers
  `runtime_job_wait`/`runtime_job_describe`/`runtime_events_tail`.
- Python hooks: `lichtfeld.ControlSession` +
  `on_{training_start,iteration_start,pre_optimizer_step,post_step,training_end}`;
  payload keys `iter/iteration`, `loss`, `num_splats/num_gaussians`,
  `is_refining`.

**ARACHNID scripts / sources reused:**
- `arachnid-ops/apps/engine/scripts/poses/splat_all_v2.sh` — `brush` → `train`
  stage (headless CLI).
- Viewer cite-only:
  `orin-drone/flight-ui-static/static/scan-viewer.js`,
  `arachnid-ops/apps/engine/static/pc-renderer.js`,
  `__arachnidSetThermal` in `scanner-client.js` (flight-ui-static + engine).
- `:8797` — optional static host for Viewer + artifact files only.
- `make_splat_sample.py` — prior-art fixture glue only; not the Viewer product.

**Sibling docs:** stage gates and end-to-end flow in
`docs/00-overview/pipeline-and-gates.md`; CUDA trainer build/run on the L4 in
`docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md`; loss-flag values /
supervision schedule in `docs/10-lichtfeld/training-losses-hookpoints.md`.

## Risks & open questions

- **Headless + embedded Python on a GUI-first app.** LichtFeld is
  SDL3/Vulkan/RmlUi; `--headless` is validated (`argument_parser.cpp:824-826`),
  but whether the nanobind hook path and the MCP server both initialize cleanly
  with no window on the L4 is a build-time check owned by
  `deploy-lichtfeld-cuda-l4.md`. If MCP needs the GUI event loop, the
  `post_step` progress sidecar is the fallback monitoring channel.
- **MCP `training_start` vs CLI.** The `AGENTS.md` train playbook assumes a
  loaded scene in a running app; our batch path deliberately does not use it.
  If we later want a single long-lived L4 app serving many jobs over MCP, the
  assignment table changes and `runtime_job` ids beyond `training.main` come
  into play — deferred.
- **Hook callback arity drift.** Decorator hooks get a dict; scoped-session
  hooks get four positional args (`module.cpp:374-383` vs `:421-427`). Mixing
  the two styles in one module is an easy footgun; we standardize on
  `ControlSession`.
- **Snapshot cadence vs cost.** `--save-project-at-iter` takes a single
  iteration; multi-preview snapshots may need repeated runs or upstream list
  support — verify before relying on multi-snapshot behavior.
- **Viewer strip scope.** `scan-viewer.js` / `pc-renderer.js` today sit beside
  full console chrome. The fence requires citing and stripping to load + thermal
  appearance only; accidental grafting of FLOW / studio APIs / flight routes is
  the main regression risk for this doc's consumers.

## Citations

LichtFeld fork (`~/dev/arachnid-lichtfeld`, branch `metal-port`):
- `src/core/argument_parser.cpp:40` — `--iter` binding
- `src/core/argument_parser.cpp:41,88` — `--strategy` binding + `mrnf_defaults()` display
- `src/core/argument_parser.cpp:60-64,73,78` — depth/normal/bilateral/eval loss flags
- `src/core/argument_parser.cpp:79,494` — `--headless` binding + flag
- `src/core/argument_parser.cpp:307-315` — documented example invocations
- `src/core/argument_parser.cpp:330` — `--resume`
- `src/core/argument_parser.cpp:331,357,358,700-712` — `--render-camera-path` + `--render-load`/`--render-output` + validation
- `src/core/argument_parser.cpp:339,340,341` — `--data-path`, `--output-path`, `--output-name`
- `src/core/argument_parser.cpp:370` — `-i/--iter` flag
- `src/core/argument_parser.cpp:480-487,1116-1117` — `--save-project-at-iter` / `--save-project-path`
- `src/core/argument_parser.cpp:824-826,851-854` — headless / training-mode requirement checks
- `src/python/lfs/module.cpp:686` — `NB_MODULE(lichtfeld, m)`
- `src/python/lfs/module.cpp:374-383` — `build_python_hook_payload` keys
- `src/python/lfs/module.cpp:400-427` — `PyControlSession` clear + callback arity
- `src/python/lfs/module.cpp:409-413` — five `on_*` → `ControlHook::*`
- `src/python/lfs/module.cpp:660-668` — `register_hook`
- `src/python/lfs/module.cpp:677` — `get_scene_internal` → `g_current_trainer` (headless)
- `src/python/lfs/module.cpp:735-749` — `lichtfeld.Hook` enum + `ControlSession` binding
- `src/python/lfs/module.cpp:2241-2277` — decorator hook functions + `_clear_training_hooks`/`atexit`
- `src/mcp/mcp_http_server.hpp:27,51` — MCP default port `45677`
- `src/core/user_paths.cpp:282` — `45677` in user prefs
- `src/mcp/mcp_tools.cpp:128` — `ToolRegistry::register_tool`
- `src/mcp/mcp_tools.cpp:286-290` — `operation_to_tool` naming `target + "." + op.name`
- `src/mcp/mcp_tools.cpp:446,603,640` — `training.get_state` / `training.list_operations` / `training.get_loss_history`
- `AGENTS.md:7-9` — `.mcp.json` + `scripts/lichtfeld_mcp_bridge.py`
- `AGENTS.md:10-27` — `tools/list`/`resources/list`, `lichtfeld://runtime/*` resources
- `AGENTS.md:34-35` — `_meta` keys; `runtime_job_*` / `runtime_events_tail`
- `AGENTS.md:43,52-57` — `training.main`; Load-Dataset-And-Train playbook

ARACHNID (Viewer + pipeline):
- `arachnid-ops/apps/engine/scripts/poses/splat_all_v2.sh:3,19,113-119` — pipeline stages + `--redo`
- `arachnid-ops/apps/engine/scripts/poses/splat_all_v2.sh:23,34,328-368` — Brush headless-no-logs + binary + stage body (becomes `train`)
- `orin-drone/flight-ui-static/static/scan-viewer.js` — Viewer decode/visualize source (cite, do not graft flight site)
- `arachnid-ops/apps/engine/static/pc-renderer.js` — point-cloud / PLY render (`PLYLoader`, `mountPointCloudRenderer`)
- `orin-drone/flight-ui-static/static/scanner-client.js:289-293` — `__arachnidSetThermal` / `__arachnidThermalOn`
- `arachnid-ops/apps/engine/static/scanner-client.js:289-293` — engine twin of the thermal toggle
- `arachnid-ops/apps/engine/scripts/segment-align/make_splat_sample.py` — prior-art fixture glue only (not Viewer UI)

Other:
- `CONTRACT.md` — problem statement, Brush faults, `poses/` contract, Viewer fence + glossary
- `docs/00-overview/pipeline-and-gates.md` — stage gates + end-to-end flow (sibling)
- `docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md` — CUDA trainer build/run on L4 (sibling)
- `docs/10-lichtfeld/training-losses-hookpoints.md` — loss values / supervision schedule (sibling)
