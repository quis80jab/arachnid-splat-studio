# Automation & engine-console integration

How we drive LichtFeld-Studio without a human at the keyboard, and how each automation
surface wires into the ARACHNID `:8797` engine console and `splat_all_v2`.

## Purpose

The Trainer (LichtFeld-Studio, CUDA on the L4) replaces Brush inside an existing,
already-automated pipeline: `splat_all_v2.sh` runs stage-by-stage, and the `:8797`
Console kicks stages off and shows their output. For that swap to be invisible to the
rest of the pipeline, LichtFeld has to be drivable three ways — a batch CLI for the
unattended train step, a live control channel for monitoring a running job, and an
in-process hook layer for injecting our confidence/pose logic mid-training. LichtFeld
already ships all three (headless CLI, a native C++ MCP server on `:45677`, and nanobind
`ControlHooks`). This doc picks which surface each pipeline stage uses and specifies how
the trained splat and its snapshots flow back to the Console via `make_splat_sample.py`.
It fixes the Brush complaint from `CONTRACT.md` directly: Brush is "a year-old black-box
prebuilt binary — no logs" that the Console cannot inspect; LichtFeld's MCP job model and
Python hooks make the train step observable and steerable.

## Current state

### LichtFeld surface (a): headless CLI

`src/core/argument_parser.cpp` defines a flat CLI whose training options are declared once
in an `OPTIMIZATION_CLI_BINDINGS` array and reused everywhere.

- `--headless` (bool) — `OptimizationCliBinding{"--headless", "headless", Bool}`
  (`src/core/argument_parser.cpp:79`; flag wiring `:494`). Headless mode is validated:
  it "requires `--data-path` or `--resume`" (`:824-826`).
- `-d, --data-path` — `ValueFlag<std::string> data_path` (`:339`); training mode
  "requires both `--data-path` and `--output-path`" (`:851-854`).
- `-o, --output-path` — `ValueFlag<std::string> output_path` (`:340`).
- `-i, --iter` — `OptimizationCliBinding{"--iter", "iterations", Integer}` (`:40`;
  flag `:370`).
- `--strategy` — `OptimizationCliBinding{"--strategy", "strategy", String, false,
  "; legacy aliases: mnrf, lfs"}` (`:41`). The registry default is `mrnf`
  (`optimization_default_display` reads `OptimizationParameters::mrnf_defaults()`,
  `:82`).
- Loss flags used as our supervision knobs: `--use-depth-loss` (`:60`),
  `--depth-loss-weight` (`:61`), `--depth-loss-mode` (`:62`), `--use-normal-loss`
  (`:64`), `--normal-loss-weight` (`:65`), `--bilateral-grid` (`:73`), `--eval` (`:78`).
- `--save-project-at-iter <N>` and `--save-project-path <path>` — snapshot the training
  state to a `.licht` project mid-run; the path "default: `<output>/project.licht`"
  (`ValueFlag<uint32_t> save_project_at_iteration` `:480`; `ValueFlag<std::string>
  save_project_path` `:484-487`; applied at `:1116-1117`).
- `--output-name` — "Output filename (replaces default `splat_ITER.ply` stem)" (`:341`).
- `--resume <checkpoint>` — "Resume training from a `.resume` checkpoint or `.licht`
  project" (`:330`).
- `--render-camera-path <path.json>` — a distinct mode that renders a JSON camera-keyframe
  path to video, "headless (no GUI/window). Requires `--render-load` and `--render-output`"
  (`:331`; validation `:700-712`; `--render-load` `:357`, `--render-output` `:358`).

The documented invocations (`:307-315`) confirm the shapes we depend on:

```
lichtfeld-studio -d ./data -o ./output --save-project-at-iter 7000
lichtfeld-studio --headless --resume session.licht
lichtfeld-studio --render-camera-path path.json --render-load model.ply --render-output out.mp4
```

### LichtFeld surface (b): native C++ MCP server (`:45677`)

`AGENTS.md` is the authoritative guide. The server default port is `45677`
(`src/mcp/mcp_http_server.hpp:27,51`; also seeded in user prefs
`src/core/user_paths.cpp:282`). `AGENTS.md` documents the endpoint
`http://localhost:45677/mcp`, a bridge launcher `scripts/lichtfeld_mcp_bridge.py` behind
`.mcp.json` (`AGENTS.md:7-9`), and the discovery flow: "Initialize first, then use
`tools/list` and `resources/list`" (`AGENTS.md:10`). Discovery resources include
`lichtfeld://runtime/catalog`, `lichtfeld://runtime/state`, and per-job
`lichtfeld://runtime/jobs/<job_id>` (`AGENTS.md:12-27`).

Runtime jobs are named; the one we care about is `training.main` (`AGENTS.md:43`). The
documented "Load Dataset And Train" playbook is: `scene_load_dataset` →
read `lichtfeld://scene/state` → `training_start` → "watch `training.main` through
`runtime_job_*` or `runtime_events_tail`" (`AGENTS.md:52-57`). For long-running work,
`AGENTS.md:35` says pair the mutating call with `runtime_job_describe`,
`runtime_job_wait`, or `runtime_events_tail` "instead of sleeping."

Tools split two ways. Query tools are registered directly — `training.get_state`
(`src/mcp/mcp_tools.cpp:446`), `training.list_operations` (`:603`),
`training.get_loss_history` (`:640`) — via `ToolRegistry::register_tool`
(`:128`). Command tools are derived from operators at runtime:
`ToolRegistry::operation_to_tool` names them `target + "." + op.name`
(`:290`), which is why `training_start` / `scene_load_dataset` appear in the playbook
but not as literal strings in the tool table. Tool metadata lives under `_meta` keys such
as `app.lichtfeld/long_running` and `app.lichtfeld/runtime` (`AGENTS.md:34`); the standard
`readOnlyHint`/`destructiveHint` hints are separate.

### LichtFeld surface (c): nanobind Python `ControlHooks`

The nanobind module is `lichtfeld` (`NB_MODULE(lichtfeld, m)`,
`src/python/lfs/module.cpp:686`). Five hook points are exposed as an enum
`lichtfeld.Hook` (`module.cpp:735-740`): `training_start`, `iteration_start`,
`pre_optimizer_step`, `post_step`, `training_end` — backed by
`ControlHook::{TrainingStart,IterationStart,PreOptimizerStep,PostStep,TrainingEnd}`
(`module.cpp:409-413`).

Two registration styles exist:

- **Decorator functions** — `on_training_start`, `on_iteration_start`, `on_post_step`,
  `on_pre_optimizer_step`, `on_training_end` (`module.cpp:2241-2275`), each calling
  `register_hook(ControlHook, cb)` (`module.cpp:660-668`). `_clear_training_hooks` is
  registered with `atexit` (`module.cpp:2277`).
- **Scoped session** — `lichtfeld.ControlSession` (`PyControlSession`, bound at
  `module.cpp` after `:742`) with the same five `on_*` methods (`module.cpp:409-413`);
  its destructor unregisters every callback (`clear()`, `module.cpp:401-407`).

Hook payloads are a plain dict — `build_python_hook_payload` sets `iter`/`iteration`,
`loss`, `num_splats`/`num_gaussians`, and `is_refining` (`module.cpp:374-383`). Inside a
hook the C++ side exposes the live trainer/scene through `get_scene_internal`, which in
headless mode resolves via `g_current_trainer` (`module.cpp:677`), so a hook can read and
write the Gaussians of the run it is attached to.

### ARACHNID Console surface

The Console is the static engine app served by `local-server.mjs` on port `8797`
(`.../apps/engine/scripts/local-server.mjs:19`, default `PORT || 8797`). It runs
pipeline stages by shelling out: `studioRun(site, stage)` spawns
`zsh splat_all_v2.sh --only <site> --redo <stage>` and tees stdout/stderr into a per-job
log (`local-server.mjs:179-201`), exposed over `POST /api/studio/run?site=&stage=`
(`:313-318`) and polled via `/api/studio/job` (`:320`). The whitelisted stages today are
`["frames", "colmap", "brush", "fixture"]` (`local-server.mjs:180`).

`splat_all_v2.sh` is the runner: `frames (ffmpeg) → tuned COLMAP with GPS priors → ENU
georef → Brush 3DGS` (`.../scripts/poses/splat_all_v2.sh:3`), with `--redo`
stages `frames|colmap|geo|brush|fixture` (`:19,113-119`). The `brush` stage today
invokes the Brush binary (`BRUSH=.../brush_app`, `:34`; stage body `:328-368`) and
`CONTRACT.md` records its two structural faults — it "auto-discovers the COLMAP model
with NO flag to select one" (`:331-334`) and "prints NOTHING when run headless"
(`:23`). The `fixture` stage runs `make_splat_sample.py` on the trained `.ply`
(`:381-384`).

`make_splat_sample.py` converts a 3DGS PLY into a Console CDR mcap fixture: Gaussian
centers + SH DC colors, opacity filter, an `Rx(180°)` Y-down→Y-up flip, and a **metric
pre-scale** that is measured (`--geo <sidecar>`) or operator-stated (`--scale`) and
"NO default" — it refuses when `scale_source == "none"`
(`.../scripts/segment-align/make_splat_sample.py:1-17,38-64`). Stages are declared once
in `static/stage-manifest.js` — "edit stages HERE and nowhere else" (`:7`).

## What we take / change

- **Rename the train stage, keep the wiring.** The `splat_all_v2.sh` `brush` stage
  becomes a `train` stage that calls LichtFeld headless. The Console's `studioRun`
  whitelist changes `"brush"` → `"train"` in one place (`local-server.mjs:180`) and the
  matching `stage-manifest.js` node label, per its "edit stages HERE" rule. No new job
  system: we keep `studioRun`'s spawn-and-tee model, which finally gives the train step
  real logs (the exact Brush gap).
- **CLI is the batch spine; MCP is for observability; hooks are for supervision.** We do
  not run the L4 trainer through the MCP `training_start` operator in the batch path —
  that path assumes a running GUI app with a loaded scene (`AGENTS.md:52-56`). The
  unattended stage is a single headless CLI process. MCP is attached read-mostly to watch
  `training.main`. Hooks are loaded into the CLI process to inject confidence/pose logic.
- **We take `--save-project-at-iter` as the snapshot source** feeding intermediate
  fixtures to the Console, and `--render-camera-path` as an optional server-side preview
  render.
- **We do NOT** build a bespoke IPC or re-implement progress reporting: MCP
  `runtime_events_tail` + `runtime_job_wait` already exist (`AGENTS.md:35`). We also do
  **not** port any of this to Metal now — the CUDA-on-L4 automation described here is the
  parity oracle the future Metal port must reproduce (`CONTRACT.md`,
  `docs/00-overview/FUTURE-metal-port.md`).

## Design

### Stage → surface assignment

| Pipeline stage (`splat_all_v2`) | Automation surface | Why |
|---|---|---|
| `frames` | shell (ffmpeg) | no LichtFeld involvement |
| `colmap` / `geo` | front-end (`poses/`) | produces the `poses/` contract; see `pipeline-and-gates.md` |
| **`train`** (was `brush`) | **(a) headless CLI** + **(c) hooks** | one unattended process; hooks inject depth-confidence/pose logic |
| train monitoring | **(b) MCP** `training.main` | live loss/gaussian count into the Console without touching the run |
| `fixture` | shell → `make_splat_sample.py` | trained `.ply` → Console CDR mcap |

### (a) The headless train invocation

The `train` stage runs one command on the L4 against a `poses/` directory that already
satisfies the contract (`sparse/0/*.bin`, `depth/`, `conf/`, `meta/`):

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

Every flag above is verified in `argument_parser.cpp` (see Current state). The COLMAP
model is selected by `--data-path` — this is the structural fix for the Brush
"auto-discovers with NO flag" hazard (`CONTRACT.md`; `splat_all_v2.sh:331-334`). The
depth-loss triple is the hookpoint the depth bridge fills (values owned by
`training-losses-hookpoints.md`); this doc only guarantees the flags are stable CLI
surface. `--save-project-at-iter 7000` drops a mid-run `.licht` we turn into an early
preview fixture.

Resume path (crash / spot-instance preemption on the L4): `--headless --resume
<site>/train/project.licht` (`argument_parser.cpp:309,824-826`). Because the Console's
`--redo train` is idempotent over `.done` flags, a resumed run rejoins the same stage
slot.

### (c) The hook module

We inject supervision by pointing LichtFeld at a small Python hook module (loaded through
the embedded interpreter / plugin path). The `iteration_start` / `pre_optimizer_step`
hooks are where the confidence and pose logic land; `post_step` is where we stream
progress out to a file the MCP/Console can read; `training_end` finalizes.

```python
import lichtfeld as lf

sess = lf.ControlSession()          # RAII: unregisters on GC (module.cpp:401-413)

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
(`build_python_hook_payload`, `module.cpp:374-383`). We standardize on the scoped
`ControlSession` for the batch job so cleanup is deterministic and does not rely on the
`atexit`-registered `_clear_training_hooks` (`module.cpp:2277`).

The specific confidence/pose math is owned by the reference-integration docs
(`come-integration.md`, `nsl-slam-integration.md`, `prism-vo-integration.md`); this doc
fixes only the hook contract they plug into.

### (b) MCP monitoring bridge

While the CLI job trains, a thin monitor attaches over MCP to surface progress in the
Console without perturbing the run:

```
initialize
resources/read  lichtfeld://runtime/catalog        # discover job ids (AGENTS.md:12)
resources/read  lichtfeld://runtime/jobs/training.main   # job state (AGENTS.md:27,43)
tools/call      training.get_loss_history           # mcp_tools.cpp:640
runtime_events_tail  training.main                  # AGENTS.md:35,57
```

`training.get_state` (`mcp_tools.cpp:446`) and `training.get_loss_history`
(`mcp_tools.cpp:640`) are read-only query tools, so polling them cannot corrupt the run.
The monitor forwards `{iter, loss, num_splats}` into the Console's existing
`arachnid.progress/v1` beat vocabulary (`stage-manifest.js:38-57`), mapping the `train`
stage onto the `renders`/`SPLAT + PATH` beat family already rendered by the Pipeline
Studio FLOW rail.

Note the two ports never collide: LichtFeld MCP is `:45677`, the Console is `:8797`.
When the L4 runs headless with no GUI, the MCP monitor path is optional; the `post_step`
hook writing a progress sidecar is the always-on channel, and MCP is the richer view when
the app/bridge is up.

### Flow back to the `:8797` Console

```
 poses/<site>/  ──(a) headless CLI──▶  <site>/train/<site>_30000.ply
      │                                 <site>/train/project.licht  (--save-project-at-iter)
      │                                        │
      │            (b) MCP training.main ◀─────┤  live loss / gaussians  ──▶ :8797 progress beats
      │            (c) hooks post_step  ───────┘  progress sidecar
      ▼
 make_splat_sample.py <site>_30000.ply --geo poses/<site>/meta/geo.json
      │   (metric pre-scale from meta/geo.json scale_source; refuses if "none")
      ▼
 <site>.cdr.mcap  ──▶  :8797 Console fixture (studioRun --redo fixture)
```

The `fixture` stage is unchanged: it calls `make_splat_sample.py` on the trained PLY
(`splat_all_v2.sh:381-384`) with `--geo poses/<site>/meta/geo.json`, so the fixture
inherits the contract's `scale_source` and the tool's refuse-on-`none` guard
(`make_splat_sample.py:38-64`). The `--save-project-at-iter 7000` `.licht` gives an early
low-iteration preview: export its PLY, run the same `make_splat_sample.py`, and the
Console shows a coarse splat while the full run continues.

## Interfaces & contract touchpoints

**`poses/` contract fields consumed (read-only):**
- `sparse/0/{cameras,images,points3D}.bin` → LichtFeld `--data-path` loader.
- `depth/%04d.png`, `conf/%04d.png` → depth-loss flags (`--use-depth-loss` etc.); the
  hook layer reads `conf/` for confidence weighting.
- `meta/geo.json` (`scale_source`, `T_enu_from_model`) → `make_splat_sample.py --geo`
  for metric pre-scale of the fixture.
- `meta/frames.json` (`pose_source`, depth affine) → available to the pose-polish hook.

**LichtFeld surfaces driven:**
- CLI: `--headless`, `-d/--data-path`, `-o/--output-path`, `-i/--iter`, `--strategy`,
  `--use-depth-loss`/`--depth-loss-weight`/`--depth-loss-mode`, `--use-normal-loss`,
  `--eval`, `--save-project-at-iter`, `--save-project-path`, `--output-name`, `--resume`,
  `--render-camera-path`/`--render-load`/`--render-output`.
- MCP: resources `lichtfeld://runtime/catalog`, `lichtfeld://runtime/jobs/training.main`;
  tools `training.get_state`, `training.get_loss_history`, `training.list_operations`;
  helpers `runtime_job_wait`/`runtime_job_describe`/`runtime_events_tail`.
- Python hooks: `lichtfeld.ControlSession` + `on_{training_start,iteration_start,
  pre_optimizer_step,post_step,training_end}`; payload keys `iter/iteration`, `loss`,
  `num_splats/num_gaussians`, `is_refining`.

**ARACHNID scripts reused / edited:**
- `arachnid-ops/apps/engine/scripts/poses/splat_all_v2.sh` — `brush` stage → `train`
  stage (headless CLI); `fixture` stage unchanged.
- `arachnid-ops/apps/engine/scripts/local-server.mjs` — `studioRun` whitelist
  `"brush"`→`"train"` (`:180`); spawn/log model reused as-is.
- `arachnid-ops/apps/engine/static/stage-manifest.js` — stage label edit (single source).
- `arachnid-ops/apps/engine/scripts/segment-align/make_splat_sample.py` — fixture bridge,
  unchanged; still the only writer of Console CDR mcaps.

**Sibling docs:** stage gates and the end-to-end flow are defined in
`docs/00-overview/pipeline-and-gates.md`; build/run of the CUDA trainer on the L4 is in
`docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md`. Loss-flag values and the supervision
schedule are owned by `docs/10-lichtfeld/training-losses-hookpoints.md`.

## Risks & open questions

- **Headless + embedded Python on a GUI-first app.** LichtFeld is SDL3/Vulkan/RmlUi;
  `--headless` is validated (`argument_parser.cpp:824-826`), but whether the nanobind
  hook path and the MCP server both initialize cleanly with no window on the L4 is a
  build-time check owned by `deploy-lichtfeld-cuda-l4.md`. If the MCP server needs the GUI
  event loop, the `post_step` progress sidecar is the fallback monitoring channel.
- **MCP `training_start` vs CLI.** The `AGENTS.md` train playbook assumes a loaded scene
  in a running app; our batch path deliberately does not use it. If we later want a
  single long-lived L4 app serving many jobs over MCP, the assignment table changes and
  `runtime_job` ids beyond `training.main` come into play — deferred.
- **Hook callback arity drift.** Decorator hooks get a dict; scoped-session hooks get
  four positional args (`module.cpp:374-383` vs `:421-427`). Mixing the two styles in one
  module is an easy footgun; we standardize on `ControlSession`.
- **Snapshot cadence vs cost.** `--save-project-at-iter` takes a single iteration; if we
  want several early previews we need repeated snapshots, which upstream may not support
  as a list — to verify against the fork before relying on multi-snapshot behavior.
- **Progress-beat mapping.** The `train` stage has no dedicated `arachnid.progress/v1`
  beat yet (`stage-manifest.js:38-57` predates it); we reuse the `renders` beat, which is
  approximate. A dedicated beat is a small manifest edit, deferred to
  `pipeline-and-gates.md`.

## Citations

LichtFeld fork (`~/dev/arachnid-lichtfeld`, branch `metal-port`):
- `src/core/argument_parser.cpp:40` — `--iter` binding
- `src/core/argument_parser.cpp:41,82` — `--strategy` binding + `mrnf` default display
- `src/core/argument_parser.cpp:60-65,73,78` — depth/normal/bilateral/eval loss flags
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
- `src/python/lfs/module.cpp:401-427` — `PyControlSession` add/clear + callback arity
- `src/python/lfs/module.cpp:409-413` — five `on_*` → `ControlHook::*`
- `src/python/lfs/module.cpp:660-668` — `register_hook`
- `src/python/lfs/module.cpp:677` — `get_scene_internal` → `g_current_trainer` (headless)
- `src/python/lfs/module.cpp:735-740` — `lichtfeld.Hook` enum values
- `src/python/lfs/module.cpp:2241-2277` — decorator hook functions + `_clear_training_hooks`/`atexit`
- `src/mcp/mcp_http_server.hpp:27,51` — MCP default port `45677`
- `src/core/user_paths.cpp:282` — `45677` in user prefs
- `src/mcp/mcp_tools.cpp:128` — `ToolRegistry::register_tool`
- `src/mcp/mcp_tools.cpp:290` — operator-derived tool naming `target + "." + op.name`
- `src/mcp/mcp_tools.cpp:446,603,640` — `training.get_state` / `training.list_operations` / `training.get_loss_history`
- `AGENTS.md:7-9` — `.mcp.json` + `scripts/lichtfeld_mcp_bridge.py`
- `AGENTS.md:10-27` — `tools/list`/`resources/list`, `lichtfeld://runtime/*` resources
- `AGENTS.md:34-35` — `_meta` keys; `runtime_job_*` / `runtime_events_tail`
- `AGENTS.md:43,52-57` — `training.main`; Load-Dataset-And-Train playbook

ARACHNID (`.../ARACHNID/arachnid-ops/apps/engine`):
- `scripts/local-server.mjs:19` — Console port `8797`
- `scripts/local-server.mjs:179-201,313-320` — `studioRun` spawn/tee + `/api/studio/run`,`/api/studio/job`
- `scripts/local-server.mjs:180` — stage whitelist `["frames","colmap","brush","fixture"]`
- `scripts/poses/splat_all_v2.sh:3,19,113-119` — pipeline stages + `--redo`
- `scripts/poses/splat_all_v2.sh:23,34,328-368` — Brush headless-no-logs + binary + stage body
- `scripts/poses/splat_all_v2.sh:381-384` — `fixture` stage calls `make_splat_sample.py`
- `scripts/segment-align/make_splat_sample.py:1-17,38-64` — PLY→CDR mcap, metric pre-scale, refuse-on-`none`
- `static/stage-manifest.js:7,38-57` — single stage manifest + progress beats

Other:
- `CONTRACT.md` — problem statement, Brush faults, `poses/` output contract, glossary
- `docs/00-overview/pipeline-and-gates.md` — stage gates + end-to-end flow (sibling)
- `docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md` — CUDA trainer build/run on L4 (sibling)
- `docs/10-lichtfeld/training-losses-hookpoints.md` — loss values / supervision schedule (sibling)
- `~/.claude/plans/we-are-having-so-snoopy-alpaca.md:54,301` — prior art: fixture bridge → `:8797` console
