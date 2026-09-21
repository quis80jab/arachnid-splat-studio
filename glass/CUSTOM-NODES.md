# Custom nodes

A custom node is a reusable node TYPE that the user defines once in the
"Custom node…" wizard and then adds to image topics as instances. Instances run
through the same model-node service, request/result validation, MCAP writer and
WEAVE routing as NN nodes (see `MODEL-ADAPTERS.md`). The only new runtime is
`tools/custom_node_runtime.py`, which hosts a user-authored Python adapter.

Entry points: the `CN＋` button next to `NN＋`/`SLAM` on every image topic, the
`＋ Add → Custom node…` button, and `File → Custom node types…` (the manager:
add to topic, edit, delete, new).

## Security posture (read this first)

- A Python custom node is **local user code**. It runs in the model-node
  interpreter (`~/.venvs/crackseg/bin/python` unless
  `SPLAT_STUDIO_CUSTOM_NODE_PYTHON` / `SPLAT_STUDIO_SEGMENT_PYTHON` say
  otherwise), with this user's permissions, exactly like the built-in
  SegFormer/YOLO/ONNX adapters. The wizard says so on the Implementation and
  Review steps and every instance is labelled `custom adapter · user code`.
- The dry run and every instance run are **bounded, not sandboxed**: own process
  group (SIGTERM → SIGKILL, group reaped), wall-clock timeout (dry run
  `SPLAT_STUDIO_CUSTOM_NODE_DRY_RUN_TIMEOUT_MS`, default 120 s, max 600 s;
  instances use the type's `sandbox.timeoutSec`, default 600 s, capped by the
  service timeout), best-effort `RLIMIT_AS` (memory) and `RLIMIT_FSIZE` (output
  file) rlimits, a socket guard (`socket.socket`, `create_connection`,
  `getaddrinfo` raise), offline env (`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`,
  `no_proxy=*`), stdout reserved for protocol events (user `print()` goes to
  stderr, tail capped at 12 kB), result artifacts capped by the model-node gate.
  The runtime reports what it could apply under `model.guards`; on macOS
  `RLIMIT_AS` is usually refused and is reported as `memoryLimitMb: null`.
  A determined script can bypass these guard rails; they exist to catch
  mistakes, not adversaries.
- No `pip install` from the wizard. The script sees the interpreter's packages
  (numpy, Pillow; torch/onnxruntime when installed). Helper modules next to the
  script are importable (`sys.path` gains the script's directory).
- Dry runs and drafts are only accepted from this Studio window
  (`sec-fetch-site` + JSON content type), like local training launches.
- A type cannot be saved without a passing dry run of exactly the script being
  saved, and an instance refuses to run when the on-disk script hash no longer
  matches that dry run (`custom-nodes.mjs` `resolveFile`).
- The Claude API key never leaves the server; the browser only ever receives
  the drafted script text, which is quarantined until the user accepts it and
  its own dry run passes.

## Wizard steps

1. **Name & look** – name, id (slug, derived from the name), description, icon,
   colour.
2. **Inputs** – one primary image kind (`rgb`, `depth`, `thermal`) plus up to
   four declared reference inputs. v1 passes only the primary image to the
   script; references are recorded for documentation and future wiring.
3. **Output** – `overlay`, `labels`, `confidence`, `depth` or `json`, using the
   existing result contract; class names; default `imgsz`/confidence.
4. **Implementation** – (a) **Python adapter script**: insert the generated
   template, edit, optionally pick registry weights, run the dry run;
   (b) **ONNX contract**: the same fields as the ONNX adapter (`task`, layouts,
   scale/mean/std, tensor names) with a dry run through
   `model_node_runtime.py`; (c) **Draft with Claude** when the server has
   `ANTHROPIC_API_KEY` (see below). A dry run of the current script/contract
   is required before Next.
5. **Review & save** – summary, security note, save.

The wizard is a pure state machine (`custom-node-wizard.js`) rendered by
`custom-node-ui.js`; server results flow back through `markDryRun`/`markDraft`.
Editing a script after a dry run invalidates it; accepting a draft replaces the
editor and again requires a dry run.

## Adapter contract (Python)

```python
def load(weights_path: str | None, options: dict) -> object   # once per run
def infer(model, image_rgb) -> dict                            # per frame, HxWx3 uint8 RGB
```

`options` contains the type's options plus `output`, `imgsz`, `confidence`,
`device`, `classes`. Return keys by output kind: overlay `{"image"}`, labels
`{"labels", "confidence"?}`, confidence `{"confidence"}`, depth `{"depth"}`,
json `{"json", "image"?}`. Arrays of any size are resized to native (nearest
for labels, bilinear otherwise); missing keys, non-finite or out-of-range
values are refused; nothing is fabricated. `GET /api/custom-nodes/contract`
returns the full text and a template tailored to a definition.

## Runtime protocol

`tools/custom_node_runtime.py --request /abs/request.json` accepts the
model-node request with `adapter: "custom"`, `script` (the `.py`), optional
`weights`, and `custom: {id, name, classes, options, sandbox}`. It emits the
same NDJSON stage events, reuses `model_node_runtime.write_product` /
`output_contract` / staging-then-atomic-install, and writes `result.json`
last. Provenance in `result.model`: `framework: "custom-adapter"`,
`label: "custom adapter · user code"`, `provenance.script.sha256`,
`provenance.weights`, `guards`. The service treats the script as the model
revision: `checkpointSha256`/`weightsSha256` equal the script hash, so the
existing gate verifies it against the file it hashed; user weights are hashed
separately as `userWeightsSha256`.

`custom-nodes.mjs` `createCustomNodeRunner` wraps the registry and command
runner for `createModelNodeService`: `custom:<id>` model ids resolve to the
type's validated script, and their `request.json` is rewritten for the custom
runtime just before launch. ONNX-contract types need no rewrite; their
instances submit `adapter: "onnx"` with the stored fields.

## Persistence and API

- Types: `workspace/custom-nodes/<id>.json` + `<id>.py` (0600, atomic writes);
  dry-run evidence under `workspace/custom-nodes/dry-runs/<uuid>/` (last 12
  kept). Types survive server restarts and are independent of any workspace.
- Instances: saved in the workspace `models` array as model nodes with a
  `customNodeId` (`workspace-state.js`, additive); graph edges use the `model`
  port semantics, so existing saved workspaces are unaffected.
- `GET /api/custom-nodes` → `{types, claude:{available, model, howTo}, runtime}`
- `POST /api/custom-nodes` `{definition, script, dryRun}` → saved definition
- `GET|DELETE /api/custom-nodes/<id>`
- `GET /api/custom-nodes/contract?definition=<json>` → `{contract, template}`
- `POST /api/custom-nodes/dry-run` `{definition, script, sample?}` → report
  (`sample = {captureId, topic, frameIndex}` uses a real frame from the
  recording; otherwise a synthetic 96×64 gradient)
- `POST /api/custom-nodes/draft` `{definition, script?, notes?}` → Claude draft

## Draft with Claude

Server-side only. Enabled when `ANTHROPIC_API_KEY` is present in the Studio
environment or the secrets file the server already loads
(`~/Library/Mobile Documents/com~apple~CloudDocs/ARACHNID/secrets/arachnid-secrets.env`).
Request: `POST https://api.anthropic.com/v1/messages` with model
`claude-opus-5` (override `SPLAT_STUDIO_CLAUDE_MODEL`), adaptive thinking,
`fallbacks: "default"` (beta `server-side-fallback-2026-07-01`), the adapter
contract as system prompt and the user's description/notes/current script as
the message. A `refusal` stop reason is surfaced as an error; the largest
```python block is returned as the draft. Without a key the step shows the
enable instructions and the wizard works from the template.

Status on 2026-09-21: implemented and unit-tested with a mocked `fetch`
(request shape, refusal, API error, no-code-block, model override, key never
echoed); **not exercised against the live API** because the workstation
secrets file contains no Anthropic key.

## Tests

```sh
cd glass
node --test custom-nodes.test.mjs custom-node-wizard.test.mjs   # 13 tests
npm test                                                        # whole suite
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  ~/.venvs/crackseg/bin/python -B -m pytest -q -p no:cacheprovider \
  tools/test_custom_node_runtime.py                             # 16 tests
```

`custom-nodes.test.mjs` includes one real-interpreter dry run (skipped when
the crackseg interpreter is absent) proving the socket guard and the inverted
synthetic frame.

## Verification on 2026-09-21

Own server on `127.0.0.1:8803` with an empty workspace; `tank-real.mcap`
(18.9 MB, 64 `/d455/color` frames) copied read-only from the live catalog and
uploaded. In the browser: `CN＋` on `/d455/color` → wizard (name "Invert RGB",
overlay) → "Insert template" (the overlay template inverts the image) → dry
run on the viewed real frame (`0.23 s`, inverted preview shown, guards
reported `networkGuard: true`, `memoryLimitMb: null`) → Review → Save → instance
added → **Run topic**: run `199d303c…` reached `Verified`, 64/64 frames,
coverage `complete`, indexed MCAP verified (`exactClocks`, `payloadHashes`,
`indexedReopen`), `report.model.framework = custom-adapter`,
`checkpointSha256 = 093796af…` = `shasum -a 256 workspace/custom-nodes/invert-rgb.py`;
`prediction/000001.png` is the pixel-exact inversion of `inputs/000001.png`.
PRE/POST showed the original and inverted tank frame; "Add to WEAVE" linked
the output; the workspace was saved (revision 1) and reloaded with the
instance, its job, both edges and the WEAVE connection restored.

## Limitations

- Reference inputs are declared, not delivered: only the primary image reaches
  `infer()`. Multi-topic fusion needs a runtime extension.
- Guard rails are best-effort (see above); `RLIMIT_AS` is typically not
  enforced on macOS, and the socket guard is bypassable by user code.
- Custom nodes run on CPU by default (`device: auto` → reported `cpu`); a
  script may use MPS/CUDA itself, but the runtime does not select it.
- The Claude draft path has not been exercised live (no key configured).
- Weights for Python types must already be in the model registry (upload via
  an NN node); the wizard does not upload files.
- ONNX-contract dry runs reuse `model_node_runtime.py` on one frame; they
  validate the contract, not model quality.
