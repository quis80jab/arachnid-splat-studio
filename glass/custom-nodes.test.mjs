import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {PNG} from 'pngjs';
import {normalizeCustomNodeDefinition, createCustomNodeStore, createCustomNodeRunner, dryRunCustomNode, adapterTemplate, ADAPTER_CONTRACT,
  draftAdapterWithClaude, claudeDraftStatus, extractPythonBlock, draftPrompt, isCustomModelId, slugFrom, sha256, syntheticFrame, pythonFor, CLAUDE_MODEL} from './custom-nodes.mjs';

const INVERT = 'import numpy as np\ndef load(weights_path, options):\n    return options\ndef infer(model, image_rgb):\n    return {"image": 255 - image_rgb}\n';
const base = {name: 'Invert RGB', description: 'Inverts each pixel', output: 'overlay', implementation: {kind: 'python'}};
function temporary(t) { const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'custom-nodes-')); t.after(() => fs.rmSync(dir, {recursive: true, force: true})); return dir; }
const report = (script, ok = true) => ({at: '2026-09-21T00:00:00.000Z', ok, seconds: 0.4, scriptSha256: sha256(Buffer.from(script)), frame: {width: 96, height: 64}, sample: 'synthetic'});
// Fake runtime that honours the request/result contract without an interpreter.
function fakeRun({fail} = {}) {
  return async (bin, args, options) => {
    const file = args[args.indexOf('--request') + 1], request = JSON.parse(fs.readFileSync(file, 'utf8'));
    options.onProgress?.({stage: 'validate', status: 'running'});
    if (fail) { options.onProgress?.({stage: 'error', status: 'failed', message: fail}); throw Error('Depth tool exited 2'); }
    const png = PNG.sync.read(fs.readFileSync(request.frames[0].input));
    png.data[0] = 255 - png.data[0];
    const bytes = request.output === 'json' ? Buffer.from(JSON.stringify({prediction: {ok: true}})) : PNG.sync.write(png);
    const data = '000001.' + (request.output === 'json' ? 'json' : 'png');
    fs.mkdirSync(request.outDir, {recursive: true});
    fs.writeFileSync(path.join(request.outDir, data), bytes); fs.writeFileSync(path.join(request.outDir, '000001-preview.png'), PNG.sync.write(png));
    const scriptHash = request.adapter === 'custom' ? sha256(fs.readFileSync(request.script)) : sha256(fs.readFileSync(request.weights));
    fs.writeFileSync(path.join(request.outDir, 'result.json'), JSON.stringify({schema: 'arachnid.model-node/v1', seconds: 0.01,
      model: {framework: request.adapter === 'custom' ? 'custom-adapter' : 'onnxruntime', task: 'image', architecture: 'fake', classes: [], device: 'cpu', label: 'custom adapter · user code', checkpointSha256: scriptHash, guards: {networkGuard: true}},
      output: {kind: request.output === 'overlay' ? 'overlay' : request.output, encoding: request.output === 'json' ? 'json' : 'png', units: 'rgb', metric: false},
      frames: [{key: '000001', width: png.width, height: png.height, data, preview: '000001-preview.png', sha256: sha256(bytes), report: {}}]}));
    options.onProgress?.({stage: 'complete', status: 'complete'});
    return {code: 0, tail: 'ok'};
  };
}

test('definition normalization derives ids, applies defaults and rejects bad shapes', () => {
  const d = normalizeCustomNodeDefinition(base);
  assert.equal(d.id, 'invert-rgb'); assert.equal(d.icon, '⚙'); assert.equal(d.color, '#7c9cff'); assert.equal(d.inputs.primary, 'rgb');
  assert.deepEqual(d.defaults, {imgsz: 512, confidence: 0.25}); assert.equal(d.sandbox.timeoutSec, 600); assert.equal(d.validation.dryRun, null);
  assert.deepEqual(normalizeCustomNodeDefinition(d), d);
  assert.equal(slugFrom('  Thermal Hot-Spot ✓ Finder '), 'thermal-hot-spot-finder'); assert.equal(slugFrom('9'), 'n-9'); assert.equal(slugFrom(''), 'custom-node');
  assert.throws(() => normalizeCustomNodeDefinition({...base, name: ''}), /Name is required/);
  assert.throws(() => normalizeCustomNodeDefinition({...base, id: 'Bad Id'}), /lowercase/);
  assert.throws(() => normalizeCustomNodeDefinition({...base, output: 'labels'}), /at least one class/);
  assert.throws(() => normalizeCustomNodeDefinition({...base, output: 'mesh'}), /Output kind/);
  assert.throws(() => normalizeCustomNodeDefinition({...base, inputs: {primary: 'lidar'}}), /Primary input/);
  assert.throws(() => normalizeCustomNodeDefinition({...base, inputs: {references: [{name: 'd', kind: 'depth'}, {name: 'd', kind: 'depth'}]}}), /unique/);
  assert.throws(() => normalizeCustomNodeDefinition({...base, color: 'red'}), /#rrggbb/);
  assert.throws(() => normalizeCustomNodeDefinition({...base, implementation: {kind: 'onnx'}}), /Choose the ONNX model/);
  assert.throws(() => normalizeCustomNodeDefinition({...base, implementation: {kind: 'onnx', onnx: {modelId: '/Users/x/m.onnx'}}}), /registry id/);
  assert.throws(() => normalizeCustomNodeDefinition({...base, output: 'depth', implementation: {kind: 'onnx', onnx: {modelId: 'local/m.onnx', task: 'tensor'}}}), /cannot produce depth/);
  assert.throws(() => normalizeCustomNodeDefinition({...base, options: JSON.parse('{"__proto__":{"x":1}}')}), /Invalid options key/);
  assert.throws(() => normalizeCustomNodeDefinition({...base, options: Object.fromEntries(Array.from({length: 12}, (_, i) => ['k' + i, 'x'.repeat(2000)]))}), /16 KiB/);
  const onnx = normalizeCustomNodeDefinition({...base, output: 'depth', implementation: {kind: 'onnx', onnx: {modelId: 'local/m.onnx', task: 'depth', layout: 'NHWC', scale: 1}}});
  assert.equal(onnx.implementation.onnx.layout, 'NHWC'); assert.deepEqual(onnx.implementation.onnx.std, [1, 1, 1]); assert.equal(onnx.source.kind, 'onnx');
  assert.ok(isCustomModelId('custom:invert-rgb')); assert.equal(isCustomModelId('local/weights.pt'), false); assert.equal(isCustomModelId('custom:'), false);
});

test('template and contract cover every output kind and the two-function interface', () => {
  assert.match(ADAPTER_CONTRACT, /def load\(weights_path/); assert.match(ADAPTER_CONTRACT, /def infer\(model, image_rgb\)/);
  for (const output of ['overlay', 'labels', 'confidence', 'depth', 'json']) {
    const script = adapterTemplate({...base, output, classes: output === 'labels' ? ['crack', 'ok'] : []});
    assert.match(script, /def load\(weights_path, options\)/); assert.match(script, /def infer\(model, image_rgb\)/);
    assert.ok(script.includes({overlay: '"image"', labels: '"labels"', confidence: '"confidence"', depth: '"depth"', json: '"json"'}[output]), output);
  }
});

test('store persists definition + script atomically, lists, resolves the script as registry weights and survives reload', t => {
  const root = temporary(t), store = createCustomNodeStore({dir: path.join(root, 'custom-nodes')});
  assert.throws(() => store.save({definition: base, script: INVERT}), /dry run/);
  assert.throws(() => store.save({definition: base, script: INVERT, dryRun: report('other script')}), /exact script/);
  assert.throws(() => store.save({definition: base, script: 'print(1)', dryRun: report('print(1)')}), /load\(\) and infer\(\)/);
  const saved = store.save({definition: base, script: INVERT, dryRun: report(INVERT)});
  assert.equal(saved.id, 'invert-rgb'); assert.equal(saved.scriptSha256, sha256(Buffer.from(INVERT))); assert.equal(saved.validation.dryRun.ok, true);
  assert.ok(fs.existsSync(path.join(root, 'custom-nodes/invert-rgb.json'))); assert.equal(fs.readFileSync(path.join(root, 'custom-nodes/invert-rgb.py'), 'utf8'), INVERT);
  assert.equal(fs.readdirSync(path.join(root, 'custom-nodes')).filter(n => n.endsWith('.tmp')).length, 0);
  const reloaded = createCustomNodeStore({dir: path.join(root, 'custom-nodes')});
  assert.deepEqual(reloaded.list().map(d => d.id), ['invert-rgb']); assert.equal(reloaded.get('invert-rgb').script, INVERT);
  const entry = reloaded.resolveFile('custom:invert-rgb');
  assert.equal(entry.id, 'custom:invert-rgb'); assert.equal(entry.path, path.join(root, 'custom-nodes/invert-rgb.py')); assert.match(entry.name, /custom adapter · user code/);
  assert.equal(reloaded.resolveFile('local/weights.pt'), null);
  // Editing the script on disk behind the store invalidates the type until it is re-validated.
  fs.writeFileSync(path.join(root, 'custom-nodes/invert-rgb.py'), INVERT + '# edited\n');
  assert.throws(() => reloaded.resolveFile('custom:invert-rgb'), /changed since its dry run/);
  const updated = reloaded.save({definition: {...saved, description: 'v2'}, script: INVERT + '# v2\n', dryRun: report(INVERT + '# v2\n')});
  assert.equal(updated.createdAt, saved.createdAt); assert.equal(updated.description, 'v2'); assert.ok(reloaded.resolveFile('custom:invert-rgb'));
  assert.throws(() => reloaded.get('missing'), /Unknown custom node type/); assert.throws(() => reloaded.get('../etc'), /Unknown custom node type/);
  const onnx = reloaded.save({definition: {...base, name: 'Depth ONNX', output: 'depth', implementation: {kind: 'onnx', onnx: {modelId: 'local/d.onnx', task: 'depth'}}}});
  assert.equal(onnx.scriptSha256, null); assert.throws(() => reloaded.resolveFile('custom:depth-onnx'), /ONNX contract/);
  assert.deepEqual(reloaded.remove('invert-rgb'), {removed: 'invert-rgb'}); assert.deepEqual(reloaded.list().map(d => d.id), ['depth-onnx']);
});

test('runner wrapper rewrites only custom requests for the custom runtime and bounds the timeout', async t => {
  const root = temporary(t), store = createCustomNodeStore({dir: path.join(root, 'custom-nodes')});
  const weights = path.join(root, 'user.bin'); fs.writeFileSync(weights, 'w');
  store.save({definition: {...base, sandbox: {timeoutSec: 30}, implementation: {kind: 'python', weightsModelId: 'local/user.bin'}, options: {gain: 2}}, script: INVERT, dryRun: report(INVERT)});
  const calls = [];
  const models = {resolveFile: id => ({id, path: id === 'local/user.bin' ? weights : path.join(root, 'model.pt'), bytes: 1, mtime: 1, probe: {}})};
  const runner = createCustomNodeRunner({store, models, env: {}, tool: '/tool/custom_node_runtime.py', run: async (bin, args, options) => { calls.push({bin, args, options}); return {code: 0, tail: ''}; }});
  assert.equal(runner.models.resolveFile('custom:invert-rgb').path, path.join(root, 'custom-nodes/invert-rgb.py'));
  assert.equal(runner.models.resolveFile('local/user.bin').path, weights);
  const file = path.join(root, 'request.json');
  fs.writeFileSync(file, JSON.stringify({adapter: 'auto', modelId: 'custom:invert-rgb', weights: path.join(root, 'custom-nodes/invert-rgb.py'), output: 'overlay', imgsz: 512, confidence: .25, device: 'cpu', frames: [], outDir: '/x', onnx: {task: 'segmentation'}}));
  await runner.run('/venv/python', ['/tool/model_node_runtime.py', '--request', file], {timeoutMs: 999999});
  const rewritten = JSON.parse(fs.readFileSync(file, 'utf8'));
  assert.equal(rewritten.adapter, 'custom'); assert.equal(rewritten.script, path.join(root, 'custom-nodes/invert-rgb.py')); assert.equal(rewritten.weights, weights);
  assert.deepEqual(rewritten.custom, {id: 'invert-rgb', name: 'Invert RGB', classes: [], options: {gain: 2}, sandbox: {memoryMb: 4096, fileMb: 512, network: false}}); assert.equal('onnx' in rewritten, false);
  assert.deepEqual(calls[0].args, ['/tool/custom_node_runtime.py', '--request', file]); assert.equal(calls[0].bin, '/venv/python'); assert.equal(calls[0].options.timeoutMs, 30000);
  fs.writeFileSync(file, JSON.stringify({adapter: 'auto', modelId: 'local/weights.pt', weights: '/w.pt', frames: []}));
  await runner.run('/venv/python', ['/tool/model_node_runtime.py', '--request', file], {timeoutMs: 5});
  assert.deepEqual(calls[1].args, ['/tool/model_node_runtime.py', '--request', file]); assert.equal(JSON.parse(fs.readFileSync(file, 'utf8')).adapter, 'auto');
  await runner.run('/opt/homebrew/bin/ffmpeg', ['-v', 'error'], {}); assert.equal(calls[2].bin, '/opt/homebrew/bin/ffmpeg');
});

test('dry run validates one synthetic frame through the runtime contract and reports failures honestly', async t => {
  const root = temporary(t);
  const ok = await dryRunCustomNode({root, definition: base, script: INVERT, env: {}, run: fakeRun()});
  assert.equal(ok.ok, true, ok.error); assert.equal(ok.scriptSha256, sha256(Buffer.from(INVERT))); assert.deepEqual(ok.frame.width, 96); assert.match(ok.frame.previewDataUrl, /^data:image\/png;base64,/);
  assert.equal(ok.dryRun.scriptSha256, ok.scriptSha256); assert.equal(ok.model.label, 'custom adapter · user code'); assert.equal(ok.sample, 'synthetic 96×64 gradient frame');
  assert.deepEqual(ok.events.map(e => e.stage), ['validate', 'complete']); assert.ok(fs.existsSync(path.join(root, 'dry-runs', ok.id, 'dry-run.json')));
  const request = JSON.parse(fs.readFileSync(path.join(root, 'dry-runs', ok.id, 'request.json'), 'utf8'));
  assert.equal(request.adapter, 'custom'); assert.equal(request.custom.sandbox.network, false); assert.equal(request.device, 'cpu');
  const bad = await dryRunCustomNode({root, definition: base, script: INVERT, env: {}, run: fakeRun({fail: 'custom adapter infer() failed on frame 000001: KeyError'})});
  assert.equal(bad.ok, false); assert.match(bad.error, /infer\(\) failed/); assert.equal(bad.dryRun, undefined);
  const empty = await dryRunCustomNode({root, definition: base, script: '   ', env: {}, run: fakeRun()});
  assert.equal(empty.ok, false); assert.match(empty.error, /Write or draft/);
  const onnx = await dryRunCustomNode({root, definition: {...base, name: 'Seg', output: 'overlay', implementation: {kind: 'onnx', onnx: {modelId: 'local/seg.onnx', task: 'segmentation'}}},
    env: {}, models: {resolveFile: () => ({path: path.join(root, 'seg.onnx')})}, run: fakeRun()}).then(r => r).catch(e => ({ok: false, error: e.message}));
  assert.equal(onnx.ok, false); assert.match(onnx.error, /ENOENT|missing/i);
  fs.writeFileSync(path.join(root, 'seg.onnx'), 'onnx');
  const onnxOk = await dryRunCustomNode({root, definition: {...base, name: 'Seg', implementation: {kind: 'onnx', onnx: {modelId: 'local/seg.onnx', task: 'segmentation'}}}, env: {}, models: {resolveFile: () => ({path: path.join(root, 'seg.onnx')})}, run: fakeRun()});
  assert.equal(onnxOk.ok, true, onnxOk.error); assert.equal(onnxOk.scriptSha256, undefined); assert.equal(onnxOk.dryRun.scriptSha256, null);
  assert.equal(JSON.parse(fs.readFileSync(path.join(root, 'dry-runs', onnxOk.id, 'request.json'), 'utf8')).adapter, 'onnx');
});

test('dry run with the real interpreter runs the user script offline on the synthetic frame', {skip: !fs.existsSync(pythonFor({})) && 'crackseg interpreter absent'}, async t => {
  const root = temporary(t);
  const result = await dryRunCustomNode({root, definition: base, script: INVERT, env: {...process.env, SPLAT_STUDIO_CUSTOM_NODE_DRY_RUN_TIMEOUT_MS: '60000'}});
  assert.equal(result.ok, true, result.error);
  assert.equal(result.model.framework, 'custom-adapter'); assert.equal(result.model.guards.networkGuard, true); assert.equal(result.model.checkpointSha256, result.scriptSha256);
  const png = PNG.sync.read(Buffer.from(result.frame.previewDataUrl.split(',')[1], 'base64')), source = PNG.sync.read(syntheticFrame());
  assert.equal(png.data[0], 255 - source.data[0]);
  const noisy = await dryRunCustomNode({root, definition: base, script: 'import socket\ndef load(w,o):\n    socket.create_connection(("127.0.0.1",9))\ndef infer(m,i):\n    return {"image": i}\n', env: process.env});
  assert.equal(noisy.ok, false); assert.match(noisy.error, /network access is disabled/);
});

test('Claude draft: no key explains how to enable; with key uses the documented request shape and never executes the draft', async () => {
  assert.equal(claudeDraftStatus({}).available, false); assert.match(claudeDraftStatus({}).howTo.join(' '), /ANTHROPIC_API_KEY/); assert.equal(claudeDraftStatus({}).model, CLAUDE_MODEL);
  await assert.rejects(draftAdapterWithClaude({definition: base, env: {}}), /not configured/);
  const requests = [];
  const fetchImpl = async (url, init) => { requests.push({url, init}); return new Response(JSON.stringify({model: 'claude-opus-5', stop_reason: 'end_turn', usage: {input_tokens: 10, output_tokens: 20},
    content: [{type: 'text', text: 'Here is a draft.\n```python\nimport numpy as np\ndef load(weights_path, options):\n    return None\ndef infer(model, image_rgb):\n    return {"image": image_rgb}\n```\nReview it.'}]}), {status: 200}); };
  const draft = await draftAdapterWithClaude({definition: base, notes: 'keep it simple', env: {ANTHROPIC_API_KEY: 'sk-test'}, fetchImpl});
  assert.equal(requests[0].url, 'https://api.anthropic.com/v1/messages'); assert.equal(requests[0].init.headers['x-api-key'], 'sk-test'); assert.equal(requests[0].init.headers['anthropic-version'], '2023-06-01');
  const body = JSON.parse(requests[0].init.body);
  assert.equal(body.model, 'claude-opus-5'); assert.deepEqual(body.thinking, {type: 'adaptive'}); assert.equal(body.fallbacks, 'default'); assert.equal(body.max_tokens, 16000);
  assert.match(body.system, /def load\(weights_path/); assert.match(body.messages[0].content, /Output kind: overlay/); assert.match(body.messages[0].content, /keep it simple/);
  assert.match(draft.script, /def infer\(model, image_rgb\)/); assert.equal(draft.note, 'Here is a draft.\n\nReview it.'); assert.match(draft.label, /unvalidated/); assert.equal(draft.model, 'claude-opus-5');
  assert.equal(JSON.stringify(draft).includes('sk-test'), false);
  const custom = await draftAdapterWithClaude({definition: base, env: {ANTHROPIC_API_KEY: 'sk-test', SPLAT_STUDIO_CLAUDE_MODEL: 'claude-sonnet-5'}, fetchImpl});
  assert.equal(JSON.parse(requests[1].init.body).model, 'claude-sonnet-5'); assert.equal(custom.requestedModel, 'claude-sonnet-5');
  await assert.rejects(draftAdapterWithClaude({definition: base, env: {ANTHROPIC_API_KEY: 'k'}, fetchImpl: async () => new Response(JSON.stringify({error: {message: 'bad key'}}), {status: 401})}), /Claude API error 401: bad key/);
  await assert.rejects(draftAdapterWithClaude({definition: base, env: {ANTHROPIC_API_KEY: 'k'}, fetchImpl: async () => new Response(JSON.stringify({stop_reason: 'refusal', stop_details: {category: 'cyber'}, content: []}), {status: 200})}), /declined.*cyber/);
  await assert.rejects(draftAdapterWithClaude({definition: base, env: {ANTHROPIC_API_KEY: 'k'}, fetchImpl: async () => new Response(JSON.stringify({stop_reason: 'end_turn', content: [{type: 'text', text: 'no code here'}]}), {status: 200})}), /no complete adapter script/);
  assert.equal(extractPythonBlock('```py\nshort\n```\n```python\nmuch longer block\n```'), 'much longer block\n');
  assert.match(draftPrompt({definition: {...base, output: 'labels', classes: ['crack']}}).user, /Classes: \["crack"\]/);
});

test('workspace state persists custom node instances additively as model nodes with customNodeId', async () => {
  const {normalizeWorkspaceState, shareWorkspaceDocument} = await import('./workspace-state.js');
  const nodeId = 'bb48ae79-dcd2-4637-9c07-198ff54d131c';
  const state = {version: 1, captures: [{captureId: 'tank', ref: {id: 'tank'}, identity: {name: 'tank.mcap', kind: 'mcap', bytes: 1}, topics: [{topic: '/d455/color'}]}],
    models: [{nodeId, captureId: 'tank', topic: '/d455/color', customNodeId: 'invert-rgb', adapter: 'auto', modelId: 'custom:invert-rgb', output: 'overlay', outputTopic: '/custom/d455_color/invert-rgb-bb48ae79', route: 'add'}],
    graph: {version: 1, edges: [{from: {kind: 'topic', captureId: 'tank', topic: '/d455/color'}, to: {kind: 'model', nodeId}}], slam: []}};
  const saved = normalizeWorkspaceState(state);
  assert.equal(saved.models[0].customNodeId, 'invert-rgb'); assert.equal(saved.models[0].modelId, 'custom:invert-rgb'); assert.equal(saved.models[0].inputConnected, true);
  assert.deepEqual(normalizeWorkspaceState(JSON.parse(JSON.stringify(saved))), saved);
  assert.equal('customNodeId' in normalizeWorkspaceState({...state, models: [{...state.models[0], customNodeId: undefined}]}).models[0], false, 'plain NN nodes are unchanged');
  assert.equal(normalizeWorkspaceState({...state, models: [{...state.models[0], customNodeId: '../x'}]}).models[0].customNodeId, undefined);
  const shared = shareWorkspaceDocument('Custom', saved);
  assert.equal(shared.state.models[0].customNodeId, 'invert-rgb'); assert.equal(shared.state.models[0].modelId, '');
});
