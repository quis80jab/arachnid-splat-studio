import test from 'node:test';
import assert from 'node:assert/strict';
import {createWizard, stepProblems, WIZARD_STEPS, stateFromDefinition, dryRunCurrent, onnxOutputs} from './custom-node-wizard.js';

const SCRIPT = 'def load(weights_path, options):\n    return None\ndef infer(model, image_rgb):\n    return {"image": image_rgb}\n';
const ok = {ok: true, scriptSha256: 'a'.repeat(64), seconds: 0.3, at: '2026-09-21T00:00:00.000Z', frame: {width: 96, height: 64}};

test('steps gate on their own problems and derive the id from the name', () => {
  const w = createWizard();
  assert.equal(w.step, 'identity'); assert.equal(w.canBack(), false); assert.equal(w.next(), false); assert.match(w.problems(), /name/);
  w.set({name: 'Hot Spot Finder'}); assert.equal(w.state.id, 'hot-spot-finder'); assert.equal(w.problems(), '');
  w.set({color: 'blue'}); assert.match(w.problems(), /#rrggbb/); w.set({color: '#ff8800', icon: '🔥'});
  assert.equal(w.next(), true); assert.equal(w.step, 'inputs');
  w.set({references: [{name: 'depth', kind: 'depth'}, {name: 'depth', kind: 'rgb'}]}); assert.match(w.problems(), /unique/);
  w.set({references: [{name: 'depth', kind: 'depth'}]}); assert.equal(w.next(), true); assert.equal(w.step, 'output');
  w.set({output: 'labels'}); assert.match(w.problems(), /class/); w.set({classes: ['hot', 'cold']}); assert.equal(w.next(), true);
  assert.equal(w.step, 'implementation'); assert.match(w.problems(), /Write, template or draft/);
  w.applyTemplate('print(1)'); assert.match(w.problems(), /load\(weights_path/);
  w.applyTemplate(SCRIPT); assert.match(w.problems(), /dry run/); assert.equal(w.state.scriptRevision, 2); assert.equal(w.state.scriptSource, 'template');
  assert.equal(w.next(), false);
  w.markDryRun(ok); assert.equal(w.problems(), ''); assert.equal(w.next(), true); assert.equal(w.step, 'review'); assert.equal(w.isComplete(), true);
  const payload = w.savePayload();
  assert.equal(payload.definition.id, 'hot-spot-finder'); assert.deepEqual(payload.definition.classes, ['hot', 'cold']); assert.equal(payload.script, SCRIPT);
  assert.deepEqual(payload.dryRun, ok); assert.equal(payload.definition.source.kind, 'template'); assert.deepEqual(payload.definition.inputs.references, [{name: 'depth', kind: 'depth'}]);
  assert.equal(w.back(), true); assert.equal(w.step, 'implementation'); assert.equal(w.goto('identity'), true); assert.equal(w.goto('review'), true);
});

test('editing the script after a dry run invalidates it; a failed dry run is reported as the blocking problem', () => {
  const w = createWizard({name: 'Invert', script: SCRIPT});
  w.goto('implementation'); w.markDryRun(ok); assert.equal(dryRunCurrent(w.state), true);
  w.setScript(SCRIPT + '# tweak\n'); assert.equal(dryRunCurrent(w.state), false); assert.match(w.problems(), /Run the dry run/);
  w.markDryRun({ok: false, error: 'infer() failed: KeyError'}); assert.match(w.problems(), /Dry run failed: infer\(\) failed/);
  w.setScript(SCRIPT + '# tweak\n'); assert.equal(w.state.scriptRevision, 1, 'identical script is not a new revision');
  w.markDryRun(ok); assert.equal(w.problems(), '');
  w.set({implementation: 'onnx'}); assert.equal(dryRunCurrent(w.state), false, 'python dry run does not validate the ONNX contract');
});

test('a Claude draft is quarantined until explicitly accepted and never auto-executed', () => {
  const w = createWizard({name: 'Draft me', script: SCRIPT});
  w.goto('implementation'); w.markDryRun(ok); assert.equal(w.problems(), '');
  w.markDraft({script: SCRIPT + '# drafted\n', model: 'claude-opus-5', note: 'hi'});
  assert.equal(w.state.script, SCRIPT, 'draft did not replace the editor'); assert.equal(w.state.draft.accepted, false); assert.match(w.problems(), /Review the Claude draft/);
  assert.equal(w.next(), false);
  assert.equal(w.acceptDraft(), true); assert.equal(w.state.script, SCRIPT + '# drafted\n'); assert.equal(w.state.scriptSource, 'claude-draft');
  assert.equal(dryRunCurrent(w.state), false, 'accepted draft still needs its own dry run'); assert.match(w.problems(), /Run the dry run/);
  w.markDryRun(ok); assert.equal(w.problems(), ''); assert.equal(w.definition().source.kind, 'claude-draft'); assert.equal(w.definition().source.model, 'claude-opus-5');
  w.markDraft({script: 'x', model: 'm'}); w.discardDraft(); assert.equal(w.state.draft, null); assert.equal(w.state.script, SCRIPT + '# drafted\n');
  w.set({implementation: 'onnx'}); w.markDraft({script: 'y', model: 'm'}); w.set({implementation: 'python'}); assert.equal(w.state.draft, null, 'switching implementation drops a pending draft');
});

test('ONNX implementation reuses the adapter contract fields and validates task/output compatibility', () => {
  const w = createWizard({name: 'Seg ONNX', implementation: 'onnx'});
  w.goto('output'); w.set({output: 'depth'}); assert.match(w.problems(), /produces overlay, labels, confidence, json/);
  w.setOnnx({task: 'depth'}); assert.equal(w.problems(), ''); assert.deepEqual(onnxOutputs('tensor'), ['json']);
  assert.equal(w.goto('implementation'), true); assert.match(w.problems(), /Choose the ONNX model/);
  w.setOnnx({modelId: 'local/depth.onnx', std: [1, 0, 1]}); assert.match(w.problems(), /standard deviation must be positive/);
  w.setOnnx({std: [1, 1, 1]}); assert.match(w.problems(), /dry run/);
  w.markDryRun({...ok, scriptSha256: null}); assert.equal(w.problems(), '');
  w.setOnnx({scale: 1}); assert.equal(dryRunCurrent(w.state), false, 'changing the contract invalidates the dry run'); w.markDryRun({...ok, scriptSha256: null});
  const payload = w.savePayload();
  assert.equal(payload.script, ''); assert.equal(payload.definition.implementation.kind, 'onnx'); assert.equal(payload.definition.implementation.onnx.modelId, 'local/depth.onnx'); assert.equal(payload.definition.source.kind, 'onnx');
  assert.throws(() => createWizard({name: 'x', implementation: 'onnx'}).savePayload(), /Choose the ONNX model/);
});

test('reopening a saved type keeps its id and validated dry run until something changes', () => {
  const definition = {id: 'invert-rgb', name: 'Invert RGB', output: 'overlay', inputs: {primary: 'rgb', references: []}, classes: [], implementation: {kind: 'python', onnx: {}, weightsModelId: 'local/w.pt'},
    options: {gain: 2}, defaults: {imgsz: 256, confidence: 0.5}, sandbox: {timeoutSec: 30, memoryMb: 1024}, source: {kind: 'claude-draft', model: 'claude-opus-5'}, validation: {dryRun: {...ok}}};
  const s = stateFromDefinition(definition, SCRIPT);
  assert.equal(s.editing, true); assert.equal(s.imgsz, 256); assert.equal(s.weightsModelId, 'local/w.pt'); assert.equal(s.dryRun.revision, 0);
  const w = createWizard(definition, {script: SCRIPT});
  assert.equal(w.isComplete(), true); w.set({name: 'Invert RGB v2'}); assert.equal(w.state.id, 'invert-rgb', 'ids are stable when editing');
  w.setScript(SCRIPT + '#\n'); assert.equal(w.isComplete(), false);
  assert.deepEqual(WIZARD_STEPS, ['identity', 'inputs', 'output', 'implementation', 'review']);
  assert.equal(stepProblems(s, 'nowhere'), 'Unknown step.');
  let notified = 0; const off = w.subscribe(() => notified++); w.set({icon: '⚡'}); off(); w.set({icon: '⚙'}); assert.equal(notified, 1);
});
