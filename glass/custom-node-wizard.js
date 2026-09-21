// Custom node wizard state machine. Pure: no DOM, no fetch. The UI renders
// `state`, calls the transitions, and reports server results back through
// markDryRun / markDraft. Steps: identity → inputs → output → implementation → review.
export const WIZARD_STEPS = ['identity', 'inputs', 'output', 'implementation', 'review'];
export const STEP_TITLES = {identity: 'Name & look', inputs: 'Inputs', output: 'Output', implementation: 'Implementation', review: 'Review & save'};
export const OUTPUT_KINDS = ['overlay', 'labels', 'confidence', 'depth', 'json'];
export const OUTPUT_LABELS = {overlay: 'Overlay · RGB image', labels: 'Labels · class ids', confidence: 'Confidence · 0..1 mask', depth: 'Depth · relative float32', json: 'JSON · structured'};
export const INPUT_KINDS = ['rgb', 'depth', 'thermal'];
export const IMPLEMENTATION_KINDS = ['python', 'onnx'];
const SLUG = /^[a-z0-9][a-z0-9-]{1,63}$/;
export function slugFrom(name) {
  const slug = String(name || '').toLowerCase().normalize('NFKD').replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 64);
  return SLUG.test(slug) ? slug : slug ? ('n-' + slug).slice(0, 64) : 'custom-node';
}
export function emptyWizardState() {
  return {id: '', name: '', description: '', icon: '⚙', color: '#7c9cff', primary: 'rgb', references: [], output: 'overlay', classes: [],
    implementation: 'python', onnx: {modelId: '', task: 'segmentation', layout: 'NCHW', outputLayout: 'NCHW', scale: 1 / 255, mean: [0, 0, 0], std: [1, 1, 1], inputName: '', outputName: ''},
    weightsModelId: '', options: {}, imgsz: 512, confidence: 0.25, timeoutSec: 600, memoryMb: 4096,
    script: '', scriptRevision: 0, scriptSource: 'template', draft: null, dryRun: null, editing: false};
}
export function stateFromDefinition(definition, script = '') {
  const d = definition || {}, impl = d.implementation || {}, base = emptyWizardState();
  return {...base, id: d.id || '', name: d.name || '', description: d.description || '', icon: d.icon || base.icon, color: d.color || base.color,
    primary: d.inputs?.primary || 'rgb', references: (d.inputs?.references || []).map(r => ({...r})), output: d.output || 'overlay', classes: [...(d.classes || [])],
    implementation: impl.kind || 'python', onnx: {...base.onnx, ...(impl.onnx || {})}, weightsModelId: impl.weightsModelId || '', options: structuredClone(d.options || {}),
    imgsz: d.defaults?.imgsz ?? 512, confidence: d.defaults?.confidence ?? 0.25, timeoutSec: d.sandbox?.timeoutSec ?? 600, memoryMb: d.sandbox?.memoryMb ?? 4096,
    script, scriptRevision: 0, scriptSource: d.source?.kind || 'user', draft: null, editing: !!d.id,
    dryRun: d.validation?.dryRun?.ok ? {...d.validation.dryRun, revision: 0, implementation: impl.kind || 'python'} : null};
}
/** Problems that block leaving a step. Empty string means the step is complete. */
export function stepProblems(state, step) {
  const s = state;
  switch (step) {
    case 'identity': {
      const name = String(s.name || '').trim();
      if (!name) return 'Give the node type a name.';
      if (name.length > 80) return 'Names are at most 80 characters.';
      if (s.id && !SLUG.test(s.id)) return 'Id must be 2-64 lowercase letters, digits or dashes.';
      if (String(s.description || '').length > 2000) return 'Description is at most 2000 characters.';
      if (!/^#[0-9a-fA-F]{6}$/.test(s.color || '')) return 'Choose a #rrggbb colour.';
      if ([...String(s.icon || '')].length > 4) return 'Icon is at most 4 characters.';
      return '';
    }
    case 'inputs': {
      if (!INPUT_KINDS.includes(s.primary)) return 'Choose the primary image input (rgb, depth or thermal).';
      if (s.references.length > 4) return 'At most four reference inputs.';
      for (const r of s.references) { if (!String(r.name || '').trim()) return 'Every reference input needs a name.'; if (!INPUT_KINDS.includes(r.kind)) return `Reference ${r.name} needs a kind.`; }
      if (new Set(s.references.map(r => r.name.trim())).size !== s.references.length) return 'Reference input names must be unique.';
      return '';
    }
    case 'output': {
      if (!OUTPUT_KINDS.includes(s.output)) return 'Choose an output kind.';
      if (s.output === 'labels' && !s.classes.filter(c => String(c).trim()).length) return 'Labels output needs at least one class name.';
      if (s.classes.length > 256) return 'At most 256 classes.';
      if (s.implementation === 'onnx') { const allowed = onnxOutputs(s.onnx.task); if (!allowed.includes(s.output)) return `ONNX task ${s.onnx.task} produces ${allowed.join(', ')}; pick one of those or change the task.`; }
      return '';
    }
    case 'implementation': {
      if (!IMPLEMENTATION_KINDS.includes(s.implementation)) return 'Choose an implementation.';
      if (s.implementation === 'onnx') {
        if (!s.onnx.modelId) return 'Choose the ONNX model from the registry.';
        if (!Number.isFinite(s.onnx.scale)) return 'ONNX scale must be finite.';
        for (const key of ['mean', 'std']) if (!Array.isArray(s.onnx[key]) || s.onnx[key].length !== 3 || s.onnx[key].some(v => !Number.isFinite(v) || (key === 'std' && v <= 0))) return 'ONNX mean and standard deviation need three finite values; standard deviation must be positive.';
        if (!onnxOutputs(s.onnx.task).includes(s.output)) return `ONNX task ${s.onnx.task} cannot produce ${s.output}.`;
      } else {
        if (!String(s.script || '').trim()) return 'Write, template or draft the adapter script.';
        if (!/\bdef\s+load\s*\(/.test(s.script) || !/\bdef\s+infer\s*\(/.test(s.script)) return 'The script must define load(weights_path, options) and infer(model, image_rgb).';
        if (s.draft && !s.draft.accepted) return 'Review the Claude draft: accept it into the editor or discard it.';
      }
      if (!dryRunCurrent(s)) return s.dryRun?.ok === false ? `Dry run failed: ${s.dryRun.error}` : 'Run the dry run on one frame before continuing.';
      return '';
    }
    case 'review': return WIZARD_STEPS.slice(0, 4).map(step => stepProblems(s, step)).find(Boolean) || '';
    default: return 'Unknown step.';
  }
}
export function onnxOutputs(task) { return {segmentation: ['overlay', 'labels', 'confidence', 'json'], depth: ['depth', 'overlay', 'json'], image: ['overlay', 'json'], tensor: ['json']}[task] || []; }
/** A dry run counts only for the current script revision and implementation contract. */
export function dryRunCurrent(state) {
  const r = state.dryRun;
  if (!r?.ok || r.implementation !== state.implementation) return false;
  if (state.implementation === 'python') return r.revision === state.scriptRevision;
  return r.contract === onnxContractKey(state);
}
export const onnxContractKey = s => JSON.stringify([s.onnx, s.output, s.imgsz, s.confidence]);
export function createWizard(initial = null, {script = ''} = {}) {
  const isDefinition = initial && (initial.schema === 'arachnid.custom-node/v1' || (initial.implementation && typeof initial.implementation === 'object'));
  let state = isDefinition ? stateFromDefinition(initial, script) : {...emptyWizardState(), ...(initial || {})};
  let index = 0;
  const listeners = new Set();
  const emit = () => { for (const fn of listeners) fn(api); };
  const api = {
    get state() { return state; },
    get step() { return WIZARD_STEPS[index]; },
    get index() { return index; },
    get steps() { return WIZARD_STEPS; },
    subscribe(fn) { listeners.add(fn); return () => listeners.delete(fn); },
    problems(step = WIZARD_STEPS[index]) { return stepProblems(state, step); },
    canNext() { return index < WIZARD_STEPS.length - 1 && !stepProblems(state, WIZARD_STEPS[index]); },
    canBack() { return index > 0; },
    /** Steps reachable by clicking: the current one, earlier ones, and later ones whose predecessors are all complete. */
    reachable(step) { const target = WIZARD_STEPS.indexOf(step); if (target < 0) return false; return WIZARD_STEPS.slice(0, target).every(s => !stepProblems(state, s)); },
    next() { if (!api.canNext()) return false; index++; emit(); return true; },
    back() { if (!api.canBack()) return false; index--; emit(); return true; },
    goto(step) { if (!api.reachable(step)) return false; index = WIZARD_STEPS.indexOf(step); emit(); return true; },
    set(patch) {
      const next = {...state, ...patch};
      if (patch.name != null && !state.editing && !patch.id) next.id = slugFrom(patch.name);
      if (patch.implementation != null && patch.implementation !== state.implementation) next.draft = null;
      state = next; emit(); return state;
    },
    setOnnx(patch) { state = {...state, onnx: {...state.onnx, ...patch}}; emit(); return state; },
    setScript(script, source = 'user') {
      if (script === state.script && source === state.scriptSource) return state;
      state = {...state, script, scriptRevision: state.scriptRevision + 1, scriptSource: source}; emit(); return state;
    },
    applyTemplate(script) { state = {...state, draft: null}; return api.setScript(script, 'template'); },
    /** A Claude draft is held aside; it never becomes the script without acceptDraft(). */
    markDraft(draft) { state = {...state, draft: draft ? {...draft, accepted: false, receivedAt: new Date().toISOString()} : null}; emit(); return state; },
    acceptDraft() { if (!state.draft) return false; const draft = state.draft; state = {...state, draft: {...draft, accepted: true}}; api.setScript(draft.script, 'claude-draft'); return true; },
    discardDraft() { state = {...state, draft: null}; emit(); },
    markDryRun(report) {
      if (!report) { state = {...state, dryRun: null}; emit(); return state; }
      state = {...state, dryRun: {...report, revision: state.scriptRevision, implementation: state.implementation, contract: onnxContractKey(state)}}; emit(); return state;
    },
    isComplete() { return WIZARD_STEPS.every(step => !stepProblems(state, step)); },
    /** The definition document sent to the server (script travels separately). */
    definition() {
      const s = state;
      return {schema: 'arachnid.custom-node/v1', id: s.id || slugFrom(s.name), name: String(s.name).trim(), description: String(s.description || '').trim(), icon: s.icon || '⚙', color: s.color,
        inputs: {primary: s.primary, references: s.references.map(r => ({name: String(r.name).trim(), kind: r.kind}))}, output: s.output,
        classes: s.classes.map(c => String(c).trim()).filter(Boolean),
        implementation: {kind: s.implementation, onnx: {...s.onnx}, weightsModelId: s.implementation === 'python' ? s.weightsModelId || '' : ''},
        options: structuredClone(s.options || {}), defaults: {imgsz: Number(s.imgsz) || 512, confidence: Number(s.confidence) || 0},
        sandbox: {timeoutSec: Number(s.timeoutSec) || 600, memoryMb: Number(s.memoryMb) || 4096},
        source: {kind: s.implementation === 'onnx' ? 'onnx' : s.scriptSource, model: s.scriptSource === 'claude-draft' ? s.draft?.model || '' : ''}};
    },
    /** Payload for POST /api/custom-nodes. Throws when the wizard is incomplete. */
    savePayload() {
      const problem = WIZARD_STEPS.map(step => stepProblems(state, step)).find(Boolean);
      if (problem) throw Error(problem);
      const {revision, implementation, contract, ...dryRun} = state.dryRun;
      return {definition: api.definition(), script: state.implementation === 'python' ? state.script : '', dryRun};
    },
  };
  return api;
}
