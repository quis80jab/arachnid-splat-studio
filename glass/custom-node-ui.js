// Custom nodes in the browser: the "Custom node…" wizard (define a reusable
// node TYPE), the type manager, and graph instances that run through the
// model-node service exactly like NN nodes. Instances persist in the workspace
// `models` array with a `customNodeId`; graph edges use the model semantics.
import {createWizard, WIZARD_STEPS, STEP_TITLES, OUTPUT_KINDS, OUTPUT_LABELS, INPUT_KINDS, onnxOutputs, dryRunCurrent} from './custom-node-wizard.js';
import {modelNodeDefaults, modelNodeRequest} from './model-node-state.js';

const CUSTOM_LABEL = 'custom adapter · user code', ONNX_LABEL = 'custom node · ONNX contract';
const css = document.createElement('link'); css.rel = 'stylesheet'; css.href = './custom-nodes.css'; document.head.append(css);
async function json(url, options) { const r = await fetch(url, options); const data = await r.json(); if (!r.ok) throw Error(data.error || `Request failed (${r.status})`); return data; }
const post = (url, body) => json(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
const el = (tag, props = {}, ...children) => { const node = document.createElement(tag); for (const [k, v] of Object.entries(props)) { if (k === 'dataset') Object.assign(node.dataset, v); else if (k === 'style') Object.assign(node.style, v); else if (k.startsWith('on')) node[k] = v; else if (k in node) node[k] = v; else node.setAttribute(k, v); } node.append(...children.filter(c => c != null)); return node; };
const labelFor = type => type?.implementation?.kind === 'onnx' ? ONNX_LABEL : CUSTOM_LABEL;
const typeSummary = type => `${OUTPUT_LABELS[type.output] || type.output} · ${type.inputs?.primary || 'rgb'} input${type.inputs?.references?.length ? ` + ${type.inputs.references.map(r => r.name).join(', ')}` : ''}`;

export function customInstanceConfig(type, captureId, topic, nodeId) {
  const base = modelNodeDefaults(captureId, topic, nodeId), onnx = type.implementation?.onnx || {};
  const {modelId: onnxModel, ...onnxFields} = onnx;
  return {...base, customNodeId: type.id, adapter: type.implementation?.kind === 'onnx' ? 'onnx' : 'auto', modelId: type.implementation?.kind === 'onnx' ? onnxModel : 'custom:' + type.id,
    output: type.output, imgsz: type.defaults?.imgsz ?? base.imgsz, confidence: type.defaults?.confidence ?? base.confidence, device: 'auto', onnx: {...base.onnx, ...onnxFields},
    outputTopic: `/custom/${topic.split('/').filter(Boolean).join('_')}/${type.id}-${nodeId.slice(0, 8)}`};
}
export function instanceProblem(config, type) {
  if (!type) return `Custom node type "${config.customNodeId}" is missing; recreate it or remove this node`;
  if (type.implementation?.kind === 'python' && !type.validation?.dryRun?.ok) return 'This node type has no passing dry run; edit and validate it first';
  if (config.route === 'add' && !/^\/[A-Za-z0-9_/-]+$/.test(config.outputTopic || '')) return 'Output topic must start with / and use letters, digits, underscores or dashes';
  if (config.route === 'add' && config.outputTopic === config.topic) return 'Choose a new output topic, or select Replace source topic';
  if (!Number.isInteger(config.imgsz) || config.imgsz < 32 || config.imgsz > 2048) return 'Input size must be 32–2048 pixels';
  if (!Number.isFinite(config.confidence) || config.confidence < 0 || config.confidence > 1) return 'Confidence must be from 0 to 1';
  return '';
}

export function mountCustomNodes({card, connect, redraw, ensureCollector, weave, registerPort, canEdit = () => true, onCreate = () => {}, viewTopic, viewResult, getViewedFrame, getRecords = () => [], getActiveRecord = () => null}) {
  const nodes = new Map(); let types = [], typesLoaded = false, claude = {available: false, howTo: []}, runtime = null, models = [];
  const status = {typeById: id => types.find(t => t.id === id)};
  async function refreshTypes() { const data = await json('/api/custom-nodes'); types = data.types.filter(t => !t.invalid); claude = data.claude || claude; runtime = data.runtime || runtime; typesLoaded = true; for (const n of nodes.values()) paint(n); return data; }
  async function refreshModels() { try { models = (await json('/api/segmentation/models')).models; } catch { models = []; } }

  // ------------------------------------------------------------ wizard dialog
  const wizardDialog = el('dialog', {id: 'custom-node-wizard'}); document.body.append(wizardDialog);
  let wizard = null, wizardBusy = false, wizardError = '', onSaved = null;
  function issue(text) { wizardError = text; const box = wizardDialog.querySelector('[data-error]'); if (box) { box.textContent = text; box.hidden = !text; } }
  function renderWizard() {
    if (!wizard) return; const s = wizard.state, step = wizard.step;
    wizardDialog.replaceChildren(
      el('div', {className: 'cn-heading'}, el('div', {}, el('small', {}, s.editing ? 'EDIT CUSTOM NODE TYPE' : 'NEW CUSTOM NODE TYPE'), el('h2', {}, `Custom node · ${STEP_TITLES[step]}`)), el('button', {className: 'btn', type: 'button', onclick: () => wizardDialog.close()}, 'Close')),
      el('nav', {className: 'cn-steps', 'aria-label': 'Wizard steps'}, ...WIZARD_STEPS.map((name, i) => el('button', {type: 'button', 'aria-current': name === step ? 'step' : null, dataset: {done: String(!wizard.problems(name))}, disabled: !wizard.reachable(name), onclick: () => { wizard.goto(name); renderWizard(); }}, `${i + 1} · ${STEP_TITLES[name]}`))),
      renderStep(step, s),
      el('p', {className: 'cn-error', role: 'alert', 'data-error': '', hidden: !wizardError}, wizardError),
      el('div', {className: 'cn-row'},
        el('button', {className: 'btn', type: 'button', disabled: !wizard.canBack() || wizardBusy, onclick: () => { wizard.back(); issue(''); renderWizard(); }}, '‹ Back'),
        step === 'review' ? el('button', {className: 'btn primary', type: 'button', disabled: wizardBusy || !wizard.isComplete(), onclick: saveType}, s.editing ? 'Save changes' : 'Save node type')
          : el('button', {className: 'btn primary', type: 'button', disabled: wizardBusy, onclick: () => { const p = wizard.problems(); if (p) { issue(p); return; } wizard.next(); issue(''); renderWizard(); }}, 'Next ›'),
        el('span', {className: 'cn-help'}, wizard.problems() || 'Step complete')));
  }
  const field = (label, input) => el('label', {}, label, input);
  const textInput = (key, extra = {}) => el('input', {value: wizard.state[key] ?? '', oninput: e => { wizard.set({[key]: e.target.value}); syncIdentity(); }, ...extra});
  function syncIdentity() {
    const s = wizard.state, id = wizardDialog.querySelector('[aria-label="Custom node id"]'), preview = wizardDialog.querySelector('[data-identity-preview]');
    if (id && document.activeElement !== id) id.value = s.id;
    if (preview) { preview.querySelector('.cn-icon').textContent = s.icon || '⚙'; preview.querySelector('.cn-icon').style.background = s.color; preview.querySelector('b').textContent = s.name || 'Preview'; preview.querySelector('small').textContent = s.id || 'id'; }
    refreshWizardHints();
  }
  function renderStep(step, s) {
    if (step === 'identity') return el('div', {},
      el('p', {className: 'cn-help'}, 'A custom node type is reusable: define it once, then add instances to any image topic and run them like NN nodes. Scripts run as local user code on this computer.'),
      el('div', {className: 'cn-fields'}, field('Name', textInput('name', {maxLength: 80, placeholder: 'Thermal hot-spot finder', 'aria-label': 'Custom node name'})), field('Id · used in files and topics', el('input', {value: s.id, disabled: s.editing, oninput: e => { wizard.set({id: e.target.value.trim()}); syncIdentity(); }, 'aria-label': 'Custom node id'}))),
      field('Description · what it computes (also sent to Claude when drafting)', el('textarea', {value: s.description, maxLength: 2000, oninput: e => { wizard.set({description: e.target.value}); syncIdentity(); }, 'aria-label': 'Custom node description'})),
      el('div', {className: 'cn-fields three'}, field('Icon · 1–4 characters', textInput('icon', {maxLength: 8, 'aria-label': 'Custom node icon'})), field('Colour', el('input', {type: 'color', value: /^#[0-9a-fA-F]{6}$/.test(s.color) ? s.color : '#7c9cff', oninput: e => { wizard.set({color: e.target.value}); syncIdentity(); }, 'aria-label': 'Custom node colour'})),
        el('div', {className: 'cn-type', 'data-identity-preview': '', style: {marginTop: '10px', alignSelf: 'center'}}, el('span', {className: 'cn-icon', style: {background: s.color}}, s.icon || '⚙'), el('div', {className: 'cn-meta'}, el('b', {}, s.name || 'Preview'), el('small', {}, s.id || 'id')))));
    if (step === 'inputs') return el('div', {},
      el('p', {className: 'cn-help'}, 'One primary image topic feeds infer(). Reference topics are declared for documentation and future wiring; v1 passes only the primary image to the script.'),
      el('div', {className: 'cn-choice'}, ...INPUT_KINDS.map(kind => el('button', {type: 'button', 'aria-pressed': String(s.primary === kind), onclick: () => { wizard.set({primary: kind}); renderWizard(); }}, el('b', {}, kind.toUpperCase()), {rgb: 'Colour camera frames (most models)', depth: 'Sensor depth images', thermal: 'Radiometric / thermal frames'}[kind]))),
      el('div', {className: 'cn-panel'}, el('h3', {}, `Reference inputs (${s.references.length}/4) · optional`),
        ...s.references.map((r, i) => el('div', {className: 'cn-row'}, el('input', {value: r.name, placeholder: 'name', 'aria-label': `Reference ${i + 1} name`, style: {maxWidth: '200px'}, oninput: e => { const references = s.references.map((x, j) => j === i ? {...x, name: e.target.value} : x); wizard.set({references}); }}),
          el('select', {'aria-label': `Reference ${i + 1} kind`, onchange: e => { const references = s.references.map((x, j) => j === i ? {...x, kind: e.target.value} : x); wizard.set({references}); }}, ...INPUT_KINDS.map(k => el('option', {value: k, selected: r.kind === k}, k))),
          el('button', {className: 'btn', type: 'button', onclick: () => { wizard.set({references: s.references.filter((_, j) => j !== i)}); renderWizard(); }}, 'Remove'))),
        el('button', {className: 'btn', type: 'button', disabled: s.references.length >= 4, onclick: () => { wizard.set({references: [...s.references, {name: '', kind: 'depth'}]}); renderWizard(); }}, '＋ Reference input')));
    if (step === 'output') return el('div', {},
      el('p', {className: 'cn-help'}, 'Output kinds follow the existing model-node result contract (MODEL-ADAPTERS.md): PNG overlay/labels/confidence, native float32 depth, or bounded JSON. The kind decides what infer() must return.'),
      el('div', {className: 'cn-choice'}, ...OUTPUT_KINDS.map(kind => el('button', {type: 'button', 'aria-pressed': String(s.output === kind), onclick: () => { wizard.set({output: kind}); renderWizard(); }}, el('b', {}, OUTPUT_LABELS[kind]), {overlay: 'infer() returns {"image": HxWx3}', labels: 'infer() returns {"labels": HxW ids, "confidence"?}', confidence: 'infer() returns {"confidence": HxW 0..1}', depth: 'infer() returns {"depth": HxW positive relative}', json: 'infer() returns {"json": object, "image"?}'}[kind]))),
      field(`Class names · one per line${s.output === 'labels' ? ' (required for labels)' : ' (optional)'}`, el('textarea', {value: s.classes.join('\n'), 'aria-label': 'Class names', oninput: e => { wizard.set({classes: e.target.value.split('\n').map(c => c.trim()).filter(Boolean)}); refreshWizardHints(); }})),
      el('div', {className: 'cn-fields'}, field('Default input size · imgsz', el('input', {type: 'number', min: 32, max: 2048, step: 1, value: s.imgsz, oninput: e => wizard.set({imgsz: Number(e.target.value)})})), field('Default confidence · 0..1', el('input', {type: 'number', min: 0, max: 1, step: 0.05, value: s.confidence, oninput: e => wizard.set({confidence: Number(e.target.value)})}))));
    if (step === 'implementation') return renderImplementation(s);
    const d = wizard.definition();
    return el('div', {className: 'cn-review'},
      el('p', {className: 'cn-help'}, 'Review and save. Saving stores the definition and script under the server workspace (custom-nodes/). Instances you add to the graph are saved with the workspace.'),
      el('dl', {}, ...[['Name', `${d.icon} ${d.name}`], ['Id', d.id], ['Description', d.description || '—'], ['Primary input', d.inputs.primary], ['References', d.inputs.references.map(r => `${r.name} (${r.kind})`).join(', ') || 'none'], ['Output', OUTPUT_LABELS[d.output]], ['Classes', d.classes.join(', ') || 'none'],
        ['Implementation', d.implementation.kind === 'onnx' ? `${ONNX_LABEL} · ${d.implementation.onnx.modelId} · ${d.implementation.onnx.task}` : `${CUSTOM_LABEL} · ${d.source.kind === 'claude-draft' ? `drafted by ${d.source.model}, accepted and validated by you` : d.source.kind}`],
        ['Weights', d.implementation.weightsModelId || 'none'], ['Dry run', s.dryRun?.ok ? `passed · ${s.dryRun.seconds?.toFixed?.(2) ?? s.dryRun.seconds}s · ${s.dryRun.sample || 'sample frame'}` : 'not run'], ['Bounds', `${d.sandbox.timeoutSec}s timeout · ${d.sandbox.memoryMb} MB address space · offline`]].flatMap(([k, v]) => [el('dt', {}, k), el('dd', {}, v)])),
      el('p', {className: 'cn-help warn'}, 'Security posture: the script runs as local user code in the model-node interpreter, exactly like the built-in adapters. The dry run bounds time and memory and disables sockets, but it is not a kernel sandbox. See CUSTOM-NODES.md.'));
  }
  function renderImplementation(s) {
    const impl = s.implementation, root = el('div', {});
    root.append(el('div', {className: 'cn-choice'},
      el('button', {type: 'button', 'aria-pressed': String(impl === 'python'), onclick: () => { wizard.set({implementation: 'python'}); renderWizard(); }}, el('b', {}, 'Python adapter script'), 'load()/infer() in the model-node interpreter · dry run required · ' + CUSTOM_LABEL),
      el('button', {type: 'button', 'aria-pressed': String(impl === 'onnx'), onclick: () => { wizard.set({implementation: 'onnx'}); renderWizard(); }}, el('b', {}, 'ONNX contract'), 'Reuse the built-in ONNX adapter fields · dry run on one frame · ' + ONNX_LABEL)));
    if (impl === 'onnx') {
      const x = s.onnx, onnxModels = models.filter(m => /\.onnx$/i.test(m.name));
      root.append(el('div', {className: 'cn-fields'},
        field('ONNX model · registry', el('select', {'aria-label': 'ONNX model', onchange: e => wizard.setOnnx({modelId: e.target.value})}, el('option', {value: ''}, 'Choose an .onnx model…'), ...onnxModels.map(m => el('option', {value: m.id, selected: m.id === x.modelId}, m.name)))),
        field('Task', el('select', {'aria-label': 'ONNX task', onchange: e => { wizard.setOnnx({task: e.target.value}); renderWizard(); }}, ...['segmentation', 'depth', 'image', 'tensor'].map(t => el('option', {value: t, selected: x.task === t}, t)))),
        field('Input layout', el('select', {onchange: e => wizard.setOnnx({layout: e.target.value})}, ...['NCHW', 'NHWC'].map(t => el('option', {value: t, selected: x.layout === t}, t)))), field('Output layout', el('select', {onchange: e => wizard.setOnnx({outputLayout: e.target.value})}, ...['NCHW', 'NHWC'].map(t => el('option', {value: t, selected: x.outputLayout === t}, t)))),
        field('Pixel scale', el('input', {type: 'number', step: 'any', value: x.scale, oninput: e => wizard.setOnnx({scale: Number(e.target.value)})})), field('Mean · RGB', el('input', {value: x.mean.join(', '), oninput: e => wizard.setOnnx({mean: e.target.value.split(',').map(Number)})})), field('Standard deviation · RGB', el('input', {value: x.std.join(', '), oninput: e => wizard.setOnnx({std: e.target.value.split(',').map(Number)})})),
        field('Input name · optional', el('input', {value: x.inputName, oninput: e => wizard.setOnnx({inputName: e.target.value.trim()})})), field('Output name · optional', el('input', {value: x.outputName, oninput: e => wizard.setOnnx({outputName: e.target.value.trim()})}))),
        el('p', {className: 'cn-help'}, `Task ${x.task} produces: ${onnxOutputs(x.task).join(', ')}. Upload .onnx files through an NN node's "Upload model…" first; the registry is shared.`),
        el('button', {className: 'btn', type: 'button', onclick: () => refreshModels().then(renderWizard)}, 'Refresh models'));
    } else {
      root.append(el('div', {className: 'cn-row'},
        el('button', {className: 'btn', type: 'button', disabled: wizardBusy, onclick: async () => { try { const {template} = await json('/api/custom-nodes/contract?' + new URLSearchParams({definition: JSON.stringify(wizard.definition())})); if (!s.script.trim() || confirm('Replace the current script with a fresh template?')) { wizard.applyTemplate(template); renderWizard(); } } catch (e) { issue(e.message); } }}, 'Insert template'),
        el('button', {className: 'btn', type: 'button', onclick: () => { const box = wizardDialog.querySelector('[data-contract]'); box.hidden = !box.hidden; }}, 'Show contract'),
        el('label', {style: {flexDirection: 'row', alignItems: 'center', gap: '8px', margin: 0}}, 'Weights from registry · optional', el('select', {'aria-label': 'Weights model', style: {width: 'auto'}, onchange: e => wizard.set({weightsModelId: e.target.value})}, el('option', {value: ''}, 'none (weights_path = None)'), ...models.map(m => el('option', {value: m.id, selected: m.id === s.weightsModelId}, m.name)))),
        el('span', {className: 'cn-help'}, `source: ${s.scriptSource}`)),
        el('pre', {className: 'cn-events', 'data-contract': '', hidden: true, style: {maxHeight: '300px'}}, contractText || 'Loading contract…'),
        el('textarea', {className: 'cn-code', spellcheck: false, 'aria-label': 'Adapter script', value: s.script, placeholder: 'def load(weights_path, options): ...\ndef infer(model, image_rgb): ...', oninput: e => { wizard.setScript(e.target.value, s.scriptSource === 'claude-draft' && s.draft?.accepted ? 'claude-draft' : 'user'); refreshWizardHints(); }}),
        renderDraftPanel(s));
    }
    root.append(renderDryRunPanel(s));
    return root;
  }
  function refreshWizardHints() { const help = wizardDialog.querySelector('.cn-row:last-child .cn-help'); if (help) help.textContent = wizard.problems() || 'Step complete'; const dry = wizardDialog.querySelector('[data-dry-state]'); if (dry) dry.textContent = dryState(); }
  const dryState = () => { const s = wizard.state; return dryRunCurrent(s) ? `Dry run passed for the current ${s.implementation === 'python' ? 'script' : 'contract'} · ${s.dryRun.seconds?.toFixed?.(2) ?? ''}s` : s.dryRun?.ok === false ? `Dry run failed: ${s.dryRun.error}` : s.dryRun ? 'Script or contract changed since the last dry run' : 'Not validated yet'; };
  function renderDraftPanel(s) {
    const panel = el('div', {className: 'cn-panel cn-draft'}, el('h3', {}, 'Draft with Claude · optional'));
    if (!claude.available) {
      panel.append(el('p', {className: 'cn-help'}, 'Agentic drafting is off: the Studio server has no ANTHROPIC_API_KEY. The wizard works without it (template + your edits). To enable:'), el('ol', {className: 'cn-help'}, ...claude.howTo.map(line => el('li', {}, line))));
      return panel;
    }
    const notes = el('textarea', {'aria-label': 'Notes for Claude', placeholder: 'Extra guidance for the draft (optional): libraries you have, thresholds, what a good output looks like…', style: {minHeight: '60px'}});
    panel.append(el('p', {className: 'cn-help'}, `Sends your description, the adapter contract and the current script to ${claude.model} (server-side key). The returned draft is shown here for review; it is never executed or saved until you accept it and its dry run passes.`), notes,
      el('div', {className: 'cn-row'}, el('button', {className: 'btn', type: 'button', disabled: wizardBusy, onclick: async () => { wizardBusy = true; issue(''); renderWizard(); try { const draft = await post('/api/custom-nodes/draft', {definition: wizard.definition(), script: s.script, notes: notes.value}); wizard.markDraft(draft); } catch (e) { issue(e.message); } finally { wizardBusy = false; renderWizard(); } }}, wizardBusy ? 'Drafting…' : 'Draft with Claude')));
    if (s.draft) panel.append(el('p', {className: 'cn-help warn'}, `${s.draft.label || 'Draft'} · ${s.draft.model}${s.draft.accepted ? ' · accepted into the editor' : ''}`), s.draft.note ? el('p', {className: 'cn-help'}, s.draft.note) : null, el('pre', {}, s.draft.script),
      s.draft.accepted ? null : el('div', {className: 'cn-row'}, el('button', {className: 'btn primary', type: 'button', onclick: () => { wizard.acceptDraft(); renderWizard(); }}, 'Accept draft into editor'), el('button', {className: 'btn', type: 'button', onclick: () => { wizard.discardDraft(); renderWizard(); }}, 'Discard draft')));
    return panel;
  }
  function renderDryRunPanel(s) {
    const viewed = getViewedFrame?.(), record = viewed && getRecords().find(r => r.item.id === viewed.captureId);
    const useFrame = el('input', {type: 'checkbox', checked: !!record, disabled: !record, 'aria-label': 'Use the frame at the playhead'});
    const panel = el('div', {className: 'cn-panel'}, el('h3', {}, 'Dry run · one frame, bounded, offline'),
      el('p', {className: 'cn-help'}, `Runs the ${s.implementation === 'python' ? 'script in ' + (runtime?.python || 'the model-node interpreter') : 'ONNX contract'} on one sample frame in its own process group with a time limit${s.implementation === 'python' ? ', an address-space limit and sockets disabled' : ''}. Required before the type can be saved.`),
      el('div', {className: 'cn-row'}, el('button', {className: 'btn primary', type: 'button', disabled: wizardBusy, onclick: () => runDryRun(useFrame.checked && record ? {captureId: record.item.id, topic: viewed.topic, frameIndex: viewed.frameIndex} : null)}, wizardBusy ? 'Running…' : 'Run dry run'),
        el('label', {style: {flexDirection: 'row', alignItems: 'center', gap: '6px', margin: 0}}, useFrame, record ? `Use the viewed frame · ${record.item.name} · ${viewed.topic} · frame ${(viewed.frameIndex ?? 0) + 1}` : 'No viewed frame · a synthetic 96×64 test frame is used'),
        el('span', {className: 'cn-help', 'data-dry-state': ''}, dryState())));
    const r = s.dryRun;
    if (r?.ok) panel.append(el('div', {className: 'cn-preview'}, r.frame?.previewDataUrl ? el('img', {src: r.frame.previewDataUrl, alt: 'Dry run preview'}) : null,
      el('pre', {}, JSON.stringify({sample: r.sample, seconds: r.seconds, model: r.model, output: r.output, frame: {width: r.frame?.width, height: r.frame?.height, data: r.frame?.data, bytes: r.frame?.dataBytes, json: r.frame?.json}}, null, 1))));
    else if (r) panel.append(el('p', {className: 'cn-error'}, r.error), r.events?.length ? el('pre', {className: 'cn-events'}, r.events.map(e => JSON.stringify(e)).join('\n') + (r.tail ? '\n--- stderr tail ---\n' + r.tail : '')) : null);
    return panel;
  }
  async function runDryRun(sample) {
    if (!wizard || wizardBusy) return; const problem = ['identity', 'inputs', 'output'].map(step => wizard.problems(step)).find(Boolean); if (problem) { issue(problem); return; }
    const s = wizard.state;
    if (s.implementation === 'python' && !s.script.trim()) { issue('Write, template or draft the adapter script first.'); return; }
    wizardBusy = true; issue(''); renderWizard();
    try { const report = await post('/api/custom-nodes/dry-run', {definition: wizard.definition(), script: s.script, sample}); wizard.markDryRun(report); if (!report.ok) issue(report.error); }
    catch (e) { wizard.markDryRun({ok: false, error: e.message}); issue(e.message); }
    finally { wizardBusy = false; renderWizard(); }
  }
  async function saveType() {
    if (!wizard || wizardBusy) return;
    let payload; try { payload = wizard.savePayload(); } catch (e) { issue(e.message); return; }
    wizardBusy = true; renderWizard();
    try { const saved = await post('/api/custom-nodes', payload); await refreshTypes(); wizardDialog.close(); window.toast(`Saved custom node type ${saved.icon} ${saved.name}`); onSaved?.(saved); }
    catch (e) { issue(e.message); } finally { wizardBusy = false; if (wizardDialog.open) renderWizard(); }
  }
  let contractText = '';
  async function openWizard(definition = null, script = '', {then = null} = {}) {
    if (!canEdit()) { window.toast('Workspace is opening. Create node types after restoration finishes.'); return; }
    onSaved = then; wizard = definition ? createWizard(definition, {script}) : createWizard(); wizardError = ''; wizardBusy = false;
    if (!wizardDialog.open) wizardDialog.showModal(); renderWizard();
    try { await Promise.all([refreshTypes(), refreshModels(), contractText || json('/api/custom-nodes/contract').then(d => { contractText = d.contract; })]); } catch (e) { issue(e.message); }
    renderWizard();
  }

  // ------------------------------------------------------------ type manager + picker
  const manager = el('dialog', {id: 'custom-node-manager'}); document.body.append(manager);
  function targetTopic() {
    const viewed = getViewedFrame?.(), records = getRecords(), record = records.find(r => r.item.id === viewed?.captureId) || getActiveRecord() || records.find(r => r.topics?.size);
    const topic = record && ([...record.topics].find(([t, n]) => t === viewed?.topic && n.dataset.rgbInput === 'true') || [...record.topics].find(([, n]) => n.dataset.rgbInput === 'true'))?.[0];
    return topic ? {record, topic} : null;
  }
  async function openManager() {
    if (!manager.open) manager.showModal(); manager.replaceChildren(el('p', {className: 'cn-help'}, 'Loading custom node types…'));
    try { await refreshTypes(); } catch (e) { manager.replaceChildren(el('p', {className: 'cn-error'}, e.message)); return; }
    const target = targetTopic();
    manager.replaceChildren(el('div', {className: 'cn-heading'}, el('div', {}, el('small', {}, 'WORKSPACE'), el('h2', {}, 'Custom node types')), el('button', {className: 'btn', type: 'button', onclick: () => manager.close()}, 'Close')),
      el('p', {className: 'cn-help'}, `Reusable node types stored under the server workspace. ${target ? `Adding an instance targets ${target.record.item.name} → ${target.topic}.` : 'Import a recording and view an image topic to add instances.'}`),
      el('div', {className: 'cn-list'}, ...(types.length ? types.map(type => el('div', {className: 'cn-type'}, el('span', {className: 'cn-icon', style: {background: type.color}}, type.icon),
        el('div', {className: 'cn-meta'}, el('b', {}, type.name), el('small', {}, `${typeSummary(type)} · ${labelFor(type)}`), el('small', {}, type.implementation.kind === 'python' ? (type.validation?.dryRun?.ok ? `validated ${type.validation.dryRun.at} · script ${type.scriptSha256?.slice(0, 12)} · source ${type.source?.kind}${type.source?.model ? ' (' + type.source.model + ')' : ''}` : 'NOT validated') : `ONNX ${type.implementation.onnx.modelId} · ${type.implementation.onnx.task}`)),
        el('div', {className: 'cn-actions'}, el('button', {className: 'btn primary', type: 'button', disabled: !target, onclick: () => { manager.close(); add(target.record, target.topic, type.id); }}, 'Add to topic'),
          el('button', {className: 'btn', type: 'button', onclick: async () => { try { const {definition, script} = await json('/api/custom-nodes/' + type.id); manager.close(); openWizard(definition, script); } catch (e) { window.toast(e.message); } }}, 'Edit'),
          el('button', {className: 'btn', type: 'button', onclick: async () => { if (!confirm(`Delete custom node type "${type.name}"? Existing instances will show it as missing.`)) return; try { await json('/api/custom-nodes/' + type.id, {method: 'DELETE'}); await openManager(); } catch (e) { window.toast(e.message); } }}, 'Delete')))) : [el('p', {className: 'cn-help'}, 'No custom node types yet.')])),
      el('div', {className: 'cn-row'}, el('button', {className: 'btn primary', type: 'button', onclick: () => { manager.close(); openWizard(null, '', {then: saved => { const t = targetTopic(); if (t) add(t.record, t.topic, saved.id); }}); }}, '＋ New custom node type…')));
  }
  const picker = el('dialog', {id: 'custom-node-picker'}); document.body.append(picker);
  async function pickType(record, topic) {
    if (!canEdit()) { window.toast('Workspace is opening. Add the node after restoration finishes.'); return; }
    try { await refreshTypes(); } catch (e) { window.toast(e.message); return; }
    if (!types.length) { openWizard(null, '', {then: saved => add(record, topic, saved.id)}); return; }
    picker.replaceChildren(el('div', {className: 'cn-heading'}, el('div', {}, el('small', {}, 'TOPIC OPERATION'), el('h2', {}, 'Add custom node')), el('button', {className: 'btn', type: 'button', onclick: () => picker.close()}, 'Close')),
      el('p', {className: 'cn-help'}, `${record.item.name} → ${topic}`),
      el('div', {className: 'cn-list'}, ...types.map(type => el('button', {className: 'cn-type', type: 'button', style: {textAlign: 'left', width: '100%'}, onclick: () => { picker.close(); add(record, topic, type.id); }}, el('span', {className: 'cn-icon', style: {background: type.color}}, type.icon), el('div', {className: 'cn-meta'}, el('b', {}, type.name), el('small', {}, `${typeSummary(type)} · ${labelFor(type)}`))))),
      el('div', {className: 'cn-row'}, el('button', {className: 'btn', type: 'button', onclick: () => { picker.close(); openWizard(null, '', {then: saved => add(record, topic, saved.id)}); }}, '＋ New custom node type…'), el('button', {className: 'btn', type: 'button', onclick: () => { picker.close(); openManager(); }}, 'Manage types')));
    picker.showModal();
  }

  // ------------------------------------------------------------ instance nodes
  const settings = el('dialog', {id: 'custom-node-settings', className: 'cn-settings'}); document.body.append(settings);
  function configure(n) {
    const c = n.config, type = status.typeById(c.customNodeId);
    const input = (name, props) => el('input', {name, ...props});
    const form = el('form', {}, el('div', {className: 'cn-heading'}, el('div', {}, el('small', {}, 'CUSTOM NODE INSTANCE'), el('h2', {}, type ? `${type.icon} ${type.name}` : c.customNodeId)), el('button', {className: 'btn', type: 'button', onclick: () => settings.close()}, 'Close')),
      el('p', {className: 'cn-help'}, `${n.record.item.name} → ${c.topic} · ${type ? labelFor(type) : 'type missing'} · output ${c.output}`),
      el('div', {className: 'cn-fields'}, el('label', {}, 'WEAVE routing', el('select', {name: 'route'}, el('option', {value: 'add', selected: c.route === 'add'}, 'Add output topic'), el('option', {value: 'replace', selected: c.route === 'replace'}, 'Replace source topic'))), el('label', {}, 'Output topic', input('outputTopic', {value: c.outputTopic, spellcheck: false}))),
      el('div', {className: 'cn-fields'}, el('label', {}, 'Input size', input('imgsz', {type: 'number', min: 32, max: 2048, step: 1, value: c.imgsz})), el('label', {}, 'Confidence', input('confidence', {type: 'number', min: 0, max: 1, step: 0.05, value: c.confidence}))),
      el('details', {}, el('summary', {}, 'Frame range & sampling'), el('div', {className: 'cn-fields'}, el('label', {}, 'Start · seconds', input('startSec', {type: 'number', min: 0, step: 0.01, value: c.startSec})), el('label', {}, 'Duration · 0 = all', input('durationSec', {type: 'number', min: 0, step: 0.01, value: c.durationSec})), el('label', {}, 'Stride', input('stride', {type: 'number', min: 1, step: 1, value: c.stride})), el('label', {}, 'Max frames · 0 = all', input('maxFrames', {type: 'number', min: 0, step: 1, value: c.maxFrames})))),
      el('p', {className: 'cn-error', role: 'alert', hidden: true}), el('div', {className: 'cn-row'}, el('button', {className: 'btn primary', type: 'submit'}, 'Save node'), el('span', {className: 'cn-help'}, 'Output kind and implementation come from the node type; edit the type to change them.')));
    form.onsubmit = e => { e.preventDefault(); const f = name => form.elements.namedItem(name); const next = {...c, route: f('route').value, outputTopic: f('route').value === 'replace' ? c.topic : f('outputTopic').value.trim()}; for (const key of ['imgsz', 'confidence', 'startSec', 'durationSec', 'stride', 'maxFrames']) next[key] = Number(f(key).value);
      const problem = instanceProblem(next, type); if (problem) { const box = form.querySelector('[role=alert]'); box.textContent = problem; box.hidden = false; return; }
      if (JSON.stringify(requestFor({...n, config: next})) !== JSON.stringify(requestFor(n))) { if (n.connected) disconnectOutput(n); n.job = null; next.lastJobId = null; viewResult(null); }
      n.config = next; paint(n); save(); settings.close(); };
    form.querySelector('[name=route]').onchange = e => { const out = form.querySelector('[name=outputTopic]'); out.disabled = e.target.value === 'replace'; out.value = e.target.value === 'replace' ? c.topic : (c.route === 'replace' ? customInstanceConfig(type || {id: c.customNodeId, implementation: {}, output: c.output}, c.captureId, c.topic, c.nodeId).outputTopic : c.outputTopic); };
    form.querySelector('[name=outputTopic]').disabled = c.route === 'replace';
    settings.replaceChildren(form); settings.showModal();
  }
  function requestFor(n, {preview = false, startSec, frameIndex} = {}) {
    const request = modelNodeRequest(n.config, {preview, startSec, frameIndex});
    for (const key of ['customNodeId', 'inputConnected', 'width', 'height', 'requiredModel', 'depthEnhancement', 'depthSourceTopic', 'depthReferenceConnected', 'requiresAlignedColor']) delete request[key];
    return request;
  }
  const save = () => document.dispatchEvent(new Event('workspace-change'));
  const inputProblem = n => n.config.inputConnected === false ? 'Input disconnected · connect an image topic' : '';
  function disconnectOutput(n) { if (n.connected && n.job?.id) weave.disconnectModel(n.job.id); n.connected = false; n.outputEdge?.disconnect?.(); n.outputEdge = null; paint(n); save(); }
  function disconnectInput(n) { disconnectOutput(n); n.inputEdge?.disconnect?.(); n.inputEdge = null; n.config.inputConnected = false; paint(n); save(); }
  function paint(n) {
    if (n.removed) return; const type = status.typeById(n.config.customNodeId), busy = n.submitting || ['processing', 'cancelling'].includes(n.job?.state), done = n.job?.state === 'done';
    n.node.classList.toggle('busy', busy); n.node.classList.toggle('complete', done); n.node.classList.toggle('error', n.job?.state === 'failed' || (typesLoaded && !type));
    n.node.style.borderLeftColor = type?.color || '#7c9cff';
    n.node.querySelector('.head b').textContent = type ? `${type.icon} ${type.name}` : `Custom · ${n.config.customNodeId}`;
    n.node.querySelector('.cn-badge').textContent = 'CUSTOM NODE';
    const label = n.node.querySelector('.cn-label'); label.textContent = type ? labelFor(type) : 'custom node · type missing'; label.dataset.kind = type?.implementation?.kind || 'python';
    n.node.querySelector('[data-cn-input]').textContent = n.config.inputConnected === false ? 'Input disconnected' : n.config.topic;
    n.node.querySelector('[data-cn-output]').textContent = `${n.config.output} → ${n.config.route === 'replace' ? 'replace ' + n.config.topic : n.config.outputTopic}`;
    const frames = n.job?.result?.frames?.length ?? n.job?.result?.frameCount ?? 0, problem = inputProblem(n) || (typesLoaded ? instanceProblem(n.config, type) : '');
    n.node.querySelector('[data-cn-status]').textContent = problem || n.job?.error || (busy ? n.job?.stage || 'Submitting…' : done ? `${frames} frame${frames === 1 ? '' : 's'} · ${n.job.report?.model?.label || n.job.report?.model?.framework || 'verified'} · script ${n.job.report?.model?.checkpointSha256?.slice(0, 12) || ''}${n.connected ? ' · connected to WEAVE' : ''}` : 'Ready to run');
    for (const selector of ['[data-cn-run]', '[data-cn-preview]']) n.node.querySelector(selector).disabled = busy || !!problem;
    n.node.querySelector('[data-cn-config]').disabled = busy; n.node.querySelector('[data-cn-cancel]').hidden = !busy || !!n.submitting; n.node.querySelector('[data-cn-view]').disabled = !done;
    const use = n.node.querySelector('[data-cn-connect]'); use.disabled = n.linking || !done || !!problem; use.textContent = n.connected ? 'Disconnect WEAVE' : n.config.route === 'replace' ? 'Replace in WEAVE' : 'Add to WEAVE';
    n.node.querySelector('.nn-output-port').disabled = use.disabled; if (n.outputEdge) n.outputEdge.style.opacity = n.connected ? '1' : '.15'; redraw();
  }
  async function link(n) {
    if (n.linking) return; if (n.connected) { disconnectOutput(n); return; }
    const job = n.job; n.linking = true; paint(n);
    try { await weave.addModel(job, {mode: n.config.route, source: n.record.item}); if (n.removed || n.job !== job) { weave.disconnectModel(job.id); return; } n.connected = true; const collector = ensureCollector(); if (!n.outputEdge) n.outputEdge = connect(n.node, collector, 'model-output-edge', {onDisconnect: () => disconnectOutput(n)}); paint(n); save(); window.toast(n.config.route === 'replace' ? 'Custom node output replaces the source topic in WEAVE' : 'Custom node output added to WEAVE'); }
    catch (e) { n.node.querySelector('[data-cn-status]').textContent = e.message; } finally { n.linking = false; paint(n); }
  }
  async function poll(n) {
    while (!n.removed && ['processing', 'cancelling'].includes(n.job?.state)) { await new Promise(r => setTimeout(r, 800)); if (n.removed) return; n.job = await json('/api/model-nodes/runs/' + n.job.id); paint(n); }
    if (n.removed) return; save(); if (n.job?.state === 'done') view(n);
  }
  async function run(n, preview) {
    if (!canEdit()) { window.toast('Workspace is opening. Run the node after restoration finishes.'); return; }
    if (n.submitting || ['processing', 'cancelling'].includes(n.job?.state)) return;
    const problem = inputProblem(n) || instanceProblem(n.config, status.typeById(n.config.customNodeId)); if (problem) { window.toast(problem); return; }
    const current = getViewedFrame?.(), sameRecording = current?.captureId === n.config.captureId, sameTopic = sameRecording && current?.topic === n.config.topic;
    const request = requestFor(n, {preview, startSec: preview && sameRecording ? current.relativeSec : undefined, frameIndex: preview && sameTopic ? current.frameIndex : undefined});
    if (n.connected) disconnectOutput(n); viewResult(null); n.submitting = true; paint(n);
    try { n.job = await post('/api/model-nodes/runs', request); n.submitting = false; if (n.removed) return; paint(n); save(); await poll(n); }
    catch (e) { n.submitting = false; if (n.removed) return; n.job = {...n.job, state: 'failed', error: e.message}; paint(n); save(); }
  }
  function view(n) { viewTopic(n.record, n.config.topic); viewResult(n.job, {seekProcessed: true}); n.node.classList.add('selected'); n.node.scrollIntoView({block: 'center', inline: 'center'}); }
  function add(record, topic, typeId, {config = null, restoring = false} = {}) {
    if (!restoring && !canEdit()) { window.toast('Workspace is opening. Add the node after restoration finishes.'); return; }
    const id = config?.nodeId || crypto.randomUUID(); if (nodes.has(id)) return nodes.get(id);
    const type = status.typeById(typeId) || {id: typeId, implementation: {kind: config?.adapter === 'onnx' ? 'onnx' : 'python', onnx: config?.onnx || {}}, output: config?.output || 'overlay'};
    config = {...customInstanceConfig(type, record.item.id, topic, id), inputConnected: true, ...structuredClone(config || {}), customNodeId: typeId, nodeId: id, captureId: record.item.id, topic};
    const count = [...nodes.values()].filter(n => n.record === record).length;
    const node = card('Custom node', '', Number.isFinite(config.x) ? config.x : record.x + 725, Number.isFinite(config.y) ? config.y : (record.y || 20) + 260 + count * 250, 'model');
    node.style.width = (config.width || 310) + 'px'; if (config.height) node.style.height = config.height + 'px'; node.classList.add('model-node', 'custom-node'); node.dataset.modelNodeId = id; node.dataset.customNodeId = typeId;
    node.querySelector('.body').innerHTML = '<span class="nn-badge cn-badge">CUSTOM NODE</span><small class="cn-label"></small><small data-cn-input></small><small data-cn-output></small><p data-cn-status role="status"></p><div class="nn-node-actions"><button class="btn" data-cn-config>Settings</button><button class="btn" data-cn-preview>Preview frame</button><button class="btn primary" data-cn-run>Run topic</button><button class="btn" data-cn-cancel hidden>Cancel</button><button class="btn" data-cn-view disabled>View PRE / POST</button><button class="btn" data-cn-connect disabled>Add to WEAVE</button></div>';
    ensureCollector();
    const n = {record, node, config, job: null, connected: false}; nodes.set(id, n); record.nodes.add(node);
    if (config.inputConnected && record.topics.has(topic)) n.inputEdge = connect(record.topics.get(topic), node, 'model-input-edge', {onDisconnect: () => disconnectInput(n)}); else config.inputConnected = false;
    if (registerPort) registerPort(node, 'in', {kind: 'model', nodeId: id}, 'Custom node input · connect an image topic');
    const port = el('button', {className: 'nn-output-port', textContent: '●', title: 'Connect this output to the Weave collector', 'aria-label': 'Connect custom node output to Weave'}); node.append(port);
    if (registerPort) registerPort(node, 'out', {kind: 'model', nodeId: id}, 'Custom node output · connect to Weave after a completed run', port); else port.onclick = () => link(n);
    node.querySelector('[data-cn-config]').onclick = () => configure(n); node.querySelector('[data-cn-run]').onclick = () => run(n, false); node.querySelector('[data-cn-preview]').onclick = () => run(n, true); node.querySelector('[data-cn-view]').onclick = () => view(n); node.querySelector('[data-cn-connect]').onclick = () => link(n);
    node.querySelector('[data-cn-cancel]').onclick = async () => { try { n.job = await post(`/api/model-nodes/runs/${n.job.id}/cancel`, {}); paint(n); } catch (e) { window.toast(e.message); } };
    node.querySelector('.head').addEventListener('dblclick', () => n.job?.state === 'done' ? view(n) : configure(n)); node.oncontextmenu = e => { e.preventDefault(); e.stopPropagation(); configure(n); };
    node.querySelector('.head button').onclick = () => { if (n.submitting || ['processing', 'cancelling'].includes(n.job?.state)) { window.toast('Cancel this job before removing its node'); return; } discard(n); save(); };
    node.addEventListener('pointerup', save); paint(n); if (!restoring) { onCreate(n); save(); } if (!typesLoaded) refreshTypes().catch(() => {});
    return n;
  }
  function discard(n) { disconnectOutput(n); n.inputEdge?.disconnect?.(); n.removed = true; nodes.delete(n.config.nodeId); n.node.remove(); redraw(); }
  function attachInput(id, record, topic) {
    const n = nodes.get(id); if (!n) throw Error('Custom node is unavailable');
    if (n.submitting || ['processing', 'cancelling'].includes(n.job?.state)) throw Error('Wait for or cancel this job before changing its input');
    const source = record.topics.get(topic); if (source?.dataset.rgbInput !== 'true' && source?.dataset.depthInput !== 'true') throw Error('Connect an image topic to this custom node');
    disconnectInput(n); const old = n.record; old.nodes.delete(n.node); record.nodes.add(n.node); n.record = record;
    n.config = {...n.config, captureId: record.item.id, topic, inputConnected: true, lastJobId: null}; n.job = null; n.inputEdge = connect(source, n.node, 'model-input-edge', {onDisconnect: () => disconnectInput(n)}); paint(n); save();
  }
  async function restore(record, configs = []) {
    if (!typesLoaded) try { await refreshTypes(); } catch {}
    for (const config of configs) {
      if (!record.topics.has(config.topic) && !(record.source?.channels && [...record.source.channels.values()].some(c => c.topic === config.topic))) continue;
      const n = add(record, config.topic, config.customNodeId, {config, restoring: true}); if (!config.lastJobId) continue;
      try { n.job = await json('/api/model-nodes/runs/' + config.lastJobId); if (n.removed) continue; paint(n); if (['processing', 'cancelling'].includes(n.job.state)) void poll(n).catch(e => { n.job.state = 'failed'; n.job.error = e.message; paint(n); }); else if (config.connected && n.job.state === 'done') await link(n); }
      catch (e) { n.job = {state: 'failed', error: 'Previous run unavailable: ' + e.message}; paint(n); }
    }
  }
  // ------------------------------------------------------------ entry points
  const addButton = el('button', {className: 'btn', id: 'add-custom-node', textContent: '＋ Custom node…', onclick: () => { document.querySelector('#modal')?.close(); const t = targetTopic(); if (t) pickType(t.record, t.topic); else openManager(); }});
  document.querySelector('#modal')?.append(addButton);
  document.addEventListener('studio-custom-nodes', () => openManager());
  document.addEventListener('studio-custom-node-wizard', () => openWizard());
  return {
    add, restore, attachInput, has: id => nodes.has(id), openWizard, openManager, pickType,
    connectOutput(id) { const n = nodes.get(id); if (!n) throw Error('Custom node unavailable'); if (n.job?.state !== 'done') throw Error('Run this custom node before connecting its output'); if (!n.connected) return link(n); },
    decorateTopic(heading, record, topic) { const button = el('button', {className: 'topic-model cn-topic', textContent: 'CN＋', title: 'Add a custom node for this topic', 'aria-label': `Add custom node for ${topic}`, onclick: e => { e.stopPropagation(); pickType(record, topic); }}); heading.append(button); return button; },
    capture() { return [...nodes.values()].map(n => ({...n.config, x: n.node.offsetLeft, y: n.node.offsetTop, width: n.node.offsetWidth, height: n.node.offsetHeight, lastJobId: n.job?.id || n.config.lastJobId || null, connected: !!n.connected})); },
    viewNode(id) { const n = nodes.get(id); if (n?.job?.state === 'done') view(n); },
    // Studio sketch page: run / describe an instance without its card.
    runNode(id, {preview = false} = {}) { const n = nodes.get(id); if (n) return run(n, preview); },
    describe(id) { const n = nodes.get(id); if (!n) return null; const busy = !!n.submitting || ['processing', 'cancelling'].includes(n.job?.state);
      return {id, typeId: n.config.customNodeId, name: status.typeById(n.config.customNodeId)?.name || n.config.customNodeId, topic: n.config.topic, captureId: n.config.captureId, busy, done: n.job?.state === 'done', state: n.job?.state || 'idle', error: n.job?.error || '', output: n.job?.output ? structuredClone(n.job.output) : null}; },
    removeNode(id) { const n = nodes.get(id); if (!n) return; if (n.submitting || ['processing', 'cancelling'].includes(n.job?.state)) throw Error('Cancel this job before removing its node'); discard(n); save(); },
    removeRecord(record) { for (const n of [...nodes.values()]) if (n.record === record) discard(n); },
    clear() { for (const n of [...nodes.values()]) discard(n); },
    types: () => types,
  };
}
