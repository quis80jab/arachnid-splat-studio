// Web build: model upload for the NN node (bundled by web/build.mjs into public/model-upload.js with the
// @vercel/blob client). Installs:
//   globalThis.studioWebModelUpload(file, {onProgress, onStage})  used by glass/segmentation-models-ui.js
//   globalThis.studioWebModels = {list, remove, reload}
// Flow: ask for metadata -> upload the file straight to the PRIVATE Blob store (staging/<uuid>.<ext>, multipart,
// scoped one-file token from /api/web/models/token) -> ONNX: /api/web/models/publish validates + publishes;
// .pth/.pt: /api/web/models/convert runs export + PyTorch-vs-ONNX parity in a Vercel Sandbox, polled via
// /api/web/models/job -> the in-browser runners reload so the model appears in every NN node's weights list.
// /api/web/* is not intercepted by the /api/* service worker (sw.js passes it to the network).
import {upload} from '@vercel/blob/client';

const API = '/api/web/models';
const STAGE_TEXT = {starting: 'Starting the conversion sandbox…', installing: 'Installing PyTorch + converter in the sandbox…', detecting: 'Reading the checkpoint…',
  converting: 'Converting to ONNX (sandbox, network off)…', parity: 'Checking PyTorch vs ONNX parity on rig frames…', publishing: 'Parity passed · publishing…', published: 'Published'};

async function api(path, options = {}) {
  const response = await fetch(path, {...options, headers: {'content-type': 'application/json', ...(options.headers || {})}});
  const data = await response.json().catch(() => null);
  if (!response.ok) throw Object.assign(new Error(data?.error || `HTTP ${response.status}`), {data, status: response.status});
  return data;
}

/** Ask for the metadata a model file may not carry. Resolves null on cancel. */
export function askMetadata(file, {document: doc = globalThis.document} = {}) {
  const checkpoint = !/\.onnx$/i.test(file.name);
  const dialog = doc.createElement('dialog');
  dialog.className = 'web-model-upload';
  dialog.innerHTML = `<style>.web-model-upload{width:min(560px,94vw)}.web-model-upload label{display:flex;flex-direction:column;gap:6px;margin:10px 0;font-size:11px}
    .web-model-upload input,.web-model-upload select{width:100%;box-sizing:border-box;padding:8px}.web-model-upload .nn-fields{display:grid;grid-template-columns:1fr 1fr;gap:0 14px}
    .web-model-upload .nn-dialog-actions{display:flex;gap:12px;margin-top:16px}</style><form method="dialog">
    <h2>Upload ${checkpoint ? 'checkpoint' : 'ONNX model'}</h2>
    <p class="nn-help"><b data-name></b> · <span data-size></span>. ${checkpoint
      ? 'It is converted to ONNX in a Vercel Sandbox (RF-DETR with the rfdetr version recorded in the checkpoint), checked against PyTorch on sample rig frames, and published only if parity passes.'
      : 'The graph is checked (opset, one [1,3,H,W] input, RF-DETR Seg / YOLO-seg / SegFormer outputs) and published for every logged-in user.'} Leave fields empty to read them from the model.</p>
    <label>Family<select name="family"><option value="auto">Detect automatically</option><option value="rfdetr-seg">RF-DETR Seg</option><option value="yolo-seg">YOLO-seg (Ultralytics)</option><option value="segformer">SegFormer</option></select></label>
    <label>Class names (comma separated)<input name="classes" placeholder="from the model"></label>
    <div class="nn-fields"><label>Input size (px)<input name="imgsz" type="number" min="96" max="2048" step="1" placeholder="${checkpoint ? 'training size' : 'from the graph'}" ${checkpoint ? '' : 'disabled'}></label>
    <label>Confidence<input name="conf" type="number" min="0.01" max="0.99" step="0.01" placeholder="0.25"></label></div>
    <label>Name in the weights list<input name="label" maxlength="120" placeholder="automatic"></label>
    <label>Uploaded by<input name="uploadedBy" maxlength="60" placeholder="admin"></label>
    <div class="nn-dialog-actions"><button class="btn primary" value="ok">Upload</button><button class="btn" value="cancel" formnovalidate>Cancel</button></div></form>`;
  dialog.querySelector('[data-name]').textContent = file.name;
  dialog.querySelector('[data-size]').textContent = `${(file.size / 1e6).toFixed(1)} MB`;
  doc.body.append(dialog);
  return new Promise(resolve => {
    dialog.addEventListener('close', () => {
      const f = new FormData(dialog.querySelector('form'));
      dialog.remove();
      if (dialog.returnValue !== 'ok') return resolve(null);
      resolve({family: f.get('family') || 'auto', classes: (f.get('classes') || '').trim() || undefined, imgsz: f.get('imgsz') ? Number(f.get('imgsz')) : undefined,
        conf: f.get('conf') ? Number(f.get('conf')) : undefined, label: (f.get('label') || '').trim(), uploadedBy: (f.get('uploadedBy') || '').trim(), name: file.name});
    });
    dialog.showModal();
  });
}

/** The NN-node result shape: {model: {id, name, probe}} (adapter guess from probe.framework). */
const catalogModel = m => ({id: m.id, name: m.label, label: m.label, webgpu: true, uploaded: m.uploaded,
  probe: {framework: m.kind === 'rfdetr-seg' ? 'rfdetr' : 'onnxruntime-web', task: 'segment', classes: m.classes, imgsz: m.input, kind: m.kind}});

export function createWebModelUpload({reload = async () => {}, hasRunner = null, ask = askMetadata, uploadImpl = upload, fetchJson = api, sleep = ms => new Promise(r => setTimeout(r, ms)), pollMs = 3000} = {}) {
  async function run(file, {onProgress = () => {}, onStage = () => {}} = {}) {
    const ext = (/\.(onnx|pt|pth)$/i.exec(file.name)?.[1] || '').toLowerCase();
    if (!ext) throw new Error('Choose a .onnx, .pt or .pth model file.');
    const meta = await ask(file);
    if (!meta) throw new Error('Model upload cancelled.');
    const staging = `staging/${crypto.randomUUID()}.${ext}`;
    onProgress(0);
    await uploadImpl(staging, file, {access: 'private', handleUploadUrl: `${API}/token`, multipart: file.size > 32 * 1024 * 1024, contentType: 'application/octet-stream',
      onUploadProgress: e => onProgress(Math.min(0.999, e.percentage / 100))});
    onProgress(1);
    let model, duplicate = false, parity = null;
    if (ext === 'onnx') {
      onStage('Validating ONNX graph and publishing…');
      ({model, duplicate} = await fetchJson(`${API}/publish`, {method: 'POST', body: JSON.stringify({staging, name: file.name, meta})}));
    } else {
      let {job} = await fetchJson(`${API}/convert`, {method: 'POST', body: JSON.stringify({staging, name: file.name, meta})});
      const t0 = Date.now();
      while (!['published', 'failed'].includes(job.state)) {
        onStage(`${STAGE_TEXT[job.stage] || job.detail || job.stage} · ${Math.round((Date.now() - t0) / 1000)} s`);
        await sleep(pollMs);
        ({job} = await fetchJson(`${API}/job?id=${encodeURIComponent(job.id)}`));
      }
      if (job.state === 'failed') throw Object.assign(new Error(job.parity?.summary ? `Not published: ${job.error}` : job.error || 'Conversion failed'), {job});
      ({model, duplicate} = job); parity = job.parity;
    }
    onStage('Loading the new weights list…');
    // The runner list must include the new model before the NN node refreshes (a flaky fetch is retried).
    for (let attempt = 0; attempt < 4; attempt++) {
      await reload();
      if (!hasRunner || hasRunner(model.id)) break;
      await sleep(1500);
    }
    onStage(`${duplicate ? 'Already uploaded' : 'Published'} · ${model.label}${parity?.summary ? ` · parity: ${parity.summary}` : ''}`);
    return {model: catalogModel(model), duplicate, parity};
  }
  return {
    upload: run,
    list: () => fetchJson(API),
    async remove(id) { const r = await fetchJson(`${API}/delete?id=${encodeURIComponent(id)}`, {method: 'POST'}); await reload(); return r; },
  };
}

export function install(target = globalThis, options = {}) {
  const web = createWebModelUpload(options);
  target.studioWebModelUpload = web.upload;
  target.studioWebModels = {...web, reload: options.reload};
  return web;
}
