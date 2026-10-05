// .pth / .pt -> ONNX conversion for the web build, in a Vercel Sandbox (Firecracker microVM, 8 vCPU / 16 GB).
//
// Job lifecycle (jobs/<id>.json in the private Blob store; advanced by the start request and by polls):
//   starting    sandbox created; tools, sample frames and the checkpoint are written into it
//   installing  uv: Python 3.12 + torch 2.13 CPU + the family packages. RF-DETR checkpoints get exactly the
//               rfdetr version recorded in the checkpoint (ck['rfdetr_version'], read with weights_only=True)
//   converting  network set to deny-all, then webgpu_convert_check.py runs detached: export + parity
//   parity      (progress stage reported by the tool)
//   publishing  parity passed: ONNX read back, validated, published like a direct ONNX upload
//   published | failed
// The function streams bytes in and out of the VM itself: neither the Blob token nor a Blob URL is given to the
// sandbox, and the untrusted checkpoint is only unpickled after the VM's network is cut.
import {randomUUID} from 'node:crypto';
import {HttpError, STAGING, readAll} from './registry.js';
import {publishOnnx} from './publish.js';

export const ROOT = '/vercel/sandbox';
const STALE_MS = 8 * 60 * 1000;
const SANDBOX_TIMEOUT_MS = 45 * 60 * 1000;
const TERMINAL = new Set(['published', 'failed']);
const VERSION = /^\d+\.\d+\.\d+$/;

export function installScript(ext) {
  return `set -euo pipefail
cd ${ROOT}
progress() { printf '{"stage":"installing","detail":"%s","at":%s}' "$1" "$(date +%s)" > work/progress.json; }
progress "Python 3.12 + PyTorch 2.13 (CPU)"
uv venv -q -p 3.12 venv
export VIRTUAL_ENV=${ROOT}/venv
uv pip install -q --index-url https://download.pytorch.org/whl/cpu torch==2.13.0 torchvision==0.28.0
printf 'torch==2.13.0\\ntorchvision==0.28.0\\n' > tools/torch-pin.txt
# The rfdetr version the checkpoint was trained with (weights_only load: no code runs). Empty for other families.
RF=$(venv/bin/python - <<'PY'
import re, torch
try:
    ck = torch.load('work/weights.${ext}', map_location='cpu', weights_only=True)
    v = ck.get('rfdetr_version') if isinstance(ck, dict) else None
    print(v if isinstance(v, str) and re.fullmatch(r'\\d+\\.\\d+\\.\\d+', v) else '')
except Exception:
    print('')
PY
)
echo "rfdetr_version=$RF"
if [ -z "$RF" ] || [ "$RF" = "1.10.1" ]; then
  progress "rfdetr 1.10.1 + ultralytics 8.4.135 + transformers (pinned set)"
  uv pip install -q -c tools/webgpu_convert_constraints.txt rfdetr==1.10.1 ultralytics==8.4.135 transformers onnx onnxruntime pillow
else
  progress "rfdetr $RF (as recorded in the checkpoint)"
  uv pip install -q -c tools/torch-pin.txt "rfdetr==$RF" onnx==1.22.0 onnxruntime==1.30.0 pillow
fi
# OpenCV's GUI build needs X libraries the VM does not have; the headless build provides the same cv2.
if venv/bin/python -c "import importlib.metadata as m; m.version('opencv-python')" 2>/dev/null; then
  uv pip uninstall -q opencv-python && uv pip install -q opencv-python-headless==5.0.0.93
fi
venv/bin/python -c "import importlib.metadata as m, json; print(json.dumps({k: m.version(k) for k in ['torch', 'rfdetr', 'onnx', 'onnxruntime'] }))"
`;
}

export function convertArgs(job, ext) {
  const args = ['tools/webgpu_convert_check.py', '--weights', `work/weights.${ext}`, '--out', 'work/out', '--images', 'work/frames', '--progress', 'work/progress.json'];
  if (job.meta.family && job.meta.family !== 'auto') args.push('--family', job.meta.family);
  if (job.meta.imgsz) args.push('--imgsz', String(job.meta.imgsz));
  if (job.meta.conf) args.push('--conf', String(job.meta.conf));
  return args;
}

/** What the page sees: no sandbox ids, no Blob paths. */
export function publicJob(job) {
  const {sandboxId, cmdId, staging, lease, ...rest} = job;
  return rest;
}

export function createConverter({blob, registry, Sandbox, sandboxOptions = {}, now = () => Date.now()}) {
  const jobPath = id => `jobs/${id}.json`;
  const save = async job => { job.updatedAt = new Date(now()).toISOString(); await registry.writeJson(jobPath(job.id), job); return job; };
  const load = async id => {
    if (!/^[0-9a-f-]{36}$/.test(id || '')) throw new HttpError(400, 'Invalid job id');
    const job = await registry.readJson(jobPath(id));
    if (!job) throw new HttpError(404, 'Unknown conversion job');
    return job;
  };
  const fail = async (job, error, extra = {}) => {
    Object.assign(job, {state: 'failed', stage: 'failed', error: String(error?.message || error).slice(0, 4000), finishedAt: new Date(now()).toISOString()}, extra);
    await save(job);
    await cleanup(job);
    return job;
  };
  async function cleanup(job) {
    if (job.sandboxId) try { await (await Sandbox.get({name: job.sandboxId, ...sandboxOptions})).stop(); } catch {}
    if (job.staging) try { await blob.del(job.staging); } catch {}
  }

  /** POST /convert: create the job record; the caller runs boot(job) under waitUntil. */
  async function create({staging, name, bytes, meta}) {
    const m = STAGING.exec(staging || '');
    if (!m || m[2] === 'onnx') throw new HttpError(400, 'Convert needs a staged .pt or .pth upload');
    const head = await blob.head(staging).catch(() => null);
    if (!head) throw new HttpError(404, 'The uploaded checkpoint is not in staging (upload it first)');
    const job = {id: randomUUID(), state: 'starting', stage: 'starting', detail: 'Starting a conversion sandbox', staging, ext: m[2],
      name: String(name || `checkpoint.${m[2]}`).slice(0, 200), bytes: head.size, meta, createdAt: new Date(now()).toISOString(), timings: {}};
    return save(job);
  }

  async function boot(job) {
    const t0 = now();
    try {
      const sandbox = await Sandbox.create({resources: {vcpus: 8}, timeout: SANDBOX_TIMEOUT_MS, persistent: false, tags: {purpose: "model-convert", job: job.id.slice(0, 8)}, ...sandboxOptions});
      job.sandboxId = sandbox.name;
      job.detail = 'Copying the checkpoint, tools and sample frames into the sandbox';
      await save(job);
      const got = await blob.get(job.staging, {access: 'private', useCache: false});
      if (!got?.stream) throw new Error('Staged checkpoint disappeared');
      const weights = await readAll(got.stream);
      job.source = {name: job.name, bytes: weights.size, sha256: weights.sha256, via: 'pth'};
      const frames = (await registry.listPathnames('parity/')).filter(f => /\.(png|jpe?g)$/i.test(f.pathname)).slice(0, 6);
      const frameFiles = await Promise.all(frames.map(async f => {
        const r = await blob.get(f.pathname, {access: 'private'});
        return {path: `${ROOT}/work/frames/${f.pathname.split('/').pop()}`, content: (await readAll(r.stream, 32 * 1024 * 1024)).bytes};
      }));
      const {PY_FILES} = await import('./py-assets.generated.js'); // written by web/build.mjs
      job.parityFrames = frames.map(f => f.pathname.split('/').pop());
      await sandbox.writeFiles([
        ...Object.entries(PY_FILES).map(([name, content]) => ({path: `${ROOT}/tools/${name}`, content})),
        ...frameFiles,
        {path: `${ROOT}/work/weights.${job.ext}`, content: weights.bytes},
      ]);
      job.timings.bootMs = now() - t0;
      Object.assign(job, {state: 'installing', stage: 'installing', detail: 'Installing PyTorch and the converter'});
      await save(job);
      const t1 = now();
      const install = await sandbox.runCommand({cmd: 'bash', args: ['-c', installScript(job.ext)]});
      const out = await install.stdout(), err = await install.stderr();
      if (install.exitCode !== 0) throw new Error(`Package install failed (exit ${install.exitCode}): ${(err || out).slice(-1500)}`);
      job.environment = (() => { try { return JSON.parse(out.trim().split('\n').at(-1)); } catch { return null; } })();
      job.checkpointRfdetrVersion = /rfdetr_version=(\S*)/.exec(out)?.[1] || null;
      job.timings.installMs = now() - t1;
      // Untrusted pickles are only opened from here on: cut the VM off the network first.
      await sandbox.updateNetworkPolicy('deny-all');
      const cmd = await sandbox.runCommand({cmd: `${ROOT}/venv/bin/python`, args: convertArgs(job, job.ext), cwd: ROOT, detached: true,
        env: {HF_HUB_OFFLINE: '1', TRANSFORMERS_OFFLINE: '1', YOLO_OFFLINE: '1', PYTHONUNBUFFERED: '1'}});
      job.cmdId = cmd.cmdId;
      job.convertStartedAt = now();
      Object.assign(job, {state: 'converting', stage: 'converting', detail: 'Exporting ONNX (network disabled)'});
      await save(job);
    } catch (error) { await fail(job, error); }
  }

  /** GET /job: report state; when the converter has finished, publish (caller passes waitUntil). */
  async function poll(id, {waitUntil = p => p} = {}) {
    const job = await load(id);
    if (TERMINAL.has(job.state)) return job;
    const age = now() - Date.parse(job.updatedAt);
    if (['starting', 'installing'].includes(job.state) && age > STALE_MS) return fail(job, `The sandbox stopped answering while ${job.state} (no progress for ${Math.round(age / 60000)} min)`);
    if (job.state === 'publishing') {
      if (age > STALE_MS) return fail(job, 'Publishing did not finish');
      return job;
    }
    if (job.state !== 'converting') return job;
    let sandbox, cmd;
    try { sandbox = await Sandbox.get({name: job.sandboxId, ...sandboxOptions}); cmd = await sandbox.getCommand(job.cmdId); }
    catch (error) { return fail(job, `Lost the conversion sandbox: ${error.message}`); }
    const progress = await sandbox.readFileToBuffer({path: `${ROOT}/work/progress.json`}).then(b => (b ? JSON.parse(b.toString()) : null)).catch(() => null);
    if (progress?.stage && progress.stage !== job.stage && !['done', 'failed'].includes(progress.stage)) { job.stage = progress.stage; job.detail = progress.stage === 'parity' ? 'PyTorch vs ONNX on sample frames' : job.detail; await save(job); }
    // The converter writes a terminal progress stage right before it exits; a fetched Command's exitCode can lag.
    if (cmd.exitCode == null && !['done', 'failed'].includes(progress?.stage)) return job;
    job.timings.convertMs = now() - (job.convertStartedAt || now());
    const resultBuf = await sandbox.readFileToBuffer({path: `${ROOT}/work/out/result.json`}).catch(() => null);
    const result = resultBuf ? JSON.parse(resultBuf.toString()) : null;
    if (!result) {
      const logs = await cmd.stderr?.().catch(() => '') || '';
      const out = await cmd.stdout?.().catch(() => '') || '';
      return fail(job, `Converter exited ${cmd.exitCode ?? '(unknown)'} without a result: ${String(logs || out).slice(-1500)}`);
    }
    const {trace, ...summary} = result;
    job.result = summary;
    if (!result.ok) return fail(job, result.error || 'Conversion failed', {parity: result.parity || null});
    Object.assign(job, {state: 'publishing', stage: 'publishing', detail: 'Parity passed · publishing the ONNX model', parity: result.parity, lease: now()});
    await save(job);
    waitUntil(publish(job, sandbox));
    return job;
  }

  async function publish(job, sandbox) {
    try {
      const t = now();
      const buf = await sandbox.readFileToBuffer({path: `${ROOT}/work/out/${job.result.onnx.file}`});
      if (!buf) throw new Error('Converted ONNX file is missing');
      const {bytes, sha256} = await readAll([buf]);
      if (sha256 !== job.result.onnx.sha256) throw new Error('ONNX bytes changed between conversion and publish (sha256 mismatch)');
      const r = job.result;
      const conversion = {family: r.family, classes: r.classes, conf: r.conf, numSelect: r.numSelect, input: r.input, architecture: r.architecture,
        rfdetrVersion: r.rfdetrVersion, checkpointRfdetrVersion: job.checkpointRfdetrVersion, classNamesSource: r.classNamesSource,
        checkpointGlobalStep: r.checkpointGlobalStep, environment: job.environment, seconds: r.seconds, parityFrames: job.parityFrames};
      const parity = {passed: r.parity.passed, summary: r.parity.summary, criteria: r.parity.criteria, synthetic: r.parity.synthetic,
        frames: r.parity.frames.map(({frame, torch, onnx, matched, unmatched, unmatchedBorderline, minBoxIou, minMaskIou, maxScoreDelta, rawMaxAbsDiff, lowConf, pixelAgreement, logitsMaxAbsDiff, onnxCounts, pass}) =>
          ({frame, torch, onnx, matched, unmatched, unmatchedBorderline, minBoxIou, minMaskIou, maxScoreDelta, rawMaxAbsDiff, lowConf, pixelAgreement, logitsMaxAbsDiff, onnxCounts, pass}))};
      const published = await publishOnnx({bytes, sha256, meta: {...job.meta, family: r.family}, source: job.source, conversion, parity, registry, blob});
      job.timings.publishMs = now() - t;
      Object.assign(job, {state: 'published', stage: 'published', detail: published.duplicate ? 'Already published (same ONNX bytes)' : 'Published', model: published.model,
        duplicate: published.duplicate, finishedAt: new Date(now()).toISOString()});
      await save(job);
      await cleanup(job);
    } catch (error) { await fail(job, error.status === 422 ? error : `Publish failed: ${error.message}`); }
  }

  return {create, boot, poll, publish, load};
}
