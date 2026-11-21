// Monocular depth model registry for the Depth Anything node and Depth Enhance.
// Single source: tools/depth_model_profiles.json (also read by tools/depth_models.py).
//
// - Pins: every profile names a Hugging Face commit and the checkpoint sha256; the Python
//   producers refuse a checkpoint whose bytes differ, and validateDepthPrediction refuses a
//   report whose provenance differs from the profile.
// - Research-only: Depth Pro 2 (Apple ML Research Model license) is never a default, never
//   chosen as a fallback, needs the workspace's explicit acknowledgement before it runs, and
//   everything it produces carries license = RESEARCH_LICENSE.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
export const PROFILES_FILE = path.join(ROOT, 'tools', 'depth_model_profiles.json');
const registry = JSON.parse(fs.readFileSync(PROFILES_FILE, 'utf8'));
if (registry.schema !== 'arachnid.depth-model-profiles/v1') throw Error('Unknown depth model profile registry');

export const RESEARCH_LICENSE = 'apple-amlr-research-only';
export const RESEARCH_NOTICE = registry.researchOnlyNotice;
export const DEFAULT_DEPTH_MODEL = 'da3-small';
const deepFreeze = o => { for (const v of Object.values(o)) if (v && typeof v === 'object') deepFreeze(v); return Object.freeze(o); };

export const DEPTH_MODELS = Object.freeze(Object.entries(registry.profiles).map(([id, p]) => Object.freeze({
  id, name: p.name, family: p.family, params: p.params,
  representation: p.metric ? 'metric-depth' : 'relative-depth', metric: !!p.metric,
  researchOnly: !!p.researchOnly, license: p.provenance.license,
  ...(p.researchOnly ? {notice: RESEARCH_NOTICE} : {})})));
// Reviewed producer/checkpoint identity, not an arbitrary name supplied by a tool. Every key
// here must equal the producer report's key of the same name.
export const DEPTH_MODEL_PROFILES = deepFreeze(Object.fromEntries(Object.entries(registry.profiles).map(([id, p]) => [id, {...p.provenance}])));
export const FOCAL_ESTIMATORS = deepFreeze(structuredClone(registry.focalEstimators));
export const METRIC_CONVERSIONS = deepFreeze(Object.fromEntries(Object.entries(registry.profiles).filter(([, p]) => p.metricConversion).map(([id, p]) => [id, p.metricConversion])));
if (DEPTH_MODELS.find(m => m.id === DEFAULT_DEPTH_MODEL)?.researchOnly !== false) throw Error('The default depth model must not be research-only');

export const depthModel = id => DEPTH_MODELS.find(m => m.id === id) || null;
export const isMetricDepthModel = id => !!depthModel(id)?.metric;
export const isResearchOnlyModel = id => !!depthModel(id)?.researchOnly;
export const depthModelLicense = id => depthModel(id)?.license ?? null;
// Fields every output of this model carries (catalog items, MCAP metadata, dataset/run provenance).
export function depthLicenseFields(id) {
  const m = depthModel(id);
  if (!m) return {};
  return {license: m.license, ...(m.researchOnly ? {researchOnly: true, licenseNotice: RESEARCH_NOTICE} : {})};
}
export function requireDepthModel(id) {
  const m = depthModel(id);
  if (!m) throw Object.assign(Error(`Unsupported depth model ${JSON.stringify(id)}; choose one of ${DEPTH_MODELS.map(x => x.id).join(', ')}`), {status: 400});
  return m;
}

// ---- research-use acknowledgement, remembered per workspace ----
const ACK_FILE = 'research-acknowledgements.json';
export function createResearchAckStore(workDir) {
  const file = path.join(workDir, ACK_FILE);
  const read = () => { try { const v = JSON.parse(fs.readFileSync(file, 'utf8')); return v && typeof v === 'object' ? v : {}; } catch { return {}; } };
  return {
    file,
    get(license = RESEARCH_LICENSE) { const v = read()[license]; return v && v.acknowledged === true ? v : null; },
    acknowledge({license = RESEARCH_LICENSE, notice} = {}) {
      if (license !== RESEARCH_LICENSE) throw Object.assign(Error('Unknown research licence'), {status: 400});
      if (notice !== RESEARCH_NOTICE) throw Object.assign(Error('The acknowledgement must quote the licence notice shown to the user'), {status: 400});
      const all = read(), entry = {acknowledged: true, license, notice, at: new Date().toISOString(),
        models: DEPTH_MODELS.filter(m => m.license === license).map(m => m.id)};
      all[license] = entry;
      fs.mkdirSync(workDir, {recursive: true});
      fs.writeFileSync(file + '.tmp', JSON.stringify(all, null, 2) + '\n'); fs.renameSync(file + '.tmp', file);
      return entry;
    },
    // Throws 428 when a research-only model is requested before the workspace acknowledged it.
    require(modelId) {
      const m = requireDepthModel(modelId);
      if (!m.researchOnly) return null;
      const ack = this.get(m.license);
      if (!ack) throw Object.assign(Error(`${m.name} is ${RESEARCH_NOTICE}. Acknowledge research-only use for this workspace before running it.`), {status: 428, code: 'RESEARCH_ACK_REQUIRED', license: m.license, notice: RESEARCH_NOTICE});
      return ack;
    }};
}

// ---- producer command (Depth Enhance / depth studies) ----
export function depthProducerCommand({model, imagesDir, outDir, maxFrames = 0, cameraJson = null, ordered = false, acknowledged = false, env = process.env}) {
  const m = requireDepthModel(model);
  if (m.researchOnly && !acknowledged) throw Object.assign(Error(`${m.name} is ${RESEARCH_NOTICE}; acknowledgement required`), {status: 428, code: 'RESEARCH_ACK_REQUIRED'});
  if (m.metric && m.family === 'da3' && !cameraJson) throw Error(`${m.name} produces metric depth only with the recording's CameraInfo; this colour topic has none`);
  if (m.family === 'depthpro2') {
    return {python: env.SPLAT_STUDIO_DEPTH_PRO2_PYTHON || path.join(os.homedir(), '.venvs', 'depthpro2', 'bin', 'python'),
      args: [path.join(ROOT, 'tools', 'depth_pro2_export.py'), '--images', imagesDir, '--out', outDir, '--model', model,
        '--acknowledge-research-only', '--max-frames', String(maxFrames), ...(cameraJson ? ['--camera-json', cameraJson] : []),
        // Frames in time order (Depth Enhance coverage): temporally consistent infer_video windows.
        ...(ordered ? ['--video'] : [])]};
  }
  return {python: env.SPLAT_STUDIO_DEPTH_ANYTHING_PYTHON || path.join(os.homedir(), '.venvs', 'depth-anything', 'bin', 'python'),
    args: [path.join(ROOT, 'tools', 'depth_anything_export.py'), '--images', imagesDir, '--out', outDir, '--model', model,
      '--max-frames', String(maxFrames), ...(cameraJson ? ['--camera-json', cameraJson] : [])]};
}

// ---- licence propagation into datasets and the splat runs trained on them ----
const DATASET_LICENSE_FILE = 'depth-license.json';
// The most restrictive licence among the catalog items a dataset was built from (research-only wins).
export function datasetLicenseFor(items) {
  const research = (items || []).filter(i => i && (i.license === RESEARCH_LICENSE || i.researchOnly === true));
  if (!research.length) return null;
  return {license: RESEARCH_LICENSE, researchOnly: true, licenseNotice: RESEARCH_NOTICE,
    licenseSources: research.map(i => ({id: i.id, depthModel: i.depthModel ?? null}))};
}
export function writeDatasetLicense(dir, license) {
  if (!license) return null;
  fs.mkdirSync(dir, {recursive: true});
  fs.writeFileSync(path.join(dir, DATASET_LICENSE_FILE), JSON.stringify(license, null, 2) + '\n');
  return license;
}
export function readDatasetLicense(dir) {
  try {
    const v = JSON.parse(fs.readFileSync(path.join(dir, DATASET_LICENSE_FILE), 'utf8'));
    return v && v.license === RESEARCH_LICENSE ? {license: v.license, researchOnly: true, licenseNotice: v.licenseNotice || RESEARCH_NOTICE, licenseSources: v.licenseSources || []} : null;
  } catch { return null; }
}

// Model-node runtime for a built-in depth profile: interpreter, and whether CameraInfo is required.
export function depthNodeRuntime(id, env = process.env) {
  const m = requireDepthModel(id);
  return {id, name: m.name, metric: m.metric, researchOnly: m.researchOnly, family: m.family,
    // DA3-Metric needs the recorded focal; Depth Pro 2 falls back to its pinned focal estimator.
    requiresCamera: m.metric && m.family === 'da3',
    python: m.family === 'depthpro2'
      ? env.SPLAT_STUDIO_DEPTH_PRO2_PYTHON || path.join(os.homedir(), '.venvs', 'depthpro2', 'bin', 'python')
      : env.SPLAT_STUDIO_DEPTH_ANYTHING_PYTHON || path.join(os.homedir(), '.venvs', 'depth-anything', 'bin', 'python')};
}
