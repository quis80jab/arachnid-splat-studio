/** Read-only Apple resume ADMISSION DRY RUN. Server-internal only.
 *
 * Assembles the policy's trusted snapshot from the job registry, real bounded
 * IO over the job directory, a fresh source/runtime observation, a fresh
 * capability probe and one CPU-only native inspection, then asks the unchanged
 * pure policy (prepareAppleResumePlan) whether this job could resume. It never
 * stages, copies, spawns training, creates a job record, takes a launch lease
 * or flips any capability flag. Its answer is a description, not authority:
 * every result carries resumeAuthorized:false and readyToLaunch:false, and the
 * issued plan is discarded here (a later launch must build its own plan in
 * process). Legacy jobs without original budget/runtime/source evidence refuse
 * with the policy's stable codes; nothing is inferred or back-filled.
 */
import path from 'node:path';
import {randomUUID} from 'node:crypto';
import {createAppleResumeIO} from './apple-training-resume-io.mjs';
import {createAppleResumeInspector} from './apple-training-resume-inspector.mjs';
import {AppleResumeError, appleResumeInventoryIdentity, inspectAppleCheckpointMetadata, prepareAppleResumePlan} from './apple-training-resume.mjs';
import {continuationState} from './apple-training-resume-launch.mjs';

export const APPLE_RESUME_ADMISSION_SCHEMA = 'apple-resume-admission-v1';
const SHADER_ROOTS = ['renderer', 'training'];
const object = x => x !== null && typeof x === 'object' && !Array.isArray(x);
const hashOK = x => typeof x === 'string' && /^[a-f0-9]{64}$/.test(x);
const abs = p => typeof p === 'string' && path.posix.isAbsolute(p) && path.posix.normalize(p) === p && p !== '/';
const identityOK = x => object(x) && Number.isSafeInteger(x.bytes) && x.bytes > 0 && hashOK(x.sha256);
const reject = (code, message) => { throw new AppleResumeError(code, message); };
const need = (ok, code, message) => { if (!ok) reject(code, message); };
const described = e => e && typeof e.code === 'string' && ['AppleResumeError', 'AppleResumeIOError', 'AppleResumeInspectorError'].includes(e.name);

/** Longest common directory of absolute paths; refuses '/' as a root. */
function commonRoot(paths) {
  need(paths.length > 0 && paths.every(abs), 'INCOMPATIBLE_BUILD', 'Runtime roots must be absolute normalized directories');
  const parts = paths.map(p => p.split('/').filter(Boolean));
  const common = [];
  for (let i = 0; i < parts[0].length; i++) {
    if (parts.every(p => p[i] === parts[0][i])) common.push(parts[0][i]); else break;
  }
  const root = '/' + common.join('/');
  need(abs(root), 'INCOMPATIBLE_BUILD', 'Runtime executable and shader roots share no usable common root');
  return root;
}
/** Policy-shaped single-root identity over the declared SHADER inventories of
 * an apple-training-runtime-v1 record. The executable is bound separately by
 * the policy (build.file versus parent.binarySha256); startup libraries are a
 * separate composite observation compared through record.identity. */
export function runtimeSingleRoot(record) {
  need(object(record) && record.schema === 'apple-training-runtime-v1' && Array.isArray(record.inventories), 'INCOMPATIBLE_BUILD', 'Runtime provenance record is not apple-training-runtime-v1');
  const inventories = record.inventories.filter(i => SHADER_ROOTS.includes(i?.key));
  need(inventories.length === SHADER_ROOTS.length && inventories.every(i => abs(i.root) && Array.isArray(i.files) && i.files.length > 0), 'INCOMPATIBLE_BUILD', 'Runtime record lacks renderer/training shader inventories');
  const root = commonRoot(inventories.map(i => i.root));
  const files = inventories.flatMap(i => i.files);
  need(files.length <= 256 && files.every(f => typeof f?.path === 'string' && f.path.startsWith(root + '/')), 'INCOMPATIBLE_BUILD', 'Runtime inventory escapes its common root or exceeds 256 files');
  return Object.freeze({root, files: Object.freeze(files.map(f => ({...f}))), identity: appleResumeInventoryIdentity(root, files)});
}

/**
 * trusted: server-internal inputs (never an HTTP body):
 *   jobsRoot, job {id, dir, state (registry view), progress}, budgetMiB?,
 *   binary (absolute real executable path), binaryIdentity {bytes,sha256},
 *   manifestIdentity {bytes,sha256} of prepared/dataset.json,
 *   capabilities (fresh probe JSON), runtime (fresh apple-training-runtime-v1
 *   record or null), approvedSource {root, seed:{bytes,sha256,gaussians}} from
 *   the history registry, captureSource (captureAppleTrainingSource),
 *   scratchRoot, spawnImpl, killGroup, signal.
 * request: {parentId, totalIterations}. Returns an admission description.
 */
export async function describeAppleResumeAdmission(trusted, request) {
  return (await admitAppleResume(trusted, request)).description;
}

/** Service-internal admission: the same assembly, but the issued plan, the
 * inspection evidence and the checkpoint continuation state are RETAINED for
 * an in-process launch by the job service. `plan` is null on refusal. The
 * description is byte-identical to the dry run's; retaining the plan grants no
 * authority by itself (staging under a held lease still consumes it). */
export async function admitAppleResume(trusted, request) {
  const {jobsRoot, job, budgetMiB, binary, binaryIdentity, manifestIdentity, capabilities, runtime, approvedSource, captureSource, scratchRoot, spawnImpl, killGroup, signal} = trusted ?? {};
  need(abs(jobsRoot) && object(job) && typeof job.id === 'string' && job.dir === `${jobsRoot}/${job.id}` && object(job.state) && abs(binary) && identityOK(binaryIdentity) && identityOK(manifestIdentity) && object(capabilities) && typeof captureSource === 'function' && abs(scratchRoot), 'INVALID_REQUEST', 'Trusted admission inputs are incomplete');
  need(object(request) && request.parentId === job.id, 'INVALID_REQUEST', 'Admission request must name the described job');
  const s = job.state, dir = job.dir;
  const base = {schema: APPLE_RESUME_ADMISSION_SCHEMA, dryRun: true, parentId: job.id, runId: s.runId, status: s.status, totalIterations: request.totalIterations,
    resumeAuthorized: false, readyToLaunch: false, staged: false, launched: false, experimental: true, cudaCheckpointTransfer: false, productionTraining: false, fullTrainingParity: false};
  try {
    need(['cancelled', 'experimental-complete'].includes(s.status), 'NONTERMINAL_JOB', 'Only verified cancelled or completed jobs can be described for resume');
    need(s.artifacts?.checkpoint?.verified === true && identityOK(s.artifacts.checkpoint), 'CHECKPOINT_PROOF_MISSING', 'Parent has no published checkpoint proof');
    const files = {
      record: {relative: 'job.json', maxBytes: 16 * 1024 ** 2},
      report: {relative: 'output/report.json', maxBytes: 16 * 1024 ** 2},
      seed: {relative: 'seed.ply'},
      checkpoint: {relative: 'output/state.lfapple', expected: {bytes: s.artifacts.checkpoint.bytes, sha256: s.artifacts.checkpoint.sha256}},
      manifest: {relative: 'prepared/dataset.json', maxBytes: 16 * 1024 ** 2, expected: {...manifestIdentity}}};
    if (s.status === 'experimental-complete') {
      files.trainedPLY = {relative: 'output/trained.ply'};
      if (s.artifacts.trainedPLY?.verified === true && identityOK(s.artifacts.trainedPLY)) files.trainedPLY.expected = {bytes: s.artifacts.trainedPLY.bytes, sha256: s.artifacts.trainedPLY.sha256};
    }
    if (s.sourceProvenance) files.sourceProvenance = {relative: 'source-provenance.json', maxBytes: 16 * 1024 ** 2, expected: {bytes: s.sourceProvenance.bytes, sha256: s.sourceProvenance.sha256}};
    if (s.runtimeProvenance) files.runtimeProvenance = {relative: 'runtime-provenance.json', maxBytes: 16 * 1024 ** 2, expected: {bytes: s.runtimeProvenance.bytes, sha256: s.runtimeProvenance.sha256}};
    if (s.depthSource) {
      need(typeof s.depthSource.path === 'string' && path.posix.dirname(s.depthSource.path) === `${dir}/sensor-depth`, 'FOREIGN_SOURCE', 'Persisted depth manifest is not owned by this job');
      files.depthManifest = {relative: `sensor-depth/${path.posix.basename(s.depthSource.path)}`, maxBytes: 16 * 1024 ** 2, expected: {bytes: s.depthSource.bytes, sha256: s.depthSource.sha256}};
    }
    const io = await createAppleResumeIO({root: dir, files, directories: {}});
    const opts = signal ? {signal} : {};
    const record = await io.readJSON('record', opts), j = record.value.job;
    // Bind the on-disk record to the live registry before treating it as authority.
    need(record.value.schemaVersion === 1 && object(j) && j.id === s.id && j.runId === s.runId && j.status === s.status && j.iterations === s.iterations && j.exitCode === s.exitCode && j.artifacts?.checkpoint?.sha256 === s.artifacts.checkpoint.sha256, 'STALE_JOB', 'Persisted job record differs from the live registry');
    const report = await io.readJSON('report', opts);
    const seed = await io.hashFile('seed', opts);
    const trainedPLY = files.trainedPLY ? await io.hashFile('trainedPLY', opts) : undefined;
    const depthManifest = files.depthManifest ? await io.readJSON('depthManifest', opts) : undefined;
    // Original observations: historical evidence bound by the registry's hashes.
    let sourceRecord = null, runtimeRecord = null;
    if (files.sourceProvenance) { const r = await io.readJSON('sourceProvenance', opts); need(r.value.schema === 'apple-training-source-v1' && r.value.identity === s.sourceProvenance.identity, 'FOREIGN_SOURCE', 'Original source record identity differs from the registry'); sourceRecord = r.value; }
    if (files.runtimeProvenance) { const r = await io.readJSON('runtimeProvenance', opts); need(r.value.schema === 'apple-training-runtime-v1' && r.value.identity === s.runtimeProvenance.identity, 'INCOMPATIBLE_BUILD', 'Original runtime record identity differs from the registry'); runtimeRecord = r.value; }
    // The fresh runtime must equal the original composite observation
    // (executable, shaders and startup libraries) before its single-root view is used.
    const build = {file: undefined, capabilities: structuredClone(capabilities), runtimeRoot: undefined, runtimeFiles: undefined};
    let parentRuntimeIdentity, parentBinarySha256;
    if (runtimeRecord && runtime) {
      need(runtime.schema === 'apple-training-runtime-v1' && runtime.identity === runtimeRecord.identity, 'INCOMPATIBLE_BUILD', 'Current executable, shaders or startup libraries differ from the original observation');
      const fresh = runtimeSingleRoot(runtime), original = runtimeSingleRoot(runtimeRecord);
      build.runtimeRoot = fresh.root; build.runtimeFiles = fresh.files; parentRuntimeIdentity = original.identity;
      parentBinarySha256 = runtimeRecord.inventories.find(i => i?.key === 'executable')?.files?.find(f => f.path === binary)?.sha256;
    }
    // Fresh source observation versus the original identity; authorized only if
    // the history registry still approves this run for the same dataset root.
    let source = {authorized: false};
    if (sourceRecord) {
      const fresh = (await captureSource({root: sourceRecord.root, runId: s.runId, signal})).record;
      source = {authorized: approvedSource?.root === sourceRecord.root, runId: s.runId, root: sourceRecord.root, identity: fresh.identity, files: [...fresh.files],
        seed: approvedSource ? {verified: true, bytes: approvedSource.seed.bytes, sha256: approvedSource.seed.sha256, gaussians: approvedSource.seed.gaussians} : undefined};
    }
    // One CPU-only native inspection, bound to the exact bytes just read.
    const inspector = await createAppleResumeInspector({
      binary: {root: path.posix.dirname(binary), file: {relative: path.posix.basename(binary), expected: {...binaryIdentity}}},
      inputs: {root: dir, checkpoint: {relative: 'output/state.lfapple', expected: {bytes: s.artifacts.checkpoint.bytes, sha256: s.artifacts.checkpoint.sha256}}, dataset: {relative: 'prepared/dataset.json', expected: {...manifestIdentity}}},
      capabilities, scratchRoot, ...(spawnImpl ? {spawnImpl} : {}), ...(killGroup ? {killGroup} : {})});
    const inspection = await inspector.inspect(opts);
    build.file = inspection.binary;
    const destinationId = 'apple-' + randomUUID();
    const rootIO = await createAppleResumeIO({root: jobsRoot, files: {unused: {relative: 'never-read'}}, directories: {candidate: destinationId}});
    const absent = await rootIO.checkAbsent('candidate', opts);
    const snapshot = {
      parent: {id: job.id, jobsRoot, authorized: true, quiescent: true, recordSha256: record.sha256, record, report, seed, trainedPLY, depthManifest,
        binarySha256: parentBinarySha256, runtimeIdentity: parentRuntimeIdentity, sourceIdentity: sourceRecord?.identity, budgetMiB},
      checkpoint: {file: inspection.checkpoint.file, header: inspection.checkpoint.header, metadataBytes: inspection.checkpoint.metadataBytes},
      prepared: {manifest: inspection.prepared.manifest, files: [...inspection.prepared.files]},
      source, build, destination: {jobsRoot, rootCanonical: jobsRoot, id: destinationId, absent: absent.absent === true},
      nativeInspection: inspection.nativeInspection};
    const plan = prepareAppleResumePlan(snapshot, {parentId: job.id, totalIterations: request.totalIterations});
    const checkpointState = continuationState(inspectAppleCheckpointMetadata({header: snapshot.checkpoint.header, metadataBytes: snapshot.checkpoint.metadataBytes, fileBytes: snapshot.checkpoint.file.bytes}).metadata);
    // The public description never carries the plan; the dry run discards it.
    const description = Object.freeze({...base, eligible: true, code: null, reason: null, completedIterations: plan.completedIterations, remainingIterations: plan.remainingIterations,
      recipe: {loss: plan.recipe.loss, strategy: plan.recipe.strategy, depthWeight: plan.recipe.depth_weight, ssimWeight: plan.recipe.ssim_weight},
      identities: {...plan.identities}, nativeInspection: {complete: true, gpuInitialized: false, requestSha256: inspection.requestSha256}});
    return Object.freeze({description, plan, checkpointState, inspectionRequestSha256: inspection.requestSha256, sourceRoot: sourceRecord?.root ?? null, runtimeRoot: build.runtimeRoot ?? null});
  } catch (e) {
    if (!described(e)) throw e;
    return Object.freeze({description: Object.freeze({...base, eligible: false, code: e.code, reason: e.message}), plan: null, checkpointState: null, inspectionRequestSha256: null, sourceRoot: null, runtimeRoot: null});
  }
}
