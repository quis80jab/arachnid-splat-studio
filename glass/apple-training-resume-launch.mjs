/** Pure helpers for the Studio resume LAUNCH transaction. No filesystem,
 * process, lease or GPU access here: the job service (apple-training.mjs)
 * owns the lease, the stager, the spawn and publication. Every input is
 * server-internal (an in-process policy plan, native reports read by the
 * service, registry state). Nothing here accepts an HTTP body. */
import path from 'node:path';
import {isDeepStrictEqual as equal} from 'node:util';

export const APPLE_RESUME_RECORD_SCHEMA = 'apple-resume-record-v1';
const IDENTITY_KEYS = ['parentRecordSha256','checkpointSha256','datasetId','sourceIdentity','seedSha256','buildIdentity','binarySha256','runtimeIdentity','recipeSha256','rngStateSha256'];
const hashOK = x => typeof x === 'string' && /^[a-f0-9]{64}$/.test(x);
const jobOK = x => typeof x === 'string' && /^apple-[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/.test(x);
const object = x => x !== null && typeof x === 'object' && !Array.isArray(x);
const uint = (n, max = Number.MAX_SAFE_INTEGER) => Number.isSafeInteger(n) && n >= 0 && n <= max;
const abs = p => typeof p === 'string' && path.posix.isAbsolute(p) && path.posix.normalize(p) === p && p !== '/';
export class AppleResumeLaunchError extends Error {
  constructor(code, message) { super(message); this.name = 'AppleResumeLaunchError'; this.code = code; this.statusCode = 422; }
}
const reject = (code, message) => { throw new AppleResumeLaunchError(code, message); };
const need = (ok, code, message) => { if (!ok) reject(code, message); };

/** Continuation counters of a validated LFVKCP01 metadata object (from
 * inspectAppleCheckpointMetadata). Used to check that a resumed run's native
 * report continues from this state rather than restarting accounting. */
export function continuationState(metadata) {
  const s = metadata?.schedule_state, scene = metadata?.scene;
  need(object(s) && object(scene) && uint(metadata.iteration) && uint(scene.count) && scene.count > 0 && uint(s.initial_gaussians) && s.initial_gaussians > 0 && uint(s.refinement_windows) && uint(s.total_split) && uint(s.total_pruned) && uint(s.topology_changes) && Array.isArray(s.topology_events), 'CORRUPT_STATE', 'Checkpoint metadata lacks continuation counters');
  need(s.initial_gaussians + s.total_split - s.total_pruned === scene.count, 'CORRUPT_STATE', 'Checkpoint topology totals disagree with its scene count');
  return Object.freeze({iteration: metadata.iteration, sceneCount: scene.count, initialGaussians: s.initial_gaussians, refinementWindows: s.refinement_windows,
    totalSplit: s.total_split, totalPruned: s.total_pruned, topologyChanges: s.topology_changes, strategy: s.recipe?.strategy});
}

/** Group every plan original under exactly one registered canonical root, for
 * createAppleResumeStager's originalScopes. Roots: the parent job directory,
 * the approved source dataset root, and the build root (executable plus the
 * policy's single shader root; merged when they coincide). A file outside all
 * roots, or under none unambiguously, refuses: the stager must never derive a
 * scope from a plan path. */
export function appleResumeScopes(plan, {jobDir, sourceRoot, buildRoot, runtimeRoot}) {
  need(object(plan) && Array.isArray(plan.originalFiles) && plan.originalFiles.length > 0 && [jobDir, sourceRoot, buildRoot, runtimeRoot].every(abs), 'INVALID_SCOPE', 'Plan originals and absolute scope roots are required');
  need(jobDir === `${plan.directory.slice(0, plan.directory.lastIndexOf('/'))}/${plan.parentId}`, 'INVALID_SCOPE', 'Job scope must be the parent job directory');
  // Longest matching root wins so nested roots (allowed by the stager when
  // their files are disjoint) register each file exactly once.
  const roots = [...new Set([jobDir, sourceRoot, buildRoot, runtimeRoot])].sort((a, b) => b.length - a.length);
  const scopes = new Map(roots.map(r => [r, []]));
  for (const p of plan.originalFiles) {
    const root = roots.find(r => typeof p?.path === 'string' && p.path.startsWith(r + '/'));
    need(root, 'INVALID_SCOPE', `Plan original outside every registered scope: ${p?.path}`);
    const relative = p.path.slice(root.length + 1);
    need(!scopes.get(root).includes(relative), 'INVALID_SCOPE', 'Duplicate plan original');
    scopes.get(root).push(relative);
  }
  return Object.freeze([...scopes].filter(([, files]) => files.length).map(([root, files]) => Object.freeze({root, files: Object.freeze(files)})));
}

/** The persisted linkage of a resumed job. Identities come from the
 * in-process plan; the inspection request hash and staged proofs from the
 * service. This record is provenance for restoration/description, never
 * launch authority (a persisted plan is refused by the policy). */
export function appleResumeRecord(plan, {inspectionRequestSha256, stagedFiles}) {
  need(object(plan) && plan.schema === 'apple-resume-plan-v1' && jobOK(plan.parentId) && jobOK(plan.id) && uint(plan.completedIterations) && uint(plan.totalIterations, 1000) && plan.totalIterations > plan.completedIterations && object(plan.identities) && IDENTITY_KEYS.every(k => hashOK(plan.identities[k])) && hashOK(inspectionRequestSha256) && Array.isArray(stagedFiles) && stagedFiles.length === plan.copies.length, 'INVALID_PLAN', 'Resume record requires a complete in-process plan, inspection request hash and staged proofs');
  return Object.freeze({schema: APPLE_RESUME_RECORD_SCHEMA, parentId: plan.parentId, resumedFromIteration: plan.completedIterations, totalIterations: plan.totalIterations,
    identities: Object.freeze(Object.fromEntries(IDENTITY_KEYS.map(k => [k, plan.identities[k]]))), inspectionRequestSha256,
    stagedFiles: Object.freeze(stagedFiles.map(p => Object.freeze({path: p.path, bytes: p.bytes, sha256: p.sha256}))),
    invocation: Object.freeze({file: plan.invocation.file, args: Object.freeze([...plan.invocation.args]), cwd: plan.invocation.cwd, shell: false}),
    experimental: true, cudaCheckpointTransfer: false, productionTraining: false, fullTrainingParity: false, resumeAuthorized: false, nativeStateValidated: false});
}

/** Restoration-time shape check of a persisted resume record against the
 * restored job fields. Returns a plain copy containing only known fields. */
export function validateAppleResumeRecord(record, {id, iterations, parentId, resumedFromIteration, jobsRoot}) {
  need(object(record) && record.schema === APPLE_RESUME_RECORD_SCHEMA && jobOK(parentId) && parentId !== id && record.parentId === parentId && uint(resumedFromIteration) && record.resumedFromIteration === resumedFromIteration && record.totalIterations === iterations && resumedFromIteration < iterations, 'INVALID_RECORD', 'Resumed job linkage differs from its record');
  need(object(record.identities) && equal(Object.keys(record.identities).sort(), [...IDENTITY_KEYS].sort()) && IDENTITY_KEYS.every(k => hashOK(record.identities[k])) && hashOK(record.inspectionRequestSha256), 'INVALID_RECORD', 'Resume record identities are incomplete');
  const dir = `${jobsRoot}/${id}`;
  need(Array.isArray(record.stagedFiles) && record.stagedFiles.length > 0 && record.stagedFiles.length <= 772 && record.stagedFiles.every(p => object(p) && typeof p.path === 'string' && p.path.startsWith(dir + '/') && uint(p.bytes) && p.bytes > 0 && hashOK(p.sha256)), 'INVALID_RECORD', 'Resume record staged inventory is invalid');
  const i = record.invocation;
  need(object(i) && abs(i.file) && Array.isArray(i.args) && i.args.every(a => typeof a === 'string') && i.cwd === dir && i.shell === false && i.args.includes('--resume') && i.args[i.args.indexOf('--resume') + 1] === `${dir}/resume-input/state.lfapple` && i.args[i.args.indexOf('--iterations') + 1] === String(iterations) && !i.args.includes('--seed-ply'), 'INVALID_RECORD', 'Resume record invocation is not a same-directory --resume launch');
  for (const flag of ['experimental','cudaCheckpointTransfer','productionTraining','fullTrainingParity','resumeAuthorized','nativeStateValidated']) need(record[flag] === (flag === 'experimental'), 'INVALID_RECORD', `Resume record flag ${flag} is not the honest value`);
  return {schema: record.schema, parentId: record.parentId, resumedFromIteration: record.resumedFromIteration, totalIterations: record.totalIterations, identities: {...record.identities}, inspectionRequestSha256: record.inspectionRequestSha256,
    stagedFiles: record.stagedFiles.map(p => ({path: p.path, bytes: p.bytes, sha256: p.sha256})), invocation: {file: i.file, args: [...i.args], cwd: i.cwd, shell: false},
    experimental: true, cudaCheckpointTransfer: false, productionTraining: false, fullTrainingParity: false, resumeAuthorized: false, nativeStateValidated: false};
}

/** Verify a completed native report of a RESUMED run against the plan and
 * the parent checkpoint's continuation state. Strategy/loss/refinement knob
 * checks stay in the service's verifyCounts; this adds the resume-specific
 * facts: the run reached exactly the requested total, used the staged
 * dataset and same build, and its topology accounting continues from the
 * checkpoint (fixed-count: unchanged count; gradient-refine: monotone totals
 * whose deltas explain the final count). */
export function verifyResumedReport(plan, report, state, finalGaussians) {
  need(object(plan) && object(report) && object(state) && uint(finalGaussians) && finalGaussians > 0, 'INVALID_REPORT', 'Resumed report verification needs the plan, report, checkpoint state and final count');
  need(report.status === 'experimental-complete' && report.artifactVerified === true && report.fullParity === false, 'INVALID_REPORT', 'Resumed report is not a verified experimental completion');
  need(report.iteration === plan.totalIterations && plan.totalIterations > state.iteration && plan.completedIterations === state.iteration, 'INVALID_REPORT', 'Resumed report iteration differs from the requested absolute total');
  need(report.buildIdentity === plan.identities.buildIdentity && report.datasetId === plan.identities.datasetId, 'INVALID_REPORT', 'Resumed report build/dataset identity differs from the plan');
  need(report.initialGaussians === state.initialGaussians && report.strategy === state.strategy, 'INVALID_REPORT', 'Resumed report restarted its initial count or strategy instead of continuing');
  if (state.strategy === 'fixed-count') need(finalGaussians === state.sceneCount && report.gaussians === state.sceneCount, 'INVALID_REPORT', 'Fixed-count resume changed the Gaussian count');
  else {
    need(['refinementWindows','totalSplit','totalPruned','topologyChanges'].every(k => uint(report[k])) && report.refinementWindows >= state.refinementWindows && report.totalSplit >= state.totalSplit && report.totalPruned >= state.totalPruned && report.topologyChanges >= state.topologyChanges && report.topologyChanges - state.topologyChanges <= report.refinementWindows - state.refinementWindows, 'INVALID_REPORT', 'Gradient-refine resume did not continue the checkpoint topology totals');
    need(state.sceneCount + (report.totalSplit - state.totalSplit) - (report.totalPruned - state.totalPruned) === finalGaussians && report.gaussians === finalGaussians, 'INVALID_REPORT', 'Gradient-refine resume count is not explained by its continued split/prune totals');
  }
  return Object.freeze({resumedFromIteration: state.iteration, completedIterations: report.iteration, gaussiansAtCheckpoint: state.sceneCount, finalGaussians});
}

/** HTTP adapter for the two resume routes. Mounted by server.mjs with its own
 * body/json helpers; returns false when the request is not a resume route.
 *   GET  /api/lichtfeld/apple/jobs/<id>/resume-admission?totalIterations=N  (dry run, 200)
 *   POST /api/lichtfeld/apple/jobs/<id>/resume  body exactly {totalIterations} (202)
 * Bodies are capped at 4 KB; errors propagate to the server's shared mapping. */
export async function handleAppleResumeRoute({req, res, url, body, json, appleTraining}) {
  const admission = /^\/api\/lichtfeld\/apple\/jobs\/([^/]+)\/resume-admission$/.exec(url.pathname), launch = /^\/api\/lichtfeld\/apple\/jobs\/([^/]+)\/resume$/.exec(url.pathname);
  if (admission && req.method === 'GET') {
    const raw = url.searchParams.get('totalIterations');
    const totalIterations = /^[1-9][0-9]{0,3}$/.test(raw ?? '') ? Number(raw) : raw;
    json(res, 200, await appleTraining.describeResume(admission[1], {totalIterations}));
    return true;
  }
  if (launch && req.method === 'POST') {
    if (req.headers['sec-fetch-site'] === 'cross-site' || !/^application\/json(?:;|$)/i.test(req.headers['content-type'] || '')) { json(res, 403, {error: 'Resume local training from this Studio window'}); return true; }
    json(res, 202, await appleTraining.resume(launch[1], await body(req, 4096)));
    return true;
  }
  return false;
}
