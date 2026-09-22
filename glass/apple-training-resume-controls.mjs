/** C15.3 — Persistent worker-resume controls (Studio-facing).
 *
 * Thin, honest composition over the landed resume admission
 * (apple-training.describeResume) and the persisted job registry
 * (apple-training persist/restore into job.json). It adds the UI-facing
 * surface the operator needs:
 *
 *   • resumable(runId) — list the terminal jobs that carry a verified,
 *     published checkpoint, i.e. the runs a resume can be re-offered for AFTER
 *     a server restart (restore() rebuilds them from disk on startup).
 *   • previewResume(id, {totalIterations}) — run the read-only resume ADMISSION
 *     dry run and pass its answer through verbatim, including the policy's
 *     stable refusal codes (ITERATION_CONFLICT, INCOMPATIBLE_BUILD,
 *     INCOMPATIBLE_DATASET for depth, FOREIGN_SOURCE, FOREIGN_CHECKPOINT for a
 *     CUDA .resume container, NATIVE_REFUSED, ...). It NEVER stages, launches,
 *     or relabels codes, and never presents this as full CUDA↔Mac continuation:
 *     every answer carries cudaCheckpointTransfer:false and
 *     fullTrainingParity:false. Actual launch/staging is C14, gated on the CUDA
 *     reference build.
 *
 * Stop→persist→restart→resume: stopping is the existing cancel() (native exit
 * 130 publishes a verified checkpoint); persistence and restart re-offer are
 * the existing job.json record layer; this module surfaces the re-offer.
 */

const terminal = status => ['cancelled', 'experimental-complete'].includes(status);

function resumableEntry(job) {
  const cp = job.artifacts?.checkpoint;
  return {
    id: job.id,
    runId: job.runId,
    status: job.status,
    completedIterations: Number.isInteger(job.progress?.iteration) ? job.progress.iteration : null,
    iterations: Number.isInteger(job.iterations) ? job.iterations : null,
    checkpoint: {sha256: cp.sha256, bytes: cp.bytes, url: cp.url, validation: cp.validation ?? null},
    // A resumable checkpoint download NEVER authorizes continuation on its own.
    resumeAuthorized: false,
    resumeOfferable: true,
    cudaCheckpointTransfer: false,
    fullTrainingParity: false
  };
}

/** @param appleTraining the object returned by createAppleTraining(...). */
export function createAppleResumeControls({appleTraining} = {}) {
  if (!appleTraining || typeof appleTraining.list !== 'function' || typeof appleTraining.describeResume !== 'function')
    throw Error('appleTraining with list() and describeResume() is required');

  /** Terminal jobs with a verified published checkpoint, newest first. */
  function resumable(runId) {
    return appleTraining.list(runId)
      .filter(j => terminal(j.status) && j.artifactVerified !== undefined && j.artifacts?.checkpoint?.verified === true)
      .map(resumableEntry);
  }

  /** Read-only resume admission for a single job. Refusals keep their stable
   * codes; the request-shape / 404 / 409 rejections propagate from the service. */
  async function previewResume(id, request) {
    const admission = await appleTraining.describeResume(id, request);
    // Defensive: never let this path advertise CUDA transfer or full parity.
    return {...admission, cudaCheckpointTransfer: false, fullTrainingParity: false, productionTraining: false, launchGatedOn: 'C14-cuda-reference-build'};
  }

  return {resumable, previewResume};
}
