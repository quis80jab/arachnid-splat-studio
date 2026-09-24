/** NN "Run on max" — run the same model-node config/topic against the largest
 * original recording in the same S3 scan folder as the node's source capture.
 *
 * The model node usually runs on an imported preview/mobile take. Ben wants the
 * same NN, on the same topic, sourced from the FULL scan (`scan.bag`, the
 * largest sibling). This module discovers that larger sibling and orchestrates
 * import + topic verification + run, reusing all existing machinery — it only
 * points the normal run at the bigger capture.
 *
 * Injected server dependencies (no HTTP, no fs here — fully testable):
 *   getCapture(id)                  -> raw catalog record (throws unknown)
 *   sizeOf(record)                  -> current source bytes
 *   listS3(prefix)                  -> [{id, name, bytes}]  (registry.list)
 *   findImported(siteId,scanId,name)-> raw record | null    (catalog dedupe)
 *   importCapture({key,name})       -> Promise<{id,...}>     (isolated import)
 *   topicsOf(captureId)             -> Promise<string[]>
 *   submitRun(spec)                 -> run job
 */
const err = (message, status = 422) => Object.assign(Error(message), {status, statusCode: status});
const isRecording = name => /\.(bag|mcap)$/i.test(String(name || ''));
const isPreview = name => /preview|mobile/i.test(String(name || ''));
const isCanonicalScan = name => /^scan\.(bag|mcap)$/i.test(String(name || ''));

/** Pick the largest sibling strictly larger than the current source, preferring
 * a canonical non-preview/non-mobile `scan.bag` when it is the largest. */
export function pickMaxSibling(items, currentBytes) {
  const objects = (items || []).filter(o => isRecording(o.name) && Number.isFinite(o.bytes));
  const cur = Number.isFinite(currentBytes) ? currentBytes : 0;
  const larger = objects.filter(o => o.bytes > cur);
  if (!larger.length) return null;
  const canonical = larger.filter(o => !isPreview(o.name));
  const pool = canonical.length ? canonical : larger;
  const maxBytes = Math.max(...pool.map(o => o.bytes));
  const scanBag = pool.find(o => isCanonicalScan(o.name) && o.bytes === maxBytes);
  return scanBag || pool.reduce((a, b) => b.bytes > a.bytes ? b : a);
}

export function createModelNodeMaxSource({getCapture, sizeOf, listS3, findImported, importCapture, topicsOf, submitRun} = {}) {
  for (const [name, fn] of Object.entries({getCapture, sizeOf, listS3, importCapture, topicsOf, submitRun}))
    if (typeof fn !== 'function') throw Error(`createModelNodeMaxSource requires ${name}()`);

  /** Discover whether a larger sibling scan exists for this capture's folder. */
  async function discover(captureId) {
    const capture = getCapture(captureId);                 // throws for unknown ids
    const currentBytes = Number(sizeOf(capture)) || 0;
    if (!capture.siteId || !capture.scanId) return {target: null, currentBytes, reason: 'no-scan-folder'};
    // The S3 source lister accepts exactly `site` or `site/scan` (no trailing slash);
    // `site/scan/` splits into three segments and is refused as an invalid tree path.
    const prefix = `${capture.siteId}/${capture.scanId}`;
    let items;
    try { items = await listS3(prefix); } catch (e) { return {target: null, currentBytes, reason: 's3-unavailable', detail: e.message}; }
    const max = pickMaxSibling(items, currentBytes);
    if (!max) return {target: null, currentBytes, reason: 'already-max'};
    const already = findImported ? findImported(capture.siteId, capture.scanId, max.name) : null;
    return {target: {key: max.id, name: max.name, bytes: max.bytes}, currentBytes, prefix,
      alreadyImportedId: already?.id || null};
  }

  /** Orchestrate: resolve the max sibling, import it (or reuse), verify the SAME
   * topic is present, then run the normal model-node job against it. */
  async function runOnMax(request) {
    if (!request || typeof request !== 'object' || Array.isArray(request)) throw err('Invalid run request', 400);
    const {captureId, topic} = request;
    if (typeof captureId !== 'string' || !captureId || typeof topic !== 'string' || !topic.startsWith('/')) throw err('captureId and an absolute topic are required', 400);
    const found = await discover(captureId);
    if (!found.target) {
      const message = found.reason === 'already-max' ? 'This source is already the largest scan in its folder'
        : found.reason === 'no-scan-folder' ? 'This recording has no S3 scan folder to find a larger source in'
        : found.reason === 's3-unavailable' ? `S3 is unavailable, so the full scan cannot be located${found.detail ? ': ' + found.detail : ''}`
        : 'No larger scan is available for this recording';
      throw err(message, 409);
    }
    const maxCapture = found.alreadyImportedId ? getCapture(found.alreadyImportedId)
      : await importCapture({key: found.target.key, name: found.target.name});
    const maxId = maxCapture.id;
    if (typeof maxId !== 'string' || !maxId) throw err('The full scan could not be imported', 502);
    const topics = await topicsOf(maxId);
    if (!Array.isArray(topics) || !topics.includes(topic)) throw err(`The full scan ${found.target.name} does not carry the topic ${topic}`, 422);
    // Reuse the normal run machinery — only the capture changes.
    return submitRun({...request, captureId: maxId});
  }

  return {discover, runOnMax, pickMaxSibling};
}
