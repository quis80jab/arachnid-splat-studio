/** C15.1 — Apple backend capability advertisement (Studio-facing).
 *
 * Surfaces the Apple trainer's REAL capabilities so the UI can show exactly
 * which strategies / losses / rasterizers / optimizers / checkpoint formats /
 * regularizers this build supports, plus what it explicitly does NOT support.
 *
 * The advertised set is never hardcoded: it is normalized from the native
 * `--capabilities` JSON that apple-training.mjs reads from the configured
 * trainer binary. When the binary is unavailable (no Mac, missing build, a live
 * reservation), the module falls back to a DOCUMENTED static copy captured from
 * the pinned binary and flags the answer stale. The fallback only fills the
 * capability sets for display; it never claims the backend is available.
 */
import fs from 'node:fs';

const strArray = v => Array.isArray(v) ? v.filter(x => typeof x === 'string') : [];
const str = v => typeof v === 'string' ? v : null;
const int = v => Number.isInteger(v) ? v : null;
const hash = v => (typeof v === 'string' && /^[a-f0-9]{64}$/.test(v)) ? v : null;

/** Pure projection of a raw `--capabilities` JSON into the UI-facing shape.
 * Only known fields are read; unknown native fields are ignored, so a newer
 * binary that adds a field (e.g. optimizers) surfaces once this list grows. */
export function normalizeCapabilities(caps) {
  const c = caps && typeof caps === 'object' ? caps : {};
  const checkpointFormats = [c.checkpointFormat, c.refinementCheckpointFormat]
    .filter(x => typeof x === 'string');
  return {
    schemaVersion: int(c.schemaVersion),
    backend: str(c.backend),
    label: str(c.label),
    precision: str(c.precision),
    pinnedRevision: str(c.pinnedRevision),
    buildIdentity: hash(c.buildIdentity),
    flags: {
      experimentalTraining: c.experimentalTraining === true,
      productionTraining: c.productionTraining === true,
      fullTrainingParity: c.fullTrainingParity === true,
      cudaRuntimeRequired: c.cudaRuntimeRequired === true,
      cudaCheckpointTransfer: c.cudaCheckpointTransfer === true
    },
    metricDepthLoss: str(c.metricDepthLoss),
    checkpointInspection: str(c.checkpointInspection),
    runtimeFileInventory: str(c.runtimeFileInventory),
    maxRefinementGaussians: int(c.maxRefinementGaussians),
    // The advertised support set. `optimizers` is absent in the current pinned
    // build, so it normalizes to [] rather than an invented value.
    supported: {
      strategies: strArray(c.strategies),
      losses: strArray(c.losses),
      rasterizers: strArray(c.rasterizers),
      optimizers: strArray(c.optimizers),
      regularizers: strArray(c.regularization),
      checkpointFormats
    },
    unsupported: strArray(c.unsupported)
  };
}

/**
 * @param capabilities  async () => the apple-training capabilities() result
 *                      (raw caps merged with {available, reason, budget...}).
 * @param fallbackPath  path to the documented static caps JSON.
 * @param readFallback  test seam: () => parsed fallback object (or null).
 */
export function createAppleCapabilityAdvertisement({capabilities, fallbackPath, readFallback} = {}) {
  if (typeof capabilities !== 'function') throw Error('capabilities() function is required');
  const loadFallback = readFallback || (() => {
    try { return JSON.parse(fs.readFileSync(fallbackPath, 'utf8')); } catch { return null; }
  });
  function budgetOf(live) {
    return {
      budgetMiB: int(live?.budgetMiB),
      bufferBudgetBytes: int(live?.bufferBudgetBytes),
      maxGaussiansLimit: int(live?.maxGaussiansLimit)
    };
  }
  async function advertise() {
    let live;
    try { live = await capabilities(); } catch (e) { live = {available: false, reason: e?.message || 'capability probe threw'}; }
    if (live && live.available) {
      return {
        available: true, source: 'native-binary', stale: false, reason: null,
        capabilities: normalizeCapabilities(live), budget: budgetOf(live),
        advertisedAt: new Date().toISOString()
      };
    }
    const fb = loadFallback();
    return {
      available: false,
      source: fb ? 'documented-fallback' : 'none',
      stale: true,
      reason: live?.reason || 'Native Apple trainer is unavailable',
      capabilities: fb ? normalizeCapabilities(fb) : null,
      documented: fb ? {pinnedRevision: str(fb.pinnedRevision), capturedFrom: fb.documentedFrom || null} : null,
      budget: budgetOf(live),
      advertisedAt: new Date().toISOString()
    };
  }
  return {advertise, normalizeCapabilities};
}
