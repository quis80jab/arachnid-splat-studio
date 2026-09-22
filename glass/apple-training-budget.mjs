/** C15.4 — Memory-failure (owned-buffer budget) handling.
 *
 * The native Apple trainer refuses a run that would exceed the configured GPU
 * buffer budget (24 GiB default). On such a refusal it prints, to stderr, the
 * exact line its top-level catch emits —
 *   {"status":"failed","message":"Vulkan allocation exceeds the configured GPU buffer budget"}
 * (or the device storage-buffer range-limit variant) — and exits code 2. Studio
 * otherwise surfaces this as the generic 'Native training exited 2'. This module
 * classifies that refusal into a FIRST-CLASS, actionable state, computes retry
 * remedies the operator can act on (lower Gaussian count / iterations; an
 * operator may also raise the trusted budget up to 24 GiB), and records the
 * exhaustion in a bounded persistent log so repeated OOMs are visible.
 *
 * It is a detector, not a predictor: the trainer remains the authority on the
 * budget. Studio never fabricates a refusal that the native build did not emit.
 */
import fs from 'node:fs';
import path from 'node:path';
import {redactText} from './apple-training-snapshot.mjs';

export const MAX_BUDGET_MIB = 24576;
const STORE = 'apple-training-exhaustions.json';
const MAX_RECORDS = 50;

// Messages the native build emits for an owned-buffer budget refusal.
const BUDGET_MESSAGE = /exceeds the configured GPU buffer budget|exceeds the device storage-buffer range limit|Budget must be \d+\.\.\d+ MiB/i;

/** Pull the native `{"status":"failed","message":...}` lines out of a tail. */
function nativeFailureMessages(tail) {
  if (typeof tail !== 'string' || !tail) return [];
  const messages = [];
  for (const line of tail.split('\n')) {
    const trimmed = line.trim();
    if (!trimmed.startsWith('{') || !trimmed.includes('"status"')) continue;
    try {
      const obj = JSON.parse(trimmed);
      if (obj && obj.status === 'failed' && typeof obj.message === 'string') messages.push(obj.message);
    } catch {}
  }
  return messages;
}

/** Retry remedies the operator can act on for this failed configuration. */
function remediesFor({config, iterations, budgetMiB}) {
  const remedies = [];
  const c = config && typeof config === 'object' ? config : {};
  if (c.strategy === 'gradient-refine' && Number.isInteger(c.maxGaussians) && c.maxGaussians > 1)
    remedies.push({action: 'lower-gaussians', field: 'maxGaussians', current: c.maxGaussians,
      suggested: Math.max(1, Math.floor(c.maxGaussians / 2)),
      detail: 'Halve the Gaussian cap so the owned buffers fit the budget, then retry.'});
  else
    remedies.push({action: 'lower-gaussians', field: 'seedGaussians', current: null, suggested: null,
      detail: 'Re-seed from a sparser reconstruction (fewer Gaussians) so the owned buffers fit, then retry.'});
  if (Number.isInteger(iterations) && iterations > 1)
    remedies.push({action: 'lower-iterations', field: 'iterations', current: iterations,
      suggested: Math.max(1, Math.floor(iterations / 2)),
      detail: 'Fewer iterations does not shrink the scene buffers but lowers refinement growth for gradient-refine runs.'});
  if (Number.isInteger(budgetMiB) && budgetMiB < MAX_BUDGET_MIB)
    remedies.push({action: 'raise-budget', field: 'budgetMiB', current: budgetMiB, suggested: MAX_BUDGET_MIB, operatorOnly: true,
      detail: `Budget is a trusted server setting; an operator may raise --budget-mib up to ${MAX_BUDGET_MIB} MiB.`});
  else
    remedies.push({action: 'reduce-input-size', field: 'maxWidth/maxFrames', operatorOnly: true, current: budgetMiB ?? null, suggested: null,
      detail: 'Budget is already at the maximum; reduce prepared image resolution or frame count to lower buffer demand.'});
  return remedies;
}

/**
 * Classify a get()-shaped job view. Returns a structured budget-exhaustion
 * descriptor when the failure is an owned-buffer budget refusal, else null.
 */
export function classifyBudgetRefusal(view) {
  const v = view && typeof view === 'object' ? view : {};
  if (v.status !== 'failed') return null;
  const messages = nativeFailureMessages(v.tail);
  const budgetMessage = messages.find(m => BUDGET_MESSAGE.test(m));
  // Only treat as budget exhaustion when the native build actually said so.
  if (!budgetMessage) return null;
  return {
    kind: 'buffer-budget-exceeded',
    actionable: true,
    reachedBudgetMiB: Number.isInteger(v.budgetMiB) ? v.budgetMiB : null,
    message: redactText(budgetMessage),
    exitCode: Number.isInteger(v.exitCode) ? v.exitCode : null,
    strategy: v.config?.strategy ?? null,
    remedies: remediesFor({config: v.config, iterations: v.iterations, budgetMiB: v.budgetMiB}),
    retryable: true
  };
}

/**
 * @param workRoot absolute Studio workspace root (a temp dir in tests).
 */
export function createAppleTrainingBudget({workRoot} = {}) {
  if (!path.isAbsolute(workRoot || '')) throw Error('Absolute workRoot is required');
  const file = path.join(workRoot, STORE);
  function read() {
    try {
      const value = JSON.parse(fs.readFileSync(file, 'utf8'));
      return Array.isArray(value?.exhaustions) ? value.exhaustions : [];
    } catch { return []; }
  }
  function write(records) {
    const tmp = file + '.tmp';
    fs.writeFileSync(tmp, JSON.stringify({schema: 'apple-training-exhaustions-v1', exhaustions: records.slice(-MAX_RECORDS)}, null, 2), {mode: 0o600});
    fs.renameSync(tmp, file);
  }
  /** Record (idempotently, keyed by jobId) an exhaustion for a job view. */
  function recordExhaustion(view, classification) {
    const jobId = typeof view?.id === 'string' ? view.id : null;
    if (!jobId || !classification) return null;
    const entry = {
      jobId, runId: typeof view.runId === 'string' ? view.runId : null,
      recordedAt: new Date().toISOString(),
      reachedBudgetMiB: classification.reachedBudgetMiB,
      message: classification.message,
      strategy: classification.strategy,
      config: view.config && typeof view.config === 'object' ? {...view.config} : null,
      iterations: Number.isInteger(view.iterations) ? view.iterations : null,
      remedies: classification.remedies
    };
    const records = read().filter(r => r.jobId !== jobId);
    records.push(entry);
    write(records);
    return entry;
  }
  /** Classify a view; if it is a budget exhaustion, record and return both. */
  function classifyAndRecord(view) {
    const classification = classifyBudgetRefusal(view);
    if (!classification) return null;
    const record = recordExhaustion(view, classification);
    return {...classification, recorded: record};
  }
  /** Recorded exhaustions, newest first. */
  function list() { return read().slice().reverse(); }
  return {classifyBudgetRefusal, classifyAndRecord, recordExhaustion, list};
}
