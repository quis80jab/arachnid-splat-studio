import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createAppleTrainingBudget, classifyBudgetRefusal, MAX_BUDGET_MIB} from './apple-training-budget.mjs';

// A simulated native owned-buffer budget refusal payload, exactly as the native
// build's top-level catch prints it to stderr (captured in the job tail).
const BUDGET_LINE = '{"status":"failed","message":"Vulkan allocation exceeds the configured GPU buffer budget"}';
const STORAGE_LINE = '{"status":"failed","message":"Vulkan allocation exceeds the device storage-buffer range limit"}';

const failedBudgetView = (patch = {}) => ({
  id: 'apple-00000000-0000-4000-8000-000000000001', runId: 'approved-run', status: 'failed',
  error: 'Native training exited 2', exitCode: 2, budgetMiB: 24576, iterations: 1000,
  config: {strategy: 'gradient-refine', loss: 'l1', maxGaussians: 2000000},
  tail: `{"stage":"train","iteration":12,"loss":0.3,"gaussians":1500000}\n${BUDGET_LINE}\n`,
  ...patch
});

function tempWork(t) {
  const dir = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'apple-budget-')));
  t.after(() => fs.rmSync(dir, {recursive: true, force: true}));
  return dir;
}

test('classify surfaces the native owned-buffer refusal as a first-class actionable state', () => {
  const c = classifyBudgetRefusal(failedBudgetView());
  assert.equal(c.kind, 'buffer-budget-exceeded');
  assert.equal(c.actionable, true);
  assert.equal(c.retryable, true);
  assert.equal(c.reachedBudgetMiB, 24576);
  assert.equal(c.exitCode, 2);
  assert.equal(c.strategy, 'gradient-refine');
  // The gradient cap is offered for lowering.
  const lower = c.remedies.find(r => r.action === 'lower-gaussians');
  assert.equal(lower.field, 'maxGaussians');
  assert.equal(lower.current, 2000000);
  assert.equal(lower.suggested, 1000000);
  assert.ok(c.remedies.some(r => r.action === 'lower-iterations' && r.suggested === 500));
  // At the max budget, the operator remedy is to reduce input size, not raise budget.
  assert.ok(c.remedies.some(r => r.action === 'reduce-input-size'));
});

test('classify offers a budget raise when the run was below the maximum budget', () => {
  const c = classifyBudgetRefusal(failedBudgetView({budgetMiB: 8192}));
  const raise = c.remedies.find(r => r.action === 'raise-budget');
  assert.equal(raise.current, 8192);
  assert.equal(raise.suggested, MAX_BUDGET_MIB);
  assert.equal(raise.operatorOnly, true);
});

test('classify also recognizes the storage-buffer range-limit variant', () => {
  const view = failedBudgetView({tail: `x\n${STORAGE_LINE}\n`, config: {strategy: 'fixed-count', loss: 'l1'}});
  const c = classifyBudgetRefusal(view);
  assert.equal(c.kind, 'buffer-budget-exceeded');
  // Fixed-count has no maxGaussians knob; the remedy points at re-seeding.
  assert.equal(c.remedies.find(r => r.action === 'lower-gaussians').field, 'seedGaussians');
});

test('classify ignores non-budget failures and successful jobs', () => {
  assert.equal(classifyBudgetRefusal(failedBudgetView({tail: '{"status":"failed","message":"Approved input or trainer changed"}\n'})), null);
  assert.equal(classifyBudgetRefusal({status: 'experimental-complete', tail: BUDGET_LINE}), null);
  assert.equal(classifyBudgetRefusal({status: 'failed', tail: 'timed out'}), null);
  assert.equal(classifyBudgetRefusal(null), null);
});

test('recordExhaustion persists (idempotently by job id) and lists newest first', t => {
  const work = tempWork(t);
  const budget = createAppleTrainingBudget({workRoot: work});
  const view = failedBudgetView();
  const first = budget.classifyAndRecord(view);
  assert.equal(first.kind, 'buffer-budget-exceeded');
  assert.ok(first.recorded.jobId === view.id);
  // Re-serving the same failed job must not create a second record.
  budget.classifyAndRecord(view);
  assert.equal(budget.list().length, 1);
  // A different job appends and sorts newest-first.
  const other = failedBudgetView({id: 'apple-00000000-0000-4000-8000-000000000002', budgetMiB: 4096});
  budget.classifyAndRecord(other);
  const list = budget.list();
  assert.equal(list.length, 2);
  assert.equal(list[0].jobId, other.id);
  assert.equal(list[0].reachedBudgetMiB, 4096);
  // Persisted to disk under the workspace record layer.
  assert.ok(fs.existsSync(path.join(work, 'apple-training-exhaustions.json')));
  const reloaded = createAppleTrainingBudget({workRoot: work});
  assert.equal(reloaded.list().length, 2);
});

test('recorded messages are path/credential redacted', t => {
  const work = tempWork(t);
  const budget = createAppleTrainingBudget({workRoot: work});
  const view = failedBudgetView({tail: `{"status":"failed","message":"Vulkan allocation exceeds the configured GPU buffer budget at /Users/secret/build/output token=ABCDEF1234567890abcdef"}\n`});
  const c = budget.classifyAndRecord(view);
  assert.doesNotMatch(c.message, /\/Users\/secret\/build\/output/);
  assert.doesNotMatch(c.message, /ABCDEF1234567890abcdef/);
  assert.match(c.message, /exceeds the configured GPU buffer budget/);
});
