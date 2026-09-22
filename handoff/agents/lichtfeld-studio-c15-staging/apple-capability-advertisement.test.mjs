import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {EventEmitter} from 'node:events';
import {PassThrough} from 'node:stream';
import {fileURLToPath} from 'node:url';
import {createAppleTraining} from './apple-training.mjs';
import {createAppleCapabilityAdvertisement, normalizeCapabilities} from './apple-capability-advertisement.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const FALLBACK_FILE = path.join(HERE, 'apple-capabilities-fallback.json');
// The exact pinned binary capability contract (mirrors the committed fallback).
const realCaps = JSON.parse(fs.readFileSync(FALLBACK_FILE, 'utf8'));

// A minimal fake apple-training service whose spawn only answers --capabilities.
function capabilityFixture(t, {caps = realCaps, unavailable = false} = {}) {
  const base = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'apple-advert-FAKE-')));
  const work = path.join(base, 'work');
  const bin = path.join(base, 'fake-native'), python = path.join(base, 'fake-python'), script = path.join(base, 'prep.py');
  for (const p of [bin, python, script]) fs.writeFileSync(p, 'FAKE', {mode: 0o700});
  fs.mkdirSync(work, {recursive: true});
  function spawnImpl(binary, args) {
    const child = new EventEmitter(); child.pid = 90001; child.stdout = new PassThrough(); child.stderr = new PassThrough();
    queueMicrotask(() => {
      child.emit('spawn');
      if (args.includes('--capabilities')) { child.stdout.write(unavailable ? 'not json' : JSON.stringify(caps)); }
      child.stdout.end(); child.stderr.end(); child.emit('exit', unavailable ? 2 : 0, null); child.emit('close', unavailable ? 2 : 0, null);
    });
    return child;
  }
  const service = createAppleTraining({workRoot: work, validatedTraining: () => assert.fail('must not train'),
    binaryPath: bin, pythonPath: python, prepareScriptPath: script, platform: 'darwin', spawnImpl, killImpl: () => {}});
  t.after(async () => { await service.dispose(); fs.rmSync(base, {recursive: true, force: true}); });
  return service;
}

test('advertise mirrors the native binary capability sets exactly (no hardcoding)', async t => {
  const service = capabilityFixture(t);
  const advertisement = createAppleCapabilityAdvertisement({capabilities: () => service.capabilities(), fallbackPath: FALLBACK_FILE});
  const result = await advertisement.advertise();
  assert.equal(result.available, true);
  assert.equal(result.source, 'native-binary');
  assert.equal(result.stale, false);
  // Every advertised set is exactly what the binary emitted.
  assert.deepEqual(result.capabilities.supported.strategies, realCaps.strategies);
  assert.deepEqual(result.capabilities.supported.losses, realCaps.losses);
  assert.deepEqual(result.capabilities.supported.rasterizers, realCaps.rasterizers);
  assert.deepEqual(result.capabilities.supported.regularizers, realCaps.regularization);
  assert.deepEqual(result.capabilities.supported.checkpointFormats, [realCaps.checkpointFormat, realCaps.refinementCheckpointFormat]);
  assert.deepEqual(result.capabilities.unsupported, realCaps.unsupported);
  assert.equal(result.capabilities.pinnedRevision, realCaps.pinnedRevision);
  assert.equal(result.capabilities.metricDepthLoss, realCaps.metricDepthLoss);
  assert.equal(result.capabilities.flags.fullTrainingParity, false);
  assert.equal(result.capabilities.flags.cudaCheckpointTransfer, false);
  assert.equal(result.budget.budgetMiB, 24576);
  // optimizers is absent in this build => empty, never invented.
  assert.deepEqual(result.capabilities.supported.optimizers, []);
});

test('advertise falls back to the documented static copy when the binary is unavailable', async t => {
  const service = capabilityFixture(t, {unavailable: true});
  const advertisement = createAppleCapabilityAdvertisement({capabilities: () => service.capabilities(), fallbackPath: FALLBACK_FILE});
  const result = await advertisement.advertise();
  assert.equal(result.available, false);
  assert.equal(result.source, 'documented-fallback');
  assert.equal(result.stale, true);
  assert.ok(result.reason);
  // Fallback still surfaces the full capability sets for the UI.
  assert.deepEqual(result.capabilities.supported.strategies, realCaps.strategies);
  assert.deepEqual(result.capabilities.supported.rasterizers, realCaps.rasterizers);
  assert.deepEqual(result.capabilities.unsupported, realCaps.unsupported);
  assert.equal(result.documented.pinnedRevision, realCaps.pinnedRevision);
});

test('advertise reports source none when even the documented fallback is missing', async t => {
  const service = capabilityFixture(t, {unavailable: true});
  const advertisement = createAppleCapabilityAdvertisement({capabilities: () => service.capabilities(), readFallback: () => null});
  const result = await advertisement.advertise();
  assert.equal(result.available, false);
  assert.equal(result.source, 'none');
  assert.equal(result.capabilities, null);
});

test('the committed documented fallback stays consistent with the pinned binary contract', () => {
  // Guards against the documented copy drifting away from the real binary shape.
  const normalized = normalizeCapabilities(realCaps);
  assert.equal(normalized.backend, 'apple-vulkan-experimental');
  assert.equal(normalized.flags.experimentalTraining, true);
  assert.equal(normalized.flags.productionTraining, false);
  assert.equal(normalized.flags.fullTrainingParity, false);
  assert.ok(normalized.supported.strategies.includes('fixed-count'));
  assert.ok(normalized.supported.losses.includes('l1'));
  assert.ok(normalized.supported.checkpointFormats.length >= 1);
  assert.ok(normalized.unsupported.includes('CUDA-resume'));
});

const REAL_BIN = path.join(os.homedir(), 'work/lichtfeld-local-build/training/lichtfeld_mac_train');
test('LIVE advertised set equals the actual local native binary --capabilities', {skip: process.platform !== 'darwin' || !fs.existsSync(REAL_BIN)}, async t => {
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'apple-advert-LIVE-'));
  const service = createAppleTraining({workRoot: work, validatedTraining: () => assert.fail('must not train')});
  t.after(async () => { await service.dispose(); fs.rmSync(work, {recursive: true, force: true}); });
  const advertisement = createAppleCapabilityAdvertisement({capabilities: () => service.capabilities(), fallbackPath: FALLBACK_FILE});
  const result = await advertisement.advertise();
  assert.equal(result.available, true);
  assert.equal(result.source, 'native-binary');
  const live = await service.capabilities();
  assert.deepEqual(result.capabilities.supported.strategies, live.strategies);
  assert.deepEqual(result.capabilities.supported.losses, live.losses);
  assert.deepEqual(result.capabilities.supported.rasterizers, live.rasterizers ?? []);
  assert.deepEqual(result.capabilities.supported.regularizers, live.regularization ?? []);
  assert.deepEqual(result.capabilities.unsupported, live.unsupported ?? []);
  t.diagnostic(`LIVE advertised buildIdentity=${result.capabilities.buildIdentity}; no training executed`);
});
