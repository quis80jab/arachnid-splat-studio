import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {EventEmitter} from 'node:events';
import {PassThrough} from 'node:stream';
import {createAppleTraining} from './apple-training.mjs';
import {createAppleTrainingSnapshots, buildSnapshot, redactText, APPLE_SNAPSHOT_SCHEMA} from './apple-training-snapshot.mjs';

const JOB = 'apple-00000000-0000-4000-8000-000000000001';
const tempWork = t => { const d = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'apple-snap-'))); t.after(() => fs.rmSync(d, {recursive: true, force: true})); return d; };

const runningView = (patch = {}) => ({
  id: JOB, runId: 'approved-run', status: 'training', experimental: true, productionTraining: false,
  fullTrainingParity: false, artifactVerified: false, iterations: 20, budgetMiB: 24576,
  createdAt: '2026-09-21T00:00:00.000Z', config: {strategy: 'fixed-count', loss: 'l1'},
  qualitySummary: null, progress: {iteration: 5, total: 20, loss: 0.25, gaussians: 1000},
  tail: '{"stage":"train","iteration":5,"loss":0.25,"gaussians":1000}\nreading /Users/ben/work/splat-glass-mockup/workspace/apple-training/' + JOB + '/seed.ply\n',
  ...patch
});

test('redactText strips absolute paths and credentials but keeps sha256 identities', () => {
  const sha = 'a'.repeat(64);
  const out = redactText(`loaded /Users/ben/work/splat-glass-mockup/workspace/x/seed.ply token=SECRETVALUE123 sha=${sha}`);
  assert.doesNotMatch(out, /\/Users\/ben\/work/);
  assert.match(out, /‹path›\/seed\.ply/);
  assert.match(out, /token=‹redacted›/);
  assert.ok(out.includes(sha), 'sha256 is a public identity and is preserved');
});

test('buildSnapshot is shareable: no absolute paths, artifact .path dropped, tail redacted', () => {
  const view = runningView({status: 'experimental-complete', artifactVerified: true, finishedAt: '2026-09-21T00:05:00.000Z',
    buildIdentity: 'b'.repeat(64), exitCode: 0,
    artifacts: {trainedPLY: {path: '/Users/ben/work/splat-glass-mockup/workspace/apple-training/' + JOB + '/output/trained.ply', url: '/api/lichtfeld/apple/jobs/' + JOB + '?artifact=trainedPLY', sha256: 'c'.repeat(64), bytes: 123, verified: true, gaussians: 1000}}});
  const snap = buildSnapshot(view);
  assert.equal(snap.schema, APPLE_SNAPSHOT_SCHEMA);
  assert.equal(snap.jobId, JOB);
  assert.equal(snap.status, 'experimental-complete');
  assert.equal(snap.progress.iteration, 5);
  assert.equal(snap.artifacts.trainedPLY.path, undefined, 'private path must be stripped');
  assert.equal(snap.artifacts.trainedPLY.url, '/api/lichtfeld/apple/jobs/' + JOB + '?artifact=trainedPLY');
  assert.equal(snap.artifacts.trainedPLY.sha256, 'c'.repeat(64));
  assert.doesNotMatch(JSON.stringify(snap), /\/Users\//, 'no absolute host path anywhere in the shared snapshot');
  assert.equal(snap.redactions.artifactPathsRemoved, true);
});

test('snapshot store persists, dedups unchanged polls, and serves the latest', t => {
  const work = tempWork(t);
  let view = runningView();
  const snapshots = createAppleTrainingSnapshots({workRoot: work, getJob: id => { assert.equal(id, JOB); return view; }});
  snapshots.capture(JOB);
  // Polling an unchanged job does not grow the ring.
  snapshots.capture(JOB); snapshots.capture(JOB);
  assert.equal(snapshots.list(JOB).length, 1);
  // Progress/status change -> a new persisted snapshot.
  view = runningView({progress: {iteration: 10, total: 20, loss: 0.2, gaussians: 1200}});
  snapshots.capture(JOB);
  view = runningView({status: 'experimental-complete', artifactVerified: true});
  const latest = snapshots.latest(JOB);
  assert.equal(latest.status, 'experimental-complete');
  assert.equal(snapshots.list(JOB).length, 3);
  // Persisted under the workspace record layer, on disk.
  assert.ok(fs.existsSync(path.join(work, 'apple-training-snapshots', JOB)));
});

test('snapshot store rejects malformed job ids and propagates unknown-job errors', t => {
  const work = tempWork(t);
  const snapshots = createAppleTrainingSnapshots({workRoot: work, getJob: () => { throw Object.assign(Error('Unknown Apple training job'), {statusCode: 404}); }});
  assert.throws(() => snapshots.list('../etc'), e => e.statusCode === 400);
  assert.throws(() => snapshots.capture(JOB), e => e.statusCode === 404);
});

// Integration: snapshot a genuine fake-run directory / artifacts tree.
const digest = b => createHash('sha256').update(b).digest('hex');
const cap = {schemaVersion: 1, backend: 'apple-vulkan-experimental', pinnedRevision: '02f40876803a2cfb78c9602be2dc05a4e433280f', buildIdentity: 'a'.repeat(64), experimentalTraining: true, productionTraining: false, fullTrainingParity: false, cudaRuntimeRequired: false, strategies: ['fixed-count'], losses: ['l1', 'l2', 'l1-ssim']};
const gnames = ['x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'];
function gaussian(count = 1) { const header = Buffer.from(`ply\nformat binary_little_endian 1.0\ncomment FAKE\nelement vertex ${count}\n` + gnames.map(n => `property float ${n}\n`).join('') + 'end_header\n'); const body = Buffer.alloc(count * gnames.length * 4); for (let i = 0; i < count; i++) body.writeFloatLE(1, (i * gnames.length + gnames.indexOf('rot_0')) * 4); return Buffer.concat([header, body]); }
const wait = async p => { const end = Date.now() + 3000; while (!p()) { if (Date.now() > end) throw Error('timeout'); await new Promise(r => setTimeout(r, 2)); } };

test('FAKE snapshot of a completed real job strips the private job dir from artifacts', async t => {
  const base = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'apple-snap-int-')));
  const work = path.join(base, 'work'), root = path.join(base, 'run'), dataset = path.join(base, 'site');
  for (const dir of [work, path.join(root, 'artifacts'), path.join(dataset, 'sparse/0'), path.join(dataset, 'images')]) fs.mkdirSync(dir, {recursive: true});
  const bin = path.join(base, 'fake-native'), python = path.join(base, 'fake-python'), script = path.join(base, 'prep.py');
  for (const p of [bin, python, script]) fs.writeFileSync(p, 'FAKE', {mode: 0o700});
  for (const n of ['cameras.bin', 'images.bin']) fs.writeFileSync(path.join(dataset, 'sparse/0', n), 'FAKE');
  fs.writeFileSync(path.join(dataset, 'images/0001.png'), 'FAKE image');
  const seed = path.join(root, 'artifacts/seed.ply'); fs.writeFileSync(seed, gaussian(1));
  const splat = {path: 'seed.ply', bytes: fs.statSync(seed).size, sha256: digest(fs.readFileSync(seed))};
  const report = {status: 'success', exitCode: 0, sourceDataset: dataset, finalGaussians: 1, artifacts: [splat]};
  function spawnImpl(binary, args) {
    const kind = args.includes('--capabilities') ? 'capabilities' : args.includes('--experimental') ? 'train' : 'prep';
    const child = new EventEmitter(); child.pid = 90000 + Math.floor(Math.random() * 1000); child.stdout = new PassThrough(); child.stderr = new PassThrough();
    const arg = n => args.includes(n) ? args[args.indexOf(n) + 1] : undefined;
    const exit = (code = 0) => { child.stdout.end(); child.stderr.end(); child.emit('exit', code, null); child.emit('close', code, null); };
    queueMicrotask(() => {
      child.emit('spawn');
      if (kind === 'capabilities') { child.stdout.write(JSON.stringify(cap)); exit(0); }
      else if (kind === 'prep') { fs.mkdirSync(args[2]); fs.writeFileSync(path.join(args[2], 'dataset.json'), JSON.stringify({schema_version: 1, kind: 'lichtfeld-apple-experimental-rgb', source: dataset, frames: [{split: 'train'}]})); exit(0); }
      else { const out = arg('--output'); fs.mkdirSync(out); fs.copyFileSync(arg('--seed-ply'), path.join(out, 'trained.ply')); fs.writeFileSync(path.join(out, 'report.json'), JSON.stringify({status: 'experimental-complete', artifactVerified: true, fullParity: false, strategy: 'fixed-count', loss: 'l1', iteration: Number(arg('--iterations')), initialGaussians: 1, gaussians: 1, refinement: null, buildIdentity: cap.buildIdentity, datasetId: digest(fs.readFileSync(arg('--dataset')))})); fs.writeFileSync(path.join(out, 'state.lfapple'), 'LFVKCP01FAKE'); exit(0); }
    });
    return child;
  }
  const service = createAppleTraining({workRoot: work, validatedTraining: async () => ({root, report, splat}), binaryPath: bin, pythonPath: python, prepareScriptPath: script, platform: 'darwin', spawnImpl, killImpl: () => {}});
  t.after(async () => { await service.dispose(); fs.rmSync(base, {recursive: true, force: true}); });
  const job = service.start('approved-run', {iterations: 2, experimental: true});
  await wait(() => service.get(job.id).status === 'experimental-complete');
  const snapshots = createAppleTrainingSnapshots({workRoot: work, getJob: id => service.get(id)});
  const snap = snapshots.capture(job.id);
  assert.equal(snap.status, 'experimental-complete');
  assert.ok(snap.artifacts.trainedPLY.url.endsWith('?artifact=trainedPLY'));
  assert.equal(snap.artifacts.trainedPLY.path, undefined);
  assert.equal(snap.artifacts.report.path, undefined);
  assert.doesNotMatch(JSON.stringify(snap), new RegExp(base.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')), 'the private job directory never appears in a shared snapshot');
});
