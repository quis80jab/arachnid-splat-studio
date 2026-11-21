// Depth Anything 3 on Run on max: DA3 runtime admission, frame bundles for local captures, the
// pinned source tarball, and DA3 results through the unchanged runtime gate. No SSH, no GPU.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {execFileSync} from 'node:child_process';
import {PNG} from 'pngjs';
import {APP, openRecording} from './weave.mjs';
import {createModelNodeService} from './model-node-service.mjs';
import {decodeArachnidPayload} from './reader/scan-viewer.js';
import {
  createRemoteNnExecutor, createRemoteModelRunner, buildRemoteJob, remoteVenvFor, remotePaths, buildWrapper,
  buildDa3StatusCommand, parseDa3Status, da3RuntimeReason, REMOTE_DEFAULTS, TARGET, RUNTIME_FILES,
} from './model-node-remote.mjs';
import {packFrameBundle, readFrameBundle, bundleFrame, buildFrameBundle, BUNDLE_MAGIC} from './remote-frame-bundle.mjs';
import {writeTar, readTarFiles, buildSourceTar, SOURCE_MANIFEST} from './da3-remote-assets.mjs';
import {rateText} from './remote-staging.mjs';
import {DEPTH_MODEL_PROFILES} from './depth-pipeline.mjs';

const {McapWriter} = createRequire(path.join(APP, 'package.json'))('@mcap/core');
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const T = 1_700_000_000_000_000_000n;
const SMALL = DEPTH_MODEL_PROFILES['da3-small'];
function temporary(t) {const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'da3-remote-')); t.after(() => fs.rmSync(dir, {recursive: true, force: true})); return dir;}

// ---------------------------------------------------------------- DA3 runtime admission (pure)

test('DA3 runtime status parsing: ready / installing / failed / missing, each with its own reason', () => {
  const ready = parseDa3Status('__READY__\r\nDA3 TORCH 2.11.0+cu128 CUDA 12.8 GPU NVIDIA GeForce RTX 2080 NUMPY 1.26.4\r\n__PROC__\r\nNo Instance(s) Available.\r\n__EXIT__\r\nSETUP_EXIT 0\r\n__LOGBYTES__\r\n20000\r\n');
  assert.equal(ready.state, 'ready'); assert.equal(ready.ready, true); assert.match(ready.detail, /TORCH 2\.11\.0\+cu128/);
  assert.equal(da3RuntimeReason(ready), null);
  const installing = parseDa3Status('__PROC__\r\nProcessId  \r\n3776       \r\n\r\n__EXIT__\r\n__LOGBYTES__\r\n51234\r\n');
  assert.deepEqual([installing.state, installing.pid], ['installing', 3776]);
  assert.match(da3RuntimeReason(installing), /^DA3 runtime is being installed on scanstation2 \(Q:\\lfs-ref\\nn\\venv-da3, setup log 50 kB\); retry/);
  const failed = parseDa3Status('__PROC__\r\nNo Instance(s) Available.\r\n__EXIT__\r\nSETUP_EXIT 1\r\n__LOGBYTES__\r\n900\r\n');
  assert.equal(failed.state, 'failed'); assert.match(da3RuntimeReason(failed), /install on scanstation2 failed \(setup exit 1\); see Q:\\lfs-ref\\nn\\setup-venv-da3\.log/);
  const missing = parseDa3Status('__PROC__\r\n__EXIT__\r\n__LOGBYTES__\r\n');
  assert.equal(missing.state, 'missing'); assert.match(da3RuntimeReason(missing), /DA3 runtime is not installed on scanstation2/);
  // A READY marker without the import line (an interrupted write) is not ready.
  assert.notEqual(parseDa3Status('__READY__\r\n\r\n__PROC__\r\n__EXIT__\r\n__LOGBYTES__\r\n').state, 'ready');
});

test('the DA3 status query never matches its own command line, and DA3 jobs run in venv-da3', () => {
  const command = buildDa3StatusCommand(REMOTE_DEFAULTS);
  assert.ok(!command.includes('setup-venv-da3.cmd'), 'WQL pattern uses [-] so the query/cmd wrapper are not "the installer"');
  assert.match(command, /CommandLine like '%setup\[-\]venv\[-\]da3\.cmd%'/);
  assert.equal(remoteVenvFor({adapter: 'depth-anything'}, {builtin: true}), 'venv-da3');
  assert.equal(remotePaths(REMOTE_DEFAULTS, 'r', 'venv-da3').python, 'Q:\\lfs-ref\\nn\\venv-da3\\Scripts\\python.exe');
  assert.match(buildWrapper(REMOTE_DEFAULTS, 'r', 'venv-da3'), /"Q:\\lfs-ref\\nn\\venv-da3\\Scripts\\python\.exe" -B /);
  assert.throws(() => remotePaths(REMOTE_DEFAULTS, 'r', 'venv-other'), /Invalid remote venv/);
  assert.ok(RUNTIME_FILES.some(f => f.endsWith('depth_anything_export.py')), 'the pinned DA3 loader is staged with the runtime');
  assert.equal(rateText(4 * 1048576, 2000, 6 * 1048576), ' · 2.0 MB/s · ~3 s left');
  assert.equal(rateText(200 * 1024, 1000, 200 * 1024 * 600), ' · 200 kB/s · ~10 min left');
  assert.equal(rateText(0, 0, 10), '');
});

// ---------------------------------------------------------------- frame bundle

test('frame bundle packs identities + original JPEG bytes and refuses tampering', () => {
  const jpeg = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 1, 2, 3, 0xff, 0xd9]);
  const id = {sourceOrdinal: 7, channelId: 2, timestampNs: '5', logTime: '5', publishTime: '4', sequence: 9, sourcePayloadSha256: 'e'.repeat(64)};
  const a = bundleFrame(id, {encoding: 'jpeg', data: jpeg, compressed: true}), b = bundleFrame({...id, sourceOrdinal: 8}, {width: 2, height: 1, encoding: 'bgr8', step: 8, data: Buffer.alloc(8, 3)});
  assert.equal(a.row.encoding, 'jpeg'); assert.deepEqual(a.payload, jpeg);
  assert.deepEqual([b.row.width, b.row.step, b.payload.length], [2, 8, 6], 'trailing row padding past the last row is dropped');
  const bytes = packFrameBundle({topic: '/cam', totalFrames: 10, selection: {mode: 'window'}, frames: [a.row, b.row]}, [a.payload, b.payload]);
  assert.ok(bytes.subarray(0, 6).equals(BUNDLE_MAGIC));
  const back = readFrameBundle(bytes);
  assert.deepEqual(back.payloads[0], jpeg); assert.equal(back.header.frames[1].sourceOrdinal, 8); assert.equal(back.header.frames[0].sha256, sha(jpeg));
  assert.deepEqual(packFrameBundle({topic: '/cam', totalFrames: 10, selection: {mode: 'window'}, frames: [a.row, b.row]}, [a.payload, b.payload]), bytes, 'deterministic');
  const bad = Buffer.from(bytes); bad[bad.length - 1] ^= 1;
  assert.throws(() => readFrameBundle(bad), /sha256/);
  assert.throws(() => bundleFrame(id, {encoding: '16UC1', width: 1, height: 1, data: Buffer.alloc(2)}), e => e.code === 'NN_BUNDLE_UNSUPPORTED');
  assert.throws(() => bundleFrame(id, {encoding: 'jpeg', data: jpeg, thermal: {}}), e => e.code === 'NN_BUNDLE_UNSUPPORTED');
});

async function proxyMcap(file, count = 8) {
  const parts = []; let position = 0n;
  const writer = new McapWriter({writable: {position: () => position, write: async bytes => {parts.push(Buffer.from(bytes)); position += BigInt(bytes.length);}},
    useChunks: true, useChunkIndex: true, useMessageIndex: true, useStatistics: true, useSummaryOffsets: true});
  await writer.start({profile: 'arachnid', library: 'da3-remote-fixture'});
  const schemaId = await writer.registerSchema({name: 'arachnid.sensor.ColorImage', encoding: 'jsonschema', data: Buffer.from('{}')});
  const channelId = await writer.registerChannel({topic: '/cam', messageEncoding: 'json', schemaId, metadata: new Map()});
  for (let i = 0; i < count; i++) await writer.addMessage({channelId, sequence: i, logTime: T + BigInt(i) * 100_000_000n, publishTime: T + BigInt(i) * 100_000_000n,
    data: Buffer.from(JSON.stringify({width: 2, height: 2, encoding: 'rgb8', step: 6, data: Buffer.alloc(12, 40 + i).toString('base64')}))});
  await writer.end(); fs.writeFileSync(file, Buffer.concat(parts));
}

test('buildFrameBundle selects exactly like a local run (window, stride, maxFrames; or one frameIndex)', async t => {
  const dir = temporary(t), file = path.join(dir, 'cap.mcap'); await proxyMcap(file);
  const capture = {id: 'cap', kind: 'mcap', path: file, name: 'cap.mcap'};
  const windowed = await buildFrameBundle({capture, spec: {topic: '/cam', startSec: 0.1, durationSec: 0.6, stride: 2, maxFrames: 2}, out: path.join(dir, 'a.arfb')});
  const a = readFrameBundle(fs.readFileSync(windowed.path));
  assert.deepEqual(a.header.frames.map(f => f.sourceOrdinal), [1, 3]); assert.equal(windowed.totalFrames, 8); assert.equal(windowed.frames, 2);
  assert.equal(a.header.selection.mode, 'window'); assert.equal(a.header.frames[0].logTime, String(T + 100_000_000n));
  assert.deepEqual([...a.payloads[0]], Array(12).fill(41)); assert.equal(windowed.sha256, sha(fs.readFileSync(windowed.path)));
  const one = await buildFrameBundle({capture, spec: {topic: '/cam', startSec: 0, durationSec: 0, stride: 1, maxFrames: 1, frameIndex: 6}, out: path.join(dir, 'b.arfb')});
  assert.deepEqual(readFrameBundle(fs.readFileSync(one.path)).header.frames.map(f => f.sourceOrdinal), [6]);
  await assert.rejects(buildFrameBundle({capture, spec: {topic: '/nope', startSec: 0, durationSec: 0, stride: 1, maxFrames: 0}, out: path.join(dir, 'c.arfb')}), /absent/);
});

// ---------------------------------------------------------------- pinned source tarball

test('DA3 source tarball is deterministic ustar with a per-file sha256 manifest that system tar reads', t => {
  const dir = temporary(t), files = [{name: 'src/depth_anything_3/api.py', data: Buffer.from('print(1)\n')}, {name: 'src/depth_anything_3/configs/da3-small.yaml', data: Buffer.from('a: 1\n')}];
  const tar = buildSourceTar(files, SMALL.codeRevision);
  assert.deepEqual(buildSourceTar([...files].reverse(), SMALL.codeRevision), tar, 'order-independent, mtime 0');
  const back = readTarFiles(tar), manifest = JSON.parse(back.find(f => f.name === SOURCE_MANIFEST).data);
  assert.equal(manifest.codeRevision, SMALL.codeRevision); assert.equal(manifest.files['src/depth_anything_3/api.py'], sha(files[0].data));
  fs.writeFileSync(path.join(dir, 'x.tar'), tar);
  assert.deepEqual(execFileSync('tar', ['-tf', path.join(dir, 'x.tar')], {encoding: 'utf8'}).trim().split('\n').sort(), [SOURCE_MANIFEST, ...files.map(f => f.name)].sort());
  assert.throws(() => writeTar([{name: '../x', data: Buffer.alloc(0)}]), /Unsafe/);
});

// ---------------------------------------------------------------- runner admission + staging plan

function fakeExecutor({da3 = {state: 'ready', ready: true, detail: 'DA3 TORCH 2.11.0+cu128'}, onExecute} = {}) {
  const calls = [];
  return {calls, config: REMOTE_DEFAULTS, probe: async () => ({}), ensureDa3Runtime: async () => ({...da3, reason: da3.ready ? null : da3RuntimeReason(da3)}),
    execute: async options => { calls.push(options); return onExecute ? onExecute(options) : {outDir: '', provenance: {}, plan: {}}; }};
}
const fakeAssets = {da3Checkpoint: async id => ({path: '/hf/' + id, sha256: DEPTH_MODEL_PROFILES[id].checkpointSha256, bytes: 137}),
  da3Source: () => ({path: '/tmp/da3-src.tar', sha256: 'b'.repeat(64), bytes: 900, files: 93, codeRevision: SMALL.codeRevision})};

test('Depth Anything Run on max refuses with the DA3-specific reason while the runtime installs; nothing runs', async t => {
  const executor = fakeExecutor({da3: {state: 'installing', ready: false, pid: 7, logBytes: 4096}});
  const runner = createRemoteModelRunner({executor, resolveSource: async () => { throw Error('must not resolve'); }, ...fakeAssets});
  assert.equal(runner.depthAnything, true);
  await assert.rejects(runner.run({runId: 'r', spec: {topic: '/cam', modelId: 'da3-small'}, weights: {builtin: true, sha256: SMALL.checkpointSha256}, request: {adapter: 'depth-anything'}, localOut: temporary(t)}),
    e => e.code === 'NN_REMOTE_DA3_INSTALLING' && /DA3 runtime is being installed on scanstation2/.test(e.message));
  assert.equal(executor.calls.length, 0);
  const failed = createRemoteModelRunner({executor: fakeExecutor({da3: {state: 'failed', ready: false, exitCode: 1}}), resolveSource: async () => ({}), ...fakeAssets});
  await assert.rejects(failed.run({runId: 'r', spec: {topic: '/cam', modelId: 'da3-small'}, weights: {builtin: true}, request: {adapter: 'depth-anything'}, localOut: temporary(t)}),
    e => e.code === 'NN_REMOTE_DA3_UNAVAILABLE' && /setup exit 1/.test(e.message));
  // Incomplete local weights (e.g. a half-downloaded DA3-Base) refuse with that reason.
  const partial = createRemoteModelRunner({executor: fakeExecutor(), resolveSource: async () => ({}), ...fakeAssets,
    da3Checkpoint: async () => { throw Object.assign(Error('da3-base weights on this computer are incomplete or differ from the pinned checkpoint'), {code: 'NN_REMOTE_DA3_WEIGHTS'}); }});
  await assert.rejects(partial.run({runId: 'r', spec: {topic: '/cam', modelId: 'da3-base'}, weights: {builtin: true}, request: {adapter: 'depth-anything'}, localOut: temporary(t)}), /incomplete/);
});

test('a local capture sends a frame bundle (all adapters); DA3 adds the pinned source + checkpoint and venv-da3', async t => {
  const dir = temporary(t), file = path.join(dir, 'cap.mcap'); await proxyMcap(file);
  const capture = {id: 'cap', kind: 'mcap', path: file, name: 'cap.mcap'};
  const local = {kind: 'file', localPath: file, name: 'cap.mcap', bytes: fs.statSync(file).size, key: null, note: 'No S3 scan folder'};
  const executor = fakeExecutor(), runner = createRemoteModelRunner({executor, resolveSource: async () => local, ...fakeAssets});
  const spec = {topic: '/cam', modelId: 'da3-small', startSec: 0, durationSec: 0, stride: 3, maxFrames: 0};
  const out = await runner.run({runId: 'r', spec, capture, weights: {builtin: true, path: null, sha256: SMALL.checkpointSha256}, selection: {startNs: '0'}, request: {adapter: 'depth-anything', modelId: 'da3-small', output: 'depth'}, localOut: path.join(dir, 'o')});
  const call = executor.calls[0];
  assert.equal(call.venv, 'venv-da3'); assert.equal(call.weights, null, 'DA3 takes no checkpoint weights field'); assert.equal(call.sourceFile, null, 'the scan itself is not sent');
  assert.equal(call.bundle.frames, 3); assert.deepEqual(readFrameBundle(fs.readFileSync(call.bundle.path)).header.frames.map(f => f.sourceOrdinal), [0, 3, 6]);
  assert.equal(call.depthAnything.checkpoint.sha256, SMALL.checkpointSha256); assert.equal(call.depthAnything.source.sha256, 'b'.repeat(64));
  assert.equal(call.job.request.weights, undefined); assert.equal(call.job.request.device, 'cuda');
  assert.equal(out.source.kind, 'bundle'); assert.match(out.source.note, /sending only the 3 selected frames/);
  // A checkpoint node on a local capture also gets the bundle; an S3 source does not.
  const rf = await createRemoteModelRunner({executor, resolveSource: async () => local}).run({runId: 'r2', spec: {...spec, modelId: 'm.pt'}, capture, weights: {path: '/m/m.pt', sha256: 'a'.repeat(64)}, selection: {}, request: {adapter: 'auto'}, localOut: path.join(dir, 'o2')});
  assert.equal(rf.source.kind, 'bundle'); assert.equal(executor.calls[1].venv, 'venv'); assert.equal(executor.calls[1].depthAnything, null);
  const s3 = {kind: 'url', url: 'https://signed', key: 's/a/scan.bag', name: 'scan.bag', bytes: 9, note: 'full-res'};
  await createRemoteModelRunner({executor, resolveSource: async () => s3}).run({runId: 'r3', spec: {...spec, modelId: 'm.pt'}, capture, weights: {path: '/m/m.pt', sha256: 'a'.repeat(64)}, selection: {}, request: {adapter: 'auto'}, localOut: path.join(dir, 'o3')});
  assert.equal(executor.calls[2].bundle, null);
});

// ---------------------------------------------------------------- executor staging (fake host)

function fakeHost() {
  const calls = [], uploads = {};
  let resultTar = null;
  const run = async (cmd, args) => {
    const command = args.at(-1); calls.push({cmd, command});
    if (cmd === 'scp') {
      const [src, dest] = args.slice(-2);
      if (!src.includes(':') && fs.existsSync(src)) uploads[dest] = fs.readFileSync(src, 'utf8').slice(0, 20000);
      if (src.startsWith('scanstation2:')) fs.writeFileSync(dest, resultTar);
      return {code: 0, stdout: '', stderr: ''};
    }
    if (cmd === 'tar') { execFileSync('tar', args); return {code: 0, stdout: '', stderr: ''}; }
    if (command.startsWith('nvidia-smi')) return {code: 0, stdout: 'NVIDIA GeForce RTX 2080, 610.88, 0, 21, 8192\r\n__APPS__\r\n__SESSIONS__\r\n', stderr: ''};
    if (command.startsWith('mkdir "Q:\\lfs-ref\\scanstation2.lock"')) return {code: 0, stdout: '__LOCKED__\r\n', stderr: ''};
    if (/^if exist ".*python\.exe" \(echo __VENV__\)/.test(command)) return {code: 0, stdout: '__VENV__\r\n', stderr: ''};
    if (/READY/.test(command) && command.startsWith('if exist')) return {code: 0, stdout: '__READY__', stderr: ''};
    // sha256-addressed cache dirs (models\<sha>, da3\src\<sha>, inputs\<sha>) are already staged.
    const cached = command.match(/certutil -hashfile "Q:\\lfs-ref\\nn\\(?:models|da3\\src|inputs)\\([a-f0-9]{64})\\[^\\"]+" SHA256\)$/);
    if (cached) return {code: 0, stdout: `SHA256 hash:\r\n${cached[1]}\r\n`, stderr: ''};
    if (/ split "Q:\\lfs-ref\\nn\\runs\\[^"]+\\out\.tar"/.test(command)) {
      const staging = fs.mkdtempSync(path.join(os.tmpdir(), 'da3-fake-')), out = path.join(staging, 'out');
      fs.mkdirSync(path.join(out, 'prediction'), {recursive: true});
      fs.writeFileSync(path.join(out, 'provenance.json'), JSON.stringify({runtime: {gpu: 'NVIDIA GeForce RTX 2080'}, source: {kind: 'bundle'}}));
      fs.writeFileSync(path.join(out, 'plan.json'), '{"frames":[]}');
      execFileSync('tar', ['-cf', path.join(staging, 'o.tar'), '-C', staging, 'out']); resultTar = fs.readFileSync(path.join(staging, 'o.tar')); fs.rmSync(staging, {recursive: true, force: true});
      return {code: 0, stdout: `__MANIFEST__${JSON.stringify({size: resultTar.length, sha256: sha(resultTar), chunks: [{index: 0, name: 'p00000', offset: 0, length: resultTar.length, sha256: sha(resultTar)}]})}\r\n`, stderr: ''};
    }
    if (command.startsWith('wmic')) return {code: 0, stdout: 'ProcessId = 4242;\r\nReturnValue = 0;', stderr: ''};
    if (command.includes('__EXIT__')) return {code: 0, stdout: '__STATUS__\r\n{"stage":"done","completed":1,"total":1}\r\n__EXIT__\r\n0 \r\n', stderr: ''};
    return {code: 0, stdout: '', stderr: ''};
  };
  return {run, calls, uploads};
}

test('executor stages the bundle, DA3 source and checkpoint by sha256 and names them in job.json; both locks held and released', async t => {
  const dir = temporary(t), macLock = path.join(dir, '.lock'), host = fakeHost();
  const touch = (name, body) => { const f = path.join(dir, name); fs.writeFileSync(f, body); return f; };
  const bundle = {path: touch('frames.arfb', 'B'), sha256: 'c'.repeat(64), bytes: 1, frames: 1};
  const depthAnything = {modelId: 'da3-small', source: {path: touch('src.tar', 'S'), sha256: 'b'.repeat(64)}, checkpoint: {path: touch('model.safetensors', 'W'), sha256: SMALL.checkpointSha256}};
  const job = buildRemoteJob({runId: 'run-da3', source: {kind: 'file', key: null, name: 'cap.mcap', bytes: 900}, topic: '/cam', selection: {}, request: {adapter: 'depth-anything', modelId: 'da3-small', output: 'depth', imgsz: 504}});
  const progress = [];
  const result = await createRemoteNnExecutor({run: host.run, sleep: async () => {}, macLock, runtimeFiles: []}).execute({runId: 'run-da3', job, venv: 'venv-da3', bundle, depthAnything, localOut: path.join(dir, 'out'), onProgress: p => progress.push(p)});
  const uploaded = JSON.parse(Object.entries(host.uploads).find(([dest]) => dest.endsWith('/job.json'))[1]);
  assert.deepEqual(uploaded.source, {kind: 'bundle', key: null, name: 'cap.mcap', bytes: 1, path: `Q:\\lfs-ref\\nn\\inputs\\${'c'.repeat(64)}\\frames.arfb`, sha256: 'c'.repeat(64)});
  assert.deepEqual(uploaded.depthAnything, {sourceTar: `Q:\\lfs-ref\\nn\\da3\\src\\${'b'.repeat(64)}\\da3-src.tar`, sourceSha256: 'b'.repeat(64),
    checkpoint: `Q:\\lfs-ref\\nn\\models\\${SMALL.checkpointSha256}\\model.safetensors`, checkpointSha256: SMALL.checkpointSha256});
  assert.equal(uploaded.request.weights, undefined); assert.equal(uploaded.request.device, 'cuda');
  assert.match(Object.entries(host.uploads).find(([dest]) => dest.endsWith('/run.cmd'))[1], /venv-da3\\Scripts\\python\.exe/);
  assert.equal(result.provenance.venv, 'venv-da3'); assert.equal(result.provenance.depthAnythingStaging.checkpoint.cached, true); assert.equal(result.provenance.bundle.frames, 1);
  assert.ok(progress.some(p => /da3-small checkpoint already on scanstation2/.test(p.stage)), 'checkpoint staging is labelled as such');
  const commands = host.calls.map(c => c.command || '');
  assert.ok(commands.includes('mkdir "Q:\\lfs-ref\\scanstation2.lock" 2>nul && echo __LOCKED__ || echo __HELD__'));
  assert.ok(commands.some(c => /^findstr .*scanstation2\.lock/.test(c)), 'box lock released'); assert.ok(!fs.existsSync(macLock));
});

// ---------------------------------------------------------------- service: DA3 results through the same gate

function da3Remote(dir) {
  const executor = fakeExecutor({onExecute: options => {
    const {header} = readFrameBundle(fs.readFileSync(options.bundle.path)), out = path.join(options.localOut, 'out'), prediction = path.join(out, 'prediction');
    fs.mkdirSync(prediction, {recursive: true});
    const rows = [], frames = [];
    header.frames.forEach((f, i) => {
      const key = String(i + 1).padStart(6, '0'), depth = Buffer.alloc(16); for (let k = 0; k < 4; k++) depth.writeFloatLE(1 + k + i, k * 4);
      const preview = new PNG({width: 2, height: 2}); preview.data.fill(120); const png = PNG.sync.write(preview), input = PNG.sync.write(preview);
      fs.writeFileSync(path.join(prediction, key + '-depth.bin'), depth); fs.writeFileSync(path.join(prediction, key + '-preview.png'), png);
      rows.push({key, width: 2, height: 2, data: key + '-depth.bin', preview: key + '-preview.png', sha256: sha(depth), report: {sourceSha256: sha(input)}});
      frames.push({...f, key, input: `inputs/${key}.png`, width: 2, height: 2, sha256: sha(input)});
    });
    fs.writeFileSync(path.join(prediction, 'result.json'), JSON.stringify({schema: 'arachnid.model-node/v1',
      model: {framework: 'depth-anything-3', task: 'depth', architecture: 'da3-small', classes: [], device: 'cuda', adapter: 'depth-anything', modelId: 'da3-small',
        checkpointSha256: SMALL.checkpointSha256, runtime: {checkpointSha256: SMALL.checkpointSha256, device: 'cuda'}, modelRepository: SMALL.modelRepository, modelRevision: SMALL.modelRevision, codeRevision: SMALL.codeRevision},
      output: {kind: 'depth', encoding: '32FC1', units: 'relative', metric: false}, frames: rows}));
    fs.writeFileSync(path.join(out, 'inputs.json'), JSON.stringify({totalFrames: header.totalFrames, selection: {...header.selection, mode: 'bundle'}, frames}));
    return {outDir: out, provenance: {runtime: {gpu: 'NVIDIA GeForce RTX 2080', driver: '610.88'}, source: {kind: 'bundle'}, host: 'scanstation2', target: 'rtx2080', timings: {}, seconds: 1}, plan: {frames: []}};
  }});
  const local = file => ({kind: 'file', localPath: file, name: 'cap.mcap', bytes: fs.statSync(file).size, key: null, note: 'No S3 scan folder'});
  return {executor, local};
}

test('Run on max Depth Anything is no longer refused: results pass the built-in pinned-checkpoint gate and look like a local run', async t => {
  const root = temporary(t), file = path.join(root, 'cap.mcap'); await proxyMcap(file);
  const capture = {id: 'cap', kind: 'mcap', path: file, name: 'cap.mcap'}, registry = new Map([[capture.id, capture]]), registrations = [];
  const {executor, local} = da3Remote(root);
  const remote = createRemoteModelRunner({executor, resolveSource: async () => local(file), ...fakeAssets});
  const make = runner => createModelNodeService({workRoot: root, remote: runner, getCapture: id => registry.get(id), models: {resolveFile: () => { throw Error('DA3 is built in'); }},
    run: async () => { throw Error('must not run locally'); },
    registerOutput: async item => { registrations.push(item); registry.set(item.id, item); return {id: item.id, kind: item.kind, name: item.name, url: '/api/content/' + item.id}; }});
  const service = make(remote);
  const pending = service.submit({captureId: 'cap', topic: '/cam', adapter: 'depth-anything', modelId: 'da3-small', output: 'depth', outputTopic: '/model/cam/depth', imgsz: 504, startSec: 0.2, durationSec: 0.4, target: 'rtx2080'});
  await Promise.all(service.managedGroup.tasks.values());
  const job = service.get(pending.id);
  assert.equal(job.state, 'done', job.error);
  assert.equal(executor.calls[0].venv, 'venv-da3'); assert.equal(executor.calls[0].job.request.adapter, 'depth-anything');
  assert.deepEqual(job.result.frames.map(f => f.sourceOrdinal), [2, 3, 4, 5]); assert.deepEqual(job.result.frames.map(f => f.alignedGapNs), ['0', '0', '0', '0']);
  assert.equal(job.result.model.checkpointSha256, SMALL.checkpointSha256); assert.equal(job.result.model.target, 'rtx2080'); assert.equal(job.result.outputTopic, '/model/cam/depth');
  assert.match(registrations[0].name, /cap-rtx2080-depth\.mcap$/); assert.match(registrations[0].source, /same capture, selected frames/);
  const recording = await openRecording(service.artifact(job.id, 'output.mcap'));
  try {
    for await (const m of recording.reader.readMessages()) {
      const payload = decodeArachnidPayload('arachnid.model.Image', 'json', m.data);
      assert.equal(payload.encoding, '32FC1'); assert.equal(payload.units, 'relative'); assert.equal(payload.metric, false);
      assert.equal(payload.source.origin, undefined, 'same capture: no full-res marking, same source fields as a local run');
      assert.deepEqual(Object.keys(payload.source).sort(), ['captureId', 'channelId', 'fileSignature', 'inputSha256', 'logTime', 'publishTime', 'sequence', 'sourceOrdinal', 'sourcePayloadSha256', 'timestampNs', 'topic']);
    }
  } finally { await recording.close(); }
  // A runner without DA3 support refuses with a specific reason at submit.
  const old = make({target: TARGET, probe: async () => ({}), run: async () => { throw Error('no'); }});
  assert.throws(() => old.submit({captureId: 'cap', topic: '/cam', adapter: 'depth-anything', modelId: 'da3-small', output: 'depth', target: 'rtx2080'}), e => e.status === 400 && /cannot stage Depth Anything 3/.test(e.message));
});
