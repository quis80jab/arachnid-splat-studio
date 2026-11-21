// Run on max (RTX 2080) + tiling carry-through. No SSH, no GPU: every transport call is faked.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {PNG} from 'pngjs';
import {APP, openRecording} from './weave.mjs';
import {createModelNodeService} from './model-node-service.mjs';
import {createModelNodeReplacementResolver} from './model-node-weave.mjs';
import {decodeArachnidPayload} from './reader/scan-viewer.js';
import {
  parseAdmission, admissionDecision, parseSessions, buildRemoteJob, selectionFor, alignToProxy, acquireMacLock,
  createRemoteNnExecutor, createRemoteModelRunner, createFullScanResolver, buildWrapper, buildPollCommand, remotePaths, remoteVenvFor, scanCacheName, REMOTE_DEFAULTS, TARGET,
} from './model-node-remote.mjs';
import {normalizeTiling, modelNodeRequest, modelNodeDefaults, modelPreviewFrame, modelPreviewTarget, tilingCost, runStageLabel, localRunPercent} from './model-node-state.js';

const {McapWriter} = createRequire(path.join(APP, 'package.json'))('@mcap/core');
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const T = 1_700_000_000_000_000_000n;
const TILING = {grid: [3, 3], overlap: 0.2, merge: 'nms', nmsIou: 0.5, perClassConf: {screw: 0.2}};
function temporary(t) {const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'nn-remote-')); t.after(() => fs.rmSync(dir, {recursive: true, force: true})); return dir;}

// ---------------------------------------------------------------- admission

const IDLE = `NVIDIA GeForce RTX 2080, 610.88, 0, 21, 8192
__APPS__
12348, C:\\Windows\\System32\\LogonUI.exe
10188, C:\\Windows\\System32\\dwm.exe
__SESSIONS__
 SESSIONNAME       USERNAME                 ID  STATE   TYPE        DEVICE
>services                                    0  Disc
 console                                     2  Conn
`;
const BUSY = `NVIDIA GeForce RTX 2080, 610.88, 37, 2100, 8192
__APPS__
5120, C:\\Windows\\explorer.exe
10188, C:\\Windows\\System32\\dwm.exe
7777, C:\\Program Files\\Epic Games\\Launcher.exe
__SESSIONS__
 SESSIONNAME       USERNAME                 ID  STATE   TYPE        DEVICE
>services                                    0  Disc
 console           vfl                       2  Active
`;

test('admission admits only the Windows UI on an idle RTX 2080 and refuses Ben’s active GPU session', () => {
  const idle = parseAdmission(IDLE);
  assert.equal(idle.gpu.name, 'NVIDIA GeForce RTX 2080'); assert.equal(idle.gpu.driver, '610.88');
  assert.deepEqual(idle.apps.map(a => a.image), ['logonui.exe', 'dwm.exe']);
  assert.deepEqual(idle.sessions.map(s => [s.session, s.state]), [['services', 'Disc'], ['console', 'Conn']]);
  assert.equal(admissionDecision(idle).allowed, true);
  const busy = admissionDecision(parseAdmission(BUSY));
  assert.equal(busy.allowed, false); assert.equal(busy.code, 'NN_REMOTE_BUSY');
  assert.match(busy.reason, /^RTX 2080 busy — Ben's session is using the GPU/); assert.match(busy.reason, /vfl/);
  const foreignOnly = admissionDecision(parseAdmission(IDLE.replace('10188, C:\\Windows\\System32\\dwm.exe', '999, C:\\x\\LichtFeld-Studio.exe')));
  assert.equal(foreignOnly.allowed, false); assert.match(foreignOnly.reason, /lichtfeld-studio\.exe already holds a GPU context/);
  assert.equal(admissionDecision(parseAdmission('__APPS__\n__SESSIONS__\n')).code, 'NN_REMOTE_UNAVAILABLE');
  assert.equal(parseSessions(' rdp-tcp#0         vfl                       3  Active  rdpwd')[0].state, 'Active');
});

// ---------------------------------------------------------------- serialization

test('remote job carries the node request, tiling and frame selection; weights/frames are host-side', () => {
  const request = {adapter: 'auto', modelId: 'local/model.pth', output: 'json', imgsz: 640, confidence: 0.3, tiling: TILING, onnx: {}, frames: [1], outDir: '/x', weights: '/mac/model.pth'};
  const source = {kind: 'url', url: 'https://s3/x?sig', key: 'ipad/scan/scan.bag', name: 'scan.bag', bytes: 10, cache: 'Q:\\lfs-ref\\nn\\scans\\a'};
  const frame = buildRemoteJob({runId: 'r1', source, topic: '/cam', selection: selectionFor({frameIndex: 4}, {frameLogTime: '123'}), request, returnInputs: true});
  assert.equal(frame.schema, 'arachnid.nn-remote-job/v1'); assert.deepEqual(frame.selection, {targetNs: '123'});
  assert.deepEqual(frame.request.tiling, TILING); assert.equal(frame.request.device, 'cuda'); assert.equal(frame.request.imgsz, 640);
  for (const key of ['frames', 'outDir', 'weights']) assert.equal(frame.request[key], undefined, key);
  assert.equal(frame.returnInputs, true); assert.equal(frame.source.url, 'https://s3/x?sig');
  const whole = selectionFor({stride: 2, maxFrames: 0}, {window: {startNs: '5', endNs: null}});
  assert.deepEqual(whole, {startNs: '5', endNs: null, stride: 2, maxFrames: 0});
  assert.throws(() => selectionFor({frameIndex: 1}, {frameLogTime: null}), /Proxy frame clock/);
  assert.throws(() => buildRemoteJob({runId: 'r', source: {kind: 'ftp'}, topic: '/x', request}), /presigned URL, a staged file or a frame bundle/);
  const wrapper = buildWrapper(REMOTE_DEFAULTS, 'r1');
  assert.match(wrapper, /Q:\\lfs-ref\\nn\\venv\\Scripts\\python\.exe" -B "Q:\\lfs-ref\\nn\\runs\\r1\\runtime\\nn_remote_job\.py" --job "Q:\\lfs-ref\\nn\\runs\\r1\\job\.json"/);
  assert.match(wrapper, /YOLO_CONFIG_DIR=Q:\\lfs-ref\\nn\\yolo-config/); assert.ok(wrapper.includes('\r\n'));
  assert.throws(() => remotePaths(REMOTE_DEFAULTS, '../x'), /Invalid remote run id/);
  assert.match(buildWrapper(REMOTE_DEFAULTS, 'r1', 'venv-rfdetr-1.11'), /"Q:\\lfs-ref\\nn\\venv-rfdetr-1\.11\\Scripts\\python\.exe" -B /);
  for (const bad of ['venv2', '..\\venv', 'venv-rfdetr-1.11\\..', 'venv-rfdetr-x']) assert.throws(() => remotePaths(REMOTE_DEFAULTS, 'r1', bad), /Invalid remote venv/);
  const rf = v => ({path: '/m.pth', probe: {framework: 'rfdetr', version: v}});
  assert.equal(remoteVenvFor({adapter: 'auto'}, rf('1.11.2')), 'venv-rfdetr-1.11');
  assert.equal(remoteVenvFor({adapter: 'auto'}, rf('1.10.1')), 'venv');
  assert.equal(remoteVenvFor({adapter: 'rfdetr'}, {path: '/m.pth', probe: {}}), 'venv');
  assert.equal(remoteVenvFor({adapter: 'auto'}, {path: '/m.pt', probe: {framework: 'ultralytics', version: '8.4'}}), 'venv');
  assert.match(scanCacheName('ipad-pro-m4/arachnid-x/scan.bag', 4843733699), /^[a-f0-9]{12}-ipad-pro-m4_arachnid-x_scan\.bag$/);
});

test('the browser request carries tiling through Run on max unchanged', () => {
  const config = {...modelNodeDefaults('proxy', '/cam', '00000000-0000-0000-0000-000000000009'), modelId: 'm.pth', tiling: {grid: [3, 3]}};
  const request = modelNodeRequest(config, {preview: true, frameIndex: 7});
  assert.deepEqual(request.tiling, {grid: [3, 3], overlap: 0, merge: 'nms', nmsIou: 0.5, perClassConf: {}}, 'absent fields take the web shim defaults');
  assert.equal(request.maxFrames, 1); assert.equal(request.frameIndex, 7);
  assert.equal(modelNodeRequest({...config, tiling: {grid: [1, 1]}}).tiling, null);
  assert.equal(normalizeTiling({grid: [17, 9]}).error.length > 0, true); assert.equal(normalizeTiling({grid: [2, 2], overlap: 0.5}).error.length > 0, true);
  for (const merge of ['nms', 'concat', 'mean', 'max', 'stitch']) assert.equal(normalizeTiling({grid: [2, 2], merge}).tiling.merge, merge);
  assert.equal(tilingCost({grid: [3, 3]}, 100).passes, 900);
});

// ---------------------------------------------------------------- alignment

test('full-res results align to the proxy timeline by capture clock', () => {
  const proxy = [0, 1, 2, 3].map(i => ({sourceOrdinal: i, logTime: String(T + BigInt(i) * 100_000_000n)}));
  const frames = [T + 10_000_000n, T + 160_000_000n, T + 390_000_000n].map((t, i) => ({sourceOrdinal: i * 7, logTime: String(t), timestampNs: String(t)}));
  const aligned = alignToProxy(frames, proxy);
  assert.deepEqual(aligned.map(f => [f.alignedOrdinal, f.alignedGapNs]), [[0, '10000000'], [2, '-40000000'], [3, '90000000']]);
  const job = {state: 'done', request: {captureId: 'proxy', topic: '/cam'}, result: {alignment: {}, frames: aligned}};
  assert.equal(modelPreviewFrame(job, {captureId: 'proxy', topic: '/cam', frameIndex: 2, timestampNs: String(T + 200_000_000n)}).sourceOrdinal, 7);
  const nearest = modelPreviewFrame(job, {captureId: 'proxy', topic: '/cam', frameIndex: 1, timestampNs: String(T + 100_000_000n)});
  assert.equal(nearest.nearest, true); assert.equal(nearest.sourceOrdinal, 7, 'nearest full-res result by clock (60 ms) when none aligns to this proxy frame');
  assert.equal(modelPreviewFrame(job, {captureId: 'proxy', topic: '/cam', frameIndex: 9, timestampNs: String(T + 5_000_000_000n)}), null);
  const target = modelPreviewTarget(job, {captureId: 'proxy', topic: '/cam', frameIndex: 3}, proxy.map(p => ({t: BigInt(p.logTime)})));
  assert.equal(target.sourceOrdinal, 3); assert.equal(target.fullResOrdinal, 14);
});

// ---------------------------------------------------------------- locks + executor

test('the Mac-side scanstation2 lock refuses a second holder and only its owner releases it', t => {
  const lock = path.join(temporary(t), '.scanstation2.lock');
  const release = acquireMacLock(lock, 'owner-a');
  assert.throws(() => acquireMacLock(lock, 'owner-b'), e => e.code === 'NN_REMOTE_LOCKED' && e.statusCode === 409 && /owner-a/.test(e.message));
  fs.writeFileSync(path.join(lock, 'owner'), 'someone-else\n');
  release(); assert.ok(fs.existsSync(lock), 'a lock re-taken by someone else is not deleted');
  fs.writeFileSync(path.join(lock, 'owner'), 'owner-a\n'); release(); assert.ok(!fs.existsSync(lock));
});

function fakeHost({admission = IDLE, boxHeld = false, exitCode = 0, status = {stage: 'done', completed: 2, total: 2}} = {}) {
  const calls = [], uploads = {};
  let polls = 0, resultTar = null;
  const makeResultTar = async () => {
    const staging = fs.mkdtempSync(path.join(os.tmpdir(), 'nn-fake-out-')), out = path.join(staging, 'out');
    fs.mkdirSync(path.join(out, 'prediction'), {recursive: true});
    fs.writeFileSync(path.join(out, 'provenance.json'), JSON.stringify({runtime: {gpu: 'NVIDIA GeForce RTX 2080', driver: '610.88', torch: '2.11.0+cu128', cudaRuntime: '12.8'}, source: {kind: 'url', sha256: 'f'.repeat(64)}, timings: {running: 1}}));
    fs.writeFileSync(path.join(out, 'plan.json'), JSON.stringify({frames: [{sourceOrdinal: 0, logTime: '1'}]}));
    const {execFileSync} = await import('node:child_process'), tar = path.join(staging, 'out.tar');
    execFileSync('tar', ['-cf', tar, '-C', staging, 'out']); const bytes = fs.readFileSync(tar); fs.rmSync(staging, {recursive: true, force: true});
    return bytes;
  };
  const run = async (cmd, args) => {
    const command = args.at(-1); calls.push({cmd, command, args});
    if (cmd === 'scp') {
      const [src, dest] = args.slice(-2);
      if (!src.includes(':') && fs.existsSync(src) && fs.statSync(src).isFile()) uploads[dest] = fs.readFileSync(src, 'utf8').slice(0, 20000);
      if (src.startsWith('scanstation2:')) fs.writeFileSync(dest, resultTar); // the single results part (tar < one chunk)
      return {code: 0, stdout: '', stderr: ''};
    }
    if (cmd === 'tar') { const {execFileSync} = await import('node:child_process'); execFileSync('tar', args); return {code: 0, stdout: '', stderr: ''}; }
    if (command.startsWith('nvidia-smi')) return {code: 0, stdout: admission, stderr: ''};
    if (command.startsWith('mkdir "Q:\\lfs-ref\\scanstation2.lock"')) return {code: 0, stdout: boxHeld ? '__HELD__\r\n' : '__LOCKED__\r\n', stderr: ''};
    if (command.startsWith('type "Q:\\lfs-ref\\scanstation2.lock\\owner"')) return {code: 0, stdout: 'studio-nn other-run\r\n', stderr: ''};
    if (/^if exist ".*python\.exe" \(echo __VENV__\)/.test(command)) return {code: 0, stdout: '__VENV__\r\n', stderr: ''};
    if (/READY/.test(command) && command.startsWith('if exist')) return {code: 0, stdout: '__READY__', stderr: ''};
    if (/certutil -hashfile "Q:\\lfs-ref\\nn\\models\\a{64}\\[^\\"]+" SHA256\)$/.test(command)) return {code: 0, stdout: `SHA256 hash of x:\r\n${'a'.repeat(64)}\r\nCertUtil: -hashfile command completed successfully.\r\n`, stderr: ''};
    if (/ -B ".*nn_chunks\.py" split "Q:\\lfs-ref\\nn\\runs\\[^"]+\\out\.tar"/.test(command)) {
      resultTar = await makeResultTar();
      return {code: 0, stdout: `__MANIFEST__${JSON.stringify({size: resultTar.length, sha256: sha(resultTar), chunks: [{index: 0, name: 'p00000', offset: 0, length: resultTar.length, sha256: sha(resultTar)}]})}\r\n`, stderr: ''};
    }
    if (command.startsWith('wmic')) return {code: 0, stdout: 'ProcessId = 4242;\r\nReturnValue = 0;', stderr: ''};
    if (command.includes('__EXIT__')) { polls++; return {code: 0, stdout: `__STATUS__\r\n${JSON.stringify(polls < 2 ? {stage: 'running', completed: 1, total: 2} : status)}\r\n__EXIT__\r\n${polls < 2 ? '' : exitCode + ' \r\n'}`, stderr: ''}; }
    return {code: 0, stdout: '', stderr: ''};
  };
  return {run, calls, uploads};
}

test('executor refuses a busy RTX 2080 before taking the box lock, and always releases the Mac lock', async t => {
  const dir = temporary(t), macLock = path.join(dir, '.lock'), host = fakeHost({admission: BUSY});
  const executor = createRemoteNnExecutor({run: host.run, sleep: async () => {}, macLock, runtimeFiles: []});
  await assert.rejects(executor.execute({runId: 'r1', job: {request: {}}, localOut: path.join(dir, 'out')}), e => e.code === 'NN_REMOTE_BUSY' && /RTX 2080 busy/.test(e.message));
  assert.ok(!host.calls.some(c => /scanstation2\.lock/.test(c.command || '')), 'no box lock while refused');
  assert.ok(!host.calls.some(c => (c.command || '').startsWith('wmic')), 'nothing launched');
  assert.ok(!fs.existsSync(macLock));
  const held = fakeHost({boxHeld: true});
  await assert.rejects(createRemoteNnExecutor({run: held.run, sleep: async () => {}, macLock, runtimeFiles: []}).execute({runId: 'r2', job: {request: {}}, localOut: path.join(dir, 'o2')}),
    e => e.code === 'NN_REMOTE_LOCKED' && /other-run/.test(e.message));
  assert.ok(!fs.existsSync(macLock));
  fs.mkdirSync(macLock); fs.writeFileSync(path.join(macLock, 'owner'), 'oracle poller\n');
  const idle = fakeHost();
  await assert.rejects(createRemoteNnExecutor({run: idle.run, sleep: async () => {}, macLock, runtimeFiles: []}).execute({runId: 'r3', job: {request: {}}, localOut: path.join(dir, 'o3')}),
    e => e.code === 'NN_REMOTE_LOCKED' && /oracle poller/.test(e.message));
  assert.equal(idle.calls.length, 0, 'a held Mac lock refuses before any SSH');
  assert.ok(fs.existsSync(macLock), 'someone else’s lock is left alone');
});

test('executor stages the job with tiling, launches detached, polls, returns results, cleans up and releases both locks', async t => {
  const dir = temporary(t), macLock = path.join(dir, '.lock'), host = fakeHost(), progress = [];
  const weights = path.join(dir, 'model.pth'); fs.writeFileSync(weights, 'w');
  const executor = createRemoteNnExecutor({run: host.run, sleep: async () => {}, macLock});
  const job = buildRemoteJob({runId: 'run-1', source: {kind: 'url', url: 'https://signed', key: 'k/s/scan.bag', name: 'scan.bag', bytes: 9, cache: 'Q:\\c'}, topic: '/cam',
    selection: {targetNs: '5'}, request: {adapter: 'auto', modelId: 'm', output: 'json', imgsz: 640, confidence: 0.25, tiling: TILING}, returnInputs: true});
  const result = await executor.execute({runId: 'run-1', job, weights: {path: weights, sha256: 'a'.repeat(64), name: 'model.pth'}, localOut: path.join(dir, 'out'), onProgress: p => progress.push(p)});
  assert.equal(result.provenance.runtime.gpu, 'NVIDIA GeForce RTX 2080'); assert.equal(result.provenance.remotePid, 4242); assert.ok(fs.existsSync(path.join(result.outDir, 'prediction')));
  const uploaded = JSON.parse(Object.entries(host.uploads).find(([dest]) => dest.endsWith('/job.json'))[1]);
  assert.deepEqual(uploaded.request.tiling, TILING); assert.deepEqual(uploaded.selection, {targetNs: '5'});
  assert.equal(uploaded.request.weights, 'Q:\\lfs-ref\\nn\\models\\' + 'a'.repeat(64) + '\\model.pth'); assert.equal(uploaded.request.device, 'cuda');
  const commands = host.calls.map(c => c.command || '');
  assert.ok(commands.some(c => c.startsWith('wmic process call create "cmd /c Q:\\lfs-ref\\nn\\runs\\run-1\\run.cmd"')));
  assert.ok(commands.some(c => c === 'rmdir /s /q "Q:\\lfs-ref\\nn\\runs\\run-1"'), 'remote run dir removed');
  assert.ok(commands.some(c => /^findstr \/b \/c:"studio-nn run-1 .*scanstation2\.lock\\owner" >nul 2>&1 && rmdir \/s \/q "Q:\\lfs-ref\\scanstation2\.lock"$/.test(c)), 'box lock released only when we own it');
  assert.ok(commands.includes('mkdir "Q:\\lfs-ref\\scanstation2.lock" 2>nul && echo __LOCKED__ || echo __HELD__'), 'atomic mkdir acquire');
  assert.ok(commands.some(c => /^\(echo studio-nn run-1 [^)]*\)> "Q:\\lfs-ref\\scanstation2\.lock\\owner"$/.test(c)), 'owner written by its own command, no trailing space');
  assert.ok(!commands.some(c => c.startsWith('taskkill')), 'never kills on success');
  assert.ok(!fs.existsSync(macLock));
  assert.ok(progress.some(p => p.phase === 'running' && p.completed === 1), 'live progress before the exit sentinel');
  assert.ok(progress.some(p => p.phase === 'done' && p.completed === 2));
  assert.equal(buildPollCommand(REMOTE_DEFAULTS, 'run-1'), 'echo __STATUS__& (if exist "Q:\\lfs-ref\\nn\\runs\\run-1\\status.json" type "Q:\\lfs-ref\\nn\\runs\\run-1\\status.json")& echo __EXIT__& (if exist "Q:\\lfs-ref\\nn\\runs\\run-1\\exit.code" type "Q:\\lfs-ref\\nn\\runs\\run-1\\exit.code")');
});

test('a failing remote job reports its error, kills only the process it started, and releases locks', async t => {
  const dir = temporary(t), macLock = path.join(dir, '.lock');
  const host = fakeHost({exitCode: 2, status: {state: 'failed', error: 'JobError: the full-res scan has no topic /cam'}});
  const executor = createRemoteNnExecutor({run: host.run, sleep: async () => {}, macLock, runtimeFiles: []});
  await assert.rejects(executor.execute({runId: 'run-2', job: buildRemoteJob({runId: 'run-2', source: {kind: 'file'}, topic: '/cam', selection: {}, request: {}}), localOut: path.join(dir, 'o')}),
    e => e.code === 'NN_REMOTE_FAILED' && /has no topic \/cam/.test(e.message));
  const commands = host.calls.map(c => c.command || '');
  assert.ok(commands.includes('taskkill /PID 4242 /T /F')); assert.ok(!fs.existsSync(macLock));
});

test('a dropped link during polling reconnects; a link that stays down fails clearly; locks are still released', async t => {
  const dir = temporary(t), macLock = path.join(dir, '.lock'), job = buildRemoteJob({runId: 'run-3', source: {kind: 'url', url: 'u', key: 'k', name: 'n', bytes: 1, cache: 'Q:\\c'}, topic: '/cam', selection: {}, request: {}});
  const drop = {code: 255, stdout: '', stderr: 'client_loop: send disconnect: Broken pipe', timedOut: false};
  const flaky = fakeHost(), base = flaky.run; let pollDrops = 3, releaseDrops = 2;
  flaky.run = async (cmd, args) => {
    const c = args.at(-1) || '';
    if (c.includes('__EXIT__') && pollDrops-- > 0) { flaky.calls.push({cmd, command: c}); return drop; }
    if (c.startsWith('findstr') && releaseDrops-- > 0) { flaky.calls.push({cmd, command: c}); return drop; }
    return base(cmd, args);
  };
  const progress = [];
  const result = await createRemoteNnExecutor({run: flaky.run, sleep: async () => {}, macLock, runtimeFiles: []}).execute({runId: 'run-3', job, localOut: path.join(dir, 'o'), onProgress: p => progress.push(p)});
  assert.equal(result.provenance.remotePid, 4242);
  assert.equal(progress.filter(p => p.linkDrop && /dropped · reconnecting \(\d+\/15\)/.test(p.stage)).length, 3);
  assert.equal(flaky.calls.filter(c => (c.command || '').startsWith('findstr')).length, 3, 'box lock release retried through the drop');
  assert.ok(!flaky.calls.some(c => (c.command || '').startsWith('taskkill')));
  const dead = fakeHost(), deadBase = dead.run;
  dead.run = async (cmd, args) => (args.at(-1) || '').includes('__EXIT__') ? drop : deadBase(cmd, args);
  await assert.rejects(createRemoteNnExecutor({run: dead.run, sleep: async () => {}, macLock, runtimeFiles: [], maxPollMisses: 4}).execute({runId: 'run-4', job, localOut: path.join(dir, 'o4')}),
    e => e.code === 'NN_REMOTE_SSH_LOST' && /4 polls in a row failed/.test(e.message));
  assert.ok(!fs.existsSync(macLock));
});

// ---------------------------------------------------------------- service integration (fake host)

async function proxyMcap(file, count = 6) {
  const parts = []; let position = 0n;
  const writer = new McapWriter({writable: {position: () => position, write: async bytes => {parts.push(Buffer.from(bytes)); position += BigInt(bytes.length);}},
    useChunks: true, useChunkIndex: true, useMessageIndex: true, useStatistics: true, useSummaryOffsets: true});
  await writer.start({profile: 'arachnid', library: 'nn-remote-fixture'});
  const schemaId = await writer.registerSchema({name: 'arachnid.sensor.ColorImage', encoding: 'jsonschema', data: Buffer.from('{}')});
  const channelId = await writer.registerChannel({topic: '/cam', messageEncoding: 'json', schemaId, metadata: new Map()});
  for (let i = 0; i < count; i++) await writer.addMessage({channelId, sequence: i, logTime: T + BigInt(i) * 100_000_000n, publishTime: T + BigInt(i) * 100_000_000n,
    data: Buffer.from(JSON.stringify({width: 2, height: 2, encoding: 'rgb8', step: 6, data: Buffer.alloc(12, 40).toString('base64')}))});
  await writer.end(); fs.writeFileSync(file, Buffer.concat(parts));
}
/** Stands in for scanstation2: 4x4 "full-res" frames at 50 ms, runtime-shaped predictions. */
function fakeRemote({calls = [], fail = null} = {}) {
  return {target: TARGET, probe: async () => ({...TARGET, available: true, admitted: true}),
    async run(options) {
      calls.push(structuredClone({...options, signal: undefined, onProgress: undefined}));
      if (fail) throw fail;
      options.onProgress({phase: 'downloading', stage: 'fetching', bytesDone: 5, bytesTotal: 10});
      const out = path.join(options.localOut, 'out'), prediction = path.join(out, 'prediction'), inputs = path.join(out, 'inputs');
      fs.mkdirSync(prediction, {recursive: true}); fs.mkdirSync(inputs, {recursive: true});
      const times = options.selection.targetNs ? [BigInt(options.selection.targetNs) + 20_000_000n] : [0n, 1n, 2n, 3n].map(i => T + i * 150_000_000n);
      const frames = [], rows = [];
      options.onProgress({phase: 'running', stage: 'model on the RTX 2080', completed: 0, total: times.length, plan: {frames: times.map((t, i) => ({sourceOrdinal: i, logTime: String(t)}))}});
      times.forEach((t, i) => {
        const key = String(i + 1).padStart(6, '0'), image = new PNG({width: 4, height: 4}); image.data.fill(90);
        const input = PNG.sync.write(image); fs.writeFileSync(path.join(inputs, key + '.png'), input);
        const json = options.request.output === 'json', name = key + (json ? '.json' : '.png');
        const data = json ? Buffer.from(JSON.stringify({predictions: [{name: 'screw', class: 0, confidence: 0.9, box: {x1: 0, y1: 0, x2: 2, y2: 2}}]})) : input;
        fs.writeFileSync(path.join(prediction, name), data); fs.writeFileSync(path.join(prediction, key + '-preview.png'), input);
        rows.push({key, width: 4, height: 4, data: name, preview: key + '-preview.png', sha256: sha(data), report: {sourceSha256: sha(input), tiling: options.request.tiling ? {tiles: 9} : undefined}});
        frames.push({sourceOrdinal: 10 + i, channelId: 3, timestampNs: String(t), logTime: String(t), publishTime: String(t), sequence: i, sourcePayloadSha256: 'e'.repeat(64),
          key, input: `inputs/${key}.png`, width: 4, height: 4, sha256: sha(input)});
      });
      fs.writeFileSync(path.join(prediction, 'result.json'), JSON.stringify({schema: 'arachnid.model-node/v1',
        model: {framework: 'fixture', task: 'segment', architecture: 'rfdetr-fixture', classes: ['screw'], device: 'cuda:0', weightsSha256: options.weights.sha256, tiling: options.request.tiling},
        output: options.request.output === 'json' ? {kind: 'json', encoding: 'json', units: 'unitless', metric: false} : {kind: 'overlay', encoding: 'png', units: 'rgb', metric: false}, frames: rows}));
      fs.writeFileSync(path.join(out, 'inputs.json'), JSON.stringify({totalFrames: 400, selection: {windowFrames: times.length}, frames}));
      const provenance = {runtime: {gpu: 'NVIDIA GeForce RTX 2080', driver: '610.88', torch: '2.11.0+cu128'}, source: {kind: 'url', sha256: 'c'.repeat(64)}, timings: {running: 2}, seconds: 3, host: 'scanstation2', target: 'rtx2080'};
      return {outDir: out, provenance, plan: {frames: []}, source: {kind: 'url', key: 'ipad/scan/scan.bag', name: 'scan.bag', bytes: 10, note: 'full-res scan.bag'}};
    }};
}
async function remoteService(t, remote) {
  const root = temporary(t), file = path.join(root, 'proxy.mcap'), weights = path.join(root, 'model.pth');
  await proxyMcap(file); fs.writeFileSync(weights, 'weights');
  const capture = {id: 'proxy', kind: 'mcap', path: file, name: 'scan-mobile.mcap'}, registry = new Map([[capture.id, capture]]), registrations = [];
  const service = createModelNodeService({workRoot: root, remote, getCapture: id => registry.get(id),
    models: {resolveFile: id => ({id, path: weights, bytes: fs.statSync(weights).size, mtime: fs.statSync(weights).mtimeMs, probe: {ok: true, framework: 'rfdetr'}})},
    run: async () => { throw Error('a Run on max job must not run the local runtime'); },
    registerOutput: async item => { registrations.push(item); registry.set(item.id, item); return {id: item.id, kind: item.kind, name: item.name, url: '/api/content/' + item.id}; }});
  const finish = async job => { await Promise.all(service.managedGroup.tasks.values()); return service.get(job.id); };
  return {service, finish, registrations, registry, capture};
}

test('Run on max frame: request + tiling reach the RTX 2080, results pass the same gate and align to the proxy', async t => {
  const calls = [], f = await remoteService(t, fakeRemote({calls}));
  const pending = f.service.submit({captureId: 'proxy', topic: '/cam', modelId: 'rfdetr.pth', output: 'json', maxFrames: 1, frameIndex: 3, device: 'mps', tiling: TILING, target: 'rtx2080'});
  assert.equal(pending.remote.id, 'rtx2080'); assert.equal(pending.request.device, 'auto', 'this computer’s device does not apply on the 2080');
  const job = await f.finish(pending);
  assert.equal(job.state, 'done', job.error);
  assert.equal(calls.length, 1); assert.deepEqual(calls[0].request.tiling, TILING); assert.equal(calls[0].request.output, 'json');
  assert.deepEqual(calls[0].selection, {targetNs: String(T + 300_000_000n)}, 'the proxy frame clock selects the full-res frame');
  assert.equal(calls[0].returnInputs, true);
  assert.equal(job.result.remote.runtime.gpu, 'NVIDIA GeForce RTX 2080'); assert.equal(job.result.remote.source.key, 'ipad/scan/scan.bag');
  assert.deepEqual(job.result.tiling, TILING); assert.deepEqual(job.result.model.tiling, TILING); assert.equal(job.result.model.target, 'rtx2080');
  assert.equal(job.result.frames[0].sourceOrdinal, 10); assert.equal(job.result.frames[0].alignedOrdinal, 3); assert.equal(job.result.frames[0].alignedGapNs, '20000000');
  assert.match(f.registrations[0].name, /scan-mobile-fullres-json\.mcap$/); assert.match(f.registrations[0].source, /RTX 2080/);
  const recording = await openRecording(f.service.artifact(job.id, 'output.mcap'));
  try {
    for await (const m of recording.reader.readMessages()) {
      const payload = decodeArachnidPayload('arachnid.model.Prediction', 'json', m.data);
      assert.equal(payload.source.origin, 'full-res'); assert.equal(payload.source.fullRes.key, 'ipad/scan/scan.bag'); assert.equal(payload.source.sourceOrdinal, 10);
    }
    const metadata = [];
    for await (const record of recording.reader.readMetadata({name: 'arachnid.model-node.provenance'})) metadata.push(record);
    assert.equal(metadata[0].metadata.get('target'), 'rtx2080'); assert.equal(metadata[0].metadata.get('tiling'), JSON.stringify(TILING));
    assert.match(metadata[0].metadata.get('runtime'), /RTX 2080/); assert.match(metadata[0].metadata.get('fullResSource'), /scan\.bag/);
  } finally { await recording.close(); }
  const plan = f.service.plan(job.id);
  assert.equal(plan.target, 'rtx2080'); assert.equal(plan.source, 'full-res'); assert.deepEqual(plan.logTimes, [String(T + 320_000_000n)]);
  // Annotation nodes read the returned full-res frames (JSON runs return their inputs).
  assert.ok(fs.existsSync(f.service.artifact(job.id, 'inputs/000001.png')));
  assert.equal((await f.service.validate(job.id)).state, 'done');
});

test('Run on max whole topic: the proxy window becomes absolute clocks; full-res frames align nearest', async t => {
  const calls = [], f = await remoteService(t, fakeRemote({calls}));
  const job = await f.finish(f.service.submit({captureId: 'proxy', topic: '/cam', modelId: 'rfdetr.pth', output: 'overlay', startSec: 0.1, durationSec: 0.4, stride: 2, target: 'rtx2080'}));
  assert.equal(job.state, 'done', job.error);
  assert.deepEqual(calls[0].selection, {startNs: String(T + 100_000_000n), endNs: String(T + 500_000_000n), stride: 2, maxFrames: 0});
  assert.equal(calls[0].request.tiling, null); assert.equal(calls[0].returnInputs, false);
  assert.deepEqual(job.result.frames.map(f => f.alignedOrdinal), [0, 1, 3, 4], 'nearest proxy frame; exact ties keep the earlier frame');
  assert.equal(job.result.coverage, 'partial'); assert.equal(job.result.windowComplete, false);
  assert.throws(() => f.service.artifact(job.id, 'inputs/000001.png'), /Unknown model-node artifact/, 'overlay runs do not bring source frames back');
  const resolve = createModelNodeReplacementResolver({getJob: id => ({...f.service.get(id), _proof: {frames: []}}), getCapture: id => f.registry.get(id), validateJob: async () => {}});
  await assert.rejects(resolve({sources: [{id: 'proxy', topics: ['/cam'], prefix: ''}], replacements: [{runId: job.id, sourceId: 'proxy', sourceTopic: '/cam'}]}), /full-res Run on max result/);
});

test('a busy RTX 2080 fails the job with its reason; tiling is validated before anything runs', async t => {
  const busy = Object.assign(Error('RTX 2080 busy — Ben\'s session is using the GPU (vfl active; explorer.exe)'), {code: 'NN_REMOTE_BUSY', statusCode: 409});
  const f = await remoteService(t, fakeRemote({fail: busy}));
  const job = await f.finish(f.service.submit({captureId: 'proxy', topic: '/cam', modelId: 'rfdetr.pth', target: 'rtx2080'}));
  assert.equal(job.state, 'failed'); assert.equal(job.remote.phase, 'busy'); assert.match(job.error, /RTX 2080 busy/);
  assert.throws(() => f.service.submit({captureId: 'proxy', topic: '/cam', modelId: 'rfdetr.pth', tiling: {grid: [3, 3], overlap: 0.9}}), e => e.status === 400 && /overlap/.test(e.message));
  assert.throws(() => f.service.submit({captureId: 'proxy', topic: '/cam', modelId: 'rfdetr.pth', target: 'cloud'}), /Unsupported run target/);
});

test('the full-scan resolver picks the largest recording of the S3 folder and falls back to the local capture', async t => {
  const dir = temporary(t), file = path.join(dir, 'scan-mobile.bag'); fs.writeFileSync(file, 'x');
  const {pickMaxSibling} = await import('./model-node-max-source.mjs');
  const resolve = createFullScanResolver({discover: async () => ({target: {name: 'scan.bag'}}), pickMax: pickMaxSibling, presign: async id => ({url: 'https://signed/' + id}),
    listS3: async () => [{id: 's/a/scan-mobile.bag', name: 'scan-mobile.bag', bytes: 1}, {id: 's/a/scan.bag', name: 'scan.bag', bytes: 900}, {id: 's/a/scan-preview.bag', name: 'scan-preview.bag', bytes: 90}]});
  const found = await resolve({id: 'p', siteId: 's', scanId: 'a', path: file, name: 'scan-mobile.bag'});
  assert.deepEqual([found.kind, found.key, found.url, found.bytes], ['url', 's/a/scan.bag', 'https://signed/s/a/scan.bag', 900]);
  const local = await resolve({id: 'p', path: file, name: 'scan-mobile.bag'});
  assert.equal(local.kind, 'file'); assert.equal(local.localPath, file); assert.match(local.note, /No S3 scan folder/);
  const runner = createRemoteModelRunner({executor: {config: REMOTE_DEFAULTS, probe: async () => ({}), execute: async options => ({outDir: '', provenance: {}, plan: {}, options})}, resolveSource: async () => found});
  const out = await runner.run({runId: 'r', spec: {topic: '/cam'}, weights: {path: '/m/model.pth', sha256: 'a'}, selection: {}, request: {tiling: TILING}, localOut: dir});
  assert.equal(out.source.key, 's/a/scan.bag'); assert.equal(out.options.job.source.cache, 'Q:\\lfs-ref\\nn\\scans\\' + scanCacheName('s/a/scan.bag', 900));
  assert.deepEqual(out.options.job.request.tiling, TILING); assert.equal(out.options.sourceFile, null);
  assert.equal(out.options.venv, 'venv');
  const steps = [];
  const rf = await runner.run({runId: 'r', spec: {topic: '/cam'}, weights: {path: '/m/rust.pth', sha256: 'a', probe: {framework: 'rfdetr', version: '1.11.2'}}, selection: {}, request: {adapter: 'auto'}, localOut: dir, onProgress: p => steps.push(p.stage)});
  assert.equal(rf.options.venv, 'venv-rfdetr-1.11'); assert.ok(steps.some(s => /runs in venv-rfdetr-1\.11/.test(s)));
});

test('executor runs an RF-DETR 1.11 checkpoint in its own venv and refuses when that venv is missing', async t => {
  const dir = temporary(t), macLock = path.join(dir, '.lock'), host = fakeHost();
  const weights = path.join(dir, 'rust.pth'); fs.writeFileSync(weights, 'w');
  const job = buildRemoteJob({runId: 'run-rf', source: {kind: 'url', url: 'https://signed', key: 'k', name: 'scan.bag', bytes: 9, cache: 'Q:\\c'}, topic: '/cam', selection: {targetNs: '5'}, request: {adapter: 'auto', output: 'json'}});
  const result = await createRemoteNnExecutor({run: host.run, sleep: async () => {}, macLock}).execute({runId: 'run-rf', job, venv: 'venv-rfdetr-1.11', weights: {path: weights, sha256: 'a'.repeat(64), name: 'rust.pth'}, localOut: path.join(dir, 'out')});
  assert.equal(result.provenance.venv, 'venv-rfdetr-1.11');
  const wrapper = Object.entries(host.uploads).find(([dest]) => dest.endsWith('/run.cmd'))[1];
  assert.match(wrapper, /"Q:\\lfs-ref\\nn\\venv-rfdetr-1\.11\\Scripts\\python\.exe" -B /);
  assert.ok(host.calls.some(c => c.command === 'if exist "Q:\\lfs-ref\\nn\\venv-rfdetr-1.11\\Scripts\\python.exe" (echo __VENV__)'));
  const missing = fakeHost(), base = missing.run;
  missing.run = async (cmd, args) => /venv-rfdetr-1\.11.*__VENV__/.test(args.at(-1) || '') ? {code: 0, stdout: '', stderr: ''} : base(cmd, args);
  await assert.rejects(createRemoteNnExecutor({run: missing.run, sleep: async () => {}, macLock}).execute({runId: 'run-rf2', job, venv: 'venv-rfdetr-1.11', localOut: path.join(dir, 'o2')}),
    e => e.code === 'NN_REMOTE_UNAVAILABLE' && /no venv-rfdetr-1\.11 runtime/.test(e.message) && /setup-venv-rfdetr-1\.11\.cmd/.test(e.message));
  assert.ok(!missing.calls.some(c => (c.command || '').startsWith('wmic')), 'nothing launched'); assert.ok(!fs.existsSync(macLock));
  assert.ok(missing.calls.some(c => /^findstr .*scanstation2\.lock/.test(c.command || '')), 'box lock released');
});

test('progress labels map runtime NDJSON stages and local runs report a monotone percentage', () => {
  assert.equal(runStageLabel('progress'), 'Running model'); assert.equal(runStageLabel('model'), 'Loading model'); assert.equal(runStageLabel('Verified'), 'Verified');
  const steps = [{stage: 'Reading selected topic'}, {stage: 'Extracting native image', completed: 50, total: 167}, {stage: 'model', completed: 0, total: 167},
    {stage: 'progress', completed: 80, total: 167}, {stage: 'progress', completed: 167, total: 167}, {stage: 'Writing and reopening indexed MCAP'}, {state: 'done'}];
  const values = steps.map(localRunPercent);
  assert.deepEqual(values.map(Math.round), [2, 9, 30, 61, 95, 97, 100]);
});
