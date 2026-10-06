// Chunked, resumable, verified staging to/from scanstation2. No SSH: a fake cmd.exe box keeps
// files in memory and answers the exact command shapes remote-staging.mjs sends.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {
  planChunks, partName, backoffDelay, parseCertutil, parsePartListing, buildPartListingCommand, buildAssembleCommands, buildHashCommand,
  parseManifest, createResumableTransfer, fileSha256, STAGING_DEFAULTS,
} from './remote-staging.mjs';

const sha = b => createHash('sha256').update(b).digest('hex');
function temporary(t) {const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'nn-stage-test-')); t.after(() => fs.rmSync(dir, {recursive: true, force: true})); return dir;}
const certutil = (file, buf) => `SHA256 hash of ${file}:\r\n${sha(buf)}\r\nCertUtil: -hashfile command completed successfully.\r\n`;
const norm = p => p.replace(/\//g, '\\');

/** In-memory scanstation2. `faults.scp(n, src, dest)` may return a failure result or {partial: bytes}. */
function fakeBox({faults = {}} = {}) {
  const files = new Map(), log = [];
  let scpCount = 0, sshCount = 0;
  const ok = (stdout = '') => ({code: 0, stdout, stderr: '', timedOut: false});
  const ssh = async (command, opts = {}) => {
    sshCount++; log.push({kind: 'ssh', command, timeoutMs: opts.timeoutMs});
    const fault = faults.ssh?.(sshCount, command); if (fault) return fault;
    let m;
    if ((m = command.match(/^\(if exist "([^"]+)" certutil -hashfile "\1" SHA256\)$/))) return ok(files.has(m[1]) ? certutil(m[1], files.get(m[1])) : '');
    if ((m = command.match(/^\(if not exist "([^"]+)" mkdir "\1"\) & for %F in \("\1\\p\*"\)/))) {
      let out = ''; const prefix = m[1] + '\\';
      for (const [k, v] of [...files].filter(([k]) => k.startsWith(prefix) && /\\p\d{5}$/.test(k)).sort()) out += `__PART__ ${k.slice(prefix.length)} ${v.length}\r\n${certutil(k, v)}`;
      return {code: out ? 0 : 1, stdout: out, stderr: '', timedOut: false};
    }
    if ((m = command.match(/^cd \/d "([^"]+)" && copy \/b \/y (.+) "([^"]+)" >nul$/))) {
      const [, dir, list, dest] = m, names = list.split('+').map(s => s.replace(/"/g, ''));
      const bufs = names.map(n => n.includes('\\') ? files.get(n) : files.get(dir + '\\' + n));
      if (bufs.some(b => !b)) return {code: 1, stdout: 'The system cannot find the file specified.', stderr: '', timedOut: false};
      files.set(dest, Buffer.concat(bufs)); return ok('        1 file(s) copied.');
    }
    if ((m = command.match(/^type nul > "([^"]+)"$/))) { files.set(m[1], Buffer.alloc(0)); return ok(); }
    if ((m = command.match(/^move \/y "([^"]+)" "([^"]+)" >nul && rmdir \/s \/q "([^"]+)"$/))) {
      files.set(m[2], files.get(m[1])); files.delete(m[1]);
      for (const k of [...files.keys()]) if (k.startsWith(m[3] + '\\')) files.delete(k);
      return ok();
    }
    if ((m = command.match(/^rmdir \/s \/q "([^"]+)"$/))) { for (const k of [...files.keys()]) if (k.startsWith(m[1] + '\\')) files.delete(k); return ok(); }
    if ((m = command.match(/^"[^"]+" -B "[^"]+" split "([^"]+)" "([^"]+)" (\d+)$/))) {
      const data = files.get(m[1]), n = Number(m[3]), chunks = [];
      for (let o = 0, i = 0; o < data.length; o += n, i++) { const part = data.subarray(o, o + n); files.set(`${m[2]}\\${partName(i)}`, part); chunks.push({index: i, name: partName(i), offset: o, length: part.length, sha256: sha(part)}); }
      return ok(`__MANIFEST__${JSON.stringify({size: data.length, sha256: sha(data), chunkBytes: n, chunks})}\r\n`);
    }
    return {code: 1, stdout: '', stderr: `fake box: unknown command ${command}`, timedOut: false};
  };
  const scp = async (src, dest, opts = {}) => {
    scpCount++; log.push({kind: 'scp', src, dest, timeoutMs: opts.timeoutMs});
    const upload = dest.startsWith('scanstation2:');
    const fault = faults.scp?.(scpCount, src, dest);
    if (upload) {
      const key = norm(dest.slice('scanstation2:'.length)), data = fs.readFileSync(src);
      if (fault?.partial != null) { files.set(key, data.subarray(0, fault.partial)); return {code: 255, stdout: '', stderr: 'client_loop: send disconnect: Broken pipe', timedOut: false}; }
      if (fault?.corrupt) { const bad = Buffer.from(data); bad[0] ^= 0xff; files.set(key, bad); return {code: 0, stdout: '', stderr: '', timedOut: false}; }
      if (fault) return fault;
      files.set(key, data); return {code: 0, stdout: '', stderr: '', timedOut: false};
    }
    const key = norm(src.slice('scanstation2:'.length)), data = files.get(key);
    if (fault?.partial != null) { fs.writeFileSync(dest, data.subarray(0, fault.partial)); return {code: 255, stdout: '', stderr: 'Connection reset', timedOut: false}; }
    if (fault?.corrupt) { const bad = Buffer.from(data); bad[0] ^= 0xff; fs.writeFileSync(dest, bad); return {code: 0, stdout: '', stderr: '', timedOut: false}; }
    if (fault) return fault;
    fs.writeFileSync(dest, data); return {code: 0, stdout: '', stderr: '', timedOut: false};
  };
  return {files, log, ssh, scp, get scpCount() { return scpCount; }};
}
const DIR = 'Q:\\lfs-ref\\nn\\models\\' + 'a'.repeat(64);
function transfer(box, extra = {}) {
  const sleeps = [];
  const t = createResumableTransfer({ssh: box.ssh, scp: box.scp, host: 'scanstation2', sleep: async ms => { sleeps.push(ms); }, chunkBytes: 1000, ...extra});
  return Object.assign(t, {sleeps});
}
function localFile(t, bytes = 4500) {const dir = temporary(t), file = path.join(dir, 'model.pth'), data = Buffer.from(Array.from({length: bytes}, (_, i) => (i * 7 + 3) & 255)); fs.writeFileSync(file, data); return {file, data, sha: sha(data)};}

// ---------------------------------------------------------------- planning + parsing

test('chunk planning covers the file exactly; backoff grows and caps', () => {
  assert.deepEqual(planChunks(2500, 1000).map(c => [c.name, c.offset, c.length]), [['p00000', 0, 1000], ['p00001', 1000, 1000], ['p00002', 2000, 500]]);
  assert.deepEqual(planChunks(2000, 1000).map(c => c.length), [1000, 1000]);
  assert.deepEqual(planChunks(0, 1000), []);
  const big = planChunks(142 * 1048576, STAGING_DEFAULTS.chunkBytes); assert.equal(big.length, 18); assert.equal(big.at(-1).length, 142 * 1048576 - 17 * 8 * 1048576);
  assert.throws(() => planChunks(-1, 10), /Invalid file size/); assert.throws(() => planChunks(10, 0), /Invalid chunk size/);
  assert.deepEqual([1, 2, 3, 4, 5, 6, 9].map(k => backoffDelay(k)), [2000, 4000, 8000, 16000, 30000, 30000, 30000]);
});

test('certutil, part listing and manifest parsing; assembly commands stay under the cmd line limit', () => {
  const hex = 'ab'.repeat(32);
  assert.equal(parseCertutil(`SHA256 hash of x:\r\n${hex}\r\nCertUtil: -hashfile command completed successfully.`), hex);
  assert.equal(parseCertutil(`SHA256 hash of x:\r\n${hex.toUpperCase().match(/../g).join(' ')}\r\n`), hex, 'older certutil prints spaced upper-case hex');
  assert.equal(parseCertutil('CertUtil: -hashfile command FAILED: 0x80070002 (WIN32: 2 ERROR_FILE_NOT_FOUND)'), null);
  const listing = parsePartListing(`__PART__ p00000 1000\r\nSHA256 hash of a:\r\n${hex}\r\nCertUtil: ok\r\n__PART__ p00001 12\r\nCertUtil: -hashfile command FAILED\r\n__PART__ junk 1\r\n`);
  assert.deepEqual([...listing], [['p00000', {size: 1000, sha256: hex}], ['p00001', {size: 12, sha256: null}]]);
  assert.match(buildPartListingCommand('Q:\\d\\parts'), /^\(if not exist "Q:\\d\\parts" mkdir "Q:\\d\\parts"\) & for %F in \("Q:\\d\\parts\\p\*"\) do @\(echo __PART__ %~nxF %~zF& certutil -hashfile "%F" SHA256\)$/);
  const names = planChunks(2000 * 1048576, 8 * 1048576).map(c => c.name), commands = buildAssembleCommands('Q:\\lfs-ref\\nn\\models\\' + 'a'.repeat(64) + '\\parts', names, 'Q:\\x\\model.pth.partial');
  assert.equal(commands.length, Math.ceil(names.length / 150));
  assert.ok(commands.every(c => c.length < 8000), 'every command fits cmd.exe');
  assert.match(commands[0], /copy \/b \/y p00000\+p00001\+/); assert.match(commands[1], /copy \/b \/y "Q:\\x\\model\.pth\.partial"\+p00150\+/);
  assert.deepEqual(buildAssembleCommands('d', [], 'f'), ['type nul > "f"']);
  assert.equal(buildHashCommand('Q:\\a b\\f'), '(if exist "Q:\\a b\\f" certutil -hashfile "Q:\\a b\\f" SHA256)');
  assert.equal(parseManifest('noise\r\n__MANIFEST__{"size":1,"sha256":"' + hex + '","chunks":[]}\r\n').size, 1);
  assert.equal(parseManifest('__MANIFEST__{bad'), null);
});

// ---------------------------------------------------------------- upload

test('upload sends every chunk with a per-chunk timeout, reassembles, verifies and caches by sha256', async t => {
  const box = fakeBox(), x = transfer(box), {file, data, sha} = localFile(t), progress = [];
  const r = await x.upload({local: file, sha256: sha, remoteDir: DIR, name: 'model.pth', label: 'model', onProgress: p => progress.push(p)});
  assert.equal(r.path, DIR + '\\model.pth'); assert.equal(r.cached, false); assert.equal(r.chunks, 5); assert.equal(r.bytesSent, 4500); assert.equal(r.retries, 0);
  assert.ok(box.files.get(DIR + '\\model.pth').equals(data));
  assert.ok(![...box.files.keys()].some(k => k.includes('\\parts\\') || k.endsWith('.partial')), 'parts and partial removed');
  assert.ok(box.log.filter(l => l.kind === 'scp').every(l => l.timeoutMs === STAGING_DEFAULTS.chunkTimeoutMs), 'each chunk scp has its own hard limit');
  assert.ok(progress.some(p => p.stage === 'Sending model 0.0/0.0 MB' || /Sending model .*\/.* MB/.test(p.stage)));
  assert.equal(progress.at(-1).bytesDone, 4500); assert.equal(progress.at(-1).bytesTotal, 4500);
  const before = box.scpCount, again = await x.upload({local: file, sha256: sha, remoteDir: DIR, name: 'model.pth', label: 'model'});
  assert.equal(again.cached, true); assert.equal(box.scpCount, before, 'a cached model is never sent twice');
});

test('a dropped link mid-chunk retries with backoff and resumes; already-verified chunks are not re-sent', async t => {
  const {file, data, sha} = localFile(t);
  // Run 1: the link drops for good on the 3rd chunk (partial write) → bounded failure.
  const box = fakeBox({faults: {scp: (n) => n >= 3 ? {partial: 300} : null}});
  const x = transfer(box, {maxAttempts: 3}), progress = [];
  await assert.rejects(x.upload({local: file, sha256: sha, remoteDir: DIR, name: 'model.pth', label: 'model', onProgress: p => progress.push(p)}),
    e => e.code === 'NN_REMOTE_LINK' && /chunk 3\/5 failed after 3 attempts/.test(e.message) && /Broken pipe/.test(e.message));
  assert.deepEqual(x.sleeps, [2000, 4000], 'exponential backoff between attempts');
  assert.ok(progress.some(p => p.linkDrop && /resuming after link drop \(retry 1\/2/.test(p.stage)));
  assert.equal(box.files.get(DIR + '\\parts\\p00002').length, 300, 'a torn chunk is left behind');
  // Run 2: link is back. p00000/p00001 are verified and skipped; the torn p00002 fails its sha and is re-sent.
  const healthy = fakeBox(); for (const [k, v] of box.files) healthy.files.set(k, v);
  const y = transfer(healthy), p2 = [];
  const r = await y.upload({local: file, sha256: sha, remoteDir: DIR, name: 'model.pth', label: 'model', onProgress: p => p2.push(p)});
  assert.equal(r.bytesResumed, 2000); assert.equal(r.bytesSent, 2500);
  assert.deepEqual(healthy.log.filter(l => l.kind === 'scp').map(l => path.basename(l.dest)), ['p00002', 'p00003', 'p00004']);
  assert.ok(healthy.files.get(DIR + '\\model.pth').equals(data));
  assert.ok(p2.some(p => /resumed 2\/5 chunks already on scanstation2/.test(p.stage)));
});

test('a transient drop recovers inside one run; a corrupted chunk fails its sha256 and is re-sent', async t => {
  const {file, data, sha} = localFile(t);
  const box = fakeBox({faults: {scp: n => n === 2 ? {partial: 10} : n === 4 ? {corrupt: true} : n === 5 ? {code: 1, timedOut: true, stdout: '', stderr: ''} : null}});
  const x = transfer(box), progress = [];
  const r = await x.upload({local: file, sha256: sha, remoteDir: DIR, name: 'model.pth', label: 'model', onProgress: p => progress.push(p)});
  assert.equal(r.retries, 3); assert.ok(box.files.get(DIR + '\\model.pth').equals(data));
  assert.ok(progress.some(p => /sha256 mismatch/.test(p.stage))); assert.ok(progress.some(p => /timed out/.test(p.stage)));
});

test('the whole transfer has a bounded retry budget; ssh drops during listing and reassembly are retried; cancel stops at once', async t => {
  const {file, sha} = localFile(t, 10_000);
  const flaky = fakeBox({faults: {scp: n => n % 2 ? {code: 255, stdout: '', stderr: 'Connection closed', timedOut: false} : null}});
  await assert.rejects(transfer(flaky, {maxRetries: 4}).upload({local: file, sha256: sha, remoteDir: DIR, name: 'm', label: 'model'}),
    e => e.code === 'NN_REMOTE_LINK' && /kept dropping/.test(e.message) && /limit 4/.test(e.message));
  let listingDrops = 2, assembleDrops = 1;
  const box = fakeBox({faults: {ssh: (n, c) => {
    if (c.includes('__PART__') && listingDrops-- > 0) return {code: 255, stdout: '', stderr: 'ssh: connect to host scanstation2 port 22: Operation timed out', timedOut: false};
    if (c.startsWith('cd /d') && assembleDrops-- > 0) return {code: 0, stdout: '', stderr: '', timedOut: true};
    return null;
  }}});
  const x = transfer(box), r = await x.upload({local: file, sha256: sha, remoteDir: DIR, name: 'm', label: 'model'});
  assert.equal(r.retries, 3); assert.equal(box.files.get(DIR + '\\m').length, 10_000);
  const controller = new AbortController(); controller.abort();
  await assert.rejects(transfer(fakeBox()).upload({local: file, sha256: sha, remoteDir: DIR, name: 'm', label: 'model', signal: controller.signal}), e => e.code === 'NN_REMOTE_CANCELLED');
  await assert.rejects(transfer(fakeBox()).upload({local: file, sha256: 'nope', remoteDir: DIR, name: 'm'}), /needs its sha256/);
});

test('reassembly that does not match the whole-file sha256 is never moved into place', async t => {
  const {file} = localFile(t, 2500);
  const box = fakeBox(), wrong = 'f'.repeat(64);
  await assert.rejects(transfer(box, {maxAttempts: 2}).upload({local: file, sha256: wrong, remoteDir: DIR, name: 'm', label: 'model'}),
    e => e.code === 'NN_REMOTE_LINK' && /Reassembling model .* sha256 .* ≠ ffffffffffff/.test(e.message));
  assert.ok(!box.files.has(DIR + '\\m'), 'never in place unverified');
});

// ---------------------------------------------------------------- download

test('download fetches verified parts with retries, resumes local parts, and verifies the whole file', async t => {
  const dir = temporary(t), data = Buffer.from(Array.from({length: 3500}, (_, i) => (i * 13) & 255)), remote = 'Q:\\lfs-ref\\nn\\runs\\r1\\out.tar';
  const box = fakeBox({faults: {scp: n => n === 1 ? {partial: 100} : n === 3 ? {corrupt: true} : null}}); box.files.set(remote, data);
  const x = transfer(box), progress = [], local = path.join(dir, 'out.tar');
  const r = await x.download({remoteFile: remote, local, python: 'Q:\\py.exe', helper: 'Q:\\nn_chunks.py', label: 'results', onProgress: p => progress.push(p)});
  assert.equal(r.sha256, sha(data)); assert.equal(r.retries, 2); assert.ok(fs.readFileSync(local).equals(data));
  assert.equal(await fileSha256(local), sha(data)); assert.ok(!fs.existsSync(local + '.parts'));
  assert.ok(progress.some(p => p.phase === 'returning' && /Returning results .*\/.* MB/.test(p.stage)));
  assert.ok(![...box.files.keys()].some(k => k.startsWith(remote + '.parts\\')), 'remote parts removed');
  // A local part left from an interrupted run is reused when its sha256 matches.
  const box2 = fakeBox(); box2.files.set(remote, data);
  fs.mkdirSync(local + '.parts', {recursive: true}); fs.writeFileSync(path.join(local + '.parts', 'p00000'), data.subarray(0, 1000));
  const local2 = local; fs.rmSync(local);
  await transfer(box2).download({remoteFile: remote, local: local2, python: 'py', helper: 'h', label: 'results'});
  assert.deepEqual(box2.log.filter(l => l.kind === 'scp').map(l => path.basename(l.dest)), ['p00001.tmp', 'p00002.tmp', 'p00003.tmp']);
  assert.ok(fs.readFileSync(local2).equals(data));
});
