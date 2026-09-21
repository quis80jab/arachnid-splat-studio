import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {randomUUID} from 'node:crypto';
import {createWorkspaceStore, MAX_STATE_BYTES, MAX_STATE_DEPTH, MAX_NAME_BYTES} from './workspace-store.mjs';

function fixture(t, options = {}) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'studio-workspace-'));
  t.after(() => fs.rmSync(root, {recursive: true, force: true}));
  const dir = path.join(root, 'store');
  const store = createWorkspaceStore({dir, ...options});
  return {root, dir, store, file: id => path.join(dir, `${id}.json`)};
}

function status(code) {
  return cause => {
    assert.equal(cause.statusCode, code, cause.stack);
    assert.ok(cause.message.length > 0);
    return true;
  };
}

function create(store, options = {}) {
  return store.save({name: 'Inspection', state: {nodes: [{id: 'capture', visible: true}], camera: null}, ...options});
}

function write(file, value) { fs.writeFileSync(file, JSON.stringify(value)); }

test('persists a versioned UUID document, reopens from disk, and returns detached values', t => {
  const {dir, store, file} = fixture(t);
  assert.deepEqual(store.list(), []);
  const state = {nodes: [{id: 'one'}], value: [true, false, null, 1.25, 'λ']};
  const saved = create(store, {name: '  Tank inspection  ', state});
  assert.match(saved.id, /^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/);
  assert.deepEqual(Object.keys(saved), ['schema', 'version', 'id', 'name', 'revision', 'createdAt', 'updatedAt', 'state']);
  assert.equal(saved.schema, 'arachnid.workspace');
  assert.equal(saved.version, 1);
  assert.equal(saved.name, 'Tank inspection');
  assert.equal(saved.revision, 1);
  assert.equal(saved.createdAt, saved.updatedAt);
  assert.equal(new Date(saved.createdAt).toISOString(), saved.createdAt);
  const expected = JSON.parse(fs.readFileSync(file(saved.id), 'utf8'));
  assert.deepEqual(expected, saved);
  state.nodes[0].id = 'changed input';
  saved.state.nodes[0].id = 'changed output';
  const reopened = createWorkspaceStore({dir});
  assert.deepEqual(reopened.get(saved.id), expected);
  const read = reopened.get(saved.id);
  read.state.nodes.push({id: 'changed read'});
  assert.deepEqual(reopened.get(saved.id.toUpperCase()), expected);
  assert.equal(fs.statSync(file(saved.id)).mode & 0o777, 0o600);
  assert.deepEqual(fs.readdirSync(dir), [`${saved.id}.json`]);
});

test('rename updates one document and preserves identity, state and creation time', t => {
  const {dir, store, file} = fixture(t);
  const first = create(store);
  const renamed = store.save({id: first.id, state: first.state, name: 'Renamed capture', baseRevision: first.revision});
  assert.equal(renamed.id, first.id);
  assert.equal(renamed.revision, 2);
  assert.equal(renamed.createdAt, first.createdAt);
  assert.ok(Date.parse(renamed.updatedAt) > Date.parse(first.updatedAt));
  assert.deepEqual(renamed.state, first.state);
  assert.deepEqual(createWorkspaceStore({dir}).get(first.id), renamed);
  assert.deepEqual(fs.readdirSync(dir), [`${first.id}.json`]);
  assert.equal(JSON.parse(fs.readFileSync(file(first.id))).name, 'Renamed capture');
});

test('list returns only metadata, sorted newest first with stable id ties', t => {
  const {store, file} = fixture(t);
  const first = create(store, {name: 'First'}), second = create(store, {name: 'Second'});
  first.createdAt = first.updatedAt = '2026-01-01T00:00:00.000Z';
  second.createdAt = second.updatedAt = '2026-02-01T00:00:00.000Z';
  write(file(first.id), first);
  write(file(second.id), second);
  let listed = store.list();
  assert.deepEqual(listed.map(row => row.id), [second.id, first.id]);
  const {state, ...metadata} = second;
  assert.deepEqual(listed[0], metadata);
  listed[0].name = 'mutated';
  assert.equal(store.list()[0].name, 'Second');
  const updated = store.save({id: first.id, name: first.name, state, baseRevision: first.revision});
  assert.equal(store.list()[0].id, updated.id);
  second.updatedAt = updated.updatedAt;
  write(file(second.id), second);
  listed = store.list();
  assert.deepEqual(listed.map(row => row.id), [first.id, second.id].sort());
});

test('existing updates require the current revision across independent store instances', t => {
  const {dir, store, file} = fixture(t);
  const first = create(store), other = createWorkspaceStore({dir});
  const spec = {id: first.id, name: 'Changed', state: {changed: true}};
  assert.throws(() => store.save(spec), status(409));
  const second = other.save({...spec, baseRevision: first.revision});
  const previousBytes = fs.readFileSync(file(first.id));
  assert.throws(() => store.save({...spec, baseRevision: first.revision}), status(409));
  assert.throws(() => store.save({...spec, baseRevision: second.revision + 1}), status(409));
  assert.deepEqual(fs.readFileSync(file(first.id)), previousBytes);
  assert.deepEqual(store.get(first.id), second);
});

test('explicit UUID creation and removal preserve missing-versus-conflict semantics', t => {
  const {dir, store} = fixture(t);
  const id = randomUUID();
  const first = create(store, {id: id.toUpperCase()});
  assert.equal(first.id, id);
  assert.throws(() => store.remove(id, {baseRevision: 2}), status(409));
  assert.equal(store.get(id).revision, 1);
  assert.deepEqual(store.remove(id.toUpperCase(), {baseRevision: 1}), {id, removed: true});
  assert.throws(() => store.get(id), status(404));
  assert.throws(() => store.remove(id), status(404));
  assert.throws(() => create(store, {id, baseRevision: 1}), status(404));
  assert.deepEqual(createWorkspaceStore({dir}).list(), []);
  const next = create(store);
  assert.deepEqual(store.remove(next.id), {id: next.id, removed: true});
});

test('revision and request validation fail without persisting anything', t => {
  const {dir, store} = fixture(t);
  for (const baseRevision of [null, 0, -1, 1.5, '1', NaN, Infinity, Number.MAX_SAFE_INTEGER + 1]) {
    assert.throws(() => create(store, {baseRevision}), status(400));
    assert.throws(() => store.remove(randomUUID(), {baseRevision}), status(400));
  }
  assert.throws(() => create(store, {baseRevision: 1}), status(400));
  for (const spec of [undefined, null, [], new Date(), {name: 'Missing state'}, {state: {}}, {name: 'x', state: {}, path: '/outside'}]) {
    assert.throws(() => store.save(spec), status(400));
  }
  assert.throws(() => store.remove(randomUUID(), null), status(400));
  assert.throws(() => store.remove(randomUUID(), {path: '/outside'}), status(400));
  assert.deepEqual(fs.readdirSync(dir), []);
});

test('normalization runs on detached save/get state, and list does not run the hook', t => {
  const {dir, store: raw, file} = fixture(t);
  const calls = [];
  let retained;
  const store = createWorkspaceStore({dir, normalizeState: state => {
    calls.push(state);
    state.normalized = (state.normalized ?? 0) + 1;
    retained = state;
    return state;
  }});
  const input = {nodes: []}, saved = create(store, {state: input});
  assert.deepEqual(input, {nodes: []});
  assert.equal(saved.state.normalized, 1);
  retained.nodes.push('mutated hook output');
  assert.deepEqual(saved.state.nodes, []);
  const bytes = fs.readFileSync(file(saved.id));
  assert.equal(store.get(saved.id).state.normalized, 2);
  retained.nodes.push('mutated get hook output');
  assert.deepEqual(raw.get(saved.id).state, {nodes: [], normalized: 1});
  assert.deepEqual(fs.readFileSync(file(saved.id)), bytes, 'get normalization must never rewrite the saved document');
  assert.equal(store.list().length, 1);
  assert.equal(calls.length, 2);
});

test('failed normalization leaves the exact previous bytes and no temporary files', t => {
  const {dir, store, file} = fixture(t);
  const first = create(store), previous = fs.readFileSync(file(first.id));
  for (const normalizeState of [() => { throw Error('cannot normalize'); }, () => undefined,
    () => ({value: NaN}), () => ({value: 'x'.repeat(MAX_STATE_BYTES)}), () => Promise.resolve({})]) {
    const failing = createWorkspaceStore({dir, normalizeState});
    assert.throws(() => create(failing, {id: first.id, baseRevision: 1}), cause => {
      assert.ok([400, 413].includes(cause.statusCode));
      return true;
    });
    assert.deepEqual(fs.readFileSync(file(first.id)), previous);
    assert.deepEqual(fs.readdirSync(dir), [`${first.id}.json`]);
  }
  const failingRead = createWorkspaceStore({dir, normalizeState: () => { throw Error('old state rejected'); }});
  assert.throws(() => failingRead.get(first.id), status(400));
  assert.equal(failingRead.list().length, 1);
  assert.deepEqual(fs.readFileSync(file(first.id)), previous);
});

test('a save made during normalization makes the outer stale save conflict', t => {
  const {dir, store} = fixture(t);
  const first = create(store);
  const reentrant = createWorkspaceStore({dir, normalizeState: state => {
    store.save({id: first.id, name: 'Concurrent rename', state: {winner: true}, baseRevision: 1});
    return state;
  }});
  assert.throws(() => create(reentrant, {id: first.id, baseRevision: 1}), status(409));
  assert.equal(store.get(first.id).revision, 2);
  assert.equal(store.get(first.id).name, 'Concurrent rename');
});

test('accidentally async normalizers fail cleanly without unhandled rejections', async t => {
  const {dir, store, file} = fixture(t);
  const first = create(store), before = fs.readFileSync(file(first.id));
  for (const normalizeState of [async () => { throw Error('async hook failed'); }, () => Promise.reject(Error('rejected hook'))]) {
    const invalid = createWorkspaceStore({dir, normalizeState});
    assert.throws(() => create(invalid, {id: first.id, baseRevision: 1}), status(400));
    assert.throws(() => invalid.get(first.id), status(400));
  }
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(fs.readFileSync(file(first.id)), before);
  assert.deepEqual(fs.readdirSync(dir), [`${first.id}.json`]);
});

test('rejects malicious and non-UUID ids for every operation without coercion or path writes', t => {
  const {root, dir, store} = fixture(t);
  const outside = path.join(root, 'outside.json');
  fs.writeFileSync(outside, 'untouched');
  const id = randomUUID();
  let coerced = false;
  const invalid = ['', '..', '../outside', '../../outside.json', outside, `${id}.json`, `${id}/../outside`,
    `${id}\\..\\outside`, `%2e%2e%2f${id}`, `${id}\0`, `${id}\n`, ` ${id}`, id.replace(/-/g, ''),
    '00000000-0000-0000-0000-000000000000', 'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa',
    null, 123, {}, {toString() { coerced = true; return id; }}];
  for (const malicious of invalid) {
    assert.throws(() => store.get(malicious), status(400));
    assert.throws(() => store.remove(malicious), status(400));
    assert.throws(() => create(store, {id: malicious}), status(400));
  }
  assert.throws(() => store.get(undefined), status(400));
  assert.throws(() => store.remove(undefined), status(400));
  assert.equal(coerced, false);
  assert.equal(fs.readFileSync(outside, 'utf8'), 'untouched');
  assert.deepEqual(fs.readdirSync(dir), []);
});

test('prototype keys, accessors and proxies are rejected without invoking user code', t => {
  const {dir, store} = fixture(t);
  let executions = 0;
  for (const key of ['__proto__', 'constructor', 'prototype']) {
    const state = JSON.parse(`{"nested":[{"${key}":{"polluted":true}}]}`);
    assert.throws(() => create(store, {state}), status(400));
  }
  const accessor = Object.defineProperty({}, 'x', {enumerable: true, get() { executions++; return 'no'; }});
  const customJSON = {toJSON() { executions++; return {}; }};
  const proxy = new Proxy({}, {ownKeys() { executions++; return []; }, getPrototypeOf() { executions++; return null; }});
  const revoked = Proxy.revocable({}, {}); revoked.revoke();
  const hidden = Object.defineProperty({}, 'hidden', {value: 'not JSON'});
  const symbol = {[Symbol('secret')]: 1};
  for (const state of [accessor, customJSON, proxy, revoked.proxy, hidden, symbol]) {
    assert.throws(() => create(store, {state}), status(400));
  }
  assert.throws(() => store.save(Object.defineProperty({}, 'name', {enumerable: true, get() { executions++; return 'no'; }})), status(400));
  assert.equal(executions, 0);
  assert.equal({}.polluted, undefined);
  assert.deepEqual(fs.readdirSync(dir), []);
});

test('non-JSON values, cycles, custom prototypes and sparse/decorated arrays are rejected', t => {
  const {store} = fixture(t);
  const cycle = {}; cycle.self = cycle;
  const arrayCycle = []; arrayCycle.push(arrayCycle);
  const decorated = [1]; decorated.extra = true;
  const symbolic = [1]; symbolic[Symbol('extra')] = true;
  const accessor = Object.defineProperty([1], '0', {get() { throw Error('must not run'); }, enumerable: true});
  class Custom {}
  class CustomArray extends Array {}
  const bad = [undefined, NaN, Infinity, -Infinity, 1n, Symbol('x'), () => {}, new Date(), new Map(), new Set(),
    Buffer.from('bytes'), new Uint8Array(1), /regex/, new Number(1), new Custom(), new CustomArray(),
    Object.create({inherited: true}), cycle, arrayCycle, Array(2), decorated, symbolic, accessor, [undefined], {value: undefined}];
  for (const state of bad) assert.throws(() => create(store, {state}), status(400));
  const shared = {safe: true};
  const object = Object.assign(Object.create(null), {shared: [shared, shared]});
  assert.deepEqual(create(store, {state: object}).state, {shared: [{safe: true}, {safe: true}]});
  for (const state of [null, true, false, 0, 1.25, '', 'text', []]) assert.deepEqual(create(store, {state}).state, state);
});

test('the 2 MiB state limit counts exact serialized UTF-8 bytes, including escaping', t => {
  const {dir, store} = fixture(t);
  const exact = {text: 'x'.repeat(MAX_STATE_BYTES - Buffer.byteLength(JSON.stringify({text: ''})))};
  assert.equal(Buffer.byteLength(JSON.stringify(exact)), MAX_STATE_BYTES);
  const saved = create(store, {state: exact});
  assert.deepEqual(createWorkspaceStore({dir}).get(saved.id).state, exact);
  assert.throws(() => create(store, {state: {text: exact.text + 'x'}}), status(413));
  assert.throws(() => create(store, {state: 'é'.repeat(MAX_STATE_BYTES / 2)}), status(413));
  assert.throws(() => create(store, {state: '\0'.repeat(Math.ceil(MAX_STATE_BYTES / 6))}), status(413));
  assert.throws(() => create(store, {state: 'x'.repeat(MAX_STATE_BYTES * 2)}), status(413));
  assert.throws(() => create(store, {state: Array(MAX_STATE_BYTES)}), status(413));
  assert.throws(() => create(store, {state: Array(MAX_STATE_BYTES / 2).fill(0)}), status(413));
  assert.equal(store.list().length, 1);
});

test('normalization cannot bypass either the input or output byte bound', t => {
  const {dir} = fixture(t);
  let calls = 0;
  const shrinking = createWorkspaceStore({dir, normalizeState: () => { calls++; return {}; }});
  assert.throws(() => create(shrinking, {state: 'x'.repeat(MAX_STATE_BYTES)}), status(413));
  assert.equal(calls, 0);
  const expanding = createWorkspaceStore({dir, normalizeState: () => 'x'.repeat(MAX_STATE_BYTES)});
  assert.throws(() => create(expanding), status(413));
  assert.deepEqual(fs.readdirSync(dir), []);
});

test('excessive depth fails with 413 instead of a stack overflow', t => {
  const {store} = fixture(t);
  let state = null;
  for (let i = 0; i < MAX_STATE_DEPTH; i++) state = [state];
  assert.deepEqual(create(store, {state}).state, state);
  assert.throws(() => create(store, {state: [state]}), status(413));
});

test('names are bounded labels and never used as paths; path-like state stays inert', t => {
  const {root, dir, store} = fixture(t);
  for (const name of ['', '   ', null, 3, 'line\nname', 'nul\0name']) assert.throws(() => create(store, {name}), status(400));
  assert.throws(() => create(store, {name: 'é'.repeat(MAX_NAME_BYTES / 2 + 1)}), status(413));
  const longName = create(store, {name: 'a'.repeat(MAX_NAME_BYTES)});
  assert.equal(longName.name.length, MAX_NAME_BYTES);
  const outside = path.join(root, 'do-not-create');
  const state = {path: outside, url: 'https://example.invalid/', command: 'touch ' + outside, script: 'throw new Error("not evaluated")'};
  const saved = create(store, {name: '../../do-not-create', state});
  assert.equal(saved.name, '../../do-not-create');
  assert.deepEqual(store.get(saved.id).state, state);
  assert.equal(fs.existsSync(outside), false);
  assert.equal(fs.readdirSync(dir).length, 2);
});

test('malformed disk records fail direct access and are skipped by list without being overwritten', t => {
  const {dir, store, file} = fixture(t);
  const good = create(store), template = {...good, id: randomUUID()};
  const cases = [
    ['{broken', 400], ['null', 400], ['[]', 400], [JSON.stringify({...template, schema: 'other'}), 400],
    [JSON.stringify({...template, version: 2}), 400], [JSON.stringify({...template, id: good.id}), 400],
    [JSON.stringify({...template, revision: 0}), 400], [JSON.stringify({...template, revision: 1.5}), 400],
    [JSON.stringify({...template, name: '  noncanonical  '}), 400], [JSON.stringify({...template, name: ''}), 400],
    [JSON.stringify({...template, createdAt: 'yesterday'}), 400],
    [JSON.stringify({...template, updatedAt: '2000-01-01T00:00:00.000Z'}), 400],
    [JSON.stringify({...template, extra: true}), 400], [JSON.stringify({...template, state: undefined}), 400],
    [JSON.stringify(template).replace('"state":', '"__proto__":{"polluted":true},"state":'), 400],
    [JSON.stringify({...template, state: JSON.parse('{"nested":{"constructor":{}}}')}), 400],
    [JSON.stringify({...template, state: {nonfinite: null}}).replace('"nonfinite":null', '"nonfinite":1e400'), 400],
    [JSON.stringify({...template, state: 'x'.repeat(MAX_STATE_BYTES)}), 413],
    [' '.repeat(MAX_STATE_BYTES + 4097), 413],
    [Buffer.concat([Buffer.from(JSON.stringify(template).slice(0, -1)), Buffer.from([0xff]), Buffer.from('}')]), 400],
  ];
  for (const [bytes, code] of cases) {
    fs.writeFileSync(file(template.id), bytes);
    assert.throws(() => store.get(template.id), status(code));
    assert.throws(() => create(store, {id: template.id, baseRevision: 1}), status(code));
    assert.throws(() => store.remove(template.id), status(code));
    assert.deepEqual(store.list().map(row => row.id), [good.id]);
    assert.deepEqual(fs.readFileSync(file(template.id)), Buffer.from(bytes));
  }
  fs.writeFileSync(path.join(dir, '.leftover.tmp'), 'partial JSON');
  fs.writeFileSync(path.join(dir, 'not-a-uuid.json'), '{}');
  fs.mkdirSync(file(randomUUID()));
  assert.deepEqual(createWorkspaceStore({dir}).list().map(row => row.id), [good.id]);
});

test('symlink documents are refused and hard-linked documents cannot modify their external source', t => {
  const {root, store, file} = fixture(t);
  const original = create(store), linkedId = randomUUID(), outside = path.join(root, 'outside.json');
  const outsideDocument = {...original, id: linkedId};
  write(outside, outsideDocument);
  const before = fs.readFileSync(outside);
  fs.symlinkSync(outside, file(linkedId));
  assert.throws(() => store.get(linkedId), status(400));
  assert.throws(() => create(store, {id: linkedId, baseRevision: 1}), status(400));
  assert.throws(() => store.remove(linkedId), status(400));
  assert.deepEqual(store.list().map(row => row.id), [original.id]);
  assert.deepEqual(fs.readFileSync(outside), before);
  fs.unlinkSync(file(linkedId));
  fs.linkSync(outside, file(linkedId));
  const changed = create(store, {id: linkedId, name: 'Local rename', baseRevision: 1});
  assert.equal(changed.revision, 2);
  assert.deepEqual(fs.readFileSync(outside), before, 'atomic replacement must not truncate a hard-linked external file');
  store.remove(linkedId);
  assert.deepEqual(fs.readFileSync(outside), before);
});

test('directory replacement is detected before any operation can write into a symlink target', t => {
  const {root, dir, store} = fixture(t);
  const saved = create(store), moved = path.join(root, 'moved'), outside = path.join(root, 'outside');
  fs.mkdirSync(outside);
  fs.renameSync(dir, moved);
  fs.symlinkSync(outside, dir, 'dir');
  for (const operation of [() => store.list(), () => store.get(saved.id), () => create(store), () => store.remove(saved.id)]) {
    assert.throws(operation, status(409));
  }
  assert.throws(() => createWorkspaceStore({dir}), status(400));
  assert.deepEqual(fs.readdirSync(outside), []);
  assert.equal(JSON.parse(fs.readFileSync(path.join(moved, `${saved.id}.json`))).id, saved.id);
});

test('invalid configuration fails clearly and nested directories are created durably', t => {
  const {root} = fixture(t);
  for (const dir of [undefined, null, '', ' ', 1, 'bad\0path']) assert.throws(() => createWorkspaceStore({dir}), status(400));
  assert.throws(() => createWorkspaceStore({dir: root, normalizeState: null}), status(400));
  const regular = path.join(root, 'regular'); fs.writeFileSync(regular, 'file');
  assert.throws(() => createWorkspaceStore({dir: regular}), status(400));
  const dir = path.join(root, 'new', 'nested', 'store'), store = createWorkspaceStore({dir});
  const saved = create(store);
  assert.deepEqual(createWorkspaceStore({dir}).get(saved.id), saved);
});

test('a failed file sync or atomic rename preserves the old file and cleans the temporary', t => {
  const {dir, store, file} = fixture(t);
  const first = create(store), before = fs.readFileSync(file(first.id));
  for (const method of ['fsyncSync', 'renameSync']) {
    const mock = t.mock.method(fs, method, () => { throw Object.assign(Error('injected disk failure'), {code: 'EIO'}); });
    try {
      assert.throws(() => create(store, {id: first.id, baseRevision: 1}), /injected disk failure/);
    } finally { mock.mock.restore(); }
    assert.deepEqual(fs.readFileSync(file(first.id)), before);
    assert.deepEqual(fs.readdirSync(dir), [`${first.id}.json`]);
    assert.deepEqual(createWorkspaceStore({dir}).get(first.id), first);
  }
});

test('durability ordering syncs complete bytes before publication and the directory afterwards', t => {
  const {dir, store} = fixture(t);
  const events = [], sync = fs.fsyncSync, link = fs.linkSync, rename = fs.renameSync;
  const syncMock = t.mock.method(fs, 'fsyncSync', fd => {
    const kind = fs.fstatSync(fd).isDirectory() ? 'directory' : 'file';
    events.push(`sync:${kind}`);
    return sync(fd);
  });
  const linkMock = t.mock.method(fs, 'linkSync', (source, destination) => {
    events.push('publish:create');
    assert.equal(JSON.parse(fs.readFileSync(source)).revision, 1);
    return link(source, destination);
  });
  const renameMock = t.mock.method(fs, 'renameSync', (source, destination) => {
    events.push('publish:update');
    assert.equal(JSON.parse(fs.readFileSync(source)).revision, 2);
    assert.equal(JSON.parse(fs.readFileSync(destination)).revision, 1);
    return rename(source, destination);
  });
  try {
    const first = create(store);
    assert.deepEqual(events, ['sync:file', 'publish:create', 'sync:directory']);
    events.length = 0;
    create(store, {id: first.id, baseRevision: 1});
    assert.deepEqual(events, ['sync:file', 'publish:update', 'sync:directory']);
    events.length = 0;
    store.remove(first.id);
    assert.deepEqual(events, ['sync:directory']);
    assert.deepEqual(fs.readdirSync(dir), []);
  } finally { syncMock.mock.restore(); linkMock.mock.restore(); renameMock.mock.restore(); }
});

test('create publication never overwrites a destination that appeared during the write', t => {
  const {dir, store, file} = fixture(t);
  const id = randomUUID(), link = fs.linkSync, competing = 'another writer';
  const mock = t.mock.method(fs, 'linkSync', (source, destination) => {
    fs.writeFileSync(destination, competing);
    return link(source, destination);
  });
  try { assert.throws(() => create(store, {id}), status(409)); }
  finally { mock.mock.restore(); }
  assert.equal(fs.readFileSync(file(id), 'utf8'), competing);
  assert.deepEqual(fs.readdirSync(dir), [`${id}.json`]);
});

test('a leftover temporary hard link after interrupted creation does not hide a valid record', t => {
  const {dir, store, file} = fixture(t);
  const saved = create(store);
  fs.linkSync(file(saved.id), path.join(dir, `.${saved.id}.${randomUUID()}.tmp`));
  assert.deepEqual(createWorkspaceStore({dir}).get(saved.id), saved);
  assert.deepEqual(store.list().map(row => row.id), [saved.id]);
});
