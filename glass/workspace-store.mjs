import fs from 'node:fs';
import path from 'node:path';
import {randomUUID} from 'node:crypto';
import {types, TextDecoder} from 'node:util';

export const MAX_STATE_BYTES = 2 * 1024 * 1024;
export const MAX_STATE_DEPTH = 128;
export const MAX_NAME_BYTES = 256;
const MAX_DOCUMENT_BYTES = MAX_STATE_BYTES + 4096;
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const FORBIDDEN_KEYS = new Set(['__proto__', 'prototype', 'constructor']);
const DOCUMENT_KEYS = ['schema', 'version', 'id', 'name', 'revision', 'createdAt', 'updatedAt', 'state'];
const decoder = new TextDecoder('utf-8', {fatal: true, ignoreBOM: true});
const own = (value, key) => Object.prototype.hasOwnProperty.call(value, key);

function error(statusCode, message, cause) {
  return Object.assign(new Error(message, cause === undefined ? undefined : {cause}), {statusCode});
}

function workspaceId(value) {
  if (typeof value !== 'string' || !UUID.test(value)) throw error(400, 'Workspace id must be a UUID');
  return value.toLowerCase();
}

// Inspect descriptors rather than invoking getters, toJSON, or proxy traps.
function record(value, allowedKeys, label) {
  if (!value || typeof value !== 'object' || types.isProxy(value) ||
      ![Object.prototype, null].includes(Object.getPrototypeOf(value))) {
    throw error(400, `${label} must be a plain object`);
  }
  for (const key of Reflect.ownKeys(value)) {
    const descriptor = Object.getOwnPropertyDescriptor(value, key);
    if (!allowedKeys.includes(key) || !descriptor.enumerable || !own(descriptor, 'value')) {
      throw error(400, `${label} has an unsupported property`);
    }
  }
  return value;
}

function workspaceName(value) {
  if (typeof value !== 'string' || !value.trim() || /[\u0000-\u001f\u007f]/.test(value)) {
    throw error(400, 'Workspace name must be a nonempty string without control characters');
  }
  const name = value.trim();
  if (Buffer.byteLength(name, 'utf8') > MAX_NAME_BYTES) throw error(413, 'Workspace name exceeds 256 UTF-8 bytes');
  return name;
}

function baseRevision(value) {
  if (value !== undefined && (!Number.isSafeInteger(value) || value < 1)) {
    throw error(400, 'baseRevision must be a positive safe integer');
  }
  return value;
}

// Count the actual compact JSON UTF-8 bytes as we traverse. Work stops at the
// byte/depth limit, before allocating an unbounded JSON string or recursing too far.
// Repeated references are copied; cycles, sparse arrays, and lossy JSON values fail.
function stateJSON(state) {
  let bytes = 0;
  const parts = [], ancestors = new WeakSet();
  function append(text) {
    bytes += Buffer.byteLength(text, 'utf8');
    if (bytes > MAX_STATE_BYTES) throw error(413, 'Workspace state exceeds 2 MiB of JSON');
    parts.push(text);
  }
  function string(value) {
    if (value.length > MAX_STATE_BYTES - bytes || Buffer.byteLength(value, 'utf8') > MAX_STATE_BYTES - bytes) {
      throw error(413, 'Workspace state exceeds 2 MiB of JSON');
    }
    append(JSON.stringify(value));
  }
  function visit(value, depth) {
    if (depth > MAX_STATE_DEPTH) throw error(413, `Workspace state exceeds depth ${MAX_STATE_DEPTH}`);
    if (value === null) return append('null');
    if (typeof value === 'string') return string(value);
    if (typeof value === 'boolean') return append(value ? 'true' : 'false');
    if (typeof value === 'number' && Number.isFinite(value)) return append(JSON.stringify(value));
    if (typeof value !== 'object' || types.isProxy(value)) throw error(400, 'Workspace state must contain only plain JSON values');
    const array = Array.isArray(value), prototype = Object.getPrototypeOf(value);
    if (array ? prototype !== Array.prototype : prototype !== Object.prototype && prototype !== null) {
      throw error(400, 'Workspace state must contain only plain objects and arrays');
    }
    if (ancestors.has(value)) throw error(400, 'Workspace state must not contain cycles');
    ancestors.add(value);
    const keys = Reflect.ownKeys(value);
    if (array) {
      const length = value.length;
      if (length > MAX_STATE_BYTES / 2) throw error(413, 'Workspace state exceeds 2 MiB of JSON');
      if (keys.length !== length + 1) throw error(400, 'Workspace arrays must be dense and have no extra properties');
      append('[');
      for (let i = 0; i < length; i++) {
        const descriptor = Object.getOwnPropertyDescriptor(value, String(i));
        if (!descriptor?.enumerable || !own(descriptor, 'value')) {
          throw error(400, 'Workspace arrays must contain only enumerable data elements');
        }
        if (i) append(',');
        visit(descriptor.value, depth + 1);
      }
      append(']');
    } else {
      append('{');
      let first = true;
      for (const key of keys) {
        const descriptor = Object.getOwnPropertyDescriptor(value, key);
        if (typeof key !== 'string' || FORBIDDEN_KEYS.has(key) || !descriptor.enumerable || !own(descriptor, 'value')) {
          throw error(400, 'Workspace objects must have safe, enumerable string data properties');
        }
        if (!first) append(',');
        first = false;
        string(key);
        append(':');
        visit(descriptor.value, depth + 1);
      }
      append('}');
    }
    ancestors.delete(value);
  }
  visit(state, 0);
  return parts.join('');
}

function timestamp(value) {
  if (typeof value !== 'string') return false;
  const time = Date.parse(value);
  return Number.isFinite(time) && new Date(time).toISOString() === value;
}

function validateDocument(document, id) {
  record(document, DOCUMENT_KEYS, 'Workspace document');
  if (Object.keys(document).length !== DOCUMENT_KEYS.length || document.schema !== 'arachnid.workspace' ||
      document.version !== 1 || document.id !== id || workspaceName(document.name) !== document.name ||
      !Number.isSafeInteger(document.revision) || document.revision < 1 ||
      !timestamp(document.createdAt) || !timestamp(document.updatedAt) ||
      Date.parse(document.updatedAt) < Date.parse(document.createdAt)) {
    throw error(400, 'Invalid workspace document metadata');
  }
  stateJSON(document.state);
  return document;
}

function metadata({state, ...rest}) { return rest; }

function syncDirectory(directory) {
  const fd = fs.openSync(directory, fs.constants.O_RDONLY | fs.constants.O_NOFOLLOW);
  try { fs.fsyncSync(fd); } finally { fs.closeSync(fd); }
}

/**
 * Synchronous local store; normalizeState is a synchronous state -> state hook.
 * Methods return detached documents, except list() (metadata[]) and remove()
 * ({id, removed: true}). All validation/conflict errors have statusCode.
 *
 * New records start at revision 1. An absent id generates a UUID; a supplied,
 * unused UUID also creates a record. Existing saves require baseRevision;
 * remove accepts an optional matching baseRevision. A missing record with a
 * baseRevision is 404, never an accidental recreation after deletion.
 *
 * Use one Studio process per directory. Synchronous commits prevent interleaved
 * writes in that process, including across store instances. Atomic replacement
 * protects readers/crashes; it is not a cross-process compare-and-swap lock.
 * The configured directory and its ancestors must remain under caller control.
 */
export function createWorkspaceStore({dir, normalizeState = value => value} = {}) {
  if (typeof dir !== 'string' || !dir.trim() || dir.includes('\0')) throw error(400, 'A workspace directory is required');
  if (typeof normalizeState !== 'function') throw error(400, 'normalizeState must be a function');
  const requestedDirectory = path.resolve(dir);
  let firstCreated;
  try {
    firstCreated = fs.mkdirSync(requestedDirectory, {recursive: true, mode: 0o700});
    const stat = fs.lstatSync(requestedDirectory);
    if (!stat.isDirectory() || stat.isSymbolicLink()) throw error(400, 'Workspace directory must be a real directory');
  } catch (cause) {
    if (cause.code === 'EEXIST' || cause.code === 'ENOTDIR') throw error(400, 'Workspace directory must be a real directory', cause);
    throw cause;
  }
  const directory = fs.realpathSync(requestedDirectory), identity = fs.lstatSync(directory);
  if (firstCreated) {
    const stop = fs.realpathSync(path.dirname(firstCreated));
    for (let current = directory; ; current = path.dirname(current)) {
      syncDirectory(current);
      if (current === stop) break;
    }
  }

  function checkDirectory() {
    let stat;
    try { stat = fs.lstatSync(directory); }
    catch (cause) { throw error(409, 'Workspace directory is no longer available', cause); }
    if (!stat.isDirectory() || stat.isSymbolicLink() || stat.dev !== identity.dev || stat.ino !== identity.ino ||
        fs.realpathSync(directory) !== directory) {
      throw error(409, 'Workspace directory changed; reopen the store');
    }
  }

  function read(id) {
    checkDirectory();
    let fd;
    try {
      fd = fs.openSync(path.join(directory, `${id}.json`), fs.constants.O_RDONLY | fs.constants.O_NOFOLLOW | fs.constants.O_NONBLOCK);
      const before = fs.fstatSync(fd, {bigint: true});
      if (!before.isFile()) throw error(400, 'Workspace document must be a regular file');
      if (before.size > BigInt(MAX_DOCUMENT_BYTES)) throw error(413, 'Workspace document exceeds its size limit');
      // One extra byte detects growth without an unbounded readFile allocation.
      const bytes = Buffer.alloc(Number(before.size) + 1);
      let length = 0, count;
      while (length < bytes.length && (count = fs.readSync(fd, bytes, length, bytes.length - length, length))) length += count;
      const after = fs.fstatSync(fd, {bigint: true});
      if (after.size > BigInt(MAX_DOCUMENT_BYTES) || length > MAX_DOCUMENT_BYTES) throw error(413, 'Workspace document exceeds its size limit');
      if (BigInt(length) !== before.size || after.size !== before.size || after.mtimeNs !== before.mtimeNs || after.ctimeNs !== before.ctimeNs) {
        throw error(400, 'Workspace document changed while reading');
      }
      let document;
      try { document = JSON.parse(decoder.decode(bytes.subarray(0, length))); }
      catch (cause) { throw error(400, 'Workspace document is not valid UTF-8 JSON', cause); }
      return validateDocument(document, id);
    } catch (cause) {
      if (cause.code === 'ENOENT') throw error(404, 'Workspace not found', cause);
      if (['ELOOP', 'ENOTDIR', 'EISDIR', 'ENXIO'].includes(cause.code)) throw error(400, 'Unsafe workspace document path', cause);
      throw cause;
    } finally { if (fd !== undefined) fs.closeSync(fd); }
  }

  function normalized(state) {
    const input = JSON.parse(stateJSON(state));
    let output;
    try { output = normalizeState(input); }
    catch (cause) { throw error(cause?.statusCode === 413 ? 413 : 400, 'Workspace state normalization failed', cause); }
    if (types.isPromise(output)) {
      // Report the synchronous API contract without leaving an accidental async
      // hook's rejection unobserved (which could otherwise terminate Studio).
      Promise.prototype.then.call(output, () => {}, () => {});
      throw error(400, 'normalizeState must return plain JSON synchronously');
    }
    return JSON.parse(stateJSON(output));
  }

  function save(spec) {
    record(spec, ['id', 'name', 'state', 'baseRevision'], 'Workspace save');
    const id = spec.id === undefined ? randomUUID() : workspaceId(spec.id);
    const name = workspaceName(spec.name), expected = baseRevision(spec.baseRevision);
    if (expected !== undefined && spec.id === undefined) throw error(400, 'baseRevision requires a workspace id');
    // Normalize before reading the revision: even a reentrant hook cannot
    // validate an old revision and then overwrite a newer save in this process.
    const state = normalized(spec.state);
    checkDirectory();
    let previous;
    try { previous = read(id); } catch (cause) { if (cause.statusCode !== 404) throw cause; }
    if (!previous && expected !== undefined) throw error(404, 'Workspace not found');
    if (previous && (expected === undefined || expected !== previous.revision)) {
      throw error(409, 'Workspace revision conflict; reload before saving');
    }
    const revision = previous ? previous.revision + 1 : 1;
    const time = Math.max(Date.now(), previous ? Date.parse(previous.updatedAt) + 1 : 0);
    if (!Number.isSafeInteger(revision) || !Number.isFinite(new Date(time).getTime())) throw error(409, 'Workspace revision or timestamp is exhausted');
    const updatedAt = new Date(time).toISOString();
    const document = {schema: 'arachnid.workspace', version: 1, id, name, revision,
      createdAt: previous?.createdAt ?? updatedAt, updatedAt, state};
    const destination = path.join(directory, `${id}.json`);
    const temporary = path.join(directory, `.${id}.${randomUUID()}.tmp`);
    let fd, temporaryExists = false;
    try {
      fd = fs.openSync(temporary, fs.constants.O_WRONLY | fs.constants.O_CREAT | fs.constants.O_EXCL | fs.constants.O_NOFOLLOW, 0o600);
      temporaryExists = true;
      fs.writeFileSync(fd, JSON.stringify(document) + '\n', 'utf8');
      fs.fsyncSync(fd);
      fs.closeSync(fd);
      fd = undefined;
      checkDirectory();
      if (previous) {
        fs.renameSync(temporary, destination);
        temporaryExists = false;
      } else {
        // A create must never replace a file that appeared in the meantime.
        try { fs.linkSync(temporary, destination); }
        catch (cause) { if (cause.code === 'EEXIST') throw error(409, 'Workspace already exists', cause); throw cause; }
        fs.unlinkSync(temporary);
        temporaryExists = false;
      }
      syncDirectory(directory);
    } finally {
      if (fd !== undefined) fs.closeSync(fd);
      if (temporaryExists) fs.unlinkSync(temporary);
    }
    return document;
  }

  function get(id) {
    const document = read(workspaceId(id));
    return {...document, state: normalized(document.state)};
  }

  function list() {
    checkDirectory();
    const results = [];
    for (const filename of fs.readdirSync(directory)) {
      if (!filename.endsWith('.json')) continue;
      const id = filename.slice(0, -5);
      if (!UUID.test(id) || id !== id.toLowerCase()) continue;
      try { results.push(metadata(read(id))); }
      catch (cause) {
        // A broken/untrusted record must not hide the other workspaces. Disk
        // permission/I/O errors still surface; only invalid/missing files skip.
        if (![400, 404, 413].includes(cause.statusCode)) throw cause;
      }
    }
    return results.sort((a, b) => Date.parse(b.updatedAt) - Date.parse(a.updatedAt) || a.id.localeCompare(b.id));
  }

  function remove(id, options = {}) {
    id = workspaceId(id);
    record(options, ['baseRevision'], 'Workspace removal options');
    const expected = baseRevision(options.baseRevision), document = read(id);
    if (expected !== undefined && expected !== document.revision) throw error(409, 'Workspace revision conflict; reload before removing');
    checkDirectory();
    fs.unlinkSync(path.join(directory, `${id}.json`));
    syncDirectory(directory);
    return {id, removed: true};
  }

  return {list, get, save, remove};
}
