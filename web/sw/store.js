// Browser-side persistence for the web build (IndexedDB, per browser profile):
//   kv          library state and other small documents
//   captures    the capture catalog: S3 objects registered for streaming
//   workspaces  saved workspace documents
//   runs        finished in-browser model runs (job JSON; the service worker can be stopped at any time)
//   blobs       per-frame PNGs of those runs (model input, semantic rasters) and annotation exports
//   exports     annotation export jobs
// Nothing here is shared between browsers or users.

const DB_NAME = 'arachnid-studio-web', DB_VERSION = 2;
let opening = null;

function open() {
  opening ??= new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains('kv')) db.createObjectStore('kv');
      if (!db.objectStoreNames.contains('captures')) db.createObjectStore('captures', {keyPath: 'id'});
      if (!db.objectStoreNames.contains('workspaces')) db.createObjectStore('workspaces', {keyPath: 'id'});
      if (!db.objectStoreNames.contains('runs')) db.createObjectStore('runs', {keyPath: 'id'});
      if (!db.objectStoreNames.contains('blobs')) db.createObjectStore('blobs');
      if (!db.objectStoreNames.contains('exports')) db.createObjectStore('exports', {keyPath: 'id'});
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => { opening = null; reject(request.error); };
  });
  return opening;
}

async function tx(store, mode, work) {
  const db = await open();
  return new Promise((resolve, reject) => {
    const t = db.transaction(store, mode), s = t.objectStore(store);
    let result;
    Promise.resolve(work(s, value => { result = value; })).catch(reject);
    t.oncomplete = () => resolve(result);
    t.onerror = () => reject(t.error);
    t.onabort = () => reject(t.error || new Error('IndexedDB transaction aborted'));
  });
}
const req = r => new Promise((resolve, reject) => { r.onsuccess = () => resolve(r.result); r.onerror = () => reject(r.error); });

export const kv = {
  get: key => tx('kv', 'readonly', async (s, done) => done(await req(s.get(key)))),
  set: (key, value) => tx('kv', 'readwrite', s => { s.put(value, key); }),
};

function table(name) {
  return {
    all: () => tx(name, 'readonly', async (s, done) => done(await req(s.getAll()))),
    get: id => tx(name, 'readonly', async (s, done) => done(await req(s.get(id)))),
    put: value => tx(name, 'readwrite', s => { s.put(value); }),
    delete: id => tx(name, 'readwrite', s => { s.delete(id); }),
  };
}
export const captures = table('captures');
export const workspaces = table('workspaces');
export const runs = table('runs');
export const exportsTable = table('exports');
export const blobs = {
  get: key => tx('blobs', 'readonly', async (s, done) => done(await req(s.get(key)))),
  set: (key, value) => tx('blobs', 'readwrite', s => { s.put(value, key); }),
  setMany: entries => tx('blobs', 'readwrite', s => { for (const [key, value] of entries) s.put(value, key); }),
  deletePrefix: prefix => tx('blobs', 'readwrite', s => { s.delete(IDBKeyRange.bound(prefix, prefix + '\uffff')); }),
};
