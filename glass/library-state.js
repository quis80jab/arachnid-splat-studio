const ITEM_FIELDS = [
  'provider', 'id', 'name', 'kind', 'source', 'detail', 'sourceType',
  'camera', 'bytes', 'modifiedAt', 'previewable', 'captureId',
  'captureName', 'topic', 'scanId', 'siteId', 'url',
];

function text(value, max = 800) {
  return typeof value === 'string' ? value.slice(0, max) : null;
}

export function sourceKey(item) {
  const provider = text(item?.provider, 80) || 'catalog';
  const id = text(item?.id, 1200);
  if (!id) throw Error('Library item needs an id');
  return `${provider}:${id}`;
}

export function snapshotItem(item) {
  const out = {};
  for (const field of ITEM_FIELDS) {
    const value = item?.[field];
    if (typeof value === 'string') out[field] = value.slice(0, 2000);
    else if (typeof value === 'number' && Number.isFinite(value)) out[field] = value;
    else if (typeof value === 'boolean') out[field] = value;
    else if (value === null) out[field] = null;
  }
  out.provider ||= 'catalog';
  if (!out.id || !out.name) throw Error('Library item needs an id and name');
  return out;
}

export function normalizeLibrary(raw = {}) {
  const folders = [];
  const folderIds = new Set();
  for (const folder of Array.isArray(raw.folders) ? raw.folders : []) {
    const id = text(folder?.id, 120);
    const name = text(folder?.name, 120)?.trim();
    if (!id || !name || folderIds.has(id)) continue;
    folderIds.add(id);
    folders.push({ id, name });
  }
  const items = {};
  for (const value of Object.values(raw.items || {})) {
    try {
      const item = snapshotItem(value);
      items[sourceKey(item)] = item;
    } catch {}
  }
  const favorites = [...new Set((Array.isArray(raw.favorites) ? raw.favorites : [])
    .filter(key => typeof key === 'string' && key.length <= 1400))];
  const placements = {};
  for (const [key, folderId] of Object.entries(raw.placements || {})) {
    if (key.length <= 1400 && folderIds.has(folderId)) placements[key] = folderId;
  }
  return { version: 1, folders, favorites, placements, items };
}

export function rememberItems(state, additions) {
  const next = normalizeLibrary(state);
  for (const value of additions || []) {
    const item = snapshotItem(value);
    next.items[sourceKey(item)] = item;
  }
  return next;
}

export function toggleFavorite(state, itemOrKey) {
  let next = normalizeLibrary(state);
  const key = typeof itemOrKey === 'string' ? itemOrKey : sourceKey(itemOrKey);
  if (typeof itemOrKey !== 'string') next = rememberItems(next, [itemOrKey]);
  const favorites = new Set(next.favorites);
  favorites.has(key) ? favorites.delete(key) : favorites.add(key);
  next.favorites = [...favorites];
  return next;
}

export function createFolder(state, name, id) {
  const next = normalizeLibrary(state);
  const clean = text(name, 120)?.trim();
  if (!clean) throw Error('Name the folder');
  if (next.folders.some(folder => folder.name.toLowerCase() === clean.toLowerCase())) {
    throw Error('A folder already has that name');
  }
  const folderId = id || `folder-${Date.now().toString(36)}`;
  next.folders.push({ id: folderId, name: clean });
  return next;
}

export function moveItems(state, additions, folderId) {
  let next = rememberItems(state, additions);
  if (folderId && !next.folders.some(folder => folder.id === folderId)) throw Error('Unknown folder');
  for (const item of additions || []) {
    const key = sourceKey(item);
    if (folderId) next.placements[key] = folderId;
    else delete next.placements[key];
  }
  return next;
}

export function itemsInCollection(state, collection = 'all', query = '') {
  const current = normalizeLibrary(state);
  const q = String(query || '').trim().toLowerCase();
  let entries = Object.entries(current.items);
  if (collection === 'favorites') {
    const favorites = new Set(current.favorites);
    entries = entries.filter(([key]) => favorites.has(key));
  } else if (collection !== 'all') {
    entries = entries.filter(([key]) => current.placements[key] === collection);
  }
  return entries.map(([, item]) => item)
    .filter(item => !q || `${item.name} ${item.source || ''} ${item.topic || ''}`.toLowerCase().includes(q))
    .sort((a, b) => a.name.localeCompare(b.name));
}

export function selectionAfterClick(current, key, { toggle = false, range = false, orderedKeys = [], anchor = null } = {}) {
  const selected = new Set(current || []);
  if (range && anchor && orderedKeys.includes(anchor) && orderedKeys.includes(key)) {
    const a = orderedKeys.indexOf(anchor), b = orderedKeys.indexOf(key);
    for (const value of orderedKeys.slice(Math.min(a, b), Math.max(a, b) + 1)) selected.add(value);
    return { selected, anchor };
  }
  if (toggle) selected.has(key) ? selected.delete(key) : selected.add(key);
  else { selected.clear(); selected.add(key); }
  return { selected, anchor: key };
}
