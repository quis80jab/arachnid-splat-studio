// Source-card thumbnails: placeholder → image swap fed by /api/thumbnail.
// The request is deferred until the card is near the viewport, results are
// memoised per URL (object URLs are revoked on eviction), and a 404 becomes an
// honest "No preview · reason" instead of a broken image.
const MEMO_LIMIT = 160;
const memo = new Map();
let styleInjected = false;

export function thumbnailAlt(item) { return `Preview of ${item?.name || item?.id || 'recording'}`; }

export function noPreviewText(reason) {
  const text = String(reason || '').replace(/\s+/g, ' ').trim();
  return text ? `No preview · ${text}` : 'No preview';
}

function remember(url, value, {revoke}) {
  memo.delete(url);
  memo.set(url, value);
  while (memo.size > MEMO_LIMIT) {
    const [oldest, entry] = memo.entries().next().value;
    memo.delete(oldest);
    Promise.resolve(entry).then(v => { if (v?.objectUrl) revoke?.(v.objectUrl); }).catch(() => {});
  }
}

/** Resolve a thumbnail URL once: {ok:true, objectUrl} or {ok:false, reason}. */
export function resolveThumbnail(url, {fetchImpl = globalThis.fetch, createObjectURL = globalThis.URL?.createObjectURL?.bind(globalThis.URL), revoke = globalThis.URL?.revokeObjectURL?.bind(globalThis.URL), signal} = {}) {
  if (memo.has(url)) return memo.get(url);
  const task = (async () => {
    let response;
    try { response = await fetchImpl(url, {signal, headers: {Accept: 'image/*, application/json'}}); }
    catch (error) { return {ok: false, reason: error?.name === 'AbortError' ? 'cancelled' : 'thumbnail service unreachable', transient: true}; }
    if (response.ok) {
      const blob = await response.blob();
      return {ok: true, objectUrl: createObjectURL ? createObjectURL(blob) : url, contentType: response.headers?.get?.('content-type') || null};
    }
    let body = null;
    try { body = await response.json(); } catch { body = null; }
    return {ok: false, reason: body?.error || `HTTP ${response.status}`, code: body?.code || null, transient: response.status >= 500};
  })();
  remember(url, task, {revoke});
  task.then(value => {
    // Only successes and hard "no preview" verdicts stay memoised; transient
    // failures are retried on the next render.
    if (value?.transient) memo.delete(url);
    else remember(url, value, {revoke});
  }).catch(() => memo.delete(url));
  return task;
}

export function clearThumbnailMemo({revoke = globalThis.URL?.revokeObjectURL?.bind(globalThis.URL)} = {}) {
  for (const entry of memo.values()) Promise.resolve(entry).then(v => { if (v?.objectUrl) revoke?.(v.objectUrl); }).catch(() => {});
  memo.clear();
}

function ensureStyles(document) {
  if (styleInjected || !document?.head) return;
  styleInjected = true;
  const link = document.createElement('link');
  link.rel = 'stylesheet';
  link.href = './source-thumbnail.css';
  document.head.append(link);
}

let observer = null;
function defaultObserve(element, load) {
  if (typeof IntersectionObserver !== 'function') { load(); return; }
  observer ||= new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      observer.unobserve(entry.target);
      entry.target.__thumbLoad?.();
    }
  }, {rootMargin: '200px'});
  element.__thumbLoad = load;
  observer.observe(element);
}

/**
 * Build the thumbnail box for one source card. Returns null when the item
 * carries no `thumbnail` URL so callers can skip it cheaply.
 */
export function renderSourceThumbnail(item, {document = globalThis.document, fetchImpl, createObjectURL, revoke, observe = defaultObserve} = {}) {
  if (!item?.thumbnail || !document) return null;
  ensureStyles(document);
  const box = document.createElement('span');
  box.className = 'source-thumb';
  box.dataset.state = 'loading';
  box.setAttribute('aria-busy', 'true');
  const img = document.createElement('img');
  img.alt = thumbnailAlt(item);
  img.decoding = 'async';
  img.draggable = false;
  img.hidden = true;
  const note = document.createElement('span');
  note.className = 'source-thumb-note';
  note.textContent = 'Loading preview…';
  box.append(img, note);
  const settle = (state, text) => {
    box.dataset.state = state;
    box.setAttribute('aria-busy', 'false');
    note.textContent = text;
    note.title = text;
    if (state === 'ready') { note.hidden = true; img.hidden = false; }
  };
  const load = async () => {
    const result = await resolveThumbnail(item.thumbnail, {fetchImpl, createObjectURL, revoke});
    if (!result.ok) { settle('none', noPreviewText(result.reason)); return result; }
    await new Promise(resolve => {
      img.onload = () => { settle('ready', ''); resolve(); };
      img.onerror = () => { settle('none', noPreviewText('image could not be decoded')); resolve(); };
      img.src = result.objectUrl;
      if (img.complete && img.naturalWidth > 0) img.onload?.();
    });
    return result;
  };
  box.load = load;
  observe(box, load);
  return box;
}
