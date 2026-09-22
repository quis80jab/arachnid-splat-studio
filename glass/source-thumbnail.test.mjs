import test from 'node:test';
import assert from 'node:assert/strict';
import {renderSourceThumbnail, resolveThumbnail, clearThumbnailMemo, thumbnailAlt, noPreviewText} from './source-thumbnail.js';

function dom() {
  const make = tag => ({tag, children: [], attributes: {}, dataset: {}, hidden: false, textContent: '', className: '',
    append(...c) { this.children.push(...c); }, setAttribute(k, v) { this.attributes[k] = v; }, getAttribute(k) { return this.attributes[k]; }});
  const head = make('head');
  return {head, createElement: make};
}
const okFetch = calls => async (url, options) => { calls.push({url, options}); return {ok: true, status: 200, headers: {get: () => 'image/png'}, blob: async () => ({blob: url})}; };
const failFetch = (status, body) => async () => ({ok: false, status, json: async () => body});
const urls = {createObjectURL: blob => `blob:${blob.blob}`, revoke: () => {}};
let counter = 0;
const item = () => ({id: `rig/s1/scan-${++counter}.bag`, name: `scan-${counter}.bag`, thumbnail: `/api/thumbnail?id=rig%2Fs1%2Fscan-${counter}.bag&bytes=9`});

test('placeholder renders immediately, then swaps to the image without changing the box', async () => {
  clearThumbnailMemo(urls);
  const document = dom(), calls = [];
  let pending = null;
  const it = item();
  const box = renderSourceThumbnail(it, {document, fetchImpl: okFetch(calls), ...urls, observe: (el, load) => { pending = load; }});
  assert.equal(box.className, 'source-thumb');
  assert.equal(box.dataset.state, 'loading');
  assert.equal(box.getAttribute('aria-busy'), 'true');
  const [img, note] = box.children;
  assert.equal(img.tag, 'img');
  assert.equal(img.alt, 'Preview of scan-1.bag');
  assert.equal(img.hidden, true, 'no broken-image flash before bytes arrive');
  assert.equal(note.textContent, 'Loading preview…');
  assert.equal(calls.length, 0, 'nothing is fetched until the card is observed near the viewport');
  assert.ok(document.head.children.some(link => link.href === './source-thumbnail.css'), 'stylesheet is self-injected once');
  const done = pending();
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(calls[0].url, it.thumbnail);
  assert.equal(img.src, `blob:${it.thumbnail}`);
  img.onload();
  await done;
  assert.equal(box.dataset.state, 'ready');
  assert.equal(box.getAttribute('aria-busy'), 'false');
  assert.equal(img.hidden, false);
  assert.equal(note.hidden, true);
});

test('a 404 verdict becomes an honest "no preview" state with the server reason', async () => {
  clearThumbnailMemo(urls);
  const document = dom();
  const box = renderSourceThumbnail(item(), {document, fetchImpl: failFetch(404, {error: 'No colour image topic in this bag', code: 'THUMBNAIL_UNSUPPORTED'}), ...urls, observe: (el, load) => load()});
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(box.dataset.state, 'none');
  assert.equal(box.children[0].hidden, true);
  assert.equal(box.children[1].textContent, 'No preview · No colour image topic in this bag');
  assert.equal(box.children[1].title, 'No preview · No colour image topic in this bag');
  assert.equal(box.getAttribute('aria-busy'), 'false');
  assert.equal(noPreviewText('  spaced\n reason '), 'No preview · spaced reason');
  assert.equal(noPreviewText(''), 'No preview');
  assert.equal(thumbnailAlt({id: 'x/y/z.bag'}), 'Preview of x/y/z.bag');
});

test('results are memoised per URL; transient failures are retried on the next render', async () => {
  clearThumbnailMemo(urls);
  const calls = [];
  const it = item();
  const first = await resolveThumbnail(it.thumbnail, {fetchImpl: okFetch(calls), ...urls});
  const second = await resolveThumbnail(it.thumbnail, {fetchImpl: okFetch(calls), ...urls});
  assert.equal(first.ok, true);
  assert.equal(second, first);
  assert.equal(calls.length, 1, 're-rendering a listing does not refetch the same thumbnail');
  const transient = item();
  let attempts = 0;
  const flaky = async () => { attempts++; return {ok: false, status: 503, json: async () => ({error: 'S3 presign broker is unavailable'})}; };
  assert.equal((await resolveThumbnail(transient.thumbnail, {fetchImpl: flaky, ...urls})).transient, true);
  await resolveThumbnail(transient.thumbnail, {fetchImpl: flaky, ...urls});
  assert.equal(attempts, 2, '5xx verdicts are not memoised');
  const hard = item();
  const hardFetch = failFetch(404, {error: 'no'});
  await resolveThumbnail(hard.thumbnail, {fetchImpl: hardFetch, ...urls});
  const again = await resolveThumbnail(hard.thumbnail, {fetchImpl: async () => { throw Error('must not refetch'); }, ...urls});
  assert.equal(again.reason, 'no', '404 verdicts are memoised');
  const offline = await resolveThumbnail(item().thumbnail, {fetchImpl: async () => { throw Error('offline'); }, ...urls});
  assert.deepEqual([offline.ok, offline.reason], [false, 'thumbnail service unreachable']);
});

test('items without a thumbnail URL render nothing so cards stay unchanged', () => {
  assert.equal(renderSourceThumbnail({id: 'a', name: 'a.mcap'}, {document: dom()}), null);
  assert.equal(renderSourceThumbnail(null, {document: dom()}), null);
});
