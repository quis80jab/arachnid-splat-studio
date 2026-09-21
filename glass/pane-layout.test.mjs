import test from 'node:test';
import assert from 'node:assert/strict';
import {defaults, PANE_DEFAULTS, REVIEW_PANES, normalizePaneLayout, paneBounds, paneLayoutMetrics,
  paneLayoutPreset, resizeReviewPair} from './pane-layout.js';

const desktop = {width: 1440, height: 900};
const near = (actual, expected, message) => assert.ok(Math.abs(actual - expected) < 1e-7,
  `${message || 'approximately equal'}: ${actual} / ${expected}`);
const sum = values => values.reduce((a, b) => a + b, 0);

test('defaults and normalized snapshots are fresh, serializable, and versioned', () => {
  assert.equal(defaults, PANE_DEFAULTS);
  assert.ok(Object.isFrozen(defaults.visible));
  const a = normalizePaneLayout(), b = normalizePaneLayout();
  assert.deepEqual(a, b);
  assert.notEqual(a, b); assert.notEqual(a.visible, b.visible); assert.notEqual(a.reviewWidths, b.reviewWidths);
  a.visible.pre = false; a.reviewWidths.map = 5;
  assert.equal(b.visible.pre, true); assert.equal(b.reviewWidths.map, defaults.reviewWidths.map);
  assert.deepEqual(normalizePaneLayout(JSON.parse(JSON.stringify(b))), b);
  assert.equal(b.version, 1);
});

test('normalization tolerates missing, malformed and non-finite persisted input', () => {
  for (const value of [null, undefined, false, 'bad', [], 42]) assert.deepEqual(normalizePaneLayout(value), normalizePaneLayout());
  const malformed = normalizePaneLayout({version: 900, sourceWidth: Infinity, dockHeight: NaN,
    visible: {pre: 0, post: null, sources: 'false', map: false},
    reviewWidths: {pre: NaN, post: Infinity, map: -100}, maximized: 'constructor', surprise: true});
  assert.equal(malformed.sourceWidth, 270); assert.equal(malformed.dockHeight, 280);
  assert.deepEqual(malformed.visible, {...defaults.visible, map: false});
  assert.equal(malformed.maximized, null); assert.equal(malformed.reviewWidths.map, defaults.reviewWidths.map);
  assert.equal('surprise' in malformed, false);
});

test('normalization does not mutate frozen snapshots or nested objects', () => {
  const saved = Object.freeze({...defaults, sourceWidth: 420, visible: Object.freeze({...defaults.visible, post: false}),
    reviewWidths: Object.freeze({pre: 2, post: 3, map: 4})});
  normalizePaneLayout(saved, {width: 320, height: 320});
  resizeReviewPair(saved, 'pre', 'map', 100, desktop);
  assert.equal(saved.sourceWidth, 420); assert.equal(saved.reviewWidths.post, 3);
});

test('professional geometry has exact header, footer, source and transport offsets', () => {
  const m = paneLayoutMetrics(defaults, desktop);
  assert.deepEqual({top: m.top, edge: m.edge, bottom: m.bottom, gap: m.gap, source: m.sourceWidth,
    left: m.workspaceLeft, right: m.width - m.workspaceLeft - m.workspaceWidth,
    dock: m.dockHeight, railBottom: m.railBottom, workspaceBottom: m.dockBottom},
  {top: 64, edge: 8, bottom: 30, gap: 8, source: 270, left: 286, right: 8,
    dock: 280, railBottom: 318, workspaceBottom: 412});
  const hidden = paneLayoutMetrics({...defaults, visible: {...defaults.visible, sources: false}}, desktop);
  assert.equal(hidden.workspaceLeft, 8); assert.equal(hidden.workspaceWidth, 1424);
  const custom = paneLayoutMetrics(defaults, {...desktop, headerHeight: 70, footerHeight: 28});
  assert.equal(custom.top, 78); assert.equal(custom.bottom, 36);
});

test('desktop Sources and dock sizes clamp to their advertised limits', () => {
  const bounds = paneBounds(desktop);
  const small = normalizePaneLayout({sourceWidth: -20, dockHeight: -1}, desktop);
  const large = normalizePaneLayout({sourceWidth: 1e8, dockHeight: 1e8}, desktop);
  assert.equal(small.sourceWidth, bounds.sourceMin); assert.equal(large.sourceWidth, bounds.sourceMax);
  assert.equal(small.dockHeight, bounds.dockMin); assert.equal(large.dockHeight, bounds.dockMax);
  assert.ok(large.dockHeight + bounds.railHeight + bounds.gap * 2 + 160 <= bounds.availableHeight);
});

test('narrow and short viewports relax minimums without negative or overflowing geometry', () => {
  for (const width of [0, 1, 120, 240, 320, 480, 768, 1440]) {
    for (const height of [0, 1, 64, 150, 320, 600, 900]) {
      const view = {width, height};
      const m = paneLayoutMetrics({sourceWidth: 10000, dockHeight: 10000}, view);
      for (const key of ['edge', 'top', 'bottom', 'sourceWidth', 'workspaceLeft', 'workspaceWidth', 'dockHeight', 'gridWidth', 'separatorSize', 'contentWidth']) {
        assert.ok(Number.isFinite(m[key]) && m[key] >= 0, `${width}x${height} ${key}`);
      }
      assert.ok(m.workspaceLeft + m.workspaceWidth + m.edge <= width + 1e-7);
      assert.ok(m.top + m.bottom <= height + 1e-7);
      assert.ok(m.dockBottom <= height - m.top + 1e-7);
      near(sum(Object.values(m.widths)), m.contentWidth);
      for (const pane of REVIEW_PANES) assert.ok(m.widths[pane] >= m.minimum - 1e-7);
      const normalized = normalizePaneLayout(defaults, view);
      assert.deepEqual(normalizePaneLayout(normalized, view), normalized);
    }
  }
});

test('every visibility combination reclaims hidden space and preserves stored pane weights', () => {
  const keys = Object.keys(defaults.visible);
  for (let mask = 0; mask < 32; mask++) {
    const visible = Object.fromEntries(keys.map((key, index) => [key, !!(mask & (1 << index))]));
    const saved = normalizePaneLayout({...defaults, visible, reviewWidths: {pre: 2, post: 3, map: 4}});
    const m = paneLayoutMetrics(saved, desktop);
    const expected = visible.review ? REVIEW_PANES.filter(pane => visible[pane]) : [];
    assert.deepEqual(m.panes, expected);
    near(saved.reviewWidths.pre, 2 / 9); near(saved.reviewWidths.post, 3 / 9); near(saved.reviewWidths.map, 4 / 9);
    assert.equal(m.workspaceLeft, visible.sources ? 286 : 8);
    for (const pane of REVIEW_PANES) if (!expected.includes(pane)) assert.equal(m.widths[pane], 0);
    if (expected.length) near(sum(Object.values(m.widths)), m.contentWidth);
    else assert.ok(m.dockHeight <= 72);
    if (!visible.review) assert.equal(m.railBottom, 30);
  }
});

test('hidden parent view flags release dock and rail space without changing preferences', () => {
  const saved = normalizePaneLayout();
  const m = paneLayoutMetrics(saved, {...desktop, railAvailable: false, reviewAvailable: false});
  assert.equal(m.dockBottom, 30); assert.equal(m.dockHeight, 0); assert.equal(m.railHeight, 0);
  assert.deepEqual(saved.visible, defaults.visible);
  const maximized = {...saved, maximized: 'map'};
  const weave = paneLayoutMetrics(maximized, {...desktop, railAvailable: false, reviewAvailable: false});
  assert.equal(weave.maximized, null); assert.equal(weave.sourcesShown, true);
  assert.equal(maximized.maximized, 'map');
  assert.equal(paneLayoutMetrics(maximized, desktop).maximized, 'map');
});

test('a single review pane fills the grid and has no separators', () => {
  for (const active of REVIEW_PANES) {
    const visible = {...defaults.visible, ...Object.fromEntries(REVIEW_PANES.map(key => [key, key === active]))};
    const m = paneLayoutMetrics({...defaults, visible}, desktop);
    assert.deepEqual(m.panes, [active]); assert.equal(m.separatorSize, 0);
    near(m.widths[active], m.gridWidth);
  }
});

test('extreme review proportions still respect the adaptive pixel minimum', () => {
  for (const width of [320, 780, 1440, 2560]) {
    const m = paneLayoutMetrics({reviewWidths: {pre: .01, post: 100, map: .01}}, {width, height: 900});
    near(sum(Object.values(m.widths)), m.contentWidth);
    for (const key of m.panes) assert.ok(m.widths[key] >= m.minimum - 1e-7);
  }
});

test('adjacent pair drag moves the divider and leaves the third pane at its rendered width', () => {
  const saved = normalizePaneLayout(), before = paneLayoutMetrics(saved, desktop);
  const resized = resizeReviewPair(saved, 'pre', 'post', 60, desktop);
  const after = paneLayoutMetrics(resized, desktop);
  near(after.widths.pre, before.widths.pre + 60);
  near(after.widths.post, before.widths.post - 60);
  near(after.widths.map, before.widths.map);
  assert.deepEqual(saved, normalizePaneLayout());
});

test('pair limits support Home/End without collapsing panes', () => {
  for (const delta of [-1e9, 1e9]) {
    const before = paneLayoutMetrics(defaults, desktop);
    const after = paneLayoutMetrics(resizeReviewPair(defaults, 'post', 'map', delta, desktop), desktop);
    near(after.widths.pre, before.widths.pre);
    near(after.widths[delta < 0 ? 'post' : 'map'], after.minimum);
  }
});

test('when POST is hidden, PRE/map become adjacent and POST preference survives', () => {
  const saved = normalizePaneLayout({...defaults, visible: {...defaults.visible, post: false}});
  const before = paneLayoutMetrics(saved, desktop);
  const resized = resizeReviewPair(saved, 'pre', 'map', 70, desktop);
  const after = paneLayoutMetrics(resized, desktop);
  near(after.widths.pre, before.widths.pre + 70);
  assert.equal(resized.reviewWidths.post, saved.reviewWidths.post);
  const restored = normalizePaneLayout({...resized, visible: {...resized.visible, post: true}});
  assert.equal(restored.reviewWidths.post, saved.reviewWidths.post);
});

test('divider motion remains accurate with very large or tiny saved relative weights', () => {
  for (const reviewWidths of [{pre: 100, post: 100, map: 100}, {pre: .01, post: .01, map: 100},
    {pre: 1e300, post: 1e300, map: 1e308}]) {
    const saved = normalizePaneLayout({reviewWidths, visible: {...defaults.visible, map: false}});
    const before = paneLayoutMetrics(saved, desktop);
    const resized = resizeReviewPair(saved, 'pre', 'post', 60, desktop);
    const after = paneLayoutMetrics(resized, desktop);
    near(after.widths.pre - before.widths.pre, 60);
    assert.equal(resized.reviewWidths.map, saved.reviewWidths.map);
    assert.deepEqual(normalizePaneLayout(resized), resized);
  }
  const overflow = normalizePaneLayout({reviewWidths: {pre: 1e308, post: 1e308, map: 1e308}});
  near(sum(Object.values(overflow.reviewWidths)), 1);
  const zero = normalizePaneLayout({reviewWidths: {pre: 0, post: 0, map: 0}});
  assert.deepEqual(zero.reviewWidths, defaults.reviewWidths);
});

test('a click with no movement does not rewrite a clamped review snapshot', () => {
  const saved = normalizePaneLayout({reviewWidths: {pre: 0, post: 1, map: 0}});
  assert.deepEqual(resizeReviewPair(saved, 'pre', 'post', 0, desktop), saved);
  assert.deepEqual(resizeReviewPair(saved, 'pre', 'post', -100, desktop), saved);
});

test('invalid/nonadjacent/hidden pairs and zero-width drags are no-ops', () => {
  const saved = normalizePaneLayout();
  for (const pair of [['pre', 'map'], ['post', 'pre'], ['nope', 'map']]) {
    assert.deepEqual(resizeReviewPair(saved, ...pair, 80, desktop), saved);
  }
  assert.deepEqual(resizeReviewPair(saved, 'pre', 'post', 80, {width: 0, height: 0}), saved);
  const hidden = normalizePaneLayout({...saved, visible: {...saved.visible, review: false}});
  assert.deepEqual(resizeReviewPair(hidden, 'pre', 'post', 80, desktop), hidden);
});

test('maximize is a lossless effective layout for all five panes', () => {
  const saved = normalizePaneLayout({sourceWidth: 430, dockHeight: 390, reviewWidths: {pre: 3, post: 2, map: 1}});
  for (const key of ['sources', 'workspace', ...REVIEW_PANES]) {
    const snapshot = normalizePaneLayout({...saved, maximized: key});
    const m = paneLayoutMetrics(snapshot, desktop);
    assert.deepEqual({...snapshot, maximized: null}, saved);
    assert.equal(m.workspaceLeft, 8);
    if (REVIEW_PANES.includes(key)) {
      assert.deepEqual(m.panes, [key]); assert.equal(m.sourcesShown, false);
      near(m.dockHeight + m.railHeight + m.gap, m.availableHeight);
      near(m.widths[key], m.gridWidth);
    } else {
      assert.equal(m.dockHeight, 0); assert.equal(m.railHeight, 0);
      if (key === 'sources') assert.equal(m.sourceWidth, m.innerWidth);
    }
    assert.deepEqual(normalizePaneLayout({...snapshot, maximized: null}), saved);
  }
});

test('hiding a maximized pane or its review parent safely exits maximize', () => {
  for (const key of ['sources', ...REVIEW_PANES]) {
    const normalized = normalizePaneLayout({...defaults, maximized: key, visible: {...defaults.visible, [key]: false}});
    assert.equal(normalized.maximized, null);
  }
  const noDock = normalizePaneLayout({...defaults, maximized: 'pre', visible: {...defaults.visible, review: false}});
  assert.equal(noDock.maximized, null);
});

test('Editing, Review and Compact presets return isolated, complete snapshots', () => {
  const editing = paneLayoutPreset('Editing'), review = paneLayoutPreset('Review'), compact = paneLayoutPreset('Compact');
  assert.deepEqual(editing, normalizePaneLayout(defaults));
  assert.equal(review.visible.sources, false); assert.ok(review.dockHeight > editing.dockHeight);
  assert.equal(compact.visible.sources, false); assert.equal(compact.visible.map, false);
  assert.equal(compact.maximized, null);
  review.visible.pre = false;
  assert.equal(paneLayoutPreset('Review').visible.pre, true);
  assert.deepEqual(paneLayoutPreset('unknown'), editing);
});

test('snapshot survives resize, hide, maximize, narrow viewport and JSON round trip', () => {
  let saved = normalizePaneLayout({sourceWidth: 490, dockHeight: 510});
  saved = resizeReviewPair(saved, 'post', 'map', -85, desktop);
  saved = normalizePaneLayout({...saved, maximized: 'post', visible: {...saved.visible, pre: false}});
  const snapshot = JSON.stringify(saved);
  for (const view of [{width: 320, height: 480}, {width: 2560, height: 1440}, desktop]) paneLayoutMetrics(saved, view);
  assert.equal(JSON.stringify(saved), snapshot);
  assert.deepEqual(normalizePaneLayout(JSON.parse(snapshot)), saved);
  assert.equal(saved.sourceWidth, 490); assert.equal(saved.dockHeight, 510);
});
