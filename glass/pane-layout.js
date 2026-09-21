/** Serializable pane preferences. No DOM, storage, or viewport globals. */
export const REVIEW_PANES = Object.freeze(['pre', 'post', 'map']);
export const PANE_DEFAULTS = Object.freeze({
  version: 1,
  sourceWidth: 270,
  dockHeight: 280, // Whole review dock, including its heading and padding.
  reviewWidths: Object.freeze({pre: 25 / 78, post: 25 / 78, map: 28 / 78}),
  visible: Object.freeze({sources: true, review: true, pre: true, post: true, map: true}),
  maximized: null,
});
export const defaults = PANE_DEFAULTS;

const finite = (value, fallback) => typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const record = value => value && typeof value === 'object' && !Array.isArray(value) ? value : {};

/** Omit viewport to sanitize saved preferences without shrinking them to the current screen. */
export function normalizePaneLayout(input = {}, viewport) {
  input = record(input);
  const bounds = paneBounds(viewport);
  const visible = {}, reviewWidths = {};
  for (const key of Object.keys(PANE_DEFAULTS.visible)) {
    const value = record(input.visible)[key];
    visible[key] = typeof value === 'boolean' ? value : PANE_DEFAULTS.visible[key];
  }
  for (const key of REVIEW_PANES) {
    const value = finite(record(input.reviewWidths)[key], PANE_DEFAULTS.reviewWidths[key]);
    reviewWidths[key] = value >= 0 ? value : PANE_DEFAULTS.reviewWidths[key];
  }
  const total = Object.values(reviewWidths).reduce((sum, value) => sum + value, 0);
  if (!total) Object.assign(reviewWidths, PANE_DEFAULTS.reviewWidths);
  else if (Math.abs(total - 1) > 1e-12) {
    // Scale first to support finite weights whose sum would overflow. Already
    // normalized snapshots are left exact, avoiding floating-point save churn.
    const scale = Math.max(...Object.values(reviewWidths));
    const scaledTotal = Object.values(reviewWidths).reduce((sum, value) => sum + value / scale, 0);
    for (const key of REVIEW_PANES) reviewWidths[key] = (reviewWidths[key] / scale) / scaledTotal;
  }
  let maximized = ['sources', 'workspace', ...REVIEW_PANES].includes(input.maximized) ? input.maximized : null;
  if (maximized === 'sources' && !visible.sources || REVIEW_PANES.includes(maximized) && (!visible.review || !visible[maximized])) maximized = null;
  return {
    version: 1,
    sourceWidth: clamp(finite(input.sourceWidth, PANE_DEFAULTS.sourceWidth), bounds.sourceMin, bounds.sourceMax),
    dockHeight: clamp(finite(input.dockHeight, PANE_DEFAULTS.dockHeight), bounds.dockMin, bounds.dockMax),
    reviewWidths, visible, maximized,
  };
}

/** Geometry constants match pane-controls.css. Explicit zero-sized viewports are supported. */
export function paneBounds(viewport = {}) {
  viewport = record(viewport);
  const width = Math.max(0, finite(viewport.width, 1920));
  const height = Math.max(0, finite(viewport.height, 2160));
  const edge = Math.min(8, width / 4);
  const bottom = Math.min(Math.max(0, finite(viewport.footerHeight, 22)) + 8, height / 6);
  const top = clamp(finite(viewport.top, finite(viewport.headerHeight, 56) + 8), 0, height - bottom);
  const innerWidth = Math.max(0, width - edge * 2);
  const availableHeight = Math.max(0, height - top - bottom);
  const gap = Math.min(8, innerWidth / 8, availableHeight / 8);
  const railHeight = viewport.railAvailable === false ? 0 : clamp(finite(viewport.railHeight, 86), 0, availableHeight * .4);
  const workspaceMin = Math.min(160, availableHeight * .28);
  const sourceMax = Math.min(520, Math.max(0, innerWidth - Math.min(360, innerWidth * .55) - gap));
  const dockMax = Math.min(900, Math.max(0, availableHeight - railHeight - gap * 2 - workspaceMin));
  return {width, height, edge, bottom, top, innerWidth, availableHeight, gap, railHeight,
    sourceMin: Math.min(180, sourceMax), sourceMax, dockMin: Math.min(210, dockMax), dockMax};
}

/** Proportional allocation with an adaptive pixel minimum; hidden weights stay untouched. */
function allocateWidths(panes, weights, available) {
  const widths = {pre: 0, post: 0, map: 0};
  const minimum = panes.length ? Math.min(140, available / panes.length) : 0;
  let remaining = [...panes], budget = available;
  while (remaining.length) {
    const total = remaining.reduce((sum, pane) => sum + weights[pane], 0);
    const share = pane => total ? budget * weights[pane] / total : budget / remaining.length;
    const small = remaining.filter(pane => share(pane) < minimum);
    if (!small.length) {
      for (const pane of remaining) widths[pane] = share(pane);
      break;
    }
    for (const pane of small) { widths[pane] = minimum; budget -= minimum; }
    remaining = remaining.filter(pane => !small.includes(pane));
  }
  return {widths, minimum};
}

/** Effective geometry is separate from capture(), so temporary viewport/maximize changes are lossless. */
export function paneLayoutMetrics(input = {}, viewport = {}) {
  viewport = record(viewport);
  const layout = normalizePaneLayout(input, viewport), bounds = paneBounds(viewport);
  const {visible} = layout;
  // A temporarily unavailable review view (e.g. Weave) must not leave a blank
  // workspace when a review pane was maximized. Keep its preference for return.
  const maximized = REVIEW_PANES.includes(layout.maximized) && viewport.reviewAvailable === false ? null : layout.maximized;
  const reviewMaximized = REVIEW_PANES.includes(maximized);
  const sourcesShown = maximized === 'sources' || !maximized && visible.sources;
  const reviewShown = (!maximized || reviewMaximized) && visible.review && viewport.reviewAvailable !== false;
  const railShown = (!maximized || reviewMaximized) && viewport.railAvailable !== false;
  const sourceWidth = sourcesShown ? (maximized === 'sources' ? bounds.innerWidth : layout.sourceWidth) : 0;
  const workspaceLeft = bounds.edge + (sourcesShown && maximized !== 'sources' ? sourceWidth + bounds.gap : 0);
  const workspaceWidth = Math.max(0, bounds.width - bounds.edge - workspaceLeft);
  const panes = reviewShown ? REVIEW_PANES.filter(pane => visible[pane] && (!reviewMaximized || maximized === pane)) : [];
  const railHeight = railShown ? bounds.railHeight : 0;
  const dockHeight = !reviewShown ? 0 : !panes.length ? Math.min(72, layout.dockHeight) : reviewMaximized
    ? Math.max(0, bounds.availableHeight - railHeight - (railHeight ? bounds.gap : 0)) : layout.dockHeight;
  const railBottom = bounds.bottom + (dockHeight ? dockHeight + bounds.gap : 0);
  const dockBottom = railBottom + (railHeight ? railHeight + bounds.gap : 0);
  const gridWidth = Math.max(0, workspaceWidth - 34); // 16px padding and 1px border, each side.
  const separatorSize = panes.length > 1 ? Math.min(10, gridWidth / (panes.length * 2)) : 0;
  const contentWidth = Math.max(0, gridWidth - separatorSize * Math.max(0, panes.length - 1));
  const {widths, minimum} = allocateWidths(panes, layout.reviewWidths, contentWidth);
  return {...bounds, layout, maximized, sourcesShown, reviewShown, railShown, reviewMaximized, sourceWidth,
    workspaceLeft, workspaceWidth, panes, dockHeight, railHeight, railBottom, dockBottom,
    gridWidth, separatorSize, contentWidth, widths, minimum};
}

/** Resize only an adjacent *visible* pair. The third pane retains its actual width. */
export function resizeReviewPair(input, left, right, delta, viewport = {}) {
  const layout = normalizePaneLayout(input), metrics = paneLayoutMetrics(layout, viewport);
  const position = metrics.panes.indexOf(left);
  if (position < 0 || metrics.panes[position + 1] !== right || !metrics.contentWidth) return layout;
  const total = metrics.widths[left] + metrics.widths[right];
  const nextLeft = clamp(metrics.widths[left] + finite(delta, 0), metrics.minimum, total - metrics.minimum);
  if (Math.abs(nextLeft - metrics.widths[left]) < 1e-9) return layout;
  const widths = {...metrics.widths, [left]: nextLeft, [right]: total - nextLeft};
  // Express the final visible pixel widths as relative weights. Hidden preferences survive.
  const sum = metrics.panes.reduce((value, pane) => value + layout.reviewWidths[pane], 0) || 1;
  for (const pane of metrics.panes) layout.reviewWidths[pane] = widths[pane] / metrics.contentWidth * sum;
  return normalizePaneLayout(layout);
}

export function paneLayoutPreset(name) {
  if (name === 'Review' || name === 'review') return normalizePaneLayout({
    sourceWidth: 240, dockHeight: 440, visible: {...PANE_DEFAULTS.visible, sources: false},
  });
  if (name === 'Compact' || name === 'compact') return normalizePaneLayout({
    sourceWidth: 220, dockHeight: 220, visible: {...PANE_DEFAULTS.visible, sources: false, map: false},
  });
  return normalizePaneLayout(PANE_DEFAULTS);
}
