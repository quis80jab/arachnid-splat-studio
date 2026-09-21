import {normalizePaneLayout, paneLayoutMetrics, paneLayoutPreset, resizeReviewPair, PANE_DEFAULTS, REVIEW_PANES} from './pane-layout.js';
import {mountAppearanceSettings} from './appearance.js';
export {normalizePaneLayout, PANE_DEFAULTS, defaults} from './pane-layout.js';

/**
 * Parent integration (mount AFTER Sources and transport have created their DOM):
 *   const panes = mountPaneControls({onChange: state => saveWorkspace({paneLayout: state})});
 *   panes.restore(savedWorkspace.paneLayout); // silent, also accepts undefined
 *   document.querySelector('#layout').onclick = () => panes.openMenu();
 *   // Include panes.capture() in workspace snapshots; panes.reset() emits onChange.
 *
 * This module loads pane-controls.css once. Parent pro-theme.css owns color/type;
 * this stylesheet owns pane coordinates. --studio-header-height (default 56px)
 * and --studio-footer-height (22px) may be supplied by the parent. The footer
 * selector is #studio-statusbar. reviewWidths are normalized relative shares.
 *
 * RETIRE these transport.js hooks, including their initialization:
 * - #dock-collapse.onclick / .collapsed toggling;
 * - #dock-resize pointer + keyboard handlers and glass-review-height storage;
 * - measureDock() and dockObserver (writes to --rail-bottom / --dock-bottom);
 * - [data-expand] image-dialog handlers and #map-expand.onclick.
 * Their original buttons/handle are hidden while mounted; new controls own resize,
 * hide and in-layout maximize. No existing onclick is reassigned here.
 *
 * Adapt workspace(showMap), #map-tab, #locate-frame, #model-locate and studio-view:
 * keep #pose-map inside .map-well with class 'docked'; for map focus, make the
 * flow/transport view available, then restore({...capture(), maximized:'map',
 * visible:{...capture().visible, review:true, map:true}}). Persist this parent
 * action explicitly because restore() is silent. Return to Flow by restoring
 * maximized:null. Existing hidden flags for Flow/Weave and rail are respected;
 * they must be changed by the parent before requesting a pane in another view.
 * Do not move #pose-map to body or toggle .map-well.expanded for pane maximize.
 * Playback hotkeys should ignore defaultPrevented and targets inside
 * [data-studio-pane-control] (our handled keys also stop propagation).
 *
 * capture() is a fresh JSON-safe preference snapshot. Resize/maximize rendering
 * does not overwrite saved sizes/visibility. restore() and viewport changes are
 * silent. A completed drag, keyboard resize, preset, reset, hide or maximize emits
 * one onChange(snapshot); pointercancel/Escape reverts an unfinished drag.
 * No storage, network API, media operation, DOM reparenting or OS window is used.
 */

const mounts = new WeakMap();
const LABELS = {sources: 'Sources', workspace: 'Workspace', review: 'Review dock', pre: 'PRE', post: 'POST', map: 'Map'};
const px = value => `${Math.max(0, value)}px`;

export function mountPaneControls({onChange = () => {}} = {}) {
  const doc = document, win = doc.defaultView;
  if (mounts.has(doc)) {
    const mounted = mounts.get(doc);
    mounted.setOnChange(onChange);
    return mounted.api;
  }
  const query = selector => doc.querySelector(selector);
  const header = query('header'), anchor = query('#layout'), source = query('#source-browser');
  const workspace = query('#space'), dock = query('#transport'), rail = query('#playback-rail');
  const grid = dock?.querySelector('.review-grid');
  const panes = {sources: source, workspace,
    pre: query('#pre-canvas')?.closest('.frame-well'),
    post: query('#post-canvas')?.closest('.frame-well'), map: grid?.querySelector('.map-well')};
  if (!header || !anchor || !dock || !rail || !grid || Object.values(panes).some(pane => !pane)) {
    throw new Error('mountPaneControls: mount after Sources, workspace, playback rail, PRE, POST and map are created.');
  }

  let state = normalizePaneLayout(), metrics, drag = null, frame = 0, menuFocus = null;
  const body = doc.body;
  const capture = () => normalizePaneLayout(state);
  const control = (tag, className) => {
    const node = doc.createElement(tag);
    node.className = className;
    node.dataset.studioPaneControl = '';
    return node;
  };
  const button = (label, action) => {
    const node = control('button', 'studio-pane-button');
    node.type = 'button'; node.textContent = label;
    node.addEventListener('click', action);
    return node;
  };
  for (const [key, pane] of Object.entries(panes)) {
    pane.dataset.studioPane = key;
    if (!pane.id) pane.id = `studio-pane-${key}`;
  }
  dock.dataset.studioPane = 'review';

  const menu = control('div', 'studio-pane-menu');
  menu.id = 'studio-pane-menu'; menu.hidden = true; menu.tabIndex = -1;
  menu.setAttribute('role', 'dialog'); menu.setAttribute('aria-label', 'Window layout');
  menu.innerHTML = '<div class="studio-pane-menu-heading"><strong>Window layout</strong></div>';
  const closeButton = button('Close', () => closeMenu());
  menu.firstElementChild.append(closeButton);
  mountAppearanceSettings(menu);
  const showField = doc.createElement('fieldset');
  showField.innerHTML = '<legend>Show panes</legend>';
  for (const key of Object.keys(PANE_DEFAULTS.visible)) {
    const label = doc.createElement('label'), checkbox = control('input', 'studio-pane-check');
    checkbox.type = 'checkbox'; checkbox.dataset.paneVisibility = key;
    checkbox.addEventListener('change', () => {
      const next = capture(); next.visible[key] = checkbox.checked;
      if (REVIEW_PANES.includes(key) && checkbox.checked) next.visible.review = true;
      commit(next);
    });
    label.append(checkbox, doc.createTextNode(LABELS[key])); showField.append(label);
  }
  menu.append(showField);
  const presets = doc.createElement('fieldset'); presets.innerHTML = '<legend>Presets</legend>';
  for (const name of ['Editing', 'Review', 'Compact']) presets.append(button(name, () => commit(paneLayoutPreset(name))));
  menu.append(presets);
  const maxField = doc.createElement('fieldset'); maxField.innerHTML = '<legend>Maximize pane</legend>';
  const maximizeButtons = [];
  function maximizeButton(key, compact = false) {
    const node = button(compact ? '↗' : LABELS[key], () => toggleMaximize(key));
    node.dataset.paneMaximize = key;
    if (compact) node.classList.add('studio-pane-icon');
    maximizeButtons.push(node);
    return node;
  }
  for (const key of Object.keys(panes)) maxField.append(maximizeButton(key));
  menu.append(maxField, button('Reset layout', () => reset()));
  const help = doc.createElement('p'); help.textContent = 'Resize dividers with arrow keys. Home / End set limits. Double-click resets. Escape restores a maximized pane.';
  menu.append(help); body.append(menu);
  anchor.setAttribute('aria-haspopup', 'dialog'); anchor.setAttribute('aria-controls', menu.id);
  anchor.setAttribute('aria-expanded', 'false');

  source.querySelector('.source-head')?.append(maximizeButton('sources', true));
  for (const key of REVIEW_PANES) panes[key].querySelector('.well-heading')?.append(maximizeButton(key, true));
  const workspaceButton = maximizeButton('workspace', true);
  workspaceButton.classList.add('studio-pane-workspace-button'); body.append(workspaceButton);
  const restoreButton = button('Restore pane', () => commit({...capture(), maximized: null}));
  restoreButton.classList.add('studio-pane-restore'); header.append(restoreButton);
  const hideDock = button('Hide review', () => commit({...capture(), visible: {...state.visible, review: false}}));
  dock.querySelector('.dock-heading')?.append(hideDock);

  function separator(kind) {
    const node = control('div', `studio-pane-separator studio-pane-separator-${kind}`);
    node.tabIndex = 0; node.setAttribute('role', 'separator');
    node.setAttribute('aria-orientation', kind === 'dock' ? 'horizontal' : 'vertical');
    node.title = 'Drag or use arrow keys; Home / End for limits; double-click to reset';
    node.addEventListener('pointerdown', event => startDrag(event, node));
    node.addEventListener('pointermove', event => moveDrag(event, node));
    node.addEventListener('pointerup', event => finishDrag(event, node));
    node.addEventListener('pointercancel', () => cancelDrag());
    node.addEventListener('lostpointercapture', () => cancelDrag());
    node.addEventListener('dblclick', event => { event.preventDefault(); resetSeparator(node); });
    node.addEventListener('keydown', event => separatorKey(event, node));
    return node;
  }
  const sourceSeparator = separator('source'), dockSeparator = separator('dock');
  sourceSeparator.dataset.kind = 'source'; dockSeparator.dataset.kind = 'dock';
  sourceSeparator.setAttribute('aria-controls', source.id); dockSeparator.setAttribute('aria-controls', dock.id);
  body.append(sourceSeparator); dock.append(dockSeparator);
  const reviewSeparators = [separator('review'), separator('review')];
  for (const node of reviewSeparators) { node.dataset.kind = 'review'; grid.append(node); }

  function viewport() {
    const style = win.getComputedStyle(body);
    const viewerWidth=win.innerWidth>850?(parseFloat(style.getPropertyValue('--studio-viewer-reserved'))||0):0;
    return {width: win.innerWidth-viewerWidth, height: win.innerHeight,
      headerHeight: parseFloat(style.getPropertyValue('--studio-header-height')) || 56,
      footerHeight: parseFloat(style.getPropertyValue('--studio-footer-height')) || 22,
      railHeight: rail.hidden ? 0 : Math.max(rail.scrollHeight + 2, rail.getBoundingClientRect().height),
      railAvailable: !rail.hidden, reviewAvailable: !dock.hidden};
  }
  function setVar(node, name, value) { node.style.setProperty(name, value); }
  function separatorValue(node, label, value, min, max) {
    node.setAttribute('aria-label', label);
    for (const [name, number] of Object.entries({now: value, min, max})) node.setAttribute(`aria-value${name}`, String(Math.round(number * 100) / 100));
    node.setAttribute('aria-valuetext', `${Math.round(value)} pixels`);
    const disabled = max - min < .5;
    node.setAttribute('aria-disabled', String(disabled)); node.tabIndex = disabled ? -1 : 0;
  }
  function render() {
    metrics = paneLayoutMetrics(state, viewport());
    body.classList.add('studio-pane-layout');
    body.dataset.studioMaximized = metrics.maximized || '';
    body.dataset.studioSources = String(metrics.sourcesShown);
    body.dataset.studioReview = String(metrics.reviewShown);
    for (const [name, value] of Object.entries({
      'source-width': metrics.sourceWidth, 'edge': metrics.edge, 'pane-top': metrics.top,
      'pane-bottom': metrics.bottom, 'pane-gap': metrics.gap, 'workspace-left': metrics.workspaceLeft,
      'dock-height': metrics.dockHeight, 'rail-height': metrics.railHeight,
    })) setVar(body, `--studio-${name}`, px(value));
    // Body-level values intentionally override legacy root-level transport offsets.
    setVar(body, '--rail-bottom', px(metrics.railBottom));
    setVar(body, '--dock-bottom', px(metrics.dockBottom));
    source.dataset.studioPaneHidden = String(!metrics.sourcesShown);
    dock.dataset.studioPaneHidden = String(!metrics.reviewShown);
    rail.dataset.studioPaneHidden = String(!metrics.railShown);
    workspace.dataset.studioPaneHidden = String(!!metrics.maximized && metrics.maximized !== 'workspace');
    const weave = query('#weave-view');
    if (weave) weave.dataset.studioPaneHidden = workspace.dataset.studioPaneHidden;
    workspaceButton.hidden = workspace.dataset.studioPaneHidden === 'true';
    const tracks = [];
    for (const key of REVIEW_PANES) {
      const pane = panes[key], position = metrics.panes.indexOf(key);
      pane.dataset.studioPaneHidden = String(position < 0);
      setVar(pane, '--studio-pane-column', String(position * 2 + 1));
    }
    for (const [index, key] of metrics.panes.entries()) {
      if (index) tracks.push(px(metrics.separatorSize));
      tracks.push(`minmax(0, ${px(metrics.widths[key])})`);
    }
    setVar(grid, '--studio-review-columns', tracks.join(' ') || 'minmax(0, 1fr)');
    grid.dataset.studioEmpty = String(!metrics.panes.length);
    sourceSeparator.hidden = !metrics.sourcesShown || !!metrics.maximized;
    dockSeparator.hidden = !metrics.reviewShown || !!metrics.maximized || !metrics.panes.length;
    separatorValue(sourceSeparator, 'Sources width', metrics.layout.sourceWidth, metrics.sourceMin, metrics.sourceMax);
    separatorValue(dockSeparator, 'Review dock height', metrics.layout.dockHeight, metrics.dockMin, metrics.dockMax);
    reviewSeparators.forEach((node, index) => {
      const left = metrics.panes[index], right = metrics.panes[index + 1];
      node.hidden = !right;
      if (!right) return;
      node.dataset.left = left; node.dataset.right = right;
      node.setAttribute('aria-controls', `${panes[left].id} ${panes[right].id}`);
      setVar(node, '--studio-pane-column', String(index * 2 + 2));
      separatorValue(node, `${LABELS[left]} and ${LABELS[right]} widths`, metrics.widths[left], metrics.minimum,
        metrics.widths[left] + metrics.widths[right] - metrics.minimum);
    });
    menu.querySelectorAll('[data-pane-visibility]').forEach(node => { node.checked = state.visible[node.dataset.paneVisibility]; });
    for (const node of maximizeButtons) {
      const key = node.dataset.paneMaximize, active = metrics.maximized === key;
      const label = `${active ? 'Restore' : 'Maximize'} ${LABELS[key]}`;
      node.setAttribute('aria-label', label); node.setAttribute('aria-pressed', String(active)); node.title = label;
      node.disabled = REVIEW_PANES.includes(key) && dock.hidden;
      if (node.classList.contains('studio-pane-icon')) node.textContent = active ? '↙' : '↗';
    }
    restoreButton.hidden = !metrics.maximized;
    restoreButton.textContent = metrics.maximized ? `Restore ${LABELS[metrics.maximized]}` : 'Restore pane';
    if (doc.activeElement?.closest('[data-studio-pane-hidden="true"]')) anchor.focus({preventScroll: true});
    if (!menu.hidden) positionMenu();
  }
  function scheduleRender() {
    if (!frame) frame = win.requestAnimationFrame(() => { frame = 0; render(); });
  }
  function commit(next, notify = true) {
    const before = JSON.stringify(state);
    state = normalizePaneLayout(next); render();
    if (notify && before !== JSON.stringify(state) && typeof onChange === 'function') onChange(capture());
  }
  function toggleMaximize(key) {
    const next = capture();
    next.maximized = next.maximized === key ? null : key;
    if (next.maximized === 'sources') next.visible.sources = true;
    if (REVIEW_PANES.includes(next.maximized)) { next.visible.review = true; next.visible[next.maximized] = true; }
    commit(next);
  }
  function resize(node, value, baseline = state, view = viewport()) {
    if (node.dataset.kind === 'review') {
      const m = paneLayoutMetrics(baseline, view);
      return resizeReviewPair(baseline, node.dataset.left, node.dataset.right, value - m.widths[node.dataset.left], view);
    }
    const key = node.dataset.kind === 'source' ? 'sourceWidth' : 'dockHeight';
    const m = paneLayoutMetrics(baseline, view), min = node.dataset.kind === 'source' ? m.sourceMin : m.dockMin;
    const max = node.dataset.kind === 'source' ? m.sourceMax : m.dockMax;
    return {...baseline, [key]: Math.max(min, Math.min(max, value))};
  }
  function resetSeparator(node) {
    if (node.hidden || node.getAttribute('aria-disabled') === 'true') return;
    if (node.dataset.kind !== 'review') {
      commit(resize(node, node.dataset.kind === 'source' ? PANE_DEFAULTS.sourceWidth : PANE_DEFAULTS.dockHeight));
    } else {
      const {left, right} = node.dataset, m = paneLayoutMetrics(state, viewport());
      const total = m.widths[left] + m.widths[right];
      commit(resize(node, total * PANE_DEFAULTS.reviewWidths[left] / (PANE_DEFAULTS.reviewWidths[left] + PANE_DEFAULTS.reviewWidths[right])));
    }
  }
  function separatorKey(event, node) {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.key === 'Escape' && drag) { event.preventDefault(); event.stopPropagation(); cancelDrag(); return; }
    const horizontal = node.dataset.kind !== 'dock';
    const decrease = horizontal ? 'ArrowLeft' : 'ArrowDown', increase = horizontal ? 'ArrowRight' : 'ArrowUp';
    // Own controls never operate transport playback, including Space and unrelated arrow keys.
    event.stopPropagation();
    if (![decrease, increase, 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    if (node.getAttribute('aria-disabled') === 'true') return;
    const min = Number(node.getAttribute('aria-valuemin')), max = Number(node.getAttribute('aria-valuemax'));
    const value = Number(node.getAttribute('aria-valuenow'));
    const target = event.key === 'Home' ? min : event.key === 'End' ? max : value + (event.key === increase ? 1 : -1) * (event.shiftKey ? 40 : 10);
    commit(resize(node, target));
  }
  function startDrag(event, node) {
    if (event.button !== 0 || node.getAttribute('aria-disabled') === 'true' || drag) return;
    event.preventDefault(); event.stopPropagation();
    node.focus({preventScroll: true}); node.setPointerCapture(event.pointerId);
    const view = viewport(), m = paneLayoutMetrics(state, view);
    const value = node.dataset.kind === 'source' ? m.layout.sourceWidth : node.dataset.kind === 'dock'
      ? m.layout.dockHeight : m.widths[node.dataset.left];
    drag = {node, pointerId: event.pointerId, x: event.clientX, y: event.clientY, baseline: capture(), value, view};
    body.dataset.studioPaneDragging = node.dataset.kind;
  }
  function moveDrag(event, node) {
    if (!drag || drag.node !== node || drag.pointerId !== event.pointerId) return;
    const delta = node.dataset.kind === 'dock' ? drag.y - event.clientY : event.clientX - drag.x;
    commit(resize(node, drag.value + delta, drag.baseline, drag.view), false);
  }
  function releaseDrag() {
    const previous = drag; drag = null; delete body.dataset.studioPaneDragging;
    if (previous?.node.hasPointerCapture(previous.pointerId)) previous.node.releasePointerCapture(previous.pointerId);
    return previous;
  }
  function finishDrag(event, node) {
    if (!drag || drag.node !== node || drag.pointerId !== event.pointerId) return;
    moveDrag(event, node);
    const previous = releaseDrag();
    if (JSON.stringify(previous.baseline) !== JSON.stringify(state) && typeof onChange === 'function') onChange(capture());
  }
  function cancelDrag() {
    if (!drag) return;
    const previous = releaseDrag(); commit(previous.baseline, false);
  }
  function positionMenu() {
    const rect = anchor.getBoundingClientRect();
    setVar(menu, '--studio-menu-left', px(Math.max(8, Math.min(rect.right - 330, win.innerWidth - 338))));
    setVar(menu, '--studio-menu-top', px(Math.max(8, Math.min(rect.bottom + 8, win.innerHeight - 120))));
  }
  function closeMenu(returnFocus = true) {
    if (menu.hidden) return;
    menu.hidden = true; anchor.setAttribute('aria-expanded', 'false');
    if (returnFocus) (menuFocus?.getClientRects().length ? menuFocus : anchor).focus({preventScroll: true});
    else if (menu.contains(doc.activeElement)) anchor.focus({preventScroll: true});
  }
  function openMenu() {
    if (!menu.hidden) { closeButton.focus(); return; }
    menuFocus = doc.activeElement;
    render(); positionMenu(); menu.hidden = false; anchor.setAttribute('aria-expanded', 'true');
    closeButton.focus();
  }
  menu.addEventListener('keydown', event => {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    event.stopPropagation();
    if (event.key === 'Escape') { event.preventDefault(); closeMenu(); return; }
    // Sliders and native selects own their arrow/Home/End keys.
    if (event.key !== 'Tab' && event.target.matches('input[type=range],select')) return;
    if (!['Tab', 'ArrowUp', 'ArrowDown', 'Home', 'End'].includes(event.key)) return;
    const items = [...menu.querySelectorAll('button,input,select')].filter(node => !node.disabled && !node.hidden);
    const index = items.indexOf(doc.activeElement);
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? items.length - 1 :
      (index + (event.key === 'ArrowUp' || event.key === 'Tab' && event.shiftKey ? -1 : 1) + items.length) % items.length;
    event.preventDefault(); items[next]?.focus();
  });
  doc.addEventListener('pointerdown', event => {
    if (!menu.hidden && !menu.contains(event.target) && !anchor.contains(event.target)) closeMenu(false);
  }, true);
  doc.addEventListener('keydown', event => {
    if (event.key !== 'Escape' || event.defaultPrevented) return;
    if (drag) { event.preventDefault(); cancelDrag(); }
    else if (state.maximized && !event.target.closest('input,select,textarea,dialog,[contenteditable]')) {
      event.preventDefault(); commit({...capture(), maximized: null});
    }
  });
  // Keep button keyboard events out of the existing document-level playback shortcuts.
  for (const node of [...maximizeButtons, restoreButton, hideDock]) node.addEventListener('keydown', event => {
    if (event.key !== 'Escape' && !event.metaKey && !event.ctrlKey && !event.altKey) event.stopPropagation();
  });
  win.addEventListener('resize', () => { cancelDrag(); scheduleRender(); });
  doc.addEventListener('studio-viewer-layout', scheduleRender);
  win.addEventListener('blur', cancelDrag);
  const resizeObserver = new win.ResizeObserver(scheduleRender);
  resizeObserver.observe(header); resizeObserver.observe(rail);
  const visibilityObserver = new win.MutationObserver(() => { cancelDrag(); scheduleRender(); });
  for (const node of [dock, rail]) visibilityObserver.observe(node, {attributes: true, attributeFilter: ['hidden']});
  doc.addEventListener('studio-view', scheduleRender);
  doc.addEventListener('studio-appearance-change', () => {
    cancelDrag(); scheduleRender(); doc.dispatchEvent(new Event('graph-layout'));
  });
  const styleURL = new URL('./pane-controls.css', import.meta.url).href;
  if (![...doc.querySelectorAll('link[rel="stylesheet"]')].some(node => node.href === styleURL)) {
    const style = doc.createElement('link'); style.rel = 'stylesheet';
    style.href = styleURL;
    style.dataset.studioPaneStyles = ''; style.addEventListener('load', scheduleRender); doc.head.append(style);
  }
  function restore(next) { cancelDrag(); commit(next, false); }
  function reset() { cancelDrag(); commit(PANE_DEFAULTS); }
  const api = {capture, restore, reset, openMenu};
  mounts.set(doc, {api, setOnChange: callback => { onChange = callback; }});
  render();
  return api;
}
