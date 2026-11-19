// "Layout" page: a Foxglove layout (bundled preset or a .layout.json Ben loads) arranged as Studio
// panes over the imported recording, all following the Studio playback clock (`studio-playhead`).
//   3D pane    — visualization_msgs/Marker (POINTS, LINE_STRIP, LINE_LIST, SPHERE_LIST, CUBE_LIST as
//                point sprites; ARROW/CUBE/SPHERE as small solids), nav_msgs/Path, nav_msgs/Odometry,
//                TF frames as axes; fixed frame = followTf (follow-none: the camera stays put), grid
//                layer, Foxglove orbit camera; topic toggles seeded from the layout's visible flags.
//   Image pane — sensor_msgs/CompressedImage (jpeg/png, colour or mono) / sensor_msgs/Image.
//   Map pane   — the Studio pose map (OSM basemap) with the recording's NavSatFix track; when the
//                GPS never had a fix it shows the server's dead-reckoned velocity track, labelled.
//   Anything else — a "not supported" placeholder naming the Foxglove panel type.
// Reads go through the recording's indexed source (latest message ≤ playhead per topic, one chunk
// at a time) — the recording is never loaded whole.
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {parseFoxgloveLayout, paneRects, topicToggles, orbitCameraPosition, parseColor, latestIndexAtOrBefore, latestRankAtOrBefore, indexAtRank, SLAM_PLAYBACK_PRESET} from './foxglove-layout.js';
import {indexedMessage, decodeMessage} from './review-data.js';
import {decodePreviewPixels} from './preview-pixels.js';
import {mountPoseMap} from './pose-map.js';

const api = () => window.studioWorkspaceApi;
const $ = s => document.querySelector(s);
const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };
const css = document.createElement('link'); css.rel = 'stylesheet'; css.href = './foxglove-view.css'; document.head.append(css);
const toast = t => window.toast?.(t);

const tab = el('button', null, 'Layout'); tab.id = 'foxlayout-tab'; tab.setAttribute('aria-pressed', 'false'); tab.title = 'Foxglove layout · 3D / image / map panes over the recording, on the Studio playback clock';
const root = el('div'); root.id = 'foxlayout-root'; root.hidden = true;
root.innerHTML = `<div class="fx-bar glass"><b>LAYOUT</b>
 <select data-fx-preset aria-label="Layout preset"><option value="${SLAM_PLAYBACK_PRESET.id}">${SLAM_PLAYBACK_PRESET.name}</option><option value="file">Load layout JSON…</option></select>
 <input type="file" data-fx-file accept=".json,application/json" hidden>
 <select data-fx-record aria-label="Recording for this layout"></select>
 <span class="fx-status" data-fx-status role="status"></span></div>
<div class="fx-host" data-fx-host><p class="fx-empty">Import a ROS 2 recording, then pick a layout.</p></div>`;
document.body.append(root);
const q = s => root.querySelector(s);
let active = false, layout = null, record = null, panes = [], lastTime = null, generation = 0;
const status = t => { q('[data-fx-status]').textContent = t || ''; };

function mountTab() { const bar = $('.workspace-mode'); if (bar && !bar.contains(tab)) bar.append(tab); }
mountTab(); new MutationObserver(mountTab).observe(document.body, {childList: true, subtree: false});
function enter() {
  if (active) return;
  document.querySelector('#sketch-tab[aria-pressed="true"]') && document.querySelector('#flow-tab')?.click();
  document.dispatchEvent(new CustomEvent('studio-view', {detail: 'flow'}));
  active = true; document.body.classList.add('foxlayout-mode'); root.hidden = false; tab.setAttribute('aria-pressed', 'true');
  const tabsOff = () => { for (const id of ['flow-tab', 'map-tab', 'weave-tab', 'sketch-tab']) $('#' + id)?.setAttribute('aria-pressed', 'false'); };
  tabsOff(); setTimeout(tabsOff, 0);
  try { if (location.hash !== '#layout') history.replaceState(null, '', '#layout'); } catch {}
  layoutRail(); refreshRecords();
  if (!layout) void applyPreset(); else { build(); }
}
function exit() {
  if (!active) return; active = false; document.body.classList.remove('foxlayout-mode'); root.hidden = true; tab.setAttribute('aria-pressed', 'false');
  disposePanes();
  try { if (location.hash === '#layout') history.replaceState(null, '', location.pathname + location.search); } catch {}
}
tab.onclick = enter;
for (const id of ['flow-tab', 'map-tab', 'weave-tab', 'sketch-tab']) document.addEventListener('click', e => { if (e.target.closest?.('#' + id)) exit(); }, true);
document.addEventListener('studio-view', e => { if (active && (e.detail === 'weave' || e.detail === 'map')) exit(); else if (active) setTimeout(() => { for (const id of ['flow-tab', 'map-tab', 'weave-tab']) $('#' + id)?.setAttribute('aria-pressed', 'false'); }, 0); });
const railObserver = new ResizeObserver(() => layoutRail()); const rail = $('#playback-rail'); if (rail) railObserver.observe(rail);
function layoutRail() { const r = $('#playback-rail'); document.body.style.setProperty('--fx-rail-h', Math.ceil(r?.getBoundingClientRect().height || 96) + 'px'); }

// ---------------- recording binding ----------------
function schemaOf(src, c) { return String(src.schemas?.get(c.schemaId)?.name || ''); }
function channelRows(src) { return [...src.channels].map(([id, c]) => ({id, topic: c.topic, schema: schemaOf(src, c)})); }
function layoutTopics() { const t = new Set(); for (const p of Object.values(layout?.panels || {})) { if (p.kind === 'image' && p.config.topic) t.add(p.config.topic); if (p.kind === '3d') Object.keys(p.config.topics).forEach(x => t.add(x)); } return t; }
function score(r) { const want = layoutTopics(), have = new Set([...r.source.channels.values()].map(c => c.topic)); let n = 0; for (const t of want) if (have.has(t)) n++; return n; }
function refreshRecords() {
  const sel = q('[data-fx-record]'), recs = api()?.records?.() || [];
  sel.replaceChildren(...(recs.length ? recs.map(r => new Option(r.item.name, r.item.id)) : [new Option('No recording imported', '')]));
  if (!record || !recs.includes(record)) record = recs.slice().sort((a, b) => score(b) - score(a))[0] || null;
  sel.value = record?.item.id || '';
}
q('[data-fx-record]').onchange = e => { record = api()?.record(e.target.value) || null; build(); };
// Imports finishing, workspaces restoring or recordings closing change the candidate list: re-bind
// (and rebuild the panes) only when the chosen recording actually changed.
const rebind = () => { if (active) setTimeout(() => { const before = record; refreshRecords(); if (record !== before) build(); }, 0); };
for (const ev of ['studio-recording-selected', 'workspace-change', 'studio-recording-cleared']) document.addEventListener(ev, rebind);

async function applyPreset() {
  try { const r = await fetch(SLAM_PLAYBACK_PRESET.url); if (!r.ok) throw Error(`HTTP ${r.status}`); setLayout(parseFoxgloveLayout(await r.json(), {name: SLAM_PLAYBACK_PRESET.name})); }
  catch (e) { status('Could not load the bundled preset · ' + e.message); }
}
q('[data-fx-preset]').onchange = e => { if (e.target.value === 'file') { q('[data-fx-file]').click(); e.target.value = SLAM_PLAYBACK_PRESET.id; } else void applyPreset(); };
q('[data-fx-file]').onchange = async e => {
  const f = e.target.files?.[0]; e.target.value = ''; if (!f) return;
  try { const plan = parseFoxgloveLayout(await f.text(), {name: f.name.replace(/\.json$/i, '')}); setLayout(plan); const o = new Option(`${plan.name} (file)`, 'loaded'); q('[data-fx-preset] option[value="loaded"]')?.remove(); q('[data-fx-preset]').append(o); q('[data-fx-preset]').value = 'loaded'; }
  catch (err) { toast(err.message); status(err.message); }
};
/** Public: apply a parsed (or raw) layout — used by tests in the browser and by the preset picker. */
export function setLayout(plan) { layout = typeof plan?.tree === 'object' && plan.panels ? plan : parseFoxgloveLayout(plan); refreshRecords(); build(); }
window.studioFoxgloveLayout = {setLayout, applyPreset, enter, parse: parseFoxgloveLayout, state: () => ({layout: layout?.name, record: record?.item.name, panes: panes.map(p => p.describe?.() || {id: p.id})})};

// ---------------- pane construction ----------------
function disposePanes() { for (const p of panes) try { p.dispose?.(); } catch {} panes = []; }
function build() {
  if (!active || !layout) return;
  const gen = ++generation; disposePanes();
  const host = q('[data-fx-host]'); host.replaceChildren();
  const rects = paneRects(layout.tree);
  if (!record) { host.append(el('p', 'fx-empty', 'Import the recording this layout was made for (Sources → Import), then come back to Layout.')); status(layout.name); return; }
  const unsupported = layout.unsupported.length ? ` · ${layout.unsupported.length} unsupported panel(s)` : '';
  status(`${layout.name} · ${record.item.name} · speed ${layout.playback.speed}${layout.playback.speed !== 1 ? ' (Studio plays at 1×)' : ''}${unsupported}`);
  for (const id of Object.keys(rects)) {
    const r = rects[id], p = layout.panels[id];
    const box = el('section', 'fx-pane glass'); box.dataset.fxPane = p.kind; box.dataset.panelId = id;
    Object.assign(box.style, {left: `calc(${r.x * 100}% + 3px)`, top: `calc(${r.y * 100}% + 3px)`, width: `calc(${r.w * 100}% - 6px)`, height: `calc(${r.h * 100}% - 6px)`});
    const head = el('div', 'fx-pane-head'); head.append(el('b', '', p.kind === 'unsupported' ? p.type : p.kind.toUpperCase()), el('span', '', p.title));
    const body = el('div', 'fx-pane-body'); box.append(head, body); host.append(box);
    const ctx = {record, src: record.source, head, body, panel: p, gen};
    try { panes.push(p.kind === '3d' ? threeDPane(ctx) : p.kind === 'image' ? imagePane(ctx) : p.kind === 'map' ? mapPane(ctx) : unsupportedPane(ctx)); }
    catch (e) { body.append(el('p', 'fx-empty', `${p.id}: ${e.message}`)); }
  }
  // Drive playback from a colour image topic of the layout (or the first image) so Play steps at the
  // camera rate; the layout follows the shared playhead from there.
  const imgTopic = Object.values(layout.panels).find(p => p.kind === 'image' && record.topics?.has?.(p.config.topic))?.config.topic;
  if (imgTopic) try { api().focusTopic(record, imgTopic); } catch {}
  const t = lastTime ?? firstTime(record.source);
  setTime(t);
}
function firstTime(src) { let t = Infinity; for (const tl of src.chanTimeline.values()) if (tl.length) t = Math.min(t, Number(tl[0].t) / 1e9); return Number.isFinite(t) ? t : null; }
function setTime(t) { if (!Number.isFinite(t)) return; lastTime = t; for (const p of panes) try { p.setTime?.(t); } catch (e) { console.warn(e); } }
document.addEventListener('studio-playhead', e => { const d = e.detail; if (!active || !record || d?.captureId !== record.item.id) return; setTime(d.timeMs / 1000); });

// Latest-message reader shared by panes: per channel, caches the decoded message at the last index.
function latestReader(src) {
  const cache = new Map();
  return async function latest(channelId, t) {
    const tl = src.chanTimeline.get(channelId), i = latestIndexAtOrBefore(tl, t);
    if (i < 0) return null;
    const hit = cache.get(channelId);
    if (hit?.index === i) return hit.value;
    const m = await indexedMessage(src, channelId, i), value = {index: i, timeSec: m.timeMs / 1000, msg: decodeMessage(src, channelId, m)};
    cache.set(channelId, {index: i, value}); return value;
  };
}
function chanByTopic(src, topic) { for (const [id, c] of src.channels) if (c.topic === topic) return id; return null; }
/** Coalesce async updates: at most one in flight, the newest time wins. */
function coalesce(fn) { let running = false, next = null; return t => { next = t; if (running) return; running = true; (async () => { while (next != null) { const x = next; next = null; try { await fn(x); } catch (e) { console.warn(e); } } running = false; })(); }; }

// ---------------- unsupported ----------------
function unsupportedPane({body, panel}) {
  body.append(el('div', 'fx-unsupported', `Not supported in Studio: Foxglove "${panel.type}" panel (${panel.id}). Its settings are kept in the layout; the other panes still play.`));
  return {id: panel.id, describe: () => ({id: panel.id, kind: 'unsupported', type: panel.type})};
}

// ---------------- image ----------------
function imagePane({record, src, body, head, panel}) {
  const topic = panel.config.topic, ch = topic ? chanByTopic(src, topic) : null;
  if (ch == null) { body.append(el('p', 'fx-empty', `${topic || 'No image topic'} is not in ${record.item.name}`)); return {id: panel.id}; }
  const canvas = el('canvas', 'fx-image'), cap = el('small', 'fx-caption'); body.append(canvas, cap);
  const latest = latestReader(src); let shown = -1, frames = 0;
  const draw = coalesce(async t => {
    const r = await latest(ch, t); if (!r || r.index === shown) return;
    const d = r.msg; shown = r.index;
    if (/jpeg|png/i.test(d.encoding || '') && d.data) {
      const bmp = await createImageBitmap(new Blob([d.data])); canvas.width = bmp.width; canvas.height = bmp.height; canvas.getContext('2d').drawImage(bmp, 0, 0); bmp.close();
      cap.textContent = `${canvas.width}×${canvas.height} · ${d.format || d.encoding}${d.frame_id ? ' · ' + d.frame_id : ''}`;
    } else if (d.width && d.data) {
      const px = decodePreviewPixels(d, d.data); canvas.width = d.width; canvas.height = d.height; const im = new ImageData(px, d.width, d.height); canvas.getContext('2d').putImageData(im, 0, 0);
      cap.textContent = `${d.width}×${d.height} · ${d.encoding}`;
    } else { cap.textContent = d.supported === false ? `Unsupported image format ${d.format || ''}` : 'Not an image message'; }
    frames++; canvas.dataset.frameIndex = String(r.index);
  });
  return {id: panel.id, setTime: draw, describe: () => ({id: panel.id, kind: 'image', topic, shownIndex: shown, frames, size: [canvas.width, canvas.height]})};
}

// ---------------- map ----------------
function mapPane({record, src, body, panel}) {
  const host = el('div', 'fx-map'); body.append(host);
  const map = mountPoseMap(host, {onSeek: t => { try { import('./transport.js').then(m => m.seekPlayhead(t)); } catch {} }});
  let track = null;
  (async () => {
    try {
      const r = await fetch('/api/ros2/summary?id=' + encodeURIComponent(record.item.id)); const s = await r.json();
      if (!r.ok) throw Error(s?.error || `HTTP ${r.status}`);
      track = s.ros2 ? s.track : await (await import('./review-data.js')).recordingTrack(src);
    } catch (e) { track = {frames: [], source: 'GPS track unavailable · ' + e.message}; }
    map.setTrack(track); if (lastTime != null) map.setTime(lastTime, {tolerance: 2});
  })();
  return {id: panel.id, setTime: t => { if (track) map.setTime(t, {tolerance: 2}); }, dispose: () => map.dispose(),
    describe: () => ({id: panel.id, kind: 'map', source: track?.source, frames: track?.frames?.length || 0, deadReckoned: !!track?.deadReckoned})};
}

// ---------------- 3D ----------------
const POINT_LIKE = new Set(['POINTS', 'SPHERE_LIST', 'CUBE_LIST']);
function threeDPane({record, src, body, head, panel}) {
  const cfg = panel.config, fixed = cfg.followTf;
  const channels = channelRows(src), toggles = topicToggles(cfg, channels);
  // TF frames (children of the fixed frame) get toggles too; a frame is on when a visible topic of
  // the same run (topic path contains the frame's stem) is on.
  const tfCh = channels.find(c => /tf2_msgs\/(msg\/)?TFMessage/.test(c.schema) && c.topic === '/tf');
  const view = el('div', 'fx-3d'), panelEl = el('details', 'fx-topics'); panelEl.open = false;
  const sum = el('summary', '', 'Topics'); panelEl.append(sum); body.append(view, panelEl);
  const renderer = new THREE.WebGLRenderer({antialias: true}); renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2)); view.append(renderer.domElement);
  const scene = new THREE.Scene(); scene.background = new THREE.Color('#15181d');
  const cam = new THREE.PerspectiveCamera(cfg.camera.fovy, 1, cfg.camera.near, cfg.camera.far); cam.up.set(0, 0, 1);
  const {position, target} = orbitCameraPosition(cfg.camera); cam.position.set(...position);
  const controls = new OrbitControls(cam, renderer.domElement); controls.target.set(...target); controls.update();
  if (cfg.grid) {
    const c = parseColor(cfg.grid.color), grid = new THREE.GridHelper(cfg.grid.size, cfg.grid.divisions, new THREE.Color(c.r, c.g, c.b), new THREE.Color(c.r, c.g, c.b));
    grid.rotation.x = Math.PI / 2; grid.material.transparent = true; grid.material.opacity = Math.max(.15, c.a); scene.add(grid);
  }
  scene.add(new THREE.AxesHelper(1));
  const groups = new Map();   // topic → THREE.Group
  const state = new Map(toggles.map(t => [t.topic, t.visible]));
  const tfState = new Map();
  const latest = latestReader(src);
  const render = () => renderer.render(scene, cam);
  controls.addEventListener('change', render);
  const resize = () => { const w = view.clientWidth || 400, h = view.clientHeight || 300; renderer.setSize(w, h, false); renderer.domElement.style.width = '100%'; renderer.domElement.style.height = '100%'; cam.aspect = w / h; cam.updateProjectionMatrix(); render(); };
  const ro = new ResizeObserver(resize); ro.observe(view);
  const stemOf = topic => topic.split('/').filter(Boolean).slice(0, -1).join('/');
  // toggles UI
  const list = el('div', 'fx-topic-list'); panelEl.append(list);
  const paintToggles = () => {
    list.replaceChildren();
    for (const t of toggles) {
      const l = el('label', 'fx-toggle' + (t.present ? '' : ' fx-missing')); const c = el('input'); c.type = 'checkbox'; c.checked = !!state.get(t.topic); c.disabled = !t.present; c.dataset.topic = t.topic;
      c.onchange = () => { state.set(t.topic, c.checked); syncTf(); update(lastTime); };
      l.append(c, el('span', '', t.topic), el('small', '', t.present ? (t.schema || '').split('/').pop() + (t.inLayout ? '' : ' · not in layout') : 'missing from recording')); list.append(l);
    }
    for (const [frame, on] of tfState) { const l = el('label', 'fx-toggle'); const c = el('input'); c.type = 'checkbox'; c.checked = on; c.dataset.tf = frame; c.onchange = () => { tfState.set(frame, c.checked); update(lastTime); }; l.append(c, el('span', '', 'tf · ' + frame), el('small', '', 'pose axes')); list.append(l); }
    sum.textContent = `Topics · ${[...state.values()].filter(Boolean).length} on`;
  };
  const syncTf = () => { for (const f of tfState.keys()) tfState.set(f, toggles.some(t => state.get(t.topic) && f.startsWith(stemOf(t.topic).split('/').pop()))); paintToggles(); };
  paintToggles();
  // TF: latest transform per child ≤ t (bounded backwards scan of /tf)
  const tfLatest = new Map(); let tfScanIndex = -1;
  async function tfAt(t) {
    if (!tfCh) return tfLatest;
    const tl = src.chanTimeline.get(tfCh.id), rank = latestRankAtOrBefore(tl, t); if (rank < 0 || rank === tfScanIndex) return tfLatest;
    tfScanIndex = rank; const seen = new Set();
    // Newest-first in TIME order (a merged recording's /tf index is not time-ordered) until no new
    // child frame has appeared for 60 messages: every child gets its latest transform at or before t.
    for (let r = rank, quiet = 0; r >= 0 && quiet < 60 && rank - r < 600; r--) {
      const k = indexAtRank(tl, r), m = await indexedMessage(src, tfCh.id, k), before = seen.size;
      for (const tr of decodeMessage(src, tfCh.id, m).msg?.transforms || []) {
        if (seen.has(tr.child_frame_id)) continue; seen.add(tr.child_frame_id);
        tfLatest.set(tr.child_frame_id, {parent: tr.header.frame_id, t: tr.transform.translation, q: tr.transform.rotation});
      }
      quiet = seen.size === before ? quiet + 1 : 0;
    }
    let added = false; for (const c of tfLatest.keys()) if (!tfState.has(c)) { tfState.set(c, false); added = true; }
    if (added) syncTf();
    return tfLatest;
  }
  const frameMatrix = (frame, tf) => {   // frame → fixed frame
    const M = new THREE.Matrix4(); let cur = frame, guard = 0;
    while (cur && cur !== fixed && guard++ < 16) { const e = tf.get(cur); if (!e) return cur === fixed ? M : null; M.premultiply(new THREE.Matrix4().compose(new THREE.Vector3(e.t.x, e.t.y, e.t.z), new THREE.Quaternion(e.q.x, e.q.y, e.q.z, e.q.w), new THREE.Vector3(1, 1, 1))); cur = e.parent; }
    return !fixed || cur === fixed || !frame ? M : null;
  };
  const dispose = o => o.traverse(x => { x.geometry?.dispose(); x.material?.dispose?.(); });
  const colorOf = c => new THREE.Color(c.r, c.g, c.b);
  function markerObject(d) {
    const pts = d.points, n = pts.length / 3;
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(Float32Array.from(pts), 3));
    if (d.colors) { const c = new Float32Array(n * 3); for (let i = 0; i < n; i++) c.set([d.colors[i * 4], d.colors[i * 4 + 1], d.colors[i * 4 + 2]], i * 3); g.setAttribute('color', new THREE.Float32BufferAttribute(c, 3)); }
    const vc = !!d.colors, base = {color: vc ? 0xffffff : colorOf(d.color), vertexColors: vc, transparent: d.color.a < 1, opacity: d.color.a};
    let o;
    if (POINT_LIKE.has(d.markerType)) o = new THREE.Points(g, new THREE.PointsMaterial({...base, size: Math.max(d.scale.x, .005), sizeAttenuation: true}));
    else if (d.markerType === 'LINE_STRIP') o = new THREE.Line(g, new THREE.LineBasicMaterial(base));
    else if (d.markerType === 'LINE_LIST') o = new THREE.LineSegments(g, new THREE.LineBasicMaterial(base));
    else if (['CUBE', 'SPHERE', 'CYLINDER', 'ARROW'].includes(d.markerType)) { g.dispose(); const geo = d.markerType === 'SPHERE' ? new THREE.SphereGeometry(.5, 12, 8) : d.markerType === 'CUBE' ? new THREE.BoxGeometry(1, 1, 1) : new THREE.CylinderGeometry(.5, .5, 1, 12); o = new THREE.Mesh(geo, new THREE.MeshBasicMaterial(base)); o.scale.set(d.scale.x || .1, d.scale.y || .1, d.scale.z || .1); }
    else { g.dispose(); return null; }
    const p = d.pose; o.position.set(p.translation.x, p.translation.y, p.translation.z); o.quaternion.set(p.rotation.x, p.rotation.y, p.rotation.z, p.rotation.w);
    return o;
  }
  function axes(len = .6) { const a = new THREE.AxesHelper(len); a.material.depthTest = false; a.renderOrder = 5; return a; }
  function poseLine(poses, color) { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(poses.flatMap(p => [p.translation.x, p.translation.y, p.translation.z]), 3)); return new THREE.Line(g, new THREE.LineBasicMaterial({color})); }
  let drawn = 0, lastCounts = {};
  const update = coalesce(async t => {
    if (!Number.isFinite(t)) return;
    const tf = await tfAt(t), counts = {};
    for (const row of toggles) {
      const topic = row.topic, on = state.get(topic) && row.present;
      let grp = groups.get(topic);
      if (!on) { if (grp) { scene.remove(grp); dispose(grp); groups.delete(topic); } continue; }
      const ch = chanByTopic(src, topic), r = await latest(ch, t);
      if (!r) { if (grp) { scene.remove(grp); dispose(grp); groups.delete(topic); } continue; }
      if (grp?.userData.index === r.index) { counts[topic] = grp.userData.count; continue; }
      const next = new THREE.Group(); next.userData.index = r.index; const d = r.msg;
      let obj = null, count = 0;
      if (d.ros2Type === 'visualization_msgs/Marker') { if (d.action === 'ADD') { obj = markerObject(d); count = d.points.length / 3; } }
      else if (d.ros2Type === 'visualization_msgs/MarkerArray') { for (const m of d.msg.markers || []) { const mv = (await import('./ros2-cdr.js')).markerView(m); const o = markerObject(mv); if (o) next.add(o); count += mv.points.length / 3; } }
      else if (d.ros2Type === 'nav_msgs/Path') { obj = poseLine(d.poses, 0x9fc0ff); count = d.poses.length; }
      else if (d.ros2Type === 'nav_msgs/Odometry' || d.ros2Type === 'geometry_msgs/PoseStamped') { obj = axes(.8); obj.position.set(d.translation.x, d.translation.y, d.translation.z); obj.quaternion.set(d.rotation.x, d.rotation.y, d.rotation.z, d.rotation.w); count = 1; }
      if (obj) next.add(obj);
      const M = frameMatrix(d.frame_id, tf);
      if (!M) { next.userData.unresolved = d.frame_id; next.visible = false; } else next.applyMatrix4(M);
      next.userData.count = count; counts[topic] = count;
      if (grp) { scene.remove(grp); dispose(grp); }
      scene.add(next); groups.set(topic, next);
    }
    // TF axes (current camera poses)
    for (const [frame, on] of tfState) {
      const key = 'tf:' + frame; let grp = groups.get(key);
      if (!on) { if (grp) { scene.remove(grp); dispose(grp); groups.delete(key); } continue; }
      const M = frameMatrix(frame, tf); if (!M) continue;
      if (!grp) { grp = new THREE.Group(); grp.add(axes(1)); scene.add(grp); groups.set(key, grp); }
      grp.matrixAutoUpdate = false; grp.matrix.copy(M); grp.matrixWorldNeedsUpdate = true; counts[key] = 1;
    }
    drawn++; lastCounts = counts; render();
  });
  resize();
  return {id: panel.id, setTime: update, dispose: () => { ro.disconnect(); controls.dispose(); for (const g of groups.values()) dispose(g); renderer.dispose(); },
    describe: () => ({id: panel.id, kind: '3d', fixedFrame: fixed, visible: [...state].filter(([, v]) => v).map(([k]) => k), tf: [...tfState].filter(([, v]) => v).map(([k]) => k), counts: lastCounts, updates: drawn,
      unresolved: [...groups.entries()].filter(([, g]) => g.userData.unresolved).map(([k, g]) => `${k}:${g.userData.unresolved}`)}),
    setVisible: (topic, on) => { state.set(topic, !!on); syncTf(); update(lastTime); }};
}
