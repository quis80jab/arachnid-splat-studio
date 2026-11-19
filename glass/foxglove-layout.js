// Foxglove layout import (pure, no DOM): a Foxglove Studio layout JSON (configById + a mosaic
// `layout` tree of {first, second, direction, splitPercentage}) → a Studio pane plan.
//
// Supported panel types → Studio panes:
//   "3D"    → '3d'    ROS markers / paths / odometry / TF in a fixed frame (followTf), grid layer,
//                     camera framing (cameraState), per-topic visibility toggles
//   "Image" → 'image' a compressed/raw image topic (imageMode.imageTopic, or legacy cameraTopic)
//   "map"   → 'map'   NavSatFix track + current position (Studio pose map)
// Anything else → 'unsupported' (rendered as a labelled placeholder; its config is kept).
// The panel id is "<Type>!<suffix>" (Foxglove's own scheme); the type is the part before "!".

export const FOXGLOVE_PANEL_KINDS = Object.freeze({'3D': '3d', '3D Panel': '3d', Image: 'image', ImageViewPanel: 'image', map: 'map', Map: 'map'});
export const SLAM_PLAYBACK_PRESET = Object.freeze({id: 'slam-playback', name: 'SLAM playback (Foxglove layout)', url: './layouts/slam_playback.layout.json'});

export function panelType(id) { return String(id).split('!')[0]; }

/** 3D panel config → {followTf, followMode, grid, camera, topics:{topic:{visible}}} */
export function threeDConfig(c = {}) {
  const grids = Object.values(c.layers || {}).filter(l => l?.layerId === 'foxglove.Grid');
  const g = grids.find(l => l.visible !== false) || null;
  const cs = c.cameraState || {};
  const num = (v, d) => (Number.isFinite(Number(v)) ? Number(v) : d);
  return {
    followTf: c.followTf || null,
    followMode: c.followMode || 'follow-pose',
    grid: g ? {size: num(g.size, 10), divisions: num(g.divisions, 10), lineWidth: num(g.lineWidth, 1), color: g.color || '#248eff40', frameLocked: g.frameLocked !== false} : null,
    camera: {distance: num(cs.distance, 20), phi: num(cs.phi, 60), thetaOffset: num(cs.thetaOffset, 45), perspective: cs.perspective !== false,
      target: Array.isArray(cs.target) ? cs.target.map(Number) : [0, 0, 0], targetOffset: Array.isArray(cs.targetOffset) ? cs.targetOffset.map(Number) : [0, 0, 0],
      fovy: num(cs.fovy, 45), near: num(cs.near, 0.5), far: num(cs.far, 5000)},
    topics: Object.fromEntries(Object.entries(c.topics || {}).map(([t, v]) => [t, {visible: v?.visible !== false, ...(v?.color ? {color: v.color} : {})}])),
  };
}

/** One panel id + its configById entry → a pane descriptor. */
export function describePanel(id, config = {}) {
  const type = panelType(id), kind = FOXGLOVE_PANEL_KINDS[type] || 'unsupported';
  if (kind === '3d') return {id, type, kind, title: `3D · ${id.split('!')[1] || ''}`.replace(/ · $/, ''), config: threeDConfig(config)};
  if (kind === 'image') { const topic = config?.imageMode?.imageTopic || config?.cameraTopic || null; return {id, type, kind, title: topic || 'Image', config: {topic, calibrationTopic: config?.imageMode?.calibrationTopic || null}}; }
  if (kind === 'map') return {id, type, kind, title: 'Map', config: {layer: config?.layer || 'map', disabledTopics: config?.disabledTopics || [], topicColors: config?.topicColors || {}}};
  return {id, type, kind, title: type, config, reason: `Foxglove "${type}" panels are not supported in Studio`};
}

function normalizeTree(node, panels, depth = 0) {
  if (depth > 32) throw Error('Layout tree is too deep');
  if (typeof node === 'string') { if (!panels.has(node)) panels.set(node, null); return {panel: node}; }
  if (!node || typeof node !== 'object' || !('first' in node) || !('second' in node)) throw Error('Layout tree node must be a panel id or {first, second, direction}');
  const pct = Number(node.splitPercentage);
  return {direction: node.direction === 'column' ? 'column' : 'row', split: Number.isFinite(pct) ? Math.max(0, Math.min(100, pct)) : 50,
    first: normalizeTree(node.first, panels, depth + 1), second: normalizeTree(node.second, panels, depth + 1)};
}

/** Parse + validate a Foxglove layout (object or JSON text) → Studio pane plan. Throws a clear reason. */
export function parseFoxgloveLayout(input, {name = null} = {}) {
  let json = input;
  if (typeof input === 'string') { try { json = JSON.parse(input); } catch (e) { throw Error(`Not a Foxglove layout: invalid JSON (${e.message})`); } }
  if (!json || typeof json !== 'object') throw Error('Not a Foxglove layout: expected a JSON object');
  // Foxglove exports wrap the layout as {name, data:{configById, layout, …}} in some versions.
  const data = json.configById || json.layout ? json : json.data && (json.data.configById || json.data.layout) ? json.data : null;
  if (!data) throw Error('Not a Foxglove layout: no "layout" tree or "configById" map');
  const configById = data.configById || {}, ids = new Map();
  const tree = data.layout != null ? normalizeTree(data.layout, ids) : null;
  if (!tree && !Object.keys(configById).length) throw Error('Foxglove layout has no panels');
  const panels = {};
  for (const id of new Set([...ids.keys(), ...Object.keys(configById)])) panels[id] = describePanel(id, configById[id] || {});
  const leaves = tree ? [...ids.keys()] : Object.keys(panels);
  const speed = Number(data.playbackConfig?.speed);
  return {name: name || json.name || 'Foxglove layout', tree: tree || singleColumn(leaves), panels, order: leaves,
    playback: {speed: Number.isFinite(speed) && speed > 0 ? speed : 1}, globalVariables: data.globalVariables || {},
    unsupported: Object.values(panels).filter(p => p.kind === 'unsupported').map(p => p.id)};
}
function singleColumn(ids) { if (ids.length === 1) return {panel: ids[0]}; return {direction: 'column', split: 100 / ids.length, first: {panel: ids[0]}, second: singleColumn(ids.slice(1))}; }

/** Pane rectangles in [0,1]² for each leaf (row = side by side, column = stacked). */
export function paneRects(tree, rect = {x: 0, y: 0, w: 1, h: 1}, out = {}) {
  if (tree.panel) { out[tree.panel] = rect; return out; }
  const f = tree.split / 100;
  if (tree.direction === 'row') { paneRects(tree.first, {...rect, w: rect.w * f}, out); paneRects(tree.second, {...rect, x: rect.x + rect.w * f, w: rect.w * (1 - f)}, out); }
  else { paneRects(tree.first, {...rect, h: rect.h * f}, out); paneRects(tree.second, {...rect, y: rect.y + rect.h * f, h: rect.h * (1 - f)}, out); }
  return out;
}

const DRAWABLE = /^(visualization_msgs\/(Marker|MarkerArray)|nav_msgs\/(Path|Odometry)|geometry_msgs\/PoseStamped)$/;
/**
 * The 3D pane's topic toggles: every drawable topic in the recording, visible exactly when the
 * layout says so (Foxglove's 3D panel hides topics it has no settings for). Layout topics absent
 * from the recording are listed as missing.
 */
export function topicToggles(config3d, channels = []) {
  const byTopic = new Map(channels.map(c => [c.topic, String(c.schema || '').replace('/msg/', '/')]));
  const rows = [];
  for (const [topic, schema] of byTopic) if (DRAWABLE.test(schema)) rows.push({topic, schema, visible: !!config3d.topics?.[topic]?.visible, inLayout: topic in (config3d.topics || {}), present: true});
  for (const [topic, v] of Object.entries(config3d.topics || {})) if (!byTopic.has(topic)) rows.push({topic, schema: null, visible: !!v.visible, inLayout: true, present: false});
  const group = t => t.split('/').filter(Boolean).slice(0, -1).join('/');
  return rows.sort((a, b) => group(a.topic).localeCompare(group(b.topic)) || a.topic.localeCompare(b.topic));
}

/** Foxglove orbit camera (Z-up world): distance, phi (deg from +Z), thetaOffset (deg about +Z). */
export function orbitCameraPosition(camera) {
  const phi = camera.phi * Math.PI / 180, theta = camera.thetaOffset * Math.PI / 180, d = camera.distance;
  const tgt = camera.target.map((v, i) => v + (camera.targetOffset[i] || 0));
  return {position: [tgt[0] + d * Math.sin(phi) * Math.cos(theta), tgt[1] + d * Math.sin(phi) * Math.sin(theta), tgt[2] + d * Math.cos(phi)], target: tgt};
}

/** Parse a Foxglove colour (#rrggbb or #rrggbbaa) → {r,g,b,a} in 0..1. */
export function parseColor(hex, fallback = {r: .14, g: .56, b: 1, a: .25}) {
  const m = /^#?([0-9a-f]{6})([0-9a-f]{2})?$/i.exec(String(hex || ''));
  if (!m) return fallback;
  const n = parseInt(m[1], 16);
  return {r: (n >> 16 & 255) / 255, g: (n >> 8 & 255) / 255, b: (n & 255) / 255, a: m[2] ? parseInt(m[2], 16) / 255 : 1};
}

// Per-channel timelines come in (chunk, offset) order, which is time order for a recorder-written
// MCAP but NOT for a merged one (e.g. several runs' /tf written one after another: the channel's
// index is three monotonic runs). A time permutation is computed once per timeline when needed.
const ORDER = new WeakMap();
/** null when the timeline is already time-sorted, else original indices sorted by (t, index). */
export function timeOrder(timeline) {
  if (!timeline) return null;
  if (ORDER.has(timeline)) return ORDER.get(timeline);
  let sorted = true;
  for (let i = 1; i < timeline.length; i++) if (Number(timeline[i].t) < Number(timeline[i - 1].t)) { sorted = false; break; }
  const order = sorted ? null : [...timeline.keys()].sort((a, b) => Number(timeline[a].t) - Number(timeline[b].t) || a - b);
  ORDER.set(timeline, order); return order;
}
/** Latest timeline index (an ORIGINAL index) with t ≤ timeSec. -1 when none. */
export function latestIndexAtOrBefore(timeline, timeSec) {
  const p = latestRankAtOrBefore(timeline, timeSec);
  if (p < 0) return -1;
  const order = timeOrder(timeline); return order ? order[p] : p;
}
/** Time rank (position in time order) of the latest entry ≤ timeSec; -1 when none. */
export function latestRankAtOrBefore(timeline, timeSec) {
  if (!timeline?.length || !Number.isFinite(timeSec)) return -1;
  const order = timeOrder(timeline), at = k => Number(timeline[order ? order[k] : k].t) / 1e9;
  let lo = 0, hi = timeline.length - 1, best = -1;
  while (lo <= hi) { const mid = (lo + hi) >> 1; if (at(mid) <= timeSec) { best = mid; lo = mid + 1; } else hi = mid - 1; }
  return best;
}
/** Original index of the entry at time rank `rank`. */
export function indexAtRank(timeline, rank) { const order = timeOrder(timeline); return order ? order[rank] : rank; }
