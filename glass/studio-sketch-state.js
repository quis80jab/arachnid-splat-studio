// Pure, DOM-free state for the Studio sketch page (studio-sketch.js) — browser + node:test.
// Node catalogue, typed ports and wiring compatibility, source-port topic classification,
// combined source search merging, and the NN overlay rasteriser (outline / fill / invisible).

// Port data types. A source recording exposes color/depth/thermal/pose; nodes add model outputs.
export const DTYPES = Object.freeze({
  image: 'RGB image', thermal: 'Thermal image', depth: 'Sensor depth (metric)', pose: 'Pose track',
  'nn-raw': 'NN annotated image', labels: 'Class labels', json: 'Predictions · JSON',
  reldepth: 'Depth Anything · model depth (relative or metric)', metricdepth: 'Enhanced metric depth',
});

export const SOURCE_PORTS = Object.freeze([
  {port: 'color', label: 'color', dtype: 'image'},
  {port: 'depth', label: 'depth', dtype: 'depth'},
  {port: 'thermal', label: 'thermal', dtype: 'thermal'},
  {port: 'pose', label: 'pose', dtype: 'pose'},
]);

// The palette (right strip, top to bottom) and each node's typed ports.
export const NODE_TYPES = Object.freeze({
  nn: {title: 'NN', palette: 'NN', hint: 'Segmentation / detection model · overlay + per-frame counts',
    inputs: [{port: 'image', label: 'image', accepts: ['image', 'thermal']}],
    outputs: [{port: 'raw', label: 'RAW', dtype: 'nn-raw'}, {port: 'labels', label: 'LABELS', dtype: 'labels'}, {port: 'json', label: 'JSON', dtype: 'json'}]},
  'depth-anything': {title: 'Depth Anything', palette: 'Depth Anything', hint: 'Relative or metric depth from colour (DA3 / Depth Pro 2)',
    inputs: [{port: 'depth', label: 'depth', accepts: ['depth']}, {port: 'color', label: 'color', accepts: ['image']}],
    outputs: [{port: 'depth', label: 'DA depth', dtype: 'reldepth'}]},
  'depth-enhance': {title: 'Depth Enhance', palette: 'Depth Enhance', hint: 'Sensor depth ⊕ Depth Anything · fill holes · colour resolution',
    inputs: [{port: 'sensor', label: 'sensor depth', accepts: ['depth']}, {port: 'da', label: 'DA depth', accepts: ['reldepth']}, {port: 'color', label: 'color', accepts: ['image']}],
    outputs: [{port: 'depth', label: 'metric depth', dtype: 'metricdepth'}]},
  slam: {title: 'SLAM', palette: 'SLAM', hint: 'Live map · point cloud + trajectory · train splat',
    inputs: [{port: 'color', label: 'color', accepts: ['image']}, {port: 'depth', label: 'depth', accepts: ['depth', 'reldepth', 'metricdepth']},
      {port: 'thermal', label: 'thermal', accepts: ['thermal']}, {port: 'pose', label: 'pose', accepts: ['pose']}],
    outputs: []},
  custom: {title: 'Custom', palette: 'Custom', hint: 'A custom node type (user code / ONNX)',
    inputs: [{port: 'image', label: 'image', accepts: ['image', 'thermal', 'depth']}],
    outputs: [{port: 'out', label: 'output', dtype: 'nn-raw'}]},
});
export const PALETTE = Object.freeze(['nn', 'depth-anything', 'depth-enhance', 'slam', 'custom']);

export function inputSpec(type, port) { return NODE_TYPES[type]?.inputs.find(p => p.port === port) || null; }
export function outputSpec(type, port, sourcePorts = SOURCE_PORTS) {
  if (type === 'source') return sourcePorts.find(p => p.port === port) || null;
  return NODE_TYPES[type]?.outputs.find(p => p.port === port) || null;
}
/** Can an output of `dtype` feed input (type, port)? Returns '' when allowed, else a reason. */
export function connectionProblem(dtype, toType, toPort) {
  const spec = inputSpec(toType, toPort);
  if (!spec) return `${NODE_TYPES[toType]?.title || toType} has no "${toPort}" input`;
  if (!spec.accepts.includes(dtype)) return `${DTYPES[dtype] || dtype} cannot feed ${NODE_TYPES[toType].title} · ${spec.label} (accepts ${spec.accepts.map(d => DTYPES[d] || d).join(' / ')})`;
  return '';
}

// ---------------- source ports from a recording's topics ----------------
const IMAGE_SCHEMA = /Image$|CompressedImage|ColorFrame|DepthImage|ThermalImage/i;
const POSE_SCHEMA = /PoseStamped$|(?:^|[/.])Pose$|Odometry$|(?:^|[/.])Transform(?:Stamped)?$/;
const NOT_IMAGE = /camera_info|metadata|imu|calib|extrinsic|info$/i;
/** channels: [{topic, schema, count}] → {color, depth, thermal, pose} (best topic or null) + all candidates. */
export function classifySourceTopics(channels = []) {
  const live = channels.filter(c => c && typeof c.topic === 'string' && (c.count ?? 1) > 0);
  const image = c => IMAGE_SCHEMA.test(c.schema || '') || /image|color|rgb|depth|thermal/i.test(c.topic);
  const candidates = {
    thermal: live.filter(c => /thermal/i.test(c.topic) && !NOT_IMAGE.test(c.topic) && image(c)),
    depth: live.filter(c => /depth/i.test(c.topic) && !NOT_IMAGE.test(c.topic) && !/thermal|normal|confidence/i.test(c.topic) && image(c)),
    color: live.filter(c => image(c) && !NOT_IMAGE.test(c.topic) && !/depth|thermal|normal|tensor|confidence|mask|label/i.test(c.topic) && !/DepthImage|ThermalImage/i.test(c.schema || '')),
    pose: live.filter(c => (POSE_SCHEMA.test(String(c.schema || '').replace('/msg/', '/')) || /(?:^|\/)(pose|poses|odom|odometry|arkit|vio|transform)(?:$|[/_])/i.test(c.topic)) && !/imu|camera_info/i.test(c.topic)),
  };
  const rank = {
    color: c => (/color|rgb/i.test(c.topic) ? 0 : 1) + (/compressed/i.test(c.topic) ? .5 : 0),
    depth: c => (/aligned|registered/i.test(c.topic) ? 0 : 1) + (/grounded/i.test(c.topic) ? 2 : 0),
    thermal: c => (/image/i.test(c.topic) ? 0 : 1),
    pose: c => (/refined|recovered/i.test(c.topic) ? 2 : /arkit|vio|odom|t265|transform/i.test(c.topic) ? 0 : 1),
  };
  const out = {candidates: {}};
  for (const key of ['color', 'depth', 'thermal', 'pose']) {
    const list = [...candidates[key]].sort((a, b) => rank[key](a) - rank[key](b) || (b.count || 0) - (a.count || 0) || a.topic.localeCompare(b.topic));
    out.candidates[key] = list.map(c => c.topic);
    out[key] = list[0]?.topic || null;
  }
  return out;
}
/** The source node's output ports: only those the recording actually has. */
export function sourcePortsFor(classified) { return SOURCE_PORTS.filter(p => classified?.[p.port]); }

// ---------------- combined source search (GDrive / S3 / Local) ----------------
export const SOURCE_PROVIDERS = Object.freeze([['catalog', 'Local'], ['gdrive', 'Drive'], ['s3', 'S3']]);
/** Merge per-provider results into one tile list: recordings first, then folders; dedupe by provider+id. */
export function mergeSourceResults(byProvider = {}, {q = '', limit = 120} = {}) {
  const needle = String(q || '').trim().toLowerCase(), seen = new Set(), out = [];
  for (const [provider] of SOURCE_PROVIDERS) {
    for (const raw of byProvider[provider]?.items || []) {
      const item = {provider, ...raw};
      const key = `${item.provider}:${item.id}`;
      if (seen.has(key)) continue; seen.add(key);
      if (needle && provider === 'catalog' && !`${item.name} ${item.source || ''}`.toLowerCase().includes(needle)) continue;
      out.push(item);
    }
  }
  // Recordings first, then other files, then folders; inside each tier the providers take turns so a
  // big local catalog never pushes every Drive / S3 hit past the limit.
  const order = item => item.kind === 'folder' ? 2 : isRecording(item) ? 0 : 1, merged = [];
  for (const tier of [0, 1, 2]) {
    const lanes = SOURCE_PROVIDERS.map(([p]) => out.filter(item => item.provider === p && order(item) === tier));
    for (let i = 0; lanes.some(l => i < l.length); i++) for (const lane of lanes) if (i < lane.length) merged.push(lane[i]);
  }
  return merged.slice(0, limit);
}
export function isRecording(item) {
  return ['mcap', 'bag', 'video'].includes(item?.kind) || ['mcap', 'bag', 'video'].includes(item?.sourceType) || /\.(mcap|bag|mp4|mov|m4v|webm|mkv|avi)$/i.test(item?.name || '');
}
export function providerLabel(provider) { return SOURCE_PROVIDERS.find(([p]) => p === provider)?.[1] || provider || 'Local'; }

// ---------------- NN overlay (class-index mask → outline / fill RGBA) ----------------
export const OVERLAY_MODES = Object.freeze([['outline', 'Outline'], ['fill', 'Fill'], ['invisible', 'Invisible']]);
export function hexToRgb(hex) {
  const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(String(hex || ''));
  return m ? [parseInt(m[1], 16), parseInt(m[2], 16), parseInt(m[3], 16)] : [255, 255, 255];
}
/**
 * mask: Uint8Array(width*height) of class-index values (0 = background, v = selected[v-1]).
 * colors: [[r,g,b], …] indexed by v-1. Returns RGBA Uint8ClampedArray, or null for 'invisible'
 * (the overlay is hidden; the per-frame counts are computed elsewhere and keep running).
 * Outline marks mask pixels whose 4-neighbourhood (at `thickness`) leaves the class region.
 */
export function maskOverlayPixels(mask, width, height, colors, {mode = 'outline', opacity = .6, thickness = 1} = {}) {
  if (mode === 'invisible') return null;
  if (!mask || mask.length !== width * height) throw Error('Mask size differs from the frame');
  const out = new Uint8ClampedArray(width * height * 4), alpha = Math.round(255 * Math.max(0, Math.min(1, Number(opacity))));
  const t = Math.max(1, Math.round(thickness));
  const at = (x, y) => (x < 0 || y < 0 || x >= width || y >= height) ? 0 : mask[y * width + x];
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const v = mask[y * width + x]; if (!v) continue;
    if (mode === 'outline') {
      let edge = false;
      for (let d = 1; d <= t && !edge; d++) edge = at(x - d, y) !== v || at(x + d, y) !== v || at(x, y - d) !== v || at(x, y + d) !== v;
      if (!edge) continue;
    }
    const c = colors[v - 1] || [255, 255, 255], o = (y * width + x) * 4;
    out[o] = c[0]; out[o + 1] = c[1]; out[o + 2] = c[2]; out[o + 3] = alpha;
  }
  return out;
}
/** Per-frame count rows for the counts badge: every selected class, zeros included. */
export function frameCountRows(frame, selected = []) {
  return selected.map(c => ({name: c.name, color: c.color, count: frame?.counts?.[c.modelClassId] ?? 0}));
}
/** Index of the summary frame shown for the viewed transport frame (exact ordinal, else nearest clock). */
export function summaryFrameFor(frames, viewed) {
  if (!frames?.length || !viewed) return -1;
  const exact = frames.findIndex(f => f.sourceOrdinal === viewed.frameIndex);
  if (exact >= 0) return exact;
  if (viewed.timestampNs == null) return -1;
  let best = -1, gap = null; const t = BigInt(viewed.timestampNs);
  frames.forEach((f, i) => { const d = BigInt(f.timestampNs) - t, g = d < 0n ? -d : d; if (gap == null || g < gap) { best = i; gap = g; } });
  // Only accept a near frame (within 50 ms) — a far one would draw another frame's overlay.
  return gap != null && gap <= 50_000_000n ? best : -1;
}

// ---------------- Depth Enhance / SLAM option helpers ----------------
export function clampAggression(value) { const n = Number(value); return Number.isFinite(n) ? Math.max(0, Math.min(1, Math.round(n * 100) / 100)) : .5; }
export function aggressionLabel(value) {
  const a = clampAggression(value);
  return a === 0 ? '0 · keep sensor wherever valid, fill holes only' : a === 1 ? '1 · trust Depth Anything fully' : `${a.toFixed(2)} · sensor ${Math.round((1 - a) * 100)}% / model ${Math.round(a * 100)}% where sensor is valid`;
}
// Depth Anything node model choices. Pins/licences: tools/depth_model_profiles.json (server-verified).
// Depth Pro 2 is RESEARCH USE ONLY (Apple ML Research Model license): never the default, never a
// fallback, and it needs the workspace's one-time explicit acknowledgement before it runs.
export const RESEARCH_ONLY_NOTICE = 'Research use only · non-commercial (Apple ML Research Model license)';
export const DA_SIZES = Object.freeze([
  {id: 'mini', label: 'Mini', modelId: 'da3-small', available: true, metric: false, researchOnly: false, note: 'Depth Anything 3 · Small · relative · Apache-2.0'},
  {id: 'med', label: 'Med', modelId: 'da3-base', available: true, metric: false, researchOnly: false, note: 'Depth Anything 3 · Base · relative · Apache-2.0'},
  {id: 'large', label: 'Large', modelId: 'da3mono-large', available: true, metric: false, researchOnly: false, note: 'Depth Anything 3 · Mono Large (0.35B) · relative · Apache-2.0'},
  {id: 'metric-large', label: 'Metric Large', modelId: 'da3metric-large', available: true, metric: true, researchOnly: false, note: 'Depth Anything 3 · Metric Large (0.35B) · metres from the recorded CameraInfo focal · Apache-2.0 · recommended for Depth Enhance'},
  {id: 'dp2-s', label: 'Depth Pro 2 · S', modelId: 'depthpro2-s', available: true, metric: true, researchOnly: true, note: `Apple Depth Pro 2 · S (24M) · metres · ${RESEARCH_ONLY_NOTICE}`},
  {id: 'dp2-b', label: 'Depth Pro 2 · B', modelId: 'depthpro2-b', available: true, metric: true, researchOnly: true, note: `Apple Depth Pro 2 · B (97M) · metres · ${RESEARCH_ONLY_NOTICE}`},
  {id: 'dp2-l', label: 'Depth Pro 2 · L', modelId: 'depthpro2-l', available: true, metric: true, researchOnly: true, note: `Apple Depth Pro 2 · L (334M) · metres · ${RESEARCH_ONLY_NOTICE}`},
].map(Object.freeze));
export const DEFAULT_DA_SIZE = 'mini';
/** The size the user picked, or the default; an unknown id never maps to a research-only model. */
export function daSize(id) { return DA_SIZES.find(z => z.id === id && z.available) || DA_SIZES.find(z => z.id === DEFAULT_DA_SIZE); }
export const SLAM_POSE_MODES = Object.freeze([['recorded', 'Recorded poses'], ['colmap', 'COLMAP']]);
/** Map the SLAM node's pose choice onto the Advanced SLAM viewer's poseMode. */
export function viewerPoseMode(choice, {hasRecordedPose = false} = {}) { return choice === 'colmap' ? 'colmap' : hasRecordedPose ? 'vio' : 'colmap'; }

// ---------------- canvas placement / graph reach ----------------
const overlaps = (a, b, gx = 28, gy = 16) => !(a.x + a.w + gx <= b.x || a.x >= b.x + b.w + gx || a.y + a.h + gy <= b.y || a.y >= b.y + b.h + gy);
const inside = (r, v, m = 8) => r.x >= v.x + m && r.y >= v.y + m && r.x + r.w <= v.x + v.w - m && r.y + r.h <= v.y + v.h - m;
/**
 * Where a new node goes on the canvas (plane coordinates, unzoomed). Prefers a free spot right of the
 * anchor (the selected / last node), then below it, then any free spot in the visible area `view`
 * ({x,y,w,h} — the scrolled viewport in plane units). Never overlaps `boxes`. Returns {x, y, visible}:
 * visible=false means nothing fitted in view and the caller should scroll to the node.
 */
export function placeNewNode({boxes = [], size = {w: 220, h: 170}, view = {x: 0, y: 0, w: 900, h: 600}, anchor = null, source = false, step = 20} = {}) {
  const {w, h} = size, free = p => boxes.every(b => !overlaps({x: p.x, y: p.y, w, h}, b));
  const clampX = x => Math.max(8, Math.round(x)), clampY = y => Math.max(8, Math.round(y));
  const candidates = [];
  if (anchor && !source) {
    const right = anchor.x + anchor.w + 60;
    for (let dy = 0; dy <= 600; dy += step) candidates.push({x: right, y: anchor.y + dy}, ...(dy ? [{x: right, y: anchor.y - dy}] : []));
    for (let dx = 0; dx <= 600; dx += 40) candidates.push({x: anchor.x + dx, y: anchor.y + anchor.h + 30});
  }
  // The visible area, row by row (sources keep to the left edge of the view).
  const vx0 = view.x + 16, vy0 = view.y + 16, vx1 = view.x + view.w - w - 16, vy1 = view.y + view.h - h - 16;
  for (let y = vy0; y <= Math.max(vy0, vy1); y += step) for (let x = vx0; x <= (source ? vx0 : Math.max(vx0, vx1)); x += 40) candidates.push({x, y});
  const norm = candidates.map(p => ({x: clampX(p.x), y: clampY(p.y)}));
  const hit = norm.find(p => free(p) && inside({...p, w, h}, view));
  if (hit) return {...hit, visible: true};
  // Nothing fits in view: first free spot near the anchor (or below everything), caller scrolls to it.
  const near = norm.find(free);
  if (near) return {...near, visible: false};
  const bottom = boxes.reduce((m, b) => Math.max(m, b.y + b.h), 0);
  return {x: clampX(anchor ? anchor.x : view.x + 16), y: clampY(bottom + 30), visible: false};
}
/** Scroll offsets (plane px × zoom) that bring box into the viewport, or null when already visible. */
export function revealScroll(box, {scrollLeft, scrollTop, width, height, zoom = 1, margin = 24}) {
  const x0 = box.x * zoom, y0 = box.y * zoom, x1 = (box.x + box.w) * zoom, y1 = (box.y + box.h) * zoom;
  let left = scrollLeft, top = scrollTop;
  if (x0 < scrollLeft + margin) left = x0 - margin; else if (x1 > scrollLeft + width - margin) left = Math.min(x0 - margin, x1 - width + margin);
  if (y0 < scrollTop + margin) top = y0 - margin; else if (y1 > scrollTop + height - margin) top = Math.min(y0 - margin, y1 - height + margin);
  left = Math.max(0, Math.round(left)); top = Math.max(0, Math.round(top));
  return left === Math.round(scrollLeft) && top === Math.round(scrollTop) ? null : {left, top};
}
/** True when `nodeId` is `targetId` or feeds it through any chain of edges ([{from:{node}, to:{node}}]). */
export function feedsInto(edges, targetId, nodeId) {
  if (!targetId || !nodeId) return false;
  const seen = new Set(), stack = [targetId];
  while (stack.length) {
    const id = stack.pop();
    if (id === nodeId) return true;
    if (seen.has(id)) continue; seen.add(id);
    for (const e of edges) if (e.to.node === id) stack.push(e.from.node);
  }
  return false;
}

// ---------------- persistence ----------------
export function serializeGraph({nodes = [], edges = []} = {}) {
  return {version: 1, nodes: nodes.map(n => ({id: n.id, type: n.type, x: Math.round(n.x), y: Math.round(n.y), captureId: n.captureId || null, backing: n.backing || null, settings: n.settings || {}})),
    edges: edges.map(e => ({from: {node: e.from.node, port: e.from.port}, to: {node: e.to.node, port: e.to.port}}))};
}
export function normalizeSavedGraph(raw) {
  if (!raw || raw.version !== 1 || !Array.isArray(raw.nodes) || !Array.isArray(raw.edges)) return {nodes: [], edges: []};
  const nodes = raw.nodes.filter(n => n && typeof n.id === 'string' && (n.type === 'source' || NODE_TYPES[n.type]) && Number.isFinite(n.x) && Number.isFinite(n.y));
  const ids = new Set(nodes.map(n => n.id));
  return {nodes, edges: raw.edges.filter(e => ids.has(e?.from?.node) && ids.has(e?.to?.node) && typeof e.from.port === 'string' && typeof e.to.port === 'string')};
}
