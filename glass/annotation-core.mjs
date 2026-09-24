// Annotation node core: pure functions that turn one verified model-node prediction frame into
// training annotations. No I/O here; annotation-node-service.mjs owns files, hashes and jobs.
//
// Two source kinds are supported:
//  - instance: Ultralytics / RF-DETR JSON predictions (one row per instance with class, score and a
//    native-pixel polygon `segments`, or only a `box` for detection models).
//  - semantic: SegFormer-style JSON runs whose sealed sidecars carry a per-pixel class raster
//    (`labels`) and a per-pixel winning confidence (`confidence`, uint8 = round(p*255), 0 = below the
//    run threshold). Instances are the 8-connected components of each class above the threshold.
//
// Class ids: `classId` is always the MODEL class index. Exports remap the selected classes, in
// model order, to contiguous training ids (YOLO 0..k-1; mask value and COCO category id = id+1,
// so 0 is background).

export const ANNOTATION_PRODUCTS = ['colored', 'masked', 'json'];
// Fixed per-class colours, keyed by the model class index (stable under class filtering).
// First three follow the ARACHNID signal accents (green, amber, red).
const PALETTE = ['#00ff88', '#ffb020', '#ff4d5e', '#38b6ff', '#c77dff', '#ffe45e', '#2ee6d6', '#ff7ac6', '#9be15d', '#ff8a3d', '#7aa2ff', '#e0e0e0'];
export function classColor(classId) {
  if (classId < PALETTE.length) {
    const hex = PALETTE[classId];
    return [parseInt(hex.slice(1, 3), 16), parseInt(hex.slice(3, 5), 16), parseInt(hex.slice(5, 7), 16)];
  }
  // Golden-angle hues for large class sets; deterministic per class id.
  const h = (classId * 137.508) % 360, s = .75, l = .58, k = n => (n + h / 30) % 12, a = s * Math.min(l, 1 - l);
  const f = n => Math.round(255 * (l - a * Math.max(-1, Math.min(k(n) - 3, 9 - k(n), 1))));
  return [f(0), f(8), f(4)];
}
export const colorHex = classId => '#' + classColor(classId).map(v => v.toString(16).padStart(2, '0')).join('');

// ---------------- settings ----------------
export function normalizeAnnotationSettings(raw = {}, classCount = Infinity) {
  const fail = message => { throw Object.assign(Error(message), {status: 400}); };
  const confidence = raw.confidence ?? 0.25;
  if (typeof confidence !== 'number' || !Number.isFinite(confidence) || confidence < 0 || confidence > 1) fail('Confidence must be between zero and one');
  const minArea = raw.minArea ?? 0;
  if (!Number.isSafeInteger(minArea) || minArea < 0 || minArea > 1e8) fail('Minimum area must be a whole number of pixels');
  let classes = raw.classes ?? null;
  if (classes != null) {
    if (!Array.isArray(classes) || classes.length > 4096 || classes.some(c => !Number.isSafeInteger(c) || c < 0 || c >= classCount)) fail('Class filter must list model class indices');
    classes = [...new Set(classes)].sort((a, b) => a - b);
  }
  const outputs = raw.outputs ?? ['colored'];
  if (!Array.isArray(outputs) || !outputs.length || outputs.some(o => !ANNOTATION_PRODUCTS.includes(o))) fail('Outputs must be colored, masked and/or json');
  const binaryMasks = raw.binaryMasks ?? false;
  if (typeof binaryMasks !== 'boolean') fail('binaryMasks must be true or false');
  return {confidence, minArea, classes, outputs: ANNOTATION_PRODUCTS.filter(o => outputs.includes(o)), binaryMasks};
}
/** Selected model classes (model order) and their contiguous training ids. */
export function trainingClasses(classNames, selected) {
  const ids = selected == null ? classNames.map((_, i) => i) : selected.filter(i => i < classNames.length);
  return ids.map((modelClassId, trainId) => ({trainId, maskValue: trainId + 1, categoryId: trainId + 1, modelClassId, name: classNames[modelClassId], color: colorHex(modelClassId)}));
}

// ---------------- geometry ----------------
/** Even-odd scanline fill sampled at pixel centres. Returns a bbox-cropped bitmap (or null when empty). */
export function rasterizePolygon(points, width, height) {
  if (!Array.isArray(points) || points.length < 3) return null;
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [x, y] of points) { if (x < minX) minX = x; if (x > maxX) maxX = x; if (y < minY) minY = y; if (y > maxY) maxY = y; }
  const x0 = Math.max(0, Math.floor(minX)), x1 = Math.min(width - 1, Math.ceil(maxX)), y0 = Math.max(0, Math.floor(minY)), y1 = Math.min(height - 1, Math.ceil(maxY));
  if (x1 < x0 || y1 < y0) return null;
  const w = x1 - x0 + 1, h = y1 - y0 + 1, data = new Uint8Array(w * h), xs = [];
  const n = points.length;
  for (let row = 0; row < h; row++) {
    const cy = y0 + row + 0.5; xs.length = 0;
    for (let i = 0, j = n - 1; i < n; j = i++) {
      const [xi, yi] = points[i], [xj, yj] = points[j];
      if ((yi > cy) !== (yj > cy)) xs.push(xi + (cy - yi) * (xj - xi) / (yj - yi));
    }
    xs.sort((a, b) => a - b);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      // Pixel centres cx = x + .5 with xs[k] <= cx < xs[k+1].
      const from = Math.max(x0, Math.ceil(xs[k] - 0.5)), to = Math.min(x1, Math.ceil(xs[k + 1] - 0.5) - 1);
      for (let x = from; x <= to; x++) data[row * w + x - x0] = 1;
    }
  }
  return cropMask({x0, y0, w, h, data});
}
/** Tighten a crop to its set pixels; null when none. Adds area and bbox. */
function cropMask(mask) {
  let minX = Infinity, minY = Infinity, maxX = -1, maxY = -1, area = 0;
  for (let y = 0; y < mask.h; y++) for (let x = 0; x < mask.w; x++) if (mask.data[y * mask.w + x]) { area++; if (x < minX) minX = x; if (x > maxX) maxX = x; if (y < minY) minY = y; if (y > maxY) maxY = y; }
  if (!area) return null;
  const w = maxX - minX + 1, h = maxY - minY + 1, data = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) data.set(mask.data.subarray((y + minY) * mask.w + minX, (y + minY) * mask.w + minX + w), y * w);
  return {x0: mask.x0 + minX, y0: mask.y0 + minY, w, h, data, area};
}
export const maskBbox = m => [m.x0, m.y0, m.w, m.h];

/** Outer boundary of a crop mask (Moore-neighbour tracing), as pixel-centre coordinates in native pixels. */
export function traceContour(mask) {
  const {w, h, data} = mask, at = (x, y) => x >= 0 && y >= 0 && x < w && y < h && data[y * w + x] === 1;
  let sx = -1, sy = -1;
  for (let i = 0; i < w * h && sx < 0; i++) if (data[i]) { sx = i % w; sy = Math.floor(i / w); }
  if (sx < 0) return [];
  // 8 neighbours clockwise starting West (image y down).
  const dirs = [[-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1]];
  const out = [[sx, sy]];
  let cx = sx, cy = sy, back = 0; // we entered the start pixel from the west (scan order)
  for (let steps = 0; steps < 4 * w * h + 8; steps++) {
    let found = false;
    for (let k = 1; k <= 8; k++) {
      const d = (back + k) % 8, nx = cx + dirs[d][0], ny = cy + dirs[d][1];
      if (at(nx, ny)) { cx = nx; cy = ny; back = (d + 4) % 8; found = true; break; }
    }
    if (!found) break; // isolated pixel
    if (cx === sx && cy === sy) break;
    out.push([cx, cy]);
  }
  return out.map(([x, y]) => [mask.x0 + x + 0.5, mask.y0 + y + 0.5]);
}
/** Closed-polygon Douglas–Peucker. */
export function simplifyPolygon(points, epsilon = 0.75) {
  if (points.length <= 4) return points.slice();
  const dist = (p, a, b) => { const dx = b[0] - a[0], dy = b[1] - a[1], l = Math.hypot(dx, dy); return l ? Math.abs(dy * p[0] - dx * p[1] + b[0] * a[1] - b[1] * a[0]) / l : Math.hypot(p[0] - a[0], p[1] - a[1]); };
  const dp = (pts) => {
    let best = 0, index = 0;
    for (let i = 1; i < pts.length - 1; i++) { const d = dist(pts[i], pts[0], pts.at(-1)); if (d > best) { best = d; index = i; } }
    if (best <= epsilon) return [pts[0], pts.at(-1)];
    return [...dp(pts.slice(0, index + 1)).slice(0, -1), ...dp(pts.slice(index))];
  };
  // Split at the point farthest from the first so both halves are open chains.
  let far = 0, farD = -1;
  for (let i = 1; i < points.length; i++) { const d = Math.hypot(points[i][0] - points[0][0], points[i][1] - points[0][1]); if (d > farD) { farD = d; far = i; } }
  const a = dp(points.slice(0, far + 1)), b = dp([...points.slice(far), points[0]]);
  return [...a.slice(0, -1), ...b.slice(0, -1)];
}
function polygonArea(points) { let s = 0; for (let i = 0, j = points.length - 1; i < points.length; j = i++) s += (points[j][0] + points[i][0]) * (points[j][1] - points[i][1]); return Math.abs(s) / 2; }
/** A polygon usable for COCO/YOLO (>= 3 points, nonzero area); falls back to the mask's pixel box. */
function trainingPolygon(points, mask) {
  const clean = (points || []).filter(p => Number.isFinite(p[0]) && Number.isFinite(p[1]));
  if (clean.length >= 3 && polygonArea(clean) > 0) return clean;
  return [[mask.x0, mask.y0], [mask.x0 + mask.w, mask.y0], [mask.x0 + mask.w, mask.y0 + mask.h], [mask.x0, mask.y0 + mask.h]];
}

// ---------------- extraction ----------------
function predictionPolygon(row) {
  const s = row.segments;
  if (s && Array.isArray(s.x) && Array.isArray(s.y) && s.x.length === s.y.length && s.x.length >= 3) return {points: s.x.map((x, i) => [Number(x), Number(s.y[i])]), geometry: 'polygon'};
  const b = row.box;
  if (b && [b.x1, b.y1, b.x2, b.y2].every(Number.isFinite)) return {points: [[b.x1, b.y1], [b.x2, b.y1], [b.x2, b.y2], [b.x1, b.y2]], geometry: 'box'};
  return null;
}
/** Instances of one instance-kind prediction frame (independent of the node threshold). */
export function instancesFromPrediction(prediction, {width, height, classCount}) {
  const rows = Array.isArray(prediction?.predictions) ? prediction.predictions : null;
  if (!rows) throw Error('Prediction frame has no instance predictions');
  const out = [];
  rows.forEach((row, index) => {
    const classId = row.class, score = row.confidence;
    if (!Number.isSafeInteger(classId) || classId < 0 || classId >= classCount || typeof score !== 'number' || !Number.isFinite(score) || score < 0 || score > 1) throw Error(`Prediction ${index} has an invalid class or confidence`);
    const shape = predictionPolygon(row);
    if (!shape) throw Error(`Prediction ${index} has neither a polygon nor a box`);
    if (shape.points.some(([x, y]) => !Number.isFinite(x) || !Number.isFinite(y) || x < -1 || y < -1 || x > width + 1 || y > height + 1)) throw Error(`Prediction ${index} lies outside the native image`);
    const mask = rasterizePolygon(shape.points, width, height);
    if (!mask) return; // sub-pixel instance: no pixel centre inside
    out.push({index, classId, score, geometry: shape.geometry, polygon: trainingPolygon(shape.points, mask), mask, area: mask.area, bbox: maskBbox(mask)});
  });
  return out;
}
/** 8-connected components of each class among accepted pixels (confidence >= threshold). */
export function instancesFromSemantic({labels, confidence, width, height, classCount}, {confidence: threshold = 0, classes = null, minArea = 0} = {}) {
  if (labels.length !== width * height || confidence.length !== width * height) throw Error('Semantic rasters differ from the native image size');
  const keep = classes == null ? null : new Set(classes), cut = Math.max(1, Math.round(threshold * 255));
  const seen = new Uint8Array(width * height), out = [], stack = [];
  for (let start = 0; start < labels.length; start++) {
    const c = labels[start];
    if (seen[start] || confidence[start] < cut || c >= classCount || (keep && !keep.has(c))) continue;
    let minX = width, minY = height, maxX = -1, maxY = -1, sum = 0; const pixels = [];
    seen[start] = 1; stack.push(start);
    while (stack.length) {
      const p = stack.pop(), x = p % width, y = (p - x) / width; pixels.push(p); sum += confidence[p];
      if (x < minX) minX = x; if (x > maxX) maxX = x; if (y < minY) minY = y; if (y > maxY) maxY = y;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy; if ((!dx && !dy) || nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
        const q = ny * width + nx; if (!seen[q] && labels[q] === c && confidence[q] >= cut) { seen[q] = 1; stack.push(q); }
      }
    }
    if (pixels.length < Math.max(1, minArea)) continue;
    const w = maxX - minX + 1, h = maxY - minY + 1, data = new Uint8Array(w * h);
    for (const p of pixels) { const x = p % width, y = (p - x) / width; data[(y - minY) * w + x - minX] = 1; }
    const mask = {x0: minX, y0: minY, w, h, data, area: pixels.length};
    out.push({index: out.length, classId: c, score: Math.round(sum / pixels.length / 255 * 1e6) / 1e6, geometry: 'mask',
      polygon: trainingPolygon(simplifyPolygon(traceContour(mask)), mask), mask, area: mask.area, bbox: maskBbox(mask)});
  }
  return out;
}
export function filterInstances(instances, {confidence = 0, classes = null, minArea = 0} = {}) {
  const keep = classes == null ? null : new Set(classes);
  return instances.filter(i => i.score >= confidence && (!keep || keep.has(i.classId)) && i.area >= Math.max(1, minArea));
}
/** Counts per selected model class (every selected class present, zero included). */
export function countByClass(instances, selected) {
  const counts = {}; for (const c of selected) counts[c.modelClassId] = 0;
  for (const i of instances) if (i.classId in counts) counts[i.classId]++;
  return counts;
}

// ---------------- rasters ----------------
/** Single-channel class-index raster (0 = background, value = training id + 1); higher score wins overlaps. */
export function classIndexMask(width, height, instances, selected) {
  const value = new Map(selected.map(c => [c.modelClassId, c.maskValue])), out = new Uint8Array(width * height);
  if (selected.length > 255) throw Error('Class-index masks support at most 255 classes');
  for (const inst of [...instances].sort((a, b) => a.score - b.score)) {
    const v = value.get(inst.classId); if (!v) continue;
    const m = inst.mask;
    for (let y = 0; y < m.h; y++) for (let x = 0; x < m.w; x++) if (m.data[y * m.w + x]) out[(m.y0 + y) * width + m.x0 + x] = v;
  }
  return out;
}
export function binaryClassMask(width, height, instances, modelClassId) {
  const out = new Uint8Array(width * height);
  for (const inst of instances) if (inst.classId === modelClassId) { const m = inst.mask; for (let y = 0; y < m.h; y++) for (let x = 0; x < m.w; x++) if (m.data[y * m.w + x]) out[(m.y0 + y) * width + m.x0 + x] = 255; }
  return out;
}

// ---------------- colored overlay + legend ----------------
// 5x7 bitmap font (bit 4 = left column). Lowercase renders as uppercase.
const GLYPHS = {
  A: [14, 17, 17, 31, 17, 17, 17], B: [30, 17, 17, 30, 17, 17, 30], C: [14, 17, 16, 16, 16, 17, 14], D: [30, 17, 17, 17, 17, 17, 30], E: [31, 16, 16, 30, 16, 16, 31],
  F: [31, 16, 16, 30, 16, 16, 16], G: [14, 17, 16, 23, 17, 17, 15], H: [17, 17, 17, 31, 17, 17, 17], I: [14, 4, 4, 4, 4, 4, 14], J: [7, 2, 2, 2, 2, 18, 12],
  K: [17, 18, 20, 24, 20, 18, 17], L: [16, 16, 16, 16, 16, 16, 31], M: [17, 27, 21, 21, 17, 17, 17], N: [17, 17, 25, 21, 19, 17, 17], O: [14, 17, 17, 17, 17, 17, 14],
  P: [30, 17, 17, 30, 16, 16, 16], Q: [14, 17, 17, 17, 21, 18, 13], R: [30, 17, 17, 30, 20, 18, 17], S: [15, 16, 16, 14, 1, 1, 30], T: [31, 4, 4, 4, 4, 4, 4],
  U: [17, 17, 17, 17, 17, 17, 14], V: [17, 17, 17, 17, 17, 10, 4], W: [17, 17, 17, 21, 21, 21, 10], X: [17, 17, 10, 4, 10, 17, 17], Y: [17, 17, 17, 10, 4, 4, 4],
  Z: [31, 1, 2, 4, 8, 16, 31], 0: [14, 17, 19, 21, 25, 17, 14], 1: [4, 12, 4, 4, 4, 4, 14], 2: [14, 17, 1, 2, 4, 8, 31], 3: [31, 2, 4, 2, 1, 17, 14],
  4: [2, 6, 10, 18, 31, 2, 2], 5: [31, 16, 30, 1, 1, 17, 14], 6: [6, 8, 16, 30, 17, 17, 14], 7: [31, 1, 2, 4, 8, 8, 8], 8: [14, 17, 17, 14, 17, 17, 14],
  9: [14, 17, 17, 15, 1, 2, 12], ' ': [0, 0, 0, 0, 0, 0, 0], '.': [0, 0, 0, 0, 0, 12, 12], ':': [0, 12, 12, 0, 12, 12, 0], '-': [0, 0, 0, 31, 0, 0, 0],
  '_': [0, 0, 0, 0, 0, 0, 31], '/': [0, 1, 2, 4, 8, 16, 0], '>': [8, 4, 2, 1, 2, 4, 8], '<': [2, 4, 8, 16, 8, 4, 2], '=': [0, 0, 31, 0, 31, 0, 0], '#': [10, 10, 31, 10, 31, 10, 10],
  '(': [2, 4, 8, 8, 8, 4, 2], ')': [8, 4, 2, 2, 2, 4, 8], '%': [24, 25, 2, 4, 8, 19, 3], '+': [0, 4, 4, 31, 4, 4, 0], '·': [0, 0, 0, 4, 0, 0, 0], '?': [14, 17, 1, 2, 4, 0, 4],
};
function drawText(rgba, width, height, text, x, y, scale, color) {
  let cx = x;
  for (const raw of String(text).toUpperCase()) {
    const glyph = GLYPHS[raw] || GLYPHS['?'];
    for (let r = 0; r < 7; r++) for (let c = 0; c < 5; c++) if (glyph[r] & (16 >> c))
      fillRect(rgba, width, height, cx + c * scale, y + r * scale, scale, scale, color, 1);
    cx += 6 * scale;
  }
  return cx - x;
}
const textWidth = (text, scale) => String(text).length * 6 * scale;
function fillRect(rgba, width, height, x, y, w, h, [r, g, b], alpha) {
  const xa = Math.max(0, x), ya = Math.max(0, y), xb = Math.min(width, x + w), yb = Math.min(height, y + h);
  for (let yy = ya; yy < yb; yy++) for (let xx = xa; xx < xb; xx++) {
    const o = (yy * width + xx) * 4;
    rgba[o] = Math.round(rgba[o] * (1 - alpha) + r * alpha); rgba[o + 1] = Math.round(rgba[o + 1] * (1 - alpha) + g * alpha); rgba[o + 2] = Math.round(rgba[o + 2] * (1 - alpha) + b * alpha); rgba[o + 3] = 255;
  }
}
export function countsText(counts, selected) {
  return selected.map(c => `${c.name} ${counts[c.modelClassId] ?? 0}`).join(' · ');
}
/**
 * Draw instances (fill + outline, fixed class colours) over an RGBA frame, then a legend panel with the
 * per-class counts for this frame. Mutates and returns `rgba`.
 */
export function renderColored(rgba, width, height, instances, selected, {counts, title = '', fillAlpha = 0.42} = {}) {
  const scale = Math.max(1, Math.round(Math.min(width, height) / 360));
  for (const inst of [...instances].sort((a, b) => a.score - b.score)) {
    const color = classColor(inst.classId), m = inst.mask, alpha = inst.geometry === 'box' ? fillAlpha / 3 : fillAlpha;
    for (let y = 0; y < m.h; y++) for (let x = 0; x < m.w; x++) {
      if (!m.data[y * m.w + x]) continue;
      const edge = x === 0 || y === 0 || x === m.w - 1 || y === m.h - 1 || !m.data[y * m.w + x - 1] || !m.data[y * m.w + x + 1] || !m.data[(y - 1) * m.w + x] || !m.data[(y + 1) * m.w + x];
      fillRect(rgba, width, height, m.x0 + x, m.y0 + y, 1, 1, color, edge ? 1 : alpha);
    }
  }
  counts ||= countByClass(instances, selected);
  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  const lines = [...(title ? [{text: title}] : []), ...selected.map(c => ({text: `${c.name} ${counts[c.modelClassId] ?? 0}`, color: classColor(c.modelClassId)})), {text: `TOTAL ${total}`}];
  const pad = 4 * scale, row = 9 * scale, swatch = 7 * scale;
  const panelW = Math.min(width, pad * 2 + swatch + 3 * scale + Math.max(...lines.map(l => textWidth(l.text, scale)))), panelH = Math.min(height, pad * 2 + lines.length * row);
  fillRect(rgba, width, height, 0, 0, panelW, panelH, [10, 10, 15], 0.78);
  lines.forEach((line, i) => {
    const y = pad + i * row;
    if (line.color) fillRect(rgba, width, height, pad, y, swatch, swatch, line.color, 1);
    drawText(rgba, width, height, line.text, pad + swatch + 3 * scale, y, scale, line.color ? [232, 238, 245] : [0, 255, 136]);
  });
  return rgba;
}

// ---------------- training formats ----------------
const round = (v, d = 3) => Math.round(v * 10 ** d) / 10 ** d;
/** YOLO-seg label text: `<trainId> x1 y1 x2 y2 ...` normalised to [0,1]. Empty string for no instances. */
export function yoloSegLabel(instances, width, height, selected) {
  const id = new Map(selected.map(c => [c.modelClassId, c.trainId]));
  const clamp = v => Math.min(1, Math.max(0, v));
  return instances.filter(i => id.has(i.classId)).map(i => [id.get(i.classId), ...i.polygon.flatMap(([x, y]) => [clamp(x / width), clamp(y / height)]).map(v => v.toFixed(6))].join(' ')).join('\n') + (instances.some(i => id.has(i.classId)) ? '\n' : '');
}
/** COCO polygon segmentation, clamped to the image. */
export function cocoPolygon(instance, width, height) {
  return [instance.polygon.flatMap(([x, y]) => [round(Math.min(width, Math.max(0, x)), 2), round(Math.min(height, Math.max(0, y)), 2)])];
}
export function countsCsv(rows, selected) {
  const esc = v => /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v);
  const head = ['frame', 'source_ordinal', 'timestamp_ns', 'file_name', ...selected.map(c => c.name), 'total'];
  return [head.map(esc).join(','), ...rows.map(r => [r.frame, r.sourceOrdinal, r.timestampNs, r.fileName, ...selected.map(c => r.counts[c.modelClassId] ?? 0), r.total].map(esc).join(','))].join('\n') + '\n';
}

// ---------------- tar (ustar) ----------------
/** Header block for one regular file or directory. */
export function tarHeader(name, size, {mtime = 0, directory = false} = {}) {
  const block = Buffer.alloc(512);
  let prefix = '', base = name;
  if (Buffer.byteLength(name) > 100) {
    const cut = name.lastIndexOf('/', 154);
    if (cut <= 0 || Buffer.byteLength(name.slice(cut + 1)) > 100) throw Error('Archive path too long: ' + name);
    prefix = name.slice(0, cut); base = name.slice(cut + 1);
  }
  const put = (text, offset, length) => block.write(text, offset, length, 'utf8');
  const octal = (value, length) => value.toString(8).padStart(length - 1, '0') + '\0';
  put(base, 0, 100); put(octal(directory ? 0o755 : 0o644, 8), 100, 8); put(octal(0, 8), 108, 8); put(octal(0, 8), 116, 8);
  put(octal(directory ? 0 : size, 12), 124, 12); put(octal(Math.floor(mtime), 12), 136, 12); block.fill(0x20, 148, 156);
  put(directory ? '5' : '0', 156, 1); put('ustar\0', 257, 6); put('00', 263, 2); put(prefix, 345, 155);
  let sum = 0; for (const b of block) sum += b;
  put(sum.toString(8).padStart(6, '0') + '\0 ', 148, 8);
  return block;
}
export const tarPadding = size => (512 - (size % 512)) % 512;
export const tarSize = files => files.reduce((n, f) => n + 512 + (f.directory ? 0 : f.size + tarPadding(f.size)), 0) + 1024;
