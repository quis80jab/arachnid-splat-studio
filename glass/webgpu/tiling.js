// Tiled inference for the browser compute path. Parameter names and validation match the web shim
// (web/sw/model-runs.js normalizeTiling) and the Mac backend setting:
//
//   tiling: {grid: [cols, rows] | null, overlap: 0..<0.5, merge, nmsIou}
//
// Geometry is the shim's tileRects() exactly: tile size tw = W / (cols - (cols-1)*overlap) (float);
// tile c starts at round(c * tw * (1 - overlap)) and ends at min(W, round(start + tw)). Every tile runs
// through the model's normal whole-image preprocessing (letterbox / resize) on its own.
//
// Merge (the shim's TILING_MERGES = nms | concat | mean | max, plus 'stitch'):
//   instance models: 'nms'    shift to full-frame pixels, class-aware box NMS at nmsIou (score order)
//                    'concat' shift only, keep every tile's instances
//   semantic models: 'stitch' linear feather over each overlap band, weights normalised per pixel
//                    'mean'   uniform average of the tiles covering a pixel
//                    'max'    per-class maximum probability over covering tiles
//                    then argmax / threshold exactly as the whole-frame path.

export const TILING_MERGES = ['nms', 'concat', 'mean', 'max', 'stitch'];
export const TILING_DEFAULTS = Object.freeze({grid: null, overlap: 0, merge: null, nmsIou: 0.5});
const INSTANCE_MERGES = ['nms', 'concat'], SEMANTIC_MERGES = ['stitch', 'mean', 'max'];

/** Validate/normalize a tiling setting. Returns null when tiling is off. `kind` = 'instance' | 'semantic'.
 * A merge that does not apply to the model kind is mapped to that kind's default (nms / stitch). */
export function normalizeTiling(raw, kind) {
  if (raw == null || raw.grid == null) return null;
  const fail = m => { throw Object.assign(Error(m), {status: 400}); };
  const g = raw.grid;
  if (!Array.isArray(g) || g.length !== 2 || !g.every(v => Number.isSafeInteger(v) && v >= 1 && v <= 16)) fail('tiling.grid must be null or [cols, rows] with whole numbers from 1 to 16');
  if (g[0] === 1 && g[1] === 1) return null;
  const overlap = raw.overlap ?? TILING_DEFAULTS.overlap;
  if (typeof overlap !== 'number' || !(overlap >= 0 && overlap < 0.5)) fail('tiling.overlap must be a fraction from 0 up to (not including) 0.5');
  let merge = raw.merge ?? null;
  if (merge != null && !TILING_MERGES.includes(merge)) fail(`tiling.merge must be one of ${TILING_MERGES.join(', ')}`);
  const allowed = kind === 'semantic' ? SEMANTIC_MERGES : INSTANCE_MERGES;
  if (!allowed.includes(merge)) merge = allowed[0];
  const nmsIou = raw.nmsIou ?? TILING_DEFAULTS.nmsIou;
  if (typeof nmsIou !== 'number' || !(nmsIou > 0 && nmsIou <= 1)) fail('tiling.nmsIou must be in (0, 1]');
  return {grid: [g[0], g[1]], overlap, merge, nmsIou};
}

/** Tiles in row-major order: [{index, col, row, x, y, w, h}] — web/sw/model-runs.js tileRects() geometry. */
export function tileGrid(width, height, {grid: [cols, rows], overlap}) {
  const tw = width / (cols - (cols - 1) * overlap), th = height / (rows - (rows - 1) * overlap), out = [];
  for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) {
    const x = Math.round(col * tw * (1 - overlap)), y = Math.round(row * th * (1 - overlap));
    out.push({index: out.length, col, row, x, y, w: Math.min(width, Math.round(x + tw)) - x, h: Math.min(height, Math.round(y + th)) - y});
  }
  return out;
}

const iou = (a, b) => {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1])), inter = ix * iy;
  const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return u > 0 ? inter / u : 0;
};
/** Class-aware NMS over full-frame instances ({cls, score, box:[x1,y1,x2,y2]}). */
export function mergeNms(instances, nmsIou) {
  const sorted = [...instances].sort((a, b) => b.score - a.score), kept = [];
  for (const c of sorted) if (!kept.some(k => k.cls === c.cls && iou(k.box, c.box) > nmsIou)) kept.push(c);
  return kept;
}

/** 1-D feather weight of pixel p inside tile span [s, e) given the neighbouring tiles' spans. */
function featherAxis(len, spans, i) {
  const [s, e] = spans[i], w = new Float32Array(e - s).fill(1);
  if (i > 0) { const ov = spans[i - 1][1] - s; for (let p = 0; p < ov && p < w.length; p++) w[p] = Math.min(w[p], (p + 0.5) / ov); }
  if (i < spans.length - 1) { const ov = e - spans[i + 1][0]; for (let p = 0; p < ov && p < w.length; p++) w[w.length - 1 - p] = Math.min(w[w.length - 1 - p], (p + 0.5) / ov); }
  return w;
}
/** Accumulator for 'stitch': add(tile, probs) with probs = C planes of tile.w*tile.h, then finish(). */
export function createStitcher(width, height, classes, tiles, mode = 'stitch') {
  const C = classes.length, n = width * height, acc = new Float32Array(C * n), wsum = new Float32Array(n);
  const cols = [...new Set(tiles.map(t => t.col))].length, rows = [...new Set(tiles.map(t => t.row))].length;
  const xSpans = tiles.filter(t => t.row === 0).map(t => [t.x, t.x + t.w]), ySpans = tiles.filter(t => t.col === 0).map(t => [t.y, t.y + t.h]);
  return {
    add(tile, probs) {
      const tn = tile.w * tile.h;
      if (mode === 'max') {
        for (let y = 0; y < tile.h; y++) for (let x = 0; x < tile.w; x++) { const gi = (tile.y + y) * width + tile.x + x, ti = y * tile.w + x;
          for (let c = 0; c < C; c++) { const v = probs[c * tn + ti]; if (v > acc[c * n + gi]) acc[c * n + gi] = v; } }
        return;
      }
      const wx = mode === 'stitch' ? featherAxis(width, xSpans, tile.col) : null, wy = mode === 'stitch' ? featherAxis(height, ySpans, tile.row) : null;
      for (let y = 0; y < tile.h; y++) for (let x = 0; x < tile.w; x++) {
        const w = wx ? wx[x] * wy[y] : 1, gi = (tile.y + y) * width + tile.x + x, ti = y * tile.w + x;
        wsum[gi] += w; for (let c = 0; c < C; c++) acc[c * n + gi] += w * probs[c * tn + ti];
      }
    },
    finish() {
      if (mode !== 'max') for (let i = 0; i < n; i++) { const w = wsum[i] || 1; for (let c = 0; c < C; c++) acc[c * n + i] /= w; }
      return acc;
    },
    grid: [cols, rows],
  };
}
