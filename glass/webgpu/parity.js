// Parity metrics between browser predictions and PyTorch references (tools/webgpu_parity_ref.py).
// Pure functions; used by webgpu-lab.html and the tests.

/** RLE from webgpu_parity_ref.rle: [start0, end0, start1, end1, ...] over the row-major full frame. */
export function decodeRle(runs, n) {
  const m = new Uint8Array(n);
  for (let k = 0; k + 1 < runs.length; k += 2) m.fill(1, runs[k], runs[k + 1]);
  return m;
}
const boxIou = (a, b) => {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1])), i = ix * iy;
  const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i;
  return u > 0 ? i / u : 0;
};
/** IoU of a browser crop mask {x0,y0,w,h,data} against a full-frame reference mask. */
export function cropMaskIou(crop, full, width) {
  let inter = 0, a = 0, b = 0;
  for (let i = 0; i < full.length; i++) b += full[i];
  for (let y = 0; y < crop.h; y++) for (let x = 0; x < crop.w; x++) if (crop.data[y * crop.w + x]) { a++; if (full[(crop.y0 + y) * width + crop.x0 + x]) inter++; }
  return a + b - inter > 0 ? inter / (a + b - inter) : 1;
}
/** Greedy one-to-one matching by class and box IoU (>= minIou), highest reference confidence first.
 * browser: {predictions (model-node rows), instanceMasks}; ref: {predictions: rows with maskRle}. */
export function matchInstances(browser, ref, {width, height, minIou = 0.5} = {}) {
  const b = browser.predictions.map((p, i) => ({i, cls: p.class, score: p.confidence, box: [p.box.x1, p.box.y1, p.box.x2, p.box.y2], crop: browser.instanceMasks?.[i]}));
  const r = [...ref.predictions].sort((x, y) => y.confidence - x.confidence), used = new Set(), pairs = [];
  for (const q of r) {
    let best = -1, bi = 0;
    for (const c of b) if (!used.has(c.i) && c.cls === q.class) { const v = boxIou(c.box, q.box); if (v > bi) { bi = v; best = c.i; } }
    if (best >= 0 && bi >= minIou) {
      used.add(best);
      const c = b[best], maskIou = c.crop && q.maskRle ? cropMaskIou(c.crop, decodeRle(q.maskRle, width * height), width) : null;
      pairs.push({boxIou: bi, maskIou, scoreDelta: Math.abs(c.score - q.confidence)});
    }
  }
  const mean = k => { const v = pairs.map(p => p[k]).filter(Number.isFinite); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null; };
  return {browser: b.length, reference: r.length, matched: pairs.length, meanBoxIou: mean('boxIou'), meanMaskIou: mean('maskIou'),
    minMaskIou: pairs.length ? Math.min(...pairs.map(p => p.maskIou ?? 1)) : null, maxScoreDelta: pairs.length ? Math.max(...pairs.map(p => p.scoreDelta)) : null};
}
/** Union-of-instances IoU: labels rasters with `none` = no prediction (255 for YOLO). */
export function unionIou(a, b, none = 255) {
  let i = 0, u = 0;
  for (let k = 0; k < a.length; k++) { const x = a[k] !== none, y = b[k] !== none; if (x && y) i++; if (x || y) u++; }
  return u ? i / u : 1;
}
/** Semantic agreement: pixel accuracy + per-class IoU (classes present in either map) + mIoU. */
export function semanticAgreement(a, b, classCount) {
  const inter = new Float64Array(classCount), union = new Float64Array(classCount);
  let same = 0;
  for (let k = 0; k < a.length; k++) {
    const x = a[k], y = b[k];
    if (x === y) { same++; inter[x]++; union[x]++; } else { union[x]++; union[y]++; }
  }
  const perClass = [...inter].map((v, c) => (union[c] ? v / union[c] : null));
  const present = perClass.filter(v => v != null);
  return {pixelAgreement: same / a.length, perClassIou: perClass, mIou: present.reduce((s, v) => s + v, 0) / present.length};
}
