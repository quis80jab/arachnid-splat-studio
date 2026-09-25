// Browser/Node port of the production depth grounding (glass/tools/depth_ground.py, which reuses
// compare_depth.robust_affine). Pure functions, no DOM, safe in a Web Worker.
//
// Per frame: fit metric = relative * a + b on ALL jointly-valid sensor ∩ prediction pixels with a
// robust Huber IRLS, then apply it to the FULL dense relative frame. Refusals mirror the Python
// Refusal cases so the browser never labels an ungrounded frame as metres.

export class GroundingRefusal extends Error {}

// Exact median with numpy semantics (mean of the two middle values for even n), O(n) average via
// quickselect on a scratch copy. `scratch` is reused across IRLS iterations to avoid allocation.
function selectKth(a, lo, hi, k) {
  while (hi > lo) {
    const pivot = a[(lo + hi) >> 1];
    let i = lo, j = hi;
    while (i <= j) {
      while (a[i] < pivot) i++;
      while (a[j] > pivot) j--;
      if (i <= j) { const t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
    }
    if (k <= j) hi = j; else if (k >= i) lo = i; else return a[k];
  }
  return a[k];
}
export function median(values, scratch) {
  const n = values.length;
  if (!n) return NaN;
  const a = scratch && scratch.length >= n ? scratch.subarray(0, n) : new Float64Array(n);
  a.set(values);
  const mid = n >> 1, upper = selectKth(a, 0, n - 1, mid);
  if (n & 1) return upper;
  // Lower middle = max of the left partition after selecting `mid`.
  let lower = -Infinity;
  for (let i = 0; i < mid; i++) if (a[i] > lower) lower = a[i];
  return (lower + upper) / 2;
}

function std(x) {
  let m = 0; for (let i = 0; i < x.length; i++) m += x[i]; m /= x.length;
  let v = 0; for (let i = 0; i < x.length; i++) { const d = x[i] - m; v += d * d; }
  return Math.sqrt(v / x.length);
}

/** Robust affine y ≈ a*x + b (Huber IRLS). Same constants and refusals as compare_depth.robust_affine. */
export function robustAffine(x, y, {minPixels = 256, maxIterations = 25} = {}) {
  const n = x.length;
  if (n < minPixels || y.length !== n) throw new GroundingRefusal('insufficient independent training pixels for affine fit');
  for (let i = 0; i < n; i++) if (!Number.isFinite(x[i]) || !Number.isFinite(y[i])) throw new GroundingRefusal('nonfinite affine training samples');
  if (std(x) < 1e-8 || std(y) < 1e-8) throw new GroundingRefusal('degenerate depth variation cannot establish scale');
  const w = new Float64Array(n).fill(1), r = new Float64Array(n), dev = new Float64Array(n), scratch = new Float64Array(n);
  let a = 0, b = 0, iteration = 0;
  for (iteration = 0; iteration < maxIterations; iteration++) {
    let sw = 0, sx = 0, sy = 0;
    for (let i = 0; i < n; i++) { sw += w[i]; sx += w[i] * x[i]; sy += w[i] * y[i]; }
    if (sw < minPixels / 2) throw new GroundingRefusal('too few robust affine inliers');
    const mx = sx / sw, my = sy / sw;
    let vx = 0, cxy = 0;
    for (let i = 0; i < n; i++) { const dx = x[i] - mx; vx += w[i] * dx * dx; cxy += w[i] * dx * (y[i] - my); }
    if (vx < 1e-12) throw new GroundingRefusal('affine design is singular');
    const na = cxy / vx, nb = my - na * mx;
    for (let i = 0; i < n; i++) r[i] = na * x[i] + nb - y[i];
    const med = median(r, scratch);
    for (let i = 0; i < n; i++) dev[i] = Math.abs(r[i] - med);
    const sigma = Math.max(1.4826 * median(dev, scratch), 0.005);
    const k = 1.345 * sigma;
    for (let i = 0; i < n; i++) w[i] = Math.min(1, k / Math.max(Math.abs(r[i]), 1e-12));
    const converged = Math.abs(na - a) + Math.abs(nb - b) < 1e-9;
    a = na; b = nb;
    if (converged) break;
  }
  if (!Number.isFinite(a) || !Number.isFinite(b) || a <= 0) throw new GroundingRefusal('nonpositive affine scale: relative depth does not agree with sensor Z');
  let sw = 0, sx = 0, sy = 0;
  for (let i = 0; i < n; i++) { sw += w[i]; sx += w[i] * x[i]; sy += w[i] * y[i]; }
  const mx = sx / sw, my = sy / sw;
  let cov = 0, vx = 0, vy = 0, se = 0, nonpositive = 0;
  for (let i = 0; i < n; i++) {
    const dx = x[i] - mx, dy = y[i] - my, p = a * x[i] + b, e = p - y[i];
    cov += w[i] * dx * dy; vx += w[i] * dx * dx; vy += w[i] * dy * dy; se += w[i] * e * e; if (p <= 0) nonpositive++;
  }
  const denom = Math.sqrt(vx * vy);
  return {a, b, method: 'Huber IRLS', iterations: Math.min(iteration + 1, maxIterations), trainingPixels: n,
    weightedCorrelation: denom ? cov / denom : 0, weightedTrainingRmseM: Math.sqrt(se / sw),
    nonpositiveTrainingFraction: nonpositive / n, state: 'estimated'};
}

/** Ground one frame. `relative` and `sensor` are Float32Array HxW at the SAME resolution (sensor = metres,
 * 0 invalid). Returns {fit, metric: Float32Array (0 invalid), z16: Uint16Array mm} — same contract as
 * depth_ground.ground_frame. Throws GroundingRefusal when the frame cannot be grounded honestly. */
export function groundFrame(relative, sensor, {minPixels = 256, z16 = true} = {}) {
  const n = relative.length;
  if (sensor.length !== n) throw new GroundingRefusal('prediction and sensor shapes differ');
  let observed = 0, sensorValid = 0;
  for (let i = 0; i < n; i++) {
    const s = sensor[i], p = relative[i], sv = Number.isFinite(s) && s > 0;
    if (sv) sensorValid++;
    if (sv && Number.isFinite(p) && p > 0) observed++;
  }
  if (observed < minPixels) throw new GroundingRefusal('too few jointly-valid sensor and prediction pixels to ground this frame');
  const x = new Float64Array(observed), y = new Float64Array(observed);
  for (let i = 0, j = 0; i < n; i++) {
    const s = sensor[i], p = relative[i];
    if (Number.isFinite(s) && s > 0 && Number.isFinite(p) && p > 0) { x[j] = p; y[j] = s; j++; }
  }
  const fit = robustAffine(x, y, {minPixels});
  const metric = new Float32Array(n), mm = z16 ? new Uint16Array(n) : null;
  let keep = 0, lo = Infinity, hi = -Infinity;
  for (let i = 0; i < n; i++) {
    const p = relative[i];
    if (!(Number.isFinite(p) && p > 0)) continue;
    const m = p * fit.a + fit.b;
    if (!(Number.isFinite(m) && m > 0)) continue;
    metric[i] = m; keep++; if (m < lo) lo = m; if (m > hi) hi = m;
    if (mm) mm[i] = Math.min(65534, Math.max(0, Math.round(m * 1000)));
  }
  return {fit: {...fit, groundingPixels: observed, method: 'Huber IRLS, all valid pixels',
    denseValidFraction: keep / n, sensorObservedFraction: sensorValid / n,
    metricMinM: keep ? lo : 0, metricMaxM: keep ? hi : 0}, metric, z16: mm};
}

/** Mask-aware bilinear resize of a float HxW map (0/non-finite = invalid), align_corners=False.
 * Used to bring the model-resolution prediction to the colour/sensor resolution before grounding,
 * like the producer's `mask-aware-bilinear` output mapping. */
export function resizeDepth(src, sw, sh, dw, dh) {
  const out = new Float32Array(dw * dh), fx = sw / dw, fy = sh / dh;
  for (let y = 0; y < dh; y++) {
    const syf = Math.max(0, (y + 0.5) * fy - 0.5), y0 = Math.min(sh - 1, Math.floor(syf)), y1 = Math.min(sh - 1, y0 + 1), ty = syf - y0;
    for (let x = 0; x < dw; x++) {
      const sxf = Math.max(0, (x + 0.5) * fx - 0.5), x0 = Math.min(sw - 1, Math.floor(sxf)), x1 = Math.min(sw - 1, x0 + 1), tx = sxf - x0;
      const idx = [y0 * sw + x0, y0 * sw + x1, y1 * sw + x0, y1 * sw + x1], wt = [(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty];
      let s = 0, ws = 0, all = true;
      for (let k = 0; k < 4; k++) { const v = src[idx[k]]; if (Number.isFinite(v) && v > 0) { s += v * wt[k]; ws += wt[k]; } else if (wt[k] > 0) all = false; }
      out[y * dw + x] = all && ws > 0 ? s / ws : 0;
    }
  }
  return out;
}
