// Segmentation pre/post-processing for in-browser ONNX models. Pure functions (no DOM), usable in a
// Web Worker and in Node tests. Outputs follow the shapes the Annotation node already consumes:
//
//  - YOLO (instance): arachnid.model-node/v1 JSON rows {name, class, confidence, box:{x1,y1,x2,y2},
//    segments:{x:[],y:[]}} in NATIVE pixels, like Ultralytics result.summary(normalize=False).
//  - SegFormer (semantic): labels (uint8 argmax class per native pixel) and confidence (uint8
//    round(p*255), 0 below threshold) rasters, like segmentation_runtime.postprocess_logits.
import {traceContour, simplifyPolygon} from '../annotation-core.mjs';

export const MODEL_NODE_SCHEMA = 'arachnid.model-node/v1';

// ---------------- preprocessing ----------------
/** Ultralytics letterbox geometry for a fixed [H, W] input (centre pad, value 114). A 384×640 input
 * reproduces the .pt runtime's rect (auto=True) letterbox for 16:9 frames; 640×640 is the square export. */
export function letterbox(width, height, [H, W]) {
  const r = Math.min(H / height, W / width);
  const nw = Math.round(width * r), nh = Math.round(height * r);
  const padX = (W - nw) / 2, padY = (H - nh) / 2;
  return {r, nw, nh, left: Math.round(padX - 0.1) || 0, top: Math.round(padY - 0.1) || 0, W, H};
}
/** RGBA (HxW) -> NCHW float32 in [0,1] for YOLO, already letterboxed by the caller into size×size. */
export function rgbaToChw(rgba, width, height, {mean = null, std = null, scale = 1 / 255} = {}) {
  const n = width * height, out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) {
      let v = rgba[i * 4 + c] * scale;
      if (mean) v = (v - mean[c]) / std[c];
      out[c * n + i] = v;
    }
  }
  return out;
}
export const IMAGENET = {mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225]};

/** OpenCV INTER_AREA downscale of an RGBA8 image (fractional box coverage, uint8 round), which is
 * what the Depth Anything 3 InputProcessor uses. Upscales fall back to bilinear. */
export function areaResizeRGBA(src, sw, sh, dw, dh) {
  if (dw > sw || dh > sh) return bilinearResizeRGBA(src, sw, sh, dw, dh);
  return areaDown(src, sw, sh, dw, dh);
}
/** OpenCV INTER_LINEAR-style bilinear resize (align_corners=False, no antialias), as Ultralytics' letterbox uses. */
export function bilinearResizeRGBA(src, sw, sh, dw, dh) {
  const out = new Uint8ClampedArray(dw * dh * 4);
  {
    for (let y = 0; y < dh; y++) {
      const fy = Math.max(0, (y + 0.5) * sh / dh - 0.5), y0 = Math.min(sh - 1, Math.floor(fy)), y1 = Math.min(sh - 1, y0 + 1), ty = fy - y0;
      for (let x = 0; x < dw; x++) {
        const fx = Math.max(0, (x + 0.5) * sw / dw - 0.5), x0 = Math.min(sw - 1, Math.floor(fx)), x1 = Math.min(sw - 1, x0 + 1), tx = fx - x0;
        for (let c = 0; c < 4; c++) out[(y * dw + x) * 4 + c] = Math.round((src[(y0 * sw + x0) * 4 + c] * (1 - tx) + src[(y0 * sw + x1) * 4 + c] * tx) * (1 - ty) + (src[(y1 * sw + x0) * 4 + c] * (1 - tx) + src[(y1 * sw + x1) * 4 + c] * tx) * ty);
      }
    }
  }
  return out;
}
function areaDown(src, sw, sh, dw, dh) {
  const out = new Uint8ClampedArray(dw * dh * 4);
  const spans = (s, d) => { const f = s / d, r = []; for (let i = 0; i < d; i++) { const a = i * f, b = a + f, list = []; for (let k = Math.floor(a); k < Math.min(s, Math.ceil(b)); k++) { const w = Math.min(b, k + 1) - Math.max(a, k); if (w > 1e-9) list.push([k, w / f]); } r.push(list); } return r; };
  const xs = spans(sw, dw), ys = spans(sh, dh), acc = new Float64Array(4);
  for (let y = 0; y < dh; y++) for (let x = 0; x < dw; x++) {
    acc.fill(0);
    for (const [sy, wy] of ys[y]) for (const [sx, wx] of xs[x]) { const o = (sy * sw + sx) * 4, w = wy * wx; acc[0] += src[o] * w; acc[1] += src[o + 1] * w; acc[2] += src[o + 2] * w; acc[3] += src[o + 3] * w; }
    const o = (y * dw + x) * 4; out[o] = Math.round(acc[0]); out[o + 1] = Math.round(acc[1]); out[o + 2] = Math.round(acc[2]); out[o + 3] = Math.round(acc[3]);
  }
  return out;
}
/** Pillow Image.resize(BILINEAR) on uint8 RGB(A): separable triangle filter whose support widens with the
 * downscale factor (antialiased), horizontal pass then vertical, uint8 rounding between passes. This is
 * the resize the HF SegformerImageProcessor applies before rescale/normalise. */
export function pilBilinearResizeRGBA(src, sw, sh, dw, dh) {
  const coeffs = (inSize, outSize) => {
    const scale = inSize / outSize, fs = Math.max(scale, 1), support = fs, out = [];
    for (let i = 0; i < outSize; i++) {
      const center = (i + 0.5) * scale, lo = Math.max(0, Math.floor(center - support + 0.5)), hi = Math.min(inSize, Math.floor(center + support + 0.5));
      const w = []; let sum = 0;
      for (let j = lo; j < hi; j++) { const t = Math.abs((j - center + 0.5) / fs), v = t < 1 ? 1 - t : 0; w.push(v); sum += v; }
      out.push({lo, w: w.map(v => (sum ? v / sum : 0))});
    }
    return out;
  };
  const cx = coeffs(sw, dw), cy = coeffs(sh, dh), mid = new Uint8ClampedArray(dw * sh * 4), out = new Uint8ClampedArray(dw * dh * 4);
  for (let y = 0; y < sh; y++) for (let x = 0; x < dw; x++) {
    const {lo, w} = cx[x];
    for (let c = 0; c < 4; c++) { let s = 0; for (let k = 0; k < w.length; k++) s += src[(y * sw + lo + k) * 4 + c] * w[k]; mid[(y * dw + x) * 4 + c] = Math.round(s); }
  }
  for (let y = 0; y < dh; y++) {
    const {lo, w} = cy[y];
    for (let x = 0; x < dw; x++) for (let c = 0; c < 4; c++) { let s = 0; for (let k = 0; k < w.length; k++) s += mid[((lo + k) * dw + x) * 4 + c] * w[k]; out[(y * dw + x) * 4 + c] = Math.round(s); }
  }
  return out;
}
/** Python round() (banker's rounding) for the DA3 intermediate size. */
export const pyRound = v => { const f = Math.floor(v), d = v - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1); };
/** DA3 `upper_bound_resize` → divisible-by-14 path: two INTER_AREA steps, as InputProcessor does. */
export function da3Preprocess(rgba, width, height, [H, W], processRes = 504) {
  const s = processRes / Math.max(width, height);
  const w1 = Math.max(1, pyRound(width * s)), h1 = Math.max(1, pyRound(height * s));
  const step1 = w1 === width && h1 === height ? rgba : areaResizeRGBA(rgba, width, height, w1, h1);
  return w1 === W && h1 === H ? step1 : areaResizeRGBA(step1, w1, h1, W, H);
}

// ---------------- YOLOv8-seg ----------------
function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return u > 0 ? inter / u : 0;
}
/** YOLOv8/11-seg instances from raw outputs. out0: Float32Array [1, 4+nc+nm, A]; protos: [1, nm, ph, pw].
 * Returns {instances:[{cls, score, box:[x1,y1,x2,y2], crop:{x0,y0,w,h,data}, area}], candidates} in the
 * coordinates of the image that was letterboxed (a whole frame, or one tile). Class-aware NMS as Ultralytics. */
export function yoloSegInstances({out0, dims0, protos, dimsP, classes, width, height, box: lb,
  conf = 0.25, iouThreshold = 0.7, maxDet = 300}) {
  const [, C, A] = dims0, nc = classes.length, nm = C - 4 - nc, [, pm, ph, pw] = dimsP;
  if (nm !== pm || nm < 1) throw Error(`YOLO-seg output channels ${C} do not match ${nc} classes + ${pm} mask coefficients`);
  const cand = [];
  for (let a = 0; a < A; a++) {
    let best = -1, score = conf;
    for (let c = 0; c < nc; c++) { const s = out0[(4 + c) * A + a]; if (s > score) { score = s; best = c; } }
    if (best < 0) continue;
    const cx = out0[a], cy = out0[A + a], w = out0[2 * A + a], h = out0[3 * A + a];
    cand.push({a, cls: best, score, xyxy: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]});
  }
  cand.sort((p, q) => q.score - p.score);
  const kept = [];
  for (const c of cand) {
    if (kept.length >= maxDet) break;
    if (kept.some(k => k.cls === c.cls && iou(k.xyxy, c.xyxy) > iouThreshold)) continue;
    kept.push(c);
  }
  const instances = [];
  const toNative = (x, y) => [(x - lb.left) / lb.r, (y - lb.top) / lb.r];
  for (const k of kept) {
    const [ix1, iy1] = toNative(k.xyxy[0], k.xyxy[1]), [ix2, iy2] = toNative(k.xyxy[2], k.xyxy[3]);
    const x1 = Math.max(0, Math.min(width, ix1)), y1 = Math.max(0, Math.min(height, iy1)), x2 = Math.max(0, Math.min(width, ix2)), y2 = Math.max(0, Math.min(height, iy2));
    const coef = new Float32Array(nm); for (let m = 0; m < nm; m++) coef[m] = out0[(4 + nc + m) * A + k.a];
    // Retina mask: proto combination sampled bilinearly at each native pixel centre inside the box.
    const bx0 = Math.floor(x1), by0 = Math.floor(y1), bx1 = Math.min(width - 1, Math.ceil(x2) - 1), by1 = Math.min(height - 1, Math.ceil(y2) - 1);
    const bw = Math.max(0, bx1 - bx0 + 1), bh = Math.max(0, by1 - by0 + 1), data = new Uint8Array(bw * bh);
    const pScale = pw / lb.W; // proto px per letterbox px (same on both axes)
    let area = 0;
    for (let y = by0; y <= by1; y++) {
      const ly = ((y + 0.5) * lb.r + lb.top) * pScale - 0.5, py0 = Math.max(0, Math.min(ph - 1, Math.floor(ly))), py1 = Math.min(ph - 1, py0 + 1), ty = Math.max(0, Math.min(1, ly - py0));
      for (let x = bx0; x <= bx1; x++) {
        // Ultralytics crop_mask compares integer pixel indices with the box (r >= x1 & r < x2).
        if (x < x1 || x >= x2 || y < y1 || y >= y2) continue;
        const lx = ((x + 0.5) * lb.r + lb.left) * pScale - 0.5, px0 = Math.max(0, Math.min(pw - 1, Math.floor(lx))), px1 = Math.min(pw - 1, px0 + 1), tx = Math.max(0, Math.min(1, lx - px0));
        let v = 0;
        for (let m = 0; m < nm; m++) {
          const base = m * ph * pw, p00 = protos[base + py0 * pw + px0], p01 = protos[base + py0 * pw + px1], p10 = protos[base + py1 * pw + px0], p11 = protos[base + py1 * pw + px1];
          v += coef[m] * ((p00 * (1 - tx) + p01 * tx) * (1 - ty) + (p10 * (1 - tx) + p11 * tx) * ty);
        }
        if (v > 0) { data[(y - by0) * bw + x - bx0] = 1; area++; } // sigmoid(v) > 0.5
      }
    }
    instances.push({cls: k.cls, score: k.score, box: [x1, y1, x2, y2], crop: {x0: bx0, y0: by0, w: bw, h: bh, data}, area});
  }
  return {instances, candidates: cand.length};
}
/** Float bilinear resize (align_corners=False, no antialias) of RGBA8 straight into normalised NCHW float32,
 * as torchvision F.resize(float tensor, antialias=False) + F.normalize — RF-DETR's predict() preprocessing. */
export function bilinearChwFloat(src, sw, sh, dw, dh, {mean, std}) {
  const n = dw * dh, out = new Float32Array(3 * n);
  for (let y = 0; y < dh; y++) {
    const fy = Math.max(0, (y + 0.5) * sh / dh - 0.5), y0 = Math.min(sh - 1, Math.floor(fy)), y1 = Math.min(sh - 1, y0 + 1), ty = fy - y0;
    for (let x = 0; x < dw; x++) {
      const fx = Math.max(0, (x + 0.5) * sw / dw - 0.5), x0 = Math.min(sw - 1, Math.floor(fx)), x1 = Math.min(sw - 1, x0 + 1), tx = fx - x0;
      for (let c = 0; c < 3; c++) {
        const v = ((src[(y0 * sw + x0) * 4 + c] * (1 - tx) + src[(y0 * sw + x1) * 4 + c] * tx) * (1 - ty) + (src[(y1 * sw + x0) * 4 + c] * (1 - tx) + src[(y1 * sw + x1) * 4 + c] * tx) * ty) / 255;
        out[c * n + y * dw + x] = (v - mean[c]) / std[c];
      }
    }
  }
  return out;
}
/** RF-DETR (segmentation) outputs -> instances, mirroring rfdetr PostProcess + the Studio adapter:
 * sigmoid over [Q, C+1] logits, top num_select (query, class) pairs (stable, descending), keep score > conf,
 * drop the no-object slot (class == C), cxcywh boxes scaled to the image and clamped, mask logits bilinearly
 * upsampled to the image (align_corners=False) and thresholded at 0 (whole-image masks, not box-cropped). */
export function rfdetrInstances({dets, logits, dimsL, masks, dimsM, classes, width, height, conf = 0.25, numSelect = 300}) {
  const [, Q, CL] = dimsL, [, , mh, mw] = dimsM, C = classes.length;
  const flat = new Float32Array(Q * CL); for (let i = 0; i < flat.length; i++) flat[i] = 1 / (1 + Math.exp(-logits[i]));
  const order = Array.from(flat.keys()).sort((a, b) => flat[b] - flat[a] || a - b).slice(0, Math.min(numSelect, flat.length));
  const instances = []; let selected = 0;
  for (const idx of order) {
    const score = flat[idx]; if (!(score > conf)) break;
    selected++;
    const q = Math.floor(idx / CL), cls = idx % CL; if (cls >= C) continue; // no-object slot
    const cx = dets[q * 4], cy = dets[q * 4 + 1], bw = dets[q * 4 + 2], bh = dets[q * 4 + 3];
    const box = [Math.min(width, Math.max(0, (cx - bw / 2) * width)), Math.min(height, Math.max(0, (cy - bh / 2) * height)), Math.min(width, Math.max(0, (cx + bw / 2) * width)), Math.min(height, Math.max(0, (cy + bh / 2) * height))];
    const plane = q * mh * mw, full = new Uint8Array(width * height), sx = mw / width, sy = mh / height;
    let minX = width, minY = height, maxX = -1, maxY = -1, area = 0;
    for (let y = 0; y < height; y++) {
      const fy = Math.max(0, (y + 0.5) * sy - 0.5), y0 = Math.min(mh - 1, Math.floor(fy)), y1 = Math.min(mh - 1, y0 + 1), ty = fy - y0;
      for (let x = 0; x < width; x++) {
        const fx = Math.max(0, (x + 0.5) * sx - 0.5), x0 = Math.min(mw - 1, Math.floor(fx)), x1 = Math.min(mw - 1, x0 + 1), tx = fx - x0;
        const v = (masks[plane + y0 * mw + x0] * (1 - tx) + masks[plane + y0 * mw + x1] * tx) * (1 - ty) + (masks[plane + y1 * mw + x0] * (1 - tx) + masks[plane + y1 * mw + x1] * tx) * ty;
        if (v > 0) { full[y * width + x] = 1; area++; if (x < minX) minX = x; if (x > maxX) maxX = x; if (y < minY) minY = y; if (y > maxY) maxY = y; }
      }
    }
    let crop = {x0: 0, y0: 0, w: 0, h: 0, data: new Uint8Array(0)};
    if (area) { const w = maxX - minX + 1, h = maxY - minY + 1, data = new Uint8Array(w * h); for (let y = 0; y < h; y++) data.set(full.subarray((minY + y) * width + minX, (minY + y) * width + minX + w), y * w); crop = {x0: minX, y0: minY, w, h, data}; }
    instances.push({cls, score, box, crop, area});
  }
  return {instances, candidates: selected};
}
/** Shift instances from tile coordinates into the full frame. */
export function offsetInstances(instances, dx, dy) {
  return instances.map(i => ({...i, box: [i.box[0] + dx, i.box[1] + dy, i.box[2] + dx, i.box[3] + dy], crop: {...i.crop, x0: i.crop.x0 + dx, y0: i.crop.y0 + dy}}));
}
/** Instances -> model-node/v1 prediction rows + full-frame labels/mask rasters (highest score wins a pixel). */
export function composeInstances(instances, {width, height, classes, polygon = true}) {
  const labels = new Uint8Array(width * height).fill(255), mask = new Uint8Array(width * height), best = new Float32Array(width * height);
  const predictions = [];
  for (const k of instances) {
    const {x0, y0, w, h, data} = k.crop;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      if (!data[y * w + x]) continue;
      const gx = x0 + x, gy = y0 + y; if (gx < 0 || gy < 0 || gx >= width || gy >= height) continue;
      const i = gy * width + gx; if (k.score > best[i] || labels[i] === 255) { labels[i] = k.cls; best[i] = k.score; }
    }
    const [x1, y1, x2, y2] = k.box;
    const row = {name: classes[k.cls], class: k.cls, confidence: Math.round(k.score * 1e8) / 1e8,
      box: {x1: +x1.toFixed(3), y1: +y1.toFixed(3), x2: +x2.toFixed(3), y2: +y2.toFixed(3)}, maskPixels: k.area};
    if (k.tile) row.tile = k.tile;
    if (polygon && k.area) {
      const pts = simplifyPolygon(traceContour(largestComponent(k.crop)), 0.75);
      if (pts.length >= 3) row.segments = {x: pts.map(p => +p[0].toFixed(2)), y: pts.map(p => +p[1].toFixed(2))};
    }
    predictions.push(row);
  }
  for (let i = 0; i < mask.length; i++) if (labels[i] !== 255) mask[i] = Math.max(1, Math.round(best[i] * 255));
  return {predictions, labels, mask};
}
/** Whole-frame decode (no tiling): instances + composition in one call. */
export function decodeYoloSeg(args) {
  const {instances, candidates} = yoloSegInstances(args);
  return {...composeInstances(instances, {width: args.width, height: args.height, classes: args.classes, polygon: args.polygon ?? true}), candidates, instances};
}
/** Keep only the largest 8-connected component of a crop mask (the polygon the annotation node rasterises). */
export function largestComponent(m) {
  const {w, h, data} = m, seen = new Uint8Array(w * h), stack = [];
  let bestPixels = null;
  for (let s = 0; s < w * h; s++) {
    if (!data[s] || seen[s]) continue;
    const pix = []; seen[s] = 1; stack.push(s);
    while (stack.length) {
      const p = stack.pop(), x = p % w, y = (p - x) / w; pix.push(p);
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy; if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
        const q = ny * w + nx; if (data[q] && !seen[q]) { seen[q] = 1; stack.push(q); }
      }
    }
    if (!bestPixels || pix.length > bestPixels.length) bestPixels = pix;
  }
  const out = new Uint8Array(w * h); if (bestPixels) for (const p of bestPixels) out[p] = 1;
  return {...m, data: out};
}

// ---------------- SegFormer ----------------
/** Bilinear-upsample logits [1,C,lh,lw] to width×height (align_corners=False) and softmax.
 * Returns Float32Array C planes of width*height probabilities. */
export function segformerProbs({logits, dims, width, height}) {
  const [, C, lh, lw] = dims, n = width * height, probs = new Float32Array(C * n), v = new Float32Array(C);
  const sx = lw / width, sy = lh / height, plane = lh * lw;
  for (let y = 0; y < height; y++) {
    const fy = Math.max(0, (y + 0.5) * sy - 0.5), y0 = Math.min(lh - 1, Math.floor(fy)), y1 = Math.min(lh - 1, y0 + 1), ty = fy - y0;
    for (let x = 0; x < width; x++) {
      const fx = Math.max(0, (x + 0.5) * sx - 0.5), x0 = Math.min(lw - 1, Math.floor(fx)), x1 = Math.min(lw - 1, x0 + 1), tx = fx - x0;
      let mx = -Infinity;
      for (let c = 0; c < C; c++) {
        const b = c * plane, l = (logits[b + y0 * lw + x0] * (1 - tx) + logits[b + y0 * lw + x1] * tx) * (1 - ty) + (logits[b + y1 * lw + x0] * (1 - tx) + logits[b + y1 * lw + x1] * tx) * ty;
        v[c] = l; if (l > mx) mx = l;
      }
      let sum = 0; for (let c = 0; c < C; c++) { v[c] = Math.exp(v[c] - mx); sum += v[c]; }
      const i = y * width + x; for (let c = 0; c < C; c++) probs[c * n + i] = v[c] / sum;
    }
  }
  return probs;
}
/** Probabilities -> labels (argmax, kept below threshold) + confidence (uint8 round(p*255), 0 below conf) + stats,
 * the same semantics as segmentation_runtime.postprocess_logits. */
export function labelsFromProbs(probs, {width, height, classes, conf = 0.25, perClassConf = null}) {
  const C = classes.length, n = width * height;
  // Per-class gates (tiling.perClassConf, by class name) replace `conf` for the named classes; labels are never erased.
  const gate = classes.map(name => (perClassConf && Number.isFinite(perClassConf[name]) ? perClassConf[name] : conf));
  if (probs.length !== C * n) throw Error(`SegFormer probabilities have ${probs.length / n} planes, expected ${C}`);
  const labels = new Uint8Array(n), confidence = new Uint8Array(n), accepted = new Float64Array(C), predicted = new Float64Array(C);
  let cmin = 1, cmax = 0, csum = 0;
  for (let i = 0; i < n; i++) {
    let arg = 0, p = probs[i];
    for (let c = 1; c < C; c++) { const q = probs[c * n + i]; if (q > p) { p = q; arg = c; } }
    labels[i] = arg; predicted[arg]++;
    if (p >= gate[arg]) { confidence[i] = Math.max(1, Math.round(p * 255)); accepted[arg]++; }
    if (p < cmin) cmin = p; if (p > cmax) cmax = p; csum += p;
  }
  const byClass = {};
  classes.forEach((name, i) => { byClass[i] = {classId: i, name, pixels: accepted[i], fraction: accepted[i] / n, predictedPixels: predicted[i], predictedFraction: predicted[i] / n}; });
  return {labels, confidence, stats: {byClass, pixelFraction: accepted.reduce((a, b) => a + b, 0) / n, confidence: {min: cmin, max: cmax, mean: csum / n}, segmentationType: 'semantic'}};
}
/** Whole-frame SegFormer post (no tiling). */
export function segformerPost({logits, dims, width, height, classes, conf = 0.25}) {
  if (dims[1] !== classes.length) throw Error(`SegFormer logits have ${dims[1]} channels, expected ${classes.length}`);
  return labelsFromProbs(segformerProbs({logits, dims, width, height}), {width, height, classes, conf});
}

/** One model-node/v1 JSON frame (instance models). Semantic models return rasters beside the JSON. */
export function modelNodeFrame({key, width, height, task = 'segment', classes, predictions, report}) {
  return {schema: MODEL_NODE_SCHEMA, key, width, height, task, classes, predictions, report};
}
