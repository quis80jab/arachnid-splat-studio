// Per-source image rotation (0/90/180/270, CLOCKWISE, applied to correct the recording for display
// and back-projection). Pure raster / intrinsics helpers + a tiny per-capture registry (browser).
//
// Rotating an image by 90° CW maps pixel (u,v) of a W×H frame to (H-1-v, u) of an H×W frame. The
// same pinhole camera then has fx'=fy, fy'=fx, cx'=H-1-cy, cy'=cx — so depth back-projected through
// the rotated raster + rotated intrinsics is the original cloud rolled about the optical axis
// (X'=-Y, Y'=X, Z'=Z), never skewed. 180° and 270° follow the same rule.
export const ROTATIONS = Object.freeze([0, 90, 180, 270]);
export function normalizeRotation(deg) {
  const d = Number(deg);
  if (!Number.isFinite(d) || d % 90 !== 0) throw Error('Rotation must be 0, 90, 180 or 270 degrees');
  return ((d % 360) + 360) % 360;
}
/** Pixel (u,v) of a w×h frame → its position after a clockwise rotation. */
export function rotatePixel(u, v, w, h, deg) {
  switch (normalizeRotation(deg)) {
    case 90: return [h - 1 - v, u];
    case 180: return [w - 1 - u, h - 1 - v];
    case 270: return [v, w - 1 - u];
    default: return [u, v];
  }
}
export function rotateIntrinsics(intr, deg) {
  const r = normalizeRotation(deg), {width: W, height: H, fx, fy, cx, cy} = intr;
  if (!r) return {...intr};
  if (r === 180) return {...intr, cx: W - 1 - cx, cy: H - 1 - cy};
  if (r === 90) return {...intr, width: H, height: W, fx: fy, fy: fx, cx: H - 1 - cy, cy: cx};
  return {...intr, width: H, height: W, fx: fy, fy: fx, cx: cy, cy: W - 1 - cx};
}
/** Rotate a packed raster (`bpp` bytes per pixel, tightly packed rows) clockwise. Same typed array type. */
export function rotateRaster(data, w, h, bpp, deg) {
  const r = normalizeRotation(deg);
  if (!r) return {data, width: w, height: h};
  const out = new data.constructor(data.length), W = r === 180 ? w : h, Hh = r === 180 ? h : w;
  for (let v = 0; v < h; v++) for (let u = 0; u < w; u++) {
    const [u2, v2] = rotatePixel(u, v, w, h, r), src = (v * w + u) * bpp, dst = (v2 * W + u2) * bpp;
    for (let k = 0; k < bpp; k++) out[dst + k] = data[src + k];
  }
  return {data: out, width: W, height: Hh};
}
/** Camera-frame vector rolled the way rotateIntrinsics re-labels axes (for tests / pose display). */
export function rotateCameraPoint([X, Y, Z], deg) {
  switch (normalizeRotation(deg)) {
    case 90: return [-Y, X, Z];
    case 180: return [-X, -Y, Z];
    case 270: return [Y, -X, Z];
    default: return [X, Y, Z];
  }
}

/** Best-effort detection. Explicit orientation metadata wins; otherwise an image whose W×H is the
 *  camera_info H×W was stored in the other orientation (direction unknown → 90 CW, flagged). Returns
 *  {deg, source:'metadata'|'aspect'|'none', reason}. */
export function detectRotation({imageWidth, imageHeight, info, metadata} = {}) {
  const meta = metadata && typeof metadata === 'object' ? metadata : {};
  for (const key of ['display_rotation', 'rotation', 'orientation', 'image_rotation']) {
    const raw = meta[key];
    if (raw == null) continue;
    const text = String(raw).toLowerCase();
    if (/portrait.*upside|upside/.test(text)) return {deg: 270, source: 'metadata', reason: `${key}=${raw}`};
    if (/portrait/.test(text)) return {deg: 90, source: 'metadata', reason: `${key}=${raw}`};
    if (/landscape/.test(text)) return {deg: /left/.test(text) ? 180 : 0, source: 'metadata', reason: `${key}=${raw}`};
    const n = Number(raw);
    if (Number.isFinite(n) && n % 90 === 0) return {deg: normalizeRotation(n), source: 'metadata', reason: `${key}=${raw}`};
  }
  if (info && Number.isInteger(info.width) && Number.isInteger(info.height) && imageWidth && imageHeight && info.width !== info.height &&
      imageWidth === info.height && imageHeight === info.width)
    return {deg: 90, source: 'aspect', reason: `image ${imageWidth}×${imageHeight} is camera_info ${info.width}×${info.height} transposed (portrait capture; direction assumed, override if wrong)`};
  return {deg: 0, source: 'none', reason: imageWidth && info?.width ? `image ${imageWidth}×${imageHeight} matches camera_info ${info.width}×${info.height}; no orientation metadata` : 'no orientation metadata'};
}

// ---- per-capture registry (Studio source details override; read by transport, thumbnails, SLAM) ----
const KEY = 'studio-source-rotation-v1', memory = new Map();
function load() { try { return JSON.parse(globalThis.localStorage?.getItem(KEY) || '{}') || {}; } catch { return Object.fromEntries(memory); } }
const detected = new Map();
/** Effective rotation: the user's override, else the auto-detected value, else null (= 0). */
export function getSourceRotation(captureId) {
  if (!captureId) return null;
  const v = load()[captureId] ?? memory.get(captureId) ?? detected.get(captureId)?.deg;
  return v == null ? null : normalizeRotation(v);
}
export function getRotationInfo(captureId) {
  const o = load()[captureId] ?? memory.get(captureId);
  return {override: o == null ? null : normalizeRotation(o), detected: detected.get(captureId) || null, effective: getSourceRotation(captureId) ?? 0};
}
/** Record an auto-detection result (memory only; the override always wins). */
export function setDetectedRotation(captureId, result) {
  if (!captureId || !result) return;
  const prev = detected.get(captureId)?.deg;detected.set(captureId, {...result, deg: normalizeRotation(result.deg || 0)});
  if (prev !== detected.get(captureId).deg) globalThis.document?.dispatchEvent(new CustomEvent('studio-source-rotation', {detail: {captureId, deg: getSourceRotation(captureId)}}));
}
/** deg null = clear the override (back to auto). Emits `studio-source-rotation` {captureId, deg}. */
export function setSourceRotation(captureId, deg) {
  if (!captureId) return;
  const all = load();
  if (deg == null) { delete all[captureId]; memory.delete(captureId); } else { all[captureId] = normalizeRotation(deg); memory.set(captureId, all[captureId]); }
  try { globalThis.localStorage?.setItem(KEY, JSON.stringify(all)); } catch {}
  globalThis.document?.dispatchEvent(new CustomEvent('studio-source-rotation', {detail: {captureId, deg: deg == null ? null : normalizeRotation(deg)}}));
}

/** The viewer back-projects in the Three.js camera convention (x right, y UP, z BACK). A raster rotated
 *  `deg` clockwise rolls that camera by −deg about its z axis; composing a recorded camera→world pose
 *  with this quaternion (q ⊗ unroll) keeps every world point exactly where it was, so rotating a
 *  source for display never moves the map. [x,y,z,w]. */
export function cameraUnrollQuat(deg) {
  const h = normalizeRotation(deg) * Math.PI / 360;
  return [0, 0, Math.sin(h), Math.cos(h)];
}
