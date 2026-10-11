// Metric scale for an unscaled (COLMAP) pose track from METRIC depth. Pure (browser + node:test).
//
// COLMAP recovers camera rotations exactly but translations only up to one global scale. With metric
// depth (sensor or Depth Enhance), the right scale is the one at which two frames' back-projected
// clouds land on top of each other in the world frame: for a candidate scale s every camera-frame
// point maps to R·p + s·t, and the score is the fraction of frame B's points that fall in a voxel
// occupied by frame A. A coarse log-spaced search is refined locally around the best candidate.
// Rotation-only motion (no baseline) carries no scale information and is refused.

function rotate(q, p) {
  const [x, y, z, w] = q, [vx, vy, vz] = p;
  const tx = 2 * (y * vz - z * vy), ty = 2 * (z * vx - x * vz), tz = 2 * (x * vy - y * vx);
  return [vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx)];
}
const key = (p, v) => `${Math.floor(p[0] / v)},${Math.floor(p[1] / v)},${Math.floor(p[2] / v)}`;
/** frame: {q:[x,y,z,w], t:[x,y,z] (unscaled), points:[[x,y,z],…] camera frame, metres} */
export function overlapScore(a, b, s, voxel = .05) {
  const occupied = new Set();
  for (const p of a.points) { const r = rotate(a.q, p); occupied.add(key([r[0] + s * a.t[0], r[1] + s * a.t[1], r[2] + s * a.t[2]], voxel)); }
  let hit = 0;
  for (const p of b.points) { const r = rotate(b.q, p); if (occupied.has(key([r[0] + s * b.t[0], r[1] + s * b.t[1], r[2] + s * b.t[2]], voxel))) hit++; }
  return b.points.length ? hit / b.points.length : 0;
}
/** pairs: [[frameA, frameB], …]. Returns {scale, score, baselineUnits, scoreAtZero, reason?}. */
export function estimateScaleFromDepth(pairs, {voxel = .05, min = 1e-3, max = 1e3, steps = 48} = {}) {
  const usable = (pairs || []).filter(([a, b]) => a?.points?.length && b?.points?.length && Math.hypot(a.t[0] - b.t[0], a.t[1] - b.t[1], a.t[2] - b.t[2]) > 0);
  if (!usable.length) return {scale: null, score: 0, reason: 'no frame pair with a COLMAP baseline and metric depth'};
  const score = s => usable.reduce((n, [a, b]) => n + overlapScore(a, b, s, voxel), 0) / usable.length;
  const lo = Math.log(min), hi = Math.log(max);
  let best = {s: null, v: -1};
  for (let i = 0; i <= steps; i++) { const s = Math.exp(lo + (hi - lo) * i / steps), v = score(s); if (v > best.v) best = {s, v}; }
  // Golden-section refinement in log space around the coarse optimum.
  let a = Math.log(best.s) - (hi - lo) / steps, b = Math.log(best.s) + (hi - lo) / steps;
  for (let k = 0; k < 24; k++) {
    const m1 = a + (b - a) * .382, m2 = a + (b - a) * .618, v1 = score(Math.exp(m1)), v2 = score(Math.exp(m2));
    if (v1 >= v2) { b = m2; if (v1 > best.v) best = {s: Math.exp(m1), v: v1}; } else { a = m1; if (v2 > best.v) best = {s: Math.exp(m2), v: v2}; }
  }
  const zero = score(0), baselineUnits = usable.reduce((n, [a, b]) => n + Math.hypot(a.t[0] - b.t[0], a.t[1] - b.t[1], a.t[2] - b.t[2]), 0) / usable.length;
  // The baseline must matter: if ignoring translation scores as well, the pairs carry no scale.
  if (best.v <= zero * 1.05 + .01) return {scale: null, score: best.v, scoreAtZero: zero, baselineUnits, reason: 'translation does not change the depth overlap (baseline too small for a metric scale)'};
  return {scale: best.s, score: best.v, scoreAtZero: zero, baselineUnits};
}
