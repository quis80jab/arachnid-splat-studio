// Recorded pose tracks are not trusted blindly. Pure helpers (browser + node:test) used by the SLAM
// preview (slam-preview-data.js), the Studio page and the 2D pose map.
//
// A pose sample is dropped when it is null / NaN / non-finite, its quaternion is zero or far from
// unit length, or — in a track that otherwise moves — its translation is exactly (0,0,0) (the
// "null ARKit sample" a relay writes when tracking is lost). A track whose translation is zero (or
// spread < 1 mm) in EVERY sample carries no position at all (rotation-only / null track); it is
// reported invalid so callers fall back (IMU VIO, COLMAP) instead of stacking every frame at the
// origin. Short gaps (≤ maxGapMs) are interpolated (lerp + slerp); longer gaps stay empty.

const FIELDS = ['tx', 'ty', 'tz', 'qx', 'qy', 'qz', 'qw', 'timeMs'];
export function poseSampleProblem(p) {
  if (!p || typeof p !== 'object') return 'null sample';
  if (!FIELDS.every(k => Number.isFinite(p[k]))) return 'non-finite value';
  const n = Math.hypot(p.qx, p.qy, p.qz, p.qw);
  if (n < 1e-6) return 'zero quaternion';
  if (Math.abs(n - 1) > .02) return 'non-unit quaternion';
  return '';
}
const zeroT = p => p.tx === 0 && p.ty === 0 && p.tz === 0;

/** poses: [{tx,ty,tz,qx,qy,qz,qw,timeMs}|null]. Returns
 *  {valid, track (sorted, cleaned), total, kept, dropped:{reason:count}, rotationOnly, spanM, reason}. */
export function sanitizePoseTrack(poses, {minSpanM = 1e-3, minPoses = 2} = {}) {
  const list = Array.isArray(poses) ? poses : [], dropped = {};
  const drop = why => { dropped[why] = (dropped[why] || 0) + 1; };
  let clean = [];
  for (const p of list) { const why = poseSampleProblem(p); if (why) drop(why); else clean.push(p); }
  const moving = clean.filter(p => !zeroT(p));
  const rotationOnly = clean.length > 0 && moving.length === 0;
  // A zero translation inside an otherwise moving track is a null sample, not a return to the origin.
  if (moving.length && moving.length < clean.length) {
    clean = clean.filter(p => { if (zeroT(p)) { drop('zero translation (null sample)'); return false; } return true; });
  }
  clean.sort((a, b) => a.timeMs - b.timeMs);
  const dedup = [];
  for (const p of clean) { if (dedup.length && dedup.at(-1).timeMs === p.timeMs) { drop('duplicate clock'); continue; } dedup.push(p); }
  let spanM = 0;
  if (dedup.length) {
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    for (const p of dedup) [p.tx, p.ty, p.tz].forEach((v, k) => { if (v < min[k]) min[k] = v; if (v > max[k]) max[k] = v; });
    spanM = Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]);
  }
  const total = list.length, kept = dedup.length;
  let reason = '';
  if (!total) reason = 'the pose topic has no messages';
  else if (rotationOnly) reason = `translation is exactly zero in all ${kept} valid samples — a rotation-only / null pose track with no position`;
  else if (kept < minPoses) reason = `only ${kept} of ${total} pose samples are valid`;
  else if (spanM < minSpanM) reason = `the track never moves more than ${(spanM * 1000).toFixed(2)} mm — no usable position`;
  return {valid: !reason, track: reason ? [] : dedup, total, kept, dropped, rotationOnly, spanM, reason};
}

function slerp(a, b, t) {
  let [ax, ay, az, aw] = a, [bx, by, bz, bw] = b, dot = ax * bx + ay * by + az * bz + aw * bw;
  if (dot < 0) { bx = -bx; by = -by; bz = -bz; bw = -bw; dot = -dot; }
  if (dot > .9995) { const r = [ax + (bx - ax) * t, ay + (by - ay) * t, az + (bz - az) * t, aw + (bw - aw) * t], n = Math.hypot(...r); return r.map(v => v / n); }
  const th = Math.acos(dot), s = Math.sin(th), wa = Math.sin((1 - t) * th) / s, wb = Math.sin(t * th) / s;
  return [ax * wa + bx * wb, ay * wa + by * wb, az * wa + bz * wb, aw * wa + bw * wb];
}
/** Pose at `timeMs` from a sanitized, time-sorted track: an exact/near sample (≤ windowMs), else the
 *  interpolation of its two neighbours when they are ≤ maxGapMs apart, else null (never a guess). */
export function poseAt(track, timeMs, {windowMs = 150, maxGapMs = 500} = {}) {
  if (!Array.isArray(track) || !track.length || !Number.isFinite(timeMs)) return null;
  let lo = 0, hi = track.length - 1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (track[mid].timeMs < timeMs) lo = mid + 1; else hi = mid; }
  const b = track[lo], a = lo > 0 ? track[lo - 1] : null;
  const nearest = a && Math.abs(a.timeMs - timeMs) <= Math.abs(b.timeMs - timeMs) ? a : b;
  if (Math.abs(nearest.timeMs - timeMs) <= Math.min(windowMs, 20)) return nearest;
  if (a && b.timeMs >= timeMs && a.timeMs <= timeMs && b.timeMs - a.timeMs <= maxGapMs) {
    const t = (timeMs - a.timeMs) / Math.max(1e-9, b.timeMs - a.timeMs), q = slerp([a.qx, a.qy, a.qz, a.qw], [b.qx, b.qy, b.qz, b.qw], t);
    return {tx: a.tx + (b.tx - a.tx) * t, ty: a.ty + (b.ty - a.ty) * t, tz: a.tz + (b.tz - a.tz) * t, qx: q[0], qy: q[1], qz: q[2], qw: q[3], timeMs, interpolated: true};
  }
  return Math.abs(nearest.timeMs - timeMs) <= windowMs ? nearest : null;
}
/** One-line human summary for status bars. */
export function poseHealthLabel(h, topic = 'pose') {
  if (!h) return '';
  const drops = Object.entries(h.dropped || {}).map(([k, v]) => `${v} ${k}`).join(', ');
  return h.valid ? `${topic}: ${h.kept}/${h.total} valid poses${drops ? ` (dropped ${drops})` : ''} · span ${h.spanM.toFixed(2)} m`
    : `${topic}: no usable poses — ${h.reason}`;
}
