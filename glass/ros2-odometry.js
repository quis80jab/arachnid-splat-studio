// Pure pose maths for ROS 2 odometry tracks (cuVSLAM and friends) — shared by the server
// (ros2-recording.mjs) and the browser. No I/O.
//
// Conventions handled:
//   'flu'     ROS body / REP-103: x forward, y left, z up (base_link, *_camera link frames)
//   'optical' REP-103 optical / OpenCV: x right, y down, z forward (*_optical_frame)
//   'arkit'   ARKit / Three.js camera: x right, y up, z back — what Studio's SLAM viewer 'vio'
//             feeds and the drift tools' convention:'arkit' expect (camera→world)
// A pose is camera→world: p_world = R·p_cam + t, quaternion [x, y, z, w].

export function quatToMat([x, y, z, w]) {
  const n = Math.hypot(x, y, z, w) || 1; x /= n; y /= n; z /= n; w /= n;
  return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]];
}
export function matToQuat(R) {
  const t = R[0][0] + R[1][1] + R[2][2]; let x, y, z, w;
  if (t > 0) { const s = Math.sqrt(t + 1) * 2; w = s / 4; x = (R[2][1] - R[1][2]) / s; y = (R[0][2] - R[2][0]) / s; z = (R[1][0] - R[0][1]) / s; }
  else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) { const s = Math.sqrt(1 + R[0][0] - R[1][1] - R[2][2]) * 2; w = (R[2][1] - R[1][2]) / s; x = s / 4; y = (R[0][1] + R[1][0]) / s; z = (R[0][2] + R[2][0]) / s; }
  else if (R[1][1] > R[2][2]) { const s = Math.sqrt(1 + R[1][1] - R[0][0] - R[2][2]) * 2; w = (R[0][2] - R[2][0]) / s; x = (R[0][1] + R[1][0]) / s; y = s / 4; z = (R[1][2] + R[2][1]) / s; }
  else { const s = Math.sqrt(1 + R[2][2] - R[0][0] - R[1][1]) * 2; w = (R[1][0] - R[0][1]) / s; x = (R[0][2] + R[2][0]) / s; y = (R[1][2] + R[2][1]) / s; z = s / 4; }
  const n = Math.hypot(x, y, z, w), sg = w < 0 ? -1 : 1;
  return [x / n * sg, y / n * sg, z / n * sg, w / n * sg];
}
export const matMul = (A, B) => A.map((r, i) => [0, 1, 2].map(j => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));
export const matVec = (A, v) => A.map(r => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
export const transpose = A => [0, 1, 2].map(i => [0, 1, 2].map(j => A[j][i]));

// Change-of-basis matrices: columns = the named camera's axes expressed in FLU coordinates, so
// v_flu = M · v_named.
export const OPTICAL_IN_FLU = Object.freeze([[0, 0, 1], [-1, 0, 0], [0, -1, 0]]);   // x_opt=-y_flu, y_opt=-z_flu, z_opt=x_flu
export const ARKIT_IN_FLU = Object.freeze([[0, 0, -1], [-1, 0, 0], [0, 1, 0]]);     // x_ark=-y_flu, y_ark=z_flu, z_ark=-x_flu

/**
 * Convert a camera→world pose whose CAMERA axes are FLU (world = the odometry frame, also FLU)
 * into Studio's conventions.
 *   'optical': camera axes optical, world unchanged (FLU, z up)            R' = R·M_opt
 *   'arkit'  : camera axes ARKit, world re-expressed Y-up (x=-y, y=z, z=-x) R' = M_arkᵀ·R·M_ark, t' = M_arkᵀ·t
 * Optionally composes a fixed camera extrinsic first (R_ext/t_ext: target camera in the odometry
 * child frame, FLU), e.g. a colour camera offset when /tf provides one.
 */
export function convertFluPose({translation, rotation}, to = 'arkit', {extrinsic = null} = {}) {
  let R = quatToMat(rotation), t = [...translation];
  if (extrinsic) { const Re = quatToMat(extrinsic.rotation); t = matVec(R, extrinsic.translation).map((v, i) => v + t[i]); R = matMul(R, Re); }
  if (to === 'flu') return {translation: t, rotation: matToQuat(R)};
  if (to === 'optical') return {translation: t, rotation: matToQuat(matMul(R, OPTICAL_IN_FLU))};
  if (to === 'arkit') { const W = transpose(ARKIT_IN_FLU); return {translation: matVec(W, t), rotation: matToQuat(matMul(matMul(W, R), ARKIT_IN_FLU))}; }
  throw Error(`Unknown pose convention ${to}`);
}

/**
 * Decide the odometry CHILD-frame axes from gravity: for each pose, rotate the time-matched IMU
 * specific force (measured in the IMU's own frame, e.g. d455_imu_optical_frame) into the world
 * frame under each hypothesis. The right hypothesis gives a constant world-frame vector (the
 * odometry world is fixed); the wrong one spins with the camera. Returns per-hypothesis spread
 * (m/s², RMS deviation from the mean) and the winner.
 *   samples: [{q:[x,y,z,w], accel:[x,y,z]}]; imuFrame: 'optical' | 'flu'
 */
export function gravityConventionTest(samples, {imuFrame = 'optical'} = {}) {
  const imuToFlu = imuFrame === 'optical' ? a => matVec(OPTICAL_IN_FLU, a) : a => a;
  const hyp = {flu: s => matVec(quatToMat(s.q), imuToFlu(s.accel)), optical: s => matVec(quatToMat(s.q), matVec(transpose(OPTICAL_IN_FLU), imuToFlu(s.accel)))};
  const out = {};
  for (const [name, f] of Object.entries(hyp)) {
    const v = samples.map(f), n = v.length || 1;
    const m = [0, 1, 2].map(j => v.reduce((s, x) => s + x[j], 0) / n);
    const spread = Math.sqrt(v.reduce((s, x) => s + (x[0] - m[0]) ** 2 + (x[1] - m[1]) ** 2 + (x[2] - m[2]) ** 2, 0) / n);
    out[name] = {spread, meanWorldAccel: m};
  }
  const winner = out.flu.spread <= out.optical.spread ? 'flu' : 'optical', loser = winner === 'flu' ? 'optical' : 'flu';
  const g = out[winner].meanWorldAccel, gn = Math.hypot(...g) || 1;
  // Up axis of the odometry world in the winner hypothesis, and its tilt from that axis.
  const upAxis = winner === 'flu' ? 2 : 1, upSign = winner === 'flu' ? 1 : -1;
  const tiltDeg = Math.acos(Math.max(-1, Math.min(1, upSign * g[upAxis] / gn))) * 180 / Math.PI;
  return {...out, winner, decisive: out[loser].spread > 4 * out[winner].spread, samples: samples.length, worldTiltDeg: tiltDeg};
}

/** Horn absolute orientation: dst ≈ s·R·src + t (scale fixed to 1 when withScale is false). */
export function alignTracks(src, dst, {withScale = true} = {}) {
  const n = src.length; if (n < 3 || dst.length !== n) throw Error('Alignment needs ≥ 3 matched positions');
  const mean = pts => pts.reduce((m, p) => [m[0] + p[0] / n, m[1] + p[1] / n, m[2] + p[2] / n], [0, 0, 0]);
  const ms = mean(src), md = mean(dst), S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]; let varS = 0;
  for (let k = 0; k < n; k++) {
    const a = [0, 1, 2].map(i => src[k][i] - ms[i]), b = [0, 1, 2].map(i => dst[k][i] - md[i]);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) S[i][j] += a[i] * b[j];
    varS += a[0] ** 2 + a[1] ** 2 + a[2] ** 2;
  }
  const [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = S;
  const N = [[xx + yy + zz, yz - zy, zx - xz, xy - yx], [yz - zy, xx - yy - zz, xy + yx, zx + xz],
    [zx - xz, xy + yx, -xx + yy - zz, yz + zy], [xy - yx, zx + xz, yz + zy, -xx - yy + zz]];
  const e = jacobiMaxEigenvector(N), q = [e[1], e[2], e[3], e[0]], R = quatToMat(q);
  let num = 0; for (let k = 0; k < n; k++) { const a = matVec(R, [0, 1, 2].map(i => src[k][i] - ms[i])); num += a[0] * (dst[k][0] - md[0]) + a[1] * (dst[k][1] - md[1]) + a[2] * (dst[k][2] - md[2]); }
  const s = withScale ? (varS > 1e-12 ? num / varS : 1) : 1;
  const t = matVec(R, ms).map((v, i) => md[i] - s * v);
  let se = 0; const residuals = [];
  for (let k = 0; k < n; k++) { const p = matVec(R, src[k]).map((v, i) => s * v + t[i]); const d = Math.hypot(p[0] - dst[k][0], p[1] - dst[k][1], p[2] - dst[k][2]); residuals.push(d); se += d * d; }
  return {scale: s, rotation: q, translation: t, rmse: Math.sqrt(se / n), maxError: Math.max(...residuals), pairs: n};
}
function jacobiMaxEigenvector(A) {
  const n = A.length, a = A.map(r => r.slice()), V = A.map((_, i) => A.map((__, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 80; sweep++) {
    let off = 0; for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] ** 2;
    if (off < 1e-24) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(a[p][q]) < 1e-30) continue;
      const th = (a[q][q] - a[p][p]) / (2 * a[p][q]), t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) { const x = a[k][p], y = a[k][q]; a[k][p] = c * x - s * y; a[k][q] = s * x + c * y; }
      for (let k = 0; k < n; k++) { const x = a[p][k], y = a[q][k]; a[p][k] = c * x - s * y; a[q][k] = s * x + c * y; }
      for (let k = 0; k < n; k++) { const x = V[k][p], y = V[k][q]; V[k][p] = c * x - s * y; V[k][q] = s * x + c * y; }
    }
  }
  let best = 0; for (let i = 1; i < n; i++) if (a[i][i] > a[best][best]) best = i;
  return V.map(r => r[best]);
}

/** Track statistics: path length, net displacement and the end-to-start gap. poses: [{t, p:[x,y,z]}] */
export function trackStats(poses) {
  let length = 0;
  for (let i = 1; i < poses.length; i++) length += Math.hypot(...[0, 1, 2].map(k => poses[i].p[k] - poses[i - 1].p[k]));
  const a = poses[0]?.p, b = poses.at(-1)?.p;
  const gap = a && b ? Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) : null;
  const ext = [0, 1, 2].map(k => [Math.min(...poses.map(p => p.p[k])), Math.max(...poses.map(p => p.p[k]))]);
  return {poses: poses.length, lengthM: length, endToStartM: gap, endToStartPct: length > 0 && gap != null ? 100 * gap / length : null,
    durationSec: poses.length ? poses.at(-1).t - poses[0].t : 0, extentM: ext.map(([lo, hi]) => hi - lo)};
}

/** Pair two time-sorted tracks by nearest timestamp (≤ maxGapSec). Returns [[a,b], …] positions. */
export function pairByTime(a, b, {maxGapSec = 0.02, stride = 1} = {}) {
  const src = [], dst = [], times = []; let j = 0;
  for (let i = 0; i < a.length; i += stride) {
    const t = a[i].t;
    while (j + 1 < b.length && Math.abs(b[j + 1].t - t) <= Math.abs(b[j].t - t)) j++;
    if (b[j] && Math.abs(b[j].t - t) <= maxGapSec) { src.push(a[i].p); dst.push(b[j].p); times.push(t); }
  }
  return {src, dst, times};
}

/** Relative (drift-tolerant) error: displacement over windows of `deltaSec`, track rotated/scaled by
 *  the global alignment, compared with the reference displacement. Mean / RMS in metres. */
export function relativeErrors(src, dst, times, align, deltaSec) {
  const R = quatToMat(align.rotation), errs = []; let j = 0;
  for (let i = 0; i < times.length; i++) {
    while (j < times.length && times[j] < times[i] + deltaSec) j++;
    if (j >= times.length) break;
    const a = matVec(R, [0, 1, 2].map(k => src[j][k] - src[i][k])).map(v => v * align.scale), b = [0, 1, 2].map(k => dst[j][k] - dst[i][k]);
    errs.push(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]));
  }
  if (!errs.length) return null;
  return {deltaSec, windows: errs.length, meanM: errs.reduce((s, e) => s + e, 0) / errs.length, rmsM: Math.sqrt(errs.reduce((s, e) => s + e * e, 0) / errs.length)};
}

/** Pairwise SE3 + Sim3 comparison between named tracks and optional reference (e.g. GPS ENU). */
export function compareTracks(tracks, {reference = null, maxGapSec = 0.02, refMaxGapSec = 0.25, stride = 5} = {}) {
  const names = Object.keys(tracks), stats = Object.fromEntries(names.map(n => [n, trackStats(tracks[n])])), pairs = [];
  for (let i = 0; i < names.length; i++) for (let j = i + 1; j < names.length; j++) {
    const {src, dst} = pairByTime(tracks[names[i]], tracks[names[j]], {maxGapSec, stride});
    if (src.length < 3) { pairs.push({a: names[i], b: names[j], pairs: src.length, error: 'too few time-matched poses'}); continue; }
    const se3 = alignTracks(src, dst, {withScale: false}), sim3 = alignTracks(src, dst);
    pairs.push({a: names[i], b: names[j], pairs: src.length, se3RmseM: se3.rmse, se3MaxM: se3.maxError, sim3RmseM: sim3.rmse, sim3Scale: sim3.scale});
  }
  let vsReference = null;
  if (reference?.poses?.length) {
    vsReference = {label: reference.label, perTrack: {}};
    for (const n of names) {
      const {src, dst, times} = pairByTime(tracks[n], reference.poses, {maxGapSec: refMaxGapSec, stride});
      if (src.length < 3) { vsReference.perTrack[n] = {pairs: src.length, error: 'too few time-matched samples'}; continue; }
      const sim3 = alignTracks(src, dst), se3 = alignTracks(src, dst, {withScale: false});
      vsReference.perTrack[n] = {pairs: src.length, sim3RmseM: sim3.rmse, sim3Scale: sim3.scale, sim3MaxM: sim3.maxError, se3RmseM: se3.rmse,
        relative: [1, 10].map(d => relativeErrors(src, dst, times, sim3, d)).filter(Boolean)};
    }
    vsReference.referenceStats = trackStats(reference.poses);
  }
  return {stats, pairs, vsReference};
}

/** Does a recording have any depth image stream? channels: [{topic, schema}] */
export function recordingHasDepth(channels = []) {
  return channels.some(c => /DepthImage$/.test(c.schema || '') || (/depth/i.test(c.topic) && /(Image|CompressedImage)$/.test(String(c.schema || '').replace('/msg/', '/')) && !/camera_info/i.test(c.topic)));
}
/** The refusal every depth-based SLAM tool gives for a recording with poses but no depth. */
export function noDepthReason(name = 'This recording') {
  return `${name} has no depth topic, so depth-based SLAM tools (live map accumulation, Drift check / Refine / Optimise, Make metric dataset) cannot run. ` +
    'The cuVSLAM poses are still usable: they can drive a COLMAP-free splat dataset if depth is supplied (wire a depth recording, or Depth Anything → Depth Enhance), or seed a COLMAP run with known poses.';
}
