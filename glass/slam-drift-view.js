// Pure view helpers for the SLAM "Drift check" panel (browser + node:test). Reports come from
// tools/slam_drift_metric.py via slam-refine.mjs (compactReport): summary stats in metres/degrees.

export const DRIFT_POSE_MODES = Object.freeze([['icp', 'Refined (ICP)'], ['optimized', 'Optimised (loop closure)']]);
export const DRIFT_TOPICS = Object.freeze({icp: '/arachnid/pose_icp', optimized: '/arachnid/pose_optimized'});
export const DRIFT_LABELS = Object.freeze({icp: 'Refined (ICP)', optimized: 'Optimised (loop closure)'});

const cm = x => x?.n ? `${(x.median * 100).toFixed(1)} cm` : '—';
const deg = x => x?.n ? `${x.median.toFixed(2)}°` : '—';

/** The drift indicators shown for one report, in display order. value = median. */
export const DRIFT_METRICS = Object.freeze([
  {key: 'revisit', label: 'Revisit drift', m: 'revisitCorrectionM', d: 'revisitCorrectionDeg', hint: 'ICP correction between far-apart frames that see the same place'},
  {key: 'holdout', label: 'Held-out revisits', m: 'revisitHoldoutCorrectionM', d: 'revisitHoldoutCorrectionDeg', hint: 'revisit pairs the loop closure never uses'},
  {key: 'local', label: 'Frame-to-frame', m: 'localCorrectionM', d: 'localCorrectionDeg', hint: 'ICP correction between consecutive frames'},
  {key: 'residual', label: 'Local residual', m: 'localResidualM', hint: 'point-to-plane distance between consecutive frames as placed'},
  {key: 'imu', label: 'IMU rotation gap', degOnly: 'imuRevisitRotDeg', hint: 'revisit pairs: |track rotation angle − IMU rotation angle| (independent of depth/ICP; IMU = D455 Madgwick)'},
]);

export function loopText(loop) {
  if (!loop) return '—';
  if (loop.gapM != null) return `${(loop.gapM * 100).toFixed(1)} cm · ${loop.gapDeg.toFixed(2)}°${loop.verified ? '' : ' (unverified)'}`;
  if (loop.returnsToStart === false) return `no loop (ends ${loop.endToStartM.toFixed(2)} m from start)`;
  return '—';
}

/** [{label, value, detail?}] rows for one report. */
export function driftRows(r) {
  if (!r?.summary) return [];
  const s = r.summary;
  return [
    ...DRIFT_METRICS.filter(x => !x.degOnly || s[x.degOnly]?.n).map(x => ({key: x.key, label: x.label, value: x.degOnly ? deg(s[x.degOnly]) : x.d ? `${cm(s[x.m])} · ${deg(s[x.d])}` : cm(s[x.m]), hint: x.hint,
      detail: x.key === 'revisit' ? `${s.revisitVerified}/${s.revisitCandidates} revisits verified` : x.key === 'local' ? `${s.localVerified}/${s.localPairs} pairs verified` : x.key === 'holdout' ? `${s[x.m]?.n || 0} pairs` : ''})),
    {key: 'loop', label: 'Loop gap', value: loopText(r.loop), detail: r.loop ? `path ${r.loop.pathLengthM.toFixed(2)} m` : ''},
  ];
}

/** Before/after table: columns = [{title, report}], rows = metric medians (cm / °) per column, with
 *  the change vs the first column. Missing columns render as '—'. */
export function compareTable(columns) {
  const cols = (columns || []).filter(c => c?.report?.summary);
  const rows = DRIFT_METRICS.filter(x => !x.degOnly || cols.some(c => c.report.summary[x.degOnly]?.n)).map(x => ({label: x.label, cells: cols.map((c, i) => {
    const key = x.degOnly || x.m, v = c.report.summary[key], d = x.d ? c.report.summary[x.d] : null, base = cols[0].report.summary[key];
    const change = i && v?.n && base?.n && base.median > 0 ? (v.median - base.median) / base.median : null;
    return {text: x.degOnly ? deg(v) : cm(v), sub: x.d ? deg(d) : '', change, worse: change != null && change > .1, better: change != null && change < -.1};
  })}));
  rows.push({label: 'Loop gap', cells: cols.map(c => ({text: c.report.loop?.gapM != null ? cm({n: 1, median: c.report.loop.gapM}) : c.report.loop?.returnsToStart === false ? 'no loop' : '—'}))});
  return {titles: cols.map(c => c.title), rows};
}

/** Pose term vs depth term (drift check with the raw sensor depth attached): rows of
 *  {label, enhanced, sensor, depthTerm} in cm, plus a warning when the enhanced depth disagrees with
 *  the sensor on sensor-valid pixels (Depth Enhance aggression > 0 blends model depth into them). */
export function depthTermRows(r) {
  const dc = r?.depthCheck;
  if (!dc?.terms) return null;
  const c = v => v == null ? '—' : `${(v * 100).toFixed(1)} cm`;
  const names = {revisitCorrectionM: 'Revisit drift', revisitHoldoutCorrectionM: 'Held-out revisits', localCorrectionM: 'Frame-to-frame', localResidualM: 'Local residual'};
  const rows = Object.entries(names).filter(([k]) => dc.terms[k]).map(([k, label]) => ({label, enhanced: c(dc.terms[k].enhanced), sensor: c(dc.terms[k].sensor),
    depthTerm: dc.terms[k].depthTerm == null ? '—' : `${dc.terms[k].depthTerm >= 0 ? '+' : ''}${(dc.terms[k].depthTerm * 100).toFixed(1)} cm`}));
  const a = dc.agreement;
  const warn = a?.absDiffM?.n && a.absDiffM.median > .01
    ? `Enhanced depth differs from ${dc.sensorTopic || 'the sensor'} by ${(a.absDiffM.median * 100).toFixed(1)} cm median (p90 ${(a.absDiffM.p90 * 100).toFixed(1)} cm) on sensor-valid pixels: Depth Enhance aggression blends model depth into measured pixels. Use aggression 0 for SLAM.` : '';
  const scale = a?.ratio?.n ? `Enhanced/sensor depth ratio median ${a.ratio.median.toFixed(3)}, p10–p90 spread ${(a.ratioSpread * 100).toFixed(1)}%, frame-to-frame step p90 ${(a.ratioStep.p90 * 100).toFixed(1)}%` : '';
  return {rows, warn, scale};
}

export function gateText(gate) {
  if (!gate) return '';
  if (gate.passed) return gate.better?.length ? `Better: ${gate.better.join('; ')}` : 'No indicator got worse';
  return `Worse than its input: ${gate.worse.join('; ')}${gate.better?.length ? ` (better: ${gate.better.join('; ')})` : ''}`;
}

export function jobProgressText(job) {
  if (!job) return '';
  if (job.state === 'processing') return `${job.stage || 'Running…'}${job.total ? ` · ${Math.min(job.completed || 0, job.total)}/${job.total}` : ''}`;
  if (job.state === 'failed') return `Failed · ${job.error}`;
  if (job.state === 'cancelled') return 'Cancelled';
  if (job.state === 'done') return `${job.stage || 'Done'}${job.seconds ? ` · ${job.seconds.toFixed(0)} s` : ''}`;
  return '';
}

/** Is one decoded depth message metric? Accepts 16-bit depth with a recorded scale (mono16 / 16UC1 /
 *  Z16 + depth_scale_m — the same rule tools/rgbd_odometry.py applies) and float32 metres (32FC1).
 *  Returns {metric, encoding, scaleM?, reason?}. */
export const METRIC_U16 = Object.freeze(['mono16', '16UC1', 'z16', 'Z16']);
export const METRIC_F32 = Object.freeze(['32FC1', 'float32', 'f32']);
export function metricDepthInfo(d) {
  if (!d || typeof d !== 'object') return {metric: false, reason: 'the depth message could not be decoded'};
  const encoding = d.encoding || 'mono16';
  if (METRIC_F32.includes(encoding)) return {metric: true, encoding, scaleM: 1};
  if (!METRIC_U16.includes(encoding)) return {metric: false, encoding, reason: `${encoding} depth is not a metric format (needs mono16/16UC1/Z16 with depth_scale_m, or float32 metres)`};
  const scale = d.depth_scale_m ?? d.depthScaleM;
  if (scale != null) return Number.isFinite(Number(scale)) && Number(scale) > 0 ? {metric: true, encoding, scaleM: Number(scale)} : {metric: false, encoding, reason: `invalid depth_scale_m ${scale}`};
  return {metric: false, encoding, reason: `${encoding} depth without depth_scale_m has no known unit`};
}
