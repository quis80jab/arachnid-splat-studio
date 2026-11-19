// SLAM node pose source "ROS 2 odometry (metric)" — cuVSLAM (or any nav_msgs/Odometry) tracks in a
// ROS 2 recording. The server converts the chosen track once (ros2-recording.mjs: camera convention
// decided from frame names + IMU gravity, metric, exact clocks) into a /arachnid/pose_ros2odom
// capture in Studio's 'arkit' convention; the SLAM viewer reads it as a metric ('vio') track and the
// drift tools as convention 'arkit', exactly like RGB-D odometry. Self-contained: studio-sketch.js
// routes the 'ros2odom' pose choice here and mounts mountRos2Controls() in the SLAM details.
//
// ctx = {api, sourceNodeOf(n), liveRecord(node), save(), onStage?(n)}
export const ROS2_POSE_MODE = Object.freeze(['ros2odom', 'ROS 2 odometry (metric)']);
const SCHEMA = /^nav_msgs\/(msg\/)?Odometry$/;

export function odometryTopics(record) {
  const src = record?.source; if (!src) return [];
  return [...src.channels.values()].filter(c => SCHEMA.test(src.schemas?.get(c.schemaId)?.name || '')).map(c => c.topic).sort();
}
function baseRecord(n, ctx) { const b = ctx.sourceNodeOf(n); return b ? ctx.liveRecord(b) : null; }
const summaries = new Map();
export function ros2Summary(captureId) {
  if (!summaries.has(captureId)) summaries.set(captureId, fetch('/api/ros2/summary?id=' + encodeURIComponent(captureId)).then(async r => { const d = await r.json().catch(() => null); if (!r.ok) throw Error(d?.error || `HTTP ${r.status}`); return d; }));
  const p = summaries.get(captureId); p.catch(() => summaries.delete(captureId)); return p;
}

/** Pose feed for the 'ros2odom' choice. `convert:true` asks the caller to start the conversion. */
export function resolveRos2Pose(n, ctx) {
  const record = baseRecord(n, ctx), topic = n.settings.ros2Topic;
  if (!record) return {feed: null, mode: 'none', label: 'ROS 2 odometry · wire the recording into SLAM'};
  const topics = odometryTopics(record);
  if (!topics.length) return {feed: null, mode: 'none', label: `${record.item.name} has no nav_msgs/Odometry topic`};
  if (!topic || !topics.includes(topic)) return {feed: null, mode: 'none', label: 'ROS 2 odometry · choose a track (cuVSLAM run)'};
  const b = n.backing.ros2odom;
  if (b?.topic === topic && b.sourceId === record.item.id && b.captureId && ctx.api.record(b.captureId))
    return {feed: {type: 'topic', captureId: b.captureId, topic: b.poseTopic}, mode: 'vio', metric: null,
      label: `${topic} · ROS 2 odometry (metric, ${b.convention?.toUpperCase()} → ARKit axes) · ${b.poses} poses · ${b.lengthM?.toFixed(2)} m`};
  if (n.ros2Failed) return {feed: null, mode: 'none', label: `ROS 2 odometry failed · ${n.ros2Failed}`};
  return {feed: null, mode: 'none', label: n.ros2Stage || 'ROS 2 odometry · converting…', convert: !n.ros2Running};
}

/** Convert (cached server side) + import the pose capture. */
export function convertRos2Pose(n, ctx) {
  if (n.ros2Running) return n.ros2Running;
  const record = baseRecord(n, ctx), topic = n.settings.ros2Topic;
  if (!record || !topic) return Promise.reject(Error('Choose a ROS 2 odometry track'));
  n.ros2Failed = null; n.ros2Stage = `ROS 2 odometry · converting ${topic}…`; ctx.onStage?.(n);
  n.ros2Running = (async () => {
    try {
      const r = await fetch('/api/ros2/odometry-pose', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({id: record.item.id, topic})});
      const d = await r.json().catch(() => null); if (!r.ok) throw Error(d?.error || `HTTP ${r.status}`);
      n.ros2Stage = 'ROS 2 odometry · importing poses…'; ctx.onStage?.(n);
      if (!ctx.api.record(d.output.id)) await ctx.api.openCapture(d.output);
      n.backing.ros2odom = {topic, sourceId: record.item.id, captureId: d.output.id, poseTopic: d.topic, convention: d.convention, poses: d.poses ?? d.stats?.poses, lengthM: d.stats?.lengthM, evidence: d.evidence, extrinsicNote: d.extrinsicNote};
      ctx.save(); return d;
    } catch (e) { n.ros2Failed = e.message; throw e; }
    finally { n.ros2Running = null; n.ros2Stage = ''; ctx.onStage?.(n); }
  })();
  return n.ros2Running;
}

const fmt = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : '—');
/** Details-panel controls: track picker, convention evidence and the three-way comparison. */
export function mountRos2Controls(host, n, ctx, {el, field, onChange}) {
  const record = baseRecord(n, ctx), topics = odometryTopics(record);
  if (!topics.length) { host.append(el('p', 'sk-status', record ? `${record.item.name} has no nav_msgs/Odometry track` : 'Wire the ROS 2 recording into SLAM')); return () => {}; }
  const sel = document.createElement('select'); sel.setAttribute('aria-label', 'ROS 2 odometry track');
  sel.append(new Option('Choose a track…', ''), ...topics.map(t => new Option(t, t))); sel.value = topics.includes(n.settings.ros2Topic) ? n.settings.ros2Topic : '';
  const st = el('p', 'sk-status'), info = el('div', 'sk-ros2-info');
  host.append(field('Odometry track', sel, 'cuVSLAM runs in this recording; metric (stereo baseline), converted to Studio axes from /tf + IMU evidence'), st, info);
  sel.onchange = () => { n.settings.ros2Topic = sel.value || null; n.ros2Failed = null; ctx.save(); onChange?.(); paintInfo(); if (sel.value) convertRos2Pose(n, ctx).then(() => { paint(); onChange?.(); }).catch(e => { st.textContent = 'Failed · ' + e.message; onChange?.(); }); };
  const paint = () => { const p = resolveRos2Pose(n, ctx); st.textContent = p.label; st.dataset.tone = p.feed ? '' : n.ros2Failed ? 'warn' : ''; };
  paint();
  const paintInfo = () => ros2Summary(record.item.id).then(s => {
    info.replaceChildren();
    const sel2 = s.odometry.find(o => o.topic === n.settings.ros2Topic);
    if (sel2) { info.append(el('p', 'sk-muted', `Axes: ${sel2.convention.toUpperCase()} child frame (${sel2.tfChild || sel2.child}). ${sel2.evidence.join(' · ')}`), el('p', 'sk-muted', sel2.extrinsicNote)); }
    const rows = s.odometry.map(o => `${o.run}: ${fmt(o.stats.lengthM)} m path · end→start ${fmt(o.stats.endToStartM)} m (${fmt(o.stats.endToStartPct, 1)}%)${o.vsHeight ? ` · vs height RMSE ${fmt(o.vsHeight.rmseM)} m, r ${fmt(o.vsHeight.correlation)}` : ''}`);
    const pairs = (s.comparison?.pairs || []).map(p => `${p.a.split('/')[2]} ↔ ${p.b.split('/')[2]}: SE3 ${fmt(p.se3RmseM, 3)} m · Sim3 ${fmt(p.sim3RmseM, 3)} m (s ${fmt(p.sim3Scale, 3)})`);
    const ref = s.reference ? `Reference: ${s.reference.label}` : s.gpsNote || 'No GPS';
    info.append(el('p', 'sk-muted', rows.join('\n')), el('p', 'sk-muted', pairs.join('\n')), el('p', 'sk-muted', (s.gpsNote ? s.gpsNote + '. ' : '') + ref));
    for (const p of info.querySelectorAll('p')) p.style.whiteSpace = 'pre-line';
  }).catch(e => info.replaceChildren(el('p', 'sk-status', 'ROS 2 summary unavailable · ' + e.message)));
  paintInfo();
  return paint;
}
