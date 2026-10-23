// Studio sketch page · SLAM node · "Drift check": measure drift, refine every depth frame against a
// local map (ICP), and close loops with a pose graph. The jobs run on the server
// (slam-refine-service.mjs → tools/slam_drift_metric.py / slam_refine.py, CPU Open3D) through the
// shared job pattern (POST → poll /api/jobs/<id>, cancel). Outputs are metric pose MCAPs registered as
// catalog captures; the SLAM node consumes them through the pose options "Refined (ICP)" and
// "Optimised (loop closure)" (DRIFT_POSE_MODES), on the viewer's COLMAP path with the depth-overlap
// rescale switched off (they are already in metres).
//
// Self-contained on purpose: studio-sketch.js only adds the pose options, asks driftPoseFeed() first
// in resolvePose(), and mounts mountDriftSection() in the SLAM details panel.
import {DRIFT_POSE_MODES, DRIFT_TOPICS, DRIFT_LABELS, driftRows, compareTable, gateText, jobProgressText, depthTermRows, metricDepthInfo} from './slam-drift-view.js';
import {indexedMessage, decodeMessage} from './review-data.js';

export {DRIFT_POSE_MODES};
const GROUNDED = '/arachnid/depth_grounded';
const running = new Map();   // node id -> {mode, job, controller}
const listeners = new Set();
const notify = () => { for (const fn of [...listeners]) try { fn(); } catch {} };

async function postJson(url, body) {
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  let data = null; try { data = await r.json(); } catch {}
  if (!r.ok) throw Error(data?.error || `POST ${url} → HTTP ${r.status}`);
  return data;
}
async function poll(job, onJob) {
  while (job.state === 'processing') {
    await new Promise(x => setTimeout(x, 1000));
    const r = await fetch('/api/jobs/' + job.id); let next = null; try { next = await r.json(); } catch {}
    if (!r.ok) throw Error(next?.error || `GET /api/jobs/${job.id} → HTTP ${r.status}`);
    job = next; onJob(job);
  }
  if (job.state !== 'done') throw Error(job.error || 'SLAM job failed');
  return job;
}

/** Pose feed for the drift pose options; null when the node is on another pose source. Imports the
 *  refined/optimised MCAP into the workspace when it is not open yet (like Depth Enhance outputs). */
export async function driftPoseFeed(n, api) {
  const mode = n.settings.pose;
  if (!(mode in DRIFT_TOPICS)) return null;
  const b = n.backing.drift?.[mode];
  if (!b) return {feed: null, mode: 'none', label: `${DRIFT_LABELS[mode]} not run yet — use Drift check → ${mode === 'icp' ? 'Refine' : 'Optimise'}`, recover: false};
  if (!api.record(b.captureId) && b.output) { try { await api.openCapture(b.output); } catch (e) { return {feed: null, mode: 'none', label: `${DRIFT_LABELS[mode]} output unavailable · ${e.message}`}; } }
  if (!api.record(b.captureId)) return {feed: null, mode: 'none', label: `${DRIFT_LABELS[mode]} output is not in the workspace`};
  return {feed: {type: 'topic', captureId: b.captureId, topic: b.topic}, mode: 'colmap', metric: mode,
    label: `${DRIFT_LABELS[mode]} · metric${b.gate && !b.gate.passed ? ' · worse than its input (see Drift check)' : ''}`};
}

const metricProbe = new Map();   // captureId#topic -> Promise<metricDepthInfo>
/** Decode the first message of a recorded depth topic and say whether it is metric (cached). */
export function probeMetricDepth(api, captureId, topic) {
  const key = `${captureId}#${topic}`;
  if (!metricProbe.has(key)) metricProbe.set(key, (async () => {
    const record = api.record(captureId);
    if (!record?.source) return {metric: false, reason: 'the depth recording is not open'};
    const ch = [...record.source.channels].find(([, c]) => c.topic === topic);
    if (!ch) return {metric: false, reason: `${topic} is not in ${record.item.name}`};
    try { return metricDepthInfo(decodeMessage(record.source, ch[0], await indexedMessage(record.source, ch[0], 0))); }
    catch (e) { return {metric: false, reason: `${topic} could not be decoded · ${e.message}`}; }
  })());
  const p = metricProbe.get(key); p.then(r => { if (!r.metric) metricProbe.delete(key); }, () => metricProbe.delete(key));
  return p;
}

/** Which metric depth the drift tools read: the Depth Enhance output, or the recorded sensor depth when
 *  SLAM's depth feed is a metric source topic (no Depth Enhance needed). Throws a user-facing reason. */
export async function driftDepthInput(depth, api) {
  if (depth.feed?.grounded && depth.feed.topic === GROUNDED) return {id: depth.feed.captureId, topic: depth.feed.topic, kind: 'enhanced'};
  if (depth.pending) throw Error('Depth Enhance is still running; drift tools need its metric output (or wire the source DEPTH port straight into SLAM)');
  if (depth.feed?.type !== 'topic') throw Error('Drift tools need metric depth: wire the source DEPTH port (recorded sensor depth) or Depth Enhance into SLAM — Depth Anything alone is relative');
  const record = api.record(depth.feed.captureId);
  if (record && !['mcap', 'bag'].includes(record.item.kind)) throw Error(`Drift tools read MCAP or rosbag recordings; ${record.item.name} is a ${record.item.kind || 'non-recording'} source (use Depth Enhance)`);
  // A rosbag's depth units live outside the image message (librealsense Depth_Units / per-frame
  // depth_units): the server converts the bag once and refuses with the specific reason if it has none.
  if (record?.item.kind === 'bag') return {id: depth.feed.captureId, topic: depth.feed.topic, kind: 'sensor'};
  const m = await probeMetricDepth(api, depth.feed.captureId, depth.feed.topic);
  if (!m.metric) throw Error(`${depth.feed.topic} is not metric depth: ${m.reason}. Wire Depth Enhance into SLAM instead`);
  return {id: depth.feed.captureId, topic: depth.feed.topic, kind: 'sensor', encoding: m.encoding};
}

/** The metric depth feed + the pose track a job should read, from the node's current SLAM inputs. */
async function jobInputs(n, ctx, mode) {
  const {depth, pose, record} = await ctx.slamEntry(n);
  const {kind: depthKind, encoding: _enc, ...depthIn} = await driftDepthInput(depth, ctx.api);
  // Rotation prior: the recording's own orientation stream (on the Orin rig /arkit/pose is the D455
  // Madgwick orientation with zero translation — useless as a position track, good as a rotation check).
  const imuTopic = [...(record?.topics?.keys?.() || [])].find(t => /(^|\/)pose$/i.test(t) && !/^\/arachnid\//.test(t));
  const sensorTopic = [...(record?.topics?.keys?.() || [])].find(t => /depth$/i.test(t) && !/^\/arachnid\//.test(t));
  // The raw sensor depth splits pose term vs depth term — only meaningful when the job reads enhanced depth.
  const withSensor = sensorTopic && depthKind === 'enhanced';
  const imu = {...(imuTopic ? {imu: {id: record.item.id, topic: imuTopic}} : {}), ...(withSensor ? {sensorDepth: {id: record.item.id, topic: sensorTopic}} : {})};
  const rail = window.studioViewerRail?.posePairing;
  const colmap = n.backing.colmap && ctx.api.record(n.backing.colmap.captureId) ? n.backing.colmap : null;
  // The viewer's own COLMAP metric scale (pose-scale.js) when it is showing COLMAP; else the scale an
  // earlier drift job used for this node's COLMAP track, so BEFORE numbers stay comparable.
  const remembered = colmap && n.backing.drift?.colmapScale?.captureId === colmap.captureId ? n.backing.drift.colmapScale.scale : null;
  const viewerScale = rail?.mode === 'colmap' && !rail.metricTrack && Number.isFinite(rail.metricScale) ? rail.metricScale : remembered;
  const fromColmap = () => {
    if (!colmap) throw Error('No COLMAP track yet: choose COLMAP poses (or open the map once so they are recovered)');
    return {id: colmap.captureId, topic: colmap.topic, metric: false, scale: viewerScale, label: 'COLMAP'};
  };
  // The track SLAM is showing now, when it is already metric: a refined/optimised track, RGB-D odometry,
  // or a recorded device track (iPad ARKit). Only an unscaled COLMAP track needs the viewer's scale.
  const current = () => {
    if (pose.metric && pose.feed) return {id: pose.feed.captureId, topic: pose.feed.topic, metric: true, label: DRIFT_LABELS[pose.metric]};
    if (pose.mode === 'colmap' && pose.feed) return {id: pose.feed.captureId, topic: pose.feed.topic, metric: false, scale: viewerScale, label: 'COLMAP'};
    if (pose.feed && /\.(mcap|bag)$/i.test(ctx.api.record(pose.feed.captureId)?.item.name || '')) return {id: pose.feed.captureId, topic: pose.feed.topic, metric: true, convention: 'arkit', label: n.settings.pose === 'rgbd' ? 'RGB-D odometry' : 'recorded'};
    return null;
  };
  // A recorded device track (iPad ARKit) IS /arkit/pose: comparing it with itself as a rotation prior
  // would flag every refinement as worse. Only keep the prior when it is a different stream.
  const withPrior = p => {
    if (imu.imu && p && imu.imu.id === p.id && imu.imu.topic === p.topic) (n.backing.drift ||= {}).priorIsTrack = `${p.id}#${p.topic}`;
    const skip = imu.imu && n.backing.drift?.priorIsTrack === `${imu.imu.id}#${imu.imu.topic}`;
    const {imu: prior, ...rest} = imu; return {...(skip ? rest : imu), depth: depthIn, depthKind, pose: p};
  };
  if (mode === 'drift') return withPrior(current() || fromColmap());
  // Refine starts from the current track (ARKit, RGB-D odometry or COLMAP), never from its own output.
  if (mode === 'refine') { const c = current(); return withPrior(c && !DRIFT_TOPICS[n.settings.pose] ? c : fromColmap()); }
  // optimise: from the ICP track when it exists and did not make things worse, else from COLMAP.
  const icp = n.backing.drift?.icp;
  if (icp && ctx.api.record(icp.captureId) && icp.gate?.passed !== false) return withPrior({id: icp.captureId, topic: icp.topic, metric: true, label: DRIFT_LABELS.icp});
  const c = current(); return withPrior(c && !DRIFT_TOPICS[n.settings.pose] ? c : fromColmap());
}

export async function runDriftJob(n, mode, ctx) {
  if (running.has(n.id)) throw Error('A drift job is already running for this SLAM node');
  const slot = {mode, job: {state: 'processing', stage: 'Queued'}};
  running.set(n.id, slot); notify();
  try {
    return await ctx.queued(async () => {
      const inputs = await jobInputs(n, ctx, mode);
      // Optimising the ICP track: measure on the refine job's revisit pairs so Input → ICP → Optimised
      // in the before/after table are all evaluated on the same frame pairs.
      const pairs = mode === 'optimize' && inputs.pose.label === DRIFT_LABELS.icp ? n.backing.drift?.icp?.before?.revisitPairs : null;
      const {depthKind, ...body} = inputs;
      slot.job = await postJson('/api/slam/refine/run', {mode, ...body, ...(pairs?.length ? {options: {revisitPairs: pairs}} : {})}); notify();
      const job = await poll(slot.job, j => { slot.job = j; notify(); });
      const d = n.backing.drift ||= {};
      const usedScale = job.report?.scale ?? job.scale;
      if (!inputs.pose.metric && Number.isFinite(usedScale)) d.colmapScale = {captureId: inputs.pose.id, scale: usedScale};
      if (mode === 'drift') d.check = {track: inputs.pose.label, report: job.report, at: job.finished, depthKind: inputs.depthKind};
      else {
        d[mode === 'refine' ? 'icp' : 'optimized'] = {captureId: job.output.id, topic: job.topic, output: job.output, gate: job.gate,
          before: job.before, after: job.after, input: inputs.pose.label, registeredOn: inputs.depthKind === 'sensor' ? 'sensor' : job.registeredOn, depthKind: inputs.depthKind, seconds: job.seconds, poses: job.poses, stats: job.refine || job.optimize || null};
        await ctx.api.openCapture(job.output);
        // Use the new track only when it is at least as consistent as its input (the gate).
        if (job.gate?.passed !== false) n.settings.pose = mode === 'refine' ? 'icp' : 'optimized';
      }
      ctx.save(); return job;
    });
  } catch (e) { slot.job = {state: 'failed', error: e.message}; throw e; }
  finally { if (running.get(n.id) === slot) { running.delete(n.id); n.lastDriftJob = slot.job; } notify(); }
}

/** Mount the "Drift check" section into the SLAM details panel. ctx: {section, el, btn, api, queued,
 *  save, toast, slamEntry, reopen}. Returns a dispose function. */
export function mountDriftSection(n, ctx) {
  const {el, btn} = ctx, sec = ctx.section('Drift check');
  sec.dataset.driftCheck = '';
  sec.append(el('p', 'sk-muted', 'Objective drift of the current pose track against the metric depth (Depth Enhance output, or the recorded sensor depth wired straight into SLAM): revisits (same place, far apart in time), frame-to-frame ICP and the loop gap. Refine = frame-to-map ICP; Optimise = pose-graph loop closure (offline BA).'));
  const row = el('div', 'sk-row sk-wrap'), check = btn('Drift check', 'Measure drift of the pose track SLAM uses now'),
    refine = btn('Refine (ICP)', 'Frame-to-map point-to-plane ICP of every depth frame against the previous frames → /arachnid/pose_icp'),
    optimize = btn('Optimise (loop closure)', 'Pose graph: ICP odometry + verified revisit loops, Levenberg–Marquardt with line-process pruning → /arachnid/pose_optimized'),
    cancel = btn('Cancel', 'Cancel the running drift job');
  row.append(check, refine, optimize, cancel);
  const status = el('p', 'sk-status'), out = el('div', 'sk-drift');
  let painted = false;
  sec.append(row, status, out);
  const go = mode => runDriftJob(n, mode, ctx).then(job => {
    if (mode !== 'drift') ctx.toast(job.gate?.passed === false ? `${DRIFT_LABELS[mode === 'refine' ? 'icp' : 'optimized']}: worse than its input — kept the current poses` : `${DRIFT_LABELS[mode === 'refine' ? 'icp' : 'optimized']} ready · SLAM now uses it`);
    if (mode !== 'drift') ctx.reopen();   // a new pose track: re-open the map on it (a drift check changes nothing)
    paint();
  }).catch(e => { ctx.toast(e.message); paint(); });
  check.onclick = () => go('drift'); refine.onclick = () => go('refine'); optimize.onclick = () => go('optimize');
  cancel.onclick = async () => { const id = running.get(n.id)?.job?.id; if (!id) return; try { await postJson(`/api/slam/refine/jobs/${id}/cancel`, {}); } catch (e) { ctx.toast(e.message); } };
  const table = (titles, rows) => {
    const t = el('table', 'sk-drift-table'), head = el('tr');
    head.append(el('th', '', ''), ...titles.map(x => el('th', '', x))); t.append(head);
    for (const r of rows) { const tr = el('tr'); tr.append(el('th', '', r.label)); for (const c of r.cells) { const td = el('td', c.worse ? 'worse' : c.better ? 'better' : '', c.text); if (c.sub) td.append(el('small', '', c.sub)); if (c.change != null) td.title = `${c.change > 0 ? '+' : ''}${(c.change * 100).toFixed(0)}% vs ${titles[0]}`; tr.append(td); } t.append(tr); }
    return t;
  };
  function paint() {
    if (!sec.isConnected && painted) { listeners.delete(paint); return; }
    painted = true;
    const slot = running.get(n.id), busy = !!slot;
    for (const b of [check, refine, optimize]) b.disabled = busy;
    cancel.hidden = !busy || !slot.job?.id;
    const last = slot?.job || n.lastDriftJob;
    status.textContent = last ? `${{drift: 'Drift check', refine: 'Refine (ICP)', optimize: 'Optimise'}[slot?.mode || last.mode] || 'Drift job'} · ${jobProgressText(last)}` : '';
    status.dataset.tone = last?.state === 'failed' ? 'warn' : '';
    out.replaceChildren();
    const d = n.backing.drift || {};
    if (d.check?.report) {
      const box = el('div', 'sk-drift-check'); box.append(el('h5', '', `Drift check · ${d.check.track} poses · ${d.check.depthKind === 'sensor' ? 'raw sensor depth' : 'enhanced depth'}${d.check.report.scale && d.check.report.scale !== 1 ? ` · scale ×${d.check.report.scale.toFixed(3)}` : ''}`));
      for (const r of driftRows(d.check.report)) { const kv = el('div', 'sk-kv', `${r.label}: ${r.value}${r.detail ? ` (${r.detail})` : ''}`); if (r.hint) kv.title = r.hint; box.append(kv); }
      const dt = depthTermRows(d.check.report);
      if (dt) {
        box.append(el('h5', '', 'Pose term vs depth term · same poses'));
        box.append(table(['Enhanced', 'Sensor', 'Depth term'], dt.rows.map(r => ({label: r.label, cells: [{text: r.enhanced}, {text: r.sensor}, {text: r.depthTerm}]}))));
        if (dt.scale) box.append(el('p', 'sk-muted', dt.scale));
        if (dt.warn) { const w = el('p', 'sk-status', dt.warn); w.dataset.tone = 'warn'; box.append(w); }
      }
      out.append(box);
    }
    const cols = [];
    const first = d.icp?.before || d.optimized?.before;
    if (first) cols.push({title: d.icp?.input || d.optimized?.input || 'Input', report: first});
    if (d.icp?.after) cols.push({title: 'ICP', report: d.icp.after});
    if (d.optimized?.after) cols.push({title: 'Optimised', report: d.optimized.after});
    if (cols.length > 1) {
      const box = el('div', 'sk-drift-compare'); box.append(el('h5', '', `Before / after · median (lower is better) · measured on ${(d.optimized || d.icp)?.registeredOn === 'sensor' ? 'raw sensor depth' : 'enhanced depth'}`));
      const {titles, rows} = compareTable(cols); box.append(table(titles, rows));
      for (const [k, v] of [['icp', d.icp], ['optimized', d.optimized]]) if (v) {
        const g = el('p', 'sk-status', `${DRIFT_LABELS[k]}: ${gateText(v.gate)}${v.seconds ? ` · ${Math.round(v.seconds)} s` : ''}${k === 'optimized' && v.stats ? ` · loops ${v.stats.loopKept}/${v.stats.loopVerified} kept (${v.stats.loopPruned} pruned)` : ''}${k === 'icp' && v.stats ? ` · ${v.stats.refined} refined, ${v.stats['rejected-kept-prior'] || 0} kept prior, ${v.stats.dropped || 0} dropped` : ''}`);
        if (v.gate && !v.gate.passed) g.dataset.tone = 'warn';
        box.append(g);
      }
      out.append(box);
    }
  }
  listeners.add(paint); paint();
  return () => listeners.delete(paint);
}
