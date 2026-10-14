// SLAM node pose source "RGB-D odometry (metric)" for the Studio page (studio-sketch.js).
//
// Runs the server's RGB-D odometry job (/api/slam/rgbd-odometry/run → rgbd-odometry.mjs +
// tools/rgbd_odometry.py, Open3D colored odometry on colour + METRIC depth) and feeds the resulting
// /arachnid/pose_rgbd capture to the Advanced SLAM viewer as a metric ('vio') pose track — no COLMAP,
// no after-the-fact pose-scale.js. Self-contained: studio-sketch.js only routes the 'rgbd' pose
// choice here (resolvePose / openSlam / detSLAM hooks) and passes its graph helpers in `ctx`.
//
// ctx = {api, upstream(n,port), sourceTopic(n,port), sourceNodeOf(n), liveRecord(node), depthFeedFor(n), queued(fn), save(), onStage?(n, stage)}
export const RGBD_POSE_MODE = Object.freeze(['rgbd', 'RGB-D odometry (metric)']);
export const RGBD_TOPIC = '/arachnid/pose_rgbd';
export const RGBD_DEPTH_CHOICES = Object.freeze([['sensor', 'Sensor depth'], ['feed', 'SLAM depth feed']]);

/** Colour + metric depth inputs for the odometry, from the SLAM node's wiring. Throws with a
 *  user-facing reason when they are missing or not metric. */
export function rgbdInputs(n, ctx) {
  const base = ctx.sourceNodeOf(n);
  const c = ctx.sourceTopic(n, 'color');
  const color = c ? {captureId: c.captureId, topic: c.topic} : base?.settings?.topics?.color ? {captureId: base.captureId, topic: base.settings.topics.color} : null;
  if (!color) throw Error('RGB-D odometry needs a colour topic (wire the source COLOR port into SLAM)');
  let depth = null;
  if ((n.settings.rgbdDepth || 'sensor') === 'feed') {
    const feed = ctx.depthFeedFor(n).feed;
    if (!feed || feed.type !== 'topic') throw Error('The SLAM depth feed is not metric (Depth Anything alone is relative) — use sensor depth or Depth Enhance');
    depth = {captureId: feed.captureId, topic: feed.topic, kind: feed.grounded ? 'grounded' : 'sensor'};
  } else {
    const u = ctx.upstream(n, 'depth');
    if (u?.node?.type === 'source') depth = {captureId: u.node.captureId, topic: u.node.settings.topics[u.port], kind: 'sensor'};
    else if (u?.node?.type === 'depth-enhance') { const s = ctx.sourceTopic(u.node, 'sensor'); if (s) depth = {captureId: s.captureId, topic: s.topic, kind: 'sensor'}; }
    if (!depth && base?.settings?.topics?.depth) depth = {captureId: base.captureId, topic: base.settings.topics.depth, kind: 'sensor'};
  }
  if (!depth?.topic) throw Error('RGB-D odometry needs a metric depth topic (recorded sensor depth or Depth Enhance)');
  return {color, depth, stride: Math.max(1, Math.round(Number(n.settings.rgbdStride) || 1))};
}
export const rgbdKey = inputs => JSON.stringify([inputs.color.captureId, inputs.color.topic, inputs.depth.captureId, inputs.depth.topic, inputs.stride]);

/** Pose feed for SLAM when the node's pose choice is 'rgbd'. `run:true` asks openSlam to start the job. */
export function resolveRgbdPose(n, ctx) {
  let inputs;
  try { inputs = rgbdInputs(n, ctx); } catch (e) { return {feed: null, mode: 'none', label: e.message}; }
  const b = n.backing.rgbd;
  if (b?.captureId && b.key === rgbdKey(inputs) && ctx.api.record(b.captureId))
    return {feed: {type: 'topic', captureId: b.captureId, topic: b.topic || RGBD_TOPIC}, mode: 'rgbd',
      label: `RGB-D odometry (metric) · ${b.poses} poses${Number.isFinite(b.lengthM) ? ` · ${b.lengthM.toFixed(2)} m` : ''} · ${inputs.depth.kind} depth`};
  if (b?.output && b.key === rgbdKey(inputs)) return {feed: null, mode: 'none', label: 'RGB-D odometry · importing poses…', importOutput: b.output};
  if (n.rgbdFailed) return {feed: null, mode: 'none', label: `RGB-D odometry failed · ${n.rgbdFailed}`};
  return {feed: null, mode: 'none', label: n.rgbdStage || 'RGB-D odometry · not run yet', run: !n.rgbdRunning};
}

async function postJson(url, body) {
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  let d = null; try { d = await r.json(); } catch {}
  if (!r.ok) throw Error(d?.error || `POST ${url} → HTTP ${r.status}`);
  return d;
}

/** Auto-run decision for the 'rgbd' pose choice: start only when the node is on RGB-D odometry, has
 *  valid inputs, no output for the current settings, nothing running and no failure to show. */
export function shouldAutoRunRgbd(n, ctx) {
  if (n?.settings?.pose !== 'rgbd' || n.rgbdRunning || n.rgbdFailed) return false;
  return !!resolveRgbdPose(n, ctx).run;
}

/** Start (queued behind the Studio's other server jobs), poll, import the pose capture. */
export function runRgbdOdometry(n, ctx, {onStage = () => {}} = {}) {
  if (n.rgbdRunning) return n.rgbdRunning;
  const inputs = rgbdInputs(n, ctx), key = rgbdKey(inputs);
  n.rgbdFailed = null; n.rgbdStage = 'RGB-D odometry · queued';
  n.rgbdRunning = ctx.queued(async () => {
    try {
      let job = await postJson('/api/slam/rgbd-odometry/run', {id: inputs.color.captureId, colorTopic: inputs.color.topic,
        depthId: inputs.depth.captureId, depthTopic: inputs.depth.topic, stride: inputs.stride});
      n.rgbdJobId = job.id;
      while (job.state === 'processing') {
        await new Promise(r => setTimeout(r, 1000));
        const r = await fetch('/api/jobs/' + job.id); job = await r.json();
        if (!r.ok) throw Error(job?.error || `GET /api/jobs/${n.rgbdJobId} → HTTP ${r.status}`);
        n.rgbdStage = job.stage || 'RGB-D odometry'; onStage(n.rgbdStage);
      }
      if (job.state !== 'done') throw Error(job.error || `RGB-D odometry ${job.state}`);
      n.backing.rgbd = {key, captureId: job.output.id, topic: job.topic || RGBD_TOPIC, poses: job.poses, lengthM: job.stats?.trajectoryLengthM ?? null,
        lost: job.stats?.lost ?? 0, output: job.output, depthKind: inputs.depth.kind};
      ctx.save();
      await ctx.api.openCapture(job.output);
      return job;
    } catch (e) { n.rgbdFailed = e.message; throw e; }
    finally { n.rgbdRunning = null; n.rgbdJobId = null; n.rgbdStage = ''; onStage(''); }
  });
  // Paint only once rgbdRunning is set: a status painted before it would still read "not run yet"
  // (and stay that way while the job waits in the queue behind another server job).
  onStage(n.rgbdStage);
  return n.rgbdRunning;
}

export async function cancelRgbdOdometry(n) {
  if (!n.rgbdJobId) return;
  await postJson(`/api/slam/rgbd-odometry/${n.rgbdJobId}/cancel`, {});
}

/** Details-panel controls (inside the SLAM node's Poses section). */
export function mountRgbdControls(host, n, ctx, {el, btn, field, segmented, onDone}) {
  const box = el('div', 'sk-rgbd');
  box.append(field('Odometry depth', segmented(RGBD_DEPTH_CHOICES, n.settings.rgbdDepth || 'sensor', v => { n.settings.rgbdDepth = v; ctx.save(); paint(); }, 'Odometry depth'),
    'Sensor = the recorded metric depth topic (every frame). SLAM depth feed = whatever is wired into depth (e.g. Depth Enhance, metric but sparser).'));
  const stride = el('input'); stride.type = 'number'; stride.min = '1'; stride.max = '30'; stride.value = String(n.settings.rgbdStride || 1); stride.setAttribute('aria-label', 'Odometry frame stride');
  stride.onchange = () => { n.settings.rgbdStride = Math.max(1, Math.min(30, Math.round(Number(stride.value) || 1))); stride.value = String(n.settings.rgbdStride); ctx.save(); paint(); };
  box.append(field('Every Nth frame', stride, '1 = every depth frame (most robust); larger strides are faster but widen the motion between frames.'));
  const row = el('div', 'sk-row'), run = btn(n.backing.rgbd ? 'Re-run RGB-D odometry' : 'Run RGB-D odometry', 'Open3D colored RGB-D odometry on colour + metric depth → /arachnid/pose_rgbd (metres)', 'btn primary'),
    cancel = btn('Cancel', 'Stop the running odometry job'), status = el('p', 'sk-status');
  status.setAttribute('role', 'status');
  row.append(run, cancel); box.append(row, status); host.append(box);
  function paint() {
    let text = '', tone = '';
    try {
      const inputs = rgbdInputs(n, ctx), b = n.backing.rgbd, fresh = b && b.key === rgbdKey(inputs);
      if (n.rgbdRunning) text = n.rgbdStage || 'Running…';
      else if (n.rgbdFailed) { text = 'Failed · ' + n.rgbdFailed; tone = 'warn'; }
      else if (fresh) text = `${RGBD_TOPIC} · ${b.poses} poses · ${Number.isFinite(b.lengthM) ? b.lengthM.toFixed(2) + ' m · ' : ''}${b.lost || 0} lost · metric`;
      else text = `${inputs.color.topic} + ${inputs.depth.topic} (${inputs.depth.kind})${b ? ' · inputs changed, re-run' : ' · not run yet'}`;
    } catch (e) { text = e.message; tone = 'warn'; }
    status.textContent = text; status.dataset.tone = tone; run.disabled = !!n.rgbdRunning; cancel.disabled = !n.rgbdRunning;
  }
  // The details panel can be re-rendered while the job runs (importing its output changes the
  // workspace): stage updates also go through ctx.onStage, which repaints whichever panel is current.
  run.onclick = () => { n.backing.rgbd = null; runRgbdOdometry(n, ctx, {onStage: s => { paint(); ctx.onStage?.(n, s); }}).then(() => { paint(); onDone?.(); }).catch(() => { paint(); ctx.onStage?.(n, ''); }); paint(); };
  cancel.onclick = () => cancelRgbdOdometry(n).catch(e => { status.textContent = e.message; });
  paint();
  return paint;
}
