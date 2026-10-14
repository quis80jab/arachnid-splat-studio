// Job service for the SLAM drift tools (slam-refine.mjs): drift check, frame-to-map ICP refinement
// and pose-graph loop closure. Mirrors startDepthGround's lifecycle in server.mjs: one job in the
// shared `jobs` map (polled through /api/jobs/<id>), AbortController cancellation, catalog
// registration of the produced pose MCAP (like grounded depth), lifecycle tracking on shutdown.
//
//   POST /api/slam/refine/run            {mode:'drift'|'refine'|'optimize', depth:{id,topic},
//                                         pose:{id,topic,metric?,scale?,label?}, options?}  → 202 job
//   POST /api/slam/refine/jobs/<id>/cancel                                                    → 202
import fs from 'node:fs';
import path from 'node:path';
import {randomUUID} from 'node:crypto';
import {runSlamRefine as defaultRun, SLAM_REFINE_MODES, ICP_POSE_TOPIC, OPTIMIZED_POSE_TOPIC} from './slam-refine.mjs';

export function createSlamRefineService({workRoot, jobs, getCapture, catalog, save, publicItem, fileSignature, lifecycle, run = defaultRun}) {
  const root = path.join(workRoot, 'slam-refine'), controllers = new Map();
  const ref = (spec, what) => {
    if (!spec || typeof spec !== 'object') throw Error(`Missing ${what} feed`);
    if (typeof spec.topic !== 'string' || !spec.topic.startsWith('/')) throw Error(`Choose a ${what} topic`);
    const capture = getCapture(spec.id);
    if (capture.kind !== 'mcap') throw Error(`The ${what} feed must be an MCAP (grounded depth / recovered poses)`);
    return capture;
  };
  function start(spec = {}) {
    if (lifecycle?.stopping) throw Error('Server is shutting down');
    const mode = spec.mode;
    if (!SLAM_REFINE_MODES.includes(mode)) throw Error('mode must be drift, refine or optimize');
    const depthCapture = ref(spec.depth, 'depth'), poseCapture = ref(spec.pose, 'pose');
    // Optional rotation prior: an orientation-only stream (Orin /arkit/pose = D455 Madgwick).
    let imu = null;
    try { if (spec.imu?.id && typeof spec.imu.topic === 'string') { const c = getCapture(spec.imu.id); if (c.kind === 'mcap') imu = {path: c.path, topic: spec.imu.topic}; } } catch {}
    // Optional raw sensor depth (drift check): splits the pose term from the depth-consistency term.
    let sensorDepth = null;
    try { if (spec.sensorDepth?.id && typeof spec.sensorDepth.topic === 'string') { const c = getCapture(spec.sensorDepth.id); if (c.kind === 'mcap') sensorDepth = {path: c.path, topic: spec.sensorDepth.topic}; } } catch {}
    const sig = {depth: fileSignature(depthCapture.path), pose: fileSignature(poseCapture.path)};
    const id = randomUUID(), outDir = path.join(root, id), controller = new AbortController();
    const label = {drift: 'Drift check', refine: 'ICP refinement', optimize: 'Loop closure'}[mode];
    const job = {id, kind: 'slam-refine', mode, state: 'processing', stage: `${label} · queued`, started: new Date().toISOString(),
      input: {depth: {id: depthCapture.id, topic: spec.depth.topic}, pose: {id: poseCapture.id, topic: spec.pose.topic, metric: !!spec.pose.metric, scale: spec.pose.scale ?? null, label: spec.pose.label || null}}};
    jobs.set(id, job); controllers.set(id, controller);
    const task = Promise.resolve().then(async () => {
      try {
        controller.signal.throwIfAborted();
        const result = await run({mode, outDir, options: spec.options || {}, signal: controller.signal,
          depth: {path: depthCapture.path, topic: spec.depth.topic},
          imu, sensorDepth,
          pose: {path: poseCapture.path, topic: spec.pose.topic, metric: !!spec.pose.metric, scale: spec.pose.scale, label: spec.pose.label || spec.pose.topic, convention: spec.pose.convention === 'arkit' ? 'arkit' : 'optical'},
          onProgress: p => { if (p.stage) job.stage = p.stage; if (p.completed != null) job.completed = p.completed; if (p.total != null) job.total = p.total; }});
        controller.signal.throwIfAborted();
        if (fileSignature(depthCapture.path) !== sig.depth || fileSignature(poseCapture.path) !== sig.pose) throw Error('An input recording changed during the SLAM job');
        let output = null;
        if (result.out) {
          const base = path.basename(depthCapture.name || 'scan', path.extname(depthCapture.name || '')).replace(/-grounded$/, '');
          const entry = {id: `slampose-${id}`, name: `${base}-${mode === 'refine' ? 'pose-icp' : 'pose-optimized'}.mcap`, path: result.out, kind: 'mcap',
            fileSignature: fileSignature(result.out), source: `${mode === 'refine' ? 'Refined (ICP)' : 'Optimised (loop closure)'} · ${result.poses} metric poses${result.gate && !result.gate.passed ? ' · gate: worse' : ''}`,
            sourceCaptureId: depthCapture.sourceCaptureId || depthCapture.id, slamPose: {mode, topic: result.topic, metric: true, gate: result.gate || null}};
          catalog.set(entry.id, entry); save();
          output = {...publicItem(entry), sourceCaptureId: entry.sourceCaptureId};
        }
        fs.writeFileSync(path.join(outDir, 'job.json'), JSON.stringify({...job, ...result}, null, 1));
        Object.assign(job, {state: 'done', stage: `${label} done`, ...result, out: undefined, output, finished: new Date().toISOString()});
      } catch (error) {
        Object.assign(job, {state: controller.signal.aborted ? 'cancelled' : 'failed', error: controller.signal.aborted ? 'Cancelled' : error.message, finished: new Date().toISOString()});
      } finally { controllers.delete(id); }
    });
    lifecycle?.track?.(task);
    return job;
  }
  function cancel(id) {
    const c = controllers.get(id);
    if (!c) throw Object.assign(Error('This SLAM job is not processing'), {status: 409});
    c.abort(); return {id, state: 'cancelling'};
  }
  /** Route handler; returns true when it answered. `busy()` = another exclusive job is running. */
  async function handle(req, res, url, {json, body, busy}) {
    if (url.pathname === '/api/slam/refine/run' && req.method === 'POST') {
      if (busy()) { json(res, 409, {error: 'Wait for the current processing job to finish'}); return true; }
      try { json(res, 202, start(await body(req))); } catch (e) { json(res, 400, {error: e.message}); }
      return true;
    }
    const m = /^\/api\/slam\/refine\/jobs\/([a-f0-9-]{36})\/cancel$/.exec(url.pathname);
    if (m && req.method === 'POST') {
      try { json(res, 202, cancel(m[1])); } catch (e) { json(res, e.status || 400, {error: e.message}); }
      return true;
    }
    return false;
  }
  return {start, cancel, handle, controllers, topics: {icp: ICP_POSE_TOPIC, optimized: OPTIMIZED_POSE_TOPIC}};
}
