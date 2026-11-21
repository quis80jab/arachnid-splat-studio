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
import {convertedTopic, colorClockPairs, clockDomainOf, reclockPoseTopic} from './bag-to-mcap.mjs';
import {openRecording} from './weave.mjs';
import {sameFileSignature} from './server-history.mjs';

async function firstLogTimes(file, topic, n = 16) {
  const opened = await openRecording(file), out = [];
  try { for await (const m of opened.reader.readMessages({topics: [topic]})) { out.push(m.logTime); if (out.length >= n) break; } }
  finally { await opened.close(); }
  return out;
}

// Rosbag feeds are converted once (bag-to-mcap.mjs, cached per bag signature) and the job reads the
// converted MCAP; `mcapFor` is the server's bag→MCAP cache. A feed kind that is neither is refused.
export function createSlamRefineService({workRoot, jobs, getCapture, catalog, save, publicItem, fileSignature, lifecycle, run = defaultRun, mcapFor = null}) {
  const root = path.join(workRoot, 'slam-refine'), controllers = new Map();
  const ref = (spec, what) => {
    if (!spec || typeof spec !== 'object') throw Error(`Missing ${what} feed`);
    if (typeof spec.topic !== 'string' || !spec.topic.startsWith('/')) throw Error(`Choose a ${what} topic`);
    const capture = getCapture(spec.id);
    if (capture.kind === 'bag' && !mcapFor) throw Error(`The ${what} feed is a rosbag and this server has no rosbag converter`);
    if (capture.kind !== 'mcap' && capture.kind !== 'bag') throw Error(`The ${what} feed must be a recording (MCAP or rosbag), not a ${capture.kind || 'non-recording'} source`);
    return capture;
  };
  /** {path, topic} the job reads: the MCAP itself, or the converted rosbag (a specific reason if the
   *  bag cannot serve this topic). */
  async function readable(capture, topic, role, {signal, onProgress}) {
    if (capture.kind !== 'bag') return {path: capture.path, topic};
    const {capture: converted, manifest} = await mcapFor(capture, {signal, onProgress});
    convertedTopic(manifest, topic, role ? {role} : {});
    return {path: converted.path, topic};
  }
  const rootBag = c => { if (c?.kind === 'bag') return c; try { const src = c?.sourceCaptureId ? getCapture(c.sourceCaptureId) : null; return src?.kind === 'bag' ? src : null; } catch { return null; } };
  /** Grounded depth made from a rosbag is on the colour HEADER clock; the bag's pose track (and
   *  RGB-D odometry poses derived from it) are on the bag RECORD clock. When both come from the same
   *  bag and the depth is header-clocked, the pose track is re-clocked through the colour frames
   *  (bag-to-mcap.mjs reclockPoseTopic). Returns null when no bridge is needed. */
  async function bridgePoseClock({depthCapture, depthIn, poseCapture, poseIn, file, conv}) {
    const dBag = rootBag(depthCapture), pBag = rootBag(poseCapture);
    if (!mcapFor || depthCapture.kind === 'bag' || !dBag || !pBag || path.resolve(dBag.path) !== path.resolve(pBag.path)) return null;
    const {capture, manifest} = await mcapFor(pBag, conv);
    const colors = manifest.topics.filter(t => t.role === 'color' && t.encoding === 'cdr');
    if (colors.length !== 1) return null;
    const pairs = await colorClockPairs(capture.path, colors[0].topic);
    if (clockDomainOf(await firstLogTimes(depthIn.path, depthIn.topic), pairs) !== 'header') return null;
    fs.mkdirSync(path.dirname(file), {recursive: true});
    const r = await reclockPoseTopic({posePath: poseIn.path, poseTopic: poseIn.topic, pairs, out: file});
    return {path: r.out, note: `pose re-clocked onto the grounded depth's colour header clock via ${colors[0].topic} (${r.kept} kept, ${r.dropped} unmatched)`};
  }
  function start(spec = {}) {
    if (lifecycle?.stopping) throw Error('Server is shutting down');
    const mode = spec.mode;
    if (!SLAM_REFINE_MODES.includes(mode)) throw Error('mode must be drift, refine or optimize');
    const depthCapture = ref(spec.depth, 'depth'), poseCapture = ref(spec.pose, 'pose');
    // Optional rotation prior: an orientation-only stream (Orin /arkit/pose = D455 Madgwick).
    let imuCapture = null;
    try { if (spec.imu?.id && typeof spec.imu.topic === 'string') { const c = getCapture(spec.imu.id); if (c.kind === 'mcap' || (c.kind === 'bag' && mcapFor)) imuCapture = c; } } catch {}
    // Optional raw sensor depth (drift check): splits the pose term from the depth-consistency term.
    let sensorCapture = null;
    try { if (spec.sensorDepth?.id && typeof spec.sensorDepth.topic === 'string') { const c = getCapture(spec.sensorDepth.id); if (c.kind === 'mcap' || (c.kind === 'bag' && mcapFor)) sensorCapture = c; } } catch {}
    const sig = {depth: fileSignature(depthCapture.path), pose: fileSignature(poseCapture.path)};
    const id = randomUUID(), outDir = path.join(root, id), controller = new AbortController();
    const label = {drift: 'Drift check', refine: 'ICP refinement', optimize: 'Loop closure'}[mode];
    const job = {id, kind: 'slam-refine', mode, state: 'processing', stage: `${label} · queued`, started: new Date().toISOString(),
      input: {depth: {id: depthCapture.id, topic: spec.depth.topic}, pose: {id: poseCapture.id, topic: spec.pose.topic, metric: !!spec.pose.metric, scale: spec.pose.scale ?? null, label: spec.pose.label || null}}};
    jobs.set(id, job); controllers.set(id, controller);
    const task = Promise.resolve().then(async () => {
      try {
        controller.signal.throwIfAborted();
        const conv = {signal: controller.signal, onProgress: p => { if (p.stage) job.stage = p.stage; }};
        const depthIn = await readable(depthCapture, spec.depth.topic, 'depth', conv), poseIn = await readable(poseCapture, spec.pose.topic, 'pose', conv);
        // Optional inputs never fail the job: a bag that cannot serve them just drops the prior.
        const optional = async (c, topic, role) => { if (!c) return null; try { return await readable(c, topic, role, conv); } catch (e) { if (controller.signal.aborted) throw e; return null; } };
        const imu = await optional(imuCapture, spec.imu?.topic, null), sensorDepth = await optional(sensorCapture, spec.sensorDepth?.topic, 'depth');
        const bridge = await bridgePoseClock({depthCapture, depthIn, poseCapture, poseIn, file: path.join(root, `${id}-pose-header-clock.mcap`), conv});
        if (bridge) { poseIn.path = bridge.path; job.notes = [bridge.note]; }
        job.stage = `${label} · reading inputs`;
        const result = await run({mode, outDir, options: spec.options || {}, signal: controller.signal,
          depth: depthIn,
          imu, sensorDepth,
          pose: {path: poseIn.path, topic: spec.pose.topic, metric: !!spec.pose.metric, scale: spec.pose.scale, label: spec.pose.label || spec.pose.topic, convention: spec.pose.convention === 'arkit' ? 'arkit' : 'optical'},
          onProgress: p => { if (p.stage) job.stage = p.stage; if (p.completed != null) job.completed = p.completed; if (p.total != null) job.total = p.total; }});
        controller.signal.throwIfAborted();
        if (!sameFileSignature(fileSignature(depthCapture.path),sig.depth) || !sameFileSignature(fileSignature(poseCapture.path),sig.pose)) throw Error('An input recording changed during the SLAM job');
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
