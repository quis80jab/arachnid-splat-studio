/**
 * OUTPUT records — "where do I check the result of this stage?"
 *
 * Every stage in this app already writes evidence to disk: sentinels, audits,
 * assembler reports, trainer logs, PLY headers. Until now none of it reached
 * the UI, which showed the node's *declared* gate string and nothing about
 * whether the gate was met. This module reads what is actually there and
 * normalises it into one record per node.
 *
 * Two rules hold everywhere below:
 *   - A number is reported only when a file on disk carries it. Anything
 *     unmeasured is `null` with a `reason` naming what is missing and where it
 *     would have come from.
 *   - A gate verdict is `pass` only when every clause this app can check
 *     passed. A clause nothing measures makes the verdict `partial`, never a
 *     quiet `pass`.
 */
import fs from "node:fs";
import path from "node:path";
import { ARTIFACT_BINDINGS, resolveBindings } from "./runners.mjs";
import { readImagesBin } from "./colmap-bin.mjs";
import { grayStats } from "./png-gray.mjs";

export const OUTPUT_VERSION = 1;

/** Sentinel names a node earns, in the order deriveNodeState() checks them. */
export function doneAliases(node) {
  return [
    node.run,
    node.id,
    node.id === "video-ingest" ? "frames" : null,
    node.id === "poses" ? "colmap" : null,
    node.id === "georef" ? "geo" : null,
  ].filter(Boolean);
}

export function artifactKind(rel) {
  const ext = path.extname(String(rel)).toLowerCase();
  if (ext === ".ply" || ext === ".spz" || ext === ".sog") return "ply";
  if (ext === ".png" || ext === ".jpg" || ext === ".jpeg") return "image";
  if (ext === ".json") return "json";
  if (ext === ".log" || ext === ".txt") return "log";
  if (ext === ".mcap") return "mcap";
  if (ext === ".bag") return "bag";
  if (ext === ".mov" || ext === ".mp4" || ext === ".m4v" || ext === ".webm") return "video";
  if (ext === ".srt") return "text";
  if (ext === ".licht" || ext === ".bin" || ext === ".db") return "binary";
  return "binary";
}

function statOf(siteDir, rel) {
  try {
    const st = fs.statSync(path.join(siteDir, rel));
    if (!st.isFile()) return null;
    return { path: rel, bytes: st.size, mtime: st.mtime.toISOString(), kind: artifactKind(rel) };
  } catch {
    return null;
  }
}

function readJsonSafe(file) {
  try {
    return JSON.parse(fs.readFileSync(file, "utf8"));
  } catch {
    return null;
  }
}

function countFiles(dir, re = /./) {
  try {
    return fs.readdirSync(dir).filter((name) => re.test(name)).length;
  } catch {
    return null;
  }
}

function median(values) {
  const sorted = values.filter(Number.isFinite).slice().sort((a, b) => a - b);
  if (!sorted.length) return null;
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

// ---------------------------------------------------------------------------
// Pure parsers (no fs) — the pieces the tests pin down.
// ---------------------------------------------------------------------------

/** A PLY header prefix → {format, vertexCount, properties}. Null when it is not a PLY. */
export function parsePlyHeader(bufferOrText) {
  const text = Buffer.isBuffer(bufferOrText) ? bufferOrText.toString("latin1") : String(bufferOrText);
  if (!/^ply\s/.test(text)) return null;
  const end = text.indexOf("end_header");
  const head = end >= 0 ? text.slice(0, end) : text;
  const format = /^format\s+(\S+)/m.exec(head)?.[1] || null;
  const vertex = /^element\s+vertex\s+(\d+)/m.exec(head);
  const properties = [...head.matchAll(/^property\s+\S+\s+(\S+)/gm)].map((m) => m[1]);
  return {
    format,
    vertexCount: vertex ? Number(vertex[1]) : null,
    properties,
    complete: end >= 0,
  };
}

const ANSI = /\[[0-9;]*m/g;

/**
 * LichtFeld Studio's headless log → the numbers a run is judged by.
 *
 * The batch wrapper brackets each run with `==== RUN <iters> START/DONE ====`,
 * the trainer prints one `PSNR: … SSIM: … #GS: …` per evaluation, checkpoints
 * report their gaussian count and iteration, and the run ends with
 * `* Training completed in <s>s` / `* Final splats: <n>`. Everything else —
 * per-image undistort spam, the progress bar's carriage returns — is ignored.
 */
export function parseLichtfeldLog(text) {
  const clean = String(text).replace(ANSI, "");
  const runs = [];
  for (const m of clean.matchAll(/^={3,}(.+?)={3,}\s*$/gm)) {
    const line = m[1].trim();
    const iters = /\bRUN\s+(\d+)/i.exec(line);
    const exit = /exit=(-?\d+)/.exec(line);
    runs.push({
      label: line,
      iters: iters ? Number(iters[1]) : null,
      phase: /\b(DONE|COMPLETE|FINISHED)\b/i.test(line) ? "done" : "start",
      exit: exit ? Number(exit[1]) : null,
    });
  }
  const evals = [...clean.matchAll(
    /PSNR:\s*([0-9.]+),\s*SSIM:\s*([0-9.]+)(?:,\s*Time:\s*([0-9.]+)s\/image)?(?:,\s*#GS:\s*(\d+))?/g
  )].map((m) => ({
    psnr: Number(m[1]),
    ssim: Number(m[2]),
    secondsPerImage: m[3] ? Number(m[3]) : null,
    gaussians: m[4] ? Number(m[4]) : null,
  }));
  const checkpoints = [...clean.matchAll(/\((\d+)\s+Gaussians,\s*iter\s+(\d+)\)/g)].map((m) => ({
    gaussians: Number(m[1]),
    iter: Number(m[2]),
  }));
  const completions = [...clean.matchAll(/Training completed in\s+([0-9.]+)s(?:\s*\(avg\s+([0-9.]+)\s*iter\/s\))?/g)].map(
    (m) => ({ seconds: Number(m[1]), itersPerSecond: m[2] ? Number(m[2]) : null })
  );
  const finalSplats = [...clean.matchAll(/\*\s*Final splats:\s*(\d+)/g)].map((m) => Number(m[1]));
  const errors = [...clean.matchAll(/^.*\[(?:error|critical)\].*$/gim)].map((m) => m[0].trim()).slice(-20);
  const failedRuns = runs.filter((r) => r.phase === "done" && r.exit != null && r.exit !== 0);
  return {
    runs,
    evals,
    checkpoints,
    completions,
    finalSplats,
    errors,
    lastEval: evals.at(-1) || null,
    wallSeconds: completions.length ? completions.reduce((a, b) => a + b.seconds, 0) : null,
    lastRunSeconds: completions.at(-1)?.seconds ?? null,
    failedRuns,
    ok: failedRuns.length === 0 && (completions.length > 0 || checkpoints.length > 0),
  };
}

/**
 * `gs-8000.ply` → 8000, `dji0014-0829.ply` → null.
 *
 * A trailing number is only an iteration when the name says so: either a
 * checkpoint prefix, or an underscore before the digits the way
 * `<site>_30000.ply` writes it. A site named after a date is not iteration 829.
 */
export function checkpointIter(name) {
  const base = String(name).split("/").pop();
  const prefixed = /^(?:gs|iter|iteration|point_cloud|splat|ckpt|checkpoint)[-_]?(\d+)\.ply$/i.exec(base);
  if (prefixed) return Number(prefixed[1]);
  const suffixed = /_(\d{4,})\.ply$/i.exec(base);
  return suffixed ? Number(suffixed[1]) : null;
}

/** Checkpoint PLYs → the growth curve, ascending by iteration. */
export function growthCurve(entries) {
  return entries
    .filter((e) => Number.isFinite(e.iter) && Number.isFinite(e.gaussians))
    .sort((a, b) => a.iter - b.iter);
}

// ---------------------------------------------------------------------------
// Gate evaluation
// ---------------------------------------------------------------------------

function metric(key, label, value, extra = {}) {
  return { key, label, value: value ?? null, unit: null, ok: null, reason: null, ...extra };
}

/** Roll clause outcomes into one verdict, never upgrading an unchecked clause. */
function verdictFrom(metrics, { ran, unchecked = [] }) {
  if (!ran) return { verdict: "not-run", reason: "this stage has not produced its artifacts yet" };
  const checked = metrics.filter((m) => m.ok === true || m.ok === false);
  if (checked.some((m) => m.ok === false)) {
    const failed = checked.filter((m) => m.ok === false).map((m) => m.label);
    return { verdict: "fail", reason: `failed: ${failed.join(", ")}` };
  }
  if (unchecked.length) {
    return {
      verdict: "partial",
      reason: `${checked.length} clause${checked.length === 1 ? "" : "s"} passed · unchecked: ${unchecked.join("; ")}`,
    };
  }
  if (!checked.length) return { verdict: "partial", reason: "nothing on disk carries this gate's numbers" };
  return { verdict: "pass", reason: `${checked.length} clause${checked.length === 1 ? "" : "s"} passed` };
}

function gateVideoIngest(siteDir) {
  const frames = readJsonSafe(path.join(siteDir, "meta", "frames.json"));
  const images = countFiles(path.join(siteDir, "images"), /\.(jpg|jpeg|png)$/i);
  const metrics = [
    metric("images", "images/ frames on disk", images, { unit: "frames" }),
    metric("manifest", "meta/frames.json entries", Array.isArray(frames?.frames) ? frames.frames.length : null, {
      unit: "frames",
      reason: frames ? null : "meta/frames.json is missing or unparseable",
    }),
  ];
  const ran = Boolean(images) || Boolean(frames);
  return {
    metrics,
    evidence: ["images/", "meta/frames.json"],
    ...(ran ? { verdict: "no-gate", reason: "this stage declares no gate — the counts are the evidence" } : verdictFrom(metrics, { ran })),
  };
}

function gateMcapMerge(siteDir) {
  const reportPath = path.join(siteDir, "inputs", "assembled.report.json");
  const report = readJsonSafe(reportPath);
  if (!report) {
    return {
      metrics: [],
      evidence: ["inputs/assembled.report.json"],
      verdict: "not-run",
      reason: "no inputs/assembled.report.json — the assembler has not run in this site",
      detail: null,
    };
  }
  const topics = (report.verified?.topics || report.topics || []).map((t) => ({
    topic: t.topic || t.name || String(t),
    count: Number(t.count ?? t.messageCount ?? 0) || 0,
    schema: t.schema || null,
  }));
  const poseCount = topics.filter((t) => /pose/i.test(t.topic)).reduce((a, t) => a + t.count, 0);
  const metrics = [
    metric("reopen", "reopened through the app's own reader", report.verified?.ok === true, {
      ok: report.verified?.ok === true,
      reason: report.verified?.ok === true ? null : (report.verified?.issues || []).join("; ") || "verify block missing",
    }),
    metric("pose", "pose messages", poseCount, {
      unit: "msgs",
      ok: poseCount > 0,
      reason: poseCount > 0 ? null : "no pose channel in the assembled MCAP",
    }),
    metric("chunks", "indexed chunks", Number(report.verified?.chunkCount) || null, { unit: "chunks" }),
    metric("t0", "time base", report.t0_source || report.provenance?.t0_source || null, {
      reason: report.t0_source || report.provenance?.t0_source ? null : "the report carries no t0_source",
    }),
  ];
  return {
    metrics,
    evidence: ["inputs/assembled.report.json"],
    detail: { topics },
    ...verdictFrom(metrics, { ran: true }),
  };
}

function gatePoses(siteDir) {
  const models = [];
  const sparseRoot = path.join(siteDir, "sparse");
  try {
    for (const name of fs.readdirSync(sparseRoot)) {
      if (fs.existsSync(path.join(sparseRoot, name, "images.bin"))) models.push(name);
    }
  } catch {
    /* no sparse tree yet */
  }
  let registered = null;
  let registerError = null;
  if (models.length) {
    try {
      registered = readImagesBin(path.join(sparseRoot, models[0], "images.bin")).count;
    } catch (error) {
      registerError = String(error.message || error);
    }
  }
  const total =
    countFiles(path.join(siteDir, "images"), /\.(jpg|jpeg|png)$/i) ||
    (readJsonSafe(path.join(siteDir, "meta", "frames.json"))?.frames?.length ?? null);
  const ratio = registered != null && total ? registered / total : null;
  const metrics = [
    metric("registered", "registered images", registered, {
      unit: "images",
      reason: registerError || (models.length ? null : "no sparse/*/images.bin"),
    }),
    metric("ratio", "registration ratio ≥ 0.95", ratio, {
      unit: "ratio",
      ok: ratio == null ? null : ratio >= 0.95,
      reason: ratio == null ? "needs both a sparse model and an images/ count" : `${registered} of ${total}`,
    }),
    metric("models", "reconstructed models = 1", models.length || null, {
      unit: "models",
      ok: models.length ? models.length === 1 : null,
      reason: models.length ? null : "no model directory under sparse/",
    }),
    metric("reproj", "mean reprojection error ≤ 1.2 px", null, {
      unit: "px",
      reason: "COLMAP keeps it in the mapper's stdout, not in the binary model — this app does not capture that log",
    }),
  ];
  return {
    metrics,
    evidence: ["sparse/0/images.bin", "images/"],
    detail: { models },
    ...verdictFrom(metrics, {
      ran: models.length > 0,
      unchecked: ["mean reprojection error (not written to disk)"],
    }),
  };
}

function gateGeoref(siteDir) {
  const geo = readJsonSafe(path.join(siteDir, "meta", "geo.json"));
  if (!geo) {
    return { metrics: [], evidence: ["meta/geo.json"], verdict: "not-run", reason: "no meta/geo.json" };
  }
  const mean = Number(geo.enu_alignment?.mean_m);
  const metrics = [
    metric("enu", "ENU alignment mean ≤ 4 m", Number.isFinite(mean) ? mean : null, {
      unit: "m",
      ok: Number.isFinite(mean) ? mean <= 4 : null,
      reason: Number.isFinite(mean) ? null : "geo.json carries no enu_alignment.mean_m",
    }),
    metric("median", "ENU alignment median", Number(geo.enu_alignment?.median_m) || null, { unit: "m" }),
    metric("max", "ENU alignment max error", Number(geo.enu_alignment?.max_error_m) || null, { unit: "m" }),
    metric("scale", "scale source", geo.scale_source || null, {
      ok: geo.scale_source ? geo.scale_source !== "none" : null,
      reason: geo.scale_source ? null : "geo.json carries no scale_source",
    }),
    metric("origin", "ENU origin", Array.isArray(geo.enu_origin_llh) ? geo.enu_origin_llh.map((v) => Number(v.toFixed?.(6) ?? v)).join(", ") : null, {
      reason: Array.isArray(geo.enu_origin_llh) ? null : "geo.json carries no enu_origin_llh",
    }),
  ];
  return { metrics, evidence: ["meta/geo.json"], ...verdictFrom(metrics, { ran: true }) };
}

/**
 * Depth validity is measured, not counted: a frame can exist and be empty.
 * `sampleFrames` PNGs are decoded (strided) so this stays a few tens of ms.
 */
export function depthValidity(siteDir, { sampleFrames = 3, pixelStride = 7, confGate = 32 } = {}) {
  const depthDir = path.join(siteDir, "depth");
  const confDir = path.join(siteDir, "conf");
  let names = [];
  try {
    names = fs.readdirSync(depthDir).filter((n) => /\.png$/i.test(n)).sort();
  } catch {
    return null;
  }
  if (!names.length) return null;
  const picks = [];
  const step = Math.max(1, Math.floor(names.length / Math.max(1, sampleFrames)));
  for (let i = 0; i < names.length && picks.length < sampleFrames; i += step) picks.push(names[i]);
  const samples = [];
  for (const name of picks) {
    try {
      const depth = grayStats(path.join(depthDir, name), { stride: pixelStride });
      let conf = null;
      if (fs.existsSync(path.join(confDir, name))) {
        conf = grayStats(path.join(confDir, name), { atLeast: confGate, stride: pixelStride });
      }
      samples.push({
        name,
        width: depth.width,
        height: depth.height,
        validFraction: depth.nonZeroFraction,
        maxMm: depth.max,
        confPassFraction: conf ? conf.atLeastFraction : null,
        confMean: conf ? conf.mean : null,
      });
    } catch (error) {
      samples.push({ name, error: String(error.message || error) });
    }
  }
  const good = samples.filter((s) => Number.isFinite(s.validFraction));
  if (!good.length) return { samples, sampled: picks.length, of: names.length, validFraction: null, confPassFraction: null, confGate, pixelStride };
  return {
    samples,
    sampled: good.length,
    of: names.length,
    pixelStride,
    confGate,
    validFraction: good.reduce((a, s) => a + s.validFraction, 0) / good.length,
    confPassFraction: median(good.map((s) => s.confPassFraction)),
  };
}

function gateDepth(siteDir, params = {}) {
  const audit = readJsonSafe(path.join(siteDir, "meta", "depth-audit.json"));
  const frames = readJsonSafe(path.join(siteDir, "meta", "frames.json"))?.frames || [];
  const fitted = frames.filter((f) => Number.isFinite(f?.a) && Number.isFinite(f?.b));
  const depthPngs = countFiles(path.join(siteDir, "depth"), /\.png$/i);
  const confPngs = countFiles(path.join(siteDir, "conf"), /\.png$/i);
  const ran = Boolean(depthPngs) || Boolean(audit);
  const validity = ran ? depthValidity(siteDir, { confGate: Number(params.confGate ?? params.confPct ?? 32) }) : null;
  const inlierRatios = fitted
    .map((f) => (f.depth_fit?.total ? f.depth_fit.inliers / f.depth_fit.total : null))
    .filter(Number.isFinite);
  const rms = fitted.map((f) => f.depth_fit?.rms_m).filter(Number.isFinite);
  const metrics = [
    metric("depthPngs", "depth/ PNGs", audit?.depthPngs ?? depthPngs, { unit: "frames" }),
    metric("confPngs", "conf/ PNGs", audit?.confPngs ?? confPngs, { unit: "frames" }),
    metric("fitted", "frames with a metric affine", audit?.fitted ?? (fitted.length || null), {
      unit: "frames",
      ok: (audit?.fitted ?? fitted.length) > 0,
      reason: fitted.length ? `${fitted.length} of ${frames.length} manifest frames carry (a, b)` : "no frame carries a finite (a, b)",
    }),
    metric("refused", "frames the tool refused", audit?.refused ?? null, {
      unit: "frames",
      reason: audit ? null : "meta/depth-audit.json is absent — this depth run was not installed by this app",
    }),
    metric("validity", "valid depth pixels", validity?.validFraction ?? null, {
      unit: "fraction",
      reason: validity
        ? `measured over ${validity.sampled} of ${validity.of} frames at 1/${validity.pixelStride} pixels`
        : "no depth/ PNGs to measure",
    }),
    metric("confPass", `conf ≥ ${validity?.confGate ?? 32}`, validity?.confPassFraction ?? null, {
      unit: "fraction",
      reason: validity?.confPassFraction == null ? "no conf/ PNG beside the sampled depth frames" : null,
    }),
    metric("inliers", "median affine inlier ratio", median(inlierRatios), { unit: "ratio" }),
    metric("fitRms", "median affine fit RMS", median(rms), {
      unit: "m",
      reason: "this is the depth↔COLMAP affine residual over the whole scene, not the gate's wall RMS",
    }),
  ];
  return {
    metrics,
    evidence: ["meta/depth-audit.json", "meta/frames.json", "depth/", "conf/"],
    detail: { validity },
    ...verdictFrom(metrics, {
      ran,
      unchecked: ["wall RMS ≤ 0.15 m — no wall reference is measured anywhere in this site"],
    }),
  };
}

function trainCheckpoints(siteDir) {
  const out = [];
  const trainDir = path.join(siteDir, "train");
  const roots = [
    { dir: trainDir, prefix: "train/" },
    { dir: siteDir, prefix: "" },
  ];
  for (const { dir, prefix } of roots) {
    let names = [];
    try {
      names = fs.readdirSync(dir).filter((n) => /\.ply$/i.test(n));
    } catch {
      continue;
    }
    for (const name of names) {
      const full = path.join(dir, name);
      let header = null;
      try {
        const fd = fs.openSync(full, "r");
        const head = Buffer.alloc(2048);
        const read = fs.readSync(fd, head, 0, head.length, 0);
        fs.closeSync(fd);
        header = parsePlyHeader(head.subarray(0, read));
      } catch {
        header = null;
      }
      const st = statOf(siteDir, path.posix.join(prefix, name));
      out.push({
        path: prefix + name,
        iter: checkpointIter(name),
        gaussians: header?.vertexCount ?? null,
        splat: Boolean(header?.properties?.includes("f_dc_0")),
        bytes: st?.bytes ?? null,
        mtime: st?.mtime ?? null,
      });
    }
  }
  return out.sort((a, b) => (a.iter ?? Infinity) - (b.iter ?? Infinity) || a.path.localeCompare(b.path));
}

function findTrainLog(siteDir) {
  const candidates = ["lichtfeld.log", "train/lichtfeld.log", "train/train.log"];
  for (const rel of candidates) {
    const full = path.join(siteDir, rel);
    if (fs.existsSync(full)) return { rel, full };
  }
  try {
    const hit = fs.readdirSync(siteDir).find((n) => /^lichtfeld.*\.log$/i.test(n));
    if (hit) return { rel: hit, full: path.join(siteDir, hit) };
  } catch {
    /* no site dir */
  }
  return null;
}

const MAX_LOG_BYTES = 8 * 1024 * 1024;

function readLogText(full) {
  const st = fs.statSync(full);
  if (st.size <= MAX_LOG_BYTES) return { text: fs.readFileSync(full, "utf8"), truncated: false, bytes: st.size };
  const fd = fs.openSync(full, "r");
  const buf = Buffer.alloc(MAX_LOG_BYTES);
  fs.readSync(fd, buf, 0, MAX_LOG_BYTES, st.size - MAX_LOG_BYTES);
  fs.closeSync(fd);
  return { text: buf.toString("utf8"), truncated: true, bytes: st.size };
}

function gateTrain(siteDir) {
  const checkpoints = trainCheckpoints(siteDir);
  const splats = checkpoints.filter((c) => c.splat || c.gaussians);
  const curve = growthCurve(checkpoints.filter((c) => c.iter != null));
  const logFile = findTrainLog(siteDir);
  let log = null;
  let logRel = null;
  let logBytes = null;
  if (logFile) {
    try {
      const read = readLogText(logFile.full);
      log = parseLichtfeldLog(read.text);
      logRel = logFile.rel;
      logBytes = read.bytes;
    } catch (error) {
      log = null;
      logRel = logFile.rel;
      logBytes = String(error.message || error);
    }
  }
  const finalGaussians = log?.finalSplats?.at(-1) ?? curve.at(-1)?.gaussians ?? null;
  const ran = splats.length > 0 || Boolean(log);
  const metrics = [
    metric("checkpoints", "checkpoint PLYs", checkpoints.length || null, { unit: "files" }),
    metric("gaussians", "gaussians in the final checkpoint", finalGaussians, {
      unit: "splats",
      ok: finalGaussians == null ? null : finalGaussians > 0,
      reason:
        finalGaussians == null
          ? "no PLY header and no `Final splats:` line"
          : "the gate names a gaussian floor but declares no number — this is the measured count",
    }),
    metric("psnr", "PSNR (last evaluation)", log?.lastEval?.psnr ?? null, {
      unit: "dB",
      reason: log ? (log.lastEval ? null : "the log has no PSNR line") : "no trainer log in this site",
    }),
    metric("ssim", "SSIM (last evaluation)", log?.lastEval?.ssim ?? null, { unit: null }),
    metric("wall", "last run wall time", log?.lastRunSeconds ?? null, {
      unit: "s",
      reason: log?.lastRunSeconds == null ? "the log has no `Training completed in` line" : "the last run in this log",
    }),
    metric("wallAll", "wall time, every run in this log", log?.wallSeconds ?? null, {
      unit: "s",
      reason: log?.completions?.length ? `${log.completions.length} run(s)` : null,
    }),
    metric("exit", "every run exited 0", log ? log.failedRuns.length === 0 : null, {
      ok: log ? log.failedRuns.length === 0 : null,
      reason: log
        ? log.failedRuns.length
          ? log.failedRuns.map((r) => r.label).join("; ")
          : `${log.runs.filter((r) => r.phase === "done" && /\bRUN\b/i.test(r.label)).length} run(s) done`
        : "no trainer log in this site",
    }),
  ];
  return {
    metrics,
    evidence: [logRel, "train/*.ply"].filter(Boolean),
    detail: {
      checkpoints,
      curve,
      log: log
        ? {
            file: logRel,
            bytes: logBytes,
            runs: log.runs,
            evals: log.evals,
            completions: log.completions,
            errors: log.errors,
          }
        : { file: logRel, bytes: logBytes, note: "no trainer log found in this site" },
    },
    ...verdictFrom(metrics, {
      ran,
      unchecked: log?.lastEval ? [] : ["PSNR — no evaluation line in any trainer log"],
    }),
  };
}

function gateMesh(siteDir) {
  const audit = readJsonSafe(path.join(siteDir, "mesh", "audit.json"));
  const meta = readJsonSafe(path.join(siteDir, "mesh", "mesh.meta.json"));
  const ply = statOf(siteDir, "mesh/mesh.ply") || statOf(siteDir, "mesh/preview.ply");
  if (!audit && !ply) {
    return { metrics: [], evidence: ["mesh/audit.json", "mesh/mesh.ply"], verdict: "not-run", reason: "no mesh/ output" };
  }
  const metrics = [
    metric("ply", "mesh PLY", ply?.path || audit?.output?.ply || null, {
      ok: Boolean(ply),
      reason: ply ? `${ply.bytes} bytes` : "audit names a PLY that is not on disk",
    }),
    metric("preview", "preview reducer, not a TSDF surface", audit?.preview === true ? "yes" : audit ? "no" : null, {
      reason: audit ? null : "no mesh/audit.json",
    }),
    metric("vertices", "vertices", audit?.output?.vertexCount ?? meta?.verts ?? null, { unit: "verts" }),
    metric("tris", "triangles", meta?.tris ?? audit?.output?.meta?.tris ?? null, { unit: "tris" }),
    metric("wallRms", "wall RMS ≤ 0.10 m", null, { unit: "m", reason: "nothing in the mesh tree measures a wall reference" }),
    metric("chamfer", "chamfer ≤ 5 cm", null, { unit: "m", reason: "no ground-truth surface is registered in this site" }),
  ];
  return {
    metrics,
    evidence: ["mesh/audit.json", "mesh/mesh.meta.json"],
    detail: { audit, meta },
    ...verdictFrom(metrics, {
      ran: true,
      unchecked: ["wall RMS ≤ 0.10 m", "chamfer ≤ 5 cm"],
    }),
  };
}

function gateThermal(siteDir) {
  const files = countFiles(path.join(siteDir, "thermal"), /./);
  const metrics = [metric("files", "thermal/ files", files, { unit: "files" })];
  if (!files) return { metrics, evidence: ["thermal/"], verdict: "not-run", reason: "thermal/ is empty or absent" };
  return { metrics, evidence: ["thermal/"], verdict: "no-gate", reason: "this stage declares no gate" };
}

function gateSegment(siteDir) {
  const summary = readJsonSafe(path.join(siteDir, "seg", "summary.json"));
  const overlay = readJsonSafe(path.join(siteDir, "seg", "overlay-meta.json"));
  const modela = readJsonSafe(path.join(siteDir, "modela.json"));
  const ran = Boolean(summary || overlay || modela);
  const classes = summary?.classes || summary?.counts || modela?.classes || null;
  const classRows = classes && typeof classes === "object" && !Array.isArray(classes)
    ? Object.entries(classes).map(([name, count]) => ({ name, count: Number(count) || 0 }))
    : Array.isArray(classes)
      ? classes.map((c) => ({ name: c.name || c.class || String(c), count: Number(c.count ?? c.n ?? 0) || 0 }))
      : [];
  const metrics = [
    metric("model", "model", summary?.model || overlay?.model || modela?.model || null, {
      reason: ran ? null : "no seg/summary.json, seg/overlay-meta.json, or modela.json",
    }),
    metric("stub", "mac stub overlay", overlay?.note ? "yes" : summary ? "no" : null, {
      reason: overlay?.note || null,
    }),
    metric("detections", "detections", summary?.detections ?? (classRows.reduce((a, r) => a + r.count, 0) || null), {
      unit: "boxes",
      reason: classRows.length ? null : "no per-class counts written",
    }),
  ];
  if (!ran) return { metrics, evidence: ["seg/summary.json"], verdict: "not-run", reason: "no segment output" };
  return {
    metrics,
    evidence: ["seg/summary.json", "seg/overlay-meta.json", "modela.json"].filter((rel) =>
      fs.existsSync(path.join(siteDir, rel))
    ),
    detail: { classes: classRows, summary },
    verdict: "partial",
    reason: "the gate is an operator class review — no file in this site records that it happened",
  };
}

function gateViewer(siteDir) {
  const geo = readJsonSafe(path.join(siteDir, "meta", "geo.json"));
  const source = geo?.scale_source ?? null;
  const metrics = [
    metric("scale", "scale_source ≠ none", source, {
      ok: source == null ? null : source !== "none",
      reason: source == null ? "no meta/geo.json — run georef" : null,
    }),
  ];
  return { metrics, evidence: ["meta/geo.json"], ...verdictFrom(metrics, { ran: Boolean(geo) }) };
}

const GATES = {
  "video-ingest": gateVideoIngest,
  "mcap-merge": gateMcapMerge,
  poses: gatePoses,
  georef: gateGeoref,
  depth: gateDepth,
  train: gateTrain,
  mesh: gateMesh,
  thermal: gateThermal,
  segment: gateSegment,
  viewer: gateViewer,
};

/** Evaluate one stage's gate against what its tools actually wrote. */
export function evaluateGate(siteDir, node) {
  const fn = GATES[node.id];
  const base = { id: node.gate || null, metrics: [], evidence: [], detail: null, verdict: "unknown", reason: "no gate reader for this stage" };
  if (!fn) return base;
  let result;
  try {
    result = fn(siteDir, node.params || {});
  } catch (error) {
    return { ...base, verdict: "unknown", reason: `gate read failed: ${error.message || error}` };
  }
  return { ...base, ...result, id: node.gate || null };
}

// ---------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------

/**
 * Job records on disk. `/api/dispatch/submit` writes `<id>.json` beside
 * `<id>.log` so a log can still be attributed to a node after a restart —
 * without it the jobs directory is a pile of anonymous text.
 */
export function readJobRecords(jobDir) {
  let names = [];
  try {
    names = fs.readdirSync(jobDir);
  } catch {
    return [];
  }
  const out = [];
  for (const name of names) {
    if (!name.endsWith(".json")) continue;
    const record = readJsonSafe(path.join(jobDir, name));
    if (!record?.id) continue;
    const logPath = path.join(jobDir, `${record.id}.log`);
    let logBytes = null;
    let logMtime = null;
    try {
      const st = fs.statSync(logPath);
      logBytes = st.size;
      logMtime = st.mtime.toISOString();
    } catch {
      /* the log may not exist yet */
    }
    out.push({ ...record, logBytes, logMtime, logFile: logPath });
  }
  return out.sort((a, b) => String(b.createdAt || "").localeCompare(String(a.createdAt || "")));
}

/** Last `lines` lines of a job log, without reading a huge file into memory. */
export function tailFile(file, lines = 60, maxBytes = 256 * 1024) {
  let st;
  try {
    st = fs.statSync(file);
  } catch {
    return null;
  }
  const start = Math.max(0, st.size - maxBytes);
  const fd = fs.openSync(file, "r");
  const buf = Buffer.alloc(st.size - start);
  fs.readSync(fd, buf, 0, buf.length, start);
  fs.closeSync(fd);
  const text = buf.toString("utf8");
  const all = (start > 0 ? text.slice(text.indexOf("\n") + 1) : text).split("\n");
  while (all.length && all.at(-1) === "") all.pop();
  return { lines: all.slice(-lines), total: all.length, truncated: start > 0, bytes: st.size };
}

function jobForNode(records, nodeId, live = []) {
  const liveHit = live.find((j) => j.nodeId === nodeId && /running|queued/.test(j.status || ""));
  if (liveHit) return liveHit;
  return records.find((r) => r.nodeId === nodeId) || null;
}

// ---------------------------------------------------------------------------
// Records
// ---------------------------------------------------------------------------

function sentinelFor(siteDir, node) {
  for (const alias of doneAliases(node)) {
    const file = path.join(siteDir, `.${alias}.done`);
    try {
      const st = fs.statSync(file);
      const text = fs.readFileSync(file, "utf8").trim();
      const stamped = text && !Number.isNaN(Date.parse(text)) ? new Date(text).toISOString() : null;
      return { flag: `.${alias}.done`, at: stamped || st.mtime.toISOString(), source: stamped ? "file contents" : "file mtime" };
    } catch {
      /* try the next alias */
    }
  }
  return null;
}

const ARTIFACT_LIST_CAP = 40;

function artifactsFor(siteDir, nodeId, bindings) {
  const post = bindings?.post || resolveBindings(siteDir, nodeId).post;
  const stats = post.map((rel) => statOf(siteDir, rel)).filter(Boolean);
  stats.sort((a, b) => b.mtime.localeCompare(a.mtime) || a.path.localeCompare(b.path));
  const groups = new Map();
  for (const entry of stats) {
    const dir = entry.path.includes("/") ? entry.path.slice(0, entry.path.lastIndexOf("/")) : ".";
    const key = `${dir}\0${entry.kind}`;
    const group = groups.get(key) || { dir, kind: entry.kind, count: 0, bytes: 0, newest: null };
    group.count += 1;
    group.bytes += entry.bytes;
    if (!group.newest || entry.mtime > group.newest) group.newest = entry.mtime;
    groups.set(key, group);
  }
  return {
    files: stats.slice(0, ARTIFACT_LIST_CAP),
    total: stats.length,
    totalBytes: stats.reduce((a, e) => a + e.bytes, 0),
    truncated: stats.length > ARTIFACT_LIST_CAP,
    groups: [...groups.values()].sort((a, b) => b.bytes - a.bytes),
  };
}

function statusFor({ node, sentinel, artifacts, job }) {
  if (job && /running|queued/.test(job.status || "")) return "running";
  if (job && job.status === "failed") {
    const failedAt = job.finishedAt || job.createdAt || "";
    if (!sentinel?.at || sentinel.at < failedAt) return "failed";
  }
  if (sentinel) return "done";
  if (node.id === "viewer" && artifacts.files.some((f) => f.kind === "ply")) return "ready";
  if (node.id === "train" && artifacts.files.some((f) => f.kind === "ply")) return "done";
  if (artifacts.total > 0) return "ready";
  return "idle";
}

/**
 * One node's OUTPUT record. `jobs` is the server's live job map values; the
 * on-disk records fill in for anything from an earlier process.
 */
export function buildOutputRecord(siteDir, node, { jobDir = null, jobs = [], tailLines = 60, bindings = null } = {}) {
  const records = jobDir ? readJobRecords(jobDir) : [];
  const job = jobForNode(records, node.id, jobs);
  const sentinel = sentinelFor(siteDir, node);
  const artifacts = artifactsFor(siteDir, node.id, bindings);
  const gate = evaluateGate(siteDir, node);
  const logFile = job?.logFile || (jobDir && job?.id ? path.join(jobDir, `${job.id}.log`) : null);
  const tail = logFile ? tailFile(logFile, tailLines) : null;
  const startedAt = job?.createdAt || null;
  const finishedAt = job?.finishedAt || null;
  const durationMs =
    startedAt && finishedAt ? Math.max(0, Date.parse(finishedAt) - Date.parse(startedAt)) : null;
  const status = statusFor({ node, sentinel, artifacts, job });
  return {
    version: OUTPUT_VERSION,
    nodeId: node.id,
    label: node.label || node.id,
    where: node.where || null,
    run: node.run || null,
    status,
    sentinel,
    artifacts,
    patterns: ARTIFACT_BINDINGS[node.id] || null,
    gate,
    job: job
      ? {
          id: job.id,
          status: job.status || null,
          where: job.where || null,
          target: job.target || null,
          startedAt,
          finishedAt,
          error: job.error || null,
          logPath: logFile ? path.basename(logFile) : null,
          tail: tail?.lines || [],
          logLines: tail?.total ?? null,
          logBytes: tail?.bytes ?? null,
        }
      : null,
    timings: {
      startedAt,
      finishedAt: finishedAt || sentinel?.at || null,
      durationMs,
      reason:
        durationMs != null
          ? "from this session's job record"
          : sentinel
            ? "no job record for this stage — only the sentinel's timestamp is known"
            : "this stage has not run here",
    },
  };
}

/** Stages in pipeline order: a topological sort of the graph, stable otherwise. */
export function pipelineOrder(graph) {
  const nodes = graph?.nodes || [];
  const index = new Map(nodes.map((n, i) => [n.id, i]));
  const incoming = new Map(nodes.map((n) => [n.id, 0]));
  const out = new Map(nodes.map((n) => [n.id, []]));
  for (const [from, to] of graph?.edges || []) {
    if (!index.has(from) || !index.has(to)) continue;
    incoming.set(to, (incoming.get(to) || 0) + 1);
    out.get(from).push(to);
  }
  const ready = nodes.filter((n) => !incoming.get(n.id)).map((n) => n.id);
  const order = [];
  const seen = new Set();
  while (ready.length) {
    ready.sort((a, b) => index.get(a) - index.get(b));
    const id = ready.shift();
    if (seen.has(id)) continue;
    seen.add(id);
    order.push(id);
    for (const next of out.get(id) || []) {
      incoming.set(next, incoming.get(next) - 1);
      if (incoming.get(next) === 0) ready.push(next);
    }
  }
  for (const node of nodes) if (!seen.has(node.id)) order.push(node.id);
  return order.map((id) => nodes.find((n) => n.id === id)).filter(Boolean);
}

/** Every stage's record, in pipeline order, plus a site roll-up. */
export function buildSiteOutput(siteDir, graph, options = {}) {
  const nodes = pipelineOrder(graph);
  const records = nodes.map((node) => buildOutputRecord(siteDir, node, { ...options, tailLines: options.tailLines ?? 12 }));
  const counts = {};
  for (const record of records) counts[record.status] = (counts[record.status] || 0) + 1;
  const gates = {};
  for (const record of records) gates[record.gate.verdict] = (gates[record.gate.verdict] || 0) + 1;
  return {
    version: OUTPUT_VERSION,
    site: siteDir,
    siteName: path.basename(siteDir),
    generatedAt: new Date().toISOString(),
    counts,
    gates,
    nodes: records,
  };
}
