/**
 * Stage runners + LichtFeld config emit + remote dispatch helpers.
 * One submit/sync contract for mac | 2080 | l4 (HANDOFF §4.0).
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { promisify } from "node:util";
import { execFile as execFileCb } from "node:child_process";
import { parseSrtMetadata } from "../public/srt-metadata.js";
import {
  defaultCatalogRoot,
  discoverClips,
  findCaptureDay,
  groupClips,
  materializeGroup,
} from "./ingest-groups.mjs";
import { findSplatPly, reducePlyFile } from "./ply-reduce.mjs";
import { runResplatPass } from "./resplat-pass.mjs";

const execFile = promisify(execFileCb);

export const ENV = {
  splatAllV2:
    process.env.SPLAT_ALL_V2 ||
    "/Users/ben/Library/Mobile Documents/com~apple~CloudDocs/ARACHNID/arachnid-ops/apps/engine/scripts/poses/splat_all_v2.sh",
  lichtfeldBin:
    process.env.LICHTFELD_BIN ||
    process.env.SPLAT_STUDIO_LICHTFELD ||
    "lichtfeld-studio",
  workRoot: process.env.SPLAT_STUDIO_WORK_ROOT || null, // parent of site dirs for splat_all_v2
};

/** Artifact globs / paths relative to site dir — pre/post bindings. */
export const ARTIFACT_BINDINGS = {
  "video-ingest": {
    pre: ["*.mov", "*.mp4", "*.m4v", "*.webm", "*.srt", "inputs/*.mov", "inputs/*.mp4", "inputs/*.m4v", "inputs/*.webm", "inputs/*.srt"],
    post: ["images/**", "meta/frames.json"],
  },
  "mcap-merge": {
    pre: ["*.mcap", "*.bag", "*thermal.bin", "inputs/*.mcap", "inputs/*.bag", "inputs/*thermal.bin", "align-*.json"],
    post: ["scan-preview.mcap", "merged.mcap"],
  },
  poses: {
    pre: ["images/**", "meta/frames.json"],
    post: ["sparse/0/cameras.bin", "sparse/0/images.bin", "sparse/0/points3D.bin"],
  },
  georef: {
    pre: ["sparse/0/**"],
    post: ["meta/geo.json", "sparse_geo/**"],
  },
  depth: {
    pre: ["images/**", "sparse/0/**"],
    post: ["depth/**", "conf/**"],
  },
  train: {
    pre: ["sparse/0/**", "depth/**", "meta/geo.json"],
    post: ["train/**/*.ply", "train/**/*.licht", "train/resplat.ply", "train/resplat.audit.json", "*_30000.ply", "splat*.ply"],
  },
  mesh: {
    pre: ["train/**/*.ply", "splat*.ply", "depth/**", "conf/**", "inputs/*.mcap", "inputs/*.bag"],
    post: ["mesh/**/*.ply", "mesh/audit.json", "mesh/**/*.obj", "*mesh*.ply"],
  },
  thermal: {
    pre: ["mesh/**", "train/**/*.ply"],
    post: ["thermal/**", "*THERMAL*"],
  },
  segment: {
    pre: ["images/**", "inputs/*.mcap", "inputs/*.bag", "modela.json"],
    post: ["seg/**", "modela.json"],
  },
  viewer: {
    pre: ["**/*.ply", "**/*.spz", "**/*.sog"],
    post: ["**/*.ply", "**/*.spz", "**/*.sog"],
  },
};

function captureInputsFromGraph(siteDir) {
  const graphPath = path.join(siteDir, "studio-graph.json");
  if (!fs.existsSync(graphPath)) return [];
  try {
    const graph = JSON.parse(fs.readFileSync(graphPath, "utf8"));
    return (graph.inputs || []).filter((entry) =>
      /\.(mcap|bag)$/i.test(entry.relativePath) || /thermal\.bin$/i.test(entry.relativePath)
    );
  } catch {
    return [];
  }
}

export function applyResplat(siteDir, params = {}, log) {
  if (params.resplatPass === false) return null;
  const src = findSplatPly(siteDir);
  if (!src || /resplat\.ply$/i.test(path.basename(src))) return null;
  const dest = path.join(siteDir, "train", "resplat.ply");
  const thumbsDir = path.join(siteDir, "train", "resplat-thumbs");
  const audit = runResplatPass(src, dest, { thumbsDir, auditPath: path.join(siteDir, "train", "resplat.audit.json") });
  log?.(`resplat ${audit.inputCount} → ${audit.outputCount} · snap ${audit.snapped} · drop ${audit.dropped}`);
  return audit;
}

export function runMeshPreview(siteDir, params, log) {
  const src = findSplatPly(siteDir);
  if (!src) {
    throw new Error("mesh is last in the pipeline — run train (or add a splat PLY) first");
  }
  const dest = path.join(siteDir, "mesh", "preview.ply");
  const reduced = reducePlyFile(src, dest, {
    stride: Number(params.pointStride ?? 8),
    maxPoints: Number(params.maxPoints ?? 80_000),
  });
  const audit = {
    version: 1,
    preview: true,
    where: "mac",
    createdAt: new Date().toISOString(),
    inputs: captureInputsFromGraph(siteDir),
    sourcePly: path.relative(siteDir, src).split(path.sep).join("/"),
    output: {
      ply: "mesh/preview.ply",
      vertexCount: reduced.count,
      sourceCount: reduced.sourceCount,
      stride: reduced.stride,
    },
    models: { depth: "unproject-v1", color: "vertex", thermal: "vertex" },
  };
  fs.mkdirSync(path.join(siteDir, "mesh"), { recursive: true });
  fs.writeFileSync(path.join(siteDir, "mesh", "audit.json"), JSON.stringify(audit, null, 2) + "\n");
  touchDone(siteDir, "mesh");
  log?.(`wrote mesh/preview.ply · ${reduced.count} pts from ${reduced.sourceCount} (stride ${reduced.stride})`);
  return { ok: true, ...reduced, ply: "mesh/preview.ply", audit: "mesh/audit.json" };
}

function runSegmentStub(siteDir, params, log) {
  fs.mkdirSync(path.join(siteDir, "seg"), { recursive: true });
  const meta = {
    model: params.modelVersion || "stub-identity",
    where: "mac",
    createdAt: new Date().toISOString(),
    note: "Mac stub overlay — GPU modelaseg writes modela.json / seg tiles",
  };
  fs.writeFileSync(path.join(siteDir, "seg", "overlay-meta.json"), JSON.stringify(meta, null, 2) + "\n");
  touchDone(siteDir, "segment");
  log?.(`segment mac stub · model=${meta.model}`);
  return { ok: true, stub: true, model: meta.model };
}

export function touchDone(siteDir, stage) {
  fs.mkdirSync(siteDir, { recursive: true });
  fs.writeFileSync(path.join(siteDir, `.${stage}.done`), new Date().toISOString() + "\n");
}

export function emitLichtfeldConfig(siteDir, params = {}) {
  const outName = params.configFile || "lichtfeld-train.json";
  const cfgPath = path.join(siteDir, outName);
  const iters = Number(params.iters ?? 30000);
  const strategy = params.strategy || "mrnf";
  const useDepth = params.useDepthLoss !== false;
  const cfg = {
    _comment:
      "Emitted by Splat Studio. GUI/config-only knobs (lambda_dssim, tv_loss_weight, …) live here — not all are CLI flags.",
    data_path: siteDir,
    output_path: path.join(siteDir, "train"),
    output_name: path.basename(siteDir),
    headless: true,
    optimization: {
      strategy,
      iterations: iters,
      use_depth_loss: useDepth,
      depth_loss_weight: params.depthLossWeight ?? 0.1,
      depth_loss_mode: params.depthLossMode || "l1",
      // Config-only (HANDOFF / training-losses-hookpoints):
      lambda_dssim: params.lambdaDssim ?? 0.2,
      tv_loss_weight: params.tvLossWeight ?? 0,
      opacity_reg: params.opacityReg ?? 0,
      means_noise_weight: params.meansNoiseWeight ?? 0,
    },
    save_project_at_iter: params.saveProjectAtIter ?? 7000,
    save_project_path: path.join(siteDir, "train", "project.licht"),
    eval: true,
  };
  fs.mkdirSync(path.join(siteDir, "train"), { recursive: true });
  fs.writeFileSync(cfgPath, JSON.stringify(cfg, null, 2));
  return { cfgPath, cfg };
}

function matchGlob(rel, pattern) {
  // Minimal glob: ** / * only
  const esc = pattern
    .replace(/[.+^${}()|[\]\\]/g, "\\$&")
    .replace(/\*\*\//g, "(.*/)?")
    .replace(/\*\*/g, ".*")
    .replace(/\*/g, "[^/]*");
  return new RegExp("^" + esc + "$", "i").test(rel);
}

export function resolveBindings(siteDir, nodeId) {
  const bind = ARTIFACT_BINDINGS[nodeId] || { pre: [], post: [] };
  const arts = [];
  const walk = (dir, prefix = "") => {
    if (!fs.existsSync(dir)) return;
    for (const name of fs.readdirSync(dir)) {
      if (name.startsWith(".")) continue;
      const full = path.join(dir, name);
      const rel = prefix ? `${prefix}/${name}` : name;
      const st = fs.statSync(full);
      if (st.isDirectory()) walk(full, rel);
      else arts.push(rel);
    }
  };
  walk(siteDir);
  const pick = (patterns) =>
    patterns.flatMap((p) => arts.filter((a) => matchGlob(a, p))).filter((v, i, arr) => arr.indexOf(v) === i);
  return { pre: pick(bind.pre), post: pick(bind.post), patterns: bind };
}

function spawnLogged(cmd, args, opts, onLine) {
  return new Promise((resolve, reject) => {
    const child = spawn(cmd, args, { ...opts, shell: false });
    let stdout = "";
    let stderr = "";
    const take = (buf, which) => {
      const s = buf.toString();
      if (which === "out") stdout += s;
      else stderr += s;
      for (const line of s.split(/\r?\n/)) if (line) onLine?.(line);
    };
    child.stdout?.on("data", (d) => take(d, "out"));
    child.stderr?.on("data", (d) => take(d, "err"));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve({ code, stdout, stderr });
      else reject(Object.assign(new Error(`${cmd} exited ${code}`), { code, stdout, stderr }));
    });
  });
}

const VIDEO_EXT = /\.(mov|mp4|m4v|webm)$/i;

function siteRel(siteDir, abs) {
  const relative = path.relative(siteDir, abs);
  if (relative.startsWith("..") || path.isAbsolute(relative)) {
    throw new Error(`path escapes site directory: ${abs}`);
  }
  return relative.split(path.sep).join("/");
}

function listSiteVideos(siteDir) {
  return [siteDir, path.join(siteDir, "inputs")]
    .filter((dir) => fs.existsSync(dir))
    .flatMap((dir) =>
      fs.readdirSync(dir)
        .filter((file) => VIDEO_EXT.test(file))
        .map((file) => path.join(dir, file))
    )
    .sort();
}

export function resolveIngestInputs(siteDir, params = {}) {
  let video = null;
  if (params.input) {
    video = path.resolve(siteDir, params.input);
    siteRel(siteDir, video);
    if (!VIDEO_EXT.test(video)) throw new Error(`configured video input is not a supported video: ${params.input}`);
    if (!fs.existsSync(video)) throw new Error(`configured video missing: ${params.input}`);
  } else {
    const videos = listSiteVideos(siteDir);
    if (!videos.length) throw new Error("no .mov/.mp4 in site dir for video-ingest");
    if (videos.length > 1) {
      throw new Error(
        `video-ingest needs params.input — ${videos.length} videos: ${videos.map((v) => path.basename(v)).join(", ")}`
      );
    }
    video = videos[0];
  }

  let srt = null;
  if (params.metadata) {
    srt = path.resolve(siteDir, params.metadata);
    siteRel(siteDir, srt);
    if (!fs.existsSync(srt)) throw new Error(`configured metadata missing: ${params.metadata}`);
  } else {
    const sibling = video.replace(VIDEO_EXT, ".srt");
    if (fs.existsSync(sibling)) srt = sibling;
  }

  const extras = {};
  for (const role of ["thermal", "z30"]) {
    if (!params[role]) continue;
    const full = path.resolve(siteDir, params[role]);
    siteRel(siteDir, full);
    if (!fs.existsSync(full)) throw new Error(`configured ${role} missing: ${params[role]}`);
    extras[role] = full;
  }
  return { video, srt, ...extras };
}

function cueAt(cues, t) {
  if (!cues.length) return null;
  const covering = cues.find((cue, i) => {
    const last = i === cues.length - 1;
    return last ? t >= cue.start && t <= cue.end : t >= cue.start && t < cue.end;
  });
  if (covering) return covering;
  return cues.reduce((best, cue) => {
    const mid = (cue.start + cue.end) / 2;
    const bestMid = (best.start + best.end) / 2;
    return Math.abs(mid - t) < Math.abs(bestMid - t) ? cue : best;
  });
}

export function buildFramesManifest({ siteDir, video, srt, files, params }) {
  const fps = Number(params.fps ?? 2);
  const stride = Math.max(1, Number(params.stride ?? 1));
  const startSec = Number(params.startSec ?? 0);
  const dt = stride / fps;
  const cues = srt && fs.existsSync(srt) ? parseSrtMetadata(fs.readFileSync(srt, "utf8")) : [];
  const frames = files.map((file, i) => {
    const t = startSec + i * dt;
    const cue = cueAt(cues, t);
    const hasGps = Boolean(cue?.latitude != null && cue?.longitude != null);
    return {
      id: i + 1,
      name: file,
      file: `images/${file}`,
      t,
      timestamp: t,
      lat: cue?.latitude ?? null,
      lon: cue?.longitude ?? null,
      baro: cue?.barometer ?? cue?.altitude ?? null,
      pose: cue?.pose ?? null,
      pose_source: hasGps ? "srt-gps" : "none",
    };
  });
  const posed = frames.filter((frame) => frame.pose_source === "srt-gps").length;
  const recordedAt = cues.find((cue) => cue.recordedAt)?.recordedAt || null;
  return {
    source_video: siteRel(siteDir, video),
    srt: srt ? siteRel(siteDir, srt) : null,
    recorded_at: recordedAt,
    fps,
    stride,
    start_sec: startSec,
    count: frames.length,
    pose_source: posed ? "srt-gps" : recordedAt ? "srt-time" : "none",
    undistort: params.undistort === true ? "deferred-to-train" : false,
    frames: frames.map((frame) => ({
      ...frame,
      recorded_at: cueAt(cues, frame.t)?.recordedAt ?? recordedAt,
    })),
  };
}

function driveRoot() {
  return process.env.SPLAT_STUDIO_GDRIVE_ROOT
    || path.join(os.homedir(), "Library/CloudStorage/GoogleDrive-ben@arachnidsys.com/My Drive");
}

function resolveOriginalPath(siteDir, filePath) {
  const sidecar = `${filePath}.source.json`;
  if (!fs.existsSync(sidecar)) return filePath;
  try {
    const provenance = JSON.parse(fs.readFileSync(sidecar, "utf8"));
    if (provenance.provider === "gdrive" && provenance.sourceId) {
      const full = path.join(driveRoot(), provenance.sourceId);
      if (fs.existsSync(full)) return full;
    }
    if (provenance.provider === "local" && provenance.sourceId && provenance.sourceId.startsWith("/") && fs.existsSync(provenance.sourceId)) {
      return provenance.sourceId;
    }
  } catch {
    // keep imported copy
  }
  return filePath;
}

async function extractVideoFrames(video, destDir, params, log) {
  fs.mkdirSync(destDir, { recursive: true });
  for (const name of fs.readdirSync(destDir)) {
    if (/\.(jpg|jpeg|png)$/i.test(name)) fs.unlinkSync(path.join(destDir, name));
  }
  const fps = Number(params.fps ?? 2);
  const stride = Math.max(1, Number(params.stride ?? 1));
  const maxFrames = Number(params.maxFrames || 0);
  const maxWidth = Number(params.maxWidth || 1280);
  const startSec = Number(params.startSec ?? 0);
  const stopSec = params.stopSec != null ? Number(params.stopSec) : null;
  const filters = [`fps=${fps}`, `scale='min(${maxWidth},iw)':-2`];
  if (stride > 1) filters.push(`select='not(mod(n\\,${stride}))'`);
  const args = ["-nostdin", "-hide_banner", "-loglevel", "error", "-y"];
  if (startSec > 0) args.push("-ss", String(startSec));
  if (stopSec != null) args.push("-to", String(stopSec));
  args.push("-i", video, "-vf", filters.join(","));
  if (maxFrames > 0) args.push("-frames:v", String(maxFrames));
  args.push("-q:v", "3", path.join(destDir, "%05d.jpg"));
  log(`ffmpeg ingest ${path.basename(video)} fps=${fps} stride=${stride} maxw=${maxWidth}`);
  await spawnLogged("ffmpeg", args, {}, log);
  return fs.readdirSync(destDir).filter((name) => /\.jpe?g$/i.test(name)).sort();
}

async function ingestGroupedTake(siteDir, originalVideo, params, log) {
  const dayDir = params.captureRoot && fs.existsSync(params.captureRoot)
    ? findCaptureDay(params.captureRoot) || params.captureRoot
    : findCaptureDay(originalVideo);
  if (!dayDir) return null;
  const clips = await discoverClips(dayDir);
  const groups = groupClips(clips);
  const group = groups.find((entry) => entry.members.some((clip) => clip.video === originalVideo))
    || groups.find((entry) => entry.members.some((clip) => path.basename(clip.video) === path.basename(originalVideo)));
  if (!group) return null;
  const catalogRoot = params.catalogRoot || defaultCatalogRoot(driveRoot());
  const placed = await materializeGroup(dayDir, group, { catalogRoot, log, area: params.area });
  const cameras = [];
  for (const clip of group.members) {
    const dest = path.join(placed.groupDir, "images", clip.camera);
    const files = await extractVideoFrames(clip.video, dest, params, log);
    const manifest = buildFramesManifest({
      siteDir: placed.groupDir,
      video: clip.video,
      srt: clip.srt,
      files,
      params,
    });
    fs.mkdirSync(path.join(placed.groupDir, "meta"), { recursive: true });
    fs.writeFileSync(path.join(placed.groupDir, "meta", `frames-${clip.camera}-${clip.stem}.json`), JSON.stringify(manifest, null, 2));
    cameras.push({ camera: clip.camera, stem: clip.stem, frames: files.length });
  }
  const siteOut = path.join(siteDir, "outputs", path.basename(placed.groupDir));
  fs.mkdirSync(path.dirname(siteOut), { recursive: true });
  fs.rmSync(siteOut, { force: true });
  try { fs.symlinkSync(placed.groupDir, siteOut); } catch { /* already linked */ }
  return { ...placed, cameras };
}

export async function runFfmpegIngest(siteDir, params, log) {
  const { video, srt, thermal, z30 } = resolveIngestInputs(siteDir, params);
  const original = resolveOriginalPath(siteDir, video);
  if (params.undistort) log("undistort deferred to LichtFeld --undistort (needs COLMAP camera model)");

  const grouped = await ingestGroupedTake(siteDir, original, params, log).catch((error) => {
    log(`group ingest skipped: ${error.message}`);
    return null;
  });

  const files = await extractVideoFrames(video, path.join(siteDir, "images"), params, log);
  if (!files.length) throw new Error(`ffmpeg produced no JPEGs from ${path.basename(video)}`);
  const manifest = buildFramesManifest({
    siteDir,
    video,
    srt,
    files,
    params: { ...params, fps: Number(params.fps ?? 2), stride: Math.max(1, Number(params.stride ?? 1)), startSec: Number(params.startSec ?? 0) },
  });
  const cameras = grouped?.cameras ? [...grouped.cameras] : [];
  for (const [camera, file] of [["thermal", thermal], ["z30", z30]]) {
    if (!file || file === video || (grouped && cameras.some((entry) => entry.camera === camera))) continue;
    const extracted = await extractVideoFrames(file, path.join(siteDir, "images", camera), params, log);
    cameras.push({ camera, stem: path.basename(file, path.extname(file)), frames: extracted.length });
  }
  if (grouped) {
    manifest.group = grouped.title;
    manifest.group_dir = grouped.groupDir;
    manifest.catalog = grouped.catalogDir;
  }
  if (cameras.length) manifest.cameras = cameras;
  const metaDir = path.join(siteDir, "meta");
  fs.mkdirSync(metaDir, { recursive: true });
  fs.writeFileSync(path.join(metaDir, "frames.json"), JSON.stringify(manifest, null, 2));
  touchDone(siteDir, "ingest");
  touchDone(siteDir, "frames");
  log(`wrote ${files.length} JPEGs · pose_source=${manifest.pose_source}${cameras.length ? ` · ${cameras.map((c) => c.camera).join("+")}` : ""}`);
  return { frames: files.length, pose_source: manifest.pose_source, group: grouped, cameras };
}

async function runSplatAllStage(siteName, stage, log) {
  if (!fs.existsSync(ENV.splatAllV2)) {
    throw new Error(`splat_all_v2 not found: ${ENV.splatAllV2}`);
  }
  // Map studio stage ids → splat_all_v2 --redo names
  const map = {
    ingest: "frames",
    "video-ingest": "frames",
    poses: "colmap",
    georef: "geo",
    // train replaces brush — call train runner instead
  };
  const redo = map[stage];
  if (!redo) throw new Error(`no splat_all_v2 mapping for stage ${stage}`);
  log(`splat_all_v2 --only ${siteName} --redo ${redo}`);
  await spawnLogged("zsh", [ENV.splatAllV2, "--only", siteName, "--redo", redo], {}, log);
}

export function buildLichtfeldCli(siteDir, params, cfgPath) {
  const iters = Number(params.iters ?? 30000);
  const strategy = params.strategy || "mrnf";
  const out = path.join(siteDir, "train");
  const args = [
    "--headless",
    "--data-path",
    siteDir,
    "--output-path",
    out,
    "--output-name",
    path.basename(siteDir),
    "--iter",
    String(iters),
    "--strategy",
    strategy,
    "--eval",
    "--save-project-at-iter",
    String(params.saveProjectAtIter ?? 7000),
    "--save-project-path",
    path.join(out, "project.licht"),
  ];
  if (params.useDepthLoss !== false) {
    args.push("--use-depth-loss");
    if (params.depthLossWeight != null) args.push("--depth-loss-weight", String(params.depthLossWeight));
    if (params.depthLossMode) args.push("--depth-loss-mode", String(params.depthLossMode));
  }
  // Prefer config file for GUI-only knobs when binary supports it later
  if (cfgPath) args.push("--config", cfgPath);
  return { bin: ENV.lichtfeldBin, args };
}

async function which(bin) {
  try {
    const { stdout } = await execFile("which", [bin]);
    return stdout.trim();
  } catch {
    return null;
  }
}

async function runTrain(siteDir, params, log) {
  const { cfgPath, cfg } = emitLichtfeldConfig(siteDir, params);
  log(`wrote ${cfgPath}`);
  const { bin, args } = buildLichtfeldCli(siteDir, params, cfgPath);
  const resolved = (await which(bin)) || (fs.existsSync(bin) ? bin : null);
  const dry = params.dryRun === true || process.env.SPLAT_STUDIO_DRY_RUN === "1" || !resolved;

  if (dry) {
    log(
      resolved
        ? "dry-run: skipping lichtfeld invoke"
        : `lichtfeld binary not found (${bin}) — emitting config + probe marker only`
    );
    // Mac probe: write a tiny placeholder so Viewer/bindings have something; real PLY comes from GPU box
    const probe = path.join(siteDir, "train", "probe_stub.txt");
    fs.writeFileSync(
      probe,
      `LichtFeld config ready.\nbin=${bin}\nargs=${args.join(" ")}\nSet LICHTFELD_BIN or run on 2080/l4.\n`
    );
    fs.writeFileSync(path.join(siteDir, "train", "lichtfeld-cli.txt"), `${bin} ${args.join(" ")}\n`);
    touchDone(siteDir, "train");
    const resplat = applyResplat(siteDir, params, log);
    return { dry: true, cfgPath, cfg, cli: { bin, args }, resplat };
  }

  fs.mkdirSync(path.join(siteDir, "train"), { recursive: true });
  log(`${bin} ${args.join(" ")}`);
  await spawnLogged(bin, args, { cwd: siteDir }, log);
  touchDone(siteDir, "train");
  const resplat = applyResplat(siteDir, params, log);
  return { dry: false, cfgPath, cli: { bin, args }, resplat };
}

async function runRemote({ host, siteDir, nodeId, params, remoteSite, log }) {
  // Same contract for 2080 and L4: rsync site → remote, run command, rsync back.
  const remoteRoot = remoteSite || `~/splat-studio-sites/${path.basename(siteDir)}`;
  log(`rsync → ${host}:${remoteRoot}`);
  await spawnLogged(
    "rsync",
    ["-az", "--delete", "--exclude", ".git", `${siteDir}/`, `${host}:${remoteRoot}/`],
    {},
    log
  );

  let remoteCmd;
  if (nodeId === "train") {
    const { cfgPath } = emitLichtfeldConfig(siteDir, params);
    // Re-emit on remote after sync by shipping the file we just wrote
    const { bin, args } = buildLichtfeldCli(remoteRoot, params, path.posix.join(remoteRoot, path.basename(cfgPath)));
    remoteCmd = `mkdir -p ${remoteRoot}/train && ${bin} ${args.map(shellQuote).join(" ")} && date > ${remoteRoot}/.train.done`;
  } else if (nodeId === "poses" || nodeId === "georef" || nodeId === "ingest" || nodeId === "video-ingest") {
    const stage = nodeId === "poses" ? "colmap" : nodeId === "georef" ? "geo" : "frames";
    const script = ENV.splatAllV2;
    remoteCmd = `zsh ${shellQuote(script)} --only ${shellQuote(path.basename(siteDir))} --redo ${stage}`;
  } else if (nodeId === "mesh" || nodeId === "segment") {
    throw new Error(
      `remote ${nodeId} refuses stub .done — run on mac for preview, or wire ${nodeId === "mesh" ? "build_mesh.py" : "modelaseg"} on the GPU host`
    );
  } else {
    remoteCmd = `echo "no remote runner for ${nodeId} yet" && date > ${remoteRoot}/.${params.run || nodeId}.done`;
  }

  log(`ssh ${host} ${remoteCmd}`);
  await spawnLogged("ssh", [host, remoteCmd], {}, log);

  log(`rsync ← ${host}:${remoteRoot}`);
  await spawnLogged("rsync", ["-az", `${host}:${remoteRoot}/`, `${siteDir}/`], {}, log);
  return { host, remoteRoot };
}

function shellQuote(s) {
  return `'${String(s).replace(/'/g, `'\\''`)}'`;
}

/**
 * Execute one node. `target` from resolveWhere().
 * onLog(line) streams progress.
 */
export async function runNodeJob({ nodeId, run, where, target, siteDir, params, siteName, onLog }) {
  const log = (line) => onLog?.(String(line));
  const stage = run || nodeId;
  log(`run ${nodeId} where=${where} target=${target.id} kind=${target.kind}`);

  if (target.kind === "remote") {
    if (!target.host) {
      throw new Error(`Remote target ${target.id} has no host. Set SPLAT_STUDIO_2080_HOST or SPLAT_STUDIO_L4_HOST.`);
    }
    const result = await runRemote({
      host: target.host,
      siteDir,
      nodeId,
      params: { ...params, run: stage },
      log,
    });
    return { ok: true, remote: result };
  }

  // Local (mac) — and mac half of mac→2080 (caller passes resolved target already)
  switch (nodeId) {
    case "video-ingest":
    case "ingest": {
      const r = await runFfmpegIngest(siteDir, params, log);
      return { ok: true, ...r };
    }
    case "poses":
    case "georef": {
      const name = siteName || path.basename(siteDir);
      if (process.env.SPLAT_STUDIO_USE_SPLAT_ALL === "1") {
        await runSplatAllStage(name, nodeId, log);
      } else {
        log("SPLAT_STUDIO_USE_SPLAT_ALL!=1 — writing poses/ scaffold placeholders only");
        // Ensure contract dirs exist so downstream can see the layout
        for (const d of ["images", "sparse/0", "depth", "conf", "meta"]) {
          fs.mkdirSync(path.join(siteDir, d), { recursive: true });
        }
        if (nodeId === "georef" && !fs.existsSync(path.join(siteDir, "meta/geo.json"))) {
          fs.writeFileSync(
            path.join(siteDir, "meta/geo.json"),
            JSON.stringify(
              {
                enu_origin_llh: null,
                T_enu_from_model: null,
                scale_source: params.scaleSource || "none",
                gps_sigma_m: params.gpsSigmaM ?? null,
              },
              null,
              2
            )
          );
        }
        touchDone(siteDir, nodeId === "poses" ? "poses" : "georef");
        touchDone(siteDir, nodeId === "poses" ? "colmap" : "geo");
      }
      return { ok: true };
    }
    case "depth": {
      fs.mkdirSync(path.join(siteDir, "depth"), { recursive: true });
      fs.mkdirSync(path.join(siteDir, "conf"), { recursive: true });
      log("depth runner: dirs ensured (VGGT/NSL wiring next); marking .depth.done");
      touchDone(siteDir, "depth");
      return { ok: true };
    }
    case "train": {
      return { ok: true, ...(await runTrain(siteDir, params, log)) };
    }
    case "mesh": {
      return runMeshPreview(siteDir, params, log);
    }
    case "thermal": {
      fs.mkdirSync(path.join(siteDir, "thermal"), { recursive: true });
      touchDone(siteDir, "thermal");
      return { ok: true };
    }
    case "segment": {
      return runSegmentStub(siteDir, params, log);
    }
    case "mcap-merge": {
      log(`${nodeId}: bind captures in FEEDS; merge_aligned.py when an align.json is set`);
      touchDone(siteDir, stage);
      return { ok: true, stub: true };
    }
    default:
      throw new Error(`no runner for node ${nodeId}`);
  }
}
