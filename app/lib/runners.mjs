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
  classifyCamera,
  defaultCatalogRoot,
  discoverClips,
  findCaptureDay,
  groupClips,
  materializeGroup,
} from "./ingest-groups.mjs";
import { findSplatPly, reducePlyFile } from "./ply-reduce.mjs";
import { runResplatPass } from "./resplat-pass.mjs";
import { runSegment } from "./segment.mjs";
import { colourStreams, normalizeVideos, thermalStream, videoListProblems } from "../public/videos.js";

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

/** Real post-artifact tools (READ-ONLY to this app — never edited from here). */
export const DEFAULT_DEPTH_TOOL =
  "/Users/ben/work/splatstudio-build/orin-drone/splatstudio/tools/depth_export.py";
export const DEFAULT_DEPTH_PYTHON = path.join(os.homedir(), ".venvs", "vggt312a", "bin", "python");
export const DEFAULT_VGGT_REPO = path.join(os.homedir(), "dev", "vggt-repo");
export const DEFAULT_MESH_SPLAT_TOOL =
  "/Users/ben/work/splatstudio-build/orin-drone/flight-ui-static/mesh-worker/splat_tsdf_mesh.py";
export const DEFAULT_MESH_FUSE_TOOL =
  "/Users/ben/Library/Mobile Documents/com~apple~CloudDocs/ARACHNID/arachnid-ops/apps/engine/scripts/segment-align/tsdf_fuse.py";

/** depth_export.py writes into a staging dir; the site tree is only touched on install. */
export const DEPTH_STAGING = ".depth-staging";

/** Read at call time, never at import — tests and the Electron shell both set these late. */
export function depthEnv(remote = false) {
  const suffix = remote ? "_REMOTE" : "";
  return {
    tool: process.env[`SPLAT_STUDIO_DEPTH_TOOL${suffix}`] || process.env.SPLAT_STUDIO_DEPTH_TOOL || DEFAULT_DEPTH_TOOL,
    python:
      process.env[`SPLAT_STUDIO_DEPTH_PYTHON${suffix}`] ||
      (remote ? null : process.env.SPLAT_STUDIO_DEPTH_PYTHON) ||
      (remote ? "python3" : DEFAULT_DEPTH_PYTHON),
    vggtRepo: process.env.VGGT_REPO || (fs.existsSync(DEFAULT_VGGT_REPO) ? DEFAULT_VGGT_REPO : null),
  };
}

export function meshEnv(remote = false) {
  const suffix = remote ? "_REMOTE" : "";
  return {
    tool: process.env[`SPLAT_STUDIO_MESH_TOOL${suffix}`] || process.env.SPLAT_STUDIO_MESH_TOOL || null,
    python:
      process.env[`SPLAT_STUDIO_MESH_PYTHON${suffix}`] || process.env.SPLAT_STUDIO_MESH_PYTHON || "python3",
  };
}

/** Artifact globs / paths relative to site dir — pre/post bindings. */
export const ARTIFACT_BINDINGS = {
  "video-ingest": {
    pre: ["*.mov", "*.mp4", "*.m4v", "*.webm", "*.srt", "inputs/*.mov", "inputs/*.mp4", "inputs/*.m4v", "inputs/*.webm", "inputs/*.srt"],
    post: ["images/**", "meta/frames.json"],
  },
  "mcap-merge": {
    pre: [
      "*.mov", "*.mp4", "*.m4v", "*.srt",
      "inputs/*.mov", "inputs/*.mp4", "inputs/*.m4v", "inputs/*.srt",
      "inputs/*.bag", "inputs/*thermal.bin", "align-*.json",
    ],
    // The assembly first, so the inspector's plyArtifacts(post)[0] equivalent
    // picks what this run actually produced over any older merge.
    post: ["inputs/assembled.mcap", "inputs/assembled.report.json", "scan-preview.mcap", "merged.mcap", "inputs/*.mcap"],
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
    // depth/ first so the post strip's index i lines up with the pre strip's frame i.
    post: ["depth/**", "conf/**", "meta/frames.json", "meta/depth-audit.json"],
  },
  train: {
    pre: ["sparse/0/**", "depth/**", "meta/geo.json"],
    post: ["train/**/*.ply", "train/**/*.licht", "train/resplat.ply", "train/resplat.audit.json", "*_30000.ply", "splat*.ply"],
  },
  mesh: {
    pre: ["train/**/*.ply", "splat*.ply", "depth/**", "conf/**", "inputs/*.mcap", "inputs/*.bag"],
    // mesh/mesh.ply first: the real TSDF surface outranks the decimated preview
    // when the inspector picks plyArtifacts(post)[0].
    post: ["mesh/mesh.ply", "mesh/**/*.ply", "mesh/mesh.meta.json", "mesh/audit.json", "mesh/**/*.obj", "*mesh*.ply"],
  },
  thermal: {
    pre: ["mesh/**", "train/**/*.ply"],
    post: ["thermal/**", "*THERMAL*"],
  },
  segment: {
    pre: ["images/**", "inputs/*.mcap", "inputs/*.bag", "modela.json"],
    // Overlays first so the inspector's post strip lines up index-for-index
    // with the pre frames; the masks and the summary follow.
    post: ["seg/overlay/*.jpg", "seg/masks/*.png", "seg/summary.json", "seg/**", "modela.json"],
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

// ===========================================================================
// mcap-merge — the multi-input assembler (lib/assembler.mjs).
// ===========================================================================

/** Videos and SRTs the site actually holds, site-root and inputs/ alike. */
function listSiteMedia(siteDir, pattern) {
  return [siteDir, path.join(siteDir, "inputs")]
    .filter((dir) => fs.existsSync(dir))
    .flatMap((dir) => fs.readdirSync(dir).filter((file) => pattern.test(file)).map((file) => path.join(dir, file)))
    .sort();
}

function resolveMediaParam(siteDir, value, role) {
  const full = path.resolve(siteDir, value);
  siteRel(siteDir, full);
  if (!fs.existsSync(full)) throw new Error(`assemble refused: configured ${role} missing — ${value}`);
  return full;
}

/** graph.inputs enriched with each file's source.json role — the confirmed
 *  take membership the UI wrote, which resolution consumes instead of
 *  re-deriving roles from filenames. */
export function readGraphInputs(siteDir) {
  const graphPath = path.join(siteDir, "studio-graph.json");
  if (!fs.existsSync(graphPath)) return [];
  let graph;
  try {
    graph = JSON.parse(fs.readFileSync(graphPath, "utf8"));
  } catch {
    return [];
  }
  const inputs = Array.isArray(graph.inputs) ? graph.inputs : [];
  return inputs
    .filter((entry) => entry && typeof entry.relativePath === "string")
    .map((entry) => {
      const full = path.resolve(siteDir, entry.relativePath);
      let sidecar = null;
      try {
        sidecar = JSON.parse(fs.readFileSync(`${full}.source.json`, "utf8"));
      } catch {
        /* provenance sidecar is optional */
      }
      return {
        relativePath: entry.relativePath,
        path: full,
        role: entry.role || sidecar?.role || entry.camera || sidecar?.camera || null,
        roleSource: entry.roleSource || sidecar?.roleSource || null,
        groupId: entry.groupId || sidecar?.groupId || null,
        boundNode: entry.boundNode || null,
        exists: fs.existsSync(full),
      };
    });
}

const COLOR_PRIMARY_ROLES = new Set(["xt2", "color", "video"]);
const CAPTURE_ONLY_ROLES = new Set(["bag", "mcap", "thermal-bin", "imu", "pose", "arkit", "meta"]);

/**
 * Turn the node's params into assembler inputs.
 *
 * Resolution order — explicit params, then the CONFIRMED take from
 * graph.inputs + source.json roles (params.group scopes it when more than
 * one take is bound), then the legacy basename scan for sites that predate
 * take provenance. Conflicts refuse visibly: nothing is silently dropped
 * and nothing is invented.
 */
/**
 * The explicit VIDEOS list, resolved. When the node carries one, it IS the
 * answer: no role guessing, no take scoping, no legacy basename scan. Every
 * refusal is about this list and names the row that caused it.
 */
function resolveVideoList(siteDir, params, graphInputs) {
  const videos = normalizeVideos(params.videos);
  if (!videos.length) return null;

  const problems = videoListProblems(videos, {
    exists: (rel) => fs.existsSync(path.resolve(siteDir, rel)),
  });
  if (problems.length) throw new Error(`assemble refused: ${problems.join("; ")}`);

  const full = (entry) => resolveMediaParam(siteDir, entry.path, entry.role);
  const colors = colourStreams(videos).map((entry) => ({
    path: full(entry),
    camera: entry.camera,
    topic: entry.topic,
  }));
  const thermalRow = thermalStream(videos);
  const thermal = thermalRow ? { path: full(thermalRow) } : null;

  let srt = params.metadata ? resolveMediaParam(siteDir, params.metadata, "metadata") : null;
  if (!srt) srt = discoverSrt(siteDir, graphInputs, colors[0]?.path || thermal?.path || null);
  return { colors, thermal, srt };
}

/**
 * The take's SRT when the list did not name one: the bound input whose stem
 * matches the primary video, else the only bound SRT, else the site's own.
 * Never more than a stem match — an SRT from another clip is a wrong clock,
 * not a fallback.
 */
function discoverSrt(siteDir, graphInputs, primaryPath) {
  const srts = (graphInputs || []).filter((entry) => entry.role === "srt" || entry.role === "metadata");
  if (srts.length === 1) return srts[0].path;
  if (srts.length > 1 && primaryPath) {
    const stem = path.basename(primaryPath).replace(VIDEO_EXT, "").toLowerCase();
    const match = srts.find((entry) =>
      path.basename(entry.relativePath).replace(/\.srt$/i, "").toLowerCase().endsWith(stem)
    );
    if (match) return match.path;
  }
  if (srts.length) return srts[0].path;
  if (primaryPath) {
    const sibling = primaryPath.replace(VIDEO_EXT, ".srt");
    if (fs.existsSync(sibling)) return sibling;
  }
  return listSiteMedia(siteDir, /\.srt$/i)[0] || null;
}

export function resolveAssembleInputs(siteDir, params = {}) {
  const graphInputs = readGraphInputs(siteDir);

  const listed = resolveVideoList(siteDir, params, graphInputs);
  if (listed) {
    return { ...listed, reconstruction: resolveReconstruction(siteDir, params) };
  }

  let thermal = params.thermal ? resolveMediaParam(siteDir, params.thermal, "thermal") : null;
  let z30 = params.z30 ? resolveMediaParam(siteDir, params.z30, "z30") : null;
  let color = params.color ? resolveMediaParam(siteDir, params.color, "color") : null;
  let srt = params.metadata ? resolveMediaParam(siteDir, params.metadata, "metadata") : null;

  if (graphInputs.length) {
    // ── group-driven resolution ─────────────────────────────────────────
    let members = graphInputs;
    if (params.group) {
      members = graphInputs.filter((entry) => entry.groupId === params.group);
      if (!members.length) {
        throw new Error(`assemble refused: no bound inputs carry group ${params.group} — re-import the take or clear params.group`);
      }
    } else {
      const groupIds = [...new Set(members.map((entry) => entry.groupId).filter(Boolean))];
      if (groupIds.length > 1) {
        throw new Error(
          `assemble refused: inputs span ${groupIds.length} takes (${groupIds.join(", ")}) — set params.group to the take to assemble`
        );
      }
    }
    const missing = members.filter((entry) => !entry.exists);
    if (missing.length) {
      throw new Error(`assemble refused: bound inputs missing on disk — ${missing.map((entry) => entry.relativePath).join(", ")}`);
    }

    const byRole = (role) => members.filter((entry) => entry.role === role);
    const requireSingle = (list, label) => {
      if (list.length > 1) {
        throw new Error(
          `assemble refused: ${list.length} inputs claim the ${label} slot (${list.map((entry) => entry.relativePath).join(", ")}) — rebind or name one in params`
        );
      }
      return list[0] || null;
    };

    const primaries = members.filter((entry) => COLOR_PRIMARY_ROLES.has(entry.role));
    if (!color) color = requireSingle(primaries, "colour")?.path || null;
    if (!z30) z30 = requireSingle(byRole("z30"), "z30")?.path || null;
    if (!thermal) thermal = requireSingle(byRole("thermal"), "thermal")?.path || null;

    if (!srt) {
      const srts = members.filter((entry) => entry.role === "srt" || entry.role === "metadata");
      if (srts.length === 1) {
        srt = srts[0].path;
      } else if (srts.length > 1 && color) {
        // Multi-camera takes carry one SRT per clip — the primary colour's
        // same-stem SRT is the take anchor.
        const stem = path.basename(color).replace(VIDEO_EXT, "").toLowerCase();
        const match = srts.find((entry) => path.basename(entry.relativePath).replace(/\.srt$/i, "").toLowerCase().endsWith(stem));
        srt = (match || srts[0]).path;
      } else if (srts.length) {
        srt = srts[0].path;
      }
    }

    if (!color && !z30 && !thermal) {
      const captures = members.filter((entry) => CAPTURE_ONLY_ROLES.has(entry.role));
      if (captures.length) {
        throw new Error(
          `assemble refused: the bound take holds only capture files (${captures.map((entry) => entry.relativePath).join(", ")}) — ` +
            `mcap-merge assembles from colour/thermal video; bag/ATH1 transcode is not wired yet`
        );
      }
    }
  } else {
    // ── legacy fallback: sites that predate take provenance ─────────────
    const videos = listSiteMedia(siteDir, VIDEO_EXT);
    const byRole = new Map();
    for (const video of videos) {
      const role = classifyCamera(path.basename(video));
      if (!byRole.has(role)) byRole.set(role, video);
    }
    if (!thermal) thermal = byRole.get("thermal") || null;
    if (!z30) z30 = byRole.get("z30") || null;
    if (!color) color = byRole.get("xt2") || byRole.get("color") || byRole.get("video") || null;
    if (!color) {
      const remaining = videos.filter((video) => video !== thermal && video !== z30);
      color = remaining[0] || null;
    }
    if (!srt && color) {
      const sibling = color.replace(VIDEO_EXT, ".srt");
      if (fs.existsSync(sibling)) srt = sibling;
      else srt = listSiteMedia(siteDir, /\.srt$/i)[0] || null;
    }
  }

  const colors = [];
  if (color) colors.push({ path: color, camera: "xt2" });
  if (z30 && z30 !== color) colors.push({ path: z30, camera: "z30" });

  return {
    colors,
    thermal: thermal ? { path: thermal } : null,
    srt,
    reconstruction: resolveReconstruction(siteDir, params),
  };
}

function resolveReconstruction(siteDir, params) {
  if (params.reconstruction) {
    const full = path.resolve(siteDir, params.reconstruction);
    if (!fs.existsSync(full)) {
      throw new Error(`assemble refused: configured reconstruction tree missing — ${params.reconstruction}`);
    }
    return full;
  }
  return fs.existsSync(path.join(siteDir, "sparse_geo", "images.bin")) ? siteDir : null;
}

async function runMcapAssemble(siteDir, params = {}, log = () => {}) {
  const { assembleMcap, verifyMcap } = await import("./assembler.mjs");
  const resolved = resolveAssembleInputs(siteDir, params);
  const poseSource = params.poseSource || "srt";
  log(
    `assemble · ${resolved.colors.map((c) => `${c.camera}=${path.basename(c.path)}`).join(" ") || "no colour"}` +
      `${resolved.thermal ? ` thermal=${path.basename(resolved.thermal.path)}` : ""}` +
      ` · pose=${poseSource}`
  );

  const report = await assembleMcap({
    siteDir,
    out: params.output || path.join("inputs", "assembled.mcap"),
    colors: resolved.colors,
    thermal: resolved.thermal ? { ...resolved.thermal, fps: params.thermalFps ?? undefined } : null,
    poseSource,
    srt: resolved.srt,
    reconstruction: resolved.reconstruction,
    fps: Number(params.fps ?? 4),
    thermalFps: params.thermalFps != null ? Number(params.thermalFps) : null,
    maxFrames: Number(params.maxFrames || 0),
    maxWidth: Number(params.maxWidth || 1280),
    // 0 means "unset", so SPLAT_STUDIO_FFMPEG_THREADS still gets its say.
    ffmpegThreads: Number(params.ffmpegThreads) > 0 ? Number(params.ffmpegThreads) : null,
    scanId: params.scanId || path.basename(siteDir),
    log,
  });

  // The `.done` is only earned once the app's OWN indexed reader replays it.
  const verified = await verifyMcap(report.out, { expect: report.topics });
  if (!verified.ok) {
    throw new Error(`assemble refused: the written MCAP failed reopen — ${verified.issues.join("; ")}`);
  }
  log(`verified · ${verified.chunkCount} chunks · ${verified.topics.map((t) => `${t.topic}×${t.count}`).join(" ")}`);

  const reportPath = path.join(path.dirname(report.out), "assembled.report.json");
  fs.writeFileSync(reportPath, JSON.stringify({ ...report, verified }, null, 2) + "\n");
  touchDone(siteDir, "mcap-merge");
  return { ok: true, ...report, verified, report: siteRel(siteDir, reportPath) };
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

// ===========================================================================
// depth (VGGT via depth_export.py) + mesh (TSDF via splat_tsdf_mesh.py /
// tsdf_fuse.py). Both tools are read-only to this app: we own the argv
// contract, the progress parse, the artifact validation, and the `.done`.
// Nothing here writes a `.done` that the tool did not actually earn.
// ===========================================================================

/** One stdout line → the tool's JSON progress record, or null for plain text. */
export function parseToolProgress(line) {
  const text = String(line).trim();
  if (!text.startsWith("{") || !text.endsWith("}")) return null;
  try {
    const rec = JSON.parse(text);
    return rec && typeof rec === "object" && !Array.isArray(rec) ? rec : null;
  } catch {
    return null;
  }
}

/**
 * A progress record → one log line, or null when the record says nothing new.
 * depth_export.py emits {stage:"depth_export", event}; splat_tsdf_mesh.py
 * emits {event:"progress", stage}. Both shapes land here.
 */
export function formatToolProgress(label, rec) {
  if (!rec) return null;
  if (rec.event === "progress" || (rec.stage && rec.event === undefined)) {
    const extra = Object.entries(rec)
      .filter(([k]) => k !== "event" && k !== "stage")
      .map(([k, v]) => `${k}=${v}`)
      .join(" ");
    return `${label} · ${rec.stage}${extra ? ` · ${extra}` : ""}`;
  }
  switch (rec.event) {
    case "select":
      return `${label} · ${rec.total} frames · ${rec.processed} through the model · ${rec.skipped} skipped`;
    case "model-loaded":
      return `${label} · model loaded on ${rec.device}`;
    case "frame":
      return `${label} · ${rec.name} · affine ${rec.inliers}/${rec.total} inliers · rms ${rec.rms_m} m`;
    case "refused":
      return `${label} · ${rec.name} REFUSED — ${rec.reason}`;
    case "window-done":
      return `${label} · window of ${rec.frames} in ${rec.seconds}s`;
    case "failed":
      return `${label} · FAILED — ${rec.error}`;
    case "done":
    case "summary":
      return `${label} · ${Object.entries(rec)
        .filter(([k]) => k !== "event" && k !== "stage")
        .map(([k, v]) => `${k}=${v}`)
        .join(" ")}`;
    default:
      return null;
  }
}

/** The tool's own refusal text out of a failed spawn's stderr. */
export function refusalDetail(stderr) {
  const lines = String(stderr || "")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  if (!lines.length) return null;
  return lines.find((line) => /^[\w.-]+\.py: /.test(line)) || lines[lines.length - 1];
}

/**
 * Spawn a real tool, stream its progress, and turn a non-zero exit into the
 * stage's visible failure. A refusal never returns — the caller cannot
 * mistake it for a completed stage.
 */
async function runTool({ python, args, cwd, env, label, log, onRecord }) {
  const records = [];
  try {
    await spawnLogged(python, args, { cwd, env }, (line) => {
      const rec = parseToolProgress(line);
      if (!rec) {
        log(line);
        return;
      }
      records.push(rec);
      onRecord?.(rec);
      const pretty = formatToolProgress(label, rec);
      if (pretty) log(pretty);
    });
  } catch (err) {
    if (err.code === "ENOENT") {
      throw new Error(
        `${label} refused: interpreter not found (${python}) — set ${
          label === "depth" ? "SPLAT_STUDIO_DEPTH_PYTHON" : "SPLAT_STUDIO_MESH_PYTHON"
        }`
      );
    }
    const detail = refusalDetail(err.stderr) || err.message;
    throw Object.assign(new Error(`${label} refused (exit ${err.code}): ${detail}`), {
      code: err.code,
      stderr: err.stderr,
    });
  }
  return records;
}

/** argv for depth_export.py. Exported so the contract is testable without a run. */
export function buildDepthArgs({ tool, siteDir, outDir, params = {} }) {
  const args = [
    tool,
    siteDir,
    "--images",
    path.join(siteDir, "images"),
    "--sparse",
    path.join(siteDir, "sparse", "0"),
    "--out",
    outDir,
    // depth_export.py's SUPPORTED_MODELS is ("vggt",) — it loads
    // facebook/VGGT-1B itself and refuses any other --model string.
    "--model",
    params.model || "vggt",
  ];
  if (params.stride != null) args.push("--stride", String(params.stride));
  if (params.maxFrames) args.push("--max-frames", String(params.maxFrames));
  if (params.confPct != null) args.push("--conf-pct", String(params.confPct));
  return args;
}

/**
 * What the tool must have actually produced before `.depth.done` may exist.
 * Throws — never returns a "partly ok".
 */
export function validateDepthArtifacts(outDir) {
  const pngs = (dir) =>
    fs.existsSync(dir) ? fs.readdirSync(dir).filter((n) => /\.png$/i.test(n)).sort() : [];
  const depthDir = path.join(outDir, "depth");
  const confDir = path.join(outDir, "conf");
  const depthPngs = pngs(depthDir);
  const confPngs = pngs(confDir);
  if (!depthPngs.length) throw new Error(`depth refused: no depth/*.png under ${outDir}`);
  if (!confPngs.length) throw new Error(`depth refused: no conf/*.png under ${outDir}`);
  const empty = depthPngs.filter((n) => fs.statSync(path.join(depthDir, n)).size === 0);
  if (empty.length) throw new Error(`depth refused: ${empty.length} zero-byte depth PNGs (${empty[0]}…)`);
  for (const [dir, names] of [[depthDir, depthPngs], [confDir, confPngs]]) {
    const first = path.join(dir, names[0]);
    const fd = fs.openSync(first, "r");
    const sig = Buffer.alloc(8);
    const read = fs.readSync(fd, sig, 0, 8, 0);
    fs.closeSync(fd);
    if (read < 8 || !sig.equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))) {
      throw new Error(`depth refused: ${path.basename(dir)}/${names[0]} is not a PNG`);
    }
  }

  const framesPath = path.join(outDir, "meta", "frames.json");
  if (!fs.existsSync(framesPath)) throw new Error("depth refused: no meta/frames.json — no affines were merged");
  let doc;
  try {
    doc = JSON.parse(fs.readFileSync(framesPath, "utf8"));
  } catch (err) {
    throw new Error(`depth refused: meta/frames.json did not parse (${err.message})`);
  }
  const frames = Array.isArray(doc?.frames) ? doc.frames : Array.isArray(doc) ? doc : null;
  if (!frames?.length) throw new Error("depth refused: meta/frames.json carries no frames");
  const fitted = frames.filter((f) => Number.isFinite(f?.a) && Number.isFinite(f?.b));
  if (!fitted.length) {
    throw new Error(
      `depth refused: 0 of ${frames.length} frames carry a finite affine (a, b) — VGGT ran but nothing became metric`
    );
  }
  return {
    doc,
    frames: frames.length,
    fitted: fitted.length,
    refused: frames.length - fitted.length,
    depthPngs: depthPngs.length,
    confPngs: confPngs.length,
  };
}

/**
 * Merge the staged per-frame affines into the site's own meta/frames.json.
 *
 * depth_export.py's merge emits `{"frames":[…]}` only, so writing its output
 * straight over the site would drop the ingest manifest's top-level keys
 * (source_video, fps, pose_source, cameras…). We merge instead. The tool's
 * per-frame `pose_source` lands under `depth_source` so the ingest's own SRT
 * provenance survives; it only fills `pose_source` when the frame had none.
 */
export function mergeDepthFrames(siteDoc, stagedDoc) {
  const staged = Array.isArray(stagedDoc?.frames) ? stagedDoc.frames : [];
  const apply = (frame, entry) => {
    const merged = { ...frame };
    for (const key of ["a", "b", "timestamp"]) if (key in entry) merged[key] = entry[key];
    if (entry.depth_fit) merged.depth_fit = entry.depth_fit;
    else delete merged.depth_fit;
    if (entry.pose_source != null) {
      merged.depth_source = entry.pose_source;
      if (merged.pose_source == null || merged.pose_source === "none") merged.pose_source = entry.pose_source;
    }
    return merged;
  };
  if (!siteDoc || !Array.isArray(siteDoc.frames)) {
    return { ...(siteDoc && typeof siteDoc === "object" && !Array.isArray(siteDoc) ? siteDoc : {}), frames: staged };
  }
  const byName = new Map(staged.filter((f) => typeof f?.name === "string").map((f) => [f.name, f]));
  const seen = new Set();
  const frames = siteDoc.frames.map((frame) => {
    const entry = typeof frame?.name === "string" ? byName.get(frame.name) : null;
    if (!entry) return frame;
    seen.add(frame.name);
    return apply(frame, entry);
  });
  for (const entry of staged) {
    if (typeof entry?.name === "string" && !seen.has(entry.name)) frames.push(entry);
  }
  return { ...siteDoc, frames };
}

/** Validate the staging tree, then install depth/ conf/ + merged affines. */
export function installDepthStaging(siteDir, stagingDir, log) {
  const checked = validateDepthArtifacts(stagingDir);
  for (const sub of ["depth", "conf"]) {
    const src = path.join(stagingDir, sub);
    const dest = path.join(siteDir, sub);
    fs.mkdirSync(dest, { recursive: true });
    for (const name of fs.readdirSync(dest)) {
      if (/\.png$/i.test(name)) fs.rmSync(path.join(dest, name), { force: true });
    }
    for (const name of fs.readdirSync(src)) fs.copyFileSync(path.join(src, name), path.join(dest, name));
  }
  const metaDir = path.join(siteDir, "meta");
  fs.mkdirSync(metaDir, { recursive: true });
  const framesPath = path.join(metaDir, "frames.json");
  let siteDoc = null;
  if (fs.existsSync(framesPath)) {
    try {
      siteDoc = JSON.parse(fs.readFileSync(framesPath, "utf8"));
    } catch {
      siteDoc = null; // unparseable manifest: the staged doc becomes the manifest
    }
  }
  const merged = mergeDepthFrames(siteDoc, checked.doc);
  fs.writeFileSync(framesPath, JSON.stringify(merged, null, 2) + "\n");
  const audit = {
    version: 1,
    stage: "depth",
    createdAt: new Date().toISOString(),
    model: "facebook/VGGT-1B",
    frames: checked.frames,
    fitted: checked.fitted,
    refused: checked.refused,
    depthPngs: checked.depthPngs,
    confPngs: checked.confPngs,
  };
  fs.writeFileSync(path.join(metaDir, "depth-audit.json"), JSON.stringify(audit, null, 2) + "\n");
  fs.rmSync(stagingDir, { recursive: true, force: true });
  log?.(`depth · ${checked.fitted}/${checked.frames} frames metric · ${checked.depthPngs} depth + ${checked.confPngs} conf PNGs`);
  return { ok: true, ...audit };
}

export async function runDepthExport(siteDir, params = {}, log = () => {}) {
  const env = depthEnv();
  if (!fs.existsSync(env.tool)) {
    throw new Error(`depth refused: depth_export.py not found at ${env.tool} — set SPLAT_STUDIO_DEPTH_TOOL`);
  }
  if (!fs.existsSync(path.join(siteDir, "images"))) {
    throw new Error("depth refused: no images/ — run video-ingest first");
  }
  for (const bin of ["cameras.bin", "images.bin", "points3D.bin"]) {
    if (!fs.existsSync(path.join(siteDir, "sparse", "0", bin))) {
      throw new Error(`depth refused: sparse/0/${bin} missing — depth fits its affine against COLMAP, run poses first`);
    }
  }
  const stagingDir = path.join(siteDir, DEPTH_STAGING);
  fs.rmSync(stagingDir, { recursive: true, force: true });
  fs.mkdirSync(stagingDir, { recursive: true });

  const args = buildDepthArgs({ tool: env.tool, siteDir, outDir: stagingDir, params });
  const childEnv = { ...process.env };
  if (env.vggtRepo) childEnv.VGGT_REPO = env.vggtRepo;
  log(`${env.python} ${args.join(" ")}`);
  if (env.vggtRepo) log(`VGGT_REPO=${env.vggtRepo}`);
  try {
    await runTool({ python: env.python, args, cwd: siteDir, env: childEnv, label: "depth", log });
  } catch (err) {
    fs.rmSync(stagingDir, { recursive: true, force: true });
    throw err;
  }
  const installed = installDepthStaging(siteDir, stagingDir, log);
  touchDone(siteDir, "depth");
  return installed;
}

function siteMcap(siteDir, params = {}) {
  if (params.mcap) {
    const full = path.resolve(siteDir, params.mcap);
    siteRel(siteDir, full);
    if (!fs.existsSync(full)) throw new Error(`mesh refused: configured mcap missing: ${params.mcap}`);
    return full;
  }
  for (const entry of captureInputsFromGraph(siteDir)) {
    if (!/\.mcap$/i.test(entry.relativePath)) continue;
    const full = path.join(siteDir, entry.relativePath);
    if (fs.existsSync(full)) return full;
  }
  for (const dir of [path.join(siteDir, "inputs"), siteDir]) {
    if (!fs.existsSync(dir)) continue;
    const hit = fs.readdirSync(dir).filter((n) => /\.mcap$/i.test(n)).sort()[0];
    if (hit) return path.join(dir, hit);
  }
  return null;
}

/**
 * Which mesher, and why. splat_tsdf_mesh.py when a trained splat exists
 * (TSDF over the poses tree's depth/, gated by conf/); tsdf_fuse.py as the
 * depth-only fallback over a scan mcap. SPLAT_STUDIO_MESH_TOOL overrides the
 * choice; the mode is read off the tool's own basename.
 */
export function resolveMeshTool(siteDir, params = {}, remote = false) {
  const env = meshEnv(remote);
  const splat = findSplatPly(siteDir);
  const tool = env.tool || (splat ? DEFAULT_MESH_SPLAT_TOOL : DEFAULT_MESH_FUSE_TOOL);
  const mode = /tsdf_fuse/i.test(path.basename(tool)) ? "fuse" : "splat";
  return { tool, mode, python: env.python, splat };
}

/** argv for the selected mesher. Exported so the contract is testable. */
export function buildMeshArgs({ tool, mode, siteDir, splat, mcap, params = {} }) {
  const outDir = path.join(siteDir, "mesh");
  const meshPly = path.join(outDir, "mesh.ply");
  if (mode === "splat") {
    if (!splat) {
      throw new Error(
        "mesh refused: no trained splat PLY — run train first, or point SPLAT_STUDIO_MESH_TOOL at tsdf_fuse.py for a depth-only fuse"
      );
    }
    const args = [
      tool,
      "--splat",
      splat,
      "--out",
      outDir,
      "--depth-mode",
      params.depthMode || "median",
      "--poses",
      siteDir,
    ];
    if (params.voxel != null) args.push("--voxel", String(params.voxel));
    if (params.orbitViews != null) args.push("--orbit-views", String(params.orbitViews));
    if (params.minConfidence != null) args.push("--min-confidence", String(params.minConfidence));
    return { args, outDir, meshPly };
  }
  if (!mcap) {
    throw new Error("mesh refused: tsdf_fuse.py fuses a scan .mcap and none is bound — import one in FEEDS or set params.mcap");
  }
  const args = [tool, mcap, path.join(outDir, "fused.ply"), "--mesh", meshPly];
  if (params.voxel != null) args.push("--voxel", String(params.voxel));
  if (params.maxDepth != null) args.push("--max-depth", String(params.maxDepth));
  return { args, outDir, meshPly };
}

/** mesh.ply must exist, be non-empty, be a PLY, and carry vertices. */
export function validateMeshPly(meshPly) {
  if (!fs.existsSync(meshPly)) {
    throw new Error(`mesh refused: ${path.basename(meshPly)} was never written — the mesher did not produce a surface`);
  }
  const bytes = fs.statSync(meshPly).size;
  if (bytes === 0) throw new Error("mesh refused: mesh.ply is zero bytes");
  const fd = fs.openSync(meshPly, "r");
  const head = Buffer.alloc(Math.min(512, bytes));
  fs.readSync(fd, head, 0, head.length, 0);
  fs.closeSync(fd);
  const text = head.toString("latin1");
  if (!text.startsWith("ply")) throw new Error("mesh refused: mesh.ply has no PLY magic");
  if (/element vertex\s+0\b/.test(text)) throw new Error("mesh refused: mesh.ply declares 0 vertices");
  return { bytes };
}

/** Validate mesh.ply, then write mesh/audit.json and earn `.mesh.done`. */
export function finishMesh(siteDir, { tool, mode, args, where = "mac" }, log = () => {}) {
  const outDir = path.join(siteDir, "mesh");
  const meshPly = path.join(outDir, "mesh.ply");
  const checked = validateMeshPly(meshPly);
  let meta = null;
  const metaPath = path.join(outDir, "mesh.meta.json");
  if (fs.existsSync(metaPath)) {
    try {
      meta = JSON.parse(fs.readFileSync(metaPath, "utf8"));
    } catch {
      meta = null;
    }
  }
  const audit = {
    version: 1,
    preview: false,
    where,
    createdAt: new Date().toISOString(),
    tool,
    mode,
    args,
    inputs: captureInputsFromGraph(siteDir),
    output: { ply: "mesh/mesh.ply", bytes: checked.bytes, meta },
  };
  fs.writeFileSync(path.join(outDir, "audit.json"), JSON.stringify(audit, null, 2) + "\n");
  touchDone(siteDir, "mesh");
  log(`mesh · wrote mesh/mesh.ply (${checked.bytes} bytes)${meta?.tris ? ` · ${meta.tris} tris` : ""}`);
  return { ok: true, ply: "mesh/mesh.ply", audit: "mesh/audit.json", bytes: checked.bytes, mode, tool, meta };
}

export async function runMeshTsdf(siteDir, params = {}, log = () => {}) {
  const { tool, mode, python, splat } = resolveMeshTool(siteDir, params);
  if (!fs.existsSync(tool)) {
    throw new Error(`mesh refused: mesher not found at ${tool} — set SPLAT_STUDIO_MESH_TOOL`);
  }
  const mcap = mode === "fuse" ? siteMcap(siteDir, params) : null;
  const { args, outDir } = buildMeshArgs({ tool, mode, siteDir, splat, mcap, params });
  fs.mkdirSync(outDir, { recursive: true });
  log(`mesh · ${mode} mode · ${python} ${args.join(" ")}`);
  await runTool({ python, args, cwd: siteDir, env: process.env, label: "mesh", log });
  return finishMesh(siteDir, { tool, mode, args, where: "mac" }, log);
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
  } else if (nodeId === "depth") {
    // Same tool, same argv, remote-rooted paths. No `.done` is written on the
    // host: the artifacts come back and are validated + installed locally.
    const env = depthEnv(true);
    const args = buildDepthArgs({
      tool: env.tool,
      siteDir: remoteRoot,
      outDir: path.posix.join(remoteRoot, DEPTH_STAGING),
      params,
    });
    const prefix = process.env.VGGT_REPO ? `VGGT_REPO=${shellQuote(process.env.VGGT_REPO)} ` : "";
    remoteCmd = `${prefix}${env.python} ${args.map(shellQuote).join(" ")}`;
  } else if (nodeId === "mesh") {
    const { tool, mode, python, splat } = resolveMeshTool(siteDir, params, true);
    const remoteSplat = splat ? path.posix.join(remoteRoot, siteRel(siteDir, splat)) : null;
    const localMcap = mode === "fuse" ? siteMcap(siteDir, params) : null;
    const { args } = buildMeshArgs({
      tool,
      mode,
      siteDir: remoteRoot,
      splat: remoteSplat,
      mcap: localMcap ? path.posix.join(remoteRoot, siteRel(siteDir, localMcap)) : null,
      params,
    });
    remoteCmd = `mkdir -p ${shellQuote(path.posix.join(remoteRoot, "mesh"))} && ${python} ${args.map(shellQuote).join(" ")}`;
  } else if (nodeId === "segment") {
    throw new Error("remote segment refuses stub .done — run on mac for the stub overlay, or wire modelaseg on the GPU host");
  } else {
    throw new Error(`no remote runner for ${nodeId} yet — refusing to write a remote .done nothing earned`);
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
    if (nodeId === "depth") {
      // Never ship a stale staging tree up: the push is --delete, so whatever
      // survives there would be read back as if the host had just written it.
      fs.rmSync(path.join(siteDir, DEPTH_STAGING), { recursive: true, force: true });
    }
    const result = await runRemote({
      host: target.host,
      siteDir,
      nodeId,
      params: { ...params, run: stage },
      log,
    });
    // The host ran the tool; the `.done` is still earned here, against the
    // artifacts that actually came back over rsync.
    if (nodeId === "depth") {
      const installed = installDepthStaging(siteDir, path.join(siteDir, DEPTH_STAGING), log);
      touchDone(siteDir, "depth");
      return { ok: true, remote: result, ...installed };
    }
    if (nodeId === "mesh") {
      const { tool, mode } = resolveMeshTool(siteDir, params, true);
      return { ok: true, remote: result, ...finishMesh(siteDir, { tool, mode, args: null, where: target.id }, log) };
    }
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
      return await runDepthExport(siteDir, params, log);
    }
    case "train": {
      return { ok: true, ...(await runTrain(siteDir, params, log)) };
    }
    case "mesh": {
      // params.method "preview" (or params.preview) keeps the decimated
      // splat reducer; the default is the real TSDF mesher, which refuses
      // rather than falling back when Open3D is not importable.
      if (params.preview === true || params.method === "preview") {
        return runMeshPreview(siteDir, params, log);
      }
      return await runMeshTsdf(siteDir, params, log);
    }
    case "thermal": {
      // No thermal-appearance producer is wired in this app yet (the v0 paint
      // step lives in docs/30-pipeline/thermal-ride-along.md). Refuse rather
      // than mark an empty thermal/ as done — a `.thermal.done` must be earned
      // by a validated `thermal/` appearance sidecar.
      throw new Error(
        "thermal: no thermal-appearance producer is wired — needs a trained splat plus time-aligned " +
          "thermal frames (inputs/assembled.mcap /thermal/image) projected to a vertex-ordered colour " +
          "sidecar; nothing was written and .thermal.done was not touched"
      );
    }
    case "segment": {
      // `.segment.done` is earned only after the artifacts validate — the
      // runner throws rather than marking a half-written seg/ as complete.
      const result = await runSegment(siteDir, params, log);
      touchDone(siteDir, "segment");
      return result;
    }
    case "mcap-merge": {
      return await runMcapAssemble(siteDir, params, log);
    }
    default:
      throw new Error(`no runner for node ${nodeId}`);
  }
}
