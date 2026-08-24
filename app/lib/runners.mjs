/**
 * Stage runners + LichtFeld config emit + remote dispatch helpers.
 * One submit/sync contract for mac | 2080 | l4 (HANDOFF §4.0).
 */
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { promisify } from "node:util";
import { execFile as execFileCb } from "node:child_process";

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
    pre: ["*.mov", "*.mp4", "*.srt"],
    post: ["images/**", "meta/frames.json"],
  },
  "mcap-merge": {
    pre: ["*.mcap", "align-*.json"],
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
    post: ["train/**/*.ply", "train/**/*.licht", "*_30000.ply", "splat*.ply"],
  },
  mesh: {
    pre: ["train/**/*.ply", "splat*.ply", "depth/**", "conf/**"],
    post: ["mesh/**/*.ply", "mesh/**/*.obj", "*mesh*.ply"],
  },
  thermal: {
    pre: ["mesh/**", "train/**/*.ply"],
    post: ["thermal/**", "*THERMAL*"],
  },
  segment: {
    pre: ["images/**", "modela.json"],
    post: ["seg/**", "modela.json"],
  },
  viewer: {
    pre: ["**/*.ply", "**/*.spz", "**/*.sog"],
    post: ["**/*.ply", "**/*.spz", "**/*.sog"],
  },
};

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

async function runFfmpegIngest(siteDir, params, log) {
  const videos = fs
    .readdirSync(siteDir)
    .filter((f) => /\.(mov|mp4)$/i.test(f))
    .map((f) => path.join(siteDir, f));
  if (!videos.length) throw new Error("no .mov/.mp4 in site dir for video-ingest");
  const video = videos[0];
  const images = path.join(siteDir, "images");
  fs.mkdirSync(images, { recursive: true });
  const fps = params.fps ?? 2;
  const maxFrames = Number(params.maxFrames || 0);
  const args = ["-y", "-i", video, "-vf", `fps=${fps}`, path.join(images, "%04d.png")];
  if (maxFrames > 0) args.splice(1, 0, "-frames:v", String(maxFrames));
  log(`ffmpeg ingest ${path.basename(video)} fps=${fps}`);
  await spawnLogged("ffmpeg", args, { cwd: siteDir }, log);
  const frames = fs.readdirSync(images).filter((f) => /\.png$/i.test(f));
  const metaDir = path.join(siteDir, "meta");
  fs.mkdirSync(metaDir, { recursive: true });
  const srt = videos[0].replace(/\.(mov|mp4)$/i, ".srt");
  fs.writeFileSync(
    path.join(metaDir, "frames.json"),
    JSON.stringify(
      {
        source_video: path.basename(video),
        srt: fs.existsSync(srt) ? path.basename(srt) : null,
        fps,
        count: frames.length,
        pose_source: "pending",
        frames: frames.map((f, i) => ({
          id: i + 1,
          file: `images/${f}`,
          timestamp: null,
        })),
      },
      null,
      2
    )
  );
  touchDone(siteDir, "ingest");
  touchDone(siteDir, "frames");
  return { frames: frames.length };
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
    return { dry: true, cfgPath, cfg, cli: { bin, args } };
  }

  fs.mkdirSync(path.join(siteDir, "train"), { recursive: true });
  log(`${bin} ${args.join(" ")}`);
  await spawnLogged(bin, args, { cwd: siteDir }, log);
  touchDone(siteDir, "train");
  return { dry: false, cfgPath, cli: { bin, args } };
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
      fs.mkdirSync(path.join(siteDir, "mesh"), { recursive: true });
      log("mesh runner stub (tsdf_fuse / GW on GPU next)");
      touchDone(siteDir, "mesh");
      return { ok: true };
    }
    case "thermal": {
      fs.mkdirSync(path.join(siteDir, "thermal"), { recursive: true });
      touchDone(siteDir, "thermal");
      return { ok: true };
    }
    case "mcap-merge":
    case "segment": {
      log(`${nodeId}: interface stub — see HANDOFF`);
      touchDone(siteDir, stage);
      return { ok: true, stub: true };
    }
    default:
      throw new Error(`no runner for node ${nodeId}`);
  }
}
