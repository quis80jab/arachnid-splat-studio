/**
 * The real `segment` stage.
 *
 * Spawns `tools/segment_run.py` over the site's ingested frames with a model
 * chosen in the MODELS panel, streams its JSON progress, validates what
 * landed on disk, and only then writes `.segment.done`.
 *
 * Every refusal is visible and named: no model selected, a model whose probe
 * says it is not an ultralytics segment checkpoint, no frames, no
 * torch/ultralytics in the interpreter, or artifacts that do not match the
 * frames the tool said it processed.
 */
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { probeModel, resolveModelId, segmentRuntime, cachedProbe, readRegistry, storeProbe } from "./models.mjs";

export const SEG_DIR = "seg";

const IMAGE_EXT = /\.(jpe?g|png)$/i;

/** argv for segment_run.py. Exported so the contract is testable without a run. */
export function buildSegmentArgs({ tool, siteDir, weights, outDir, imagesDir, params = {} }) {
  const args = [
    tool,
    "--site",
    siteDir,
    "--weights",
    weights,
    "--out",
    outDir,
    "--conf",
    String(params.conf ?? 0.25),
    "--stride",
    String(Math.max(1, Number(params.stride ?? 1))),
  ];
  if (imagesDir) args.push("--images", imagesDir);
  if (Number(params.maxFrames) > 0) args.push("--max-frames", String(Number(params.maxFrames)));
  if (Number(params.imgsz) > 0) args.push("--imgsz", String(Number(params.imgsz)));
  if (Number(params.tile) > 0) args.push("--tile", String(Number(params.tile)));
  if (params.device) args.push("--device", String(params.device));
  return args;
}

/** One progress record → one log line, or null when it says nothing new. */
export function formatSegmentProgress(rec) {
  if (!rec || typeof rec !== "object") return null;
  switch (rec.event) {
    case "select":
      return `segment · ${rec.total} frames · ${rec.processed} at stride ${rec.stride} · ${rec.skipped} skipped`;
    case "model-loaded":
      return `segment · ${rec.weights} on ${rec.device} · task=${rec.task} · classes ${(rec.classes || []).join(", ") || "none"}`;
    case "frame": {
      const conf = rec.max_conf == null ? "—" : Number(rec.max_conf).toFixed(2);
      const pct = (Number(rec.pixel_fraction || 0) * 100).toFixed(2);
      return `segment · ${rec.name} · ${rec.instances} inst · ${pct}% px · max conf ${conf} · ${rec.ms} ms`;
    }
    case "done":
      return (
        `segment · ${rec.frames} frames · ${rec.instances} instances in ${rec.frames_with_detections} frames · ` +
        `${(Number(rec.pixel_fraction_mean || 0) * 100).toFixed(3)}% px mean · ${rec.ms_per_frame} ms/frame`
      );
    default:
      return null;
  }
}

function parseLine(line) {
  const text = String(line).trim();
  if (!text.startsWith("{") || !text.endsWith("}")) return null;
  try {
    const rec = JSON.parse(text);
    return rec && typeof rec === "object" && !Array.isArray(rec) ? rec : null;
  } catch {
    return null;
  }
}

/** The tool's own refusal line out of a failed spawn's stderr. */
export function segmentRefusal(stderr) {
  const lines = String(stderr || "")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  if (!lines.length) return null;
  return lines.find((line) => line.startsWith("segment_run.py: ")) || lines[lines.length - 1];
}

function spawnSegment(python, args, { cwd, log }) {
  return new Promise((resolve, reject) => {
    const child = spawn(python, args, { cwd, shell: false });
    let stderr = "";
    const records = [];
    const take = (buffer, isErr) => {
      const text = buffer.toString();
      if (isErr) stderr += text;
      for (const line of text.split(/\r?\n/)) {
        if (!line) continue;
        const rec = parseLine(line);
        if (!rec) {
          log(line);
          continue;
        }
        records.push(rec);
        const pretty = formatSegmentProgress(rec);
        if (pretty) log(pretty);
      }
    };
    child.stdout?.on("data", (d) => take(d, false));
    child.stderr?.on("data", (d) => take(d, true));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve({ records, stderr });
      else reject(Object.assign(new Error(`segment_run.py exited ${code}`), { code, stderr }));
    });
  });
}

/**
 * What the tool must have actually produced before `.segment.done` may exist.
 * Throws — never returns a "partly ok".
 */
export function validateSegmentArtifacts(siteDir, outDir = path.join(siteDir, SEG_DIR)) {
  const summaryPath = path.join(outDir, "summary.json");
  if (!fs.existsSync(summaryPath)) throw new Error("segment refused: no seg/summary.json — the run wrote no summary");
  let summary;
  try {
    summary = JSON.parse(fs.readFileSync(summaryPath, "utf8"));
  } catch (error) {
    throw new Error(`segment refused: seg/summary.json did not parse (${error.message})`);
  }
  const frames = Array.isArray(summary?.frames) ? summary.frames : null;
  if (!frames?.length) throw new Error("segment refused: seg/summary.json carries no frames");

  const pngs = (dir) => (fs.existsSync(dir) ? fs.readdirSync(dir).filter((n) => /\.png$/i.test(n)) : []);
  const jpgs = (dir) => (fs.existsSync(dir) ? fs.readdirSync(dir).filter((n) => /\.jpe?g$/i.test(n)) : []);
  const masks = pngs(path.join(outDir, "masks"));
  const overlays = jpgs(path.join(outDir, "overlay"));
  if (masks.length !== frames.length) {
    throw new Error(`segment refused: ${masks.length} masks for ${frames.length} processed frames`);
  }
  if (overlays.length !== frames.length) {
    throw new Error(`segment refused: ${overlays.length} overlays for ${frames.length} processed frames`);
  }
  for (const frame of frames) {
    for (const [kind, rel] of [["mask", frame?.mask], ["overlay", frame?.overlay]]) {
      if (typeof rel !== "string" || !rel) throw new Error(`segment refused: frame ${frame?.index} has no ${kind} path`);
      const full = path.resolve(siteDir, rel);
      if (!fs.existsSync(full) || fs.statSync(full).size === 0) {
        throw new Error(`segment refused: ${kind} ${rel} is missing or zero bytes`);
      }
    }
  }
  const firstMask = path.resolve(siteDir, frames[0].mask);
  const signature = Buffer.alloc(8);
  const fd = fs.openSync(firstMask, "r");
  const read = fs.readSync(fd, signature, 0, 8, 0);
  fs.closeSync(fd);
  if (read < 8 || !signature.equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))) {
    throw new Error(`segment refused: ${frames[0].mask} is not a PNG`);
  }
  return {
    summary,
    frames: frames.length,
    masks: masks.length,
    overlays: overlays.length,
    instances: Number(summary?.totals?.instances ?? 0),
  };
}

/** The model this run will use, refusing a probe that says it cannot be driven. */
export async function resolveSegmentModel(siteDir, params = {}, env = process.env) {
  const resolved = resolveModelId(params.model ?? params.modelVersion, { siteDir, env });
  const registry = readRegistry(env);
  let probe = cachedProbe(registry, { path: resolved.path, bytes: resolved.bytes, mtime: resolved.mtime });
  if (!probe) {
    probe = await probeModel(resolved.path, { env });
    storeProbe({ path: resolved.path, bytes: resolved.bytes, mtime: resolved.mtime }, probe, env);
  }
  if (!probe.supported) {
    throw new Error(
      `segment refused: ${resolved.id} is not a model this stage can drive — ${probe.reason || "the probe found no ultralytics segment task"}`
    );
  }
  return { ...resolved, probe };
}

export async function runSegment(siteDir, params = {}, log = () => {}) {
  const runtime = segmentRuntime(process.env);
  if (!runtime.toolExists) {
    throw new Error(`segment refused: segment_run.py not found at ${runtime.tool} — set SPLAT_STUDIO_SEGMENT_TOOL`);
  }
  const imagesDir = path.join(siteDir, "images");
  const frames = fs.existsSync(imagesDir)
    ? fs.readdirSync(imagesDir).filter((name) => IMAGE_EXT.test(name))
    : [];
  if (!frames.length) {
    throw new Error("segment refused: no images/ frames — run video-ingest first");
  }

  const model = await resolveSegmentModel(siteDir, params);
  log(`segment · model ${model.id} · ${model.probe.classes?.join(", ") || "no class list"}`);

  // A stale seg/ would make the artifact count lie about this run.
  const outDir = path.join(siteDir, SEG_DIR);
  for (const sub of ["masks", "overlay"]) fs.rmSync(path.join(outDir, sub), { recursive: true, force: true });
  fs.rmSync(path.join(outDir, "summary.json"), { force: true });
  fs.mkdirSync(outDir, { recursive: true });

  const args = buildSegmentArgs({
    tool: runtime.tool,
    siteDir,
    weights: model.path,
    outDir,
    params,
  });
  log(`${runtime.python} ${args.join(" ")}`);
  try {
    await spawnSegment(runtime.python, args, { cwd: siteDir, log });
  } catch (error) {
    if (error.code === "ENOENT") {
      throw new Error(
        `segment refused: interpreter not found (${runtime.python}) — set SPLAT_STUDIO_SEGMENT_PYTHON`
      );
    }
    const detail = segmentRefusal(error.stderr) || error.message;
    throw Object.assign(new Error(`segment refused (exit ${error.code}): ${detail}`), {
      code: error.code,
      stderr: error.stderr,
    });
  }

  const checked = validateSegmentArtifacts(siteDir, outDir);
  const audit = {
    version: 1,
    stage: "segment",
    where: "mac",
    createdAt: new Date().toISOString(),
    model: { id: model.id, path: model.path, probe: model.probe },
    python: runtime.python,
    args,
    frames: checked.frames,
    instances: checked.instances,
    totals: checked.summary.totals || null,
  };
  fs.writeFileSync(path.join(outDir, "audit.json"), JSON.stringify(audit, null, 2) + "\n");
  return { ok: true, model: model.id, ...checked, summary: undefined, totals: checked.summary.totals || null };
}
