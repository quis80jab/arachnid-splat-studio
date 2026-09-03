/**
 * Model registry — "where do I add a model?" has an answer.
 *
 * Three roots, one id space:
 *   local  → the app's own registry (imports land here)
 *   gdrive → the synced Drive `Models/` folder
 *   site   → `<site>/models/`
 *
 * A model id is `<root>/<relative path>` — readable, stable, and resolvable
 * without consulting the cache. Probes are spawned out of process (a `.pt` is
 * a pickle; only the probe interpreter ever unpickles one) and cached in the
 * local registry keyed by size+mtime, so enumeration is cheap and a changed
 * file re-probes.
 *
 * Nothing here invents a model card. A probe that failed is stored and shown
 * as a failure, with the interpreter's own reason.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import crypto from "node:crypto";
import { execFile as execFileCb } from "node:child_process";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

const execFile = promisify(execFileCb);

// fileURLToPath, not `new URL(...).pathname`: the packaged bundle lives at
// `…/ARACHNID Splat Studio.app/…`, whose spaces come back percent-encoded.
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const APP_ROOT = path.resolve(__dirname, "..");

/** Weights this app is willing to list. `.mlpackage` is a directory bundle. */
export const MODEL_EXT = [".pt", ".onnx", ".mlpackage"];

export const DEFAULT_LOCAL_ROOT = path.join(
  os.homedir(),
  "Library",
  "Application Support",
  "arachnid-splat-studio-app",
  "models"
);

export const DEFAULT_DRIVE_ROOT = path.join(
  os.homedir(),
  "Library",
  "CloudStorage",
  "GoogleDrive-ben@arachnidsys.com",
  "My Drive"
);

export const DEFAULT_SEGMENT_PYTHON = path.join(os.homedir(), ".venvs", "crackseg", "bin", "python");
export const DEFAULT_SEGMENT_TOOL = path.join(APP_ROOT, "tools", "segment_run.py");
export const MODEL_PROBE_TOOL = path.join(APP_ROOT, "tools", "model_probe.py");

const MAX_WALK_DEPTH = 4;

/**
 * Where the Drive `Models/` folder is.
 *
 * `SPLAT_STUDIO_GDRIVE_ROOT` is the capture browser's root and is often
 * pointed at a captures folder, not at "My Drive". Models is its sibling, so
 * we try the root itself, then its parent, and only then fall back to the
 * default Drive mount. Nothing is hardcoded per user beyond that fallback,
 * which is the same default `lib/sources.mjs` already ships.
 */
export function deriveDriveModelsRoot(env = process.env, exists = fs.existsSync) {
  if (env.SPLAT_STUDIO_MODELS_ROOT) return path.resolve(env.SPLAT_STUDIO_MODELS_ROOT);
  const candidates = [];
  const gdrive = env.SPLAT_STUDIO_GDRIVE_ROOT ? path.resolve(env.SPLAT_STUDIO_GDRIVE_ROOT) : null;
  if (gdrive) {
    if (path.basename(gdrive) === "Models") candidates.push(gdrive);
    candidates.push(path.join(gdrive, "Models"));
    candidates.push(path.join(path.dirname(gdrive), "Models"));
  }
  candidates.push(path.join(DEFAULT_DRIVE_ROOT, "Models"));
  return candidates.find((candidate) => exists(candidate)) || candidates[0];
}

export function localModelsRoot(env = process.env) {
  return env.SPLAT_STUDIO_MODELS_LOCAL ? path.resolve(env.SPLAT_STUDIO_MODELS_LOCAL) : DEFAULT_LOCAL_ROOT;
}

/** The three roots, in the order the panel lists them. */
export function modelRoots({ siteDir, env = process.env } = {}) {
  const roots = [
    { id: "local", label: "LOCAL", path: localModelsRoot(env), writable: true },
    { id: "gdrive", label: "GDRIVE", path: deriveDriveModelsRoot(env), writable: false },
  ];
  if (siteDir) roots.push({ id: "site", label: "SITE", path: path.join(siteDir, "models"), writable: false });
  return roots.map((root) => ({ ...root, exists: fs.existsSync(root.path) }));
}

function isModelName(name) {
  return MODEL_EXT.some((ext) => name.toLowerCase().endsWith(ext));
}

/** Model files under one root, relative-pathed, depth-bounded, sorted. */
export function listModelFiles(root, depth = MAX_WALK_DEPTH) {
  const out = [];
  const walk = (dir, prefix, level) => {
    let names;
    try {
      names = fs.readdirSync(dir);
    } catch {
      return;
    }
    for (const name of names.sort()) {
      if (name.startsWith(".") || name === "node_modules") continue;
      const full = path.join(dir, name);
      const rel = prefix ? `${prefix}/${name}` : name;
      let stat;
      try {
        stat = fs.statSync(full);
      } catch {
        continue;
      }
      if (isModelName(name)) {
        out.push({ rel, path: full, bytes: dirBytes(full, stat), mtime: stat.mtime.toISOString() });
        continue;
      }
      if (stat.isDirectory() && level < depth) walk(full, rel, level + 1);
    }
  };
  walk(root, "", 0);
  return out;
}

function dirBytes(full, stat) {
  if (!stat.isDirectory()) return stat.size;
  let total = 0;
  const walk = (dir) => {
    for (const name of fs.readdirSync(dir)) {
      const child = path.join(dir, name);
      const st = fs.statSync(child);
      if (st.isDirectory()) walk(child);
      else total += st.size;
    }
  };
  try {
    walk(full);
  } catch {
    /* a partly-synced bundle still reports what it could read */
  }
  return total;
}

// ---------------------------------------------------------------------------
// Probe cache
// ---------------------------------------------------------------------------

function registryPath(env = process.env) {
  return path.join(localModelsRoot(env), "registry.json");
}

export function readRegistry(env = process.env) {
  const file = registryPath(env);
  if (!fs.existsSync(file)) return { version: 1, probes: {} };
  try {
    const doc = JSON.parse(fs.readFileSync(file, "utf8"));
    return { version: 1, probes: doc?.probes && typeof doc.probes === "object" ? doc.probes : {} };
  } catch {
    // A corrupt cache is a cache miss, never a listing failure.
    return { version: 1, probes: {} };
  }
}

function writeRegistry(registry, env = process.env) {
  const file = registryPath(env);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const temporary = `${file}.tmp`;
  fs.writeFileSync(temporary, JSON.stringify({ ...registry, version: 1 }, null, 2) + "\n");
  fs.renameSync(temporary, file);
}

/** A cached probe only counts for the exact bytes it was taken against. */
export function cachedProbe(registry, entry) {
  const cached = registry?.probes?.[entry.path];
  if (!cached) return null;
  if (cached.bytes !== entry.bytes || cached.mtime !== entry.mtime) return null;
  return cached.probe || null;
}

export function storeProbe(entry, probe, env = process.env) {
  const registry = readRegistry(env);
  registry.probes[entry.path] = {
    bytes: entry.bytes,
    mtime: entry.mtime,
    probedAt: new Date().toISOString(),
    probe,
  };
  writeRegistry(registry, env);
  return probe;
}

// ---------------------------------------------------------------------------
// Probe
// ---------------------------------------------------------------------------

export function probePython(env = process.env) {
  return env.SPLAT_STUDIO_MODEL_PROBE_PYTHON || env.SPLAT_STUDIO_SEGMENT_PYTHON || DEFAULT_SEGMENT_PYTHON;
}

/**
 * model_probe.py prints exactly one JSON object on stdout. Anything else is
 * an unreadable probe — never a guessed card.
 */
export function parseProbeOutput(stdout) {
  const line = String(stdout || "")
    .split(/\r?\n/)
    .map((entry) => entry.trim())
    .filter((entry) => entry.startsWith("{") && entry.endsWith("}"))
    .pop();
  if (!line) throw new Error("model_probe.py printed no JSON");
  const doc = JSON.parse(line);
  if (!doc || typeof doc !== "object" || Array.isArray(doc)) throw new Error("model_probe.py printed a non-object");
  return doc;
}

/** A probe that could not run at all, shaped like one that did. */
export function probeFailure(reason) {
  return {
    ok: false,
    supported: false,
    framework: null,
    task: null,
    classes: null,
    imgsz: null,
    reason: String(reason),
  };
}

export function probeTool(env = process.env) {
  return env.SPLAT_STUDIO_MODEL_PROBE_TOOL || MODEL_PROBE_TOOL;
}

export async function probeModel(modelPath, { env = process.env, python = probePython(env), tool = probeTool(env) } = {}) {
  if (!fs.existsSync(tool)) return probeFailure(`model_probe.py missing at ${tool}`);
  try {
    const { stdout } = await execFile(python, [tool, modelPath], {
      maxBuffer: 4 * 1024 * 1024,
      timeout: 180_000,
    });
    return parseProbeOutput(stdout);
  } catch (error) {
    if (error?.code === "ENOENT") {
      return probeFailure(`probe interpreter not found (${python}) — set SPLAT_STUDIO_MODEL_PROBE_PYTHON`);
    }
    if (error?.stdout) {
      try {
        return parseProbeOutput(error.stdout);
      } catch {
        /* fall through to the raw failure below */
      }
    }
    const stderr = String(error?.stderr || "").trim().split(/\r?\n/).filter(Boolean).pop();
    return probeFailure(stderr || error?.message || "probe failed");
  }
}

// ---------------------------------------------------------------------------
// Enumeration + resolution
// ---------------------------------------------------------------------------

export function modelId(rootId, rel) {
  return `${rootId}/${rel}`;
}

/** Every model across every root, with whatever probe the cache holds. */
export function listModels({ siteDir, env = process.env } = {}) {
  const registry = readRegistry(env);
  const roots = modelRoots({ siteDir, env });
  const models = [];
  for (const root of roots) {
    if (!root.exists) continue;
    for (const entry of listModelFiles(root.path)) {
      models.push({
        id: modelId(root.id, entry.rel),
        name: path.basename(entry.rel),
        rel: entry.rel,
        source: root.id,
        sourceLabel: root.label,
        path: entry.path,
        bytes: entry.bytes,
        mtime: entry.mtime,
        probe: cachedProbe(registry, entry),
        provenance: readProvenance(entry.path),
      });
    }
  }
  return models;
}

function readProvenance(modelPath) {
  const sidecar = `${modelPath}.model.json`;
  if (!fs.existsSync(sidecar)) return null;
  try {
    return JSON.parse(fs.readFileSync(sidecar, "utf8"));
  } catch {
    return null;
  }
}

/** id → the file on disk, or a refusal that names the id. */
export function resolveModelId(id, { siteDir, env = process.env } = {}) {
  const text = String(id || "").trim();
  if (!text) throw new Error("no model selected — pick one in MODELS and press USE FOR SEGMENT");
  const slash = text.indexOf("/");
  if (slash < 1) throw new Error(`model id must be "<root>/<path>" — got "${text}"`);
  const rootId = text.slice(0, slash);
  const rel = text.slice(slash + 1);
  if (!rel || rel.split("/").includes("..")) throw new Error(`model id escapes its root: ${text}`);
  const root = modelRoots({ siteDir, env }).find((entry) => entry.id === rootId);
  if (!root) throw new Error(`unknown model root "${rootId}" — expected local, gdrive, or site`);
  const full = path.join(root.path, rel);
  if (!fs.existsSync(full)) throw new Error(`model ${text} is not on disk at ${full}`);
  const stat = fs.statSync(full);
  return {
    id: text,
    rel,
    source: rootId,
    path: full,
    bytes: dirBytes(full, stat),
    mtime: stat.mtime.toISOString(),
  };
}

export function sha256File(file) {
  const hash = crypto.createHash("sha256");
  hash.update(fs.readFileSync(file));
  return hash.digest("hex");
}

/**
 * Copy a listed model into the local registry, with provenance.
 *
 * The sidecar records where it came from, its sha256, and the probe taken at
 * import — so a model in the registry can always answer "which file is this,
 * and what did it say about itself".
 */
export async function copyIntoRegistry(sourcePath, { sourceId = null, sourceRoot = null, env = process.env, probe = null } = {}) {
  if (!fs.existsSync(sourcePath)) throw new Error(`model not on disk: ${sourcePath}`);
  if (fs.statSync(sourcePath).isDirectory()) {
    throw new Error(`${path.basename(sourcePath)} is a bundle directory — import of .mlpackage bundles is not wired yet`);
  }
  const localRoot = localModelsRoot(env);
  fs.mkdirSync(localRoot, { recursive: true });
  const name = path.basename(sourcePath);
  const destination = path.join(localRoot, name);
  if (fs.existsSync(destination)) throw new Error(`local registry already holds ${name} — rename or remove it first`);

  const temporary = `${destination}.part`;
  try {
    fs.copyFileSync(sourcePath, temporary);
    const sha256 = sha256File(temporary);
    // Install first, then probe. ultralytics dispatches on the file suffix, so
    // probing `…​.pt.part` reads as an unknown format and would file a false
    // "unsupported" against a perfectly good checkpoint.
    fs.renameSync(temporary, destination);
    const taken = probe || (await probeModel(destination, { env }));
    const stat = fs.statSync(destination);
    const provenance = {
      version: 1,
      importedAt: new Date().toISOString(),
      sourceId: sourceId || sourcePath,
      sourcePath,
      sourceRoot: sourceRoot || "path",
      bytes: stat.size,
      sha256,
      probe: taken,
    };
    fs.writeFileSync(`${destination}.model.json`, JSON.stringify(provenance, null, 2) + "\n");
    storeProbe({ path: destination, bytes: stat.size, mtime: stat.mtime.toISOString() }, taken, env);
    return { id: modelId("local", name), ...provenance };
  } catch (error) {
    fs.rmSync(temporary, { force: true });
    throw error;
  }
}

export async function importModel({ id, siteDir, env = process.env, probe = null } = {}) {
  const resolved = resolveModelId(id, { siteDir, env });
  if (resolved.source === "local") throw new Error(`${id} is already in the local registry`);
  return copyIntoRegistry(resolved.path, {
    sourceId: resolved.id,
    sourceRoot: resolved.source,
    env,
    probe,
  });
}

// ---------------------------------------------------------------------------
// Native picker handoff. The renderer never names a path: Electron's main
// process authorizes the user's chosen file and hands back a short-lived
// token, the same shape the capture picker uses.
// ---------------------------------------------------------------------------

const modelAuthorizations = new Map();

export function authorizeModelPath(selectedPath) {
  const full = path.resolve(selectedPath);
  if (!fs.existsSync(full) || !fs.statSync(full).isFile() || !isModelName(full)) {
    throw new Error("selected file is not a .pt / .onnx model");
  }
  const token = crypto.randomUUID();
  modelAuthorizations.set(token, { path: full, expiresAt: Date.now() + 5 * 60 * 1000 });
  return { token, name: path.basename(full) };
}

export function consumeModelToken(token) {
  const authorization = modelAuthorizations.get(token);
  modelAuthorizations.delete(token);
  if (!authorization || authorization.expiresAt < Date.now()) throw new Error("model file authorization expired");
  return authorization.path;
}

/** What the segment stage would actually run with, right now. */
export function segmentRuntime(env = process.env) {
  const python = env.SPLAT_STUDIO_SEGMENT_PYTHON || DEFAULT_SEGMENT_PYTHON;
  const tool = env.SPLAT_STUDIO_SEGMENT_TOOL || DEFAULT_SEGMENT_TOOL;
  return {
    python,
    pythonExists: fs.existsSync(python),
    tool,
    toolExists: fs.existsSync(tool),
    probePython: probePython(env),
    pythonEnv: "SPLAT_STUDIO_SEGMENT_PYTHON",
  };
}
