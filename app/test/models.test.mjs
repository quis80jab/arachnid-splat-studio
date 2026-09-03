/**
 * Model registry — enumeration across roots, probe caching, id resolution,
 * and import provenance.
 *
 * The probe itself is a spawned interpreter, so what is tested here is the
 * contract around it: which files get listed, when a cached probe is stale,
 * what a malformed probe does (refuse, never guess), and that an import
 * records where the bytes came from.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import {
  cachedProbe,
  copyIntoRegistry,
  deriveDriveModelsRoot,
  importModel,
  listModelFiles,
  listModels,
  modelId,
  modelRoots,
  parseProbeOutput,
  probeFailure,
  probeModel,
  readRegistry,
  resolveModelId,
  segmentRuntime,
  sha256File,
  storeProbe,
} from "../lib/models.mjs";

function tmpdir(label) {
  return fs.mkdtempSync(path.join(os.tmpdir(), `splat-models-${label}-`));
}

const SUPPORTED = {
  ok: true,
  supported: true,
  framework: "ultralytics",
  task: "segment",
  classes: ["crack"],
  imgsz: 640,
  reason: null,
};

test("the Drive Models root is derived, not hardcoded to one capture folder", () => {
  const seen = new Set(["/drive/My Drive/Models"]);
  const exists = (candidate) => seen.has(candidate);

  // Explicit override always wins.
  assert.equal(
    deriveDriveModelsRoot({ SPLAT_STUDIO_MODELS_ROOT: "/elsewhere/Models" }, exists),
    "/elsewhere/Models"
  );

  // GDRIVE_ROOT pointing at a captures folder finds Models as its sibling.
  assert.equal(
    deriveDriveModelsRoot({ SPLAT_STUDIO_GDRIVE_ROOT: "/drive/My Drive/Captures" }, exists),
    "/drive/My Drive/Models"
  );

  // GDRIVE_ROOT pointing at My Drive itself finds Models beneath it.
  assert.equal(
    deriveDriveModelsRoot({ SPLAT_STUDIO_GDRIVE_ROOT: "/drive/My Drive" }, exists),
    "/drive/My Drive/Models"
  );

  // Already pointed at Models: keep it.
  assert.equal(
    deriveDriveModelsRoot({ SPLAT_STUDIO_GDRIVE_ROOT: "/drive/My Drive/Models" }, exists),
    "/drive/My Drive/Models"
  );
});

test("deriving a Models root never invents a directory that exists nowhere", () => {
  const root = deriveDriveModelsRoot({ SPLAT_STUDIO_GDRIVE_ROOT: "/nope/Captures" }, () => false);
  // Falls through to the first candidate; the caller sees exists:false, not a lie.
  assert.equal(root, "/nope/Captures/Models");
});

test("enumeration finds weights by extension, bounded and sorted", () => {
  const root = tmpdir("list");
  fs.mkdirSync(path.join(root, "runs", "exp1"), { recursive: true });
  fs.writeFileSync(path.join(root, "b.pt"), "b");
  fs.writeFileSync(path.join(root, "a.onnx"), "a");
  fs.writeFileSync(path.join(root, "notes.txt"), "no");
  fs.writeFileSync(path.join(root, ".hidden.pt"), "no");
  fs.writeFileSync(path.join(root, "runs", "exp1", "best.pt"), "nested");
  fs.mkdirSync(path.join(root, "Bundle.mlpackage"));
  fs.writeFileSync(path.join(root, "Bundle.mlpackage", "weights.bin"), "1234");

  const found = listModelFiles(root).map((entry) => entry.rel);
  assert.deepEqual(found, ["Bundle.mlpackage", "a.onnx", "b.pt", "runs/exp1/best.pt"]);

  const bundle = listModelFiles(root).find((entry) => entry.rel === "Bundle.mlpackage");
  assert.equal(bundle.bytes, 4, "an .mlpackage reports the bundle's total bytes");
});

test("a cached probe only counts for the bytes it was taken against", () => {
  const dir = tmpdir("cache");
  const env = { SPLAT_STUDIO_MODELS_LOCAL: dir, SPLAT_STUDIO_GDRIVE_ROOT: "/nowhere" };
  const file = path.join(dir, "m.pt");
  fs.writeFileSync(file, "one");
  const stat = fs.statSync(file);
  const entry = { path: file, bytes: stat.size, mtime: stat.mtime.toISOString() };
  storeProbe(entry, SUPPORTED, env);

  assert.deepEqual(cachedProbe(readRegistry(env), entry), SUPPORTED);
  assert.equal(cachedProbe(readRegistry(env), { ...entry, bytes: 99 }), null, "a resized file re-probes");
  assert.equal(cachedProbe(readRegistry(env), { ...entry, mtime: "2000-01-01T00:00:00.000Z" }), null);
});

test("a corrupt registry is a cache miss, not a listing failure", () => {
  const dir = tmpdir("corrupt");
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, "registry.json"), "{not json");
  const env = { SPLAT_STUDIO_MODELS_LOCAL: dir, SPLAT_STUDIO_GDRIVE_ROOT: "/nowhere" };
  assert.deepEqual(readRegistry(env), { version: 1, probes: {} });
});

test("probe output is parsed strictly — a chatty interpreter cannot fake a card", () => {
  assert.deepEqual(parseProbeOutput('warming up\n{"ok":true,"supported":true}\n'), {
    ok: true,
    supported: true,
  });
  assert.throws(() => parseProbeOutput("no json here"), /printed no JSON/);
  assert.throws(() => parseProbeOutput("[1,2]"), /printed no JSON/);
  const failure = probeFailure("no torch");
  assert.equal(failure.supported, false);
  assert.equal(failure.reason, "no torch");
});

test("listing merges cached probes and leaves the rest visibly unprobed", () => {
  const local = tmpdir("local");
  const site = tmpdir("site");
  fs.mkdirSync(path.join(site, "models"), { recursive: true });
  fs.writeFileSync(path.join(local, "known.pt"), "aaa");
  fs.writeFileSync(path.join(site, "models", "unknown.pt"), "bbb");
  const env = { SPLAT_STUDIO_MODELS_LOCAL: local, SPLAT_STUDIO_MODELS_ROOT: "/nowhere/Models" };
  const stat = fs.statSync(path.join(local, "known.pt"));
  storeProbe({ path: path.join(local, "known.pt"), bytes: stat.size, mtime: stat.mtime.toISOString() }, SUPPORTED, env);

  const models = listModels({ siteDir: site, env });
  const byId = new Map(models.map((model) => [model.id, model]));
  assert.equal(byId.get("local/known.pt").probe.task, "segment");
  assert.equal(byId.get("site/unknown.pt").probe, null, "never probed reads as null, not as unsupported");

  const roots = modelRoots({ siteDir: site, env });
  assert.deepEqual(roots.map((root) => root.id), ["local", "gdrive", "site"]);
  assert.equal(roots.find((root) => root.id === "gdrive").exists, false);
});

test("model ids resolve inside their root and refuse everything else", () => {
  const local = tmpdir("resolve");
  fs.writeFileSync(path.join(local, "m.pt"), "x");
  const env = { SPLAT_STUDIO_MODELS_LOCAL: local, SPLAT_STUDIO_MODELS_ROOT: "/nowhere" };

  const resolved = resolveModelId("local/m.pt", { env });
  assert.equal(resolved.path, path.join(local, "m.pt"));
  assert.equal(resolved.source, "local");
  assert.equal(modelId("local", "m.pt"), "local/m.pt");

  assert.throws(() => resolveModelId("", { env }), /no model selected/);
  assert.throws(() => resolveModelId("bare.pt", { env }), /must be "<root>\/<path>"/);
  assert.throws(() => resolveModelId("local/../escape.pt", { env }), /escapes its root/);
  assert.throws(() => resolveModelId("nas/m.pt", { env }), /unknown model root "nas"/);
  assert.throws(() => resolveModelId("local/missing.pt", { env }), /is not on disk/);
});

test("import copies into the local registry with real provenance", async () => {
  const local = tmpdir("import-local");
  const drive = tmpdir("import-drive");
  fs.writeFileSync(path.join(drive, "CrackSeg.pt"), "weights-bytes");
  const env = { SPLAT_STUDIO_MODELS_LOCAL: local, SPLAT_STUDIO_MODELS_ROOT: drive };

  const provenance = await importModel({ id: "gdrive/CrackSeg.pt", env, probe: SUPPORTED });
  assert.equal(provenance.id, "local/CrackSeg.pt");
  assert.equal(provenance.sourceId, "gdrive/CrackSeg.pt");
  assert.equal(provenance.sourcePath, path.join(drive, "CrackSeg.pt"));
  assert.equal(provenance.sha256, sha256File(path.join(drive, "CrackSeg.pt")));
  assert.deepEqual(provenance.probe, SUPPORTED);

  const sidecar = JSON.parse(fs.readFileSync(path.join(local, "CrackSeg.pt.model.json"), "utf8"));
  assert.equal(sidecar.sha256, provenance.sha256);
  assert.equal(fs.readFileSync(path.join(local, "CrackSeg.pt"), "utf8"), "weights-bytes");

  // The import's probe is cached against the copy, so it lists as probed.
  const listed = listModels({ env }).find((model) => model.id === "local/CrackSeg.pt");
  assert.equal(listed.probe.supported, true);
  assert.equal(listed.provenance.sourceId, "gdrive/CrackSeg.pt");

  await assert.rejects(importModel({ id: "gdrive/CrackSeg.pt", env, probe: SUPPORTED }), /already holds/);
  await assert.rejects(importModel({ id: "local/CrackSeg.pt", env, probe: SUPPORTED }), /already in the local registry/);
});

test("the import probes the installed file, not the .part it was staged as", async () => {
  const local = tmpdir("probe-target-local");
  const drive = tmpdir("probe-target-drive");
  fs.writeFileSync(path.join(drive, "CrackSeg.pt"), "weights");

  // A fake probe that reports the path it was handed. ultralytics dispatches
  // on the file suffix, so probing `CrackSeg.pt.part` would file a false
  // "unknown weights format" against a perfectly good checkpoint.
  const tool = path.join(local, "..", "echo-probe.mjs");
  fs.writeFileSync(
    tool,
    `console.log(JSON.stringify({ ok: true, supported: true, task: "segment", probedPath: process.argv[2] }));\n`
  );
  const env = {
    SPLAT_STUDIO_MODELS_LOCAL: local,
    SPLAT_STUDIO_MODELS_ROOT: drive,
    SPLAT_STUDIO_MODEL_PROBE_PYTHON: process.execPath,
    SPLAT_STUDIO_MODEL_PROBE_TOOL: tool,
  };

  const provenance = await importModel({ id: "gdrive/CrackSeg.pt", env });
  assert.equal(provenance.probe.probedPath, path.join(local, "CrackSeg.pt"));
  assert.equal(provenance.probe.probedPath.endsWith(".part"), false);
  assert.equal(provenance.probe.supported, true);
  assert.equal(fs.existsSync(path.join(local, "CrackSeg.pt.part")), false, "no staging file is left behind");
});

test("a probe interpreter that is not there is a named failure, not a crash", async () => {
  const dir = tmpdir("probe-nopython");
  fs.writeFileSync(path.join(dir, "m.pt"), "x");
  const probe = await probeModel(path.join(dir, "m.pt"), {
    env: { SPLAT_STUDIO_MODEL_PROBE_PYTHON: path.join(dir, "no-such-python") },
  });
  assert.equal(probe.supported, false);
  assert.match(probe.reason, /probe interpreter not found .* SPLAT_STUDIO_MODEL_PROBE_PYTHON/);
});

test("importing a picked path records the picker as the source", async () => {
  const local = tmpdir("picked-local");
  const elsewhere = tmpdir("picked-src");
  const source = path.join(elsewhere, "best.pt");
  fs.writeFileSync(source, "picked");
  const env = { SPLAT_STUDIO_MODELS_LOCAL: local, SPLAT_STUDIO_MODELS_ROOT: "/nowhere" };

  const provenance = await copyIntoRegistry(source, { sourceRoot: "picker", env, probe: SUPPORTED });
  assert.equal(provenance.id, "local/best.pt");
  assert.equal(provenance.sourceRoot, "picker");
  assert.equal(provenance.sourcePath, source);
  await assert.rejects(copyIntoRegistry(path.join(elsewhere, "nope.pt"), { env }), /not on disk/);
});

test("the segment runtime names the interpreter it would actually use", () => {
  const runtime = segmentRuntime({ SPLAT_STUDIO_SEGMENT_PYTHON: "/nope/python", SPLAT_STUDIO_SEGMENT_TOOL: "/nope/tool.py" });
  assert.equal(runtime.python, "/nope/python");
  assert.equal(runtime.pythonExists, false);
  assert.equal(runtime.toolExists, false);
  assert.equal(runtime.pythonEnv, "SPLAT_STUDIO_SEGMENT_PYTHON");
});
