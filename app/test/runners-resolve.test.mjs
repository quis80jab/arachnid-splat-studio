// First coverage of resolveAssembleInputs: the mcap-merge assembler now
// consumes the CONFIRMED take (graph.inputs + source.json roles) instead of
// re-classifying basenames, and refuses visibly on conflicts.
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { readGraphInputs, resolveAssembleInputs } from "../lib/runners.mjs";

function makeSite(inputs, { graph = true } = {}) {
  const site = fs.mkdtempSync(path.join(os.tmpdir(), "splat-resolve-"));
  fs.mkdirSync(path.join(site, "inputs"), { recursive: true });
  const graphInputs = [];
  for (const spec of inputs) {
    const rel = `inputs/${spec.name}`;
    if (!spec.missing) fs.writeFileSync(path.join(site, rel), spec.content ?? "stub");
    if (spec.sidecar !== false) {
      fs.writeFileSync(
        path.join(site, `${rel}.source.json`),
        JSON.stringify({
          version: 2, provider: "local", sourceId: spec.name, importedAt: "2026-08-29T12:00:00Z",
          bytes: 4, camera: spec.role, role: spec.role, roleSource: spec.roleSource || "explicit",
          groupId: spec.groupId ?? "tk_aaaaaaaaaaaa", groupKind: "dji-take", relativePath: rel,
        }) + "\n"
      );
    }
    graphInputs.push({
      relativePath: rel, provider: "local", sourceId: spec.name,
      importedAt: "2026-08-29T12:00:00Z", bytes: 4,
      camera: spec.role, role: spec.graphRole ?? spec.role, roleSource: spec.roleSource || "explicit",
      groupId: spec.groupId ?? "tk_aaaaaaaaaaaa", boundNode: spec.boundNode || "video-ingest",
    });
  }
  if (graph) {
    fs.writeFileSync(
      path.join(site, "studio-graph.json"),
      JSON.stringify({ version: 1, nodes: [], edges: [], inputs: graphInputs }, null, 2)
    );
  }
  return site;
}

test("resolves colour/z30/thermal/srt from the confirmed take roles", () => {
  const site = makeSite([
    { name: "DJI_0014.mp4", role: "xt2" },
    { name: "DJI_0015.mov", role: "thermal" },
    { name: "DJI_0016.mp4", role: "z30" },
    { name: "DJI_0014.srt", role: "srt" },
    { name: "DJI_0015.srt", role: "srt" },
  ]);
  const resolved = resolveAssembleInputs(site);
  assert.deepEqual(resolved.colors.map((c) => [c.camera, path.basename(c.path)]), [
    ["xt2", "DJI_0014.mp4"],
    ["z30", "DJI_0016.mp4"],
  ]);
  assert.equal(path.basename(resolved.thermal.path), "DJI_0015.mov");
  // two SRTs in the take: the primary colour's same-stem SRT anchors
  assert.equal(path.basename(resolved.srt), "DJI_0014.srt");
  fs.rmSync(site, { recursive: true, force: true });
});

test("explicit params override the take and still refuse when missing", () => {
  const site = makeSite([
    { name: "DJI_0014.mp4", role: "xt2" },
    { name: "other.mp4", role: "color" },   // would be a duplicate-colour refusal
  ]);
  const resolved = resolveAssembleInputs(site, { color: "inputs/other.mp4" });
  assert.equal(path.basename(resolved.colors[0].path), "other.mp4");
  assert.throws(
    () => resolveAssembleInputs(site, { color: "inputs/nope.mp4" }),
    /configured color missing/
  );
  fs.rmSync(site, { recursive: true, force: true });
});

test("inputs spanning two takes refuse until params.group picks one", () => {
  const site = makeSite([
    { name: "DJI_0014.mp4", role: "xt2", groupId: "tk_aaaaaaaaaaaa" },
    { name: "DJI_0019.mp4", role: "xt2", groupId: "tk_bbbbbbbbbbbb" },
  ]);
  assert.throws(() => resolveAssembleInputs(site), /span 2 takes.*set params\.group/s);
  const resolved = resolveAssembleInputs(site, { group: "tk_bbbbbbbbbbbb" });
  assert.equal(path.basename(resolved.colors[0].path), "DJI_0019.mp4");
  assert.throws(() => resolveAssembleInputs(site, { group: "tk_cccccccccccc" }), /no bound inputs carry group/);
  fs.rmSync(site, { recursive: true, force: true });
});

test("two inputs claiming one slot refuse instead of silently dropping", () => {
  const site = makeSite([
    { name: "DJI_0014.mp4", role: "xt2" },
    { name: "DJI_0018.mp4", role: "xt2" },
  ]);
  assert.throws(() => resolveAssembleInputs(site), /2 inputs claim the colour slot/);
  fs.rmSync(site, { recursive: true, force: true });
});

test("a capture-only take refuses honestly", () => {
  const site = makeSite([
    { name: "scan.bag", role: "bag", boundNode: "mcap-merge" },
    { name: "thermal.bin", role: "thermal-bin", boundNode: "mcap-merge" },
  ]);
  assert.throws(
    () => resolveAssembleInputs(site),
    /assemble refused: the bound take holds only capture files.*bag\/ATH1 transcode is not wired yet/s
  );
  fs.rmSync(site, { recursive: true, force: true });
});

test("bound inputs missing on disk refuse by name", () => {
  const site = makeSite([
    { name: "DJI_0014.mp4", role: "xt2", missing: true },
  ]);
  assert.throws(() => resolveAssembleInputs(site), /bound inputs missing on disk — inputs\/DJI_0014\.mp4/);
  fs.rmSync(site, { recursive: true, force: true });
});

test("legacy sites without take provenance keep the basename scan", () => {
  const site = fs.mkdtempSync(path.join(os.tmpdir(), "splat-resolve-legacy-"));
  fs.mkdirSync(path.join(site, "inputs"), { recursive: true });
  fs.writeFileSync(path.join(site, "inputs", "xt2-flight.mp4"), "stub");
  fs.writeFileSync(path.join(site, "inputs", "thermal-flight.mov"), "stub");
  fs.writeFileSync(path.join(site, "inputs", "xt2-flight.srt"), "stub");
  const resolved = resolveAssembleInputs(site);
  assert.equal(path.basename(resolved.colors[0].path), "xt2-flight.mp4");
  assert.equal(path.basename(resolved.thermal.path), "thermal-flight.mov");
  assert.equal(path.basename(resolved.srt), "xt2-flight.srt");
  fs.rmSync(site, { recursive: true, force: true });
});

test("readGraphInputs merges graph entries with source.json provenance", () => {
  const site = makeSite([{ name: "DJI_0014.mp4", role: "xt2", graphRole: null }]);
  const [entry] = readGraphInputs(site);
  assert.equal(entry.role, "xt2");           // recovered from the sidecar
  assert.equal(entry.groupId, "tk_aaaaaaaaaaaa");
  assert.equal(entry.exists, true);
  fs.rmSync(site, { recursive: true, force: true });
});
