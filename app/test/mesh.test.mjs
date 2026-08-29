import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { runMeshPreview, runNodeJob } from "../lib/runners.mjs";

function asciiPly(count = 40) {
  const verts = [];
  for (let i = 0; i < count; i++) verts.push(`${i} ${i * 0.1} 0 200 180 160`);
  return ["ply", "format ascii 1.0", `element vertex ${count}`, "property float x", "property float y", "property float z", "property uchar red", "property uchar green", "property uchar blue", "end_header", ...verts, ""].join("\n");
}

test("mesh without a splat PLY does not invent a mid-graph mesh", async () => {
  const siteDir = fs.mkdtempSync(path.join(os.tmpdir(), "splat-mesh-"));
  try {
    assert.throws(() => runMeshPreview(siteDir, {}, () => {}), /mesh is last/);
    await assert.rejects(
      () => runNodeJob({
        nodeId: "mesh",
        run: "mesh",
        where: "l4",
        target: { id: "l4", kind: "remote", host: null },
        siteDir,
        params: {},
        onLog: () => {},
      }),
      /no host/
    );
  } finally {
    fs.rmSync(siteDir, { recursive: true, force: true });
  }
});

test("mac mesh writes reduced preview.ply and audit.json", () => {
  const siteDir = fs.mkdtempSync(path.join(os.tmpdir(), "splat-mesh-"));
  try {
    fs.mkdirSync(path.join(siteDir, "train"), { recursive: true });
    fs.writeFileSync(path.join(siteDir, "train", "splat.ply"), asciiPly(40));
    fs.writeFileSync(
      path.join(siteDir, "studio-graph.json"),
      JSON.stringify({ inputs: [{ relativePath: "inputs/scan.mcap" }] })
    );
    const result = runMeshPreview(siteDir, { pointStride: 4, maxPoints: 20 }, () => {});
    assert.equal(result.ok, true);
    assert.equal(fs.existsSync(path.join(siteDir, "mesh", "preview.ply")), true);
    const audit = JSON.parse(fs.readFileSync(path.join(siteDir, "mesh", "audit.json"), "utf8"));
    assert.equal(audit.preview, true);
    assert.equal(audit.output.ply, "mesh/preview.ply");
    assert.ok(audit.output.vertexCount <= 20);
    assert.equal(audit.inputs[0].relativePath, "inputs/scan.mcap");
    assert.equal(fs.existsSync(path.join(siteDir, ".mesh.done")), true);
  } finally {
    fs.rmSync(siteDir, { recursive: true, force: true });
  }
});
