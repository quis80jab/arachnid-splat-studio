import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { runResplatPass, writeAsciiSplatPly } from "../lib/resplat-pass.mjs";

function boxScene() {
  const gaussians = [];
  const wall = (x, y, z) => gaussians.push({ x, y, z, r: 0.55, g: 0.52, b: 0.48, opacity: 8 });
  for (let x = 0; x <= 10; x++) {
    for (let z = 0; z <= 10; z++) wall(x * 0.2, 0, z * 0.2); // floor
    for (let z = 0; z <= 10; z++) wall(x * 0.2, 2, z * 0.2); // ceiling
    for (let y = 0; y <= 10; y++) {
      wall(x * 0.2, y * 0.2, 0);
      wall(x * 0.2, y * 0.2, 2);
    }
  }
  for (let z = 0; z <= 10; z++) {
    for (let y = 0; y <= 10; y++) {
      wall(0, y * 0.2, z * 0.2);
      wall(2, y * 0.2, z * 0.2);
    }
  }
  gaussians.push({ x: 1, y: 1, z: 1, r: 0.55, g: 0.52, b: 0.48, opacity: 8 }); // interior, matches walls
  gaussians.push({ x: 1.05, y: 1.1, z: 0.95, r: 1, g: 0, b: 0, opacity: 8 }); // interior outlier
  gaussians.push({ x: 1, y: -0.4, z: 1, r: 0.55, g: 0.52, b: 0.48, opacity: 8 }); // below floor, matches
  gaussians.push({ x: 0.8, y: -0.45, z: 0.7, r: 0, g: 0.2, b: 1, opacity: 8 }); // below floor outlier
  return gaussians;
}

test("resplat snaps matching interior/floor leaks and drops color outliers", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "resplat-"));
  const src = path.join(dir, "scene.ply");
  const dest = path.join(dir, "clean.ply");
  writeAsciiSplatPly(src, boxScene());
  const audit = runResplatPass(src, dest, { thumbsDir: path.join(dir, "thumbs") });
  assert.ok(audit.snapped >= 1, `expected snaps, got ${JSON.stringify(audit)}`);
  assert.ok(audit.dropped >= 1, `expected drops, got ${JSON.stringify(audit)}`);
  assert.ok(audit.outputCount < audit.inputCount);
  assert.equal(fs.existsSync(dest), true);
  assert.ok(audit.thumbs.length >= 3);
});
