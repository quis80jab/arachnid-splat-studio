import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { runNodeJob } from "../lib/runners.mjs";

test("thermal refuses instead of marking an empty thermal/ as done", async () => {
  const siteDir = fs.mkdtempSync(path.join(os.tmpdir(), "ssa-thermal-"));
  await assert.rejects(
    runNodeJob({ nodeId: "thermal", where: "mac", target: { id: "mac", kind: "local" }, siteDir, params: {}, siteName: "t", onLog: () => {} }),
    /thermal-appearance producer/
  );
  assert.equal(fs.existsSync(path.join(siteDir, ".thermal.done")), false, "no sentinel may be written");
  assert.equal(fs.existsSync(path.join(siteDir, "thermal")), false, "no empty thermal/ may be created");
});
