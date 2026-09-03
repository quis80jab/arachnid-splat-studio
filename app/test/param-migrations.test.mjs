import test from "node:test";
import assert from "node:assert/strict";
import { migrateParams } from "../lib/param-migrations.mjs";

test("segment: legacy tileSize renames to tile, modelVersion is dropped", () => {
  const out = migrateParams("segment", { modelVersion: "stub-identity", tileSize: 512, conf: 0.2 });
  assert.deepEqual(out, { tile: 512, conf: 0.2 });
});

test("segment: an explicit current value wins over a renamed legacy one", () => {
  const out = migrateParams("segment", { tileSize: 512, tile: 640 });
  assert.deepEqual(out, { tile: 640 });
});

test("unknown dynamic keys survive (mcap-merge group/area are not declared in the default graph)", () => {
  const params = { group: "cb_0123456789abcdef", area: "Camp Washington", fps: 2 };
  // The mcap-merge transform normalises `videos`; everything else is untouched.
  assert.deepEqual(migrateParams("mcap-merge", params), { ...params, videos: [] });
  assert.deepEqual(migrateParams("poses", params), params);
});

test("non-object params pass through untouched", () => {
  assert.equal(migrateParams("segment", null), null);
  assert.equal(migrateParams("segment", undefined), undefined);
});
