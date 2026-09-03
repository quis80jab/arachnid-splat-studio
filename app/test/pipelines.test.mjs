import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import {
  RECENT_LIMIT,
  defaultAppDir,
  listPipelines,
  pipelinePath,
  pushRecent,
  readPipeline,
  readRecent,
  slugPipelineName,
  touchRecent,
  writePipeline,
} from "../lib/pipelines.mjs";
import { pipelineTitle, recentRowState } from "../public/file-menu.js";

function roots() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "splat-pipelines-"));
  return { siteDir: path.join(dir, "site"), appDir: path.join(dir, "app"), dir };
}

// ---------------------------------------------------------------------------
// Names and paths
// ---------------------------------------------------------------------------

test("a typed name becomes a filename you can find again", () => {
  assert.equal(slugPipelineName("Orbit Tuned"), "orbit-tuned");
  assert.equal(slugPipelineName("  DJI 0014 / night  "), "dji-0014-night");
  assert.equal(slugPipelineName("v2.1_thermal"), "v2-1-thermal");
  assert.equal(slugPipelineName("a".repeat(200)).length, 64);
});

test("a name with nothing in it is refused, not turned into '.json'", () => {
  for (const name of ["", "   ", "///", "...", "-", null, undefined, "!!!"]) {
    assert.throws(() => slugPipelineName(name), /must contain a letter or digit/);
  }
});

test("traversal cannot escape the pipelines directory", () => {
  const r = roots();
  for (const name of ["../../etc/passwd", "..", "../secrets", "/etc/hosts", "a/../../b"]) {
    let thrown = null;
    let result = null;
    try {
      result = pipelinePath("site", name, r);
    } catch (error) {
      thrown = error;
    }
    if (thrown) continue;
    // Anything that does slug must still land directly inside pipelines/.
    assert.equal(path.dirname(result), path.join(r.siteDir, "pipelines"));
    assert.ok(!result.includes(".."), `${name} produced ${result}`);
  }
  assert.equal(
    pipelinePath("site", "../../etc/passwd", r),
    path.join(r.siteDir, "pipelines", "etc-passwd.json")
  );
});

test("an unknown scope is refused", () => {
  const r = roots();
  assert.throws(() => pipelinePath("elsewhere", "x", r), /unknown pipeline scope/);
});

test("site and library pipelines land in their own directories", () => {
  const r = roots();
  assert.equal(pipelinePath("site", "one", r), path.join(r.siteDir, "pipelines", "one.json"));
  assert.equal(pipelinePath("library", "one", r), path.join(r.appDir, "pipelines", "one.json"));
});

// ---------------------------------------------------------------------------
// Round trip
// ---------------------------------------------------------------------------

test("a graph written under a name reads back as the same graph", () => {
  const r = roots();
  const graph = { version: 1, nodes: [{ id: "train", params: { iters: 30000 } }], edges: [["train", "mesh"]] };
  const record = writePipeline("site", "Orbit Tuned", graph, r);
  assert.equal(record.name, "orbit-tuned");
  assert.ok(record.bytes > 0);
  assert.deepEqual(readPipeline("site", "orbit-tuned", r), graph);
  // The name the user typed finds the same file.
  assert.deepEqual(readPipeline("site", "Orbit Tuned", r), graph);
});

test("reading a pipeline that is not there says so", () => {
  const r = roots();
  assert.throws(() => readPipeline("site", "ghost", r), /no pipeline named ghost/);
});

test("listing shows this site's pipelines before the app library", () => {
  const r = roots();
  writePipeline("library", "shared", { nodes: [], edges: [] }, r);
  writePipeline("site", "local", { nodes: [], edges: [] }, r);
  const list = listPipelines(r);
  assert.deepEqual(
    list.map((entry) => `${entry.scope}/${entry.name}`),
    ["site/local", "library/shared"]
  );
});

test("listing a site with no pipelines directory is empty, not an error", () => {
  assert.deepEqual(listPipelines(roots()), []);
});

// ---------------------------------------------------------------------------
// Recent
// ---------------------------------------------------------------------------

test("recent puts the newest first and never lists one twice", () => {
  let list = [];
  list = pushRecent(list, { site: "/s", scope: "site", name: "a" });
  list = pushRecent(list, { site: "/s", scope: "site", name: "b" });
  list = pushRecent(list, { site: "/s", scope: "site", name: "a" });
  assert.deepEqual(list.map((entry) => entry.name), ["a", "b"]);
});

test("the same name in a different site or scope is a different entry", () => {
  let list = pushRecent([], { site: "/s", scope: "site", name: "a" });
  list = pushRecent(list, { site: "/other", scope: "site", name: "a" });
  list = pushRecent(list, { site: "/s", scope: "library", name: "a" });
  assert.equal(list.length, 3);
});

test("recent stops at ten", () => {
  let list = [];
  for (let i = 0; i < 25; i += 1) list = pushRecent(list, { site: "/s", scope: "site", name: `p${i}` });
  assert.equal(list.length, RECENT_LIMIT);
  assert.equal(list[0].name, "p24");
  assert.equal(list.at(-1).name, "p15");
});

test("a junk entry never enters the list", () => {
  const list = [{ site: "/s", scope: "site", name: "keep" }];
  assert.deepEqual(pushRecent(list, {}), list);
  assert.deepEqual(pushRecent(list, { scope: "site" }), list);
  assert.deepEqual(pushRecent(null, { scope: "site", name: "a" }).length, 1);
});

test("recent survives a round trip through disk and shrugs off a mangled file", () => {
  const r = roots();
  touchRecent(r.appDir, { site: r.siteDir, scope: "site", name: "one" });
  touchRecent(r.appDir, { site: r.siteDir, scope: "library", name: "two" });
  const list = readRecent(r.appDir);
  assert.deepEqual(list.map((entry) => entry.name), ["two", "one"]);
  assert.ok(list[0].openedAt, "records when it was touched");

  fs.writeFileSync(path.join(r.appDir, "recent.json"), "{not json");
  assert.deepEqual(readRecent(r.appDir), []);
  fs.writeFileSync(path.join(r.appDir, "recent.json"), JSON.stringify([{ scope: "nope", name: "x" }, 7]));
  assert.deepEqual(readRecent(r.appDir), []);
});

test("the app directory is per platform and overridable", () => {
  assert.equal(defaultAppDir({ SPLAT_STUDIO_APP_DIR: "/tmp/x" }, "darwin"), "/tmp/x");
  assert.match(defaultAppDir({}, "darwin"), /Library\/Application Support\/ARACHNID Splat Studio$/);
  assert.match(defaultAppDir({}, "linux"), /\.arachnid-splat-studio$/);
});

// ---------------------------------------------------------------------------
// What the menu shows
// ---------------------------------------------------------------------------

test("the title carries the dirty dot and names the open pipeline", () => {
  assert.equal(pipelineTitle(null, false), "STUDIO GRAPH");
  assert.equal(pipelineTitle(null, true), "● STUDIO GRAPH");
  assert.equal(pipelineTitle({ scope: "site", name: "orbit" }, false), "orbit");
  assert.equal(pipelineTitle({ scope: "library", name: "orbit" }, true), "● orbit · LIBRARY");
});

test("a recent entry from another site is shown, named, and not offered", () => {
  const here = recentRowState({ site: "/w/site-a", scope: "site", name: "orbit" }, "/w/site-a");
  assert.equal(here.disabled, false);
  assert.equal(here.detail, "SITE");

  const there = recentRowState({ site: "/w/site-b", scope: "site", name: "orbit" }, "/w/site-a");
  assert.equal(there.disabled, true);
  assert.match(there.detail, /site-b/);
  assert.match(there.title, /open that site/);

  // A library pipeline is reachable from any site.
  const shared = recentRowState({ site: "/w/site-b", scope: "library", name: "orbit" }, "/w/site-a");
  assert.equal(shared.disabled, false);
});
