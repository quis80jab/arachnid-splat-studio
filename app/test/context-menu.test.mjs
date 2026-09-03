import test, { after } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  clampToViewport,
  clearConfirmLines,
  downstreamOrder,
  nodeMenuItems,
  runnableChain,
} from "../public/context-menu.js";
import { STAGE_OUTPUTS, clearOutputs, clearPlan, isSafeClearPath } from "../lib/clear-outputs.mjs";

const DEFAULT_GRAPH = JSON.parse(
  fs.readFileSync(new URL("../graph/default-graph.json", import.meta.url), "utf8")
);

const roots = [];
function tempSite(name) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), `splat-clear-${name}-`));
  roots.push(dir);
  return dir;
}
after(() => {
  for (const dir of roots) fs.rmSync(dir, { recursive: true, force: true });
});

function touch(dir, rel, body = "x") {
  const full = path.join(dir, rel);
  fs.mkdirSync(path.dirname(full), { recursive: true });
  fs.writeFileSync(full, body);
  return full;
}

// ---------------------------------------------------------------------------
// Menu shape
// ---------------------------------------------------------------------------

const byId = (items) => Object.fromEntries(items.filter((item) => !item.separator).map((item) => [item.id, item]));

test("every stage gets the same actions; the ones it cannot do are disabled with a reason", () => {
  const train = DEFAULT_GRAPH.nodes.find((node) => node.id === "train");
  const items = byId(nodeMenuItems(train, { downstream: ["mesh", "thermal"] }));
  assert.deepEqual(Object.keys(items), ["settings", "run", "run-from-here", "clear-outputs", "open-outputs"]);
  assert.equal(items.run.enabled, true);
  assert.equal(items["run-from-here"].enabled, true);
  assert.equal(items["clear-outputs"].enabled, true);
  assert.equal(items["clear-outputs"].danger, true);
});

test("the viewer runs nothing and clears nothing, and says so", () => {
  const viewer = DEFAULT_GRAPH.nodes.find((node) => node.id === "viewer");
  const items = byId(nodeMenuItems(viewer, { downstream: [] }));
  assert.equal(items.run.enabled, false);
  assert.match(items.run.reason, /no runner/);
  assert.equal(items["clear-outputs"].enabled, false);
  assert.match(items["clear-outputs"].reason, /no outputs of its own/);
  // Reading the outputs is still always available.
  assert.equal(items["open-outputs"].enabled, true);
  assert.equal(items.settings.enabled, true);
});

test("a running stage refuses RUN and CLEAR but still opens settings and outputs", () => {
  const mesh = DEFAULT_GRAPH.nodes.find((node) => node.id === "mesh");
  const items = byId(nodeMenuItems(mesh, { downstream: ["thermal"], running: true }));
  assert.equal(items.run.enabled, false);
  assert.equal(items["run-from-here"].enabled, false);
  assert.equal(items["clear-outputs"].enabled, false);
  assert.equal(items["open-outputs"].enabled, true);
});

test("only segment offers CHOOSE MODEL…", () => {
  const segment = DEFAULT_GRAPH.nodes.find((node) => node.id === "segment");
  assert.ok(byId(nodeMenuItems(segment, {})) ["choose-model"]);
  assert.equal(byId(nodeMenuItems(DEFAULT_GRAPH.nodes[0], {}))["choose-model"], undefined);
});

test("RUN FROM HERE is dead at a leaf and counts the chain otherwise", () => {
  const thermal = DEFAULT_GRAPH.nodes.find((node) => node.id === "thermal");
  const leaf = byId(nodeMenuItems(thermal, { downstream: [] }))["run-from-here"];
  assert.equal(leaf.enabled, false);
  assert.match(leaf.reason, /nothing downstream/);
  const train = DEFAULT_GRAPH.nodes.find((node) => node.id === "train");
  assert.match(byId(nodeMenuItems(train, { downstream: ["mesh", "thermal"] }))["run-from-here"].label, /3 STAGES/);
});

// ---------------------------------------------------------------------------
// Chain order
// ---------------------------------------------------------------------------

test("downstreamOrder never puts a stage before something it depends on", () => {
  const order = downstreamOrder(DEFAULT_GRAPH, "poses");
  assert.equal(order[0], "poses");
  // train has two parents in the reachable set; it must follow both.
  assert.ok(order.indexOf("train") > order.indexOf("georef"));
  assert.ok(order.indexOf("train") > order.indexOf("depth"));
  assert.ok(order.indexOf("mesh") > order.indexOf("train"));
  assert.ok(order.indexOf("viewer") > order.indexOf("thermal"));
  assert.equal(new Set(order).size, order.length, "no stage is run twice");
});

test("a chain from a source node reaches everything it feeds and nothing it does not", () => {
  const order = downstreamOrder(DEFAULT_GRAPH, "mcap-merge");
  assert.equal(order[0], "mcap-merge");
  assert.equal(order.includes("video-ingest"), false, "an unrelated sibling source is not swept in");
  assert.equal(order.includes("segment"), true);
  assert.deepEqual(downstreamOrder(DEFAULT_GRAPH, "viewer"), ["viewer"]);
});

test("runnableChain drops the stages with no runner", () => {
  const chain = runnableChain(DEFAULT_GRAPH, "mesh");
  // thermal feeds segment as well as viewer, so the chain carries both.
  assert.deepEqual(chain, ["mesh", "thermal", "segment"]);
  assert.equal(chain.includes("viewer"), false, "viewer has run:null and is never submitted");
});

test("a cycle cannot drop a stage or stall the walk", () => {
  const graph = { nodes: [{ id: "a", run: "a" }, { id: "b", run: "b" }, { id: "c", run: "c" }], edges: [["a", "b"], ["b", "c"], ["c", "b"]] };
  const order = downstreamOrder(graph, "a");
  assert.deepEqual([...order].sort(), ["a", "b", "c"]);
  assert.equal(order[0], "a");
});

// ---------------------------------------------------------------------------
// Positioning
// ---------------------------------------------------------------------------

test("the menu is clamped inside the viewport from either edge", () => {
  assert.deepEqual(clampToViewport(1900, 1000, 210, 260, 1440, 900), { left: 1222, top: 632 });
  assert.deepEqual(clampToViewport(-40, -40, 210, 260, 1440, 900), { left: 8, top: 8 });
  assert.deepEqual(clampToViewport(300, 200, 210, 260, 1440, 900), { left: 300, top: 200 });
});

// ---------------------------------------------------------------------------
// Clear-outputs safety list
// ---------------------------------------------------------------------------

test("no stage's clear list ever names an imported capture, the graph, or an escape", () => {
  for (const [nodeId, table] of Object.entries(STAGE_OUTPUTS)) {
    if (!table) continue;
    for (const rel of table.paths) {
      assert.equal(isSafeClearPath(rel), true, `${nodeId} lists an unsafe path: ${rel}`);
      assert.equal(rel === "studio-graph.json", false);
    }
  }
  assert.equal(isSafeClearPath("inputs/DJI_0014.mp4"), false, "an imported capture is never clearable");
  assert.equal(isSafeClearPath("inputs/assembled.mcap"), true, "except the two files mcap-merge writes there");
  assert.equal(isSafeClearPath("inputs"), false);
  assert.equal(isSafeClearPath("studio-graph.json"), false);
  assert.equal(isSafeClearPath("../other-site/train"), false);
  assert.equal(isSafeClearPath("train/../../escape"), false);
  assert.equal(isSafeClearPath("/etc/passwd"), false);
  assert.equal(isSafeClearPath(""), false);
});

test("every runnable stage in the default graph has a clear table, and viewer has none", () => {
  for (const node of DEFAULT_GRAPH.nodes) {
    if (!node.run) continue;
    assert.ok(STAGE_OUTPUTS[node.id], `${node.id} has no clear table`);
  }
  assert.equal(STAGE_OUTPUTS.viewer, null);
  assert.equal(clearPlan("/nowhere", "viewer").clearable, false);
  assert.equal(clearPlan("/nowhere", "not-a-stage").clearable, false);
});

test("the plan lists what exists, the done markers, and what it deliberately keeps", () => {
  const site = tempSite("plan");
  touch(site, "train/model_30000.ply", "0123456789");
  touch(site, "sparse/0/images.bin", "abc");
  touch(site, "db.db", "x".repeat(50));
  touch(site, "inputs/DJI_0014.mp4", "video");
  touch(site, ".poses.done", "");
  touch(site, ".colmap.done", "");

  const plan = clearPlan(site, "poses");
  assert.deepEqual(plan.entries.map((entry) => entry.path), ["sparse"]);
  assert.deepEqual(plan.markers, [".poses.done", ".colmap.done"]);
  assert.match(plan.keeps.join(" "), /db\.db/);
  assert.deepEqual(plan.refused, []);
  // The COLMAP database and the imported capture are not in the plan at all.
  assert.equal(plan.entries.some((entry) => entry.path === "db.db"), false);
  assert.equal(plan.entries.some((entry) => entry.path.startsWith("inputs/")), false);
});

test("clearing removes the stage's outputs and its done marker, and nothing else", () => {
  const site = tempSite("exec");
  touch(site, "train/model_30000.ply");
  touch(site, "train/project.licht");
  touch(site, ".train.done");
  touch(site, "inputs/DJI_0014.mp4");
  touch(site, "studio-graph.json", "{}");
  touch(site, "images/0001.jpg");
  touch(site, ".frames.done");

  const result = clearOutputs(site, "train");
  assert.deepEqual(result.removed, ["train"]);
  assert.equal(fs.existsSync(path.join(site, "train")), false);
  assert.equal(fs.existsSync(path.join(site, ".train.done")), false);
  // Untouched: the inputs, the graph, and another stage's outputs and marker.
  assert.equal(fs.existsSync(path.join(site, "inputs/DJI_0014.mp4")), true);
  assert.equal(fs.existsSync(path.join(site, "studio-graph.json")), true);
  assert.equal(fs.existsSync(path.join(site, "images/0001.jpg")), true);
  assert.equal(fs.existsSync(path.join(site, ".frames.done")), true);
});

test("mcap-merge clears its own assembly but never the captures it read", () => {
  const site = tempSite("merge");
  touch(site, "inputs/assembled.mcap");
  touch(site, "inputs/assembled.report.json");
  touch(site, "inputs/scan.bag");
  touch(site, "inputs/DJI_0016.mov");
  touch(site, ".assemble-staging/xt2/0001.jpg");
  touch(site, ".mcap-merge.done");

  const result = clearOutputs(site, "mcap-merge");
  assert.deepEqual(result.removed.sort(), [".assemble-staging", "inputs/assembled.mcap", "inputs/assembled.report.json"]);
  assert.equal(fs.existsSync(path.join(site, "inputs/scan.bag")), true);
  assert.equal(fs.existsSync(path.join(site, "inputs/DJI_0016.mov")), true);
  assert.equal(fs.existsSync(path.join(site, ".mcap-merge.done")), false);
});

test("clearing a stage that has produced nothing is a no-op, not an error", () => {
  const site = tempSite("empty");
  const result = clearOutputs(site, "mesh");
  assert.deepEqual(result.removed, []);
  assert.deepEqual(result.markers, []);
  assert.equal(result.ok, true);
});

test("the confirm text names every delete, keep and refusal", () => {
  const lines = clearConfirmLines(
    {
      clearable: true,
      entries: [{ path: "train", bytes: 2048 }],
      markers: [".train.done"],
      keeps: ["db.db — reused"],
      refused: [{ path: "inputs/x.mp4", reason: "outside the stage's own outputs" }],
    },
    (n) => `${n} B`
  );
  assert.deepEqual(lines, [
    "DELETE train · 2048 B",
    "DELETE .train.done (the done marker)",
    "KEEP db.db — reused",
    "REFUSED inputs/x.mp4 · outside the stage's own outputs",
  ]);
  assert.deepEqual(clearConfirmLines({ clearable: false, reason: "viewer writes no outputs of its own" }), [
    "viewer writes no outputs of its own",
  ]);
  assert.match(clearConfirmLines({ clearable: true, entries: [], markers: [] })[0], /nothing on disk/);
});
