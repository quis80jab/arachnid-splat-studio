import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";

import { pipelineOrder } from "../public/bottom-bar.js";

const defaultGraph = JSON.parse(
  fs.readFileSync(path.join(import.meta.dirname, "..", "graph", "default-graph.json"), "utf8")
);

const ids = (nodes) => nodes.map((node) => node.id);

test("pipeline order puts every stage after the stages it consumes", () => {
  const ordered = pipelineOrder(defaultGraph.nodes, defaultGraph.edges);
  assert.equal(ordered.length, defaultGraph.nodes.length);
  const place = new Map(ids(ordered).map((id, i) => [id, i]));
  for (const [from, to] of defaultGraph.edges) {
    assert.ok(
      place.get(from) < place.get(to),
      `${from} must come before ${to} in the stage bar`
    );
  }
});

test("the real graph reads ingest → poses → train → viewer along the bar", () => {
  const order = ids(pipelineOrder(defaultGraph.nodes, defaultGraph.edges));
  assert.equal(order[0], "video-ingest");
  assert.equal(order.at(-1), "viewer");
  assert.ok(order.indexOf("poses") < order.indexOf("train"));
  assert.ok(order.indexOf("train") < order.indexOf("mesh"));
});

test("ties keep the order the graph declares", () => {
  const nodes = [{ id: "b" }, { id: "a" }, { id: "c" }];
  assert.deepEqual(ids(pipelineOrder(nodes, [])), ["b", "a", "c"]);
});

test("an edge to an unknown node never drops a stage", () => {
  const nodes = [{ id: "a" }, { id: "b" }];
  assert.deepEqual(ids(pipelineOrder(nodes, [["a", "ghost"], ["ghost", "b"]])), ["a", "b"]);
});

test("a hand-edited cycle still lists every stage exactly once", () => {
  const nodes = [{ id: "a" }, { id: "b" }, { id: "c" }];
  const order = ids(pipelineOrder(nodes, [["a", "b"], ["b", "c"], ["c", "a"]]));
  assert.equal(order.length, 3);
  assert.deepEqual([...order].sort(), ["a", "b", "c"]);
});

test("the left rail markup is gone from the shell", () => {
  const html = fs.readFileSync(
    path.join(import.meta.dirname, "..", "public", "index.html"),
    "utf8"
  );
  assert.ok(!html.includes('class="library"'), "left rail removed");
  assert.ok(!html.includes('id="node-library"'), "rail list removed");
  assert.ok(html.includes('id="stage-chips"'), "stage bar present");
});
