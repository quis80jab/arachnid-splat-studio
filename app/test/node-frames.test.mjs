import assert from "node:assert/strict";
import { test } from "node:test";
import {
  inspectorFrameSet,
  inspectorKind,
  modelSourceNodeId,
} from "../public/node-frames.js";

const graph = {
  edges: [
    ["mcap-merge", "poses"],
    ["mcap-merge", "segment"],
    ["depth", "segment"],
    ["train", "mesh"],
    ["mesh", "viewer"],
  ],
  inputs: [
    { relativePath: "inputs/scan.mcap", boundNode: "mcap-merge" },
    { relativePath: "inputs/thermal.bin", boundNode: "mcap-merge" },
  ],
};

test("segment model source ignores mesh and follows wired capture/depth", () => {
  assert.equal(inspectorKind("segment"), "model");
  assert.equal(modelSourceNodeId(graph), "mcap-merge");
  assert.equal(modelSourceNodeId({ ...graph, edges: [["mesh", "segment"], ["depth", "segment"]] }), "depth");
});

test("selectNode helper mounts a scrubber for a bound MCAP", () => {
  const frames = inspectorFrameSet(graph, "mcap-merge", { pre: ["inputs/scan.mcap"], post: [] });
  assert.equal(frames.kind, "capture");
  assert.equal(frames.scrub, true);
  assert.equal(frames.sourcePath, "inputs/scan.mcap");
  assert.equal(frames.deferred, null);
});

test("segment PRE uses the wired source node's capture", () => {
  const frames = inspectorFrameSet(graph, "segment", { pre: [], post: ["seg/overlay-meta.json"] });
  assert.equal(frames.modelSource, "mcap-merge");
  assert.equal(frames.sourcePath, "inputs/scan.mcap");
  assert.equal(frames.scrub, true);
});
