/**
 * Segment summary rendering — the pure half of the inspector.
 *
 * These readouts are the only place an operator sees what the model actually
 * found, so the tests pin the alignment (PRE and POST come from the same
 * summary rows) and the honest empty states.
 */
import assert from "node:assert/strict";
import { test } from "node:test";
import {
  frameReadout,
  summaryFramePaths,
  summaryModelLine,
  totalsLine,
} from "../public/segment-summary.js";

const SUMMARY = {
  version: 1,
  device: "mps",
  images_dir: "images",
  model: { name: "CrackSeg-YoloV8n-best.pt", task: "segment", classes: ["crack"] },
  params: { conf: 0.15, stride: 24, tile: 0 },
  totals: {
    frames: 11,
    instances: 7,
    frames_with_detections: 4,
    pixel_fraction_mean: 0.0018,
    max_conf: 0.61,
    by_class: { crack: 7 },
    ms_per_frame: 41.2,
  },
  frames: [
    {
      index: 0,
      image: "images/0001.jpg",
      mask: "seg/masks/0000.png",
      overlay: "seg/overlay/0000.jpg",
      instances: 0,
      pixel_fraction: 0,
      max_conf: null,
      by_class: {},
      ms: 44,
    },
    {
      index: 1,
      image: "images/0025.jpg",
      mask: "seg/masks/0001.png",
      overlay: "seg/overlay/0001.jpg",
      instances: 2,
      pixel_fraction: 0.0031,
      max_conf: 0.42,
      by_class: { crack: 2 },
      ms: 33,
    },
  ],
};

test("PRE and POST strips come from the same summary rows, so a strided run stays aligned", () => {
  const paths = summaryFramePaths(SUMMARY);
  assert.deepEqual(paths.pre, ["images/0001.jpg", "images/0025.jpg"]);
  assert.deepEqual(paths.post, ["seg/overlay/0000.jpg", "seg/overlay/0001.jpg"]);
  assert.equal(paths.pre.length, paths.post.length);
});

test("a frame row missing either side is dropped rather than shifting the pairing", () => {
  const paths = summaryFramePaths({
    frames: [
      { image: "images/0001.jpg", overlay: "seg/overlay/0000.jpg" },
      { image: "images/0002.jpg" },
      { image: "images/0003.jpg", overlay: "seg/overlay/0002.jpg" },
    ],
  });
  assert.deepEqual(paths.pre, ["images/0001.jpg", "images/0003.jpg"]);
  assert.deepEqual(paths.post, ["seg/overlay/0000.jpg", "seg/overlay/0002.jpg"]);
});

test("no summary means empty strips, never a fabricated pairing", () => {
  assert.deepEqual(summaryFramePaths(null), { pre: [], post: [] });
  assert.deepEqual(summaryFramePaths({}), { pre: [], post: [] });
});

test("the per-frame readout reports instances, pixel share, confidence, and time", () => {
  assert.equal(frameReadout(SUMMARY.frames[1]), "2 INST · 0.31% PX · MAX CONF 0.42 · 33 MS · CRACK 2");
});

test("a frame the model found nothing in says so instead of showing a blank", () => {
  assert.equal(frameReadout(SUMMARY.frames[0]), "NO DETECTIONS · 0.00% PX · MAX CONF — · 44 MS");
  assert.equal(frameReadout(null), "—");
});

test("the totals line carries the whole run", () => {
  assert.equal(
    totalsLine(SUMMARY),
    "11 FRAMES · 7 INSTANCES IN 4 · MEAN 0.180% PX · MAX CONF 0.61 · 41 MS/FRAME · CRACK 7"
  );
  assert.equal(totalsLine({}), "NO SUMMARY");
});

test("the model line names the weights, task, classes, and the knobs that produced the run", () => {
  assert.equal(
    summaryModelLine(SUMMARY),
    "CrackSeg-YoloV8n-best.pt · TASK SEGMENT · crack · CONF 0.15 · STRIDE 24 · ON MPS"
  );
  assert.equal(summaryModelLine({}), "NO RUN YET");
});
